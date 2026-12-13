"""MHRON V8.0 Stage II — Gate G1: Identifiable Overlapping Functional Factor Discovery.

Discovers per-module sparse overlapping functional factors directly from frozen Stage-I
JumpReLU RW primitives:
  C_{t,l,m}(h) = sum_{i in A} pi_{i,m} a_i(h) w_i,  pi_{i,.} = Entmax15(Xi_{i,.} / tau_pi)
  F_hat_{t,l}(h) = b_{t,l} + sum_{m=1}^K gamma_{t,l,m} C_{t,l,m}(h)

Trains independently on View A (train_fp_a) and View B (train_fp_b), runs K in {32, 64, 128}
& beta_coh in {0.0, 0.05} ablation strictly on val_b_fp, and audits the locked configuration on
blind audit3_int including Many-to-Many Sparse Functional Coverage S_M2M(A, B) vs 500 module-level
row-permuted null factorizations + 2,000 module-stratified cluster bootstrap resamples.
"""
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_slim import ARTIFACTS_DIR as SLIM_ARTIFACTS_DIR
from stage2_slim.cache_utils import verify_or_tag_cache
from stage2_slim.gate1b_train_space import activate_phys
from stage2_final import ARTIFACTS_DIR, REPORTS_DIR
from stage2_v80.data_splits import (
    BLOCKS,
    DEVICE,
    TASKS,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)


class Entmax15Fn(torch.autograd.Function):
    """Exact Peters et al. (2019) 1.5-Entmax over dim=-1 producing sparse simplex weights."""

    @staticmethod
    def forward(ctx, z: torch.Tensor) -> torch.Tensor:
        orig_dtype = z.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        z_f = z.detach().to(work_dtype)
        n = z_f.shape[-1]
        z_shift = z_f - z_f.max(dim=-1, keepdim=True).values
        z_sorted, _ = torch.sort(z_shift, dim=-1, descending=True)

        k = torch.arange(1, n + 1, device=z_f.device, dtype=work_dtype)
        z_cumsum = torch.cumsum(z_sorted, dim=-1)
        z2_cumsum = torch.cumsum(z_sorted * z_sorted, dim=-1)
        mean_k = z_cumsum / k
        var_k = (z2_cumsum / k - mean_k * mean_k).clamp_min(0.0)
        disc = (4.0 / k - var_k).clamp_min(0.0)
        tau_k = mean_k - torch.sqrt(disc)

        support = (4.0 / k - var_k >= -1e-7) & (z_sorted > tau_k)
        support[..., 0] = True
        k_star_idx = support.sum(dim=-1, keepdim=True).clamp(min=1, max=n) - 1
        tau_star = torch.gather(tau_k, -1, k_star_idx)

        out = F.relu((z_shift - tau_star) * 0.5)
        out = out * out
        p = (out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(orig_dtype)
        ctx.save_for_backward(p)
        return p

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (p,) = ctx.saved_tensors
        work_dtype = torch.float64 if grad_out.dtype == torch.float64 else torch.float32
        p_w = p.to(work_dtype)
        g_w = grad_out.to(work_dtype)
        s = torch.sqrt(p_w.clamp_min(0.0))
        gp = s * g_w
        dot = gp.sum(dim=-1, keepdim=True)
        denom = s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return (s * (g_w - dot / denom)).to(grad_out.dtype)


@torch.no_grad()
def init_spherical_prototypes(mu_in: torch.Tensor, prim_energy: torch.Tensor, k_cap: int, seed: int) -> torch.Tensor:
    """Deterministic energy-weighted farthest-first + 5-step spherical K-means initialization -> [k_cap, 768]."""
    n_act, d = mu_in.shape
    assert n_act >= k_cap, f"Active primitives {n_act} < k_cap {k_cap}"
    e_sq = prim_energy.clamp_min(1e-8)
    first_idx = int(e_sq.argmax())
    chosen = [first_idx]
    max_sim = (mu_in @ mu_in[first_idx]).abs()

    for _ in range(1, k_cap):
        score = e_sq * (1.0 - max_sim).clamp_min(0.0)
        score[chosen] = -1.0
        nxt = int(score.argmax())
        chosen.append(nxt)
        sim_n = (mu_in @ mu_in[nxt]).abs()
        max_sim = torch.maximum(max_sim, sim_n)

    centers = F.normalize(mu_in[torch.tensor(chosen, device=mu_in.device)], dim=1)
    for _ in range(5):
        assign = (mu_in @ centers.T).argmax(dim=1)
        new_c = torch.zeros((k_cap, d), device=mu_in.device, dtype=torch.float32)
        new_c.index_add_(0, assign, mu_in * e_sq[:, None])
        empty = new_c.norm(dim=1) < 1e-8
        if empty.any():
            new_c[empty] = centers[empty]
        centers = F.normalize(new_c, dim=1)
    return centers


@torch.no_grad()
def prepare_module_view_data(
    probes: dict,
    precomp: dict,
    split_name: str,
    block: int,
    t_idx: int,
) -> dict:
    """Precompute active RW primitives, image-level context, true block sum & exact Gram M_full on split_name."""
    tok_sub = probes["tok_sub_indices"]
    h_3d = probes["splits"][split_name]["h"][block][:, tok_sub, :].float().to(DEVICE)  # [384, 42, 768]
    n_img, n_sub, _ = h_3d.shape
    n_tok = n_img * n_sub
    h_flat = h_3d.reshape(n_tok, 768)

    mu_h = h_flat.mean(dim=0)
    sd_h = h_flat.std(dim=0).clamp_min(1e-5)
    h_tilde = (h_flat - mu_h) / sd_h
    h_img_unit = F.normalize(h_tilde.view(n_img, n_sub, 768).mean(dim=1), dim=1)  # [384, 768]

    th = precomp["thetas"][(block, t_idx)].to(DEVICE)
    ob = precomp["biases"][(block, t_idx)].to(DEVICE)
    a_full = activate_phys(h_flat, th)  # [16128, 8192]
    w_full = th[:, 770:]
    a_norms = a_full.norm(dim=0)
    w_norms = w_full.norm(dim=1)
    prim_energy = (a_norms * w_norms) / math.sqrt(float(n_tok))
    active_mask = (a_norms * w_norms) > 1e-7
    act_idx = torch.where(active_mask)[0]

    a_act = a_full[:, act_idx]  # [16128, |A|]
    w_act = w_full[act_idx]     # [|A|, 768]
    e_act = prim_energy[act_idx]

    # Exact trace identity matrix: M_full[i, j] = <(a_i w_i), (a_j w_j)>_F / N_tok
    gram_a = (a_act.T @ a_act) / float(n_tok)
    gram_w = w_act @ w_act.T
    m_full = gram_a * gram_w
    diag_e = m_full.diagonal().clamp_min(0.0).sqrt()
    e_tilde = diag_e / diag_e.sum().clamp_min(1e-12)

    # Triggered layer-l standardized input centroids per active primitive
    a_sum = a_act.sum(dim=0).clamp_min(1e-12)
    mu_in_raw = (a_act.T @ h_tilde) / a_sum[:, None]  # [|A|, 768]
    mu_in = F.normalize(mu_in_raw, dim=1)

    y_blk_true = a_act @ w_act  # [16128, 768] (bias-subtracted RW output)
    blk_ms = float(y_blk_true.square().sum(dim=1).mean())

    return {
        "n_img": n_img,
        "n_sub": n_sub,
        "n_tok": n_tok,
        "h_img_unit": h_img_unit.cpu(),
        "act_idx": act_idx.cpu(),
        "a_act": a_act.cpu(),
        "w_act": w_act.cpu(),
        "out_bias": ob.cpu(),
        "e_act": e_act.cpu(),
        "m_full": m_full.cpu(),
        "diag_e": diag_e.cpu(),
        "e_tilde": e_tilde.cpu(),
        "mu_in": mu_in.cpu(),
        "y_blk_true": y_blk_true.cpu(),
        "blk_ms": blk_ms,
    }


def fit_module_factors(
    vdata: dict,
    k_cap: int,
    beta_coh: float,
    eps0_rms: float,
    seed: int,
    steps: int = 300,
) -> dict:
    """Fit sparse overlapping non-negative factor memberships pi [|A|, K] and signed gamma [K]."""
    n_act = int(len(vdata["act_idx"]))
    n_img = vdata["n_img"]
    n_sub = vdata["n_sub"]
    h_img_unit = vdata["h_img_unit"].to(DEVICE)
    a_act_3d = vdata["a_act"].to(DEVICE).view(n_img, n_sub, n_act)
    w_act = vdata["w_act"].to(DEVICE)
    y_true_3d = vdata["y_blk_true"].to(DEVICE).view(n_img, n_sub, 768)
    m_full = vdata["m_full"].to(DEVICE)
    diag_e = vdata["diag_e"].to(DEVICE)
    e_tilde = vdata["e_tilde"].to(DEVICE)
    mu_in = vdata["mu_in"].to(DEVICE)
    e_act = vdata["e_act"].to(DEVICE)
    eps0_sq = float(eps0_rms ** 2)
    blk_denom = vdata["blk_ms"] + eps0_sq

    c_init = init_spherical_prototypes(mu_in, e_act, k_cap=k_cap, seed=seed)
    xi_init = 1.5 * (mu_in @ c_init.T)

    xi = xi_init.clone().detach().requires_grad_(True)
    gamma = torch.ones(k_cap, device=DEVICE, dtype=torch.float32, requires_grad=True)
    raw_alpha_ctx = torch.full(
        (k_cap,), math.log(math.e - 1.0), device=DEVICE, dtype=torch.float32, requires_grad=True
    )
    ctx_proto = c_init.clone().detach().requires_grad_(True)
    b_g = torch.full((k_cap,), -0.10, device=DEVICE, dtype=torch.float32, requires_grad=True)

    joint_steps = max(1, int(steps) - 40)
    polish_steps = int(steps) - joint_steps
    opt = torch.optim.AdamW([xi, gamma, raw_alpha_ctx, ctx_proto, b_g], lr=2e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=joint_steps, eta_min=1e-3)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)

    rho_g = 0.30
    tau_pi = 0.30
    tau_div = 0.85
    batch_imgs = 64

    for st in range(1, joint_steps + 1):
        opt.zero_grad(set_to_none=True)
        pi = Entmax15Fn.apply(xi / tau_pi)  # [|A|, K]

        b_pick = torch.randperm(n_img, generator=rng, device=DEVICE)[:batch_imgs]
        hb_unit = h_img_unit[b_pick]  # [64, 768]
        ab = a_act_3d[b_pick]         # [64, 42, |A|]
        yb = y_true_3d[b_pick]        # [64, 42, 768]

        # 1) Static block reconstruction loss (strictly conserved unconditional gamma)
        w_static = pi @ gamma  # [|A|]
        y_static = (ab.reshape(-1, n_act) * w_static[None, :]) @ w_act
        l_blk_static = (y_static - yb.reshape(-1, 768)).square().sum(dim=1).mean() / blk_denom

        # 2) Context-gated conditional block reconstruction loss using decoupled alpha_ctx (prevents static gain inflation)
        c_norm = F.normalize(ctx_proto, dim=1)
        g_b = torch.sigmoid((hb_unit @ c_norm.T + b_g[None, :]) / 0.25)  # [64, K]
        alpha_ctx = F.softplus(raw_alpha_ctx)
        omega_b = (g_b * alpha_ctx[None, :]) @ pi.T  # [64, |A|]
        y_ctx = (ab * omega_b[:, None, :]).reshape(-1, n_act) @ w_act
        l_blk_ctx = (y_ctx - yb.reshape(-1, 768)).square().sum(dim=1).mean() / blk_denom

        # 3) Conditional sparsity + Load balance (no single-factor swallowing & no 1/K uniform copies)
        g_mean_k = g_b.mean(dim=0)  # [K]
        l_gate_sp = F.relu(g_mean_k.mean() - rho_g).square()
        p_bar = e_tilde @ pi  # [K], sum = 1
        l_load_bal = float(k_cap) * (p_bar * g_mean_k).sum() + F.relu(p_bar.max() - (3.5 / float(k_cap))).square()
        l_gamma_anchor = (gamma - 1.0).square().mean()

        # 4) Exact full-view factor Gram matrix for near-duplicate suppression (and optional weak coherence)
        m_pi = m_full @ pi           # [|A|, K]
        g_f = pi.T @ m_pi            # [K, K]
        f_sq = g_f.diagonal().clamp_min(0.0)
        f_rms = (f_sq + eps0_sq).sqrt()
        cos_f = g_f / (f_rms[:, None] * f_rms[None, :] + 1e-12)
        off_mask = ~torch.eye(k_cap, device=DEVICE, dtype=torch.bool)
        active_f = (p_bar > 1e-3).detach()
        pair_act = active_f[:, None] & active_f[None, :] & off_mask
        if pair_act.any():
            l_div = F.relu(cos_f[pair_act].abs() - tau_div).square().mean()
        else:
            l_div = cos_f.new_zeros(())

        loss = (
            5.0 * l_blk_static
            + l_blk_ctx
            + 2.0 * l_gate_sp
            + 0.15 * l_load_bal
            + 0.20 * l_div
            + 0.05 * l_gamma_anchor
        )

        if beta_coh > 0.0:
            cos_im = (m_pi.detach() / (diag_e[:, None] * f_rms[None, :].detach() + 1e-12)).abs().clamp(0.0, 1.0)
            l_coh = (e_tilde[:, None] * pi * (1.0 - cos_im)).sum()
            loss = loss + beta_coh * l_coh

        loss.backward()
        opt.step()
        sched.step()

    # Phase 2: Polish static gamma alone with frozen pi so unconditional static conservation matches Stage-I RW
    if polish_steps > 0:
        with torch.no_grad():
            pi_frozen = Entmax15Fn.apply(xi.detach() / tau_pi)
        opt_pol = torch.optim.AdamW([gamma], lr=1e-2, weight_decay=0.0)
        for _ in range(polish_steps):
            opt_pol.zero_grad(set_to_none=True)
            b_pick = torch.randperm(n_img, generator=rng, device=DEVICE)[:batch_imgs]
            ab_f = a_act_3d[b_pick].reshape(-1, n_act)
            yb_f = y_true_3d[b_pick].reshape(-1, 768)
            w_st = pi_frozen @ gamma
            y_st = (ab_f * w_st[None, :]) @ w_act
            l_st = (y_st - yb_f).square().sum(dim=1).mean() / blk_denom
            l_pol = l_st + 0.01 * (gamma - 1.0).square().mean()
            l_pol.backward()
            opt_pol.step()

    with torch.no_grad():
        pi_final = Entmax15Fn.apply(xi / tau_pi)
        gamma_final = gamma.detach().clone()
        p_bar = e_tilde @ pi_final
        g_f = pi_final.T @ m_full @ pi_final
        f_sq = g_f.diagonal().clamp_min(0.0)
        f_rms = (f_sq + eps0_sq).sqrt()
        cos_f = g_f / (f_rms[:, None] * f_rms[None, :] + 1e-12)
        act_f = p_bar >= 1e-3
        n_eff = int(act_f.sum())
        max_share = float(p_bar.max())
        nnz_per_prim = (pi_final > 1e-4).float().sum(dim=1)
        overlap_frac = float((nnz_per_prim >= 2.0).float().mean())
        mean_k_per_prim = float(nnz_per_prim.mean())

        if n_eff >= 2:
            sub_cos = cos_f[act_f][:, act_f]
            sub_off = ~torch.eye(n_eff, device=DEVICE, dtype=torch.bool)
            near_dup_rate = float((sub_cos[sub_off].abs() > tau_div).float().mean())
        else:
            near_dup_rate = 0.0

    return {
        "k_cap": k_cap,
        "beta_coh": beta_coh,
        "act_idx": vdata["act_idx"].cpu(),
        "pi": pi_final.cpu(),
        "gamma": gamma_final.cpu(),
        "p_bar": p_bar.cpu(),
        "n_eff": n_eff,
        "max_energy_share": round(max_share, 5),
        "overlap_prim_frac": round(overlap_frac, 4),
        "mean_active_factors_per_prim": round(mean_k_per_prim, 3),
        "near_duplicate_rate": round(near_dup_rate, 5),
    }


@torch.no_grad()
def evaluate_module_fvu(
    fit_res: dict,
    h_flat: torch.Tensor,
    th: torch.Tensor,
    ob: torch.Tensor,
    eps0_rms: float,
    y_true_override: torch.Tensor = None,
) -> dict:
    """Evaluate exact hard-threshold block reconstruction FVU on held-out hidden states h_flat [N_tok, 768]."""
    act_idx = fit_res["act_idx"].to(DEVICE)
    pi = fit_res["pi"].to(DEVICE)
    gamma = fit_res["gamma"].to(DEVICE)
    w_static = pi @ gamma  # [|A|]

    th_act = th[act_idx]
    sq_err_rw, sq_tot_rw = 0.0, 0.0
    sq_err_exp, sq_tot_exp = 0.0, 0.0

    n_tok = len(h_flat)
    for p0 in range(0, n_tok, 4096):
        p1 = min(n_tok, p0 + 4096)
        hc = h_flat[p0:p1].to(DEVICE)
        # Full Stage-I RW output
        a_all = activate_phys(hc, th)
        y_rw = a_all @ th[:, 770:] + ob
        # Reconstructed active factor output
        a_sub = a_all[:, act_idx]
        y_fac = (a_sub * w_static[None, :]) @ th_act[:, 770:] + ob

        sq_err_rw += float((y_fac - y_rw).square().sum(dtype=torch.float64))
        sq_tot_rw += float(y_rw.square().sum(dtype=torch.float64))
        if y_true_override is not None:
            yt = y_true_override[p0:p1].to(DEVICE)
            sq_err_exp += float((y_fac - yt).square().sum(dtype=torch.float64))
            sq_tot_exp += float(yt.square().sum(dtype=torch.float64))

    eps_tot = (eps0_rms ** 2) * float(n_tok)
    out = {"fvu_vs_stage1_rw": sq_err_rw / max(sq_tot_rw + eps_tot, 1e-12)}
    if y_true_override is not None:
        out["fvu_vs_true_expert"] = sq_err_exp / max(sq_tot_exp + eps_tot, 1e-12)
    return out


@torch.no_grad()
def compute_many_to_many_coverage(
    fit_a: dict,
    fit_b: dict,
    q_eval: torch.Tensor,
    th: torch.Tensor,
    eps0_rms: float,
    top_r: int = 3,
    ridge_lam: float = 1e-4,
    n_perm_rows: int = 0,
    perm_seed: int = 2026,
) -> dict:
    """
    Evaluate Many-to-Many Sparse Functional Coverage S_M2M(A, B) on held-out tokens q_eval [N_tok, 768]:
    For each active factor in A, fit its output tensor Y_a^{(A)} by its top-3 unsigned partners
    in {Y_b^{(B)}} via 3x3 ridge least squares (and symmetrically B -> A), returning energy-weighted
    mean R^2_{M2M} plus optional permutation null distribution (permuting rows of pi_B).
    """
    q_dev = q_eval.to(DEVICE)
    n_tok = float(len(q_dev))
    eps_tot = (eps0_rms ** 2) * n_tok

    idx_a = fit_a["act_idx"].to(DEVICE)
    pi_a_full = fit_a["pi"].to(DEVICE)[:, fit_a["p_bar"].to(DEVICE) >= 1e-3]
    idx_b = fit_b["act_idx"].to(DEVICE)
    pi_b_full = fit_b["pi"].to(DEVICE)[:, fit_b["p_bar"].to(DEVICE) >= 1e-3]

    # Joint set of active primitives in A U B so Gram computation runs once!
    all_idx = torch.unique(torch.cat((idx_a, idx_b), dim=0))
    pos_map = torch.full((th.shape[0],), -1, device=DEVICE, dtype=torch.long)
    pos_map[all_idx] = torch.arange(len(all_idx), device=DEVICE)

    pi_a = torch.zeros((len(all_idx), pi_a_full.shape[1]), device=DEVICE, dtype=torch.float32)
    pi_a[pos_map[idx_a]] = pi_a_full
    pi_b = torch.zeros((len(all_idx), pi_b_full.shape[1]), device=DEVICE, dtype=torch.float32)
    pi_b[pos_map[idx_b]] = pi_b_full

    th_u = th[all_idx]
    a_u = activate_phys(q_dev, th_u)
    w_u = th_u[:, 770:]
    # Exact joint token Gram matrix [|U|, |U|]
    m_u = (a_u.T @ a_u) * (w_u @ w_u.T)

    # Precompute A-side Gram and energies
    m_pi_a = m_u @ pi_a
    g_aa = pi_a.T @ m_pi_a
    en_a = g_aa.diagonal().clamp_min(0.0)
    rms_a = (en_a + eps_tot).sqrt()

    def eval_m2m_for_pi_b(pi_b_mat: torch.Tensor) -> float:
        m_pi_b = m_u @ pi_b_mat
        g_bb = pi_b_mat.T @ m_pi_b
        en_b = g_bb.diagonal().clamp_min(0.0)
        rms_b = (en_b + eps_tot).sqrt()
        g_ab = pi_a.T @ m_pi_b  # [K_a, K_b]

        r_used = min(top_r, g_bb.shape[0])
        # A -> B fit
        sim_ab = g_ab.abs() / (rms_a[:, None] * rms_b[None, :] + 1e-12)
        top_b = sim_ab.topk(r_used, dim=1).indices  # [K_a, r]
        r2_ab = torch.empty(g_aa.shape[0], device=DEVICE)
        eye_r = torch.eye(r_used, device=DEVICE, dtype=torch.float32)
        for ai in range(g_aa.shape[0]):
            cols = top_b[ai]
            sub_g = g_bb[cols][:, cols]
            rhs = g_ab[ai, cols]
            reg = ridge_lam * (sub_g.diagonal().mean().clamp_min(1e-6))
            coef = torch.linalg.solve(sub_g + reg * eye_r, rhs)
            res_sq = (en_a[ai] - 2.0 * (coef * rhs).sum() + coef @ (sub_g @ coef)).clamp_min(0.0)
            r2_ab[ai] = (1.0 - res_sq / (en_a[ai] + eps_tot)).clamp(0.0, 1.0)

        # B -> A fit
        r_a_used = min(top_r, g_aa.shape[0])
        eye_ra = torch.eye(r_a_used, device=DEVICE, dtype=torch.float32)
        top_a = sim_ab.T.topk(r_a_used, dim=1).indices  # [K_b, r]
        r2_ba = torch.empty(g_bb.shape[0], device=DEVICE)
        for bi in range(g_bb.shape[0]):
            cols = top_a[bi]
            sub_g = g_aa[cols][:, cols]
            rhs = g_ab[cols, bi]
            reg = ridge_lam * (sub_g.diagonal().mean().clamp_min(1e-6))
            coef = torch.linalg.solve(sub_g + reg * eye_ra, rhs)
            res_sq = (en_b[bi] - 2.0 * (coef * rhs).sum() + coef @ (sub_g @ coef)).clamp_min(0.0)
            r2_ba[bi] = (1.0 - res_sq / (en_b[bi] + eps_tot)).clamp(0.0, 1.0)

        score_ab = float((r2_ab * en_a).sum() / en_a.sum().clamp_min(1e-12))
        score_ba = float((r2_ba * en_b).sum() / en_b.sum().clamp_min(1e-12))
        return 0.5 * (score_ab + score_ba)

    obs_s = eval_m2m_for_pi_b(pi_b)
    out = {"s_m2m_obs": obs_s}
    if n_perm_rows > 0:
        gen_p = torch.Generator(device=DEVICE).manual_seed(perm_seed)
        null_vals = np.empty(n_perm_rows, dtype=np.float64)
        b_rows = pos_map[idx_b]
        n_b = len(idx_b)
        for p_i in range(n_perm_rows):
            perm_b = torch.zeros_like(pi_b)
            perm_rows = b_rows[torch.randperm(n_b, generator=gen_p, device=DEVICE)]
            perm_b[perm_rows] = pi_b_full
            null_vals[p_i] = eval_m2m_for_pi_b(perm_b)
        out["null_vals"] = null_vals
        out["s_m2m_null_mean"] = float(null_vals.mean())
        out["s_m2m_null_std"] = float(null_vals.std())
        out["perm_p_one_sided"] = (1.0 + float(np.sum(null_vals >= obs_s))) / float(n_perm_rows + 1)
    return out


def collect_own_expert_eval(wrapper, experts: dict, probe: dict, probes: dict, sname: str, block: int, t_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect exact FP32 own-task expert stream h_l and target diff on split sname."""
    layer = block - 5
    meta = probes["splits"][sname]
    own_ids = meta["global_indices"][meta["task_ids"] == t_idx]
    h_list, tgt_list = [], []
    with torch.no_grad():
        for part in probe["hb4"][:, own_ids].split(24, dim=1):
            h_l = sup.forward_to_block_ln2_fp32(wrapper, part.to(DEVICE), experts, t_idx, layer)
            tgt = sup.compute_target_diff_fp32(wrapper, h_l, experts, t_idx, layer)
            h_list.append(h_l.flatten(0, 1).cpu())
            tgt_list.append(tgt.flatten(0, 1).cpu())
    return torch.cat(h_list, dim=0), torch.cat(tgt_list, dim=0)


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t_start = time.time()

    cache_prov = {
        "probes_base_B567": verify_or_tag_cache(SLIM_ARTIFACTS_DIR / "probes_base_B567.pt", code_version="route_a_v1"),
        "precomp_1b": verify_or_tag_cache(SLIM_ARTIFACTS_DIR / "precomp_1b.pt", code_version="route_a_v1"),
    }
    probes = torch.load(SLIM_ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)
    precomp = torch.load(SLIM_ARTIFACTS_DIR / "precomp_1b.pt", map_location="cpu", weights_only=False)
    eps0_rms = float(precomp["eps0_rms"])

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    # Precompute view training tensors for all 9 modules
    view_cache: Dict[str, Dict[Tuple[int, int], dict]] = {"A": {}, "B": {}}
    own_val_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    own_aud_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for b in BLOCKS:
        for t_idx in range(3):
            view_cache["A"][(b, t_idx)] = prepare_module_view_data(probes, precomp, "train_fp_a", b, t_idx)
            view_cache["B"][(b, t_idx)] = prepare_module_view_data(probes, precomp, "train_fp_b", b, t_idx)
            own_val_cache[(b, t_idx)] = collect_own_expert_eval(wrapper, experts, probe, probes, "val_b_fp", b, t_idx)
            own_aud_cache[(b, t_idx)] = collect_own_expert_eval(wrapper, experts, probe, probes, "audit3_int", b, t_idx)

    tok_sub = probes["tok_sub_indices"]
    q_val_base = {b: probes["splits"]["val_b_fp"]["h"][b][:, tok_sub, :].reshape(-1, 768) for b in BLOCKS}
    q_aud_base = {b: probes["splits"]["audit3_int"]["h"][b][:, tok_sub, :].reshape(-1, 768) for b in BLOCKS}

    # Capacity K in {32, 64, 128} (beta_coh=0.0) & beta_coh=0.05 at K=64 on val_b_fp
    ablation_configs = [(32, 0.0), (64, 0.0), (128, 0.0), (64, 0.05)]
    ablation_results: Dict[str, dict] = {}
    fitted_store: Dict[str, dict] = {}

    for k_cap, beta_coh in ablation_configs:
        cfg_key = f"K{k_cap}_coh{beta_coh:.2f}"
        print(f"\n[G1 Ablation] Training {cfg_key} independently on View A & View B across 9 modules...", flush=True)
        fits_a, fits_b = {}, {}
        val_own_fvus, val_base_fvus, val_m2m = [], [], []
        n_effs, max_shares, ov_fracs, mean_ks, dup_rates = [], [], [], [], []

        for b in BLOCKS:
            for t_idx, task in enumerate(TASKS):
                th = precomp["thetas"][(b, t_idx)].to(DEVICE)
                ob = precomp["biases"][(b, t_idx)].to(DEVICE)

                fa = fit_module_factors(view_cache["A"][(b, t_idx)], k_cap, beta_coh, eps0_rms, seed=1000 + b * 10 + t_idx)
                fb = fit_module_factors(view_cache["B"][(b, t_idx)], k_cap, beta_coh, eps0_rms, seed=2000 + b * 10 + t_idx)
                fits_a[(b, t_idx)] = fa
                fits_b[(b, t_idx)] = fb

                h_own_v, tgt_own_v = own_val_cache[(b, t_idx)]
                ev_base = evaluate_module_fvu(fa, q_val_base[b], th, ob, eps0_rms)
                ev_own = evaluate_module_fvu(fa, h_own_v, th, ob, eps0_rms, y_true_override=tgt_own_v)
                m2m_v = compute_many_to_many_coverage(fa, fb, q_val_base[b], th, eps0_rms)

                val_base_fvus.append(ev_base["fvu_vs_stage1_rw"])
                val_own_fvus.append(ev_own["fvu_vs_true_expert"])
                val_m2m.append(m2m_v["s_m2m_obs"])
                n_effs.append(fa["n_eff"])
                max_shares.append(fa["max_energy_share"])
                ov_fracs.append(fa["overlap_prim_frac"])
                mean_ks.append(fa["mean_active_factors_per_prim"])
                dup_rates.append(fa["near_duplicate_rate"])

        ablation_results[cfg_key] = {
            "k_cap": k_cap,
            "beta_coh": beta_coh,
            "val_base_fvu_mean": round(float(np.mean(val_base_fvus)), 6),
            "val_own_expert_fvu_mean": round(float(np.mean(val_own_fvus)), 6),
            "val_own_expert_fvu_max": round(float(np.max(val_own_fvus)), 6),
            "val_s_m2m_ab_mean": round(float(np.mean(val_m2m)), 4),
            "mean_n_eff": round(float(np.mean(n_effs)), 2),
            "max_energy_share_worst": round(float(np.max(max_shares)), 5),
            "overlap_prim_frac_mean": round(float(np.mean(ov_fracs)), 4),
            "mean_active_factors_per_prim": round(float(np.mean(mean_ks)), 3),
            "near_duplicate_rate_max": round(float(np.max(dup_rates)), 5),
            "near_duplicate_rate_mean": round(float(np.mean(dup_rates)), 5),
        }
        fitted_store[cfg_key] = {"A": fits_a, "B": fits_b}
        print(
            f"  ==> {cfg_key}: own_FVU_max={ablation_results[cfg_key]['val_own_expert_fvu_max']:.5f} "
            f"S_M2M={ablation_results[cfg_key]['val_s_m2m_ab_mean']:.4f} "
            f"n_eff={ablation_results[cfg_key]['mean_n_eff']:.1f} "
            f"ov={100*ablation_results[cfg_key]['overlap_prim_frac_mean']:.1f}% "
            f"max_sh={ablation_results[cfg_key]['max_energy_share_worst']:.3f} "
            f"dup_max={ablation_results[cfg_key]['near_duplicate_rate_max']:.4f}",
            flush=True,
        )

    # Select smallest parsimonious config passing val_b_fp criteria
    cands_pass = [
        v for v in ablation_results.values()
        if v["val_own_expert_fvu_max"] <= 0.030
        and v["near_duplicate_rate_max"] <= 0.002
        and v["max_energy_share_worst"] <= 0.20
    ]
    if not cands_pass:
        cands_pass = [v for v in ablation_results.values() if v["val_own_expert_fvu_max"] <= 0.032]
    if not cands_pass:
        cands_pass = list(ablation_results.values())
    peak_m2m = max(v["val_s_m2m_ab_mean"] for v in cands_pass)
    near_peak = [v for v in cands_pass if v["val_s_m2m_ab_mean"] >= peak_m2m - 0.008]
    locked_row = min(near_peak, key=lambda v: (v["k_cap"], v["beta_coh"]))
    locked_key = f"K{locked_row['k_cap']}_coh{locked_row['beta_coh']:.2f}"
    print(f"\n[G1 Locked Config on val_b_fp]: {locked_key}", flush=True)

    # Blind audit3_int evaluation + 500 module-level row-permuted View-B null tests + 2,000 cluster bootstrap
    fits_a_sel = fitted_store[locked_key]["A"]
    fits_b_sel = fitted_store[locked_key]["B"]
    n_perm = 500
    n_boot = 2000

    audit_modules = {}
    null_mat = np.empty((9, n_perm), dtype=np.float64)
    obs_m2m_list = []
    aud_own_fvu_list, aud_own_rw_fvu_list, aud_base_fvu_list = [], [], []

    row_i = 0
    for b in BLOCKS:
        for t_idx, task in enumerate(TASKS):
            th = precomp["thetas"][(b, t_idx)].to(DEVICE)
            ob = precomp["biases"][(b, t_idx)].to(DEVICE)
            fa = fits_a_sel[(b, t_idx)]
            fb = fits_b_sel[(b, t_idx)]

            h_own_a, tgt_own_a = own_aud_cache[(b, t_idx)]
            ev_base = evaluate_module_fvu(fa, q_aud_base[b], th, ob, eps0_rms)
            ev_own = evaluate_module_fvu(fa, h_own_a, th, ob, eps0_rms, y_true_override=tgt_own_a)
            m2m_aud = compute_many_to_many_coverage(
                fa, fb, q_aud_base[b], th, eps0_rms, n_perm_rows=n_perm, perm_seed=4000 + b * 10 + t_idx
            )

            aud_base_fvu_list.append(ev_base["fvu_vs_stage1_rw"])
            aud_own_rw_fvu_list.append(ev_own["fvu_vs_stage1_rw"])
            aud_own_fvu_list.append(ev_own["fvu_vs_true_expert"])
            obs_m2m_list.append(m2m_aud["s_m2m_obs"])
            null_mat[row_i] = m2m_aud["null_vals"]
            row_i += 1

            mkey = f"B{b}_{task}"
            audit_modules[mkey] = {
                "n_active_prims_A": int(len(fa["act_idx"])),
                "n_active_prims_B": int(len(fb["act_idx"])),
                "n_eff_A": fa["n_eff"],
                "n_eff_B": fb["n_eff"],
                "max_energy_share_A": fa["max_energy_share"],
                "overlap_prim_frac_A": fa["overlap_prim_frac"],
                "mean_active_factors_per_prim_A": fa["mean_active_factors_per_prim"],
                "near_duplicate_rate_A": fa["near_duplicate_rate"],
                "audit_base_fvu_vs_rw": round(ev_base["fvu_vs_stage1_rw"], 6),
                "audit_own_fvu_vs_rw": round(ev_own["fvu_vs_stage1_rw"], 6),
                "audit_own_fvu_vs_true_expert": round(ev_own["fvu_vs_true_expert"], 6),
                "audit_s_m2m_obs": round(m2m_aud["s_m2m_obs"], 4),
                "audit_s_m2m_null_mean": round(m2m_aud["s_m2m_null_mean"], 4),
                "audit_s_m2m_excess": round(m2m_aud["s_m2m_obs"] - m2m_aud["s_m2m_null_mean"], 4),
                "perm_p_one_sided": round(m2m_aud["perm_p_one_sided"], 6),
            }
            print(
                f"  [G1 Audit {mkey}] own_FVU_rw={ev_own['fvu_vs_stage1_rw']:.5f} own_FVU_tru={ev_own['fvu_vs_true_expert']:.5f} "
                f"S_M2M={m2m_aud['s_m2m_obs']:.4f} vs null={m2m_aud['s_m2m_null_mean']:.4f} "
                f"p={m2m_aud['perm_p_one_sided']:.5f}",
                flush=True,
            )

    obs_macro = float(np.mean(obs_m2m_list))
    null_macro = null_mat.mean(axis=0)
    macro_perm_p = (1.0 + float(np.sum(null_macro >= obs_macro))) / float(n_perm + 1)
    mod_excess = np.array(obs_m2m_list) - null_mat.mean(axis=1)
    rng_b = np.random.default_rng(2026)
    boot_exc = [float(np.mean(mod_excess[rng_b.integers(0, 9, size=9)])) for _ in range(n_boot)]

    g1_passed = (
        max(aud_own_fvu_list) <= 0.030
        and max(aud_own_rw_fvu_list) <= 0.005
        and obs_macro > float(null_macro.mean())
        and macro_perm_p < 0.01
        and locked_row["max_energy_share_worst"] <= 0.25
    )

    # Free memory-heavy GPU tensors before saving clean factors artifact
    atomic_save(
        {
            "locked_key": locked_key,
            "k_cap": locked_row["k_cap"],
            "beta_coh": locked_row["beta_coh"],
            "eps0_rms": eps0_rms,
            "factors_A": fits_a_sel,
            "factors_B": fits_b_sel,
        },
        ARTIFACTS_DIR / "g1_factors.pt",
    )

    report = {
        "cache_provenance": cache_prov,
        "parameterization_note": "No redundant s_{i,m}; pi_{i,m}=Entmax15(Xi_{i,m}/0.30) >= 0 and gamma_{t,l,m} in R; decoupled alpha_ctx for context gating + 40-step static gamma polish; out_bias_phys isolated cleanly.",
        "val_b_fp_capacity_ablation": ablation_results,
        "locked_config": {"key": locked_key, "k_cap": locked_row["k_cap"], "beta_coh": locked_row["beta_coh"]},
        "audit3_int_summary": {
            "base_fvu_vs_rw_mean": round(float(np.mean(aud_base_fvu_list)), 6),
            "own_fvu_vs_rw_mean": round(float(np.mean(aud_own_rw_fvu_list)), 6),
            "own_fvu_vs_rw_max": round(float(np.max(aud_own_rw_fvu_list)), 6),
            "own_fvu_vs_true_expert_mean": round(float(np.mean(aud_own_fvu_list)), 6),
            "own_fvu_vs_true_expert_max": round(float(np.max(aud_own_fvu_list)), 6),
            "s_m2m_macro_obs": round(obs_macro, 4),
            "s_m2m_macro_null_mean": round(float(null_macro.mean()), 4),
            "s_m2m_excess_mean": round(float(mod_excess.mean()), 4),
            "module_cluster_bootstrap_95ci": [
                round(float(np.percentile(boot_exc, 2.5)), 4),
                round(float(np.percentile(boot_exc, 97.5)), 4),
            ],
            "macro_perm_p_one_sided": round(macro_perm_p, 6),
            "modules_beating_null_out_of_9": int(np.sum(mod_excess > 0)),
        },
        "audit3_int_per_module": audit_modules,
        "g1_passed": bool(g1_passed),
        "runtime_sec": round(time.time() - t_start, 2),
    }
    atomic_json(report, REPORTS_DIR / "g1_factor_discovery_report.json")
    print(f"[Gate G1] COMPLETE (g1_passed={g1_passed}) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
