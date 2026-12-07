import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from lorentz_ops_v3 import euc_shadow_cone_exact, lorentz_shadow_cone_exact, wendland_c2_from_dist_sq
from mhron31_net import MHRON31Net, _compute_pr
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_port_features


def _spearman_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    x64 = x.detach().reshape(-1).to(torch.float64)
    y64 = y.detach().reshape(-1).to(torch.float64)
    if x64.numel() < 2 or x64.std() == 0 or y64.std() == 0:
        return 0.0
    rx = torch.argsort(torch.argsort(x64)).to(torch.float64)
    ry = torch.argsort(torch.argsort(y64)).to(torch.float64)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx * rx).sum() * (ry * ry).sum())
    if float(denom.item()) < 1e-12:
        return 0.0
    return float(((rx * ry).sum() / denom).item())


def _auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """Exact AUROC via rank sum of concatenated [pos, neg] scores."""
    scores = torch.cat([pos.detach().reshape(-1).double(), neg.detach().reshape(-1).double()], dim=0)
    n_pos = int(pos.numel())
    n_neg = int(neg.numel())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(scores, stable=True)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, n_pos + n_neg + 1, device=scores.device, dtype=torch.float64)
    pos_rank_sum = float(ranks[:n_pos].sum().item())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


@torch.no_grad()
def _bisect_uniform_rho(net: MHRON31Net, target_pr: float, hi_bound: float = 16.0) -> float:
    """Bisect uniform scalar rho on eval_quad(128) subsample (::16) to match target median local_PR."""
    net.set_eval_quadrature(128)
    _, dirR_s, dirW_s, rR_s, rW_s, _, _, _, _ = net._raw_port_components(f=None, port_stride=16)
    pR_s = net._exp_o(dirR_s * rR_s.unsqueeze(-1))
    pW_s = net._exp_o(dirW_s * rW_s.unsqueeze(-1))
    z_q = net.quad_z.view(1, 1, -1, net.d)
    qw = net.quad_w.view(1, 1, -1)
    d2_port = torch.cat([net._dist_sq(pR_s.unsqueeze(2), z_q), net._dist_sq(pW_s.unsqueeze(2), z_q)], dim=0)

    lo, hi = 0.02, float(hi_bound)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        rho_t = torch.full((d2_port.shape[0], net.M_ch, 1), mid, device=d2_port.device, dtype=torch.float32)
        L_vals = wendland_c2_from_dist_sq(d2_port, rho_t)
        pr_med = float(_compute_pr(L_vals, qw).median().item())
        if pr_med < target_pr:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def calibrate_pair_rho_max(enc_visual, calib, native_feats, dir_init_mode: str, d_g: int) -> Dict[str, float]:
    """Principled rho_max(d_g) from actual PR=0.15, PR=0.20, and anti-collapse PR=0.45 cap across Lor/Euc."""
    stats = {}
    cand_caps = []
    for geom in ("lorentz", "euclidean"):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        net_tmp = MHRON31Net(
            enc_visual, calib, num_tasks=4, geom_dim=d_g, num_quad=128, geometry=geom,
            geom_v31=1, field_v31=1, r0_cone=0.5, mu_min=0.1,
            rho_max_v31=2.5, dir_init_mode=dir_init_mode, native_feats=native_feats, use_checkpoint=False,
        )
        r15 = _bisect_uniform_rho(net_tmp, 0.15, hi_bound=16.0)
        r20 = _bisect_uniform_rho(net_tmp, 0.20, hi_bound=16.0)
        r45 = _bisect_uniform_rho(net_tmp, 0.45, hi_bound=16.0)
        cand = min(max(1.8 * r15, r15 + 0.60), r45)
        cand_caps.append(cand)
        stats[geom] = {
            "rho_15": r15,
            "rho_20": r20,
            "rho_45_cap": r45,
            "diag_rho25_PR_med": float(net_tmp.collect_v31_geom_stats(TASKS_4)["local_PR"]["p50"]),
            "diag_rho25_c0_port": float(net_tmp.c0_port.item()),
        }
        del net_tmp
        torch.cuda.empty_cache()
    rho_max_cal = round(max(cand_caps), 2)
    stats["rho_max_cal"] = rho_max_cal
    return stats


@torch.no_grad()
def _cone_dag_stats(points: torch.Tensor, radii: torch.Tensor, geometry: str, r0_cone: float, seed: int = 0) -> dict:
    total = points.shape[0]
    n_sample = min(1024, total)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(total, generator=gen)[:n_sample].to(points.device)
    x = points[idx].double()
    r_sub = radii[idx].double()

    cone_fn = lorentz_shadow_cone_exact if geometry == "lorentz" else euc_shadow_cone_exact
    Adj = cone_fn(x.unsqueeze(1), x.unsqueeze(0), r0=r0_cone, eps_u=0.0) > 0
    Adj.fill_diagonal_(False)

    n_edges = int(Adj.sum().item())
    edge_density = float(n_edges) / float(max(n_sample * (n_sample - 1), 1))
    rows, cols = torch.where(Adj)
    frac_outward = float((r_sub[cols] > r_sub[rows]).float().mean().item()) if rows.numel() > 0 else 0.0

    eye = torch.eye(n_sample, dtype=torch.bool, device=points.device)
    Adj_f = Adj.float()
    trans_violations = int((((Adj_f @ Adj_f) > 0) & (~Adj) & (~eye)).sum().item())

    depth = torch.zeros(n_sample, dtype=torch.long, device=points.device)
    zeros_mat = torch.zeros((n_sample, n_sample), dtype=torch.long, device=points.device)
    converged = False
    for _ in range(n_sample):
        cand = torch.where(Adj, depth.unsqueeze(1) + 1, zeros_mat).max(dim=0).values
        new_depth = torch.maximum(depth, cand)
        if torch.equal(new_depth, depth):
            converged = True
            break
        depth = new_depth

    in_deg = Adj.sum(dim=0)
    out_deg = Adj.sum(dim=1)
    non_iso = (in_deg + out_deg) > 0
    return {
        "n_sample": n_sample,
        "edge_density": edge_density,
        "n_edges": n_edges,
        "frac_non_isolated": float(non_iso.float().mean().item()),
        "n_roots_all": int((in_deg == 0).sum().item()),
        "n_roots_active": int(((in_deg == 0) & (out_deg > 0)).sum().item()),
        "n_leaves_all": int((out_deg == 0).sum().item()),
        "n_leaves_active": int(((out_deg == 0) & (in_deg > 0)).sum().item()),
        "n_intermediate": int(((in_deg > 0) & (out_deg > 0)).sum().item()),
        "max_depth": int(depth.max().item()) if n_sample > 0 else 0,
        "trans_violations": trans_violations,
        "cyclic": not converged,
        "frac_edges_outward": frac_outward,
        "spearman_outdeg_r": _spearman_torch(out_deg.double(), r_sub),
    }


@torch.no_grad()
def _support_redundancy_stats(net: MHRON31Net, pR: torch.Tensor, seed: int = 101) -> dict:
    Q = net.quad_z.shape[0]
    pR_flat = pR.view(net.N * net.M_ch, net.d)
    rhoR_flat = net._port_aux["rhoR"].view(net.N * net.M_ch, 1)
    gR_flat = net._port_aux["gR"].view(net.N * net.M_ch, 1)

    total = pR_flat.shape[0]
    n_sub = min(2048, total)
    idx = torch.randperm(total, generator=torch.Generator(device="cpu").manual_seed(seed))[:n_sub].to(pR.device)
    ps = pR_flat[idx].unsqueeze(1)  # [2048, 1, d]
    rhos = rhoR_flat[idx]
    gs = gR_flat[idx]
    z_exp = net.quad_z.view(1, Q, net.d)
    qw = net.quad_w.view(1, Q)
    tau_cone = F.softplus(net.raw_tau_cone).clamp(0.06, 1.0)

    L = wendland_c2_from_dist_sq(net._dist_sq(ps, z_exp), rhos)
    mL = (L * qw).sum(dim=-1, keepdim=True).clamp_min(net.mu_min)
    Lhat = L / mL

    margin = net._cone_margin(ps, z_exp)
    H = net._cone_soft(ps, z_exp, tau_cone)
    mH = (H * qw).sum(dim=-1, keepdim=True).clamp_min(net.mu_min)
    Hhat = H / mH
    phi = (1.0 - gs) * Lhat + gs * Hhat

    sqrt_qw = torch.sqrt(qw)
    out = {}
    tri_r, tri_c = torch.triu_indices(n_sub, n_sub, offset=1, device=pR.device)
    for name, mat in (("phi_R", phi), ("Lhat_R", Lhat), ("Hhat_R", Hhat)):
        w_mat = mat * sqrt_qw
        G = (w_mat.t() @ w_mat).double()
        lam = torch.linalg.eigvalsh(G).clamp_min(0.0)
        s1 = float(lam.sum().item())
        s2 = float((lam * lam).sum().item())
        erank_pr = (s1 * s1) / max(s2, 1e-24)
        p_lam = lam / max(s1, 1e-24)
        ent = -float((p_lam * torch.log(p_lam.clamp_min(1e-24))).sum().item())
        erank_ent = math.exp(ent)

        w_norm = F.normalize(w_mat, p=2, dim=-1, eps=1e-12)
        cos_mat = w_norm @ w_norm.t()
        pairs = cos_mat[tri_r, tri_c]
        out[name] = {
            "erank_PR": erank_pr,
            "erank_entropy": erank_ent,
            "pair_cos_mean": float(pairs.mean().item()),
            "pair_cos_p50": float(pairs.median().item()),
            "pair_cos_p95": float(torch.quantile(pairs, 0.95).item()),
            "pair_frac_gt_08": float((pairs > 0.8).float().mean().item()),
        }
    return out


@torch.no_grad()
def build_native_coupling_benchmark(calib, device: torch.device, n_total: int = 409600, seed: int = 2026) -> dict:
    """
    Deterministic causal pair benchmark scored by exact operating-rank native couplings
    (|Gamma_res| + |Gamma_ov| + |Gamma_qk| across rank_res=16, rank_ov=8, rank_qk=8).
    """
    L, M, H = calib.L, calib.M, calib.H
    r_res = int(calib.rank_res)
    r_ov = min(8, int(calib.rank_ov))
    r_qk = min(8, int(calib.rank_qk))

    U_res = calib.U_res.to(device).float()
    V_res = calib.V_res.to(device).float()
    U_ov = calib.U_ov[:, :, :, :r_ov].to(device).float()
    V_ov = calib.V_ov[:, :, :, :r_ov].to(device).float()
    U_qk = calib.U_qk[:, :, :, :r_qk].to(device).float()
    V_qk = calib.V_qk[:, :, :, :r_qk].to(device).float()

    # Sample evenly over the 28 causal layer pairs (k < l)
    pairs_kl = [(k, l) for l in range(1, L) for k in range(l)]
    per_kl = n_total // len(pairs_kl)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    src_all, dst_all, scores_all = [], [], []
    for k, l in pairs_kl:
        src_m = torch.randint(0, M, (per_kl,), generator=gen, device="cpu").to(device)
        dst_m = torch.randint(0, M, (per_kl,), generator=gen, device="cpu").to(device)
        src_g = k * M + src_m
        dst_g = l * M + dst_m

        g_res = (U_res[l, k, dst_m] * V_res[l, k, src_m]).sum(dim=-1).abs()
        g_ov = torch.zeros(per_kl, device=device)
        g_qk = torch.zeros(per_kl, device=device)
        for m_blk in range(k + 1, l + 1):
            g_ov = g_ov + (U_ov[m_blk, :, dst_g] * V_ov[m_blk, :, src_g]).sum(dim=-1).abs().sum(dim=0)
            g_qk = g_qk + (U_qk[m_blk, :, dst_g] * V_qk[m_blk, :, src_g]).sum(dim=-1).abs().sum(dim=0)

        src_all.append(src_g)
        dst_all.append(dst_g)
        scores_all.append(g_res + g_ov + g_qk)

    src_cat = torch.cat(src_all, dim=0)
    dst_cat = torch.cat(dst_all, dim=0)
    sc_cat = torch.cat(scores_all, dim=0)

    n_top = min(4096, sc_cat.shape[0] // 100)
    top_idx = torch.topk(sc_cat, k=n_top, largest=True).indices
    perm = torch.randperm(sc_cat.shape[0], generator=torch.Generator(device="cpu").manual_seed(seed + 1))
    rnd_idx = perm[:n_top].to(device)
    sp_idx = perm[: min(32768, sc_cat.shape[0])].to(device)

    return {
        "top_src": src_cat[top_idx].cpu(),
        "top_dst": dst_cat[top_idx].cpu(),
        "rnd_src": src_cat[rnd_idx].cpu(),
        "rnd_dst": dst_cat[rnd_idx].cpu(),
        "sp_src": src_cat[sp_idx].cpu(),
        "sp_dst": dst_cat[sp_idx].cpu(),
        "sp_score": sc_cat[sp_idx].cpu(),
    }


@torch.no_grad()
def _native_preservation_stats(
    net: MHRON31Net,
    pR: torch.Tensor,
    pW: torch.Tensor,
    bench: dict,
    native_feats: dict,
) -> dict:
    dev = pR.device
    dirR = F.normalize(net._log_o(pR), p=2, dim=-1, eps=1e-12)  # [N, C, d]
    dirW = F.normalize(net._log_o(pW), p=2, dim=-1, eps=1e-12)

    def _pair_cos(dst_idx, src_idx):
        return (dirR[dst_idx] * dirW[src_idx]).sum(dim=-1).mean(dim=-1)

    top_src = bench["top_src"].to(dev)
    top_dst = bench["top_dst"].to(dev)
    rnd_src = bench["rnd_src"].to(dev)
    rnd_dst = bench["rnd_dst"].to(dev)
    sp_src = bench["sp_src"].to(dev)
    sp_dst = bench["sp_dst"].to(dev)
    sp_sc = bench["sp_score"].to(dev)

    cos_top = _pair_cos(top_dst, top_src)
    cos_rnd = _pair_cos(rnd_dst, rnd_src)
    cos_sp = _pair_cos(sp_dst, sp_src)

    # Support inner products <phi_dst^R, phi_src^W>_{nu_0} matched by channel
    geo = net.build_support_context(pR, pW)
    phiR = geo["phi_R"].view(net.N, net.M_ch, net.num_quad)
    phiW = geo["phi_W"].view(net.N, net.M_ch, net.num_quad)
    qw = net.quad_w.view(1, 1, net.num_quad)

    def _pair_sup(dst_idx, src_idx):
        return (phiR[dst_idx] * phiW[src_idx] * qw).sum(dim=-1).mean(dim=-1)

    sup_top = _pair_sup(top_dst, top_src)
    sup_rnd = _pair_sup(rnd_dst, rnd_src)

    # kNN Recall@32 comparing native 960-D e_R vs projected channel-0 direction dirR[:, 0]
    n_knn = 2048
    k_nn = 32
    idx_k = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(303))[:n_knn]
    eR_sub = F.normalize(native_feats["e_R"][idx_k].to(dev), p=2, dim=-1, eps=1e-12)
    dR_sub = dirR[idx_k.to(dev), 0]
    sim_nat = eR_sub @ eR_sub.t()
    sim_geo = dR_sub @ dR_sub.t()
    sim_nat.fill_diagonal_(-1e9)
    sim_geo.fill_diagonal_(-1e9)
    nn_nat = torch.topk(sim_nat, k=k_nn, dim=-1).indices
    nn_geo = torch.topk(sim_geo, k=k_nn, dim=-1).indices
    hits = (nn_geo.unsqueeze(-1) == nn_nat.unsqueeze(1)).any(dim=-1).float().mean().item()

    cum_var = native_feats["explained_var_cum"]
    idx_d = min(net.d, int(cum_var.shape[0])) - 1
    idx_5d = min(5 * net.d, int(cum_var.shape[0])) - 1

    sup_rnd_mean = float(sup_rnd.mean().item())
    sup_top_mean = float(sup_top.mean().item())
    return {
        "native_cum_var_dg": float(cum_var[idx_d].item()),
        "native_cum_var_5dg": float(cum_var[idx_5d].item()),
        "dir_cos_top1pct_mean": float(cos_top.mean().item()),
        "dir_cos_rand_mean": float(cos_rnd.mean().item()),
        "dir_cos_lift": float((cos_top.mean() - cos_rnd.mean()).item()),
        "dir_cos_auroc": _auroc(cos_top, cos_rnd),
        "support_ip_top1pct_mean": sup_top_mean,
        "support_ip_rand_mean": sup_rnd_mean,
        "support_ip_lift_ratio": sup_top_mean / max(sup_rnd_mean, 1e-12),
        "support_ip_auroc": _auroc(sup_top, sup_rnd),
        "spearman_native_score_vs_dir_cos": _spearman_torch(sp_sc, cos_sp),
        "knn_recall_at_32_ch0": float(hits),
    }


@torch.no_grad()
def _compute_mL_mH_stats(net: MHRON31Net, pR: torch.Tensor) -> Tuple[dict, dict, float, dict, dict]:
    Q = net.quad_z.shape[0]
    pR_b = pR.view(net.L, net.M, net.M_ch, net.d)
    rhoR_b = net._port_aux["rhoR"].view(net.L, net.M, net.M_ch, 1)
    z_exp = net.quad_z.view(1, 1, Q, net.d)
    qw = net.quad_w.view(1, 1, Q)
    tau_cone = F.softplus(net.raw_tau_cone).clamp(0.06, 1.0)
    mL_l, mH_l, cov_l, hit2_l, rins_rel_l = [], [], [], [], []
    old_mode = net.cone_tau_mode
    try:
        for l_idx in range(net.L):
            pr_l = pR_b[l_idx].unsqueeze(2)
            L_l = wendland_c2_from_dist_sq(net._dist_sq(pr_l, z_exp), rhoR_b[l_idx])
            mL_l.append((L_l * qw).sum(dim=-1))
            margin_l = net._cone_margin(pr_l, z_exp)
            inside_l = margin_l > 0.0
            cov_l.append(inside_l.float().mean(dim=-1))
            hit2_l.append(inside_l.sum(dim=-1) >= 2)
            net.cone_tau_mode = "abs"
            mH_l.append((net._cone_soft(pr_l, z_exp, tau_cone) * qw).sum(dim=-1))
            net.cone_tau_mode = "rel"
            H_rel = net._cone_soft(pr_l, z_exp, tau_cone)
            mH_rel = (H_rel * qw).sum(dim=-1)
            rins_rel_l.append((H_rel * inside_l.float() * qw).sum(dim=-1) / (mH_rel + 1e-12))
    finally:
        net.cone_tau_mode = old_mode

    mL_fl = torch.stack(mL_l, dim=0).reshape(-1)
    mH_fl = torch.stack(mH_l, dim=0).reshape(-1)
    cov_fl = torch.stack(cov_l, dim=0).reshape(-1)
    rins_rel_fl = torch.stack(rins_rel_l, dim=0).reshape(-1)
    hit2_frac = float(torch.stack(hit2_l, dim=0).float().mean().item())

    rR_fl = net._radius(pR).reshape(-1)
    order = torch.argsort(rR_fl)
    terc = {"inner_mid_outer": {}}
    for nm, ch_i in zip(("inner", "mid", "outer"), torch.tensor_split(order, 3)):
        terc["inner_mid_outer"][nm] = {
            "exact_cone_cov_mean": float(cov_fl[ch_i].mean().item()),
            "frac_hit_ge1": float((cov_fl[ch_i] > 0.0).float().mean().item()),
        }

    def _m_qs(t: torch.Tensor) -> dict:
        return {
            "p05": float(torch.quantile(t, 0.05).item()),
            "p50": float(t.median().item()),
            "p95": float(torch.quantile(t, 0.95).item()),
            "mean": float(t.mean().item()),
            "frac_below_mu_min": float((t < net.mu_min).float().mean().item()),
        }

    hits_fl = cov_fl > 0.0
    rins_rel_dict = {
        "p50": float(rins_rel_fl.median().item()),
        "p90": float(torch.quantile(rins_rel_fl, 0.90).item()),
        "hit_ge1_p50": float(rins_rel_fl[hits_fl].median().item()) if hits_fl.any() else 0.0,
        "mean": float(rins_rel_fl.mean().item()),
        "frac_gt_05": float((rins_rel_fl > 0.5).float().mean().item()),
    }
    terc["cov_p90"] = float(torch.quantile(cov_fl, 0.90).item())
    return _m_qs(mL_fl), _m_qs(mH_fl), hit2_frac, rins_rel_dict, terc


@torch.no_grad()
def _quad_convergence_stats(net: MHRON31Net, pR: torch.Tensor) -> dict:
    q_stats = {}
    deltas_q = {}
    for Q in (128, 256, 512):
        net.set_eval_quadrature(Q)
        st = net.collect_v31_geom_stats(active_tasks=TASKS_4)
        mL_s, mH_s, _, _, _ = _compute_mL_mH_stats(net, pR)
        q_stats[f"Q{Q}"] = {
            "local_PR_p50": st["local_PR"]["p50"],
            "mL_mean": mL_s["mean"],
            "mH_mean": mH_s["mean"],
            "exact_cone_cov_mean": st["exact_cone_cov"]["mean"],
            "frac_ports_hit_ge1": st["frac_ports_hit_ge1"],
            "R_inside_abs_p50": st["R_inside"]["p50"],
            "C_hier_R_mean": st["C_hier_R"]["mean"],
            "frac_no_effective_support": st["frac_no_effective_support"],
        }
        task_dws = []
        for tid in range(4):
            d1, d2, _ = net.forward_task_deltas(tid)
            task_dws.append(torch.cat([d1.reshape(-1), d2.reshape(-1)], dim=0))
        deltas_q[Q] = torch.stack(task_dws, dim=0)

    ref = deltas_q[512]
    ref_n = torch.linalg.norm(ref, dim=-1).clamp_min(1e-12)
    rel_128 = float((torch.linalg.norm(deltas_q[128] - ref, dim=-1) / ref_n).mean().item())
    rel_256 = float((torch.linalg.norm(deltas_q[256] - ref, dim=-1) / ref_n).mean().item())
    net.set_eval_quadrature(128)
    return {"by_Q": q_stats, "rel_dW_128_vs_512": rel_128, "rel_dW_256_vs_512": rel_256}


@torch.no_grad()
def evaluate_candidate(
    enc_visual,
    calib,
    native_feats: dict,
    bench: dict,
    geometry: str,
    dir_init_mode: str,
    d_g: int,
    rho_max_v31: float,
    run_quad_conv: bool = True,
) -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    net = MHRON31Net(
        enc_visual, calib, num_tasks=4, geom_dim=d_g, num_quad=128, geometry=geometry,
        geom_v31=1, field_v31=1, r0_cone=0.5, mu_min=0.1,
        rho_max_v31=rho_max_v31, dir_init_mode=dir_init_mode, native_feats=native_feats, use_checkpoint=False,
    )
    net.eval()
    net.set_eval_quadrature(128)

    # G-c0 sanity
    z_all, meta = net.sample_nodes(128, torch.Generator(device="cpu").manual_seed(2024), return_meta=True)
    cmask = meta["is_cone_port"]
    anc = net._exp_o(meta["anchor_v_a"][cmask])
    dst = z_all[64:][cmask]
    gc0_frac = float((net._cone_margin(anc, dst) > 0.0).float().mean().item())

    _, pR, pW = net.encode_ports()
    eta_all = net.encode_head_anchors()
    rR = net._radius(pR).reshape(-1)
    rW = net._radius(pW).reshape(-1)
    rH = net._radius(eta_all[:, 1:]).reshape(-1)
    r_min_all = float(min(rR.min().item(), rW.min().item(), rH.min().item()))

    stats = net.collect_v31_geom_stats(active_tasks=TASKS_4)
    mL_dict, mH_dict, hit2_frac, rins_rel_dict, terc_info = _compute_mL_mH_stats(net, pR)

    # Directional dispersion D_eff(dir) / d_g
    dirR = F.normalize(net._log_o(pR).reshape(-1, d_g), p=2, dim=-1, eps=1e-12)
    sig_u = (dirR.t() @ dirR).double() / float(dirR.shape[0])
    tr1 = float(torch.trace(sig_u).item())
    tr2 = float((sig_u * sig_u).sum().item())
    d_eff = (tr1 * tr1) / max(tr2, 1e-24)
    mean_dir_norm = float(dirR.mean(dim=0).norm().item())

    # Cone DAG (all ports & strict cross-neuron ch=0)
    dag_all = _cone_dag_stats(pR.view(net.N * net.M_ch, d_g), rR, geometry, net.r0_cone, seed=0)
    pR_ch0 = pR.view(net.N, net.M_ch, d_g)[:, 0, :]
    rR_ch0 = net._radius(pR_ch0).reshape(-1)
    dag_ch0 = _cone_dag_stats(pR_ch0, rR_ch0, geometry, net.r0_cone, seed=0)

    sup_red = _support_redundancy_stats(net, pR, seed=101)
    nat_pres = _native_preservation_stats(net, pR, pW, bench, native_feats)
    if run_quad_conv:
        q_conv = _quad_convergence_stats(net, pR)
    else:
        q_stats = {}
        for Q in (128, 512):
            net.set_eval_quadrature(Q)
            st_q = net.collect_v31_geom_stats(active_tasks=TASKS_4)
            mL_q, mH_q, _, _, _ = _compute_mL_mH_stats(net, pR)
            q_stats[f"Q{Q}"] = {
                "local_PR_p50": st_q["local_PR"]["p50"],
                "mL_mean": mL_q["mean"],
                "mH_mean": mH_q["mean"],
                "exact_cone_cov_mean": st_q["exact_cone_cov"]["mean"],
                "frac_ports_hit_ge1": st_q["frac_ports_hit_ge1"],
                "R_inside_abs_p50": st_q["R_inside"]["p50"],
                "R_inside_abs_hit_p50": st_q["R_inside"]["hit_ge1_p50"],
                "C_hier_R_mean": st_q["C_hier_R"]["mean"],
                "frac_no_effective_support": st_q["frac_no_effective_support"],
            }
        net.set_eval_quadrature(128)
        q_conv = {"by_Q": q_stats, "rel_dW_128_vs_512": None, "rel_dW_256_vs_512": None}

    res = {
        "geometry": geometry,
        "dir_init_mode": dir_init_mode,
        "geom_dim": d_g,
        "rho_max_v31": rho_max_v31,
        "c0_port": float(net.c0_port.item()),
        "c0_head": float(net.c0_head.item()),
        "sigma0": float(net.sigma0.item()),
        "gc0_frac_in_own_cone": gc0_frac,
        "min_geodesic_radius_all": r_min_all,
        "rad_R": stats["rad_R"],
        "rho_R": stats["rho_R"],
        "local_PR": stats["local_PR"],
        "mL": mL_dict,
        "mH": mH_dict,
        "frac_no_effective_support": stats["frac_no_effective_support"],
        "exact_cone_cov": {
            **stats["exact_cone_cov"],
            "p90": terc_info["cov_p90"],
            "terciles": terc_info["inner_mid_outer"],
        },
        "frac_ports_hit_ge1": stats["frac_ports_hit_ge1"],
        "frac_ports_hit_ge2": hit2_frac,
        "R_inside_abs": stats["R_inside"],
        "R_inside_rel_diag": rins_rel_dict,
        "C_hier_R": stats["C_hier_R"],
        "calling_field": stats["calling_field"],
        "dir_dispersion": {"D_eff": d_eff, "D_eff_ratio": d_eff / float(d_g), "mean_dir_norm": mean_dir_norm},
        "cone_dag_all_ports": dag_all,
        "cone_dag_cross_neuron_ch0": dag_ch0,
        "support_redundancy": sup_red,
        "native_preservation": nat_pres,
        "quad_convergence": q_conv,
    }
    del net
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/geom_screening_v31.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, _ = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    native_feats = build_or_load_native_port_features(enc.model.visual, calib)
    bench = build_native_coupling_benchmark(calib, device=device)
    print(f"[Screen] Built/loaded native feats & coupling benchmark in {time.perf_counter()-t0:.1f}s", flush=True)

    report = {
        "native_spectral_cum_var": {
            f"d{d}": float(native_feats["explained_var_cum"][d - 1].item()) for d in (2, 3, 4, 8, 10, 15, 16, 20, 32, 40, 160)
        },
        "rho_calibration": {},
        "candidates": {},
    }

    # 1. Sanity baseline (R2 current d=32 with rho_max=2.5)
    res_base = evaluate_candidate(enc.model.visual, calib, native_feats, bench, "lorentz", "current", 32, 2.5)
    report["candidates"]["baseline_current_d32_lorentz"] = res_base
    print(
        f"[baseline_current_d32_lorentz] PR_med={res_base['local_PR']['p50']:.4f} mL={res_base['mL']['mean']:.4f} "
        f"mH={res_base['mH']['mean']:.4f} ccov={res_base['exact_cone_cov']['mean']:.4f} hit={res_base['frac_ports_hit_ge1']:.4f} "
        f"Deff/d={res_base['dir_dispersion']['D_eff_ratio']:.3f} auroc_dir={res_base['native_preservation']['dir_cos_auroc']:.3f}",
        flush=True,
    )

    # 2. Screen matrix: {random, native_pca, native_bal} x {2, 3, 4, 8, 32} x {lorentz, euclidean}
    for mode in ("random", "native_pca", "native_bal"):
        for d_g in (2, 3, 4, 8, 32):
            pair_key = f"{mode}_d{d_g}"
            cal_info = calibrate_pair_rho_max(enc.model.visual, calib, native_feats, mode, d_g)
            report["rho_calibration"][pair_key] = cal_info
            rho_max_cal = cal_info["rho_max_cal"]
            for geom in ("lorentz", "euclidean"):
                cname = f"{pair_key}_{geom}"
                r = evaluate_candidate(enc.model.visual, calib, native_feats, bench, geom, mode, d_g, rho_max_cal)
                report["candidates"][cname] = r
                dag0 = r["cone_dag_cross_neuron_ch0"]
                nat = r["native_preservation"]
                sr = r["support_redundancy"]["phi_R"]
                print(
                    f"[{cname:24s}] rho_cal={rho_max_cal:.2f} PR={r['local_PR']['p50']:.4f} mL={r['mL']['mean']:.4f} "
                    f"mH={r['mH']['mean']:.4f} empty={r['frac_no_effective_support']:.3f} ccov={r['exact_cone_cov']['mean']:.4f} "
                    f"hit1={r['frac_ports_hit_ge1']:.4f} R_in={r['R_inside_abs']['p50']:.3f} | "
                    f"DAG0(e={dag0['n_edges']},d={dag0['max_depth']},int={dag0['n_intermediate']},v={dag0['trans_violations']}) | "
                    f"Deff/d={r['dir_dispersion']['D_eff_ratio']:.3f} erank={sr['erank_PR']:.1f} cos={sr['pair_cos_mean']:.3f} | "
                    f"auroc={nat['dir_cos_auroc']:.3f} sp={nat['spearman_native_score_vs_dir_cos']:+.3f} knn={nat['knn_recall_at_32_ch0']:.3f} | "
                    f"dW128={r['quad_convergence']['rel_dW_128_vs_512']:.3f}",
                    flush=True,
                )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(f"SCREEN_DONE in {time.perf_counter()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
