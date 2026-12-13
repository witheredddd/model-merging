"""MHRON V8.0 Stage II — Gate G2: Multi-Resolution Functional Fingerprint & Shared Lorentz-64D Space.

Reads verified overlapping RW factors from Gate G1 (refuses execution unless g1_passed == True).
Encodes all factors across {B5, B6, B7} and {MNIST, Cars, DTD} through a single shared Lorentz-64D
encoder (kappa = -1, zero Task-ID, zero Layer-ID) preserving both actual-layer input h_l and shared B4
context h_B4, trained on:
  L = L_intra + lam_inter * L_inter   (lam_intra = 1.0, lam_inter = 0.25)
with 3x3 (energy tertile x firing-rate tertile) matched negative slates, 3 seeds (2026, 2027, 2028),
an intra-only ablation (lam_inter = 0.0), and blind evaluation on audit3_int.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_slim import ARTIFACTS_DIR as SLIM_ARTIFACTS_DIR
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import ResBlock, exp_origin, log_origin, lorentz_dist_sq, lorentz_dist_sq_matrix
from stage2_final import ARTIFACTS_DIR, REPORTS_DIR
from stage2_v80.data_splits import BLOCKS, DEVICE, TASKS, atomic_json, atomic_save, load_experts, load_v71_probe

R_MAX = 8.0
TAU_A = 0.08
TAU_H = 1.0
SEEDS = (2026, 2027, 2028)


class LorentzFactorEncoder(nn.Module):
    """Shared Layer/Task-blind Identity Encoder -> Lorentz H^64 (kappa = -1)."""

    def __init__(self, even_dim: int = 5155, n_phi: int = 128, d_model: int = 768, lat_dim: int = 64):
        super().__init__()
        self.lat_dim = lat_dim
        self.register_buffer("even_mean", torch.zeros(even_dim))
        self.register_buffer("even_std", torch.ones(even_dim))
        self.op_scale = math.sqrt(float(n_phi * d_model))

        self.even_tower = nn.Sequential(
            nn.Linear(even_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            nn.Linear(512, 256),
        )
        # Strictly even-symmetrized cross-operator tower
        self.op_col = nn.Linear(d_model, 128, bias=False)
        self.op_row = nn.Linear(n_phi, 32, bias=False)
        self.op_mlp = nn.Sequential(
            nn.Linear(32 * 128, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            nn.Linear(512, 256),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.SiLU(),
            ResBlock(256),
            nn.Linear(256, lat_dim),
        )
        nn.init.normal_(self.fusion[-1].weight, std=0.02)
        nn.init.zeros_(self.fusion[-1].bias)

    def set_even_stats(self, x_even: torch.Tensor) -> None:
        mu = x_even.mean(dim=0)
        sd = x_even.std(dim=0).clamp_min(1e-4)
        self.even_mean.copy_(mu.to(self.even_mean.device))
        self.even_std.copy_(sd.to(self.even_std.device))

    def _op_branch(self, s_hat: torch.Tensor) -> torch.Tensor:
        # s_hat: [B, 128, 768] -> column mix -> row mix -> [B, 4096]
        h = F.silu(self.op_col(s_hat * self.op_scale))  # [B, 128, 128]
        h = F.silu(self.op_row(h.transpose(1, 2)))       # [B, 128, 32]
        return self.op_mlp(h.flatten(1))

    def forward_tangent(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        x_norm = (x_even - self.even_mean) / self.even_std
        h_even = self.even_tower(x_norm)
        h_op = 0.5 * (self._op_branch(s_hat) + self._op_branch(-s_hat))
        v_raw = self.fusion(torch.cat((h_even, h_op), dim=1))
        norm = v_raw.norm(dim=-1, keepdim=True)
        return v_raw * (R_MAX * torch.tanh(norm / R_MAX)) / norm.clamp_min(1e-12)

    def encode(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        return exp_origin(self.forward_tangent(x_even, s_hat))


def build_active_factor_catalog(g1_ckpt: dict) -> List[dict]:
    """Flatten View-A active factors (p_bar >= 1e-4) across B5, B6, B7 x MNIST, Cars, DTD."""
    catalog: List[dict] = []
    fits_a = g1_ckpt["factors_A"]
    for b in BLOCKS:
        for t_idx, task in enumerate(TASKS):
            fa = fits_a[(b, t_idx)]
            act_idx = fa["act_idx"]
            pi = fa["pi"]
            gamma = fa["gamma"]
            p_bar = fa["p_bar"]
            active_ms = torch.where(p_bar >= 1e-4)[0].tolist()
            for m in active_ms:
                pi_col = pi[:, m]
                keep = pi_col > 1e-5
                if not keep.any():
                    continue
                catalog.append({
                    "fid": len(catalog),
                    "block": int(b),
                    "layer": int(b - 5),
                    "task": task,
                    "task_idx": int(t_idx),
                    "local_factor_idx": int(m),
                    "prim_ids": act_idx[keep].clone(),
                    "prim_weights": pi_col[keep].clone(),
                    "gamma": float(gamma[m]),
                    "p_bar": float(p_bar[m]),
                })
    return catalog


@torch.no_grad()
def fit_multires_projection_bases(
    probes: dict,
    probe: dict,
    precomp: dict,
) -> dict:
    """
    Fit global standardization & top-64 SVD bases strictly on train_fp_a:
      - P_in [768, 64] on stacked actual-layer states h_l (B5, B6, B7)
      - P_ctx [768, 64] on shared B4 states h_B4
      - U_out [768, 64] on Stage-I RW block residual outputs across B5, B6, B7
    Logs exact cumulative variance ratio captured by each 64-D basis.
    """
    print("[Gate G2] Fitting 64-D multi-resolution SVD bases strictly on train_fp_a...", flush=True)
    tok_sub = probes["tok_sub_indices"]
    meta_a = probes["splits"]["train_fp_a"]

    # 1) Actual layer inputs stacked across B5, B6, B7
    h_in_all = torch.cat([meta_a["h"][b][:, tok_sub, :].reshape(-1, 768) for b in BLOCKS], dim=0).float()
    mu_in = h_in_all.mean(dim=0)
    sd_in = h_in_all.std(dim=0).clamp_min(1e-5)
    h_in_n = (h_in_all - mu_in) / sd_in
    h_in_c = h_in_n - h_in_n.mean(dim=0, keepdim=True)
    cov_in = (h_in_c.T @ h_in_c).double() / float(len(h_in_c))
    ev_in, vec_in = torch.linalg.eigh(cov_in)
    ev_in = ev_in.flip(0).clamp_min(0.0)
    P_in = vec_in[:, -64:].flip(dims=[1]).float()
    var_in = float(ev_in[:64].sum() / ev_in.sum().clamp_min(1e-12))

    # 2) Shared B4 states aligned identically to probes (global_indices x tok_sub)
    hb4_a = probe["hb4"][tok_sub][:, meta_a["global_indices"]].permute(1, 0, 2).reshape(-1, 768).float()
    mu_b4 = hb4_a.mean(dim=0)
    sd_b4 = hb4_a.std(dim=0).clamp_min(1e-5)
    hb4_n = (hb4_a - mu_b4) / sd_b4
    hb4_c = hb4_n - hb4_n.mean(dim=0, keepdim=True)
    cov_b4 = (hb4_c.T @ hb4_c).double() / float(len(hb4_c))
    ev_b4, vec_b4 = torch.linalg.eigh(cov_b4)
    ev_b4 = ev_b4.flip(0).clamp_min(0.0)
    P_ctx = vec_b4[:, -64:].flip(dims=[1]).float()
    var_b4 = float(ev_b4[:64].sum() / ev_b4.sum().clamp_min(1e-12))

    # 3) Residual stream Stage-I outputs stacked across B5, B6, B7 (strided 1/4 tokens for compact cov)
    y_cov = torch.zeros((768, 768), dtype=torch.float64, device=DEVICE)
    y_cnt = 0
    for b in BLOCKS:
        hb = meta_a["h"][b][:, tok_sub, :].reshape(-1, 768)[::4].float().to(DEVICE)
        for t_idx in range(3):
            th = precomp["thetas"][(b, t_idx)].to(DEVICE)
            y_t = activate_phys(hb, th) @ th[:, 770:]
            yc = (y_t - y_t.mean(dim=0, keepdim=True)).double()
            y_cov.addmm_(yc.T, yc)
            y_cnt += len(yc)
    y_cov /= float(max(y_cnt, 1))
    ev_out, vec_out = torch.linalg.eigh(y_cov.cpu())
    ev_out = ev_out.flip(0).clamp_min(0.0)
    U_out = vec_out[:, -64:].flip(dims=[1]).float()
    var_out = float(ev_out[:64].sum() / ev_out.sum().clamp_min(1e-12))

    print(
        f"  Variance captured by 64D bases: P_in={100*var_in:.2f}% | P_ctx(B4)={100*var_b4:.2f}% | U_out={100*var_out:.2f}%",
        flush=True,
    )
    return {
        "mu_in": mu_in,
        "sd_in": sd_in,
        "P_in": P_in,
        "mu_b4": mu_b4,
        "sd_b4": sd_b4,
        "P_ctx": P_ctx,
        "U_out": U_out,
        "variance_retained": {
            "P_in_64": round(var_in, 5),
            "P_ctx_B4_64": round(var_b4, 5),
            "U_out_64": round(var_out, 5),
        },
    }


@torch.no_grad()
def compute_split_fingerprints_and_affinities(
    sname: str,
    catalog: List[dict],
    probes: dict,
    probe: dict,
    precomp: dict,
    bases: dict,
    eps0_rms: float,
    eps0_s: float = None,
) -> dict:
    """
    Compute exact multi-resolution fingerprints (x_even [N_F, 5155], s_hat [N_F, 128, 768])
    and exact unsigned similarity matrices (S_resp, S_activation, S_write) on split sname.
    """
    t0 = time.time()
    n_f = len(catalog)
    tok_sub = probes["tok_sub_indices"]
    meta = probes["splits"][sname]
    n_img = len(meta["global_indices"])
    n_sub = int(len(tok_sub))
    n_tok = n_img * n_sub

    mu_in = bases["mu_in"].to(DEVICE)
    sd_in = bases["sd_in"].to(DEVICE)
    P_in = bases["P_in"].to(DEVICE)
    mu_b4 = bases["mu_b4"].to(DEVICE)
    sd_b4 = bases["sd_b4"].to(DEVICE)
    P_ctx = bases["P_ctx"].to(DEVICE)
    U_out = bases["U_out"].to(DEVICE)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    hb4_flat = probe["hb4"][tok_sub][:, meta["global_indices"]].permute(1, 0, 2).reshape(n_tok, 768).float().to(DEVICE)
    hb4_tilde = (hb4_flat - mu_b4) / sd_b4
    phi_ctx = F.silu(hb4_tilde @ P_ctx)  # [N_tok, 64]

    x_even = torch.empty((n_f, 5155), dtype=torch.float32)
    s_raw = torch.empty((n_f, 128, 768), dtype=torch.float32)
    rms_vec = torch.empty(n_f, dtype=torch.float32)
    rate_vec = torch.empty(n_f, dtype=torch.float32)

    # Buffers for exact pairwise similarities across ALL factors (intra & inter)
    e_tok_mat = torch.empty((n_f, n_tok), dtype=torch.float32)
    e_img_mat = torch.empty((n_f, n_img), dtype=torch.float32)
    g_hat_list = torch.empty((n_f, 768, 768), dtype=torch.float16)  # ~1.3 GB max CPU

    # Group catalog by (block, task_idx) to evaluate fast without redundant A computations
    mod_to_fids: Dict[Tuple[int, int], List[int]] = {(b, t): [] for b in BLOCKS for t in range(3)}
    for item in catalog:
        mod_to_fids[(item["block"], item["task_idx"])].append(item["fid"])

    y_gram_resp = torch.zeros((n_f, n_f), dtype=torch.float32, device=DEVICE)

    # First pass per block: compute fingerprints, e_tok, e_img, g_hat, and intra/inter S_resp by streaming Y blocks
    # Cache h_in per block briefly
    for b in BLOCKS:
        h_l = meta["h"][b][:, tok_sub, :].reshape(n_tok, 768).float().to(DEVICE)
        h_tilde = (h_l - mu_in) / sd_in
        phi_in = F.silu(h_tilde @ P_in)
        phi = torch.cat((phi_in, phi_ctx), dim=1)  # [N_tok, 128]

        for t_idx in range(3):
            fids = mod_to_fids[(b, t_idx)]
            if not fids:
                continue
            th = precomp["thetas"][(b, t_idx)].to(DEVICE)
            a_full = activate_phys(h_l, th)
            w_full = th[:, 770:]

            # Process in sub-batches of 16 factors to keep VRAM tiny
            for f0 in range(0, len(fids), 16):
                f_sub = fids[f0 : f0 + 16]
                for fid in f_sub:
                    item = catalog[fid]
                    pids = item["prim_ids"].to(DEVICE)
                    pw = item["prim_weights"].to(DEVICE) * item["gamma"]
                    y_c = (a_full[:, pids] * pw[None, :]) @ w_full[pids]  # [N_tok, 768]

                    e_n = y_c.norm(dim=1)  # [N_tok]
                    e_sum = e_n.sum().clamp_min(1e-12)
                    m_in_1 = (e_n[:, None] * h_tilde).sum(dim=0) / e_sum
                    diff_h = h_tilde - m_in_1[None, :]
                    m_in_2 = (e_n[:, None] * (diff_h * diff_h)).sum(dim=0) / e_sum
                    m_ctx = (e_n[:, None] * hb4_tilde).sum(dim=0) / e_sum

                    g_mat = y_c.T @ y_c
                    g_frob = g_mat.norm().clamp_min(1e-12)
                    g_hat = g_mat / g_frob
                    g_proj = U_out.T @ g_hat @ U_out
                    g_write = torch.cat((g_proj[tri_r, tri_c], g_hat.diagonal()), dim=0)  # [2848]

                    rms_val = float((e_n.square().mean()).sqrt())
                    fire_rate = float((e_n > 1e-12).float().mean())
                    cls_e = e_n.view(n_img, n_sub)[:, 0]
                    cls_rms = float((cls_e.square().mean()).sqrt())
                    eta = torch.tensor(
                        [math.log(rms_val + 1e-8), fire_rate, cls_rms / (rms_val + 1e-6)],
                        device=DEVICE,
                        dtype=torch.float32,
                    )

                    x_even[fid] = torch.cat((m_in_1, m_in_2, m_ctx, g_write, eta), dim=0).cpu()
                    s_raw[fid] = ((phi.T @ y_c) / float(n_tok)).cpu()
                    rms_vec[fid] = rms_val
                    rate_vec[fid] = fire_rate

                    e_tok_mat[fid] = e_n.cpu()
                    e_img_mat[fid] = e_n.view(n_img, n_sub).norm(dim=1).cpu()
                    g_hat_list[fid] = g_hat.half().cpu()

    if eps0_s is None:
        eps0_s = float(1e-3 * s_raw.flatten(1).norm(dim=1).median().clamp_min(1e-6))
    s_hat = s_raw / (s_raw.flatten(1).norm(dim=1)[:, None, None] + eps0_s)

    # Exact S_activation & S_write
    et_d = F.normalize(e_tok_mat.to(DEVICE), dim=1)
    ei_d = F.normalize(e_img_mat.to(DEVICE), dim=1)
    s_act = (0.5 * (et_d @ et_d.T) + 0.5 * (ei_d @ ei_d.T)).clamp(0.0, 1.0).cpu()

    g_flat = g_hat_list.view(n_f, -1)
    s_write = torch.empty((n_f, n_f), dtype=torch.float32)
    for r0 in range(0, n_f, 128):
        r1 = min(n_f, r0 + 128)
        gr = g_flat[r0:r1].float().to(DEVICE)
        for c0 in range(r0, n_f, 128):
            c1 = min(n_f, c0 + 128)
            gc_t = g_flat[c0:c1].float().to(DEVICE)
            block_ip = (gr @ gc_t.T).clamp_min(0.0).sqrt().clamp_max(1.0).cpu()
            s_write[r0:r1, c0:c1] = block_ip
            if r0 != c0:
                s_write[c0:c1, r0:r1] = block_ip.T
    s_write.fill_diagonal_(1.0)

    # Exact S_resp by streaming factor chunks in token batches [1024]
    y_norm_sq = torch.zeros(n_f, dtype=torch.float32, device=DEVICE)
    a_blk_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    for b in BLOCKS:
        h_l = meta["h"][b][:, tok_sub, :].reshape(n_tok, 768).float().to(DEVICE)
        for t_idx in range(3):
            if mod_to_fids[(b, t_idx)]:
                a_blk_cache[(b, t_idx)] = activate_phys(h_l, precomp["thetas"][(b, t_idx)].to(DEVICE)).cpu()

    tok_chunk = 1024
    for p0 in range(0, n_tok, tok_chunk):
        p1 = min(n_tok, p0 + tok_chunk)
        tc = p1 - p0
        y_all_c = torch.empty((n_f, tc * 768), device=DEVICE, dtype=torch.float16)
        for b in BLOCKS:
            for t_idx in range(3):
                fids = mod_to_fids[(b, t_idx)]
                if not fids:
                    continue
                ac = a_blk_cache[(b, t_idx)][p0:p1].to(DEVICE)
                wf = precomp["thetas"][(b, t_idx)][:, 770:].to(DEVICE)
                for fid in fids:
                    item = catalog[fid]
                    pids = item["prim_ids"].to(DEVICE)
                    pw = item["prim_weights"].to(DEVICE) * item["gamma"]
                    yc = (ac[:, pids] * pw[None, :]) @ wf[pids]
                    y_all_c[fid] = yc.reshape(-1).half()
        y_f32 = y_all_c.float()
        y_gram_resp.addmm_(y_f32, y_f32.T)
        y_norm_sq += y_f32.square().sum(dim=1)

    rn = y_norm_sq.clamp_min(0.0).sqrt()
    denom_r = rn[:, None] * rn[None, :] + (eps0_rms ** 2) * float(n_tok)
    s_resp = (y_gram_resp.abs() / denom_r).clamp(0.0, 1.0).cpu()
    s_resp.fill_diagonal_(1.0)
    del a_blk_cache, y_gram_resp
    torch.cuda.empty_cache()

    print(f"  [G2 {sname}] {n_f} factors fingerprinted + 3 similarity matrices in {time.time() - t0:.1f}s", flush=True)
    return {
        "x_even": x_even,
        "s_hat": s_hat,
        "eps0_s": eps0_s,
        "rms": rms_vec,
        "fire_rate": rate_vec,
        "s_resp": s_resp,
        "s_act": s_act,
        "s_write": s_write,
    }


def compute_view_ab_similarity_diagnostics(
    comp_a: dict,
    comp_b: dict,
    layers: np.ndarray,
) -> dict:
    """
    Report (S_resp, S_activation, S_write) View-A <-> View-B Spearman reproducibility and quantiles
    separately for intra-layer and inter-layer factor pairs, determining principled inter-layer weights.
    """
    n_f = len(layers)
    rr, cc = np.triu_indices(n_f, k=1)
    same_l = layers[rr] == layers[cc]
    diff_l = ~same_l

    rng = np.random.default_rng(2026)
    sub_intra = np.where(same_l)[0]
    if len(sub_intra) > 60000:
        sub_intra = rng.choice(sub_intra, size=60000, replace=False)
    sub_inter = np.where(diff_l)[0]
    if len(sub_inter) > 60000:
        sub_inter = rng.choice(sub_inter, size=60000, replace=False)

    out = {"intra_layer": {}, "inter_layer": {}}
    for label, sub in (("intra_layer", sub_intra), ("inter_layer", sub_inter)):
        ri, ci = rr[sub], cc[sub]
        for key in ("s_resp", "s_act", "s_write"):
            va = comp_a[key].numpy()[ri, ci]
            vb = comp_b[key].numpy()[ri, ci]
            rho, _ = stats.spearmanr(va, vb)
            out[label][key] = {
                "view_ab_spearman": round(float(rho), 4),
                "mean_A": round(float(va.mean()), 4),
                "q50_A": round(float(np.quantile(va, 0.50)), 4),
                "q90_A": round(float(np.quantile(va, 0.90)), 4),
                "q95_A": round(float(np.quantile(va, 0.95)), 4),
            }

    # Inter-layer affinity weights: proportional to positive A<->B reproducibility (drop S_resp if < 0.25)
    rho_r = out["inter_layer"]["s_resp"]["view_ab_spearman"]
    rho_a = out["inter_layer"]["s_act"]["view_ab_spearman"]
    rho_w = out["inter_layer"]["s_write"]["view_ab_spearman"]
    if rho_r < 0.25:
        w_inter = {"s_resp": 0.0, "s_act": 0.5, "s_write": 0.5}
        rationale = (
            f"inter_layer View A<->B Spearman(S_resp)={rho_r:.3f} < 0.25 across shifted residual streams; "
            "dropped S_resp in A_inter and used 0.5*S_activation + 0.5*S_write."
        )
    else:
        raw_w = np.array([max(rho_r, 0.0), max(rho_a, 0.0), max(rho_w, 0.0)], dtype=np.float64)
        raw_w /= max(raw_w.sum(), 1e-12)
        w_inter = {"s_resp": round(float(raw_w[0]), 4), "s_act": round(float(raw_w[1]), 4), "s_write": round(float(raw_w[2]), 4)}
        rationale = "Weights normalized proportionally to positive View A<->B Spearman reproducibility across residual streams."
    out["inter_affinity_weights"] = w_inter
    out["inter_affinity_rationale"] = rationale
    out["note"] = "Inter-layer similarity measures shared residual-stream functional similarity only, NOT causal inheritance."
    return out


def assign_3x3_cells(rms_vals: np.ndarray, rate_vals: np.ndarray) -> np.ndarray:
    def tert(x):
        q1, q2 = np.quantile(x, [1.0 / 3.0, 2.0 / 3.0])
        out = np.zeros(len(x), dtype=np.int64)
        out[x > q1] = 1
        out[x > q2] = 2
        return out
    return tert(rms_vals) * 3 + tert(rate_vals)


def build_intra_and_inter_slates(
    comp_a: dict,
    comp_b: dict,
    comp_ref: dict,
    layers: np.ndarray,
    w_inter: dict,
    seed: int,
    q_act_90: float = None,
    q_write_90: float = None,
) -> dict:
    """
    Build closed-form softmax targets p(b|a) = softmax(A_ab / tau_A) on 3x3 matched candidate slates:
      - Intra-layer C_intra(a) [48]: 12 top, 12 medium, 16 same-3x3-cell low-aff negs, 8 global low-aff negs
      - Inter-layer C_inter^{(l2)}(a) [32]: dual-view high-confidence positives P^+ + 3x3-matched negatives (omega_a=0 if P^+ empty)
    """
    n_f = len(layers)
    rng = np.random.default_rng(seed)

    a_intra = ((comp_ref["s_resp"] + comp_ref["s_act"] + comp_ref["s_write"]) / 3.0).numpy()
    a_inter = (
        w_inter["s_resp"] * comp_ref["s_resp"]
        + w_inter["s_act"] * comp_ref["s_act"]
        + w_inter["s_write"] * comp_ref["s_write"]
    ).numpy()

    cells = assign_3x3_cells(comp_ref["rms"].numpy(), comp_ref["fire_rate"].numpy())

    # Inter-layer 90th-percentile thresholds on dual-view min(View A, View B) if not passed
    if q_act_90 is None or q_write_90 is None:
        rr, cc = np.triu_indices(n_f, k=1)
        diff_m = layers[rr] != layers[cc]
        min_act_inter = np.minimum(comp_a["s_act"].numpy(), comp_b["s_act"].numpy())[rr[diff_m], cc[diff_m]]
        min_write_inter = np.minimum(comp_a["s_write"].numpy(), comp_b["s_write"].numpy())[rr[diff_m], cc[diff_m]]
        q_act_90 = float(np.quantile(min_act_inter, 0.90))
        q_write_90 = float(np.quantile(min_write_inter, 0.90))

    min_act_mat = np.minimum(comp_a["s_act"].numpy(), comp_b["s_act"].numpy())
    min_write_mat = np.minimum(comp_a["s_write"].numpy(), comp_b["s_write"].numpy())

    intra_cand = np.zeros((n_f, 48), dtype=np.int64)
    intra_p = np.zeros((n_f, 48), dtype=np.float32)

    for a in range(n_f):
        same = np.where((layers == layers[a]) & (np.arange(n_f) != a))[0]
        row_a = a_intra[a, same]
        ord_s = same[np.argsort(-row_a)]
        pos12 = ord_s[:12]
        med_pool = ord_s[12 : min(len(ord_s) // 2, 72)]
        med_pick = med_pool[np.linspace(0, len(med_pool) - 1, 12, dtype=int)] if len(med_pool) >= 12 else ord_s[12:24]

        used = set(pos12.tolist()) | set(med_pick.tolist())
        low_pool = np.array([x for x in ord_s[len(ord_s) // 2 :] if int(x) not in used], dtype=np.int64)
        same_cell_low = low_pool[cells[low_pool] == cells[a]]
        if len(same_cell_low) >= 16:
            neg_cell = rng.choice(same_cell_low, size=16, replace=False)
        else:
            rem_pool = np.array([x for x in low_pool if int(x) not in set(same_cell_low.tolist())], dtype=np.int64)
            pad_n = 16 - len(same_cell_low)
            neg_cell = np.concatenate((same_cell_low, rng.choice(rem_pool, size=pad_n, replace=len(rem_pool) < pad_n)))

        rem_global = np.array([x for x in low_pool if int(x) not in set(neg_cell.tolist())], dtype=np.int64)
        neg_glob = rng.choice(rem_global, size=8, replace=len(rem_global) < 8)
        cand_row = np.concatenate((pos12, med_pick, neg_cell, neg_glob))
        intra_cand[a] = cand_row
        aff_row = torch.tensor(a_intra[a, cand_row], dtype=torch.float32)
        intra_p[a] = F.softmax(aff_row / TAU_A, dim=0).numpy()

    # Inter-layer pairs (a, l2) with l2 != layers[a]
    inter_anc, inter_cand, inter_p, inter_w = [], [], [], []
    all_cands_by_l = {l: np.where(layers == l)[0] for l in (0, 1, 2)}

    for a in range(n_f):
        for l2 in (0, 1, 2):
            if l2 == layers[a]:
                continue
            pool2 = all_cands_by_l[l2]
            pos_mask = (min_act_mat[a, pool2] >= q_act_90) & (min_write_mat[a, pool2] >= q_write_90)
            pos_ids = pool2[pos_mask]
            if len(pos_ids) == 0:
                continue
            pos_ord = pos_ids[np.argsort(-a_inter[a, pos_ids])][:8]
            neg_pool = pool2[~pos_mask]
            # Sort low affinity
            neg_low = neg_pool[np.argsort(a_inter[a, neg_pool])[: max(len(neg_pool) // 2, 32)]]
            same_cell_neg = neg_low[cells[neg_low] == cells[a]]
            need_n = 32 - len(pos_ord)
            if len(same_cell_neg) >= need_n:
                negs = rng.choice(same_cell_neg, size=need_n, replace=False)
            else:
                rem = np.array([x for x in neg_low if int(x) not in set(same_cell_neg.tolist())], dtype=np.int64)
                pad_n = need_n - len(same_cell_neg)
                negs = np.concatenate((same_cell_neg, rng.choice(rem, size=pad_n, replace=len(rem) < pad_n)))

            c_row = np.concatenate((pos_ord, negs))
            aff_row = torch.tensor(a_inter[a, c_row], dtype=torch.float32)
            inter_anc.append(a)
            inter_cand.append(c_row)
            inter_p.append(F.softmax(aff_row / TAU_A, dim=0).numpy())
            inter_w.append(float(a_inter[a, pos_ord[0]]))

    return {
        "q_act_90": q_act_90,
        "q_write_90": q_write_90,
        "a_intra": a_intra,
        "a_inter": a_inter,
        "intra_cand": torch.tensor(intra_cand, dtype=torch.long),
        "intra_p": torch.tensor(intra_p, dtype=torch.float32),
        "inter_anc": torch.tensor(inter_anc, dtype=torch.long),
        "inter_cand": torch.tensor(np.stack(inter_cand), dtype=torch.long) if inter_anc else torch.empty((0, 32), dtype=torch.long),
        "inter_p": torch.tensor(np.stack(inter_p), dtype=torch.float32) if inter_anc else torch.empty((0, 32), dtype=torch.float32),
        "inter_w": torch.tensor(inter_w, dtype=torch.float32) if inter_anc else torch.empty((0,), dtype=torch.float32),
    }


@torch.no_grad()
def verify_implementation_invariants(
    model: LorentzFactorEncoder,
    catalog: List[dict],
    probes: dict,
    probe: dict,
    precomp: dict,
    bases: dict,
    comp_a: dict,
    eps0_s: float,
) -> dict:
    """Verify exact sign-flip (C -> -C) and T_c scale-invariance directly from re-evaluated JumpReLU responses."""
    model.eval()
    xe = comp_a["x_even"][:32].to(DEVICE)
    sh = comp_a["s_hat"][:32].to(DEVICE)
    z_pos = model.encode(xe, sh)
    z_neg = model.encode(xe, -sh)
    sign_drift = float(lorentz_dist_sq(z_pos, z_neg).clamp_min(0.0).sqrt().max())

    # Exact T_c(r, b, tau, w) -> (c*r, c*b, c*tau, w/c) directly on B5 MNIST tokens
    tok_sub = probes["tok_sub_indices"]
    meta_a = probes["splits"]["train_fp_a"]
    h_5 = meta_a["h"][5][:, tok_sub, :].reshape(-1, 768).float().to(DEVICE)
    hb4 = probe["hb4"][tok_sub][:, meta_a["global_indices"]].permute(1, 0, 2).reshape(-1, 768).float().to(DEVICE)

    mu_in, sd_in, P_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, P_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    U_out = bases["U_out"].to(DEVICE)
    h_tilde = (h_5 - mu_in) / sd_in
    hb4_t = (hb4 - mu_b4) / sd_b4
    phi = torch.cat((F.silu(h_tilde @ P_in), F.silu(hb4_t @ P_ctx)), dim=1)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    th_orig = precomp["thetas"][(5, 0)].to(DEVICE)
    b5_m_items = [item for item in catalog if item["block"] == 5 and item["task_idx"] == 0][:16]
    max_tc_func_err, max_tc_z_drift = 0.0, 0.0

    for c_scale in (0.2, 5.0):
        th_sc = th_orig.clone()
        th_sc[:, :770] *= c_scale
        th_sc[:, 770:] /= c_scale
        a_orig = activate_phys(h_5, th_orig)
        a_sc = activate_phys(h_5, th_sc)
        xe_l, sh_l, z_orig_l = [], [], []
        for item in b5_m_items:
            pids = item["prim_ids"].to(DEVICE)
            pw = item["prim_weights"].to(DEVICE) * item["gamma"]
            y_o = (a_orig[:, pids] * pw[None, :]) @ th_orig[pids, 770:]
            y_s = (a_sc[:, pids] * pw[None, :]) @ th_sc[pids, 770:]
            max_tc_func_err = max(max_tc_func_err, float((y_o - y_s).abs().max()))

            e_n = y_s.norm(dim=1)
            e_sum = e_n.sum().clamp_min(1e-12)
            m1 = (e_n[:, None] * h_tilde).sum(dim=0) / e_sum
            m2 = (e_n[:, None] * (h_tilde - m1[None, :]).square()).sum(dim=0) / e_sum
            mc = (e_n[:, None] * hb4_t).sum(dim=0) / e_sum
            gm = y_s.T @ y_s
            gh = gm / gm.norm().clamp_min(1e-12)
            gw = torch.cat(((U_out.T @ gh @ U_out)[tri_r, tri_c], gh.diagonal()), dim=0)
            rv = float((e_n.square().mean()).sqrt())
            fr = float((e_n > 1e-12).float().mean())
            cr = float((e_n.view(len(meta_a["global_indices"]), len(tok_sub))[:, 0].square().mean()).sqrt())
            eta = torch.tensor([math.log(rv + 1e-8), fr, cr / (rv + 1e-6)], device=DEVICE)
            xe_l.append(torch.cat((m1, m2, mc, gw, eta), dim=0))
            sr = (phi.T @ y_s) / float(len(h_5))
            sh_l.append(sr / (sr.norm() + eps0_s))
            z_orig_l.append(item["fid"])
        z_o = model.encode(comp_a["x_even"][z_orig_l].to(DEVICE), comp_a["s_hat"][z_orig_l].to(DEVICE))
        z_s = model.encode(torch.stack(xe_l), torch.stack(sh_l))
        max_tc_z_drift = max(max_tc_z_drift, float(lorentz_dist_sq(z_o, z_s).clamp_min(0.0).sqrt().max()))

    return {
        "note": "Exact implementation invariants (even symmetry & T_c normalization); NOT claims of learned generalization.",
        "max_sign_flip_z_drift": sign_drift,
        "max_Tc_direct_func_abs_diff": max_tc_func_err,
        "max_Tc_z_drift": max_tc_z_drift,
    }


@torch.no_grad()
def evaluate_space_split(
    model: LorentzFactorEncoder,
    comp_a: dict,
    comp_eval: dict,
    slate_eval: dict,
    catalog: List[dict],
    layers: np.ndarray,
    tasks: np.ndarray,
    n_perm: int = 0,
) -> dict:
    """Evaluate intra-layer organization, cross-task retrieval, high-confidence inter-layer retrieval & collapse."""
    model.eval()
    z = model.encode(comp_a["x_even"].to(DEVICE), comp_a["s_hat"].to(DEVICE))
    d_mat = lorentz_dist_sq_matrix(z, z).clamp_min(0.0).sqrt()
    n_f = len(catalog)
    mask_off = ~torch.eye(n_f, device=DEVICE, dtype=torch.bool)
    collapse_rate = float((d_mat[mask_off] < 1e-2).float().mean())

    d_np = d_mat.cpu().numpy()
    a_intra = slate_eval["a_intra"]
    a_inter = slate_eval["a_inter"]

    # 1) Intra-layer metrics (evaluated strictly on held-out split affinities A_intra)
    rec16_list, rho_list = [], []
    ct_aurocs, ct_rhos = [], []
    for l in (0, 1, 2):
        idx_l = np.where(layers == l)[0]
        d_sub = d_np[np.ix_(idx_l, idx_l)]
        a_sub = a_intra[np.ix_(idx_l, idx_l)]
        m = len(idx_l)
        np.fill_diagonal(d_sub, 1e9)
        np.fill_diagonal(a_sub, -1.0)
        true16 = np.argsort(-a_sub, axis=1)[:, :16]
        pred16 = np.argsort(d_sub, axis=1)[:, :16]
        hits = [len(set(pred16[i].tolist()) & set(true16[i].tolist())) / 16.0 for i in range(m)]
        rec16_list.extend(hits)

        r_u, c_u = np.triu_indices(m, k=1)
        rho_l, _ = stats.spearmanr(a_sub[r_u, c_u], -d_sub[r_u, c_u])
        rho_list.append(float(rho_l))

        # Cross-task within layer
        t_sub = tasks[idx_l]
        ct_m = t_sub[r_u] != t_sub[c_u]
        if ct_m.any():
            ct_a = a_sub[r_u[ct_m], c_u[ct_m]]
            ct_d = d_sub[r_u[ct_m], c_u[ct_m]]
            rho_ct, _ = stats.spearmanr(ct_a, -ct_d)
            ct_rhos.append(float(rho_ct))
            q90, q50 = np.quantile(ct_a, [0.90, 0.50])
            sel = (ct_a >= q90) | (ct_a <= q50)
            y_ct = (ct_a[sel] >= q90).astype(int)
            if len(np.unique(y_ct)) == 2:
                ct_aurocs.append(float(roc_auc_score(y_ct, -ct_d[sel])))

    # 2) Held-out slate KL (validation objective)
    cand_in = slate_eval["intra_cand"].to(DEVICE)
    p_in = slate_eval["intra_p"].to(DEVICE)
    d_sq_in = (d_mat[torch.arange(n_f, device=DEVICE)[:, None], cand_in] ** 2)
    kl_intra = float((p_in * (p_in.clamp_min(1e-12).log() - F.log_softmax(-d_sq_in / TAU_H, dim=1))).sum(dim=1).mean())

    kl_inter = 0.0
    if len(slate_eval["inter_anc"]) > 0:
        ia = slate_eval["inter_anc"].to(DEVICE)
        ic = slate_eval["inter_cand"].to(DEVICE)
        ip = slate_eval["inter_p"].to(DEVICE)
        iw = slate_eval["inter_w"].to(DEVICE)
        d_sq_ir = d_mat[ia[:, None], ic] ** 2
        per_row_kl = (ip * (ip.clamp_min(1e-12).log() - F.log_softmax(-d_sq_ir / TAU_H, dim=1))).sum(dim=1)
        kl_inter = float((per_row_kl * iw).sum() / iw.sum().clamp_min(1e-12))

    # 3) Inter-layer high-confidence retrieval AUROC & Recall@16 vs matched negatives (on eval split)
    inter_pos_d, inter_neg_d, inter_rec16 = [], [], []
    if len(slate_eval["inter_anc"]) > 0:
        min_act = np.minimum(comp_a["s_act"].numpy(), comp_eval["s_act"].numpy())
        min_wr = np.minimum(comp_a["s_write"].numpy(), comp_eval["s_write"].numpy())
        rng_e = np.random.default_rng(777)
        for row_i in range(len(slate_eval["inter_anc"])):
            a = int(slate_eval["inter_anc"][row_i])
            cands = slate_eval["inter_cand"][row_i].numpy()
            l2 = int(layers[cands[0]])
            pool2 = np.where(layers == l2)[0]
            pos_m = (min_act[a, pool2] >= slate_eval["q_act_90"]) & (min_wr[a, pool2] >= slate_eval["q_write_90"])
            if pos_m.any():
                pos_ids = pool2[pos_m]
                # Recall@16 among target layer l2
                pred16_l2 = pool2[np.argsort(d_np[a, pool2])[:16]]
                inter_rec16.append(len(set(pos_ids.tolist()) & set(pred16_l2.tolist())) / min(16.0, float(len(pos_ids))))
                # Compare top high-conf positive vs median-matched negative in slate tail
                inter_pos_d.append(float(d_np[a, pos_ids].min()))
                inter_neg_d.append(float(np.median(d_np[a, cands[8:]])))

    inter_auroc = 0.5
    if inter_pos_d:
        y_i = np.array([1] * len(inter_pos_d) + [0] * len(inter_neg_d))
        s_i = -np.array(inter_pos_d + inter_neg_d)
        inter_auroc = float(roc_auc_score(y_i, s_i))

    # Descriptive B5/B6/B7 radial quantiles (NOT gated/enforced)
    radii = log_origin(z).norm(dim=-1).cpu().numpy()
    rad_by_b = {}
    for l_idx, b in enumerate(BLOCKS):
        rl = radii[layers == l_idx]
        rad_by_b[f"B{b}"] = {"p10": round(float(np.quantile(rl, 0.1)), 3), "median": round(float(np.median(rl)), 3), "p90": round(float(np.quantile(rl, 0.9)), 3)}

    res = {
        "total_slate_kl": round(kl_intra + 0.25 * kl_inter, 5),
        "intra_kl": round(kl_intra, 5),
        "inter_kl": round(kl_inter, 5),
        "intra_recall_at_16": round(float(np.mean(rec16_list)), 4),
        "intra_spearman_rho_mean": round(float(np.mean(rho_list)), 4),
        "cross_task_intra_spearman_mean": round(float(np.mean(ct_rhos)), 4) if ct_rhos else 0.0,
        "cross_task_intra_auroc_mean": round(float(np.mean(ct_aurocs)), 4) if ct_aurocs else 0.5,
        "inter_high_conf_auroc": round(inter_auroc, 4),
        "inter_high_conf_recall16": round(float(np.mean(inter_rec16)), 4) if inter_rec16 else 0.0,
        "n_inter_anchors": int(len(inter_pos_d)),
        "collapse_rate": round(collapse_rate, 6),
        "descriptive_radii_by_block": rad_by_b,
    }

    if n_perm > 0:
        # 500 random coordinate permutations on z for exact empirical null p-values & 95% CIs
        rng_p = np.random.default_rng(2026)
        perm_intra_r16, perm_inter_auc = np.empty(n_perm), np.empty(n_perm)
        for pi_idx in range(n_perm):
            perm = rng_p.permutation(n_f)
            dp = d_np[np.ix_(perm, perm)]
            # Intra Recall@16 under permutation within layer
            hits_p = []
            for l in (0, 1, 2):
                idx_l = np.where(layers == l)[0]
                ds = dp[np.ix_(idx_l, idx_l)]
                asub = a_intra[np.ix_(idx_l, idx_l)]
                np.fill_diagonal(ds, 1e9)
                np.fill_diagonal(asub, -1.0)
                t16 = np.argsort(-asub, axis=1)[:, :16]
                p16 = np.argsort(ds, axis=1)[:, :16]
                for ii in range(len(idx_l)):
                    hits_p.append(len(set(p16[ii].tolist()) & set(t16[ii].tolist())) / 16.0)
            perm_intra_r16[pi_idx] = float(np.mean(hits_p))
            if inter_pos_d:
                pos_p, neg_p = [], []
                for row_i in range(len(slate_eval["inter_anc"])):
                    a = int(slate_eval["inter_anc"][row_i])
                    cands = slate_eval["inter_cand"][row_i].numpy()
                    l2 = int(layers[cands[0]])
                    pool2 = np.where(layers == l2)[0]
                    pos_m = (min_act[a, pool2] >= slate_eval["q_act_90"]) & (min_wr[a, pool2] >= slate_eval["q_write_90"])
                    if pos_m.any():
                        pos_p.append(float(dp[a, pool2[pos_m]].min()))
                        neg_p.append(float(np.median(dp[a, cands[8:]])))
                yp = np.array([1] * len(pos_p) + [0] * len(neg_p))
                sp = -np.array(pos_p + neg_p)
                perm_inter_auc[pi_idx] = float(roc_auc_score(yp, sp))
        res["perm_null"] = {
            "n_perm": n_perm,
            "intra_recall16_null_mean": round(float(perm_intra_r16.mean()), 4),
            "intra_recall16_perm_p": round((1.0 + float(np.sum(perm_intra_r16 >= res["intra_recall_at_16"]))) / float(n_perm + 1), 6),
            "inter_auroc_null_mean": round(float(perm_inter_auc.mean()), 4) if inter_pos_d else 0.5,
            "inter_auroc_perm_p": round((1.0 + float(np.sum(perm_inter_auc >= inter_auroc))) / float(n_perm + 1), 6) if inter_pos_d else 1.0,
        }
    return res


def train_lorentz_encoder(
    seed: int,
    lam_inter: float,
    comp_a: dict,
    comp_b: dict,
    comp_val: dict,
    comp_aud: dict,
    sl_a: dict,
    sl_b: dict,
    sl_val: dict,
    sl_aud: dict,
    catalog: List[dict],
    layers: np.ndarray,
    tasks: np.ndarray,
    epochs: int = 200,
) -> dict:
    """Bidirectional View A <-> View B training of LorentzFactorEncoder."""
    torch.manual_seed(seed)
    model = LorentzFactorEncoder().to(DEVICE)
    xA, sA = comp_a["x_even"].to(DEVICE), comp_a["s_hat"].to(DEVICE)
    xB, sB = comp_b["x_even"].to(DEVICE), comp_b["s_hat"].to(DEVICE)
    model.set_even_stats(torch.cat((xA, xB), dim=0))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_epoch = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=3e-5)

    n_f = len(catalog)
    ar_f = torch.arange(n_f, device=DEVICE)[:, None]

    # Cache slate tensors on GPU
    gpu_sl = {}
    for k, sd in (("A", sl_a), ("B", sl_b)):
        gpu_sl[k] = {
            "ic": sd["intra_cand"].to(DEVICE),
            "ip": sd["intra_p"].to(DEVICE),
            "rc_anc": sd["inter_anc"].to(DEVICE),
            "rc_c": sd["inter_cand"].to(DEVICE),
            "rc_p": sd["inter_p"].to(DEVICE),
            "rc_w": sd["inter_w"].to(DEVICE),
        }

    best_kl = float("inf")
    best_state = None
    best_epoch = -1

    for ep in range(1, epochs + 1):
        model.train()
        for sb in range(steps_per_epoch):
            vkey = "A" if sb % 2 == 0 else "B"
            xin, sin = (xA, sA) if vkey == "A" else (xB, sB)
            sd = gpu_sl[vkey]
            opt.zero_grad(set_to_none=True)
            z = model.encode(xin, sin)
            d_sq_in = lorentz_dist_sq(z[ar_f], z[sd["ic"]])
            l_intra = (sd["ip"] * (sd["ip"].clamp_min(1e-12).log() - F.log_softmax(-d_sq_in / TAU_H, dim=1))).sum(dim=1).mean()

            loss = l_intra
            if lam_inter > 0.0 and len(sd["rc_anc"]) > 0:
                d_sq_ir = lorentz_dist_sq(z[sd["rc_anc"][:, None]], z[sd["rc_c"]])
                rk = (sd["rc_p"] * (sd["rc_p"].clamp_min(1e-12).log() - F.log_softmax(-d_sq_ir / TAU_H, dim=1))).sum(dim=1)
                l_inter = (rk * sd["rc_w"]).sum() / sd["rc_w"].sum().clamp_min(1e-12)
                loss = loss + lam_inter * l_inter

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if ep % 20 == 0 or ep == epochs:
            ev_v = evaluate_space_split(model, comp_a, comp_val, sl_val, catalog, layers, tasks, n_perm=0)
            if ev_v["total_slate_kl"] < best_kl:
                best_kl = ev_v["total_slate_kl"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = ep

    model.load_state_dict(best_state)
    ev_val_f = evaluate_space_split(model, comp_a, comp_val, sl_val, catalog, layers, tasks, n_perm=0)
    ev_aud_f = evaluate_space_split(model, comp_a, comp_aud, sl_aud, catalog, layers, tasks, n_perm=500 if seed == SEEDS[0] else 0)
    print(
        f"  [G2 lam_inter={lam_inter:.2f} seed={seed}] ep={best_epoch:03d} "
        f"| aud_intra_r16={ev_aud_f['intra_recall_at_16']:.4f} rho={ev_aud_f['intra_spearman_rho_mean']:.4f} "
        f"ct_AUC={ev_aud_f['cross_task_intra_auroc_mean']:.4f} "
        f"| inter_AUC={ev_aud_f['inter_high_conf_auroc']:.4f} col={ev_aud_f['collapse_rate']:.5f}",
        flush=True,
    )
    return {
        "seed": seed,
        "lam_inter": lam_inter,
        "best_epoch": best_epoch,
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "val_b_fp": ev_val_f,
        "audit3_int": ev_aud_f,
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    g1_rep_path = REPORTS_DIR / "g1_factor_discovery_report.json"
    if not g1_rep_path.exists():
        raise RuntimeError(f"Hard G1 gate blocker: missing {g1_rep_path}")
    g1_rep = json.loads(g1_rep_path.read_text(encoding="utf-8"))
    if not g1_rep.get("g1_passed", False):
        raise RuntimeError(f"Hard G1 gate blocker: g1_passed is False in {g1_rep_path}")

    probes = torch.load(SLIM_ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)
    precomp = torch.load(SLIM_ARTIFACTS_DIR / "precomp_1b.pt", map_location="cpu", weights_only=False)
    g1_ckpt = torch.load(ARTIFACTS_DIR / "g1_factors.pt", map_location="cpu", weights_only=False)
    eps0_rms = float(g1_ckpt["eps0_rms"])

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    catalog = build_active_factor_catalog(g1_ckpt)
    layers = np.array([item["layer"] for item in catalog], dtype=np.int64)
    tasks = np.array([item["task_idx"] for item in catalog], dtype=np.int64)
    print(f"[Gate G2] Active catalog size across B5,B6,B7 x 3 tasks: {len(catalog)} factors", flush=True)

    bases = fit_multires_projection_bases(probes, probe, precomp)

    comp_a = compute_split_fingerprints_and_affinities("train_fp_a", catalog, probes, probe, precomp, bases, eps0_rms)
    eps0_s = comp_a["eps0_s"]
    comp_b = compute_split_fingerprints_and_affinities("train_fp_b", catalog, probes, probe, precomp, bases, eps0_rms, eps0_s=eps0_s)
    comp_val = compute_split_fingerprints_and_affinities("val_b_fp", catalog, probes, probe, precomp, bases, eps0_rms, eps0_s=eps0_s)
    comp_aud = compute_split_fingerprints_and_affinities("audit3_int", catalog, probes, probe, precomp, bases, eps0_rms, eps0_s=eps0_s)

    sim_diag = compute_view_ab_similarity_diagnostics(comp_a, comp_b, layers)
    print("[Gate G2] Similarity diagnostics:", json.dumps(sim_diag, indent=2), flush=True)
    w_inter = sim_diag["inter_affinity_weights"]

    sl_a = build_intra_and_inter_slates(comp_a, comp_b, comp_a, layers, w_inter, seed=2026)
    sl_b = build_intra_and_inter_slates(comp_a, comp_b, comp_b, layers, w_inter, seed=2027, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"])
    sl_val = build_intra_and_inter_slates(comp_a, comp_b, comp_val, layers, w_inter, seed=2028, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"])
    sl_aud = build_intra_and_inter_slates(comp_a, comp_b, comp_aud, layers, w_inter, seed=2029, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"])

    # Train 3-seed joint (lam_inter=0.25) + 1-seed intra_only ablation (lam_inter=0.0)
    joint_runs = [
        train_lorentz_encoder(s, 0.25, comp_a, comp_b, comp_val, comp_aud, sl_a, sl_b, sl_val, sl_aud, catalog, layers, tasks)
        for s in SEEDS
    ]
    ablation_intra_only = train_lorentz_encoder(
        2026, 0.0, comp_a, comp_b, comp_val, comp_aud, sl_a, sl_b, sl_val, sl_aud, catalog, layers, tasks
    )

    # Verify implementation invariants on seed 2026 model
    m_inv = LorentzFactorEncoder().to(DEVICE)
    m_inv.load_state_dict(joint_runs[0]["state_dict"])
    inv_rep = verify_implementation_invariants(m_inv, catalog, probes, probe, precomp, bases, comp_a, eps0_s)

    def agg_audit(runs):
        keys = ("intra_recall_at_16", "intra_spearman_rho_mean", "cross_task_intra_spearman_mean", "cross_task_intra_auroc_mean", "inter_high_conf_auroc", "inter_high_conf_recall16", "collapse_rate")
        out = {}
        for k in keys:
            arr = np.array([r["audit3_int"][k] for r in runs], dtype=np.float64)
            out[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4), "per_seed": [round(float(x), 4) for x in arr]}
        return out

    aud_agg = agg_audit(joint_runs)
    s0_perm = joint_runs[0]["audit3_int"]["perm_null"]

    g2_passed = (
        aud_agg["collapse_rate"]["mean"] <= 0.01
        and inv_rep["max_sign_flip_z_drift"] < 1e-4
        and inv_rep["max_Tc_z_drift"] < 1e-4
        and s0_perm["intra_recall16_perm_p"] < 0.01
        and aud_agg["intra_spearman_rho_mean"]["mean"] > 0.20
    )

    atomic_save(
        {
            "catalog": catalog,
            "bases": bases,
            "eps0_rms": eps0_rms,
            "eps0_s": eps0_s,
            "w_inter": w_inter,
            "q_act_90": sl_a["q_act_90"],
            "q_write_90": sl_a["q_write_90"],
            "x_even_A": comp_a["x_even"],
            "s_hat_A": comp_a["s_hat"],
            "joint_runs": [{k: v for k, v in r.items()} for r in joint_runs],
            "intra_only_ablation": ablation_intra_only,
        },
        ARTIFACTS_DIR / "g2_lorentz_models.pt",
    )

    report = {
        "geometry": "lorentz_64d_kappa_-1_only",
        "n_active_factors": len(catalog),
        "fingerprint_svd_bases_variance_retained": bases["variance_retained"],
        "implementation_invariants": inv_rep,
        "similarity_view_ab_diagnostics": sim_diag,
        "joint_3seed_audit3_int_summary": aud_agg,
        "seed2026_permutation_null_500": s0_perm,
        "seed2026_descriptive_radii_by_block": joint_runs[0]["audit3_int"]["descriptive_radii_by_block"],
        "intra_only_ablation_seed2026_audit3_int": ablation_intra_only["audit3_int"],
        "g2_passed": bool(g2_passed),
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(report, REPORTS_DIR / "g2_lorentz_organization_report.json")
    print(f"[Gate G2] COMPLETE (g2_passed={g2_passed}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
