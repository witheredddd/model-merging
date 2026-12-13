"""MHRON V8.0 Full B5-B12 Stage II — Step 3: Shared Lorentz-64D vs Euclidean-64D Space.

Fixes incorporated from static audit:
  1) Removed artificial radial tanh saturation (`R_MAX * tanh(norm / R_MAX)`) in forward_tangent; uses
     unconstrained v_raw with only an emergency FP32 overflow guard (`norm > 14.0`) and logs hit rate.
  2) Evaluates primary metrics on true out-of-sample re-encoded embeddings `z_eval = model.encode(comp_eval)`
     against pure `comp_eval` affinities, while also logging `fixed_viewA_embedding_metrics` and
     scale-invariant cross-view alignment (top-1/top-5 self-retrieval accuracy & pairwise distance Spearman).
  3) Reports complete inter-layer metrics (`inter_all_pairs_auroc`, `inter_per_anchor_auroc_mean`,
     `inter_high_conf_recall16`, plus explicitly labeled `inter_best_pos_vs_slate_med_auroc`) with 500-perm nulls.
  4) 3-seed (`2026, 2027, 2028`) fair comparison across Lorentz-64D, Euclidean-64D, and Lorentz intra-only ablation.
  5) Places sign_flip & T_c invariance under `implementation_checks`, enforces inter-layer & cross-task sub-gates
     inside `g2_passed`, and chains unified cryptographic provenance from G1.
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
from stage2_b5_b12 import ARTIFACTS_DIR, BLOCKS_8, CACHE_TMP_DIR, PKG_DIR, REPORTS_DIR
from stage2_b5_b12.provenance import assert_upstream_provenance, compute_stage_provenance
from stage2_final.g2_lorentz_space import assign_3x3_cells, compute_view_ab_similarity_diagnostics
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import (
    ResBlock,
    euclidean_dist_sq,
    euclidean_dist_sq_matrix,
    exp_origin,
    log_origin,
    lorentz_dist_sq,
    lorentz_dist_sq_matrix,
)
from stage2_v80.data_splits import DEVICE, TASKS, V71_CACHE_PATH, atomic_json, atomic_save, load_experts, load_v71_probe

EMERGENCY_NORM_MAX = 14.0
TAU_A = 0.08
TAU_H = 1.0
SEEDS = (2026, 2027, 2028)


def fast_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC (identical to sklearn roc_auc_score with tie-averaging)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5
    neg_s = np.sort(neg_scores)
    lo = np.searchsorted(neg_s, pos_scores, side="left")
    hi = np.searchsorted(neg_s, pos_scores, side="right")
    return float((0.5 * (lo + hi)).sum() / (float(len(pos_scores)) * float(len(neg_scores))))


class SharedFactorEncoder(nn.Module):
    """Capacity-matched Layer/Task-blind Identity Encoder -> Lorentz H^64 (kappa=-1) or Euclidean R^64."""

    def __init__(
        self,
        geometry: str = "lorentz",
        even_dim: int = 5155,
        n_phi: int = 128,
        d_model: int = 768,
        lat_dim: int = 64,
    ):
        super().__init__()
        assert geometry in ("lorentz", "euclidean")
        self.geometry = geometry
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
        h = F.silu(self.op_col(s_hat * self.op_scale))
        h = F.silu(self.op_row(h.transpose(1, 2)))
        return self.op_mlp(h.flatten(1))

    def forward_tangent(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        """Unconstrained tangent vector (no artificial tanh cap; only emergency FP32 overflow clamp > 14.0)."""
        x_norm = (x_even - self.even_mean) / self.even_std
        h_even = self.even_tower(x_norm)
        h_op = 0.5 * (self._op_branch(s_hat) + self._op_branch(-s_hat))
        v_raw = self.fusion(torch.cat((h_even, h_op), dim=1))
        norm = v_raw.norm(dim=-1, keepdim=True)
        return torch.where(norm > EMERGENCY_NORM_MAX, v_raw * (EMERGENCY_NORM_MAX / norm.clamp_min(1e-12)), v_raw)

    @torch.no_grad()
    def emergency_guard_hit_rate(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> float:
        x_norm = (x_even - self.even_mean) / self.even_std
        h_even = self.even_tower(x_norm)
        h_op = 0.5 * (self._op_branch(s_hat) + self._op_branch(-s_hat))
        v_raw = self.fusion(torch.cat((h_even, h_op), dim=1))
        return float((v_raw.norm(dim=-1) > EMERGENCY_NORM_MAX).float().mean())

    def encode(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        v = self.forward_tangent(x_even, s_hat)
        return exp_origin(v) if self.geometry == "lorentz" else v

    def dist_sq(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq(z1, z2) if self.geometry == "lorentz" else euclidean_dist_sq(z1, z2)

    def dist_sq_matrix(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return lorentz_dist_sq_matrix(z1, z2) if self.geometry == "lorentz" else euclidean_dist_sq_matrix(z1, z2)

    def norms_from_z(self, z: torch.Tensor) -> torch.Tensor:
        return log_origin(z).norm(dim=-1) if self.geometry == "lorentz" else z.norm(dim=-1)


def build_active_factor_catalog_b5_b12(g1_ckpt: dict) -> List[dict]:
    catalog: List[dict] = []
    fits_a = g1_ckpt["factors_A"]
    for b in BLOCKS_8:
        for t_idx, task in enumerate(TASKS):
            fa = fits_a[(b, t_idx)]
            act_idx = fa["act_idx"]
            pi = fa["pi"]
            gamma = fa["gamma"]
            p_bar = fa["p_bar"]
            for m in torch.where(p_bar >= 1e-4)[0].tolist():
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
def fit_multires_projection_bases_b5_b12(probes: dict, probe: dict, phys: dict) -> dict:
    """Fit global standardization & 64-D SVD bases strictly on train_fp_a across B5-B12."""
    print("[G2 B5-B12] Fitting 64-D multi-resolution SVD bases strictly on train_fp_a (B5..B12)...", flush=True)
    tok_sub_42 = probes["tok_sub_indices"]
    tok_84_orig = probes["tok_84_orig_indices"]
    tok_42_orig = tok_84_orig[tok_sub_42]
    meta_a = probes["splits"]["train_fp_a"]

    h_in_all = torch.cat([meta_a["h"][b][:, tok_sub_42, :].reshape(-1, 768) for b in BLOCKS_8], dim=0).float()
    mu_in = h_in_all.mean(dim=0)
    sd_in = h_in_all.std(dim=0).clamp_min(1e-5)
    h_in_n = (h_in_all - mu_in) / sd_in
    h_in_c = h_in_n - h_in_n.mean(dim=0, keepdim=True)
    cov_in = (h_in_c.T @ h_in_c).double() / float(len(h_in_c))
    ev_in, vec_in = torch.linalg.eigh(cov_in)
    ev_in = ev_in.flip(0).clamp_min(0.0)
    P_in = vec_in[:, -64:].flip(dims=[1]).float()
    var_in = float(ev_in[:64].sum() / ev_in.sum().clamp_min(1e-12))

    hb4_a = probe["hb4"][tok_42_orig][:, meta_a["global_indices"]].permute(1, 0, 2).reshape(-1, 768).float()
    mu_b4 = hb4_a.mean(dim=0)
    sd_b4 = hb4_a.std(dim=0).clamp_min(1e-5)
    hb4_n = (hb4_a - mu_b4) / sd_b4
    hb4_c = hb4_n - hb4_n.mean(dim=0, keepdim=True)
    cov_b4 = (hb4_c.T @ hb4_c).double() / float(len(hb4_c))
    ev_b4, vec_b4 = torch.linalg.eigh(cov_b4)
    ev_b4 = ev_b4.flip(0).clamp_min(0.0)
    P_ctx = vec_b4[:, -64:].flip(dims=[1]).float()
    var_b4 = float(ev_b4[:64].sum() / ev_b4.sum().clamp_min(1e-12))

    y_cov = torch.zeros((768, 768), dtype=torch.float64, device=DEVICE)
    y_cnt = 0
    for b in BLOCKS_8:
        hb = meta_a["h"][b][:, tok_sub_42, :].reshape(-1, 768)[::4].float().to(DEVICE)
        for t_idx in range(3):
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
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
        f"  Variance retained (64D B5-B12): P_in={100*var_in:.2f}% | P_ctx(B4)={100*var_b4:.2f}% | U_out={100*var_out:.2f}%",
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
def compute_split_fingerprints_and_affinities_b5_b12(
    sname: str,
    catalog: List[dict],
    probes: dict,
    probe: dict,
    phys: dict,
    bases: dict,
    eps0_rms: float,
    eps0_s: float = None,
) -> dict:
    """Compute multi-resolution fingerprints and exact (S_resp, S_act, S_write) across all 8 blocks."""
    t0 = time.time()
    n_f = len(catalog)
    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    meta = probes["splits"][sname]
    n_img = len(meta["global_indices"])
    n_sub = int(len(tok_sub_42))
    n_tok = n_img * n_sub

    mu_in, sd_in, P_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, P_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    U_out = bases["U_out"].to(DEVICE)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    hb4_flat = probe["hb4"][tok_42_orig][:, meta["global_indices"]].permute(1, 0, 2).reshape(n_tok, 768).float().to(DEVICE)
    hb4_tilde = (hb4_flat - mu_b4) / sd_b4
    phi_ctx = F.silu(hb4_tilde @ P_ctx)

    x_even = torch.empty((n_f, 5155), dtype=torch.float32)
    s_raw = torch.empty((n_f, 128, 768), dtype=torch.float32)
    rms_vec = torch.empty(n_f, dtype=torch.float32)
    rate_vec = torch.empty(n_f, dtype=torch.float32)

    e_tok_mat = torch.empty((n_f, n_tok), dtype=torch.float32)
    e_img_mat = torch.empty((n_f, n_img), dtype=torch.float32)
    g_hat_list = torch.empty((n_f, 768, 768), dtype=torch.float16)

    mod_to_fids: Dict[Tuple[int, int], List[int]] = {(b, t): [] for b in BLOCKS_8 for t in range(3)}
    for item in catalog:
        mod_to_fids[(item["block"], item["task_idx"])].append(item["fid"])

    y_gram_resp = torch.zeros((n_f, n_f), dtype=torch.float32, device=DEVICE)

    for b in BLOCKS_8:
        h_l = meta["h"][b][:, tok_sub_42, :].reshape(n_tok, 768).float().to(DEVICE)
        h_tilde = (h_l - mu_in) / sd_in
        phi = torch.cat((F.silu(h_tilde @ P_in), phi_ctx), dim=1)
        for t_idx in range(3):
            fids = mod_to_fids[(b, t_idx)]
            if not fids:
                continue
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            a_full = activate_phys(h_l, th)
            w_full = th[:, 770:]
            for fid in fids:
                item = catalog[fid]
                pids = item["prim_ids"].to(DEVICE)
                pw = item["prim_weights"].to(DEVICE) * item["gamma"]
                y_c = (a_full[:, pids] * pw[None, :]) @ w_full[pids]

                e_n = y_c.norm(dim=1)
                e_sum = e_n.sum().clamp_min(1e-12)
                m_in_1 = (e_n[:, None] * h_tilde).sum(dim=0) / e_sum
                diff_h = h_tilde - m_in_1[None, :]
                m_in_2 = (e_n[:, None] * (diff_h * diff_h)).sum(dim=0) / e_sum
                m_ctx = (e_n[:, None] * hb4_tilde).sum(dim=0) / e_sum

                g_mat = y_c.T @ y_c
                g_hat = g_mat / g_mat.norm().clamp_min(1e-12)
                g_proj = U_out.T @ g_hat @ U_out
                g_write = torch.cat((g_proj[tri_r, tri_c], g_hat.diagonal()), dim=0)

                rms_val = float(e_n.square().mean().sqrt())
                fire_rate = float((e_n > 1e-12).float().mean())
                cls_rms = float(e_n.view(n_img, n_sub)[:, 0].square().mean().sqrt())
                eta = torch.tensor([math.log(rms_val + 1e-8), fire_rate, cls_rms / (rms_val + 1e-6)], device=DEVICE)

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

    y_norm_sq = torch.zeros(n_f, dtype=torch.float32, device=DEVICE)
    a_blk_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    for b in BLOCKS_8:
        h_l = meta["h"][b][:, tok_sub_42, :].reshape(n_tok, 768).float().to(DEVICE)
        for t_idx in range(3):
            if mod_to_fids[(b, t_idx)]:
                a_blk_cache[(b, t_idx)] = activate_phys(h_l, phys["thetas"][(b, t_idx)].to(DEVICE)).cpu()

    tok_chunk = 512
    for p0 in range(0, n_tok, tok_chunk):
        p1 = min(n_tok, p0 + tok_chunk)
        tc = p1 - p0
        y_all_c = torch.empty((n_f, tc * 768), device=DEVICE, dtype=torch.float16)
        for b in BLOCKS_8:
            for t_idx in range(3):
                fids = mod_to_fids[(b, t_idx)]
                if not fids:
                    continue
                ac = a_blk_cache[(b, t_idx)][p0:p1].to(DEVICE)
                wf = phys["thetas"][(b, t_idx)][:, 770:].to(DEVICE)
                for fid in fids:
                    item = catalog[fid]
                    pids = item["prim_ids"].to(DEVICE)
                    pw = item["prim_weights"].to(DEVICE) * item["gamma"]
                    y_all_c[fid] = ((ac[:, pids] * pw[None, :]) @ wf[pids]).reshape(-1).half()
        y_f32 = y_all_c.float()
        y_gram_resp.addmm_(y_f32, y_f32.T)
        y_norm_sq += y_f32.square().sum(dim=1)

    rn = y_norm_sq.clamp_min(0.0).sqrt()
    denom_r = rn[:, None] * rn[None, :] + (eps0_rms ** 2) * float(n_tok)
    s_resp = (y_gram_resp.abs() / denom_r).clamp(0.0, 1.0).cpu()
    s_resp.fill_diagonal_(1.0)
    del a_blk_cache, y_gram_resp, g_hat_list, e_tok_mat, e_img_mat
    torch.cuda.empty_cache()

    print(f"  [G2 B5-B12 {sname}] {n_f} factors fingerprinted & affinities computed in {time.time() - t0:.1f}s", flush=True)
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


def build_intra_and_inter_slates_b5_b12(
    comp_a: dict,
    comp_b: dict,
    comp_ref: dict,
    layers: np.ndarray,
    w_inter: dict,
    seed: int,
    q_act_90: float = None,
    q_write_90: float = None,
    use_pure_ref_positives: bool = False,
) -> dict:
    """
    Build intra- and inter-layer slates. When `use_pure_ref_positives=True` (for held-out val_b_fp & audit3_int),
    inter-layer high-confidence positives are defined strictly from `comp_ref` using frozen training thresholds
    (q_act_90, q_write_90) so held-out ground truth has zero View-A dependency.
    """
    n_f = len(layers)
    n_layers = len(BLOCKS_8)
    rng = np.random.default_rng(seed)

    a_intra = ((comp_ref["s_resp"] + comp_ref["s_act"] + comp_ref["s_write"]) / 3.0).numpy()
    a_inter = (
        w_inter["s_resp"] * comp_ref["s_resp"]
        + w_inter["s_act"] * comp_ref["s_act"]
        + w_inter["s_write"] * comp_ref["s_write"]
    ).numpy()
    cells = assign_3x3_cells(comp_ref["rms"].numpy(), comp_ref["fire_rate"].numpy())

    if q_act_90 is None or q_write_90 is None:
        rr, cc = np.triu_indices(n_f, k=1)
        diff_m = layers[rr] != layers[cc]
        min_act_inter = np.minimum(comp_a["s_act"].numpy(), comp_b["s_act"].numpy())[rr[diff_m], cc[diff_m]]
        min_write_inter = np.minimum(comp_a["s_write"].numpy(), comp_b["s_write"].numpy())[rr[diff_m], cc[diff_m]]
        q_act_90 = float(np.quantile(min_act_inter, 0.90))
        q_write_90 = float(np.quantile(min_write_inter, 0.90))

    if use_pure_ref_positives:
        pos_act_mat = comp_ref["s_act"].numpy()
        pos_write_mat = comp_ref["s_write"].numpy()
    else:
        pos_act_mat = np.minimum(comp_a["s_act"].numpy(), comp_b["s_act"].numpy())
        pos_write_mat = np.minimum(comp_a["s_write"].numpy(), comp_b["s_write"].numpy())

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
        intra_p[a] = F.softmax(torch.tensor(a_intra[a, cand_row], dtype=torch.float32) / TAU_A, dim=0).numpy()

    inter_anc, inter_cand, inter_p, inter_w = [], [], [], []
    all_cands_by_l = {l: np.where(layers == l)[0] for l in range(n_layers)}
    for a in range(n_f):
        for l2 in range(n_layers):
            if l2 == layers[a]:
                continue
            pool2 = all_cands_by_l[l2]
            pos_mask = (pos_act_mat[a, pool2] >= q_act_90) & (pos_write_mat[a, pool2] >= q_write_90)
            pos_ids = pool2[pos_mask]
            if len(pos_ids) == 0:
                continue
            pos_ord = pos_ids[np.argsort(-a_inter[a, pos_ids])][:8]
            neg_pool = pool2[~pos_mask]
            if len(neg_pool) == 0:
                continue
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
            inter_anc.append(a)
            inter_cand.append(c_row)
            inter_p.append(F.softmax(torch.tensor(a_inter[a, c_row], dtype=torch.float32) / TAU_A, dim=0).numpy())
            inter_w.append(float(a_inter[a, pos_ord[0]]))

    return {
        "q_act_90": q_act_90,
        "q_write_90": q_write_90,
        "a_intra": a_intra,
        "a_inter": a_inter,
        "pos_act_mat": pos_act_mat,
        "pos_write_mat": pos_write_mat,
        "intra_cand": torch.tensor(intra_cand, dtype=torch.long),
        "intra_p": torch.tensor(intra_p, dtype=torch.float32),
        "inter_anc": torch.tensor(inter_anc, dtype=torch.long),
        "inter_cand": torch.tensor(np.stack(inter_cand), dtype=torch.long) if inter_anc else torch.empty((0, 32), dtype=torch.long),
        "inter_p": torch.tensor(np.stack(inter_p), dtype=torch.float32) if inter_anc else torch.empty((0, 32), dtype=torch.float32),
        "inter_w": torch.tensor(inter_w, dtype=torch.float32) if inter_anc else torch.empty((0,), dtype=torch.float32),
    }


@torch.no_grad()
def verify_invariants_b5_b12(
    model: SharedFactorEncoder,
    catalog: List[dict],
    probes: dict,
    probe: dict,
    phys: dict,
    bases: dict,
    comp_a: dict,
    comp_val: dict,
    comp_aud: dict,
    eps0_s: float,
) -> dict:
    model.eval()
    xe = comp_a["x_even"][:32].to(DEVICE)
    sh = comp_a["s_hat"][:32].to(DEVICE)
    sign_drift = float(model.dist_sq(model.encode(xe, sh), model.encode(xe, -sh)).clamp_min(0.0).sqrt().max())

    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    meta_a = probes["splits"]["train_fp_a"]
    h_5 = meta_a["h"][5][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)
    hb4 = probe["hb4"][tok_42_orig][:, meta_a["global_indices"]].permute(1, 0, 2).reshape(-1, 768).float().to(DEVICE)

    mu_in, sd_in, P_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, P_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    U_out = bases["U_out"].to(DEVICE)
    h_tilde = (h_5 - mu_in) / sd_in
    hb4_t = (hb4 - mu_b4) / sd_b4
    phi = torch.cat((F.silu(h_tilde @ P_in), F.silu(hb4_t @ P_ctx)), dim=1)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    th_orig = phys["thetas"][(5, 0)].to(DEVICE)
    items = [it for it in catalog if it["block"] == 5 and it["task_idx"] == 0][:16]
    max_tc_func_err, max_tc_z_drift = 0.0, 0.0
    for c_sc in (0.2, 5.0):
        th_sc = th_orig.clone()
        th_sc[:, :770] *= c_sc
        th_sc[:, 770:] /= c_sc
        a_o, a_s = activate_phys(h_5, th_orig), activate_phys(h_5, th_sc)
        xe_l, sh_l, fids_l = [], [], []
        for it in items:
            pids = it["prim_ids"].to(DEVICE)
            pw = it["prim_weights"].to(DEVICE) * it["gamma"]
            y_o = (a_o[:, pids] * pw[None, :]) @ th_orig[pids, 770:]
            y_s = (a_s[:, pids] * pw[None, :]) @ th_sc[pids, 770:]
            max_tc_func_err = max(max_tc_func_err, float((y_o - y_s).abs().max()))
            en = y_s.norm(dim=1)
            es = en.sum().clamp_min(1e-12)
            m1 = (en[:, None] * h_tilde).sum(dim=0) / es
            m2 = (en[:, None] * (h_tilde - m1[None, :]).square()).sum(dim=0) / es
            mc = (en[:, None] * hb4_t).sum(dim=0) / es
            gm = y_s.T @ y_s
            gh = gm / gm.norm().clamp_min(1e-12)
            gw = torch.cat(((U_out.T @ gh @ U_out)[tri_r, tri_c], gh.diagonal()), dim=0)
            rv, fr = float(en.square().mean().sqrt()), float((en > 1e-12).float().mean())
            cr = float(en.view(len(meta_a["global_indices"]), len(tok_sub_42))[:, 0].square().mean().sqrt())
            eta = torch.tensor([math.log(rv + 1e-8), fr, cr / (rv + 1e-6)], device=DEVICE)
            xe_l.append(torch.cat((m1, m2, mc, gw, eta), dim=0))
            sr = (phi.T @ y_s) / float(len(h_5))
            sh_l.append(sr / (sr.norm() + eps0_s))
            fids_l.append(it["fid"])
        z_o = model.encode(comp_a["x_even"][fids_l].to(DEVICE), comp_a["s_hat"][fids_l].to(DEVICE))
        z_s = model.encode(torch.stack(xe_l), torch.stack(sh_l))
        max_tc_z_drift = max(max_tc_z_drift, float(model.dist_sq(z_o, z_s).clamp_min(0.0).sqrt().max()))

    guard_rates = {
        "train_fp_a": round(model.emergency_guard_hit_rate(comp_a["x_even"].to(DEVICE), comp_a["s_hat"].to(DEVICE)), 6),
        "val_b_fp": round(model.emergency_guard_hit_rate(comp_val["x_even"].to(DEVICE), comp_val["s_hat"].to(DEVICE)), 6),
        "audit3_int": round(model.emergency_guard_hit_rate(comp_aud["x_even"].to(DEVICE), comp_aud["s_hat"].to(DEVICE)), 6),
    }

    return {
        "note": "Architectural/normalization equivariance checks only; NOT learned evidence.",
        "max_sign_flip_z_drift": sign_drift,
        "max_Tc_direct_func_abs_diff": max_tc_func_err,
        "max_Tc_z_drift": max_tc_z_drift,
        "emergency_norm_guard_hit_rate": guard_rates,
    }


def _score_embedding_matrix(
    d_mat: torch.Tensor,
    slate_eval: dict,
    layers: np.ndarray,
    tasks: np.ndarray,
    n_perm: int = 0,
) -> dict:
    """Compute complete intra-layer, cross-task, and all 4 inter-layer metrics on distance matrix d_mat [N_f, N_f]."""
    n_f = len(layers)
    n_layers = len(BLOCKS_8)
    d_np = d_mat.cpu().numpy()
    mask_off = ~torch.eye(n_f, device=d_mat.device, dtype=torch.bool)
    collapse_rate = float((d_mat[mask_off] < 1e-2).float().mean())

    a_intra = slate_eval["a_intra"]
    rec16_list, rho_list, ct_aurocs, ct_rhos = [], [], [], []
    per_block_intra = {}
    for l_idx, b in enumerate(BLOCKS_8):
        idx_l = np.where(layers == l_idx)[0]
        d_sub = d_np[np.ix_(idx_l, idx_l)]
        a_sub = a_intra[np.ix_(idx_l, idx_l)]
        m = len(idx_l)
        np.fill_diagonal(d_sub, 1e9)
        np.fill_diagonal(a_sub, -1.0)
        true16 = np.argsort(-a_sub, axis=1)[:, :16]
        pred16 = np.argsort(d_sub, axis=1)[:, :16]
        hits_b = [len(set(pred16[i].tolist()) & set(true16[i].tolist())) / 16.0 for i in range(m)]
        rec16_list.extend(hits_b)

        r_u, c_u = np.triu_indices(m, k=1)
        rho_l, _ = stats.spearmanr(a_sub[r_u, c_u], -d_sub[r_u, c_u])
        rho_list.append(float(rho_l))

        t_sub = tasks[idx_l]
        ct_m = t_sub[r_u] != t_sub[c_u]
        rho_ct_val, auc_ct_val = 0.0, 0.5
        if ct_m.any():
            ct_a = a_sub[r_u[ct_m], c_u[ct_m]]
            ct_d = d_sub[r_u[ct_m], c_u[ct_m]]
            rho_ct, _ = stats.spearmanr(ct_a, -ct_d)
            rho_ct_val = float(rho_ct)
            ct_rhos.append(rho_ct_val)
            q90, q50 = np.quantile(ct_a, [0.90, 0.50])
            sel = (ct_a >= q90) | (ct_a <= q50)
            y_ct = (ct_a[sel] >= q90).astype(int)
            if len(np.unique(y_ct)) == 2:
                auc_ct_val = float(roc_auc_score(y_ct, -ct_d[sel]))
                ct_aurocs.append(auc_ct_val)
        per_block_intra[f"B{b}"] = {
            "n_factors": int(m),
            "intra_recall_at_16": round(float(np.mean(hits_b)), 4),
            "intra_spearman_rho": round(float(rho_l), 4),
            "cross_task_spearman": round(rho_ct_val, 4),
            "cross_task_auroc": round(auc_ct_val, 4),
        }

    dev = d_mat.device
    cand_in = slate_eval["intra_cand"].to(dev)
    p_in = slate_eval["intra_p"].to(dev)
    d_sq_in = d_mat[torch.arange(n_f, device=dev)[:, None], cand_in] ** 2
    kl_intra = float((p_in * (p_in.clamp_min(1e-12).log() - F.log_softmax(-d_sq_in / TAU_H, dim=1))).sum(dim=1).mean())

    kl_inter = 0.0
    if len(slate_eval["inter_anc"]) > 0:
        ia, ic = slate_eval["inter_anc"].to(dev), slate_eval["inter_cand"].to(dev)
        ip, iw = slate_eval["inter_p"].to(dev), slate_eval["inter_w"].to(dev)
        d_sq_ir = d_mat[ia[:, None], ic] ** 2
        per_row_kl = (ip * (ip.clamp_min(1e-12).log() - F.log_softmax(-d_sq_ir / TAU_H, dim=1))).sum(dim=1)
        kl_inter = float((per_row_kl * iw).sum() / iw.sum().clamp_min(1e-12))

    # Build inter-layer evaluation records cleanly once
    inter_records = []
    if len(slate_eval["inter_anc"]) > 0:
        pos_act = slate_eval["pos_act_mat"]
        pos_wr = slate_eval["pos_write_mat"]
        all_pools = [np.where(layers == l)[0] for l in range(n_layers)]
        for row_i in range(len(slate_eval["inter_anc"])):
            a = int(slate_eval["inter_anc"][row_i])
            cands = slate_eval["inter_cand"][row_i].numpy()
            l2 = int(layers[cands[0]])
            pool2 = all_pools[l2]
            pos_m = (pos_act[a, pool2] >= slate_eval["q_act_90"]) & (pos_wr[a, pool2] >= slate_eval["q_write_90"])
            if pos_m.any() and (~pos_m).any():
                inter_records.append((a, pool2, pool2[pos_m], pool2[~pos_m], cands[8:]))

    def eval_inter_from_d(mat_d: np.ndarray) -> Tuple[float, float, float, float]:
        if not inter_records:
            return 0.5, 0.5, 0.0, 0.5
        all_pos_s, all_neg_s, per_anc_aucs, rec16s, best_p_d, med_n_d = [], [], [], [], [], []
        for a, pool2, pos_ids, neg_ids, neg_slate in inter_records:
            ps = -mat_d[a, pos_ids]
            ns = -mat_d[a, neg_ids]
            all_pos_s.append(ps)
            all_neg_s.append(ns)
            per_anc_aucs.append(fast_auroc(ps, ns))
            pred16_l2 = pool2[np.argsort(mat_d[a, pool2])[:16]]
            rec16s.append(len(set(pos_ids.tolist()) & set(pred16_l2.tolist())) / min(16.0, float(len(pos_ids))))
            best_p_d.append(float(mat_d[a, pos_ids].min()))
            med_n_d.append(float(np.median(mat_d[a, neg_slate])))
        all_p = np.concatenate(all_pos_s)
        all_n = np.concatenate(all_neg_s)
        auc_all = fast_auroc(all_p, all_n)
        auc_per_anc = float(np.mean(per_anc_aucs))
        r16 = float(np.mean(rec16s))
        auc_best = fast_auroc(-np.array(best_p_d), -np.array(med_n_d))
        return auc_all, auc_per_anc, r16, auc_best

    inter_all_auc, inter_anc_auc, inter_r16, inter_best_auc = eval_inter_from_d(d_np)

    out = {
        "total_slate_kl": round(kl_intra + 0.25 * kl_inter, 5),
        "intra_kl": round(kl_intra, 5),
        "inter_kl": round(kl_inter, 5),
        "intra_recall_at_16": round(float(np.mean(rec16_list)), 4),
        "intra_spearman_rho_mean": round(float(np.mean(rho_list)), 4),
        "cross_task_intra_spearman_mean": round(float(np.mean(ct_rhos)), 4) if ct_rhos else 0.0,
        "cross_task_intra_auroc_mean": round(float(np.mean(ct_aurocs)), 4) if ct_aurocs else 0.5,
        "inter_all_pairs_auroc": round(inter_all_auc, 4),
        "inter_per_anchor_auroc_mean": round(inter_anc_auc, 4),
        "inter_high_conf_recall16": round(inter_r16, 4),
        "inter_best_pos_vs_slate_med_auroc": round(inter_best_auc, 4),
        "n_inter_anchors": int(len(inter_records)),
        "collapse_rate": round(collapse_rate, 6),
        "per_block_intra": per_block_intra,
    }

    if n_perm > 0:
        rng_p = np.random.default_rng(2026)
        perm_intra_r16 = np.empty(n_perm, dtype=np.float64)
        perm_inter_all = np.empty(n_perm, dtype=np.float64)
        perm_inter_anc = np.empty(n_perm, dtype=np.float64)
        for pi_idx in range(n_perm):
            perm = rng_p.permutation(n_f)
            dp = d_np[np.ix_(perm, perm)]
            hits_p = []
            for l in range(n_layers):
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
            p_all, p_anc, _, _ = eval_inter_from_d(dp)
            perm_inter_all[pi_idx] = p_all
            perm_inter_anc[pi_idx] = p_anc

        out["perm_null"] = {
            "n_perm": n_perm,
            "intra_recall16_null_mean": round(float(perm_intra_r16.mean()), 4),
            "intra_recall16_perm_p": round((1.0 + float(np.sum(perm_intra_r16 >= out["intra_recall_at_16"]))) / float(n_perm + 1), 6),
            "inter_all_pairs_auroc_null_mean": round(float(perm_inter_all.mean()), 4) if inter_records else 0.5,
            "inter_all_pairs_auroc_perm_p": round((1.0 + float(np.sum(perm_inter_all >= inter_all_auc))) / float(n_perm + 1), 6) if inter_records else 1.0,
            "inter_per_anchor_auroc_null_mean": round(float(perm_inter_anc.mean()), 4) if inter_records else 0.5,
            "inter_per_anchor_auroc_perm_p": round((1.0 + float(np.sum(perm_inter_anc >= inter_anc_auc))) / float(n_perm + 1), 6) if inter_records else 1.0,
        }
    return out


@torch.no_grad()
def evaluate_space_split_b5_b12(
    model: SharedFactorEncoder,
    comp_a: dict,
    comp_eval: dict,
    slate_eval: dict,
    catalog: List[dict],
    layers: np.ndarray,
    tasks: np.ndarray,
    n_perm: int = 0,
    compute_fixed_viewa: bool = False,
) -> dict:
    """
    Primary evaluation uses true held-out re-encoded embeddings `zE = model.encode(comp_eval)`.
    Also measures scale-invariant cross-view alignment (A <-> eval top-1/top-5 retrieval & distance Spearman)
    plus optional `fixed_viewA_embedding_metrics`.
    """
    model.eval()
    zA = model.encode(comp_a["x_even"].to(DEVICE), comp_a["s_hat"].to(DEVICE))
    zE = model.encode(comp_eval["x_even"].to(DEVICE), comp_eval["s_hat"].to(DEVICE))

    d_mat_E = model.dist_sq_matrix(zE, zE).clamp_min(0.0).sqrt()
    d_mat_A = model.dist_sq_matrix(zA, zA).clamp_min(0.0).sqrt()
    d_EA = model.dist_sq_matrix(zE, zA).clamp_min(0.0).sqrt()

    n_f = len(catalog)
    mask_off = ~torch.eye(n_f, device=DEVICE, dtype=torch.bool)
    d_diag_AE = d_EA.diagonal()
    mean_rand_d = float(d_mat_E[mask_off].mean().clamp_min(1e-8))
    cross_view_drift_ratio = float(d_diag_AE.mean() / mean_rand_d)

    # Scale-invariant cross-view retrieval & pairwise distance preservation
    rank_of_self = (d_EA <= d_diag_AE[:, None] + 1e-12).sum(dim=1)
    cv_top1 = float((rank_of_self == 1).float().mean())
    cv_top5 = float((rank_of_self <= 5).float().mean())
    rr, cc = np.triu_indices(n_f, k=1)
    cv_dist_spearman, _ = stats.spearmanr(d_mat_A.cpu().numpy()[rr, cc], d_mat_E.cpu().numpy()[rr, cc])

    res = _score_embedding_matrix(d_mat_E, slate_eval, layers, tasks, n_perm=n_perm)
    res["embedding_source"] = "reencoded_eval_view"
    res["cross_view_drift_ratio"] = round(cross_view_drift_ratio, 4)
    res["cross_view_top1_self_retrieval_acc"] = round(cv_top1, 4)
    res["cross_view_top5_self_retrieval_acc"] = round(cv_top5, 4)
    res["cross_view_pairwise_dist_spearman"] = round(float(cv_dist_spearman), 4)

    radii_E = model.norms_from_z(zE).cpu().numpy()
    rad_by_b = {}
    for l_idx, b in enumerate(BLOCKS_8):
        rl = radii_E[layers == l_idx]
        rad_by_b[f"B{b}"] = {
            "p10": round(float(np.quantile(rl, 0.1)), 3),
            "median": round(float(np.median(rl)), 3),
            "p90": round(float(np.quantile(rl, 0.9)), 3),
            "max": round(float(np.max(rl)), 3),
        }
    res["descriptive_radii_by_block"] = rad_by_b

    if compute_fixed_viewa:
        res_a = _score_embedding_matrix(d_mat_A, slate_eval, layers, tasks, n_perm=0)
        res["fixed_viewA_embedding_metrics"] = {
            k: res_a[k] for k in (
                "total_slate_kl",
                "intra_recall_at_16",
                "intra_spearman_rho_mean",
                "cross_task_intra_spearman_mean",
                "cross_task_intra_auroc_mean",
                "inter_all_pairs_auroc",
                "inter_per_anchor_auroc_mean",
                "inter_high_conf_recall16",
                "inter_best_pos_vs_slate_med_auroc",
            )
        }
    return res


def train_encoder_b5_b12(
    geometry: str,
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
    torch.manual_seed(seed)
    model = SharedFactorEncoder(geometry=geometry).to(DEVICE)
    xA, sA = comp_a["x_even"].to(DEVICE), comp_a["s_hat"].to(DEVICE)
    xB, sB = comp_b["x_even"].to(DEVICE), comp_b["s_hat"].to(DEVICE)
    model.set_even_stats(torch.cat((xA, xB), dim=0))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_epoch = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=3e-5)

    n_f = len(catalog)
    ar_f = torch.arange(n_f, device=DEVICE)[:, None]
    gpu_sl = {
        k: {
            "ic": sd["intra_cand"].to(DEVICE),
            "ip": sd["intra_p"].to(DEVICE),
            "rc_anc": sd["inter_anc"].to(DEVICE),
            "rc_c": sd["inter_cand"].to(DEVICE),
            "rc_p": sd["inter_p"].to(DEVICE),
            "rc_w": sd["inter_w"].to(DEVICE),
        }
        for k, sd in (("A", sl_a), ("B", sl_b))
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
            d_sq_in = model.dist_sq(z[ar_f], z[sd["ic"]])
            l_intra = (sd["ip"] * (sd["ip"].clamp_min(1e-12).log() - F.log_softmax(-d_sq_in / TAU_H, dim=1))).sum(dim=1).mean()
            loss = l_intra
            if lam_inter > 0.0 and len(sd["rc_anc"]) > 0:
                d_sq_ir = model.dist_sq(z[sd["rc_anc"][:, None]], z[sd["rc_c"]])
                rk = (sd["rc_p"] * (sd["rc_p"].clamp_min(1e-12).log() - F.log_softmax(-d_sq_ir / TAU_H, dim=1))).sum(dim=1)
                l_inter = (rk * sd["rc_w"]).sum() / sd["rc_w"].sum().clamp_min(1e-12)
                loss = loss + lam_inter * l_inter
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if ep % 20 == 0 or ep == epochs:
            ev_v = evaluate_space_split_b5_b12(model, comp_a, comp_val, sl_val, catalog, layers, tasks, n_perm=0)
            if ev_v["total_slate_kl"] < best_kl:
                best_kl = ev_v["total_slate_kl"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = ep

    model.load_state_dict(best_state)
    ev_val_f = evaluate_space_split_b5_b12(model, comp_a, comp_val, sl_val, catalog, layers, tasks, n_perm=0, compute_fixed_viewa=True)
    ev_aud_f = evaluate_space_split_b5_b12(
        model, comp_a, comp_aud, sl_aud, catalog, layers, tasks,
        n_perm=500 if seed == SEEDS[0] else 0, compute_fixed_viewa=True,
    )
    print(
        f"  [G2 {geometry:9s} lam={lam_inter:.2f} s={seed}] ep={best_epoch:03d} | "
        f"intra_r16={ev_aud_f['intra_recall_at_16']:.4f} rho={ev_aud_f['intra_spearman_rho_mean']:.4f} "
        f"ct_AUC={ev_aud_f['cross_task_intra_auroc_mean']:.4f} inter_allAUC={ev_aud_f['inter_all_pairs_auroc']:.4f} "
        f"inter_ancAUC={ev_aud_f['inter_per_anchor_auroc_mean']:.4f} "
        f"cvTop1={ev_aud_f['cross_view_top1_self_retrieval_acc']:.3f} drift={ev_aud_f['cross_view_drift_ratio']:.4f}",
        flush=True,
    )
    return {
        "geometry": geometry,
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

    manifest = json.loads((REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    g1_rep = json.loads((REPORTS_DIR / "g1_factor_discovery_b5_b12_report.json").read_text())
    aud_sum = g1_rep["audit3_int_summary"]
    min_neff = min(m["n_eff_A"] for m in g1_rep["audit3_int_per_module"].values())
    if not (aud_sum["own_fvu_vs_rw_max"] <= 0.010 and aud_sum["macro_perm_p_one_sided"] < 0.01 and min_neff >= 20):
        raise RuntimeError(f"Hard G1 structural blocker: fvu={aud_sum['own_fvu_vs_rw_max']}, p={aud_sum['macro_perm_p_one_sided']}, min_neff={min_neff}")
    upstream_g1_strict_passed = bool(g1_rep.get("g1_passed", False))
    print(f"[G2 B5-B12] Upstream G1 strict_passed={upstream_g1_strict_passed} (fvu_max={aud_sum['own_fvu_vs_rw_max']}, min_neff={min_neff})", flush=True)
    v71_sha = sup.sha256_file(V71_CACHE_PATH)
    assert_upstream_provenance(g1_rep, manifest["manifest_sha256"], v71_sha, "G1")

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    g1_ckpt = torch.load(ARTIFACTS_DIR / "g1_factors_b5_b12.pt", map_location="cpu", weights_only=False)
    eps0_rms = float(g1_ckpt["eps0_rms"])

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    catalog = build_active_factor_catalog_b5_b12(g1_ckpt)
    layers = np.array([item["layer"] for item in catalog], dtype=np.int64)
    tasks = np.array([item["task_idx"] for item in catalog], dtype=np.int64)
    print(f"[G2 B5-B12] Active catalog size across B5..B12 x 3 tasks: {len(catalog)} factors", flush=True)

    bases = fit_multires_projection_bases_b5_b12(probes, probe, phys)
    comp_a = compute_split_fingerprints_and_affinities_b5_b12("train_fp_a", catalog, probes, probe, phys, bases, eps0_rms)
    eps0_s = comp_a["eps0_s"]
    comp_b = compute_split_fingerprints_and_affinities_b5_b12("train_fp_b", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_val = compute_split_fingerprints_and_affinities_b5_b12("val_b_fp", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_aud = compute_split_fingerprints_and_affinities_b5_b12("audit3_int", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)

    sim_diag = compute_view_ab_similarity_diagnostics(comp_a, comp_b, layers)
    w_inter = sim_diag["inter_affinity_weights"]

    sl_a = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_a, layers, w_inter, seed=2026, use_pure_ref_positives=False)
    sl_b = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_b, layers, w_inter, seed=2027, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=False)
    sl_val = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_val, layers, w_inter, seed=2028, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=True)
    sl_aud = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_aud, layers, w_inter, seed=2029, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=True)

    lor_runs = [train_encoder_b5_b12("lorentz", s, 0.25, comp_a, comp_b, comp_val, comp_aud, sl_a, sl_b, sl_val, sl_aud, catalog, layers, tasks) for s in SEEDS]
    euc_runs = [train_encoder_b5_b12("euclidean", s, 0.25, comp_a, comp_b, comp_val, comp_aud, sl_a, sl_b, sl_val, sl_aud, catalog, layers, tasks) for s in SEEDS]
    lor_intra_runs = [train_encoder_b5_b12("lorentz", s, 0.0, comp_a, comp_b, comp_val, comp_aud, sl_a, sl_b, sl_val, sl_aud, catalog, layers, tasks) for s in SEEDS]

    m_inv_l = SharedFactorEncoder("lorentz").to(DEVICE)
    m_inv_l.load_state_dict(lor_runs[0]["state_dict"])
    inv_lor = verify_invariants_b5_b12(m_inv_l, catalog, probes, probe, phys, bases, comp_a, comp_val, comp_aud, eps0_s)

    m_inv_e = SharedFactorEncoder("euclidean").to(DEVICE)
    m_inv_e.load_state_dict(euc_runs[0]["state_dict"])
    inv_euc = verify_invariants_b5_b12(m_inv_e, catalog, probes, probe, phys, bases, comp_a, comp_val, comp_aud, eps0_s)

    def agg(runs):
        keys = (
            "intra_recall_at_16",
            "intra_spearman_rho_mean",
            "cross_task_intra_spearman_mean",
            "cross_task_intra_auroc_mean",
            "inter_all_pairs_auroc",
            "inter_per_anchor_auroc_mean",
            "inter_high_conf_recall16",
            "inter_best_pos_vs_slate_med_auroc",
            "cross_view_drift_ratio",
            "cross_view_top1_self_retrieval_acc",
            "cross_view_top5_self_retrieval_acc",
            "cross_view_pairwise_dist_spearman",
            "collapse_rate",
        )
        out = {}
        for k in keys:
            arr = np.array([r["audit3_int"][k] for r in runs], dtype=np.float64)
            out[k] = {
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                "per_seed": [round(float(x), 4) for x in arr],
            }
        return out

    lor_agg = agg(lor_runs)
    euc_agg = agg(euc_runs)
    lor_intra_agg = agg(lor_intra_runs)

    atomic_save(
        {
            "x_even_A": comp_a["x_even"],
            "s_hat_A": comp_a["s_hat"],
            "x_even_B": comp_b["x_even"],
            "s_hat_B": comp_b["s_hat"],
            "x_even_val": comp_val["x_even"],
            "s_hat_val": comp_val["s_hat"],
            "x_even_aud": comp_aud["x_even"],
            "s_hat_aud": comp_aud["s_hat"],
        },
        CACHE_TMP_DIR / "g2_fingerprints_ab_b5_b12.pt",
    )

    cfg = {"seeds": list(SEEDS), "epochs": 200, "tau_a": TAU_A, "tau_h": TAU_H, "lam_inter": 0.25, "emergency_norm_max": EMERGENCY_NORM_MAX}
    prov = compute_stage_provenance(
        "G2_shared_lorentz_vs_euclidean_B5_B12",
        data_hashes={"v71_probe_sha256": v71_sha, "g1_upstream_H_unified": g1_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        code_files=[PKG_DIR / "g2_space_lorentz_vs_euclid.py", PKG_DIR / "provenance.py"],
        config_obj=cfg,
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
            "lorentz_runs": lor_runs,
            "euclidean_runs": euc_runs,
            "lorentz_intra_only_runs": lor_intra_runs,
            "provenance": prov,
        },
        ARTIFACTS_DIR / "g2_space_models_b5_b12.pt",
    )

    g2_impl_passed = (
        lor_agg["collapse_rate"]["mean"] <= 0.01
        and inv_lor["max_sign_flip_z_drift"] < 1e-4
        and inv_lor["max_Tc_z_drift"] < 1e-4
    )
    g2_intra_passed = (
        lor_agg["intra_spearman_rho_mean"]["mean"] > 0.20
        and lor_runs[0]["audit3_int"]["perm_null"]["intra_recall16_perm_p"] < 0.01
    )
    g2_cross_task_passed = lor_agg["cross_task_intra_auroc_mean"]["mean"] >= 0.80
    g2_inter_layer_passed = (
        lor_agg["inter_all_pairs_auroc"]["mean"] >= 0.70
        and lor_agg["inter_per_anchor_auroc_mean"]["mean"] >= 0.70
        and lor_runs[0]["audit3_int"]["perm_null"]["inter_all_pairs_auroc_perm_p"] < 0.01
    )
    g2_passed = g2_impl_passed and g2_intra_passed and g2_cross_task_passed and g2_inter_layer_passed

    report = {
        "blocks_covered": list(BLOCKS_8),
        "upstream_g1_strict_passed": upstream_g1_strict_passed,
        "n_active_factors": len(catalog),
        "n_params_lorentz": int(sum(p.numel() for p in m_inv_l.parameters())),
        "n_params_euclidean": int(sum(p.numel() for p in m_inv_e.parameters())),
        "radial_constraint_mode": "unconstrained_tangent_emergency_guard_only_14.0",
        "fingerprint_svd_bases_variance_retained": bases["variance_retained"],
        "similarity_view_ab_diagnostics": sim_diag,
        "implementation_checks": {"lorentz": inv_lor, "euclidean": inv_euc},
        "lorentz_3seed_audit3_int_reencoded": lor_agg,
        "euclidean_3seed_audit3_int_reencoded": euc_agg,
        "lorentz_intra_only_3seed_audit3_int_reencoded": lor_intra_agg,
        "lorentz_seed2026_fixed_viewA_vs_reencoded": {
            "reencoded_audit3_int": {k: lor_runs[0]["audit3_int"][k] for k in ("intra_recall_at_16", "intra_spearman_rho_mean", "cross_task_intra_auroc_mean", "inter_all_pairs_auroc", "inter_per_anchor_auroc_mean", "inter_high_conf_recall16")},
            "fixed_viewA": lor_runs[0]["audit3_int"]["fixed_viewA_embedding_metrics"],
        },
        "lorentz_seed2026_perm_null": lor_runs[0]["audit3_int"]["perm_null"],
        "euclidean_seed2026_perm_null": euc_runs[0]["audit3_int"]["perm_null"],
        "lorentz_seed2026_per_block_intra": lor_runs[0]["audit3_int"]["per_block_intra"],
        "euclidean_seed2026_per_block_intra": euc_runs[0]["audit3_int"]["per_block_intra"],
        "lorentz_seed2026_radii_by_block": lor_runs[0]["audit3_int"]["descriptive_radii_by_block"],
        "euclidean_seed2026_norms_by_block": euc_runs[0]["audit3_int"]["descriptive_radii_by_block"],
        "sub_gates": {
            "g2_implementation_checks_passed": bool(g2_impl_passed),
            "g2_intra_passed": bool(g2_intra_passed),
            "g2_cross_task_passed": bool(g2_cross_task_passed),
            "g2_inter_layer_passed": bool(g2_inter_layer_passed),
        },
        "g2_passed": bool(g2_passed),
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(report, REPORTS_DIR / "g2_lorentz_vs_euclidean_b5_b12_report.json")
    print(f"[G2 B5-B12] COMPLETE (g2_passed={g2_passed}, sub_gates={report['sub_gates']}) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
