"""MHRON V8.4 Step 1 (Track A): Leak-Free Anisotropic Multi-View Capability Regions & PacketL1 Decoder Training.

Strictly freezes historical codebases and checkpoints (`stage2_slim`, `stage2_final`,
`stage2_b5_b12`, `stage2_pre_ec`, `stage2_v83`, `stage2_v83_diag`).
Uses frozen `phase2_frozen["encoder"]` ONLY (zero joint encoder unfreezing), zero Gaussian tail,
zero isotropic 64D sphere prior, and NEVER touches `audit3_int` or `test_dataset`.
"""
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu, log_origin_smooth
from stage2_pre_ec.provenance_v82 import (
    check_disk_budget,
    compute_transitive_stage_provenance,
    verify_four_way_split_isolation,
)
from stage2_slim.models import ResBlock
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)
from stage2_v83 import (
    ARTIFACTS_DIR as V83_ARTIFACTS_DIR,
    B512_CACHE_DIR,
    BLOCKS_8,
    REPORTS_DIR as V83_REPORTS_DIR,
    V83_CACHE_DIR,
)
from stage2_v83.step3_v83_g2_flow_and_decoder import V83FactorEncoder
from stage2_v83_diag.run_v83_diagnostics_d1_d2_d3 import ReluSTEFn
from stage2_v84 import V84_ARTIFACTS_DIR, V84_REPORTS_DIR

EXPECTED_V83_H_UNIFIED = "0792123cb1b26492bdcb966d937c0a66a267b493fb6b8879162f9042dfb003c7"
MAX_SUB_RANK = 10


# ---------------------------------------------------------------------------
# Exact Manifold Geometry & Inverse Parallel Transport Helpers
# ---------------------------------------------------------------------------

def lorentz_inner(x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    prod = x * y
    return -prod[..., :1].sum(dim=-1, keepdim=keepdim) + prod[..., 1:].sum(dim=-1, keepdim=keepdim)


def project_lorentz(x: torch.Tensor) -> torch.Tensor:
    x_sp = x[..., 1:]
    x0 = torch.sqrt((x_sp.square().sum(dim=-1, keepdim=True) + 1.0).clamp_min(1.0))
    return torch.cat([x0, x_sp], dim=-1)


def manifold_dist(x: torch.Tensor, y: torch.Tensor, geometry: str) -> torch.Tensor:
    if geometry == "euclidean":
        return (x - y).norm(dim=-1)
    c = (-lorentz_inner(x, y, keepdim=False)).clamp_min(1.0)
    small = (c - 1.0) < 1e-7
    exact = torch.acosh(c.clamp_min(1.0 + 1e-7))
    approx = torch.sqrt((2.0 * (c - 1.0)).clamp_min(0.0))
    return torch.where(small, approx, exact)


def manifold_dist_matrix(x: torch.Tensor, y: torch.Tensor, geometry: str) -> torch.Tensor:
    if geometry == "euclidean":
        return torch.cdist(x, y)
    ip = -torch.outer(x[:, 0], y[:, 0]) + (x[:, 1:] @ y[:, 1:].T)
    c = (-ip).clamp_min(1.0)
    small = (c - 1.0) < 1e-7
    exact = torch.acosh(c.clamp_min(1.0 + 1e-7))
    approx = torch.sqrt((2.0 * (c - 1.0)).clamp_min(0.0))
    return torch.where(small, approx, exact)


def parallel_transport_from_origin(mu: torch.Tensor, u_spatial: torch.Tensor, geometry: str) -> torch.Tensor:
    """Exact isometric PT_{o -> mu}((0, u_spatial)) -> T_mu H^d."""
    if geometry == "euclidean":
        return u_spatial
    mu0 = mu[..., :1]
    mu_sp = mu[..., 1:]
    alpha = (mu_sp * u_spatial).sum(dim=-1, keepdim=True)
    return torch.cat([alpha, u_spatial + (alpha / (mu0 + 1.0).clamp_min(1e-6)) * mu_sp], dim=-1)


def inverse_parallel_transport_to_origin(mu: torch.Tensor, v: torch.Tensor, geometry: str) -> torch.Tensor:
    """Exact isometric inverse PT_{mu -> o}(v in T_mu H^d) -> u_spatial in R^d."""
    if geometry == "euclidean":
        return v
    mu0 = mu[..., :1]
    mu_sp = mu[..., 1:]
    return v[..., 1:] - (v[..., :1] / (mu0 + 1.0).clamp_min(1e-6)) * mu_sp


def exp_map_at(mu: torch.Tensor, v: torch.Tensor, geometry: str) -> torch.Tensor:
    if geometry == "euclidean":
        return mu + v
    norm_sq = lorentz_inner(v, v, keepdim=True).clamp_min(0.0)
    r = torch.sqrt(norm_sq)
    small = r < 1e-4
    r_safe = r.clamp_min(1e-4)
    cosh_r = torch.where(small, 1.0 + 0.5 * norm_sq, torch.cosh(r_safe))
    sinc_h = torch.where(small, 1.0 + norm_sq / 6.0, torch.sinh(r_safe) / r_safe)
    return project_lorentz(cosh_r * mu + sinc_h * v)


def log_map_at(mu: torch.Tensor, z: torch.Tensor, geometry: str) -> torch.Tensor:
    if geometry == "euclidean":
        return z - mu
    c = (-lorentz_inner(mu, z, keepdim=True)).clamp_min(1.0)
    diff = z - c * mu
    denom = torch.sqrt((c.square() - 1.0).clamp_min(1e-12))
    small = (c - 1.0) < 1e-6
    d = torch.where(small, torch.sqrt((2.0 * (c - 1.0)).clamp_min(0.0)), torch.acosh(c.clamp_min(1.0 + 1e-6)))
    scale = torch.where(small, torch.ones_like(c), d / denom)
    return scale * diff


def geodesic_interp(mu: torch.Tensor, z: torch.Tensor, t: torch.Tensor, geometry: str) -> torch.Tensor:
    return exp_map_at(mu, t * log_map_at(mu, z, geometry), geometry)


def karcher_mean(z_pts: torch.Tensor, geometry: str, n_iters: int = 12) -> torch.Tensor:
    """z_pts: [M, D] -> manifold Fréchet mean [D]."""
    if geometry == "euclidean":
        return z_pts.mean(dim=0)
    mu = project_lorentz(z_pts.mean(dim=0))
    for _ in range(n_iters):
        tan = log_map_at(mu.unsqueeze(0).expand_as(z_pts), z_pts, "lorentz").mean(dim=0)
        if float(lorentz_inner(tan, tan).clamp_min(0.0).sqrt()) < 1e-6:
            break
        mu = exp_map_at(mu, tan, "lorentz")
    return project_lorentz(mu)


def map_origin_tangent_to_manifold(
    mu: torch.Tensor, u_tan: torch.Tensor, r_max: torch.Tensor, geometry: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Clamp tangent norm <= r_max and map Exp_{mu}(PT_{o -> mu}(u_tan))."""
    u_norm = u_tan.norm(dim=-1, keepdim=True)
    scale = torch.minimum(torch.ones_like(u_norm), r_max.unsqueeze(-1) / u_norm.clamp_min(1e-8))
    u_clamped = u_tan * scale
    v_tan = parallel_transport_from_origin(mu, u_clamped, geometry)
    return exp_map_at(mu, v_tan, geometry), u_clamped.norm(dim=-1)


def sample_geodesic_hull(
    mu: torch.Tensor,
    u_views: torch.Tensor,  # [N, M_views, 64]
    r_max: torch.Tensor,    # [N]
    geometry: str,
    mode: str = "mixed",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample inside real training multi-view hull via Dirichlet convex combo or pairwise geodesic interpolation."""
    n, m_v, _ = u_views.shape
    dev = mu.device
    if generator is None:
        uni_d = torch.rand((n, m_v), device=dev, dtype=torch.float32).clamp_min(1e-6)
        i_a = torch.randint(0, m_v, (n,), device=dev)
        i_b = torch.randint(0, m_v, (n,), device=dev)
        t_p = torch.rand((n, 1), device=dev, dtype=torch.float32)
        pick_dir = torch.rand((n, 1), device=dev, dtype=torch.float32) < 0.5
    else:
        uni_d = torch.rand((n, m_v), generator=generator, device=dev, dtype=torch.float32).clamp_min(1e-6)
        i_a = torch.randint(0, m_v, (n,), generator=generator, device=dev)
        i_b = torch.randint(0, m_v, (n,), generator=generator, device=dev)
        t_p = torch.rand((n, 1), generator=generator, device=dev, dtype=torch.float32)
        pick_dir = torch.rand((n, 1), generator=generator, device=dev, dtype=torch.float32) < 0.5

    w_dir = -torch.log(uni_d)
    w_dir = w_dir / w_dir.sum(dim=-1, keepdim=True)
    u_dir = torch.einsum("nm,nmd->nd", w_dir, u_views)

    idx_n = torch.arange(n, device=dev)
    u_pair = (1.0 - t_p) * u_views[idx_n, i_a] + t_p * u_views[idx_n, i_b]

    if mode == "dirichlet":
        u_sel = u_dir
    elif mode == "pairwise":
        u_sel = u_pair
    else:
        u_sel = torch.where(pick_dir, u_dir, u_pair)
    z_out, _ = map_origin_tangent_to_manifold(mu, u_sel, r_max, geometry)
    return z_out


def sample_empirical_ellipsoid_shell(
    mu: torch.Tensor,
    w_basis: torch.Tensor,   # [N, 64, MAX_SUB_RANK]
    s_axes: torch.Tensor,    # [N, MAX_SUB_RANK] (0 beyond active rank)
    sub_mask: torch.Tensor,  # [N, MAX_SUB_RANK] float 0/1
    r_max: torch.Tensor,     # [N]
    tau_lo: float,
    tau_hi: float,
    geometry: str,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample strictly inside data-supported empirical SVD subspace span(W_k) with semi-axes s_k."""
    n, _, r_cap = w_basis.shape
    dev = mu.device
    if generator is None:
        raw = torch.randn((n, r_cap), device=dev, dtype=torch.float32)
        t_u = torch.rand((n, 1), device=dev, dtype=torch.float32)
    else:
        raw = torch.randn((n, r_cap), generator=generator, device=dev, dtype=torch.float32)
        t_u = torch.rand((n, 1), generator=generator, device=dev, dtype=torch.float32)

    raw_m = raw * sub_mask
    # Fallback to e_0 if tiny norm
    raw_norm = raw_m.norm(dim=-1, keepdim=True)
    raw_m = torch.where(raw_norm > 1e-8, raw_m, torch.cat([torch.ones((n, 1), device=dev), torch.zeros((n, r_cap - 1), device=dev)], dim=-1))
    eta_hat = raw_m / raw_m.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    tau = tau_lo + (tau_hi - tau_lo) * t_u
    eta = eta_hat * tau * s_axes  # [N, MAX_SUB_RANK]
    u_tan = torch.einsum("ndr,nr->nd", w_basis, eta)
    return map_origin_tangent_to_manifold(mu, u_tan, r_max, geometry)


def realize_alpha(alpha_struct: torch.Tensor, g_vec: torch.Tensor, s_rel: float = 1.0) -> torch.Tensor:
    return alpha_struct * (g_vec.unsqueeze(-1) * float(s_rel))


# ---------------------------------------------------------------------------
# Decoder Architecture (D2-Verified Packet-ReluSTE-L1 Backbone, Zero Post-Hoc Top-K)
# ---------------------------------------------------------------------------

class V84RegionDecoder(nn.Module):
    def __init__(self, geometry: str, lat_dim: int, m_l_by_blk: Dict[int, int]):
        super().__init__()
        self.geometry = str(geometry)
        self.lat_dim = int(lat_dim)
        self.trunk = nn.Sequential(
            nn.Linear(lat_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            ResBlock(512),
            nn.Linear(512, 512),
            nn.SiLU(),
        )
        self.heads = nn.ModuleDict({str(b): nn.Linear(512, m_l_by_blk[b]) for b in BLOCKS_8})
        for b in BLOCKS_8:
            nn.init.normal_(self.heads[str(b)].weight, std=0.01)
            nn.init.constant_(self.heads[str(b)].bias, -0.05)

    def _to_flat_input(self, z: torch.Tensor) -> torch.Tensor:
        return log_origin_smooth(z) if self.geometry == "lorentz" else z

    def forward_block(self, z: torch.Tensor, block: int) -> torch.Tensor:
        return ReluSTEFn.apply(self.heads[str(block)](self.trunk(self._to_flat_input(z))))


# ---------------------------------------------------------------------------
# Leak-Free Functional Equivalence & Anisotropic Subspace Region Construction
# ---------------------------------------------------------------------------

def _complete_linkage_equiv_clusters(equiv_adj: np.ndarray) -> List[List[int]]:
    n = equiv_adj.shape[0]
    clusters = [[i] for i in range(n)]
    while True:
        best_pair = None
        for ci in range(len(clusters)):
            for cj in range(ci + 1, len(clusters)):
                if all(equiv_adj[u, v] for u in clusters[ci] for v in clusters[cj]):
                    best_pair = (ci, cj)
                    break
            if best_pair is not None:
                break
        if best_pair is None:
            break
        ci, cj = best_pair
        clusters[ci] = clusters[ci] + clusters[cj]
        clusters.pop(cj)
    return clusters


@torch.no_grad()
def build_anisotropic_regions(
    geometry: str,
    z_calib_map: Dict[str, torch.Tensor],
    micro: dict,
    catalog: List[dict],
    grams_gpu: dict,
) -> dict:
    """Build leak-free equivalence regions, functional medoid targets, & empirical SVD tangent subspaces."""
    z_a, z_b, z_val = z_calib_map["train_fp_a"], z_calib_map["train_fp_b"], z_calib_map["val_b_fp"]
    train_view_keys = ["train_fp_a", "train_fp_b"] + [
        k for k in sorted(z_calib_map.keys()) if k.startswith("A_sub") or k.startswith("B_sub")
    ]
    n_f = len(catalog)
    n_tr_views = len(train_view_keys)
    z_tr_stack = torch.stack([z_calib_map[k] for k in train_view_keys], dim=1)  # [1348, M_views, D_amb]

    z_anchor_global = torch.zeros_like(z_a)
    u_views_global = torch.zeros((n_f, n_tr_views, 64), device=DEVICE, dtype=torch.float32)
    w_basis_global = torch.zeros((n_f, 64, MAX_SUB_RANK), device=DEVICE, dtype=torch.float32)
    s_axes_global = torch.zeros((n_f, MAX_SUB_RANK), device=DEVICE, dtype=torch.float32)
    sub_mask_global = torch.zeros((n_f, MAX_SUB_RANK), device=DEVICE, dtype=torch.float32)
    sub_rank_global = torch.zeros(n_f, device=DEVICE, dtype=torch.long)
    r_max_global = torch.zeros(n_f, device=DEVICE, dtype=torch.float32)
    r_obs_global = torch.zeros(n_f, device=DEVICE, dtype=torch.float32)
    d_sep_global = torch.zeros(n_f, device=DEVICE, dtype=torch.float32)
    medoid_fid_global = torch.zeros(n_f, dtype=torch.long)
    nn_pos_by_b: Dict[int, torch.Tensor] = {}

    equiv_pairs_count = 0
    n_regions_total = 0
    disjoint_ratios = []
    eff_dims, aniso_ratios, ranks_list = [], [], []
    cov_train_views, cov_val_views = [], []
    val_sub_energy_fracs = []
    medoid_pos_by_b: Dict[int, torch.Tensor] = {}
    medoid_alpha_true_by_b = {}

    for b in BLOCKS_8:
        fids_b = micro["fids_by_block"][b]
        n_b = len(fids_b)
        a_tr = micro["alpha_true_by_block"][b].to(DEVICE)
        m_a = grams_gpu[("train_fp_a", b)]
        m_b = grams_gpu[("train_fp_b", b)]
        m_v = grams_gpu[("val_b_fp", b)]
        ea = torch.einsum("ni,ij,nj->n", a_tr, m_a, a_tr).clamp_min(1e-12)
        eb = torch.einsum("ni,ij,nj->n", a_tr, m_b, a_tr).clamp_min(1e-12)
        ev = torch.einsum("ni,ij,nj->n", a_tr, m_v, a_tr).clamp_min(1e-12)

        # Functional equivalence check among top-16 nearest Lorentz/Euclidean neighbors
        z_ab_init = torch.stack([karcher_mean(torch.stack([z_a[f], z_b[f]], dim=0), geometry) for f in fids_b], dim=0)
        dmat_init = manifold_dist_matrix(z_ab_init, z_ab_init, geometry)
        dmat_init.fill_diagonal_(1e9)
        top_k = min(16, n_b - 1)
        cand_nbrs = torch.topk(dmat_init, k=top_k, dim=1, largest=False).indices

        equiv_adj = np.zeros((n_b, n_b), dtype=bool)
        s_vec = np.array([1.0 if float(catalog[f]["gamma"]) >= 0 else -1.0 for f in fids_b])
        ma_proj = a_tr @ m_a
        mb_proj = a_tr @ m_b
        for i in range(n_b):
            for j_idx in range(top_k):
                j = int(cand_nbrs[i, j_idx])
                if i >= j or s_vec[i] != s_vec[j]:
                    continue
                num_tr = float(0.5 * ((ma_proj[i] @ a_tr[j]) + (mb_proj[i] @ a_tr[j])))
                den_tr = max(float(0.5 * (ea[j] + eb[j])), 1e-12)
                diff = a_tr[i] - (num_tr / den_tr) * a_tr[j]
                fvu_tr = float(0.5 * ((diff @ m_a @ diff) / ea[i] + (diff @ m_b @ diff) / eb[i]))
                fvu_val = float((diff @ m_v @ diff) / ev[i])
                if fvu_tr <= 0.15 and fvu_val <= 0.15:
                    equiv_adj[i, j] = equiv_adj[j, i] = True
                    equiv_pairs_count += 1

        clusters = _complete_linkage_equiv_clusters(equiv_adj)
        n_regions_total += len(clusters)

        z_centers_reg, u_views_reg, r_obs_reg = [], [], []
        medoid_pos_reg = []
        for cl in clusters:
            m_fids = [fids_b[p] for p in cl]
            pts_tr = z_tr_stack[m_fids].reshape(-1, z_a.shape[1])
            mu_k = karcher_mean(pts_tr, geometry)
            tan_v = log_map_at(mu_k.unsqueeze(0).expand_as(pts_tr), pts_tr, geometry)
            u_k = inverse_parallel_transport_to_origin(mu_k.unsqueeze(0).expand_as(tan_v), tan_v, geometry)
            z_centers_reg.append(mu_k)
            u_views_reg.append(u_k)
            r_obs_reg.append(float(u_k.norm(dim=-1).max().item()))

            # Functional medoid in cluster
            if len(cl) == 1:
                medoid_pos_reg.append(cl[0])
            else:
                best_m, best_sum = cl[0], float("inf")
                for p1 in cl:
                    tot_f = 0.0
                    for p2 in cl:
                        if p1 != p2:
                            diff_m = a_tr[p1] - a_tr[p2]
                            tot_f += float(0.5 * ((diff_m @ m_a @ diff_m) / ea[p1] + (diff_m @ m_b @ diff_m) / eb[p1]))
                    if tot_f < best_sum:
                        best_sum, best_m = tot_f, p1
                medoid_pos_reg.append(best_m)

        z_centers_t = torch.stack(z_centers_reg, dim=0)
        dmat_reg = manifold_dist_matrix(z_centers_t, z_centers_t, geometry)
        dmat_reg.fill_diagonal_(1e9)
        d_sep_reg, nn_reg_idx = dmat_reg.min(dim=1)
        r_obs_t = torch.tensor(r_obs_reg, device=DEVICE, dtype=torch.float32)
        # Dual-constrained cap WITHOUT artificial 0.20*d_sep inflation
        r_max_t = torch.minimum(1.15 * r_obs_t, 0.42 * d_sep_reg)

        sum_r = r_max_t.unsqueeze(1) + r_max_t.unsqueeze(0)
        pair_ratio = sum_r / dmat_reg
        pair_ratio.fill_diagonal_(0.0)
        max_ratio = float(pair_ratio.max().item())
        assert max_ratio < 1.0 - 1e-6, f"Region overlap in B{b}: {max_ratio}"
        disjoint_ratios.append(max_ratio)

        # SVD empirical subspace per region + map back to factor slots
        med_alpha_b = torch.zeros_like(a_tr)
        pos_to_reg = {p: ri for ri, cl in enumerate(clusters) for p in cl}
        med_pos_list = []
        nn_pos_list = []
        for p, fid in enumerate(fids_b):
            ri = pos_to_reg[p]
            mu_k = z_centers_t[ri]
            u_k = u_views_reg[ri]  # [M_views_cl, 64]
            rmax_k = float(r_max_t[ri].item())

            _, sig, vh = torch.linalg.svd(u_k.double(), full_matrices=False)
            sig_np = sig.cpu().numpy()
            keep = int((sig > 1e-5).sum().item())
            r_sub = max(1, min(MAX_SUB_RANK, keep))
            w_sub = vh[:r_sub].T.float()  # [64, r_sub]
            proj = u_k @ w_sub  # [M_views_cl, r_sub]
            s_ax = 1.15 * proj.abs().max(dim=0).values.clamp_min(1e-5)

            sig_act = sig_np[:r_sub]
            s_sq = sig_act ** 2
            d_eff = float((s_sq.sum() ** 2) / max(float((s_sq ** 2).sum()), 1e-18))
            aniso = float(sig_act[0] / max(float(sig_act[-1]), 1e-8)) if r_sub > 1 else 1.0
            eff_dims.append(d_eff)
            aniso_ratios.append(aniso)
            ranks_list.append(r_sub)

            z_anchor_global[fid] = mu_k
            # If singleton, exact n_tr_views rows; if merged cluster, keep factor's own training views or subsample
            u_views_global[fid] = u_k[:n_tr_views]
            w_basis_global[fid, :, :r_sub] = w_sub
            s_axes_global[fid, :r_sub] = s_ax
            sub_mask_global[fid, :r_sub] = 1.0
            sub_rank_global[fid] = r_sub
            r_max_global[fid] = r_max_t[ri]
            r_obs_global[fid] = r_obs_t[ri]
            d_sep_global[fid] = d_sep_reg[ri]

            m_pos = medoid_pos_reg[ri]
            medoid_fid_global[fid] = int(fids_b[m_pos])
            med_alpha_b[p] = a_tr[m_pos]
            med_pos_list.append(int(m_pos))

            nn_ri = int(nn_reg_idx[ri].item())
            nn_pos_list.append(medoid_pos_reg[nn_ri])

            # Train & val_b_fp coverage inside R_k_max and val_b_fp in-subspace alignment
            d_tr_pts = manifold_dist(z_tr_stack[fid], mu_k.unsqueeze(0).expand_as(z_tr_stack[fid]), geometry)
            cov_train_views.extend((d_tr_pts <= rmax_k + 1e-6).cpu().tolist())
            tan_v = log_map_at(mu_k, z_val[fid], geometry)
            u_v = inverse_parallel_transport_to_origin(mu_k, tan_v, geometry)
            dv_norm = float(u_v.norm().item())
            cov_val_views.append(dv_norm <= rmax_k + 1e-6)
            if dv_norm > 1e-7:
                val_sub_energy_fracs.append(float((w_sub.T @ u_v).norm().item() / dv_norm))

        medoid_alpha_true_by_b[b] = med_alpha_b.cpu()
        medoid_pos_by_b[b] = torch.tensor(med_pos_list, dtype=torch.long)
        nn_pos_by_b[b] = torch.tensor(nn_pos_list, device=DEVICE, dtype=torch.long)

    rmax_np = r_max_global.cpu().numpy()
    robs_np = r_obs_global.cpu().numpy()
    dsep_np = d_sep_global.cpu().numpy()
    return {
        "geometry": geometry,
        "z_anchor": z_anchor_global,
        "u_views": u_views_global,
        "w_basis": w_basis_global,
        "s_axes": s_axes_global,
        "sub_mask": sub_mask_global,
        "sub_rank": sub_rank_global,
        "r_max": r_max_global,
        "r_obs": r_obs_global,
        "d_sep": d_sep_global,
        "nn_pos_by_b": nn_pos_by_b,
        "medoid_pos_by_b": medoid_pos_by_b,
        "medoid_alpha_true_by_b": medoid_alpha_true_by_b,
        "summary": {
            "geometry": geometry,
            "n_total_factors": n_f,
            "n_equiv_pairs_merged": int(equiv_pairs_count),
            "n_regions_total": int(n_regions_total),
            "max_pair_radius_sum_over_dist": round(float(max(disjoint_ratios)), 5),
            "strict_disjointness_verified": bool(max(disjoint_ratios) < 1.0),
            "svd_rank_p10_p50_p90_max": [round(float(x), 1) for x in np.quantile(ranks_list, [0.1, 0.5, 0.9, 1.0])],
            "effective_dim_p10_p50_p90": [round(float(x), 2) for x in np.quantile(eff_dims, [0.1, 0.5, 0.9])],
            "anisotropy_ratio_p10_p50_p90": [round(float(x), 2) for x in np.quantile(aniso_ratios, [0.1, 0.5, 0.9])],
            "r_obs_p10_p50_p90_max": [round(float(x), 4) for x in np.quantile(robs_np, [0.1, 0.5, 0.9, 1.0])],
            "r_max_p10_p50_p90_max": [round(float(x), 4) for x in np.quantile(rmax_np, [0.1, 0.5, 0.9, 1.0])],
            "d_sep_min_p10_p50_p90": [round(float(x), 4) for x in np.quantile(dsep_np, [0.0, 0.1, 0.5, 0.9])],
            "train_10views_inside_rmax_frac": round(float(np.mean(cov_train_views)), 4),
            "val_b_fp_inside_rmax_frac": round(float(np.mean(cov_val_views)), 4),
            "val_b_fp_shift_in_subspace_frac_mean": round(float(np.mean(val_sub_energy_fracs)), 4),
        },
    }


@torch.no_grad()
def verify_anisotropic_manifold_ops(reg: dict, geometry: str) -> dict:
    gen = torch.Generator(device=DEVICE).manual_seed(777)
    mu = reg["z_anchor"]
    uv = reg["u_views"]
    wb = reg["w_basis"]
    sa = reg["s_axes"]
    sm = reg["sub_mask"]
    rmax = reg["r_max"]

    z_hull = sample_geodesic_hull(mu, uv, rmax, geometry, mode="mixed", generator=gen)
    z_ell, rad = sample_empirical_ellipsoid_shell(mu, wb, sa, sm, rmax, 0.1, 1.0, geometry, generator=gen)
    d_hull = manifold_dist(z_hull, mu, geometry)
    d_ell = manifold_dist(z_ell, mu, geometry)
    cap_err = max(float((d_hull - rmax).max().item()), float((d_ell - rmax).max().item()), float((d_ell - rad).abs().max().item()))
    # Check off-subspace residual of ellipsoid sample is near 0
    tan_ell = log_map_at(mu, z_ell, geometry)
    u_ell = inverse_parallel_transport_to_origin(mu, tan_ell, geometry)
    u_proj = torch.einsum("ndr,nr->nd", wb, torch.einsum("ndr,nd->nr", wb, u_ell))
    off_sub_err = float((u_ell - u_proj).norm(dim=-1).max().item())
    sheet_err = float((lorentz_inner(z_ell, z_ell) + 1.0).abs().max().item()) if geometry == "lorentz" else 0.0
    assert cap_err < 1e-3 and off_sub_err < 1e-4 and sheet_err < 1e-4
    return {
        "max_radius_cap_error": float(f"{cap_err:.3e}"),
        "max_off_subspace_residual": float(f"{off_sub_err:.3e}"),
        "max_manifold_sheet_error": float(f"{sheet_err:.3e}"),
        "verified": True,
    }


def train_v84_variant(
    variant_name: str,
    geometry: str,
    mode: str,
    z_calib_map: Dict[str, torch.Tensor],
    reg: dict,
    micro: dict,
    catalog: List[dict],
    grams_gpu: dict,
    eps0_rms: float,
    epochs: int = 360,
    seed: int = 2026,
) -> Tuple[V84RegionDecoder, dict]:
    """Train PacketL1 V84RegionDecoder on frozen phase2_frozen embeddings (uniform factor weight 1.0)."""
    t0 = time.time()
    torch.manual_seed(seed)
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    dec = V84RegionDecoder(geometry=geometry, lat_dim=64, m_l_by_blk=m_l_by_blk).to(DEVICE)

    train_view_pairs: List[Tuple[torch.Tensor, str]] = [
        (z_calib_map["train_fp_a"], "train_fp_a"),
        (z_calib_map["train_fp_b"], "train_fp_b"),
    ]
    for k in sorted(z_calib_map.keys()):
        if k.startswith("A_sub"):
            train_view_pairs.append((z_calib_map[k], "train_fp_a"))
        elif k.startswith("B_sub"):
            train_view_pairs.append((z_calib_map[k], "train_fp_b"))
    z_vf = z_calib_map["val_b_fp"]
    z_v64 = z_calib_map["val_64"]

    fids_by_b = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    g_by_b = {
        b: torch.tensor([abs(float(catalog[f]["gamma"])) for f in micro["fids_by_block"][b]], device=DEVICE, dtype=torch.float32)
        for b in BLOCKS_8
    }
    a_true_by_b = {b: reg["medoid_alpha_true_by_b"][b].to(DEVICE) for b in BLOCKS_8}
    n_prim_by_b = {
        b: torch.tensor([len(pk["prim_ids"]) for pk in micro["basis_by_block"][b]["packets"]], device=DEVICE, dtype=torch.float32)
        for b in BLOCKS_8
    }

    z_anc, u_vw, wb, sa, sm, rmax = (
        reg["z_anchor"], reg["u_views"], reg["w_basis"], reg["s_axes"], reg["sub_mask"], reg["r_max"]
    )
    val_gen = torch.Generator(device=DEVICE).manual_seed(1234)
    val_probes_b = {}
    for b in BLOCKS_8:
        f = fids_by_b[b]
        z_vh = sample_geodesic_hull(z_anc[f], u_vw[f], rmax[f], geometry, mode="mixed", generator=val_gen)
        z_vi, _ = sample_empirical_ellipsoid_shell(z_anc[f], wb[f], sa[f], sm[f], rmax[f], 0.0, 0.90, geometry, generator=val_gen)
        z_vo, _ = sample_empirical_ellipsoid_shell(z_anc[f], wb[f], sa[f], sm[f], rmax[f], 0.90, 1.00, geometry, generator=val_gen)
        val_probes_b[b] = (z_vh, z_vi, z_vo)

    opt = torch.optim.AdamW(dec.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    lam_0 = 1.5e-5

    best_score, best_ep, best_st = float("inf"), 0, None
    for ep in range(1, epochs + 1):
        dec.train()
        opt.zero_grad(set_to_none=True)
        z1, g1 = train_view_pairs[(ep - 1) % len(train_view_pairs)]
        z2, g2 = train_view_pairs[(ep + 4) % len(train_view_pairs)]
        loss_tot = z1.new_zeros(())
        for b in BLOCKS_8:
            f = fids_by_b[b]
            gv, at, np_pkt = g_by_b[b], a_true_by_b[b], n_prim_by_b[b]
            m1, m2 = grams_gpu[(g1, b)], grams_gpu[(g2, b)]

            p_real = realize_alpha(dec.forward_block(z1[f], b), gv)
            l_real = gram_fvu(p_real, at, m1, eps0_rms).mean()

            if mode == "point_only":
                p2 = realize_alpha(dec.forward_block(z2[f], b), gv)
                l2 = gram_fvu(p2, at, m2, eps0_rms).mean()
                l_l1 = lam_0 * 0.5 * ((p_real @ np_pkt).mean() + (p2 @ np_pkt).mean())
                loss_b = 0.5 * (l_real + l2) + l_l1
            elif mode == "region":
                z_hull = sample_geodesic_hull(z_anc[f], u_vw[f], rmax[f], geometry, mode="mixed")
                z_in, _ = sample_empirical_ellipsoid_shell(z_anc[f], wb[f], sa[f], sm[f], rmax[f], 0.0, 0.90, geometry)
                z_out, _ = sample_empirical_ellipsoid_shell(z_anc[f], wb[f], sa[f], sm[f], rmax[f], 0.90, 1.00, geometry)

                p_hull = realize_alpha(dec.forward_block(z_hull, b), gv)
                p_in = realize_alpha(dec.forward_block(z_in, b), gv)
                p_out = realize_alpha(dec.forward_block(z_out, b), gv)

                l_hull = gram_fvu(p_hull, at, m2, eps0_rms).mean()
                l_in = gram_fvu(p_in, at, m2, eps0_rms).mean()
                l_out = gram_fvu(p_out, at, m2, eps0_rms).mean()
                l_cons = gram_fvu(p_out, p_real.detach(), m2, eps0_rms).mean()
                l_l1 = lam_0 * 0.25 * (
                    (p_real @ np_pkt).mean() + (p_hull @ np_pkt).mean() + (p_in @ np_pkt).mean() + (p_out @ np_pkt).mean()
                )
                loss_b = (0.30 * l_real + 0.25 * l_hull + 0.25 * l_in + 0.20 * l_out) + 0.20 * l_cons + l_l1
            else:
                raise ValueError(mode)
            loss_tot = loss_tot + loss_b / float(len(BLOCKS_8))

        loss_tot.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            dec.eval()
            with torch.no_grad():
                v_scores = []
                for b in BLOCKS_8:
                    f, gv, at, mv = fids_by_b[b], g_by_b[b], a_true_by_b[b], grams_gpu[("val_b_fp", b)]
                    pv1 = realize_alpha(dec.forward_block(z_vf[f], b), gv)
                    pv2 = realize_alpha(dec.forward_block(z_v64[f], b), gv)
                    sc_pt = 0.5 * (gram_fvu(pv1, at, mv, eps0_rms).mean() + gram_fvu(pv2, at, mv, eps0_rms).mean())
                    if mode == "region":
                        z_vh, z_vi, z_vo = val_probes_b[b]
                        pvh = realize_alpha(dec.forward_block(z_vh, b), gv)
                        pvi = realize_alpha(dec.forward_block(z_vi, b), gv)
                        pvo = realize_alpha(dec.forward_block(z_vo, b), gv)
                        sc_reg = (gram_fvu(pvh, at, mv, eps0_rms).mean() + gram_fvu(pvi, at, mv, eps0_rms).mean() + gram_fvu(pvo, at, mv, eps0_rms).mean()) / 3.0
                        v_scores.append(float(0.5 * sc_pt + 0.5 * sc_reg))
                    else:
                        v_scores.append(float(sc_pt))
                sc_mean = float(np.mean(v_scores))
                if sc_mean < best_score:
                    best_score, best_ep, best_st = sc_mean, ep, copy.deepcopy(dec.state_dict())

    dec.load_state_dict(best_st)
    dec.eval()
    n_params = sum(p.numel() for p in dec.parameters())
    print(f"  [V8.4 TrackA {variant_name:22s}] enc=phase2_frozen best_ep={best_ep:3d} val_sc={best_score:.5f} time={time.time()-t0:.1f}s", flush=True)
    return dec, {
        "variant_name": variant_name,
        "geometry": geometry,
        "mode": mode,
        "encoder_frozen_source": "phase2_frozen",
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_val_score": round(best_score, 5),
        "n_parameters": int(n_params),
        "runtime_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()
    V84_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    V84_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    check_disk_budget(V84_ARTIFACTS_DIR)

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step4_rep = json.loads((V83_REPORTS_DIR / "step4_v83_blind_decoder_and_flow_report.json").read_text())
    assert step4_rep["provenance"]["H_unified"] == EXPECTED_V83_H_UNIFIED
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)

    enc, _ = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    isolation = verify_four_way_split_isolation(probe, probes)
    assert isolation["test_dataset_loads"] == 0
    del enc, wrapper, experts
    torch.cuda.empty_cache()

    micro, catalog, eps0_rms = mb_pack["micro"], mb_pack["catalog"], float(mb_pack["eps0_rms"])
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items() if k[0] in ("train_fp_a", "train_fp_b", "val_b_fp")}
    op_mode = str(models_ckpt["op_mode"])
    real_sub = ds_pack["real_subviews"]

    # Calibration views ONLY (ZERO audit3_int), encoded with frozen phase2_frozen["encoder"]
    calib_raw = {
        "train_fp_a": (fp_ab["x_even_A"], fp_ab["s_hat_A"]),
        "train_fp_b": (fp_ab["x_even_B"], fp_ab["s_hat_B"]),
        "val_b_fp": (fp_ab["x_even_val"], fp_ab["s_hat_val"]),
        **{sk: (sv["x_even"], sv["s_hat"]) for sk, sv in real_sub.items()},
    }
    z_calib = {}
    for geom_key, geom_name in (("lorentz_64d", "lorentz"), ("euclidean_64d", "euclidean")):
        f_enc = V83FactorEncoder(geometry=geom_name, lat_dim=64, op_mode=op_mode).to(DEVICE)
        f_enc.load_state_dict(models_ckpt["variants"][geom_key]["phase2_frozen"]["encoder"])
        f_enc.eval().requires_grad_(False)
        with torch.no_grad():
            z_calib[geom_name] = {sk: f_enc.encode(xv.to(DEVICE), sv.to(DEVICE)) for sk, (xv, sv) in calib_raw.items()}
        del f_enc
        torch.cuda.empty_cache()

    reg_lor = build_anisotropic_regions("lorentz", z_calib["lorentz"], micro, catalog, grams_gpu)
    reg_euc = build_anisotropic_regions("euclidean", z_calib["euclidean"], micro, catalog, grams_gpu)
    chk_lor = verify_anisotropic_manifold_ops(reg_lor, "lorentz")
    chk_euc = verify_anisotropic_manifold_ops(reg_euc, "euclidean")
    print(f"[V8.4 TrackA Regions Lorentz] {reg_lor['summary']}", flush=True)
    print(f"[V8.4 TrackA Regions Euclid ] {reg_euc['summary']}", flush=True)

    dec_lor_reg, tr_lor_reg = train_v84_variant("lorentz_64d_region", "lorentz", "region", z_calib["lorentz"], reg_lor, micro, catalog, grams_gpu, eps0_rms)
    dec_lor_pt, tr_lor_pt = train_v84_variant("lorentz_64d_point_only", "lorentz", "point_only", z_calib["lorentz"], reg_lor, micro, catalog, grams_gpu, eps0_rms)
    dec_euc_reg, tr_euc_reg = train_v84_variant("euclidean_64d_region", "euclidean", "region", z_calib["euclidean"], reg_euc, micro, catalog, grams_gpu, eps0_rms)

    def _pack_reg(r: dict) -> dict:
        return {
            "z_anchor": r["z_anchor"].cpu(), "u_views": r["u_views"].cpu(),
            "w_basis": r["w_basis"].cpu(), "s_axes": r["s_axes"].cpu(),
            "sub_mask": r["sub_mask"].cpu(), "sub_rank": r["sub_rank"].cpu(),
            "r_max": r["r_max"].cpu(), "r_obs": r["r_obs"].cpu(), "d_sep": r["d_sep"].cpu(),
            "nn_pos_by_b": {b: t.cpu() for b, t in r["nn_pos_by_b"].items()},
            "medoid_pos_by_b": {b: t.cpu() for b, t in r["medoid_pos_by_b"].items()},
        }

    ckpt_path = V84_ARTIFACTS_DIR / "v84_region_decoders.pt"
    atomic_save({
        "op_mode": op_mode,
        "encoder_source": "phase2_frozen",
        "decoders": {
            "lorentz_64d_region": {k: v.cpu() for k, v in dec_lor_reg.state_dict().items()},
            "lorentz_64d_point_only": {k: v.cpu() for k, v in dec_lor_pt.state_dict().items()},
            "euclidean_64d_region": {k: v.cpu() for k, v in dec_euc_reg.state_dict().items()},
        },
        "regions": {"lorentz": _pack_reg(reg_lor), "euclidean": _pack_reg(reg_euc)},
    }, ckpt_path)
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    assert ckpt_mb < 55.0, f"v84_region_decoders.pt too large: {ckpt_mb:.2f} MiB"

    prov = compute_transitive_stage_provenance(
        "MHRON_V84_Step1_Anisotropic_Region_Decoder_Train",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "v83_step4_H_unified": EXPECTED_V83_H_UNIFIED},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"encoder_source": "phase2_frozen", "epochs": 360, "lam_0": 1.5e-5, "max_sub_rank": MAX_SUB_RANK, "r_cap_frac": 0.42, "ec_loop_executed": False},
    )
    rep = {
        "data_split_isolation": isolation,
        "frozen_upstream": {"v83_H_unified": EXPECTED_V83_H_UNIFIED, "op_mode": op_mode, "encoder_source": "phase2_frozen"},
        "region_construction": {"lorentz_64d": reg_lor["summary"], "euclidean_64d": reg_euc["summary"]},
        "manifold_ops_sanity_check": {"lorentz": chk_lor, "euclidean": chk_euc},
        "decoder_training_summary": {"lorentz_64d_region": tr_lor_reg, "lorentz_64d_point_only": tr_lor_pt, "euclidean_64d_region": tr_euc_reg},
        "artifact_size_mib": round(ckpt_mb, 2),
        "ec_loop_executed": False,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(rep, V84_REPORTS_DIR / "step1_v84_region_construction_and_train_report.json")
    print(f"[V8.4 Step 1] COMPLETE in {time.time()-t0:.1f}s (ckpt={ckpt_mb:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
