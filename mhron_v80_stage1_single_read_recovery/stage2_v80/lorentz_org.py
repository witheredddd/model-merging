"""Product Hyperbolic Quotient organization M = H^256 x (H^256 / Z2):
Read/Gate chart H^256 (scale-invariant) x Antipodal Write chart H^256/Z2 (scale- & sign-invariant).
"""
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_v80.cross_layer_flow import FLOW_PAIRS
from stage2_v80.data_splits import (
    ARTIFACTS_DIR,
    BLOCKS,
    DEVICE,
    TASKS,
    WIDTH,
    atomic_json,
    atomic_save,
    get_split_hb4,
    load_experts,
    load_v71_probe,
)
from stage2_v80.relations_and_groups import forward_hidden

DIM = 256
R_MAX = 4.0


def exp_origin(v: torch.Tensor) -> torch.Tensor:
    norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat((norm.cosh(), v * (norm.sinh() / norm)), dim=-1)


def lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -x[..., :1] * y[..., :1] + (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)


def _delta_to_dist_sq(delta: torch.Tensor) -> torch.Tensor:
    delta = delta.clamp_min(0.0)
    big = delta >= 1e-5
    d_big = torch.acosh(1.0 + delta.clamp_min(1e-5))
    return torch.where(big, d_big.square(), 2.0 * delta - (delta * delta) / 3.0)


def lorentz_dist_sq(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    neg_ip = (x[..., 0] * y[..., 0]) - (x[..., 1:] * y[..., 1:]).sum(dim=-1)
    return _delta_to_dist_sq(neg_ip - 1.0)


def lorentz_dist_sq_matrix(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    neg_ip = x[:, :1] @ y[:, :1].T - x[:, 1:] @ y[:, 1:].T
    return _delta_to_dist_sq(neg_ip - 1.0)


def quotient_dist_sq(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact Z2-antipodal quotient hyperbolic distance squared on H^D / {+-spatial}."""
    spatial_ip = (x[..., 1:] * y[..., 1:]).sum(dim=-1).abs()
    neg_ip = (x[..., 0] * y[..., 0]) - spatial_ip
    return _delta_to_dist_sq(neg_ip - 1.0)


def quotient_dist_sq_matrix(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    spatial_ip = (x[:, 1:] @ y[:, 1:].T).abs()
    neg_ip = x[:, :1] @ y[:, :1].T - spatial_ip
    return _delta_to_dist_sq(neg_ip - 1.0)


def lorentz_centroid(z: torch.Tensor) -> torch.Tensor:
    m = z.mean(dim=0, keepdim=True)
    denom = (-lorentz_inner(m, m)).clamp_min(1e-8).sqrt()
    return (m / denom).squeeze(0)


def quotient_centroid(z: torch.Tensor) -> torch.Tensor:
    """Sign-aligned centroid in H^D / Z2."""
    ref = z[0, 1:]
    signs = torch.where((z[:, 1:] @ ref) >= 0, 1.0, -1.0)[:, None]
    aligned = torch.cat((z[:, :1], z[:, 1:] * signs), dim=1)
    return lorentz_centroid(aligned)


def canonicalize_rw(theta: torch.Tensor, cov_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Covariance-aligned, exact scale-invariant canonicalization under T_c(r, b, tau, w) = (c r, c b, c tau, w / c).
    Returns:
      rg: [N, 1539] = [r / ||r||, r_cov / ||r_cov||, b / ||r||, log(tau / ||r||), log(||r|| * ||w||)]
      w_unit: [N, 768] = w / ||w||
    """
    r = theta[:, :768]
    b = theta[:, 768:769]
    tau = theta[:, 769:770]
    w = theta[:, 770:]

    s = r.norm(dim=1, keepdim=True).clamp_min(1e-8)
    wn = w.norm(dim=1, keepdim=True).clamp_min(1e-8)
    r_unit = r / s
    r_cov_raw = r @ cov_mat
    r_cov = r_cov_raw / r_cov_raw.norm(dim=1, keepdim=True).clamp_min(1e-8)
    b_norm = b / s
    log_tau_norm = (tau.clamp_min(1e-12) / s).log()
    log_mag = (s * wn).clamp_min(1e-12).log()
    rg = torch.cat((r_unit, r_cov, b_norm, log_tau_norm, log_mag), dim=1)
    w_unit = w / wn
    return rg, w_unit


def compute_sign_invariants(
    z_src: Tuple[torch.Tensor, torch.Tensor],
    z_dst: Tuple[torch.Tensor, torch.Tensor],
    th_src: torch.Tensor,
    th_dst: torch.Tensor,
) -> torch.Tensor:
    """7-dim physical & geometric invariants for cross-layer signed polarity prediction."""
    zr_s, zw_s = z_src
    zr_d, zw_d = z_dst
    w_s = F.normalize(th_src[:, 770:], dim=-1)
    r_s = F.normalize(th_src[:, :768], dim=-1)
    w_d = F.normalize(th_dst[:, 770:], dim=-1)
    r_d = F.normalize(th_dst[:, :768], dim=-1)

    d_r = lorentz_dist_sq(zr_s, zr_d).clamp_min(0.0).sqrt()
    d_w = quotient_dist_sq(zw_s, zw_d).clamp_min(0.0).sqrt()
    cos_zr = F.cosine_similarity(zr_s[:, 1:], zr_d[:, 1:], dim=-1)
    cos_zw_signed = F.cosine_similarity(zw_s[:, 1:], zw_d[:, 1:], dim=-1)
    return torch.stack(
        (
            (w_s * r_d).sum(dim=-1),
            (w_s * w_d).sum(dim=-1),
            (r_s * r_d).sum(dim=-1),
            d_r,
            d_w,
            cos_zr,
            cos_zw_signed,
        ),
        dim=-1,
    )


class ResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ProductLorentzOrganizer(nn.Module):
    """Shared Product Manifold H^256 x (H^256 / Z2) across blocks B5, B6, B7."""

    def __init__(self, theta_by_block: Dict[int, torch.Tensor], cov_mats: torch.Tensor, dim: int = DIM):
        super().__init__()
        self.dim = dim
        self.register_buffer("cov_mats", cov_mats.float())

        rg_list, w_list = [], []
        for b_idx, b in enumerate(BLOCKS):
            rg_b, w_b = canonicalize_rw(theta_by_block[b], self.cov_mats[b_idx])
            rg_list.append(rg_b)
            w_list.append(w_b)
        rg_all = torch.cat(rg_list, dim=0)
        w_all = torch.cat(w_list, dim=0)

        self.register_buffer("rg_mean", rg_all.mean(dim=0))
        parts = rg_all.split([768, 768, 1, 1, 1], dim=1)
        rg_scale = torch.cat([p.std().clamp_min(1e-6).expand(p.shape[1]) for p in parts])
        self.register_buffer("rg_scale", rg_scale)
        self.register_buffer("w_scale", w_all.std().clamp_min(1e-6))

        # PCA-initialized linear skips for Read/cov and Write charts
        self.r_skip = nn.Linear(768, dim, bias=False)
        self.w_skip = nn.Linear(768, dim, bias=False)
        with torch.no_grad():
            r_cov_all = rg_all[:, 768:1536]
            r_cov_c = r_cov_all - r_cov_all.mean(0, keepdim=True)
            _, _, v_r = torch.linalg.svd(r_cov_c[::8], full_matrices=False)
            self.r_skip.weight.copy_(v_r[:dim])
            _, _, v_w = torch.linalg.svd(w_all[::8], full_matrices=False)
            self.w_skip.weight.copy_(v_w[:dim])

        # Read/Gate chart E_R -> H^256
        self.r_mlp = nn.Sequential(
            nn.Linear(1539, 768),
            nn.SiLU(),
            ResBlock(768),
            nn.LayerNorm(768),
            nn.Linear(768, dim),
        )
        nn.init.normal_(self.r_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.r_mlp[-1].bias)

        # Odd-equivariant Write chart E_W -> H^256 / Z2 (exact E_W(-w) = -E_W(w) in tangent!)
        self.w_mlp = nn.Sequential(
            nn.Linear(768, 512),
            nn.SiLU(),
            ResBlock(512),
            nn.LayerNorm(512),
            nn.Linear(512, dim),
        )
        nn.init.normal_(self.w_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.w_mlp[-1].bias)

        self.register_buffer("radial_r", torch.tensor(1.0))
        self.register_buffer("radial_w", torch.tensor(1.0))
        self.log_alpha_r = nn.Parameter(torch.zeros(()))
        self.log_alpha_w = nn.Parameter(torch.zeros(()))
        self.log_temp_h = nn.Parameter(torch.full((len(BLOCKS),), math.log(0.15)))

        # Phase 2 low-DOF cross-layer parameters: 4 scalars per pair + 7-dim sign predictor
        self.flow_beta_pop = nn.Parameter(torch.full((len(FLOW_PAIRS),), 0.5))
        self.flow_beta_r = nn.Parameter(torch.full((len(FLOW_PAIRS),), 0.5))
        self.flow_beta_w = nn.Parameter(torch.full((len(FLOW_PAIRS),), 0.5))
        self.flow_beta_skip = nn.Parameter(torch.full((len(FLOW_PAIRS),), 1.0))
        self.sign_lin = nn.Linear(7, 1)
        self.sign_mlp = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 1))

        self.to(cov_mats.device)
        with torch.no_grad():
            vr, vw = self._tangents(theta_by_block[BLOCKS[0]][::6], 0)
            self.radial_r.copy_(vr.norm(dim=1).median().clamp_min(1e-6))
            self.radial_w.copy_(vw.norm(dim=1).median().clamp_min(1e-6))

    def _tangents(self, theta: torch.Tensor, block_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rg, w_unit = canonicalize_rw(theta, self.cov_mats[block_idx])
        rg_std = (rg - self.rg_mean) / self.rg_scale
        r_cov = rg[:, 768:1536]
        vr = self.r_skip(r_cov) + self.r_mlp(rg_std)

        w_in = w_unit / self.w_scale
        # Exact odd equivariance: v_W(-w) == -v_W(w)
        vw = self.w_skip(w_unit) + 0.5 * (self.w_mlp(w_in) - self.w_mlp(-w_in))
        return vr, vw

    def encode(self, theta: torch.Tensor, block_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        vr, vw = self._tangents(theta, block_idx)
        vr = vr / self.radial_r
        vw = vw / self.radial_w
        nr = vr.norm(dim=1, keepdim=True).clamp_min(1e-8)
        nw = vw.norm(dim=1, keepdim=True).clamp_min(1e-8)
        zr = exp_origin(vr * (R_MAX * torch.tanh(nr / R_MAX) / nr))
        zw = exp_origin(vw * (R_MAX * torch.tanh(nw / R_MAX) / nw))
        return zr, zw

    def product_dist_sq(self, z_a: Tuple[torch.Tensor, torch.Tensor], z_b: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        ar = self.log_alpha_r.exp()
        aw = self.log_alpha_w.exp()
        return ar * lorentz_dist_sq(z_a[0], z_b[0]) + aw * quotient_dist_sq(z_a[1], z_b[1])

    def product_dist_sq_matrix(self, z_a: Tuple[torch.Tensor, torch.Tensor], z_b: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        ar = self.log_alpha_r.exp()
        aw = self.log_alpha_w.exp()
        return ar * lorentz_dist_sq_matrix(z_a[0], z_b[0]) + aw * quotient_dist_sq_matrix(z_a[1], z_b[1])

    def directed_score(
        self,
        z_src: Tuple[torch.Tensor, torch.Tensor],
        z_dst: Tuple[torch.Tensor, torch.Tensor],
        th_src: torch.Tensor,
        th_dst: torch.Tensor,
        log_pop_dst: torch.Tensor,
        pair_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dr2 = lorentz_dist_sq_matrix(z_src[0], z_dst[0])
        dw2 = quotient_dist_sq_matrix(z_src[1], z_dst[1])
        wr_abs = (F.normalize(th_src[:, 770:], dim=-1) @ F.normalize(th_dst[:, :768], dim=-1).T).abs()

        bp = F.softplus(self.flow_beta_pop[pair_idx])
        br = F.softplus(self.flow_beta_r[pair_idx])
        bw = F.softplus(self.flow_beta_w[pair_idx])
        bs = F.softplus(self.flow_beta_skip[pair_idx])

        geom_only = -br * dr2 - bw * dw2
        geom_plus_skip = geom_only + bs * wr_abs
        full = geom_plus_skip + bp * log_pop_dst[None, :]
        return full, geom_only, geom_plus_skip

    def sign_logit(self, inv_feat: torch.Tensor) -> torch.Tensor:
        return (self.sign_lin(inv_feat) + self.sign_mlp(inv_feat)).squeeze(-1)


@torch.no_grad()
def compute_train_covariance_mats(wrapper, experts: dict, probe: dict) -> torch.Tensor:
    hb4_pub_A = torch.cat([get_split_hb4(probe, "train_fp_a", t, n_imgs=128) for t in range(3)], dim=1)
    cov_mats = []
    for block in BLOCKS:
        h = forward_hidden(wrapper, hb4_pub_A, experts, None, block).flatten(0, 1)
        hc = h - h.mean(dim=0, keepdim=True)
        cov = (hc.T @ hc) / max(len(hc), 1)
        evals, evecs = torch.linalg.eigh(cov.double())
        c_mat = (evecs * evals.clamp_min(1e-4).sqrt()[None, :]) @ evecs.T
        cov_mats.append(c_mat.float())
    return torch.stack(cov_mats, dim=0)


@torch.no_grad()
def _proj_double(z: torch.Tensor) -> torch.Tensor:
    zd = z.double()
    z0 = torch.sqrt(1.0 + zd[:, 1:].square().sum(dim=1, keepdim=True))
    return torch.cat((z0, zd[:, 1:]), dim=1)


@torch.no_grad()
def verify_invariances(net: ProductLorentzOrganizer, theta: torch.Tensor) -> dict:
    net.eval()
    sub = theta[:2048]
    zr0, zw0 = net.encode(sub, 0)
    zr0_d, zw0_d = _proj_double(zr0), _proj_double(zw0)

    scale_errs = {}
    for c in (0.05, 0.2, 5.0, 20.0):
        tc = sub.clone()
        tc[:, :770] *= c
        tc[:, 770:] /= c
        zrc, zwc = net.encode(tc, 0)
        zrc_d, zwc_d = _proj_double(zrc), _proj_double(zwc)
        dr = lorentz_dist_sq(zr0_d, zrc_d).clamp_min(0.0).sqrt()
        dw = quotient_dist_sq(zw0_d, zwc_d).clamp_min(0.0).sqrt()
        scale_errs[str(c)] = float((dr + dw).max())

    neg_w = sub.clone()
    neg_w[:, 770:] *= -1.0
    zrn, zwn = net.encode(neg_w, 0)
    zrn_d, zwn_d = _proj_double(zrn), _proj_double(zwn)
    dr_neg = lorentz_dist_sq(zr0_d, zrn_d).clamp_min(0.0).sqrt()
    dw_neg = quotient_dist_sq(zw0_d, zwn_d).clamp_min(0.0).sqrt()
    sign_err = float((dr_neg + dw_neg).max())

    # Also verify exact odd-equivariance on Write chart: z_W(-w) == (z_0, -z_{1:})
    odd_linf = float((zwn_d[:, 1:] + zw0_d[:, 1:]).abs().max())

    report = {
        "max_scale_dist": max(scale_errs.values()),
        "scale_dists": scale_errs,
        "max_write_sign_quotient_dist": sign_err,
        "max_write_odd_equivariance_linf": odd_linf,
        "passed": max(scale_errs.values()) < 1e-4 and sign_err < 1e-4 and odd_linf < 1e-4,
    }
    assert report["passed"], f"Invariance gate failed: {report}"
    return report


@torch.no_grad()
def auroc_from_pairs(scores_pos: torch.Tensor, scores_neg: torch.Tensor) -> float:
    if len(scores_pos) == 0 or len(scores_neg) == 0:
        return 0.5
    diff = scores_pos[:, None] - scores_neg[None, :]
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean())


@torch.no_grad()
def encode_all(net: ProductLorentzOrganizer, th: torch.Tensor, block_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    zr_list, zw_list = [], []
    for x in th.split(2048):
        zr, zw = net.encode(x, block_idx)
        zr_list.append(zr)
        zw_list.append(zw)
    return torch.cat(zr_list, dim=0), torch.cat(zw_list, dim=0)


@torch.no_grad()
def evaluate_horizontal(
    net: ProductLorentzOrganizer,
    theta_gpu: Dict[int, torch.Tensor],
    block_data: Dict[int, dict],
    split_key: str = "val_bench",
) -> Tuple[dict, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
    net.eval()
    layers_out = {}
    z_cache = {}
    for b_idx, block in enumerate(BLOCKS):
        bd = block_data[block]
        zr, zw = encode_all(net, theta_gpu[block], b_idx)
        z_cache[block] = (zr, zw)
        bench = bd[split_key]
        valid = bench["valid"].to(DEVICE)
        yv = (zr[valid], zw[valid])
        hits = []
        for q, target in zip(bench["queries"].to(DEVICE).split(128), bench["truth"].to(DEVICE).split(128)):
            score = -net.product_dist_sq_matrix((zr[q], zw[q]), yv)
            score.masked_fill_(q[:, None] == valid[None, :], -torch.inf)
            pred = valid[score.topk(16, dim=1).indices]
            hits.append((pred[:, :, None] == target[:, None, :]).any(2).float())
        r16 = float(torch.cat(hits).mean())

        a_src = bench["anti_src"].to(DEVICE)
        a_pos = bench["anti_pos"].to(DEVICE)
        a_neg = bench["anti_neg"].to(DEVICE)
        s_pos = -net.product_dist_sq((zr[a_src], zw[a_src]), (zr[a_pos], zw[a_pos]))
        s_neg = -net.product_dist_sq((zr[a_src], zw[a_src]), (zr[a_neg], zw[a_neg]))
        anti_auroc = auroc_from_pairs(s_pos, s_neg)
        rad_r = zr[:, 0].clamp_min(1.0).acosh()
        rad_w = zw[:, 0].clamp_min(1.0).acosh()
        layers_out[str(block)] = {
            "recall16": r16,
            "anticorr_auroc": anti_auroc,
            "anticorr_pairs": int(len(a_src)),
            "radius_r_median": float(rad_r.median()),
            "radius_w_median": float(rad_w.median()),
        }
    return {
        "layers": layers_out,
        "min_recall16": min(v["recall16"] for v in layers_out.values()),
        "min_anticorr_auroc": min(v["anticorr_auroc"] for v in layers_out.values()),
    }, z_cache


@torch.no_grad()
def evaluate_flow(
    net: ProductLorentzOrganizer,
    theta_gpu: Dict[int, torch.Tensor],
    z_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    flow_data: dict,
    split_key: str = "val_bench",
) -> dict:
    net.eval()
    impact_key = "val_impact" if split_key == "val_bench" else "test_impact"
    signed_key = "val_signed" if split_key == "val_bench" else "test_signed"
    flow_rows = []
    for p_idx, (src, dst) in enumerate(FLOW_PAIRS):
        th_s_all, th_d_all = theta_gpu[src], theta_gpu[dst]
        zr_s_all, zw_s_all = z_cache[src]
        zr_d_all, zw_d_all = z_cache[dst]
        for t_idx, task in enumerate(TASKS):
            f = flow_data[(src, dst, task)]
            imp = f[impact_key].to(DEVICE)
            sig = f[signed_key].to(DEVICE)
            keep = (~f["seen"].to(DEVICE)) & (imp.sum(1) > 0)
            if not keep.any():
                continue
            src_idx = t_idx * WIDTH + f["ids"].to(DEVICE)[keep]
            dst_sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
            z_src = (zr_s_all[src_idx], zw_s_all[src_idx])
            z_dst = (zr_d_all[dst_sl], zw_d_all[dst_sl])
            th_src = th_s_all[src_idx]
            th_dst = th_d_all[dst_sl]
            pop = f["train_impact"][f["seen"]].mean(0).to(DEVICE)
            log_pop = pop.clamp_min(1e-6).log()

            full, geom_only, geom_skip = net.directed_score(z_src, z_dst, th_src, th_dst, log_pop, p_idx)
            goal = imp[keep].topk(16, dim=1).indices
            def r16(sc):
                return float((sc.topk(16, dim=1).indices[:, :, None] == goal[:, None, :]).any(2).float().mean())

            r16_dir = r16(full)
            r16_geom = r16(geom_only)
            r16_gskip = r16(geom_skip)
            r16_pop = r16(pop.expand_as(full))

            s_target = sig[keep].gather(1, goal)
            mask_sig = s_target.abs() > 1e-4
            if mask_sig.any():
                r_i, c_j = torch.where(mask_sig)
                d_idx = goal[r_i, c_j]
                inv_f = compute_sign_invariants(
                    (z_src[0][r_i], z_src[1][r_i]),
                    (z_dst[0][d_idx], z_dst[1][d_idx]),
                    th_src[r_i],
                    th_dst[d_idx],
                )
                s_logit = net.sign_logit(inv_f)
                s_acc = float(((s_logit > 0) == (s_target[r_i, c_j] > 0)).float().mean())
            else:
                s_acc = 0.5

            flow_rows.append(
                {
                    "src": src,
                    "dst": dst,
                    "task": task,
                    "geometry_only_recall16": r16_geom,
                    "geom_plus_skip_recall16": r16_gskip,
                    "directed_recall16": r16_dir,
                    "popularity_recall16": r16_pop,
                    "sign_acc": s_acc,
                }
            )
    return {
        "flow": flow_rows,
        "flow_beat_pop_frac": float(sum(r["directed_recall16"] > r["popularity_recall16"] for r in flow_rows) / max(len(flow_rows), 1)),
        "flow_mean_dir_minus_pop": float(sum(r["directed_recall16"] - r["popularity_recall16"] for r in flow_rows) / max(len(flow_rows), 1)),
        "flow_mean_sign_acc": float(sum(r["sign_acc"] for r in flow_rows) / max(len(flow_rows), 1)),
    }


@torch.no_grad()
def mine_hard_negatives(net: ProductLorentzOrganizer, theta_gpu: Dict[int, torch.Tensor], block_data: Dict[int, dict]) -> Dict[int, dict]:
    net.eval()
    mined = {}
    for b_idx, block in enumerate(BLOCKS):
        bd = block_data[block]
        th = theta_gpu[block]
        rel = bd["relations"]
        usable = rel["usable"].to(DEVICE)
        edges = rel["edges"].to(DEVICE).clone()
        valid = rel["valid"].to(DEVICE).clone()
        u_views = rel["u_views"].to(DEVICE).clone()

        zr, zw = encode_all(net, th, b_idx)
        ids = torch.where(usable)[0]
        for ix in ids.split(512):
            d2 = net.product_dist_sq_matrix((zr[ix], zw[ix]), (zr, zw))
            d2.scatter_(1, ix[:, None], 1e9)
            d2.scatter_(1, edges[ix, :32], 1e9)
            d2[:, ~usable] = 1e9
            hard = (-d2).topk(16, dim=1).indices
            edges[ix, 32:48] = hard
            valid[ix, 32:48] = True
            u_views[ix, :, 32:48] = 0.0

        # 16 top positives + 8 hard false geometric negatives = 24 candidates
        cands_24 = torch.cat((edges[:, :16], edges[:, 32:40]), dim=1)
        valid_24 = torch.cat((valid[:, :16], valid[:, 32:40]), dim=1)
        u_24 = torch.cat((u_views[:, :, :16], u_views[:, :, 32:40]), dim=2)
        pos_24 = valid_24[:, None, :] & (u_24 > 0.01)

        u_m = u_24[usable]
        pos_m = pos_24[usable]
        pos_cnt = pos_m.sum(-1).float().clamp_min(1.0)
        target_ent = float(pos_cnt.log().mean() * 0.65)
        low, high = 0.005, 1.0
        for _ in range(18):
            mid = math.sqrt(low * high)
            p = (u_m / mid).masked_fill(~pos_m, -1e8).softmax(-1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()
            if float(ent) < target_ent:
                low = mid
            else:
                high = mid

        mined[block] = {
            "usable_ids": ids,
            "pos_32": edges[:, :32],
            "cands_24": cands_24,
            "valid_24": valid_24,
            "pos_24": pos_24,
            "u_24": u_24,
            "tf": high,
        }
    return mined


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    cov_mats = compute_train_covariance_mats(wrapper, experts, probe)
    del wrapper, enc
    torch.cuda.empty_cache()

    manifest = json.loads((ARTIFACTS_DIR / "stage1_manifest.json").read_text())
    m_sha = manifest["manifest_sha256"]

    block_data = {b: torch.load(ARTIFACTS_DIR / f"B{b}_relations_groups.pt", map_location="cpu", weights_only=False) for b in BLOCKS}
    for b, bd in block_data.items():
        assert bd["manifest_sha256"] == m_sha
    theta_gpu = {b: block_data[b]["theta"].to(DEVICE) for b in BLOCKS}

    flow_data = {}
    for src, dst in FLOW_PAIRS:
        for task in TASKS:
            f = torch.load(ARTIFACTS_DIR / f"flow_{src}_{dst}_{task}.pt", map_location="cpu", weights_only=False)
            assert f["manifest_sha256"] == m_sha
            flow_data[(src, dst, task)] = f

    net = ProductLorentzOrganizer(theta_gpu, cov_mats, dim=DIM).to(DEVICE)
    inv_init = verify_invariances(net, theta_gpu[BLOCKS[0]])
    print("INIT_INVARIANCE_OK", inv_init, flush=True)

    init_horiz, z_init = evaluate_horizontal(net, theta_gpu, block_data, split_key="val_bench")
    init_flow = evaluate_flow(net, theta_gpu, z_init, flow_data, split_key="val_bench")
    init_eval = {**init_horiz, **init_flow}
    print("INIT_VAL_EVAL", json.dumps(init_horiz["layers"]), flush=True)

    block_groups = {b: [g["global_ids"].to(DEVICE) for g in block_data[b]["groups"]] for b in BLOCKS}

    gpu_flows = []
    for p_idx, (src, dst) in enumerate(FLOW_PAIRS):
        for t_idx, task in enumerate(TASKS):
            f = flow_data[(src, dst, task)]
            seen = f["seen"]
            imp = f["train_impact"][seen].to(DEVICE)
            sig = f["train_signed"][seen].to(DEVICE)
            ids = f["ids"][seen].to(DEVICE)
            log_pop = imp.mean(0).clamp_min(1e-6).log()
            pos_mask = imp.sum(1) > 0
            if pos_mask.any():
                th_s_sub = theta_gpu[src][t_idx * WIDTH + ids[pos_mask]]
                th_d_sub = theta_gpu[dst][t_idx * WIDTH : (t_idx + 1) * WIDTH]
                wr_abs = (F.normalize(th_s_sub[:, 770:], dim=-1) @ F.normalize(th_d_sub[:, :768], dim=-1).T).abs()
                gpu_flows.append(
                    (
                        p_idx,
                        src,
                        dst,
                        t_idx,
                        ids[pos_mask],
                        imp[pos_mask],
                        sig[pos_mask],
                        log_pop,
                        wr_abs,
                        f["scale"],
                    )
                )

    # =========================================================================
    # PHASE 1: Horizontal Product-Manifold Organization (2000 steps)
    # =========================================================================
    enc_params = (
        list(net.r_skip.parameters())
        + list(net.w_skip.parameters())
        + list(net.r_mlp.parameters())
        + list(net.w_mlp.parameters())
        + [net.log_alpha_r, net.log_alpha_w, net.log_temp_h]
    )
    opt1 = torch.optim.AdamW(enc_params, lr=4e-4, weight_decay=1e-3, fused=True)
    steps_p1 = 2000
    batch_h = 384
    best_r16 = -1.0
    best_p1_state = None
    history = []
    mined = None

    for step in range(1, steps_p1 + 1):
        if (step - 1) % 400 == 0:
            mined = mine_hard_negatives(net, theta_gpu, block_data)

        net.train()
        prog = (step - 1) / steps_p1
        opt1.param_groups[0]["lr"] = 4e-4 * (0.1 + 0.9 * (math.cos(prog * math.pi / 2) ** 2))

        l_horiz = torch.zeros((), device=DEVICE)
        l_group = torch.zeros((), device=DEVICE)
        for b_idx, block in enumerate(BLOCKS):
            m = mined[block]
            th = theta_gpu[block]
            pick = m["usable_ids"][torch.randint(len(m["usable_ids"]), (batch_h,), device=DEVICE)]
            cands = m["cands_24"][pick]  # [B, 24]
            all_ids = torch.cat((pick, cands.flatten()))
            uniq, inv = torch.unique(all_ids, return_inverse=True)
            zr_u, zw_u = net.encode(th[uniq], b_idx)
            zr_src, zw_src = zr_u[inv[:batch_h]], zw_u[inv[:batch_h]]
            zr_c = zr_u[inv[batch_h:]].view(batch_h, 24, DIM + 1)
            zw_c = zw_u[inv[batch_h:]].view(batch_h, 24, DIM + 1)

            d2_24 = net.product_dist_sq((zr_src[:, None, :], zw_src[:, None, :]), (zr_c, zw_c))
            d2_batch = net.product_dist_sq_matrix((zr_src, zw_src), (zr_src, zw_src))
            is_pos_in_batch = (pick[None, :, None] == m["pos_32"][pick][:, None, :]).any(dim=-1)
            batch_valid = (pick[:, None] != pick[None, :]) & (~is_pos_in_batch)

            temp_h = net.log_temp_h[b_idx].exp().clamp(0.02, 10.0)
            logits_24 = (-d2_24 / temp_h).masked_fill(~m["valid_24"][pick], -1e8)
            logits_b = (-d2_batch / temp_h).masked_fill(~batch_valid, -1e8)
            logp_all = torch.cat((logits_24, logits_b), dim=1).log_softmax(dim=-1)

            pos_m = m["pos_24"][pick]
            teacher_24 = (m["u_24"][pick] / m["tf"]).masked_fill(~pos_m, -1e8).softmax(dim=-1)
            l_horiz = l_horiz - (teacher_24 * logp_all[:, None, :24]).sum(dim=-1).mean()

            grps = block_groups[block]
            if grps:
                g_picks = [grps[int(i)] for i in torch.randint(len(grps), (8,), device=DEVICE).tolist()]
                flat_ids = torch.cat(g_picks)
                zrg_all, zwg_all = net.encode(th[flat_ids], b_idx)
                off = 0
                g_losses = []
                for g_ids in g_picks:
                    k = len(g_ids)
                    zrg = zrg_all[off : off + k]
                    zwg = zwg_all[off : off + k]
                    off += k
                    zrc = lorentz_centroid(zrg).detach()
                    zwc = quotient_centroid(zwg).detach()
                    g_losses.append(net.product_dist_sq((zrg, zwg), (zrc[None, :], zwc[None, :])).mean())
                l_group = l_group + torch.stack(g_losses).mean() / len(BLOCKS)

        l_horiz = l_horiz / len(BLOCKS)
        loss = l_horiz + 0.05 * l_group
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 1.0, error_if_nonfinite=True)
        opt1.step()

        if step % 200 == 0 or step == 1:
            row = {"phase": 1, "step": step, "l_horiz": float(l_horiz.detach()), "l_group": float(l_group.detach())}
            if step % 400 == 0:
                ev_h, _ = evaluate_horizontal(net, theta_gpu, block_data, split_key="val_bench")
                row["val_min_r16"] = ev_h["min_recall16"]
                row["val_layers"] = {k: round(v["recall16"], 4) for k, v in ev_h["layers"].items()}
                row["val_min_anti_auroc"] = ev_h["min_anticorr_auroc"]
                if ev_h["min_recall16"] > best_r16:
                    best_r16 = ev_h["min_recall16"]
                    best_p1_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                print(
                    f"P1 STEP {step:4d} horiz={row['l_horiz']:.4f} val_layers={row['val_layers']} anti={ev_h['min_anticorr_auroc']:.4f}",
                    flush=True,
                )
            else:
                print(f"P1 STEP {step:4d} horiz={row['l_horiz']:.4f} grp={row['l_group']:.4f}", flush=True)
            history.append(row)

    if best_p1_state is not None:
        net.load_state_dict(best_p1_state)

    # =========================================================================
    # PHASE 2: Low-DOF Cross-Layer Flow & Polarity (300 steps, encoder frozen)
    # =========================================================================
    for p in enc_params:
        p.requires_grad_(False)
    net.eval()
    with torch.no_grad():
        z_frozen = {b: encode_all(net, theta_gpu[b], b_idx) for b_idx, b in enumerate(BLOCKS)}
        flow_d2 = {}
        for p_idx, src, dst, t_idx, f_ids, imp, sig, log_pop, wr_abs, scale in gpu_flows:
            src_idx = t_idx * WIDTH + f_ids
            dst_sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
            z_s = (z_frozen[src][0][src_idx], z_frozen[src][1][src_idx])
            z_d = (z_frozen[dst][0][dst_sl], z_frozen[dst][1][dst_sl])
            dr2 = lorentz_dist_sq_matrix(z_s[0], z_d[0])
            dw2 = quotient_dist_sq_matrix(z_s[1], z_d[1])
            # Precompute sign invariants for top-32 impacted pairs
            top32 = imp.topk(32, dim=1).indices
            s_vals = sig.gather(1, top32)
            s_mask = s_vals.abs() > 1e-4
            ri, cj = torch.where(s_mask)
            d_col = top32[ri, cj]
            inv_f = compute_sign_invariants(
                (z_s[0][ri], z_s[1][ri]),
                (z_d[0][d_col], z_d[1][d_col]),
                theta_gpu[src][src_idx[ri]],
                theta_gpu[dst][t_idx * WIDTH + d_col],
            )
            s_lbl = (s_vals[ri, cj] > 0).float()
            flow_d2[(p_idx, t_idx)] = (dr2, dw2, inv_f, s_lbl)

    flow_params = [net.flow_beta_pop, net.flow_beta_r, net.flow_beta_w, net.flow_beta_skip] + list(
        net.sign_lin.parameters()
    ) + list(net.sign_mlp.parameters())
    opt2 = torch.optim.AdamW(flow_params, lr=5e-3, weight_decay=1e-2, fused=True)
    steps_p2 = 300
    best_p2_score = -1e9
    best_p2_state = None

    for step in range(1, steps_p2 + 1):
        net.train()
        prog = (step - 1) / steps_p2
        opt2.param_groups[0]["lr"] = 5e-3 * (0.1 + 0.9 * (math.cos(prog * math.pi / 2) ** 2))

        l_vert_kl = torch.zeros((), device=DEVICE)
        l_vert_sig = torch.zeros((), device=DEVICE)
        for p_idx, src, dst, t_idx, f_ids, imp, sig, log_pop, wr_abs, scale in gpu_flows:
            dr2, dw2, inv_f, s_lbl = flow_d2[(p_idx, t_idx)]
            bp = F.softplus(net.flow_beta_pop[p_idx])
            br = F.softplus(net.flow_beta_r[p_idx])
            bw = F.softplus(net.flow_beta_w[p_idx])
            bs = F.softplus(net.flow_beta_skip[p_idx])
            logits_v = bp * log_pop[None, :] - br * dr2 - bw * dw2 + bs * wr_abs
            p_t = (imp / max(scale * 0.03, 1e-4)).masked_fill(imp <= 0, -1e8).softmax(dim=-1)
            l_vert_kl = l_vert_kl - (p_t * logits_v.log_softmax(dim=-1)).sum(dim=-1).mean() / len(gpu_flows)

            if len(inv_f) > 0:
                s_log = net.sign_logit(inv_f)
                l_vert_sig = l_vert_sig + F.binary_cross_entropy_with_logits(s_log, s_lbl) / len(gpu_flows)

        loss2 = l_vert_kl + 0.5 * l_vert_sig
        opt2.zero_grad(set_to_none=True)
        loss2.backward()
        opt2.step()

        if step % 50 == 0:
            ev_f = evaluate_flow(net, theta_gpu, z_frozen, flow_data, split_key="val_bench")
            score2 = ev_f["flow_beat_pop_frac"] + 5.0 * ev_f["flow_mean_dir_minus_pop"] + 0.5 * ev_f["flow_mean_sign_acc"]
            if score2 > best_p2_score:
                best_p2_score = score2
                best_p2_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"P2 STEP {step:4d} kl={float(l_vert_kl):.4f} sig={float(l_vert_sig):.4f} "
                f"beat_pop={ev_f['flow_beat_pop_frac']:.2f} diff={ev_f['flow_mean_dir_minus_pop']:+.5f} sign={ev_f['flow_mean_sign_acc']:.3f}",
                flush=True,
            )
            history.append({"phase": 2, "step": step, "l_vert_kl": float(l_vert_kl), "l_vert_sig": float(l_vert_sig), **ev_f})

    if best_p2_state is not None:
        net.load_state_dict(best_p2_state)
    net.eval()

    inv_final = verify_invariances(net, theta_gpu[BLOCKS[0]])
    val_horiz, z_final = evaluate_horizontal(net, theta_gpu, block_data, split_key="val_bench")
    val_flow = evaluate_flow(net, theta_gpu, z_final, flow_data, split_key="val_bench")
    val_final = {**val_horiz, **val_flow}

    group_centroids = {}
    with torch.no_grad():
        for block in BLOCKS:
            zr_all, zw_all = z_final[block]
            for g in block_data[block]["groups"]:
                g_ids = g["global_ids"].to(DEVICE)
                group_centroids[g["group_id"]] = (
                    lorentz_centroid(zr_all[g_ids]).cpu(),
                    quotient_centroid(zw_all[g_ids]).cpu(),
                )

    atomic_save(
        {
            "manifest_sha256": m_sha,
            "manifold": "H^256 x (H^256 / Z2)",
            "dim": DIM,
            "r_max": R_MAX,
            "model": net.state_dict(),
            "invariance_init": inv_init,
            "invariance_final": inv_final,
            "init_val_eval": init_eval,
            "best_val_eval": val_final,
            "group_centroids": group_centroids,
            "history": history,
        },
        ARTIFACTS_DIR / "lorentz_org.pt",
    )
    atomic_json(
        {
            "manifest_sha256": m_sha,
            "manifold": "H^256 x (H^256 / Z2)",
            "dim": DIM,
            "invariance_final": inv_final,
            "init_val_eval": init_eval,
            "best_val_eval": val_final,
            "n_group_centroids": len(group_centroids),
            "history": history,
        },
        ARTIFACTS_DIR / "lorentz_history.json",
    )
    print(
        "LORENTZ_DONE val_layers=",
        {k: round(v["recall16"], 4) for k, v in val_final["layers"].items()},
        "anti=",
        round(val_final["min_anticorr_auroc"], 4),
        "flow=",
        round(val_final["flow_beat_pop_frac"], 3),
        "sign=",
        round(val_final["flow_mean_sign_acc"], 4),
        flush=True,
    )


if __name__ == "__main__":
    main()
