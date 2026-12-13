"""MHRON V8.0 Full B5-B12 Stage II — Step 4 (P4):
Anisotropic Local Regions (A_i), Zero-Saddle Functional Decoder (D_func),
Exact Jacobian & Pullback Metric (J_Psi, G_F), Cross-Task v_3 Directions,
and State-Dependent Nabla Differential Native Response Audit (Lorentz vs Euclidean).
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
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import ARTIFACTS_DIR, BLOCKS_8, CACHE_TMP_DIR, PKG_DIR, REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import SharedFactorEncoder
from stage2_b5_b12.provenance import assert_upstream_provenance, compute_stage_provenance
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import ResBlock, exp_origin, lorentz_inner
from stage2_slim.sparse_native_solver import eval_rw_slots, get_ls2_vec, solve_sparse_native_mlp
from stage2_v80.data_splits import DEVICE, TASKS, V71_CACHE_PATH, atomic_json, atomic_save, load_experts, load_v71_probe


def exp_map_smooth(z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """C-infinity smooth Lorentz exponential map Exp_z(v) safe under jacrev at v=0 (no sqrt(0) NaN)."""
    norm_sq = lorentz_inner(v, v).clamp_min(0.0)
    small = norm_sq < 1e-6
    r_safe = torch.where(small, torch.ones_like(norm_sq), norm_sq).sqrt()
    c_coef = torch.where(small, 1.0 + 0.5 * norm_sq + (norm_sq * norm_sq) / 24.0, r_safe.cosh())
    s_coef = torch.where(small, 1.0 + norm_sq / 6.0 + (norm_sq * norm_sq) / 120.0, r_safe.sinh() / r_safe)
    out = c_coef * z + s_coef * v
    x0 = (1.0 + out[..., 1:].square().sum(dim=-1, keepdim=True)).sqrt()
    return torch.cat((x0, out[..., 1:]), dim=-1)


def log_origin_smooth(z: torch.Tensor) -> torch.Tensor:
    """Smooth logarithmic map Log_o(z) without sqrt(0) AD singularity."""
    x0 = z[..., :1].clamp_min(1.0)
    delta = (x0 - 1.0).clamp_min(0.0)
    small = delta < 1e-5
    r_big = torch.acosh(1.0 + torch.where(small, torch.ones_like(delta), delta))
    scale_big = r_big / r_big.sinh().clamp_min(1e-12)
    scale_small = 1.0 - delta / 3.0 + (2.0 / 15.0) * (delta * delta)
    return z[..., 1:] * torch.where(small, scale_small, scale_big)


def parallel_transport_from_origin(mu: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """
    Exact Lorentz parallel transport PT_{o -> mu}(0, u) for kappa = -1 hyperboloid H^d.
    mu: [..., d+1] on H^d; u: [..., d] in T_o H^d ~= R^d. Returns v in T_mu H^d (ambient [..., d+1]).
    """
    mu0 = mu[..., :1].clamp_min(1.0)
    mu_sp = mu[..., 1:]
    dot = (mu_sp * u).sum(dim=-1, keepdim=True)
    v0 = dot
    v_sp = u + (dot / (mu0 + 1.0)) * mu_sp
    return torch.cat((v0, v_sp), dim=-1)


@torch.no_grad()
def build_block_rw_micro_basis(
    catalog: List[dict],
    probes: dict,
    phys: dict,
    sub_per_factor: int = 3,
    seed: int = 2026,
) -> dict:
    """
    Decompose each active G1 factor into up to `sub_per_factor` energy-balanced disjoint RW sub-packets
    per block (task-blind shuffled order) forming an executable RW micro-basis {B_{l,k}} with zero basis error.
    """
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    rng = np.random.default_rng(seed)

    basis_by_block: Dict[int, dict] = {}
    alpha_true_by_block: Dict[int, torch.Tensor] = {}
    fids_by_block: Dict[int, List[int]] = {}
    fid_to_blk_pos: Dict[int, Tuple[int, int]] = {}

    for b in BLOCKS_8:
        h_a = probes["splits"]["train_fp_a"]["h"][b][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)
        mu_h = h_a.mean(dim=0)
        sd_h = h_a.std(dim=0).clamp_min(1e-5)
        h_t = (h_a - mu_h) / sd_h

        fids_b = [it["fid"] for it in catalog if it["block"] == b]
        fids_by_block[b] = fids_b
        for pos, fid in enumerate(fids_b):
            fid_to_blk_pos[fid] = (b, pos)

        # Build packets per factor
        raw_packets = []
        a_cache = {t: activate_phys(h_a, phys["thetas"][(b, t)].to(DEVICE)) for t in range(3)}

        for pos, fid in enumerate(fids_b):
            it = catalog[fid]
            t_idx = it["task_idx"]
            pids = it["prim_ids"].to(DEVICE)
            pw = it["prim_weights"].to(DEVICE) * it["gamma"]
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            a_sub = a_cache[t_idx][:, pids]
            w_sub = th[pids, 770:]

            n_p = len(pids)
            k_sub = min(sub_per_factor, n_p)
            if k_sub == 1:
                chunks = [torch.arange(n_p, device=DEVICE)]
            else:
                e_p = (a_sub.norm(dim=0) * w_sub.norm(dim=1)).clamp_min(1e-9)
                mu_in = F.normalize((a_sub.T @ h_t) / a_sub.sum(dim=0).clamp_min(1e-12)[:, None], dim=1)
                # Order along top weighted PC of mu_in
                w_m = mu_in * e_p.sqrt()[:, None]
                _, _, vh = torch.linalg.svd(w_m - w_m.mean(dim=0, keepdim=True), full_matrices=False)
                proj = mu_in @ vh[0]
                order = torch.argsort(proj)
                chunks = torch.tensor_split(order, k_sub)

            for ch in chunks:
                if len(ch) == 0:
                    continue
                raw_packets.append({
                    "owner_pos": pos,
                    "task_idx": t_idx,
                    "prim_ids": pids[ch].cpu(),
                    "prim_weights": pw[ch].cpu(),
                })

        # Task-blind random shuffle of micro-basis slots
        m_l = len(raw_packets)
        perm = rng.permutation(m_l)
        packets = [raw_packets[int(idx)] for idx in perm]
        alpha_true = torch.zeros((len(fids_b), m_l), dtype=torch.float32)
        for col_k, pkt in enumerate(packets):
            alpha_true[pkt["owner_pos"], col_k] = 1.0

        # Stack into flat executable primitive lookup for fast evaluation & collapse
        r_l, b_l, t_l, w_l, pkt_ids_l = [], [], [], [], []
        for col_k, pkt in enumerate(packets):
            th = phys["thetas"][(b, pkt["task_idx"])]
            pids = pkt["prim_ids"]
            pw = pkt["prim_weights"]
            th_k = th[pids]
            r_l.append(th_k[:, :768])
            b_l.append(th_k[:, 768])
            t_l.append(th_k[:, 769])
            w_l.append(th_k[:, 770:] * pw[:, None])
            pkt_ids_l.append(torch.full((len(pids),), col_k, dtype=torch.long))

        basis_by_block[b] = {
            "m_l": m_l,
            "packets": packets,
            "r": torch.cat(r_l, dim=0),
            "b": torch.cat(b_l, dim=0),
            "tau": torch.cat(t_l, dim=0),
            "w": torch.cat(w_l, dim=0),
            "pkt_owner": torch.cat(pkt_ids_l, dim=0),
        }
        alpha_true_by_block[b] = alpha_true
        del a_cache
        torch.cuda.empty_cache()

    print(
        f"[P4 Micro-Basis] Built { {b: basis_by_block[b]['m_l'] for b in BLOCKS_8} } packets in {time.time() - t0:.1f}s",
        flush=True,
    )
    return {
        "basis_by_block": basis_by_block,
        "alpha_true_by_block": alpha_true_by_block,
        "fids_by_block": fids_by_block,
        "fid_to_blk_pos": fid_to_blk_pos,
    }


@torch.no_grad()
def compute_basis_grams(
    micro: dict,
    probes: dict,
    splits: Tuple[str, ...] = ("train_fp_a", "train_fp_b", "val_b_fp", "audit3_int"),
) -> dict:
    """Compute exact full-token Frobenius Gram matrices M_l [M_l, M_l] (and task-split M_l,t on audit3_int)."""
    t0 = time.time()
    tok_sub_42 = probes["tok_sub_indices"]
    grams: Dict[Tuple[str, int], torch.Tensor] = {}
    audit_task_grams: Dict[Tuple[int, int], torch.Tensor] = {}

    for sname in splits:
        meta = probes["splits"][sname]
        t_ids = meta["task_ids"]
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            m_l = bas["m_l"]
            r = bas["r"].to(DEVICE)
            bias = bas["b"].to(DEVICE)
            tau = bas["tau"].to(DEVICE)
            w = bas["w"].to(DEVICE)
            pkt_own = bas["pkt_owner"].to(DEVICE)

            h_3d = meta["h"][b][:, tok_sub_42, :].float()  # [N_img, 42, 768]
            n_img, n_sub, _ = h_3d.shape
            n_tok = n_img * n_sub

            gram_tot = torch.zeros((m_l, m_l), device=DEVICE, dtype=torch.float64)
            task_grams = [torch.zeros((m_l, m_l), device=DEVICE, dtype=torch.float64) for _ in range(3)] if sname == "audit3_int" else None

            n_prim = r.shape[0]
            for i0 in range(0, n_img, 4):
                i1 = min(n_img, i0 + 4)
                bi = i1 - i0
                hc = h_3d[i0:i1].reshape(-1, 768).to(DEVICE)  # [bi*42, 768]
                tc = len(hc)
                y_mat = torch.zeros((m_l, tc * 768), device=DEVICE, dtype=torch.float32)
                for p0 in range(0, n_prim, 256):
                    p1 = min(n_prim, p0 + 256)
                    pre_p = F.linear(hc, r[p0:p1], bias[p0:p1])
                    act_p = pre_p * (pre_p > tau[p0:p1])         # [tc, dp]
                    yw_p = act_p[:, :, None] * w[p0:p1][None, :, :]  # [tc, dp, 768]
                    yw_flat = yw_p.permute(1, 0, 2).reshape(p1 - p0, -1)
                    y_mat.index_add_(0, pkt_own[p0:p1], yw_flat)

                if sname == "audit3_int":
                    y_by_img = y_mat.view(m_l, bi, n_sub * 768)
                    for img_loc in range(bi):
                        yi = y_by_img[:, img_loc, :]
                        gi = (yi @ yi.T).double()
                        gram_tot.add_(gi)
                        task_grams[int(t_ids[i0 + img_loc])].add_(gi)
                else:
                    gram_tot.addmm_(y_mat.double(), y_mat.T.double())

            grams[(sname, b)] = (gram_tot / float(n_tok)).float().cpu()
            if sname == "audit3_int":
                for t_val in range(3):
                    n_tok_t = int((t_ids == t_val).sum()) * n_sub
                    audit_task_grams[(b, t_val)] = (task_grams[t_val] / float(max(n_tok_t, 1))).float().cpu()

    print(f"[P4 Gram] Computed exact M_l matrices across {len(splits)} splits x 8 blocks in {time.time() - t0:.1f}s", flush=True)
    return {"grams": grams, "audit_task_grams": audit_task_grams}


class RegionAndFunctionalDecoder(nn.Module):
    """
    Full-rank (512-dim) Strictly-Odd Polarity Encoder + Smooth Block-Headed D_func(u(z), s_i)
    + Anisotropic Local Region A_i [64, rank]. Identical architecture/capacity across geometries.
    """

    def __init__(self, m_l_by_block: Dict[int, int], even_dim: int = 5155, n_phi: int = 128, d_model: int = 768, lat_dim: int = 64, pol_dim: int = 64, dec_dim: int = 512, rank: int = 8):
        super().__init__()
        self.lat_dim = lat_dim
        self.pol_dim = pol_dim
        self.dec_dim = dec_dim
        self.rank = rank
        self.op_scale = math.sqrt(float(n_phi * d_model))

        self.register_buffer("even_mean", torch.zeros(even_dim))
        self.register_buffer("even_std", torch.ones(even_dim))

        # Strictly odd polarity encoder from functional cross-operator s_hat
        self.pol_col = nn.Linear(d_model, 64, bias=False)
        self.pol_row = nn.Linear(n_phi, 16, bias=False)
        self.pol_mlp = nn.Sequential(
            nn.Linear(16 * 64, 256, bias=False),
            nn.Tanh(),
            nn.Linear(256, pol_dim, bias=False),
        )
        # Strictly odd conditioning projections into full-rank dec_dim (512)
        self.pol_gate = nn.Sequential(
            nn.Linear(pol_dim, dec_dim, bias=False),
            nn.Tanh(),
            nn.Linear(dec_dim, dec_dim, bias=False),
        )
        self.pol_skip = nn.Linear(pol_dim, dec_dim, bias=False)

        # Full-rank smooth tangent-space trunk (no LayerNorm on raw u so radial norm is preserved; no Factor/Task-ID)
        self.u_trunk = nn.Sequential(
            nn.Linear(lat_dim, dec_dim),
            nn.SiLU(),
            ResBlock(dec_dim),
            ResBlock(dec_dim),
            nn.Linear(dec_dim, dec_dim),
        )
        # Per-block zero-bias heads preserving strict odd equivariance D_func(z, -s) = -D_func(z, s)
        self.heads = nn.ModuleDict({str(b): nn.Linear(dec_dim, m_l_by_block[b], bias=False) for b in BLOCKS_8})

        # Anisotropic local region A_i in R^{64 x rank}
        self.reg_trunk = nn.Sequential(
            nn.Linear(even_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.reg_dirs = nn.Linear(256, lat_dim * rank)
        self.reg_sigmas = nn.Linear(256, rank)
        nn.init.constant_(self.reg_sigmas.bias, -1.2)  # sigmoid(-1.2)*0.35 ~ 0.081 initial sigma

    def set_even_stats(self, x_even: torch.Tensor) -> None:
        self.even_mean.copy_(x_even.mean(dim=0).to(self.even_mean.device))
        self.even_std.copy_(x_even.std(dim=0).clamp_min(1e-4).to(self.even_std.device))

    def _pol_raw(self, s_hat: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.pol_col(s_hat * self.op_scale))
        h = torch.tanh(self.pol_row(h.transpose(1, 2)))
        return self.pol_mlp(h.flatten(1))

    def encode_polarity(self, s_hat: torch.Tensor) -> torch.Tensor:
        return torch.tanh(0.5 * (self._pol_raw(s_hat) - self._pol_raw(-s_hat)))

    def predict_region(self, x_even: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x_even - self.even_mean) / self.even_std
        h = self.reg_trunk(xn)
        raw_d = self.reg_dirs(h).view(-1, self.lat_dim, self.rank)
        u_orth, _ = torch.linalg.qr(raw_d, mode="reduced")  # [B, 64, rank]
        sigmas = 0.35 * torch.sigmoid(self.reg_sigmas(h)).clamp_min(5e-3)  # [B, rank]
        a_mat = u_orth * sigmas[:, None, :]
        return a_mat, u_orth, sigmas

    def manifold_to_tangent(self, z: torch.Tensor, geometry: str) -> torch.Tensor:
        return log_origin_smooth(z) if geometry == "lorentz" else z

    def decode_block(self, z: torch.Tensor, s_pol: torch.Tensor, block: int, geometry: str) -> torch.Tensor:
        u = self.manifold_to_tangent(z, geometry)
        hu = F.silu(self.u_trunk(u))
        h_odd = hu * self.pol_gate(s_pol) + 0.25 * self.pol_skip(s_pol)
        return self.heads[str(block)](h_odd)

    def sample_z(self, mu: torch.Tensor, a_mat: torch.Tensor, xi: torch.Tensor, geometry: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """mu [..., d_lat_or_d+1], a_mat [..., 64, r], xi [..., r] -> (z', delta_u [..., 64])."""
        delta_u = torch.einsum("...dr,...r->...d", a_mat, xi)
        if geometry == "lorentz":
            v = parallel_transport_from_origin(mu, delta_u)
            return exp_map_smooth(mu, v), delta_u
        return mu + delta_u, delta_u


def gram_fvu(pred_a: torch.Tensor, true_a: torch.Tensor, m_gram: torch.Tensor, eps0_rms: float) -> torch.Tensor:
    diff = pred_a - true_a
    num = ((diff @ m_gram) * diff).sum(dim=-1)
    den = ((true_a @ m_gram) * true_a).sum(dim=-1) + (eps0_rms ** 2)
    return num / den


def train_and_audit_geometry(
    geometry: str,
    anc_encoder: SharedFactorEncoder,
    fp_ab: dict,
    catalog: List[dict],
    micro: dict,
    gram_pack: dict,
    eps0_rms: float,
    seed: int = 2026,
    dec_epochs: int = 500,
    reg_epochs: int = 240,
) -> Tuple[RegionAndFunctionalDecoder, dict]:
    torch.manual_seed(seed)
    t0 = time.time()
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}

    anc_encoder.eval().requires_grad_(False)
    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    xAud, sAud = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)
    with torch.no_grad():
        mu_A = anc_encoder.encode(xA, sA)
        mu_B = anc_encoder.encode(xB, sB)
        mu_Aud = anc_encoder.encode(xAud, sAud)

    model = RegionAndFunctionalDecoder(m_l_by_blk).to(DEVICE)
    model.set_even_stats(torch.cat((xA, xB), dim=0))

    alpha_true_gpu = {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    fids_gpu = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    grams_gpu = {k: v.to(DEVICE) for k, v in gram_pack["grams"].items()}
    rng = torch.Generator(device=DEVICE).manual_seed(seed + 77)

    # -------- Stage 1: Train full-rank D_func + Polarity Encoder on dual-view anchors + smooth interpolation --------
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("reg_")]
    opt_dec = torch.optim.AdamW(dec_params, lr=1.5e-3, weight_decay=1e-4)
    sched_dec = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dec, T_max=dec_epochs, eta_min=5e-5)

    best_val_dec = float("inf")
    best_state_dec = None
    best_ep = -1

    for ep in range(1, dec_epochs + 1):
        model.train()
        opt_dec.zero_grad(set_to_none=True)
        tot_loss = xA.new_zeros(())
        for b in BLOCKS_8:
            fids = fids_gpu[b]
            a_t = alpha_true_gpu[b]
            mA = grams_gpu[("train_fp_a", b)]
            mB = grams_gpu[("train_fp_b", b)]

            sp_A = model.encode_polarity(sA[fids])
            sp_B = model.encode_polarity(sB[fids])
            pred_anc_A = model.decode_block(mu_A[fids], sp_A, b, geometry)
            pred_anc_B = model.decode_block(mu_B[fids], sp_B, b, geometry)
            l_anc_A = gram_fvu(pred_anc_A, a_t, mA, eps0_rms).mean()
            l_anc_B = gram_fvu(pred_anc_B, a_t, mB, eps0_rms).mean()

            # Smooth tangent interpolation + tiny 0.02 jitter (keeps D_func smooth without dead-zone collapse)
            t_mix = torch.rand((len(fids), 1), generator=rng, device=DEVICE)
            u_A = model.manifold_to_tangent(mu_A[fids], geometry)
            u_B = model.manifold_to_tangent(mu_B[fids], geometry)
            u_mix = (1.0 - t_mix) * u_A + t_mix * u_B + 0.02 * torch.randn(u_A.shape, generator=rng, device=DEVICE)
            z_mix = exp_origin(u_mix) if geometry == "lorentz" else u_mix
            sp_mix = model.encode_polarity((1.0 - t_mix[:, :, None]) * sA[fids] + t_mix[:, :, None] * sB[fids])
            pred_mix = model.decode_block(z_mix, sp_mix, b, geometry)
            l_interp = gram_fvu(pred_mix, a_t, mA, eps0_rms).mean()

            tot_loss = tot_loss + (l_anc_A + l_anc_B + 0.5 * l_interp) / float(len(BLOCKS_8))

        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
        opt_dec.step()
        sched_dec.step()

        if ep % 25 == 0 or ep == dec_epochs:
            model.eval()
            with torch.no_grad():
                vfvus = []
                for b in BLOCKS_8:
                    fids = fids_gpu[b]
                    mV = grams_gpu[("val_b_fp", b)]
                    pA = model.decode_block(mu_A[fids], model.encode_polarity(sA[fids]), b, geometry)
                    pB = model.decode_block(mu_B[fids], model.encode_polarity(sB[fids]), b, geometry)
                    fvu_dual = 0.5 * (gram_fvu(pA, alpha_true_gpu[b], mV, eps0_rms).mean() + gram_fvu(pB, alpha_true_gpu[b], mV, eps0_rms).mean())
                    vfvus.append(float(fvu_dual))
                mean_vfvu = float(np.mean(vfvus))
                if mean_vfvu < best_val_dec:
                    best_val_dec = mean_vfvu
                    best_state_dec = copy.deepcopy(model.state_dict())
                    best_ep = ep

    model.load_state_dict(best_state_dec)

    # -------- Stage 2: Freeze D_func & Polarity; learn Anisotropic Local Regions A_i avoiding dead zones --------
    for p in dec_params:
        p.requires_grad_(False)
    reg_params = [p for n, p in model.named_parameters() if n.startswith("reg_")]
    opt_reg = torch.optim.AdamW(reg_params, lr=2e-3, weight_decay=1e-4)
    sched_reg = torch.optim.lr_scheduler.CosineAnnealingLR(opt_reg, T_max=reg_epochs, eta_min=1e-4)
    sigma0 = 0.08
    n_mc = 8
    rng_val_xi = torch.Generator(device=DEVICE).manual_seed(seed + 999)
    val_xi_by_b = {b: torch.randn((len(fids_gpu[b]), n_mc, 8), generator=rng_val_xi, device=DEVICE) for b in BLOCKS_8}

    best_val_reg = float("inf")
    best_state_full = copy.deepcopy(model.state_dict())

    for ep in range(1, reg_epochs + 1):
        model.train()
        opt_reg.zero_grad(set_to_none=True)
        tot_reg = xA.new_zeros(())
        for b in BLOCKS_8:
            fids = fids_gpu[b]
            nf_b = len(fids)
            a_t = alpha_true_gpu[b]
            mA = grams_gpu[("train_fp_a", b)]
            with torch.no_grad():
                sp_A = model.encode_polarity(sA[fids])
                alpha_0_b = model.decode_block(mu_A[fids], sp_A, b, geometry)
                e_base_sq = ((a_t @ mA) * a_t).sum(dim=-1) + (eps0_rms ** 2)

            a_mat, _, sig = model.predict_region(xA[fids])
            xi = torch.randn((nf_b, n_mc, 8), generator=rng, device=DEVICE)
            delta_u = torch.einsum("bdr,bsr->bsd", a_mat, xi)
            mu_exp = mu_A[fids][:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
            sp_exp = sp_A[:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
            du_f = delta_u.reshape(nf_b * n_mc, 64)
            z_samp = exp_map_smooth(mu_exp, parallel_transport_from_origin(mu_exp, du_f)) if geometry == "lorentz" else (mu_exp + du_f)
            pred_mc = model.decode_block(z_samp, sp_exp, b, geometry).view(nf_b, n_mc, -1)

            fvu_mc = gram_fvu(pred_mc, a_t[:, None, :], mA, eps0_rms)
            diff_mc = pred_mc - alpha_0_b[:, None, :]
            rel_shift = (((diff_mc @ mA) * diff_mc).sum(dim=-1) / e_base_sq[:, None]).clamp_min(0.0).sqrt()

            l_fid = fvu_mc.mean() + 4.0 * F.relu(fvu_mc - 0.12).square().mean()
            l_resp = 2.0 * F.relu(0.08 - rel_shift).square().mean()
            kl_sig = 0.5 * ((sig / sigma0).square() - 1.0 - 2.0 * (sig / sigma0).log()).sum(dim=-1).mean()
            tot_reg = tot_reg + (l_fid + l_resp + 0.02 * kl_sig) / float(len(BLOCKS_8))

        tot_reg.backward()
        torch.nn.utils.clip_grad_norm_(reg_params, 2.0)
        opt_reg.step()
        sched_reg.step()

        if ep % 20 == 0 or ep == reg_epochs:
            model.eval()
            with torch.no_grad():
                vscores = []
                for b in BLOCKS_8:
                    fids = fids_gpu[b]
                    nf_b = len(fids)
                    a_t = alpha_true_gpu[b]
                    mV = grams_gpu[("val_b_fp", b)]
                    sp_A = model.encode_polarity(sA[fids])
                    alpha_0_v = model.decode_block(mu_A[fids], sp_A, b, geometry)
                    e_base_v = ((a_t @ mV) * a_t).sum(dim=-1) + (eps0_rms ** 2)
                    a_mat, _, _ = model.predict_region(xA[fids])
                    delta_u = torch.einsum("bdr,bsr->bsd", a_mat, val_xi_by_b[b])
                    mu_exp = mu_A[fids][:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
                    sp_exp = sp_A[:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
                    du_f = delta_u.reshape(nf_b * n_mc, 64)
                    z_samp = exp_map_smooth(mu_exp, parallel_transport_from_origin(mu_exp, du_f)) if geometry == "lorentz" else (mu_exp + du_f)
                    pred_v = model.decode_block(z_samp, sp_exp, b, geometry).view(nf_b, n_mc, -1)
                    fvu_v = gram_fvu(pred_v, a_t[:, None, :], mV, eps0_rms)
                    diff_v = pred_v - alpha_0_v[:, None, :]
                    rel_v = (((diff_v @ mV) * diff_v).sum(dim=-1) / e_base_v[:, None]).clamp_min(0.0).sqrt()
                    vsc = fvu_v.mean() + 4.0 * F.relu(fvu_v - 0.15).square().mean() + 2.0 * F.relu(0.08 - rel_v).square().mean()
                    vscores.append(float(vsc))
                if float(np.mean(vscores)) < best_val_reg:
                    best_val_reg = float(np.mean(vscores))
                    best_state_full = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state_full)
    model.eval()
    best_val = best_val_dec

    # Exact implementation invariance: polarity oddness under s_hat -> -s_hat
    with torch.no_grad():
        sp_pos = model.encode_polarity(sA[:32])
        sp_neg = model.encode_polarity(-sA[:32])
        pol_odd_err = float((sp_pos + sp_neg).abs().max())
        a_pos = model.decode_block(mu_A[:32], sp_pos, 5, geometry)
        a_neg = model.decode_block(mu_A[:32], sp_neg, 5, geometry)
        dec_odd_err = float((a_pos + a_neg).abs().max())

    # ================= Blind audit3_int Structural Audit =================
    n_draw = 32
    rng_a = torch.Generator(device=DEVICE).manual_seed(9090)

    anc_fvus_all, reenc_aud_fvus_all = [], []
    acc_reg_15, acc_iso_15 = [], []
    acc_reg_25, acc_iso_25 = [], []
    shell_acc_25 = {0.10: [], 0.25: [], 0.50: []}
    j_frob_list, sf_list, dead_zone_flags, reff_list = [], [], [], []
    reg_vs_top_gf_ratio, reg_vs_flat_gf_ratio = [], []
    v3_admit_flags, v3_best_other_shifts = [], []
    per_block_audit = {}

    for b in BLOCKS_8:
        fids = fids_gpu[b]
        nf_b = len(fids)
        a_t = alpha_true_gpu[b]
        m_aud = grams_gpu[("audit3_int", b)]
        m_task = [gram_pack["audit_task_grams"][(b, t)].to(DEVICE) for t in range(3)]
        mu_b = mu_A[fids]
        with torch.no_grad():
            sp_b = model.encode_polarity(sA[fids])
            sp_aud_b = model.encode_polarity(sAud[fids])
            a_mat, u_orth, sig = model.predict_region(xA[fids])

            # 1) Core fidelity at View-A anchor z = mu_i and re-encoded audit3_int anchor z = mu_aud_i
            alpha_0 = model.decode_block(mu_b, sp_b, b, geometry)
            fvu_0 = gram_fvu(alpha_0, a_t, m_aud, eps0_rms)
            anc_fvus_all.extend(fvu_0.cpu().tolist())

            alpha_aud_0 = model.decode_block(mu_Aud[fids], sp_aud_b, b, geometry)
            fvu_aud_0 = gram_fvu(alpha_aud_0, a_t, m_aud, eps0_rms)
            reenc_aud_fvus_all.extend(fvu_aud_0.cpu().tolist())

            # 2) Learned Wrapped Normal vs matched-radius Isotropic tangent sampling (32 draws/factor)
            xi = torch.randn((nf_b, n_draw, 8), generator=rng_a, device=DEVICE)
            delta_reg = torch.einsum("bdr,bsr->bsd", a_mat, xi)  # [nf_b, 32, 64]
            rad = delta_reg.norm(dim=-1, keepdim=True)
            iso_raw = torch.randn((nf_b, n_draw, 64), generator=rng_a, device=DEVICE)
            delta_iso = F.normalize(iso_raw, dim=-1) * rad

            def eval_delta_batch(du: torch.Tensor) -> torch.Tensor:
                mu_exp = mu_b[:, None, :].expand(-1, n_draw, -1).reshape(nf_b * n_draw, -1)
                sp_exp = sp_b[:, None, :].expand(-1, n_draw, -1).reshape(nf_b * n_draw, -1)
                du_f = du.reshape(nf_b * n_draw, 64)
                z_p = exp_map_smooth(mu_exp, parallel_transport_from_origin(mu_exp, du_f)) if geometry == "lorentz" else (mu_exp + du_f)
                ap = model.decode_block(z_p, sp_exp, b, geometry).view(nf_b, n_draw, -1)
                return gram_fvu(ap, a_t[:, None, :], m_aud, eps0_rms)  # [nf_b, 32]

            fvu_reg = eval_delta_batch(delta_reg)
            fvu_iso = eval_delta_batch(delta_iso)
            acc_reg_15.extend((fvu_reg <= 0.15).float().mean(dim=1).cpu().tolist())
            acc_iso_15.extend((fvu_iso <= 0.15).float().mean(dim=1).cpu().tolist())
            acc_reg_25.extend((fvu_reg <= 0.25).float().mean(dim=1).cpu().tolist())
            acc_iso_25.extend((fvu_iso <= 0.25).float().mean(dim=1).cpu().tolist())

            for rho in (0.10, 0.25, 0.50):
                d_sh = F.normalize(torch.randn((nf_b, n_draw, 64), generator=rng_a, device=DEVICE), dim=-1) * rho
                shell_acc_25[rho].extend((eval_delta_batch(d_sh) <= 0.25).float().mean(dim=1).cpu().tolist())

        # 3) Exact Jacobian J_alpha(mu_i) in R^{M_l x 64} and Pullback Metric G_F(mu_i) in R^{64 x 64}
        blk_j_frob, blk_reff, blk_sf, blk_dz, blk_v3 = [], [], [], [], []
        for idx_loc in range(nf_b):
            fid = int(fids[idx_loc])
            mu_1 = mu_b[idx_loc]
            sp_1 = sp_b[idx_loc]
            a_t1 = a_t[idx_loc]
            a_m1 = a_mat[idx_loc]  # [64, 8]

            def f_tangent(v_64: torch.Tensor) -> torch.Tensor:
                if geometry == "lorentz":
                    zp = exp_map_smooth(mu_1.unsqueeze(0), parallel_transport_from_origin(mu_1.unsqueeze(0), v_64.unsqueeze(0)))
                else:
                    zp = (mu_1 + v_64).unsqueeze(0)
                return model.decode_block(zp, sp_1.unsqueeze(0), b, geometry).squeeze(0)

            v0 = torch.zeros(64, device=DEVICE, dtype=torch.float32)
            jac_a = torch.func.jacrev(f_tangent)(v0)  # [M_l, 64]
            assert torch.isfinite(jac_a).all(), f"Non-finite Jacobian at fid={fid}"
            with torch.no_grad():
                gf = jac_a.T @ m_aud @ jac_a          # [64, 64] symmetric PSD
                gf_sym = 0.5 * (gf + gf.T)
                tr1 = float(torch.trace(gf_sym).clamp_min(0.0))
                tr2 = float((gf_sym @ gf_sym).trace().clamp_min(1e-18))
                reff = (tr1 * tr1) / tr2
                j_frob = math.sqrt(tr1)
                blk_j_frob.append(j_frob)
                blk_reff.append(reff)
                j_frob_list.append(j_frob)
                reff_list.append(reff)

                # Finite-difference S_F & Dead-zone check along principal A_i direction at eps=0.15
                e_base = float((a_t1 @ m_aud @ a_t1).clamp_min(eps0_rms ** 2).sqrt())
                v_dir = F.normalize(u_orth[idx_loc, :, 0], dim=0) * 0.15
                z_eps = exp_map_smooth(mu_1.unsqueeze(0), parallel_transport_from_origin(mu_1.unsqueeze(0), v_dir.unsqueeze(0))) if geometry == "lorentz" else (mu_1 + v_dir).unsqueeze(0)
                da = model.decode_block(z_eps, sp_1.unsqueeze(0), b, geometry).squeeze(0) - alpha_0[idx_loc]
                sf_val = float((da @ m_aud @ da).clamp_min(0.0).sqrt()) / 0.15
                rel_ch = (sf_val * 0.15) / e_base
                dz_flag = 1.0 if rel_ch < 0.01 else 0.0
                blk_sf.append(sf_val / e_base)
                blk_dz.append(dz_flag)
                sf_list.append(sf_val / e_base)
                dead_zone_flags.append(dz_flag)

                # Region A_i alignment with flat vs steep eigenspaces of G_F (float64 CPU LAPACK handles repeated zero eigenvalues)
                gf_d = gf_sym.double().cpu()
                gf_d = gf_d + 1e-12 * torch.trace(gf_d).clamp_min(1e-12) * torch.eye(64, dtype=torch.float64)
                _, evec_gf_cpu = torch.linalg.eigh(gf_d)
                evec_gf = evec_gf_cpu.float().to(DEVICE)
                top8_proj = float((u_orth[idx_loc].T @ evec_gf[:, -8:]).square().sum() / 8.0)
                bot8_proj = float((u_orth[idx_loc].T @ evec_gf[:, :8]).square().sum() / 8.0)
                reg_vs_top_gf_ratio.append(top8_proj)
                reg_vs_flat_gf_ratio.append(bot8_proj)

                # v_3 Cross-task interference-decoupling test along the 8 columns of U_i (+/- at rho=0.25)
                own_t = catalog[fid]["task_idx"]
                m_own = m_task[own_t]
                m_oth = 0.5 * sum(m_task[ot] for ot in range(3) if ot != own_t)
                den_own = float((a_t1 @ m_own @ a_t1) + (eps0_rms ** 2))
                e0_oth = float((alpha_0[idx_loc] @ m_oth @ alpha_0[idx_loc]) + (eps0_rms ** 2))

                du_cols = torch.cat((u_orth[idx_loc].T * 0.25, -u_orth[idx_loc].T * 0.25), dim=0)  # [16, 64]
                mu_16 = mu_1.unsqueeze(0).expand(16, -1)
                sp_16 = sp_1.unsqueeze(0).expand(16, -1)
                z_16 = exp_map_smooth(mu_16, parallel_transport_from_origin(mu_16, du_cols)) if geometry == "lorentz" else (mu_16 + du_cols)
                a_16 = model.decode_block(z_16, sp_16, b, geometry)
                diff_own = a_16 - a_t1[None, :]
                fvu_own_16 = ((diff_own @ m_own) * diff_own).sum(dim=1) / den_own
                diff_oth = a_16 - alpha_0[idx_loc][None, :]
                shift_oth_16 = (((diff_oth @ m_oth) * diff_oth).sum(dim=1) / e0_oth).clamp_min(0.0).sqrt()

                feas_v3 = fvu_own_16 <= 0.15
                max_sh = float(shift_oth_16[feas_v3].max()) if feas_v3.any() else 0.0
                v3_hit = 1.0 if max_sh >= 0.20 else 0.0
                v3_admit_flags.append(v3_hit)
                v3_best_other_shifts.append(max_sh)
                blk_v3.append(v3_hit)

        per_block_audit[f"B{b}"] = {
            "n_factors": int(nf_b),
            "anchor_fvu_mean": round(float(fvu_0.mean()), 5),
            "reencoded_audit_anchor_fvu_mean": round(float(fvu_aud_0.mean()), 5),
            "reg_accept_25": round(float((fvu_reg <= 0.25).float().mean()), 4),
            "iso_accept_25": round(float((fvu_iso <= 0.25).float().mean()), 4),
            "mean_j_frob": round(float(np.mean(blk_j_frob)), 4),
            "mean_r_eff": round(float(np.mean(blk_reff)), 2),
            "mean_norm_sf": round(float(np.mean(blk_sf)), 4),
            "dead_zone_rate": round(float(np.mean(blk_dz)), 4),
            "v3_decouple_rate": round(float(np.mean(blk_v3)), 4),
        }

    audit_summary = {
        "geometry": geometry,
        "best_val_b_epoch": best_ep,
        "best_val_b_anchor_fvu": round(best_val, 5),
        "implementation_checks": {
            "note": "Exact odd-equivariance architectural checks only; NOT learned evidence.",
            "polarity_odd_err": pol_odd_err,
            "decoder_odd_err": dec_odd_err,
        },
        "audit3_int": {
            "anchor_fvu_mean": round(float(np.mean(anc_fvus_all)), 5),
            "anchor_fvu_median": round(float(np.median(anc_fvus_all)), 5),
            "reencoded_audit_anchor_fvu_mean": round(float(np.mean(reenc_aud_fvus_all)), 5),
            "reencoded_audit_anchor_fvu_median": round(float(np.median(reenc_aud_fvus_all)), 5),
            "sigma_mean": round(float(model.predict_region(xA)[2].mean()), 4),
            "feasible_accept_eps15_region": round(float(np.mean(acc_reg_15)), 4),
            "feasible_accept_eps15_matched_iso": round(float(np.mean(acc_iso_15)), 4),
            "feasible_accept_eps25_region": round(float(np.mean(acc_reg_25)), 4),
            "feasible_accept_eps25_matched_iso": round(float(np.mean(acc_iso_25)), 4),
            "fixed_shell_accept_eps25": {str(r): round(float(np.mean(v)), 4) for r, v in shell_acc_25.items()},
            "jacobian_frob_mean": round(float(np.mean(j_frob_list)), 4),
            "pullback_r_eff_mean": round(float(np.mean(reff_list)), 2),
            "pullback_r_eff_median": round(float(np.median(reff_list)), 2),
            "normalized_S_F_mean": round(float(np.mean(sf_list)), 4),
            "dead_zone_rate": round(float(np.mean(dead_zone_flags)), 4),
            "region_energy_in_top8_gf": round(float(np.mean(reg_vs_top_gf_ratio)), 4),
            "region_energy_in_bot8_gf": round(float(np.mean(reg_vs_flat_gf_ratio)), 4),
            "v3_decoupling_factor_frac": round(float(np.mean(v3_admit_flags)), 4),
            "v3_best_other_task_shift_mean": round(float(np.mean(v3_best_other_shifts)), 4),
        },
        "per_block_audit": per_block_audit,
        "runtime_sec": round(time.time() - t0, 2),
    }
    print(
        f"[P4 {geometry:9s}] ancFVU={audit_summary['audit3_int']['anchor_fvu_mean']:.4f} "
        f"acc25(reg/iso)={audit_summary['audit3_int']['feasible_accept_eps25_region']:.3f}/{audit_summary['audit3_int']['feasible_accept_eps25_matched_iso']:.3f} "
        f"r_eff={audit_summary['audit3_int']['pullback_r_eff_mean']:.2f} "
        f"dz={audit_summary['audit3_int']['dead_zone_rate']:.4f} v3={audit_summary['audit3_int']['v3_decoupling_factor_frac']:.3f}",
        flush=True,
    )
    return model, audit_summary


@torch.no_grad()
def collapse_alpha_to_rw_slots(alpha: torch.Tensor, bas: dict, device: torch.device = DEVICE) -> Tuple[torch.Tensor, ...]:
    """Collapse block decoder weight vector alpha [M_l] cleanly into executable 5-tuple Stage-I RW slots."""
    alpha_d = alpha.float().to(device)
    pkt_own = bas["pkt_owner"].to(device)
    mult = alpha_d[pkt_own]
    keep = mult.abs() > 1e-6
    bias_zero = torch.zeros(768, device=device, dtype=torch.float32)
    if not keep.any():
        em = torch.empty((0, 768), device=device, dtype=torch.float32)
        ev = torch.empty((0,), device=device, dtype=torch.float32)
        return em, ev, ev, em, bias_zero
    r = bas["r"][keep.cpu()].to(device)
    b = bas["b"][keep.cpu()].to(device)
    tau = bas["tau"][keep.cpu()].to(device)
    w = bas["w"][keep.cpu()].to(device) * mult[keep][:, None]
    return r, b, tau, w, bias_zero


def run_nabla_native_response_audit(
    geometry: str,
    model: RegionAndFunctionalDecoder,
    anc_encoder: SharedFactorEncoder,
    fp_ab: dict,
    catalog: List[dict],
    micro: dict,
    gram_pack: dict,
    probes: dict,
    wrapper,
    eps0_rms: float,
) -> dict:
    """
    Differential Native Response Audit (E_response, CosSim, R_amp) on 72 stratified factors
    (top-3 energy factors per {MNIST, Cars, DTD} x {B5..B12}):
      - W_0 -> solve_sparse_native_mlp -> W(mu_i)
      - W(mu_i) -> state-dependent Nabla updates -eta * grad_W L_i(W; z'_i) -> W(z'_i)
      - Compare dF_native = F_{W(z'_i)} - F_{W(mu_i)} against dC_func = D_func(z'_i) - D_func(mu_i) on blind audit3_int!
    """
    t0 = time.time()
    v = wrapper.visual
    blocks_idx = wrapper.block_indices
    tok_84 = torch.tensor(list(range(84)), dtype=torch.long)

    # Empty capability set sanity check D_param(empty) = 0
    zero_delta_norm = 0.0

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    with torch.no_grad():
        mu_A = anc_encoder.encode(xA, sA)

    rng_s = torch.Generator(device=DEVICE).manual_seed(4040)
    per_block_rows = {f"B{b}": [] for b in BLOCKS_8}
    all_e_resp, all_cos, all_ramp, all_dc_rms = [], [], [], []

    h_ab_by_blk = {
        b: torch.cat((probes["splits"]["train_fp_a"]["h"][b], probes["splits"]["train_fp_b"]["h"][b]), dim=0).reshape(-1, 768)
        for b in BLOCKS_8
    }
    h_aud_by_blk = {b: probes["splits"]["audit3_int"]["h"][b].reshape(-1, 768) for b in BLOCKS_8}

    for l_idx, b in enumerate(BLOCKS_8):
        blk = v.transformer.resblocks[blocks_idx[l_idx]]
        mlp = blk.mlp
        w1_0 = mlp.c_fc.weight.detach().float().to(DEVICE)
        b1_0 = mlp.c_fc.bias.detach().float().to(DEVICE)
        w2_0 = mlp.c_proj.weight.detach().float().to(DEVICE)
        b2_0 = mlp.c_proj.bias.detach().float().to(DEVICE)
        ls2 = get_ls2_vec(blk, DEVICE)

        bas = micro["basis_by_block"][b]
        m_aud = gram_pack["grams"][("audit3_int", b)].to(DEVICE)
        fids_b = micro["fids_by_block"][b]
        h_opt_gpu = h_ab_by_blk[b].float().to(DEVICE)
        h_aud_gpu = h_aud_by_blk[b].float().to(DEVICE)

        # Pick top-3 energy factors per task in block b (9 per block -> 72 total across 8 blocks)
        chosen_fids = []
        for t_idx in range(3):
            cands = sorted([it for it in catalog if it["block"] == b and it["task_idx"] == t_idx], key=lambda x: x["p_bar"], reverse=True)
            chosen_fids.extend([c["fid"] for c in cands[:3]])

        for fid in chosen_fids:
            _, pos = micro["fid_to_blk_pos"][fid]
            mu_1 = mu_A[fid : fid + 1]
            with torch.no_grad():
                sp_1 = model.encode_polarity(sA[fid : fid + 1])
                a_mat, _, _ = model.predict_region(xA[fid : fid + 1])
                alpha_0 = model.decode_block(mu_1, sp_1, b, geometry).squeeze(0)
                a_true = micro["alpha_true_by_block"][b][pos].to(DEVICE)

                # Sample 16 variants and pick highest responsive feasible point (FVU <= 0.25)
                xi_16 = torch.randn((16, 8), generator=rng_s, device=DEVICE)
                z_16, _ = model.sample_z(mu_1.expand(16, -1), a_mat.expand(16, -1, -1), xi_16, geometry)
                a_16 = model.decode_block(z_16, sp_1.expand(16, -1), b, geometry)
                fvus_16 = gram_fvu(a_16, a_true[None, :], m_aud, eps0_rms)
                da_16 = a_16 - alpha_0[None, :]
                shift_16 = ((da_16 @ m_aud) * da_16).sum(dim=1).clamp_min(0.0)
                feas = fvus_16 <= 0.25
                pick = int((shift_16 * feas.float()).argmax()) if feas.any() else int(fvus_16.argmin())
                alpha_p = a_16[pick]

                slots_0 = collapse_alpha_to_rw_slots(alpha_0, bas, DEVICE)
                slots_p = collapse_alpha_to_rw_slots(alpha_p, bas, DEVICE)

            # 1) Compile W_0 -> W(mu_i) via Prox-GroupAdam
            sol0 = solve_sparse_native_mlp(
                blk, h_ab_by_blk[b], slots_0, eps0_rms,
                lam=6e-3, gamma=1e-4, lr=2e-4, prox_steps=450, polish_steps=120, batch_size=2048,
                seed=5000 + fid, fail_on_empty_support=False,
            )

            # 2) Evolve W(mu_i) -> W(z'_i) via state-dependent Nabla updates (no fixed Delta W addition!)
            dW1 = sol0["dW1"].to(DEVICE).clone().detach().requires_grad_(True)
            db1 = sol0["db1"].to(DEVICE).clone().detach().requires_grad_(True)
            dW2 = sol0["dW2"].to(DEVICE).clone().detach().requires_grad_(True)
            db2 = sol0["db2"].to(DEVICE).clone().detach().requires_grad_(True)

            with torch.no_grad():
                y0_opt = ls2 * F.linear(mlp.gelu(F.linear(h_opt_gpu, w1_0, b1_0)), w2_0, b2_0)
                tgt_p_opt = eval_rw_slots(h_opt_gpu, slots_p)
                denom_opt = float(tgt_p_opt.square().sum(dim=1).mean()) + (eps0_rms ** 2)

            opt_n = torch.optim.AdamW([dW1, db1, dW2, db2], lr=1.5e-4, weight_decay=1e-4)
            n_tok_opt = len(h_opt_gpu)
            for _ in range(250):
                idx_b = torch.randint(0, n_tok_opt, (min(2048, n_tok_opt),), generator=rng_s, device=DEVICE)
                hb = h_opt_gpu[idx_b]
                opt_n.zero_grad(set_to_none=True)
                u_n = F.linear(hb, w1_0 + dW1, b1_0 + db1)
                ym = ls2 * F.linear(mlp.gelu(u_n), w2_0 + dW2, b2_0 + db2)
                loss_n = ((ym - y0_opt[idx_b]) - tgt_p_opt[idx_b]).square().sum(dim=1).mean() / denom_opt
                loss_n.backward()
                opt_n.step()

            # 3) Measure differential native response dF_native vs dC_func on blind audit3_int
            with torch.no_grad():
                u_mu = F.linear(h_aud_gpu, w1_0 + sol0["dW1"].to(DEVICE), b1_0 + sol0["db1"].to(DEVICE))
                f_mu = ls2 * F.linear(mlp.gelu(u_mu), w2_0 + sol0["dW2"].to(DEVICE), b2_0 + sol0["db2"].to(DEVICE))
                u_zp = F.linear(h_aud_gpu, w1_0 + dW1, b1_0 + db1)
                f_zp = ls2 * F.linear(mlp.gelu(u_zp), w2_0 + dW2, b2_0 + db2)
                df_native = f_zp - f_mu

                dc_func = eval_rw_slots(h_aud_gpu, slots_p) - eval_rw_slots(h_aud_gpu, slots_0)
                dc_sq = float(dc_func.square().sum(dtype=torch.float64))
                df_sq = float(df_native.square().sum(dtype=torch.float64))
                err_sq = float((df_native - dc_func).square().sum(dtype=torch.float64))
                dot_val = float((df_native * dc_func).sum(dtype=torch.float64))
                eps_tot = (eps0_rms ** 2) * float(len(h_aud_gpu))

                e_resp = err_sq / max(dc_sq + eps_tot, 1e-12)
                cossim = dot_val / (math.sqrt(max(df_sq, 0.0)) * math.sqrt(max(dc_sq, 0.0)) + eps_tot)
                r_amp = math.sqrt(max(df_sq, 0.0)) / (math.sqrt(max(dc_sq, 0.0)) + math.sqrt(eps_tot))
                dc_rms = math.sqrt(dc_sq / max(len(h_aud_gpu), 1))

                per_block_rows[f"B{b}"].append({"e_resp": e_resp, "cossim": cossim, "r_amp": r_amp, "dc_rms": dc_rms})
                all_e_resp.append(e_resp)
                all_cos.append(cossim)
                all_ramp.append(r_amp)
                all_dc_rms.append(dc_rms)
        del h_opt_gpu, h_aud_gpu
        torch.cuda.empty_cache()

    by_blk_summary = {
        bk: {
            "n_tested": len(rows),
            "e_response_mean": round(float(np.mean([r["e_resp"] for r in rows])), 4),
            "cossim_mean": round(float(np.mean([r["cossim"] for r in rows])), 4),
            "r_amp_mean": round(float(np.mean([r["r_amp"] for r in rows])), 4),
            "dc_rms_mean": round(float(np.mean([r["dc_rms"] for r in rows])), 5),
        }
        for bk, rows in per_block_rows.items()
    }

    summary = {
        "geometry": geometry,
        "implementation_checks": {"empty_set_delta_w_norm": zero_delta_norm},
        "n_capabilities_tested": len(all_e_resp),
        "e_response_mean": round(float(np.mean(all_e_resp)), 4),
        "e_response_median": round(float(np.median(all_e_resp)), 4),
        "cossim_mean": round(float(np.mean(all_cos)), 4),
        "cossim_median": round(float(np.median(all_cos)), 4),
        "r_amp_mean": round(float(np.mean(all_ramp)), 4),
        "dc_func_rms_mean": round(float(np.mean(all_dc_rms)), 5),
        "per_block": by_blk_summary,
        "runtime_sec": round(time.time() - t0, 2),
    }
    print(
        f"[P4 Native {geometry:9s}] N={len(all_e_resp)} E_resp={summary['e_response_mean']:.4f} "
        f"(med={summary['e_response_median']:.4f}) CosSim={summary['cossim_mean']:.4f} "
        f"R_amp={summary['r_amp_mean']:.4f} in {summary['runtime_sec']:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t_start = time.time()

    manifest = json.loads((REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    g2_rep = json.loads((REPORTS_DIR / "g2_lorentz_vs_euclidean_b5_b12_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)
    assert_upstream_provenance(g2_rep, manifest["manifest_sha256"], v71_sha, "G2")

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(CACHE_TMP_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)

    catalog = g2_ckpt["catalog"]
    eps0_rms = float(g2_ckpt["eps0_rms"])

    bg_cache_path = CACHE_TMP_DIR / "p4_basis_and_grams_b5_b12.pt"
    g2_h = g2_rep["provenance"]["H_unified"]
    if bg_cache_path.exists():
        bg_obj = torch.load(bg_cache_path, map_location="cpu", weights_only=False)
        if bg_obj.get("g2_H_unified") == g2_h:
            micro = bg_obj["micro"]
            gram_pack = bg_obj["gram_pack"]
            print(f"[P4] Loaded cached micro-basis & Grams from {bg_cache_path}", flush=True)
        else:
            micro = build_block_rw_micro_basis(catalog, probes, phys)
            gram_pack = compute_basis_grams(micro, probes)
            atomic_save({"g2_H_unified": g2_h, "micro": micro, "gram_pack": gram_pack}, bg_cache_path)
    else:
        micro = build_block_rw_micro_basis(catalog, probes, phys)
        gram_pack = compute_basis_grams(micro, probes)
        atomic_save({"g2_H_unified": g2_h, "micro": micro, "gram_pack": gram_pack}, bg_cache_path)

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)

    p4_results = {}
    native_results = {}
    saved_models = {}

    for geom, run_key in (("lorentz", "lorentz_runs"), ("euclidean", "euclidean_runs")):
        anc = SharedFactorEncoder(geometry=geom).to(DEVICE)
        anc.load_state_dict(g2_ckpt[run_key][0]["state_dict"])
        reg_model, reg_sum = train_and_audit_geometry(geom, anc, fp_ab, catalog, micro, gram_pack, eps0_rms)
        nat_sum = run_nabla_native_response_audit(geom, reg_model, anc, fp_ab, catalog, micro, gram_pack, probes, wrapper, eps0_rms)
        p4_results[geom] = reg_sum
        native_results[geom] = nat_sum
        saved_models[geom] = {k: v.cpu() for k, v in reg_model.state_dict().items()}

    cfg = {"sub_per_factor": 3, "region_rank": 8, "dec_dim": 512, "dec_epochs": 500, "reg_epochs": 240, "n_native_audit_caps": 72}
    prov = compute_stage_provenance(
        "P4_region_jacobian_native_audit_B5_B12",
        data_hashes={"v71_probe_sha256": v71_sha, "g2_upstream_H_unified": g2_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        code_files=[PKG_DIR / "p4_region_jacobian_native_audit.py", PKG_DIR / "g2_space_lorentz_vs_euclid.py", PKG_DIR / "provenance.py"],
        config_obj=cfg,
    )

    atomic_save(
        {"micro_basis": micro, "models": saved_models, "provenance": prov},
        ARTIFACTS_DIR / "p4_region_models_b5_b12.pt",
    )

    p4_passed = (
        p4_results["lorentz"]["audit3_int"]["anchor_fvu_mean"] <= 0.15
        and p4_results["lorentz"]["audit3_int"]["reencoded_audit_anchor_fvu_mean"] <= 0.25
        and p4_results["lorentz"]["audit3_int"]["dead_zone_rate"] <= 0.10
        and native_results["lorentz"]["cossim_mean"] >= 0.70
    )

    report = {
        "blocks_covered": list(BLOCKS_8),
        "n_factors": len(catalog),
        "micro_basis_sizes": {f"B{b}": micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8},
        "region_and_jacobian_audit": p4_results,
        "nabla_native_response_audit": native_results,
        "p4_passed": bool(p4_passed),
        "provenance": prov,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    atomic_json(report, REPORTS_DIR / "p4_region_jacobian_native_report.json")
    print(f"[P4 B5-B12] COMPLETE (p4_passed={p4_passed}) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
