"""MHRON V8.2 Pre-EC Step 2 (P0-1):
End-to-End Joint Learning of Shared Capability Space (Encoder), Anisotropic Local Regions (A_i),
Strictly-Odd Polarity Encoder (P_psi), and Overlap-Preserving Functional Decoder (D_func),
WITHOUT any artificial minimum-shift loss (L_resp).

Evaluates 3 seeds (2026, 2027, 2028) for Lorentz-64D and Euclidean-64D on strictly blind audit3_int:
  - Re-encoded relational metrics (G2)
  - Re-encoded D_func FVU + finite-sample sub-view robustness (eliminating B9 tail collapse)
  - Unforced functional variation d_F(D(z_i(xi)), D(mu_i)) inside sampled regions A_i
  - Exact C-infinity jacrev Pullback Metric G_F(mu_i) = J_i^T M_l J_i (CPU float64 LAPACK eigh)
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
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import (
    SEEDS,
    TAU_H,
    SharedFactorEncoder,
    build_intra_and_inter_slates_b5_b12,
    compute_split_fingerprints_and_affinities_b5_b12,
    evaluate_space_split_b5_b12,
)
from stage2_b5_b12.p4_region_jacobian_native_audit import (
    exp_map_smooth,
    gram_fvu,
    log_origin_smooth,
    parallel_transport_from_origin,
)
from stage2_pre_ec import ARTIFACTS_DIR, CACHE_TMP_DIR, PRE_EC_CACHE_DIR, REPORTS_DIR
from stage2_pre_ec.provenance_v82 import (
    assert_upstream_provenance,
    check_disk_budget,
    compute_transitive_stage_provenance,
)
from stage2_slim.gate1b_train_space import activate_phys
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


@torch.no_grad()
def compute_64img_subview_fingerprints(
    sname: str,
    img_slice: slice,
    catalog: List[dict],
    probes: dict,
    probe: dict,
    phys: dict,
    bases: dict,
    eps0_s: float,
) -> dict:
    """
    Compute 64-img/task (192-img total) finite-sample fingerprints matching audit3_int / audit3_sel
    sample geometry, strictly from train_fp_a / train_fp_b / val_b_fp splits.
    """
    n_f = len(catalog)
    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    meta = probes["splits"][sname]
    tids = meta["task_ids"]

    # Pick deterministic 64 imgs/task within sname via img_slice (0:64 or 64:128)
    sel_pos = []
    for t_idx in range(3):
        t_pos = torch.where(tids == t_idx)[0][img_slice]
        sel_pos.append(t_pos)
    sel_idx = torch.cat(sel_pos, dim=0)

    n_img = len(sel_idx)
    n_sub = int(len(tok_sub_42))
    n_tok = n_img * n_sub

    mu_in, sd_in, P_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, P_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    U_out = bases["U_out"].to(DEVICE)
    tri_r, tri_c = torch.triu_indices(64, 64, offset=0, device=DEVICE)

    g_sel = meta["global_indices"][sel_idx]
    hb4_flat = probe["hb4"][tok_42_orig][:, g_sel].permute(1, 0, 2).reshape(n_tok, 768).float().to(DEVICE)
    hb4_tilde = (hb4_flat - mu_b4) / sd_b4
    phi_ctx = F.silu(hb4_tilde @ P_ctx)

    x_even = torch.empty((n_f, 5155), dtype=torch.float32)
    s_raw = torch.empty((n_f, 128, 768), dtype=torch.float32)

    mod_to_fids: Dict[Tuple[int, int], List[int]] = {(b, t): [] for b in BLOCKS_8 for t in range(3)}
    for item in catalog:
        mod_to_fids[(item["block"], item["task_idx"])].append(item["fid"])

    for b in BLOCKS_8:
        h_l = meta["h"][b][sel_idx][:, tok_sub_42, :].reshape(n_tok, 768).float().to(DEVICE)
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

    s_hat = s_raw / (s_raw.flatten(1).norm(dim=1)[:, None, None] + eps0_s)
    return {"x_even": x_even, "s_hat": s_hat}


class JointCapabilityRegionModel(nn.Module):
    """
    Joint Stage II (G2 + P4) Model:
      - Unfrozen `SharedFactorEncoder(geometry)` -> Lorentz H^64 (kappa=-1) or Euclidean R^64
      - Local Anisotropic Region Generator A_i = U_i diag(sigma_i) in R^{64 x rank} conditioned on x_even & u_i
      - Strictly-Odd Polarity Encoder P_psi(s_hat) in R^{64}
      - Full-Rank Smooth Block-Headed Functional Decoder D_l(u(z), s_i) -> alpha in R^{M_l}
    Zero Task-ID / Layer-ID in Encoder, Region Head, or Polarity Encoder.
    """

    def __init__(
        self,
        geometry: str,
        m_l_by_block: Dict[int, int],
        even_dim: int = 5155,
        n_phi: int = 128,
        d_model: int = 768,
        lat_dim: int = 64,
        pol_dim: int = 64,
        dec_dim: int = 512,
        rank: int = 8,
    ):
        super().__init__()
        self.geometry = geometry
        self.lat_dim = lat_dim
        self.pol_dim = pol_dim
        self.dec_dim = dec_dim
        self.rank = rank
        self.op_scale = math.sqrt(float(n_phi * d_model))

        self.encoder = SharedFactorEncoder(geometry=geometry, even_dim=even_dim, n_phi=n_phi, d_model=d_model, lat_dim=lat_dim)

        self.pol_col = nn.Linear(d_model, 64, bias=False)
        self.pol_row = nn.Linear(n_phi, 16, bias=False)
        self.pol_mlp = nn.Sequential(
            nn.Linear(16 * 64, 256, bias=False),
            nn.Tanh(),
            nn.Linear(256, pol_dim, bias=False),
        )
        self.pol_gate = nn.Sequential(
            nn.Linear(pol_dim, dec_dim, bias=False),
            nn.Tanh(),
            nn.Linear(dec_dim, dec_dim, bias=False),
        )
        self.pol_skip = nn.Linear(pol_dim, dec_dim, bias=False)

        self.u_trunk = nn.Sequential(
            nn.Linear(lat_dim, dec_dim),
            nn.SiLU(),
            ResBlock(dec_dim),
            ResBlock(dec_dim),
            nn.Linear(dec_dim, dec_dim),
        )
        self.heads = nn.ModuleDict({str(b): nn.Linear(dec_dim, m_l_by_block[b], bias=False) for b in BLOCKS_8})

        # Anisotropic local region A_i in R^{64 x rank} conditioned on x_even + tangent anchor u_i
        self.reg_trunk = nn.Sequential(
            nn.Linear(even_dim + lat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.reg_dirs = nn.Linear(256, lat_dim * rank)
        self.reg_sigmas = nn.Linear(256, rank)
        nn.init.constant_(self.reg_sigmas.bias, -0.95)  # ~0.098 initial sigma near prior 0.10

    def encode_anchor(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode(x_even, s_hat)

    def manifold_to_tangent(self, z: torch.Tensor) -> torch.Tensor:
        return log_origin_smooth(z) if self.geometry == "lorentz" else z

    def _pol_raw(self, s_hat: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.pol_col(s_hat * self.op_scale))
        h = torch.tanh(self.pol_row(h.transpose(1, 2)))
        return self.pol_mlp(h.flatten(1))

    def encode_polarity(self, s_hat: torch.Tensor) -> torch.Tensor:
        return torch.tanh(0.5 * (self._pol_raw(s_hat) - self._pol_raw(-s_hat)))

    def predict_region(self, x_even: torch.Tensor, u_anc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x_even - self.encoder.even_mean) / self.encoder.even_std
        h = self.reg_trunk(torch.cat((xn, u_anc), dim=-1))
        raw_d = self.reg_dirs(h).view(-1, self.lat_dim, self.rank)
        u_orth, _ = torch.linalg.qr(raw_d, mode="reduced")
        sigmas = 0.35 * torch.sigmoid(self.reg_sigmas(h)).clamp_min(5e-3)
        a_mat = u_orth * sigmas[:, None, :]
        return a_mat, u_orth, sigmas

    def sample_z(self, mu: torch.Tensor, a_mat: torch.Tensor, xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        delta_u = torch.einsum("...dr,...r->...d", a_mat, xi)
        if self.geometry == "lorentz":
            v = parallel_transport_from_origin(mu, delta_u)
            return exp_map_smooth(mu, v), delta_u
        return mu + delta_u, delta_u

    def decode_block(self, z: torch.Tensor, s_pol: torch.Tensor, block: int) -> torch.Tensor:
        u = self.manifold_to_tangent(z)
        hu = F.silu(self.u_trunk(u))
        h_odd = hu * self.pol_gate(s_pol) + 0.25 * self.pol_skip(s_pol)
        return self.heads[str(block)](h_odd)


def train_and_audit_joint_seed(
    geometry: str,
    seed: int,
    init_enc_state: dict,
    fp_pack: dict,
    comp_pack: dict,
    sl_pack: dict,
    catalog: List[dict],
    micro: dict,
    gram_pack: dict,
    eps0_rms: float,
    layers_np: np.ndarray,
    tasks_np: np.ndarray,
    stage_a_epochs: int = 160,
    stage_b_epochs: int = 240,
) -> dict:
    torch.manual_seed(seed)
    t0 = time.time()
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    model = JointCapabilityRegionModel(geometry, m_l_by_blk).to(DEVICE)
    model.encoder.load_state_dict(copy.deepcopy(init_enc_state))

    xA, sA = fp_pack["x_even_A"].to(DEVICE), fp_pack["s_hat_A"].to(DEVICE)
    xB, sB = fp_pack["x_even_B"].to(DEVICE), fp_pack["s_hat_B"].to(DEVICE)
    xAs, sAs = fp_pack["x_even_A64"].to(DEVICE), fp_pack["s_hat_A64"].to(DEVICE)
    xBs, sBs = fp_pack["x_even_B64"].to(DEVICE), fp_pack["s_hat_B64"].to(DEVICE)
    xVal128, sVal128 = fp_pack["x_even_val"].to(DEVICE), fp_pack["s_hat_val"].to(DEVICE)
    xVal64, sVal64 = fp_pack["x_even_val64"].to(DEVICE), fp_pack["s_hat_val64"].to(DEVICE)
    xAud, sAud = fp_pack["x_even_aud"].to(DEVICE), fp_pack["s_hat_aud"].to(DEVICE)

    alpha_true_gpu = {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    fids_gpu = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    grams_gpu = {k: v.to(DEVICE) for k, v in gram_pack["grams"].items()}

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
        for k, sd in (("A", sl_pack["sl_a"]), ("B", sl_pack["sl_b"]))
    }

    def g2_slate_loss(z_all: torch.Tensor, vkey: str) -> torch.Tensor:
        sd = gpu_sl[vkey]
        d_sq_in = model.encoder.dist_sq(z_all[ar_f], z_all[sd["ic"]])
        l_intra = (sd["ip"] * (sd["ip"].clamp_min(1e-12).log() - F.log_softmax(-d_sq_in / TAU_H, dim=1))).sum(dim=1).mean()
        d_sq_ir = model.encoder.dist_sq(z_all[sd["rc_anc"][:, None]], z_all[sd["rc_c"]])
        rk = (sd["rc_p"] * (sd["rc_p"].clamp_min(1e-12).log() - F.log_softmax(-d_sq_ir / TAU_H, dim=1))).sum(dim=1)
        l_inter = (rk * sd["rc_w"]).sum() / sd["rc_w"].sum().clamp_min(1e-12)
        return l_intra + 0.25 * l_inter

    rng = torch.Generator(device=DEVICE).manual_seed(seed + 177)

    # -------- Stage A: Warm Decoder + Polarity with Gentle Unfrozen Encoder Co-adaptation --------
    enc_params = list(model.encoder.parameters())
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and not n.startswith("reg_")]
    reg_params = [p for n, p in model.named_parameters() if n.startswith("reg_")]

    opt_a = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 1.2e-4},
            {"params": dec_params, "lr": 1.5e-3},
        ],
        weight_decay=1e-4,
    )
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=stage_a_epochs, eta_min=5e-5)

    for ep in range(1, stage_a_epochs + 1):
        model.train()
        opt_a.zero_grad(set_to_none=True)
        zA = model.encode_anchor(xA, sA)
        zB = model.encode_anchor(xB, sB)
        # Finite-sample subview encoding regularization (eliminates re-encoding tail jump!)
        if ep % 2 == 0:
            zSub = model.encode_anchor(xAs, sAs)
            sp_Sub = model.encode_polarity(sAs)
            sub_gram_key = "train_fp_a"
        else:
            zSub = model.encode_anchor(xBs, sBs)
            sp_Sub = model.encode_polarity(sBs)
            sub_gram_key = "train_fp_b"

        l_g2 = 0.5 * (g2_slate_loss(zA, "A") + g2_slate_loss(zB, "B"))
        l_align = model.encoder.dist_sq(zA, zB).mean()
        sp_A = model.encode_polarity(sA)
        sp_B = model.encode_polarity(sB)
        uA = model.manifold_to_tangent(zA)
        uB = model.manifold_to_tangent(zB)

        l_dec = xA.new_zeros(())
        for b in BLOCKS_8:
            fids = fids_gpu[b]
            a_t = alpha_true_gpu[b]
            mA, mB, mS = grams_gpu[("train_fp_a", b)], grams_gpu[("train_fp_b", b)], grams_gpu[(sub_gram_key, b)]
            pA = model.decode_block(zA[fids], sp_A[fids], b)
            pB = model.decode_block(zB[fids], sp_B[fids], b)
            pS = model.decode_block(zSub[fids], sp_Sub[fids], b)

            # Tangent mix + finite-sample noise injection
            t_mix = torch.rand((len(fids), 1), generator=rng, device=DEVICE)
            u_mix = (1.0 - t_mix) * uA[fids] + t_mix * uB[fids] + 0.025 * torch.randn(uA[fids].shape, generator=rng, device=DEVICE)
            if geometry == "lorentz":
                orig = torch.zeros((len(fids), 65), device=DEVICE)
                orig[:, 0] = 1.0
                z_mix = exp_map_smooth(orig, torch.cat((torch.zeros((len(fids), 1), device=DEVICE), u_mix), dim=-1))
            else:
                z_mix = u_mix
            sp_mix = model.encode_polarity((1.0 - t_mix[:, :, None]) * sA[fids] + t_mix[:, :, None] * sB[fids])
            pMix = model.decode_block(z_mix, sp_mix, b)

            l_b = (
                gram_fvu(pA, a_t, mA, eps0_rms).mean()
                + gram_fvu(pB, a_t, mB, eps0_rms).mean()
                + 0.75 * gram_fvu(pS, a_t, mS, eps0_rms).mean()
                + 0.50 * gram_fvu(pMix, a_t, mA, eps0_rms).mean()
            )
            l_dec = l_dec + l_b / float(len(BLOCKS_8))

        loss_a = l_g2 + 0.05 * l_align + 1.25 * l_dec
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_a.step()
        sched_a.step()

    # -------- Stage B: End-to-End Joint (Encoder + Region A_i + Polarity + Decoder), NO artificial L_resp --------
    opt_b = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 1.0e-4},
            {"params": dec_params, "lr": 6.0e-4},
            {"params": reg_params, "lr": 2.0e-3},
        ],
        weight_decay=1e-4,
    )
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=stage_b_epochs, eta_min=5e-5)
    sigma0 = 0.10
    n_mc = 6

    rng_val = torch.Generator(device=DEVICE).manual_seed(seed + 999)
    val_xi_by_b = {b: torch.randn((len(fids_gpu[b]), n_mc, 8), generator=rng_val, device=DEVICE) for b in BLOCKS_8}

    best_val_score = float("inf")
    best_state = None
    best_ep = -1

    for ep in range(1, stage_b_epochs + 1):
        model.train()
        opt_b.zero_grad(set_to_none=True)

        vkey = "A" if ep % 2 == 1 else "B"
        xin, sin = (xA, sA) if vkey == "A" else (xB, sB)
        xs, ss = (xAs, sAs) if vkey == "A" else (xBs, sBs)
        gkey = "train_fp_a" if vkey == "A" else "train_fp_b"

        z_anc = model.encode_anchor(xin, sin)
        z_sub = model.encode_anchor(xs, ss)
        sp_anc = model.encode_polarity(sin)
        sp_sub = model.encode_polarity(ss)
        u_anc = model.manifold_to_tangent(z_anc)

        l_g2 = g2_slate_loss(z_anc, vkey)
        a_mat, _, sigmas = model.predict_region(xin, u_anc.detach())
        kl_sig = 0.5 * ((sigmas / sigma0).square() - 1.0 - 2.0 * (sigmas / sigma0).log()).sum(dim=-1).mean()

        l_anc_tot = xin.new_zeros(())
        l_mc_tot = xin.new_zeros(())
        for b in BLOCKS_8:
            fids = fids_gpu[b]
            nf_b = len(fids)
            a_t = alpha_true_gpu[b]
            mG = grams_gpu[(gkey, b)]

            p_anc = model.decode_block(z_anc[fids], sp_anc[fids], b)
            p_sub = model.decode_block(z_sub[fids], sp_sub[fids], b)
            l_anc_tot = l_anc_tot + (gram_fvu(p_anc, a_t, mG, eps0_rms).mean() + 0.75 * gram_fvu(p_sub, a_t, mG, eps0_rms).mean()) / float(len(BLOCKS_8))

            xi = torch.randn((nf_b, n_mc, 8), generator=rng, device=DEVICE)
            mu_exp = z_anc[fids][:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
            sp_exp = sp_anc[fids][:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
            a_exp = a_mat[fids][:, None, :, :].expand(-1, n_mc, -1, -1).reshape(nf_b * n_mc, 64, 8)
            z_samp, _ = model.sample_z(mu_exp, a_exp, xi.reshape(nf_b * n_mc, 8))
            pred_mc = model.decode_block(z_samp, sp_exp, b).view(nf_b, n_mc, -1)
            fvu_mc = gram_fvu(pred_mc, a_t[:, None, :], mG, eps0_rms)
            l_mc = fvu_mc.mean() + 4.0 * F.relu(fvu_mc - 0.12).square().mean()
            l_mc_tot = l_mc_tot + l_mc / float(len(BLOCKS_8))

        loss_b = l_g2 + 1.25 * l_anc_tot + 1.00 * l_mc_tot + 0.04 * kl_sig
        loss_b.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_b.step()
        sched_b.step()

        if ep % 20 == 0 or ep == stage_b_epochs:
            model.eval()
            with torch.no_grad():
                ev_v = evaluate_space_split_b5_b12(model.encoder, comp_pack["comp_a"], comp_pack["comp_val"], sl_pack["sl_val"], catalog, layers_np, tasks_np, n_perm=0)
                zV = model.encode_anchor(xVal128, sVal128)
                zV64 = model.encode_anchor(xVal64, sVal64)
                spV = model.encode_polarity(sVal128)
                spV64 = model.encode_polarity(sVal64)
                uV = model.manifold_to_tangent(zV)
                aV, _, _ = model.predict_region(xVal128, uV)
                fv_anc, fv_64, fv_mc = [], [], []
                for b in BLOCKS_8:
                    fids = fids_gpu[b]
                    nf_b = len(fids)
                    a_t = alpha_true_gpu[b]
                    mV = grams_gpu[("val_b_fp", b)]
                    pV = model.decode_block(zV[fids], spV[fids], b)
                    pV64 = model.decode_block(zV64[fids], spV64[fids], b)
                    fv_anc.append(float(gram_fvu(pV, a_t, mV, eps0_rms).mean()))
                    fv_64.append(float(gram_fvu(pV64, a_t, mV, eps0_rms).mean()))

                    mu_e = zV[fids][:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
                    sp_e = spV[fids][:, None, :].expand(-1, n_mc, -1).reshape(nf_b * n_mc, -1)
                    a_e = aV[fids][:, None, :, :].expand(-1, n_mc, -1, -1).reshape(nf_b * n_mc, 64, 8)
                    zs_v, _ = model.sample_z(mu_e, a_e, val_xi_by_b[b].reshape(nf_b * n_mc, 8))
                    pv_mc = model.decode_block(zs_v, sp_e, b).view(nf_b, n_mc, -1)
                    fvm = gram_fvu(pv_mc, a_t[:, None, :], mV, eps0_rms)
                    fv_mc.append(float(fvm.mean() + 4.0 * F.relu(fvm - 0.15).square().mean()))
                score_v = ev_v["total_slate_kl"] + 2.0 * float(np.mean(fv_anc)) + 1.5 * float(np.mean(fv_64)) + 1.5 * float(np.mean(fv_mc))
                if score_v < best_val_score:
                    best_val_score = score_v
                    best_state = copy.deepcopy(model.state_dict())
                    best_ep = ep

    model.load_state_dict(best_state)
    model.eval()

    # Exact implementation checks (Lorentz sign-flip & decoder odd equivariance)
    with torch.no_grad():
        sp_pos = model.encode_polarity(sA[:32])
        sp_neg = model.encode_polarity(-sA[:32])
        pol_odd_err = float((sp_pos + sp_neg).abs().max())
        z_sub32 = model.encode_anchor(xA[:32], sA[:32])
        a_pos = model.decode_block(z_sub32, sp_pos, 5)
        a_neg = model.decode_block(z_sub32, sp_neg, 5)
        dec_odd_err = float((a_pos + a_neg).abs().max())

    # -------- Blind audit3_int Evaluation (G2 Re-encoded + P4 Anchor/Reencoded + Unforced Region d_F + Jacrev G_F) --------
    g2_aud = evaluate_space_split_b5_b12(
        model.encoder, comp_pack["comp_a"], comp_pack["comp_aud"], sl_pack["sl_aud"],
        catalog, layers_np, tasks_np, n_perm=500 if seed == SEEDS[0] else 0, compute_fixed_viewa=True,
    )

    with torch.no_grad():
        mu_A = model.encode_anchor(xA, sA)
        mu_Aud = model.encode_anchor(xAud, sAud)
        sp_A_all = model.encode_polarity(sA)
        sp_Aud_all = model.encode_polarity(sAud)
        a_mat_A, _, sig_A = model.predict_region(xA, model.manifold_to_tangent(mu_A))

    rng_a = torch.Generator(device=DEVICE).manual_seed(9090 + seed)
    n_draw = 32
    anc_fvus, reenc_aud_fvus, mc_fvus = [], [], []
    acc_reg_15, acc_reg_20, df_vals = [], [], []
    j_frob_list, reff_list, sf_list, reg_top8, reg_bot8 = [], [], [], [], []
    per_block_audit = {}

    for b in BLOCKS_8:
        fids = fids_gpu[b]
        nf_b = len(fids)
        a_t = alpha_true_gpu[b]
        m_aud = grams_gpu[("audit3_int", b)]

        with torch.no_grad():
            mu_b = mu_A[fids]
            sp_b = sp_A_all[fids]
            a_b = a_mat_A[fids]
            alpha_0 = model.decode_block(mu_b, sp_b, b)
            alpha_aud = model.decode_block(mu_Aud[fids], sp_Aud_all[fids], b)
            fvu_0 = gram_fvu(alpha_0, a_t, m_aud, eps0_rms)
            fvu_aud = gram_fvu(alpha_aud, a_t, m_aud, eps0_rms)
            anc_fvus.extend(fvu_0.cpu().tolist())
            reenc_aud_fvus.extend(fvu_aud.cpu().tolist())

            xi_r = torch.randn((nf_b, n_draw, 8), generator=rng_a, device=DEVICE)
            mu_exp = mu_b[:, None, :].expand(-1, n_draw, -1).reshape(nf_b * n_draw, -1)
            sp_exp = sp_b[:, None, :].expand(-1, n_draw, -1).reshape(nf_b * n_draw, -1)
            a_exp = a_b[:, None, :, :].expand(-1, n_draw, -1, -1).reshape(nf_b * n_draw, 64, 8)
            z_reg, _ = model.sample_z(mu_exp, a_exp, xi_r.reshape(nf_b * n_draw, 8))
            pred_reg = model.decode_block(z_reg, sp_exp, b).view(nf_b, n_draw, -1)
            fvu_reg = gram_fvu(pred_reg, a_t[:, None, :], m_aud, eps0_rms)
            mc_fvus.extend(fvu_reg.reshape(-1).cpu().tolist())
            acc_reg_15.extend((fvu_reg <= 0.15).float().reshape(-1).cpu().tolist())
            acc_reg_20.extend((fvu_reg <= 0.20).float().reshape(-1).cpu().tolist())

            # Honest unforced functional variation d_F(D(z_samp), D(mu)) / ||alpha_true||_M
            df_blk = gram_fvu(pred_reg, alpha_0[:, None, :], m_aud, eps0_rms).clamp_min(0.0).sqrt()  # [nf_b, n_draw]
            df_vals.extend(df_blk.reshape(-1).cpu().tolist())

        # Exact C-infinity jacrev G_F(mu_i) on seed 2026 (CPU float64 LAPACK eigh)
        blk_jf, blk_reff, blk_sf, blk_t8, blk_b8 = [], [], [], [], []
        if seed == SEEDS[0]:
            u_orth_b = a_b / sig_A[fids][:, None, :].clamp_min(1e-8)
            for idx_loc in range(nf_b):
                mu_1 = mu_b[idx_loc]
                sp_1 = sp_b[idx_loc]
                a_t1 = a_t[idx_loc]

                def f_tan(v_64: torch.Tensor) -> torch.Tensor:
                    if geometry == "lorentz":
                        zp = exp_map_smooth(mu_1.unsqueeze(0), parallel_transport_from_origin(mu_1.unsqueeze(0), v_64.unsqueeze(0)))
                    else:
                        zp = (mu_1 + v_64).unsqueeze(0)
                    return model.decode_block(zp, sp_1.unsqueeze(0), b).squeeze(0)

                jac = torch.func.jacrev(f_tan)(torch.zeros(64, device=DEVICE, dtype=torch.float32))
                assert torch.isfinite(jac).all(), f"Non-finite Jacobian in {geometry} B{b}"
                with torch.no_grad():
                    gf = jac.T @ m_aud @ jac
                    gf_sym = 0.5 * (gf + gf.T)
                    tr1 = float(torch.trace(gf_sym).clamp_min(0.0))
                    tr2 = float((gf_sym @ gf_sym).trace().clamp_min(1e-18))
                    reff = (tr1 * tr1) / tr2
                    blk_jf.append(math.sqrt(tr1))
                    blk_reff.append(reff)
                    j_frob_list.append(math.sqrt(tr1))
                    reff_list.append(reff)

                    e_base = float((a_t1 @ m_aud @ a_t1).clamp_min(eps0_rms ** 2).sqrt())
                    v_dir = F.normalize(u_orth_b[idx_loc, :, 0], dim=0) * 0.15
                    z_eps = exp_map_smooth(mu_1.unsqueeze(0), parallel_transport_from_origin(mu_1.unsqueeze(0), v_dir.unsqueeze(0))) if geometry == "lorentz" else (mu_1 + v_dir).unsqueeze(0)
                    da = model.decode_block(z_eps, sp_1.unsqueeze(0), b).squeeze(0) - alpha_0[idx_loc]
                    sf_v = float((da @ m_aud @ da).clamp_min(0.0).sqrt()) / (0.15 * e_base)
                    blk_sf.append(sf_v)
                    sf_list.append(sf_v)

                    gf_d = gf_sym.double().cpu()
                    gf_d = gf_d + 1e-12 * torch.trace(gf_d).clamp_min(1e-12) * torch.eye(64, dtype=torch.float64)
                    _, evec_cpu = torch.linalg.eigh(gf_d)
                    evec = evec_cpu.float().to(DEVICE)
                    t8 = float((u_orth_b[idx_loc].T @ evec[:, -8:]).square().sum() / 8.0)
                    b8 = float((u_orth_b[idx_loc].T @ evec[:, :8]).square().sum() / 8.0)
                    blk_t8.append(t8)
                    blk_b8.append(b8)
                    reg_top8.append(t8)
                    reg_bot8.append(b8)

        per_block_audit[f"B{b}"] = {
            "n_factors": int(nf_b),
            "anchor_fvu_mean": round(float(fvu_0.mean()), 5),
            "reencoded_audit_fvu_mean": round(float(fvu_aud.mean()), 5),
            "reencoded_audit_fvu_median": round(float(fvu_aud.median()), 5),
            "region_mc_fvu_mean": round(float(fvu_reg.mean()), 5),
            "region_accept_eps20": round(float((fvu_reg <= 0.20).float().mean()), 4),
            "unforced_d_F_mean": round(float(df_blk.mean()), 4),
            "unforced_d_F_median": round(float(df_blk.median()), 4),
            "nontrivial_df_ge_002_frac": round(float((df_blk >= 0.02).float().mean()), 4),
            **({"mean_r_eff": round(float(np.mean(blk_reff)), 2), "mean_j_frob": round(float(np.mean(blk_jf)), 4)} if blk_reff else {}),
        }

    df_arr = np.array(df_vals, dtype=np.float64)
    p4_aud = {
        "best_val_b_epoch": best_ep,
        "sigma_mean": round(float(sig_A.mean()), 4),
        "anchor_fvu_mean": round(float(np.mean(anc_fvus)), 5),
        "anchor_fvu_median": round(float(np.median(anc_fvus)), 5),
        "reencoded_audit_fvu_mean": round(float(np.mean(reenc_aud_fvus)), 5),
        "reencoded_audit_fvu_median": round(float(np.median(reenc_aud_fvus)), 5),
        "reencoded_audit_fvu_p90": round(float(np.quantile(reenc_aud_fvus, 0.90)), 5),
        "region_mc_fvu_mean": round(float(np.mean(mc_fvus)), 5),
        "region_accept_eps15": round(float(np.mean(acc_reg_15)), 4),
        "region_accept_eps20": round(float(np.mean(acc_reg_20)), 4),
        "unforced_d_F_mean": round(float(df_arr.mean()), 4),
        "unforced_d_F_median": round(float(np.median(df_arr)), 4),
        "unforced_d_F_ge_002_frac": round(float((df_arr >= 0.02).mean()), 4),
        "unforced_d_F_ge_005_frac": round(float((df_arr >= 0.05).mean()), 4),
        "unforced_d_F_flat_lt_001_frac": round(float((df_arr < 0.01).mean()), 4),
        "implementation_checks": {"polarity_odd_err": pol_odd_err, "decoder_odd_err": dec_odd_err},
        "per_block": per_block_audit,
        **({
            "pullback_r_eff_mean": round(float(np.mean(reff_list)), 2),
            "pullback_r_eff_median": round(float(np.median(reff_list)), 2),
            "jacobian_frob_mean": round(float(np.mean(j_frob_list)), 4),
            "normalized_S_F_mean": round(float(np.mean(sf_list)), 4),
            "region_energy_in_top8_gf": round(float(np.mean(reg_top8)), 4),
            "region_energy_in_bot8_gf": round(float(np.mean(reg_bot8)), 4),
        } if reff_list else {}),
    }

    print(
        f"  [Joint {geometry:9s} s={seed}] ep={best_ep:03d} | "
        f"G2: r16={g2_aud['intra_recall_at_16']:.4f} ctAUC={g2_aud['cross_task_intra_auroc_mean']:.4f} "
        f"interAnc={g2_aud['inter_per_anchor_auroc_mean']:.4f} | "
        f"P4: anc={p4_aud['anchor_fvu_mean']:.4f} reenc={p4_aud['reencoded_audit_fvu_mean']:.4f}(med={p4_aud['reencoded_audit_fvu_median']:.4f}) "
        f"acc20={p4_aud['region_accept_eps20']:.3f} dF={p4_aud['unforced_d_F_mean']:.4f} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "geometry": geometry,
        "seed": seed,
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "g2_audit3_int": g2_aud,
        "p4_audit3_int": p4_aud,
    }


def aggregate_3seed(runs: List[dict]) -> dict:
    g2_keys = (
        "intra_recall_at_16", "intra_spearman_rho_mean", "cross_task_intra_auroc_mean",
        "inter_per_anchor_auroc_mean", "inter_high_conf_recall16", "inter_all_pairs_auroc",
        "cross_view_drift_ratio", "cross_view_top1_self_retrieval_acc",
        "cross_view_pairwise_dist_spearman", "collapse_rate",
    )
    p4_keys = (
        "anchor_fvu_mean", "reencoded_audit_fvu_mean", "reencoded_audit_fvu_median",
        "reencoded_audit_fvu_p90", "region_mc_fvu_mean", "region_accept_eps15",
        "region_accept_eps20", "unforced_d_F_mean", "unforced_d_F_ge_002_frac",
        "unforced_d_F_flat_lt_001_frac", "sigma_mean",
    )
    g2_agg, p4_agg = {}, {}
    for k in g2_keys:
        vals = np.array([r["g2_audit3_int"][k] for r in runs], dtype=np.float64)
        g2_agg[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)}
    for k in p4_keys:
        vals = np.array([r["p4_audit3_int"][k] for r in runs], dtype=np.float64)
        p4_agg[k] = {"mean": round(float(vals.mean()), 5), "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 5)}
    for pk in ("pullback_r_eff_mean", "pullback_r_eff_median", "jacobian_frob_mean", "normalized_S_F_mean", "region_energy_in_top8_gf", "region_energy_in_bot8_gf"):
        if pk in runs[0]["p4_audit3_int"]:
            p4_agg[pk] = runs[0]["p4_audit3_int"][pk]
    return {"g2_3seed": g2_agg, "p4_3seed": p4_agg, "seed2026_p4_per_block": runs[0]["p4_audit3_int"]["per_block"]}


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step1_rep = json.loads((REPORTS_DIR / "step1_g1_capacity_and_microbasis_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(B512_ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(CACHE_TMP_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(PRE_EC_CACHE_DIR / "micro_basis_and_grams_v82.pt", map_location="cpu", weights_only=False)

    catalog = mb_pack["catalog"]
    micro = mb_pack["micro"]
    gram_pack = mb_pack["gram_pack"]
    eps0_rms = float(mb_pack["eps0_rms"])
    eps0_s = float(g2_ckpt["eps0_s"])
    bases = g2_ckpt["bases"]
    w_inter = g2_ckpt["w_inter"]

    layers_np = np.array([it["layer"] for it in catalog], dtype=np.int64)
    tasks_np = np.array([it["task_idx"] for it in catalog], dtype=np.int64)

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    # Recompute/load compact base affinities + 64-img finite-sample subviews
    sub_cache = PRE_EC_CACHE_DIR / "fingerprints_64img_v82.pt"
    if sub_cache.exists():
        sub_fp = torch.load(sub_cache, map_location="cpu", weights_only=False)
    else:
        print("[Step 2] Computing 64-img/task finite-sample fingerprints (A64, B64, val64, sel64)...", flush=True)
        sub_a = compute_64img_subview_fingerprints("train_fp_a", slice(0, 64), catalog, probes, probe, phys, bases, eps0_s)
        sub_b = compute_64img_subview_fingerprints("train_fp_b", slice(0, 64), catalog, probes, probe, phys, bases, eps0_s)
        sub_val = compute_64img_subview_fingerprints("val_b_fp", slice(0, 64), catalog, probes, probe, phys, bases, eps0_s)
        comp_sel = compute_split_fingerprints_and_affinities_b5_b12("audit3_sel", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
        sub_fp = {
            "x_even_A64": sub_a["x_even"], "s_hat_A64": sub_a["s_hat"],
            "x_even_B64": sub_b["x_even"], "s_hat_B64": sub_b["s_hat"],
            "x_even_val64": sub_val["x_even"], "s_hat_val64": sub_val["s_hat"],
            "x_even_sel": comp_sel["x_even"], "s_hat_sel": comp_sel["s_hat"],
        }
        atomic_save(sub_fp, sub_cache)

    comp_a = compute_split_fingerprints_and_affinities_b5_b12("train_fp_a", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_b = compute_split_fingerprints_and_affinities_b5_b12("train_fp_b", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_val = compute_split_fingerprints_and_affinities_b5_b12("val_b_fp", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_aud = compute_split_fingerprints_and_affinities_b5_b12("audit3_int", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)

    sl_a = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_a, layers_np, w_inter, seed=2026, use_pure_ref_positives=False)
    sl_b = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_b, layers_np, w_inter, seed=2027, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=False)
    sl_val = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_val, layers_np, w_inter, seed=2028, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=True)
    sl_aud = build_intra_and_inter_slates_b5_b12(comp_a, comp_b, comp_aud, layers_np, w_inter, seed=2029, q_act_90=sl_a["q_act_90"], q_write_90=sl_a["q_write_90"], use_pure_ref_positives=True)

    fp_pack = {**fp_ab, **sub_fp}
    comp_pack = {"comp_a": comp_a, "comp_b": comp_b, "comp_val": comp_val, "comp_aud": comp_aud}
    sl_pack = {"sl_a": sl_a, "sl_b": sl_b, "sl_val": sl_val, "sl_aud": sl_aud}

    print("\n[Step 2] Joint End-to-End Training (Lorentz-64D vs Euclidean-64D, 3 seeds each)...", flush=True)
    lor_runs = [
        train_and_audit_joint_seed(
            "lorentz", s, g2_ckpt["lorentz_runs"][i]["state_dict"],
            fp_pack, comp_pack, sl_pack, catalog, micro, gram_pack, eps0_rms, layers_np, tasks_np,
        )
        for i, s in enumerate(SEEDS)
    ]
    euc_runs = [
        train_and_audit_joint_seed(
            "euclidean", s, g2_ckpt["euclidean_runs"][i]["state_dict"],
            fp_pack, comp_pack, sl_pack, catalog, micro, gram_pack, eps0_rms, layers_np, tasks_np,
        )
        for i, s in enumerate(SEEDS)
    ]

    atomic_save(
        {
            "lorentz_runs": lor_runs,
            "euclidean_runs": euc_runs,
            "lorentz_intra_only_enc": g2_ckpt["lorentz_intra_only_runs"][0]["state_dict"],
            "m_l_by_block": {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8},
            "eps0_rms": eps0_rms,
            "eps0_s": eps0_s,
        },
        ARTIFACTS_DIR / "joint_g2_p4_models_v82.pt",
    )

    prov = compute_transitive_stage_provenance(
        "Step2_Joint_G2_P4_Regions_Decoder_V82",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step1_upstream_H_unified": step1_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"seeds": list(SEEDS), "stage_a_epochs": 160, "stage_b_epochs": 240, "sigma0": 0.10, "L_resp": "REMOVED"},
    )

    report = {
        "blocks_covered": list(BLOCKS_8),
        "n_active_factors": len(catalog),
        "design_note": "Encoder, Region A_i, Polarity P_psi, and Functional Decoder D_l trained end-to-end jointly with 64-img subview robustness and NO artificial L_resp shift-forcing loss.",
        "lorentz_3seed_audit3_int": aggregate_3seed(lor_runs),
        "euclidean_3seed_audit3_int": aggregate_3seed(euc_runs),
        "lorentz_seed2026_perm_null": lor_runs[0]["g2_audit3_int"]["perm_null"],
        "euclidean_seed2026_perm_null": euc_runs[0]["g2_audit3_int"]["perm_null"],
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(report, REPORTS_DIR / "step2_joint_g2_p4_report.json")
    print(f"[Step 2] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
