"""
MHRON 7.0 Complete 8-Layer Audit & Verification Script (Audit 1-4 + Regional Independence Proofs + PNG).

Evaluates checkpoints saved by train_mhron70_regional.py:
  - Audit 1: Held-out regional FVU & Real CLIP Dev 6,189-image consecutive 8-layer regional replacement.
  - Audit 2: Dual-view held-out geometry + Learned Region Independence Proofs (val_b_fp task-centered |r|,
             768D write-subspace cosine vs matched random null, hyperbolic between/within ratio, cross-task share).
  - Audit 3: Region-to-Region B_l real vs shuffled FVU degradation across all 7 transitions + Real CLIP Dev
             Selective Ablations on Top-12 learned regions (KL, Delta Acc, 12x12 logit-shift cosine).
  - Audit 4: Strict cross-layer + cross-task held-out R^2 gain.
  - Exports JSON report + clean 4-panel 300 DPI PNG.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_V60_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v60")
if os.path.isdir(_V60_DIR) and _V60_DIR not in sys.path:
    sys.path.insert(0, _V60_DIR)

from audit_mhron60_lorentz import (  # noqa: E402
    run_audit2_geometry,
    run_audit4_cross_recon_heldout,
)
from mhron60_common import (  # noqa: E402
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    build_full_dev_hb4,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    sha256_file,
)
from phase0_probe_ops import (  # noqa: E402
    build_disjoint_fp_splits,
    build_or_load_probe_b4_val,
    extract_frozen_block_linear_params,
    load_phase0_experts,
    run_expert_trajectories,
)
from rw_set_lorentz import batched_multihead_lorentz_dist, native_gelu  # noqa: E402
from train_mhron60_lorentz import _precompute_transport_bases  # noqa: E402
from regional_lorentz_net import FactoredRegionalTransportFn, RegionalHyperbolicRWNetwork  # noqa: E402
from train_mhron70_regional import evaluate_regional_heldout  # noqa: E402


def load_regional_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    layer_indices = list(ckpt["layer_indices"])
    K = int(ckpt["K"])
    C_pool = int(ckpt["C_pool"])
    net = RegionalHyperbolicRWNetwork(layer_indices=layer_indices, K=K, C_pool=C_pool, n_tasks=len(TASKS_3)).to(device)
    for loc_l, sd in enumerate(ckpt["dict_state_dicts"]):
        net.dicts[loc_l].load_state_dict(sd)
    net.proj.load_state_dict(ckpt["proj_state_dict"])
    net.regions.load_state_dict(ckpt["regions_state_dict"])
    net.flow.load_state_dict(ckpt["flow_state_dict"])
    net.eval()

    dicts_anchor = None
    if "anchor_dict_state_dicts" in ckpt:
        from rw_set_lorentz import LayerSharedRWDict
        dicts_anchor = torch.nn.ModuleList()
        for sd in ckpt["anchor_dict_state_dicts"]:
            da = LayerSharedRWDict(K=K, n_tasks=len(TASKS_3)).to(device)
            da.load_state_dict(sd)
            da.eval()
            dicts_anchor.append(da)
    return net, dicts_anchor, ckpt


def _offdiag_stats(mat: np.ndarray) -> Dict[str, float]:
    n = mat.shape[0]
    if n < 2:
        return {"median_abs": 0.0, "mean_abs": 0.0, "p90_abs": 0.0, "max_abs": 0.0, "frac_lt_025": 1.0}
    iu = np.triu_indices(n, k=1)
    vals = np.abs(mat[iu])
    return {
        "median_abs": round(float(np.median(vals)), 4),
        "mean_abs": round(float(np.mean(vals)), 4),
        "p90_abs": round(float(np.percentile(vals, 90)), 4),
        "max_abs": round(float(np.max(vals)), 4),
        "frac_lt_025": round(float((vals < 0.25).mean()), 4),
    }


@torch.no_grad()
def run_audit1_and_clip_eval(
    net: RegionalHyperbolicRWNetwork,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    probe: dict,
    experts: Dict[str, object],
    val_preprocess,
    device: torch.device,
    bs: int = 64,
) -> Tuple[dict, dict]:
    """Audit 1: Held-out regional FVU + Real CLIP Dev 6,189-image native vs 8-layer regional replacement."""
    val_res = evaluate_regional_heldout(net, wrapper, probe, experts, device, use_regions=True, eval_bs=32)
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}

    mu = net.regions.get_centers()
    A_pairs = [net.route_layer(loc_l, mu=mu)[1:] for loc_l in range(len(net.dicts))]

    def _eval_clip(mode: str, ablated_reg_id: Optional[int] = None) -> Tuple[Dict[str, float], List[torch.Tensor]]:
        accs = {}
        logits_by_task = []
        reg_mask = torch.ones(net.C_pool, device=device, dtype=torch.float32)
        if ablated_reg_id is not None:
            reg_mask[ablated_reg_id] = 0.0

        for t_idx, task in enumerate(TASKS_3):
            s0, s1 = dev_pack["slices"][t_idx]
            hb4_t = dev_pack["hb4_all"][:, s0:s1]
            lbl_t = dev_pack["lbl_list"][t_idx]
            head_t = dev_pack["heads"][t_idx]
            N = int(lbl_t.numel())
            corr = 0
            lg_chunks = []
            for p0 in range(0, N, bs):
                p1 = min(N, p0 + bs)
                x = hb4_t[:, p0:p1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    for l, blk_idx in enumerate(blocks):
                        blk = v.transformer.resblocks[blk_idx]
                        mlp = blk.mlp
                        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                        h_l = blk.ln_2(x)
                        if mode == "regional" and l in glob_to_loc:
                            loc_l = glob_to_loc[l]
                            y_base = blk.ls_2(mlp(h_l))
                            B_now = h_l.shape[1]
                            ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                dl = net.dicts[loc_l]
                                e_eff = dl.effective_read_vectors()
                                d_vec = F.normalize(dl.d_raw, dim=-1, eps=1e-8)
                                h_f = (ht.float() - dl.h_mean) / dl.h_rms.clamp_min(1e-6)
                                u = torch.matmul(h_f, e_eff.T) + dl.b_enc.unsqueeze(0)
                                a = native_gelu(u) * (u > dl.theta).float()
                                s = a * dl.c[t_idx].unsqueeze(0)
                                A_l, Anull_l = A_pairs[loc_l]
                                g_reg, _, _ = net.regions.compute_region_gates(s.abs(), A_l)
                                g_reg = g_reg * reg_mask.unsqueeze(0)
                                m_feat = torch.matmul(g_reg, A_l.T) + Anull_l.unsqueeze(0)
                                dF_hat = torch.matmul(m_feat * s, d_vec) + dl.beta_dec[t_idx].unsqueeze(0)
                                dF_hat = dF_hat.view(B_now, 197, 768).permute(1, 0, 2)
                                x = (x.float() + y_base.float() + dF_hat).to(torch.bfloat16)
                        else:
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                h32 = h_l.float()
                                ut = F.linear(h32, mlp.c_fc.weight.float() + dW1[t_idx, l], mlp.c_fc.bias.float() + db1[t_idx, l])
                                yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l], mlp.c_proj.bias.float() + db2[t_idx, l])
                                x = (x.float() + blk.ls_2(yt).float()).to(torch.bfloat16)
                    xf = x.permute(1, 0, 2)
                    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                    xf = v.ln_post(xf)
                    if v.proj is not None:
                        xf = xf @ v.proj
                lg = head_t(xf.float())
                lg_chunks.append(lg.cpu())
                corr += int((lg.argmax(dim=-1) == lbl_t[p0:p1]).sum().item())
            accs[task] = 100.0 * corr / float(N)
            logits_by_task.append(torch.cat(lg_chunks, dim=0))
        accs["macro"] = sum(accs.values()) / float(len(TASKS_3))
        return accs, logits_by_task

    acc_native, _ = _eval_clip("native")
    acc_reg, logits_reg_base = _eval_clip("regional")

    audit1 = {
        **val_res,
        "real_clip_dev_n_per_task": dev_pack["n_per_task"],
        "native_acc_pp": {k: round(v, 3) for k, v in acc_native.items()},
        "regional_consecutive_acc_pp": {k: round(v, 3) for k, v in acc_reg.items()},
        "consecutive_delta_macro_pp": round(acc_reg["macro"] - acc_native["macro"], 4),
    }
    return audit1, {"dev_pack": dev_pack, "eval_fn": _eval_clip, "acc_base": acc_reg, "logits_base": logits_reg_base}


@torch.no_grad()
def analyze_learned_regions_and_independence(
    net: RegionalHyperbolicRWNetwork,
    splits: dict,
    device: torch.device,
    top_m_eval: int = 24,
    img_chunk: int = 32,
    seed: int = 42,
) -> dict:
    """
    Analyze all learned open-set regions (C_active, variable q_c, cross-task shares) and run
    held-out Region Independence Proofs (task-centered activation |r|, 768D write-subspace cos,
    hyperbolic between/within separation) against matched random atom partitions.
    """
    L = len(net.dicts)
    T = len(TASKS_3)
    C = net.C_pool
    val_h = splits["val_b_fp"]["h_ln2_layers"]  # [L, T, N_imgs, 197, 768]
    _, _, N_imgs, S_tok, _ = val_h.shape
    N_ctx = N_imgs * S_tok

    mu = net.regions.get_centers()
    kappa_G = float(net.proj.kappa_G.item())
    A_layers, Anull_layers, z_layers = [], [], []
    for loc_l in range(L):
        zl, Al, Anl = net.route_layer(loc_l, mu=mu)
        A_layers.append(Al)       # [K, C]
        Anull_layers.append(Anl)
        z_layers.append(zl)

    # Measure held-out region energy by task & token firing frequency across val_b_fp
    reg_energy_tc = torch.zeros((T, C), dtype=torch.float64)
    reg_g_cnt_c = torch.zeros(C, dtype=torch.float64)
    reg_null_energy_t = torch.zeros(T, dtype=torch.float64)
    per_layer_q_c = torch.zeros((L, C), dtype=torch.float64)

    for loc_l in range(L):
        per_layer_q_c[loc_l] = (A_layers[loc_l] > 1e-4).sum(dim=0).cpu().double()

    for p0 in range(0, N_imgs, img_chunk):
        p1 = min(N_imgs, p0 + img_chunk)
        b_cur = p1 - p0
        for loc_l in range(L):
            hb = val_h[loc_l, :, p0:p1].reshape(T, b_cur * S_tok, 768).to(device)
            dl = net.dicts[loc_l]
            out = dl(hb)
            s = out["a"].float() * dl.c[:, None, :].float()  # [T, N, K]
            g_reg, g_hard, _ = net.regions.compute_region_gates(s.abs(), A_layers[loc_l])
            # Exact regional contribution energy sum_{tokens} ||Y_{t,l,c}||^2 or fast scalar norm proxy:
            # Exact region output norms on sampled chunk:
            d_l = out["d"].float()
            # Vectorized norm^2: ||s_c d||^2 via (s * A[:,c]) @ G @ ... or direct active mask loop
            act_c = torch.nonzero(A_layers[loc_l].sum(dim=0) > 1e-4, as_tuple=False).squeeze(-1)
            for c_i in act_c.tolist():
                sc = g_reg[:, :, c_i : c_i + 1] * (s * A_layers[loc_l][:, c_i].view(1, 1, -1))
                yc = torch.matmul(sc, d_l)
                reg_energy_tc[:, c_i] += (yc * yc).sum(dim=(1, 2)).cpu().double()
            y_null = torch.matmul(s * Anull_layers[loc_l].view(1, 1, -1), d_l)
            reg_null_energy_t += (y_null * y_null).sum(dim=(1, 2)).cpu().double()
            reg_g_cnt_c += g_hard.sum(dim=(0, 1)).cpu().double()
            del hb, out

    tot_reg_energy = reg_energy_tc.sum(dim=0)
    tot_all_energy = float(tot_reg_energy.sum().item() + reg_null_energy_t.sum().item())
    null_energy_frac = float(reg_null_energy_t.sum().item() / max(tot_all_energy, 1e-12))
    q_c_tot = per_layer_q_c.sum(dim=0)

    active_ids = [c for c in range(C) if float(tot_reg_energy[c]) > 1e-6 and float(q_c_tot[c]) >= 1.0]
    active_ids.sort(key=lambda c: -float(tot_reg_energy[c]))

    # Hyperbolic within-region spread (weighted distance of assigned features to region center mu_c)
    regions_table = []
    cum_e = 0.0
    n_50, n_80, n_90 = None, None, None
    reg_tot_sum = float(tot_reg_energy.sum().clamp_min(1e-12).item())

    for rank_i, cid in enumerate(active_ids, start=1):
        e_c = float(tot_reg_energy[cid].item())
        cum_e += e_c / reg_tot_sum
        if n_50 is None and cum_e >= 0.50:
            n_50 = rank_i
        if n_80 is None and cum_e >= 0.80:
            n_80 = rank_i
        if n_90 is None and cum_e >= 0.90:
            n_90 = rank_i

        t_shares = (reg_energy_tc[:, cid] / max(e_c, 1e-12)).tolist()
        n_act_t = sum(1 for sh in t_shares if sh >= 0.05)

        w_sum, wd_sum = 0.0, 0.0
        mu_c = mu[cid]
        for loc_l in range(L):
            w_l = A_layers[loc_l][:, cid]
            nz = w_l > 1e-4
            if nz.any():
                dists = (kappa_G * batched_multihead_lorentz_dist(z_layers[loc_l][nz], mu_c.unsqueeze(0).expand(int(nz.sum()), -1, -1).unsqueeze(1)).squeeze(-1)).cpu()
                wl_f = w_l[nz].cpu()
                wd_sum += float((dists * wl_f).sum().item())
                w_sum += float(wl_f.sum().item())

        regions_table.append({
            "rank": rank_i,
            "region_id": cid,
            "energy_share_of_regions": round(e_c / reg_tot_sum, 4),
            "total_q_c": int(q_c_tot[cid].item()),
            "mean_q_c_per_layer": round(float(q_c_tot[cid].item()) / float(L), 2),
            "layer_q_c": {f"B{DEFAULT_BLOCKS[net.layer_indices[l]]+1}": int(per_layer_q_c[l, cid].item()) for l in range(L)},
            "task_shares": {TASKS_3[t]: round(float(t_shares[t]), 4) for t in range(T)},
            "is_cross_task_shared": bool(n_act_t >= 2),
            "within_spread": round(wd_sum / max(w_sum, 1e-8), 4),
        })

    n_shared_regs = sum(1 for r in regions_table if r["is_cross_task_shared"])

    # Independence proofs on Top-M_eval active regions vs matched-size random atom subsets
    M_eval = min(top_m_eval, len(active_ids))
    eval_cids = active_ids[:M_eval]

    # Prebuild weighted routing masks for Top-M_eval & matched random control
    rng = np.random.default_rng(seed + 19)
    rand_A_by_l = []
    for loc_l in range(L):
        Al_m = A_layers[loc_l][:, eval_cids]  # [K, M_eval]
        R_m = torch.zeros_like(Al_m)
        for m_i in range(M_eval):
            perm = torch.from_numpy(rng.permutation(Al_m.shape[0])).to(device)
            R_m[:, m_i] = Al_m[perm, m_i]
        rand_A_by_l.append(R_m)

    def _eval_corr_and_write(use_random: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        norms = torch.zeros((M_eval, T, N_ctx), dtype=torch.float32)
        grams = [torch.zeros((768, 768), device=device, dtype=torch.float32) for _ in range(M_eval)]
        for p0 in range(0, N_imgs, img_chunk):
            p1 = min(N_imgs, p0 + img_chunk)
            b_cur = p1 - p0
            y_acc = torch.zeros((M_eval, T, b_cur * S_tok, 768), device=device, dtype=torch.float32)
            for loc_l in range(L):
                hb = val_h[loc_l, :, p0:p1].reshape(T, b_cur * S_tok, 768).to(device)
                dl = net.dicts[loc_l]
                out = dl(hb)
                s = out["a"].float() * dl.c[:, None, :].float()
                d_l = out["d"].float()
                A_sub = rand_A_by_l[loc_l] if use_random else A_layers[loc_l][:, eval_cids]
                if not use_random:
                    g_all, _, _ = net.regions.compute_region_gates(s.abs(), A_layers[loc_l])
                    g_sub = g_all[:, :, eval_cids]
                else:
                    g_sub = torch.ones((T, b_cur * S_tok, M_eval), device=device, dtype=torch.float32)
                for m_i in range(M_eval):
                    w_k = A_sub[:, m_i]
                    nz = w_k > 1e-4
                    if nz.any():
                        sc = g_sub[:, :, m_i : m_i + 1] * (s[:, :, nz] * w_k[nz].view(1, 1, -1))
                        y_acc[m_i].add_(torch.matmul(sc, d_l[nz]))
                        if p0 == 0:
                            rms_w = torch.sqrt((sc * sc).mean(dim=(0, 1)).clamp_min(1e-12)).unsqueeze(-1)
                            W_ml = rms_w * d_l[nz]
                            grams[m_i].add_(W_ml.T @ W_ml)
                del hb, out
            norms[:, :, p0 * S_tok : p1 * S_tok] = y_acc.norm(dim=-1).cpu()
            del y_acc

        Xp = norms.reshape(M_eval, T * N_ctx)
        Xp = (Xp - Xp.mean(1, keepdim=True)) / Xp.norm(dim=1, keepdim=True).clamp_min(1e-8)
        corr_pool = (Xp @ Xp.T).numpy()

        Xt = (norms - norms.mean(dim=2, keepdim=True)).reshape(M_eval, T * N_ctx)
        Xt = Xt / Xt.norm(dim=1, keepdim=True).clamp_min(1e-8)
        corr_tc = (Xt @ Xt.T).numpy()

        fG = torch.stack([g.reshape(-1) for g in grams], dim=0)
        fG = fG / fG.norm(dim=1, keepdim=True).clamp_min(1e-12)
        w_cos = (fG @ fG.T).clamp(0.0, 1.0).cpu().numpy()
        return corr_pool, corr_tc, w_cos

    corr_pool, corr_tc, w_cos = _eval_corr_and_write(use_random=False)
    _, corr_tc_null, w_cos_null = _eval_corr_and_write(use_random=True)

    # Between-region hyperbolic centroid distance vs within spread
    within_med = float(np.median([r["within_spread"] for r in regions_table[:M_eval]])) if M_eval > 0 else 0.0
    if M_eval >= 2:
        mu_sub = mu[torch.tensor(eval_cids, dtype=torch.long, device=device)]
        dists_c = []
        for i in range(M_eval):
            d_i = kappa_G * batched_multihead_lorentz_dist(mu_sub[i : i + 1], mu_sub.unsqueeze(0)).squeeze(0)
            dists_c.append(d_i.cpu().numpy())
        cd_mat = np.stack(dists_c, axis=0)
        between_med = float(np.median(cd_mat[np.triu_indices(M_eval, k=1)]))
    else:
        between_med = 0.0

    return {
        "C_pool": C,
        "C_active": len(active_ids),
        "n_cross_task_shared_regions": n_shared_regs,
        "null_energy_fraction": round(null_energy_frac, 4),
        "q_c_total_quantiles": {
            "min": int(min(r["total_q_c"] for r in regions_table)) if regions_table else 0,
            "median": round(float(np.median([r["total_q_c"] for r in regions_table])), 1) if regions_table else 0.0,
            "p90": round(float(np.percentile([r["total_q_c"] for r in regions_table], 90)), 1) if regions_table else 0.0,
            "max": int(max(r["total_q_c"] for r in regions_table)) if regions_table else 0,
        },
        "coverage_milestones": {"N_50": n_50, "N_80": n_80, "N_90": n_90},
        "top_regions": regions_table[:40],
        "independence_proofs": {
            "m_eval": M_eval,
            "pooled_corr_stats": _offdiag_stats(corr_pool),
            "task_centered_corr_stats": _offdiag_stats(corr_tc),
            "random_null_task_centered_corr_stats": _offdiag_stats(corr_tc_null),
            "task_centered_corr_matrix": np.round(corr_tc, 4).tolist(),
            "write_subspace_cos_stats": _offdiag_stats(w_cos),
            "random_null_write_subspace_cos_stats": _offdiag_stats(w_cos_null),
            "within_spread_median": round(within_med, 4),
            "between_centroid_median": round(between_med, 4),
            "between_over_within_ratio": round(between_med / max(within_med, 1e-6), 3),
        },
        "active_region_ids_sorted": active_ids,
    }


@torch.no_grad()
def run_audit3_regional_flow_and_ablations(
    net: RegionalHyperbolicRWNetwork,
    splits: dict,
    wrapper: FrozenCLIPMLPWrapper,
    blk_params: List[dict],
    probe: dict,
    experts: Dict[str, object],
    clip_pack: dict,
    active_ids: Sequence[int],
    device: torch.device,
    top_k_abl: int = 12,
    seed: int = 42,
) -> dict:
    """Audit 3: Region-to-Region B_l real vs shuffled FVU + pi_birth newborn fraction + Real CLIP Dev region ablations."""
    L = len(net.dicts)
    T = len(TASKS_3)
    bases = _precompute_transport_bases(blk_params, net)
    mu = net.regions.get_centers()
    A_layers = [net.route_layer(loc_l, mu=mu)[1] for loc_l in range(L)]

    sel_idx = splits["audit3_sel_idx"][:96]
    N_sel = int(sel_idx.numel())
    gen = torch.Generator(device="cpu").manual_seed(seed + 303)

    num_real = torch.zeros(L - 1, dtype=torch.float64)
    num_shuf = torch.zeros(L - 1, dtype=torch.float64)
    den_act = torch.zeros(L - 1, dtype=torch.float64)

    B_list, birth_list = [], []
    for loc_l in range(L - 1):
        B_l, pi_b, _ = net.flow.compute_attention(net.regions.mu_tan, loc_l, net.layer_indices[loc_l], net.layer_indices[loc_l + 1])
        B_list.append(B_l)
        birth_list.append(pi_b)

    for p0 in range(0, N_sel, 24):
        p1 = min(N_sel, p0 + 24)
        b_cur = p1 - p0
        n_tok = b_cur * 197
        hb4_b = probe["hb4"][:, sel_idx[p0:p1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        for loc_l in range(L - 1):
            if not net.is_adjacent_transition(loc_l):
                continue
            gs = net.layer_indices[loc_l]
            dl_s, dl_d = net.dicts[loc_l], net.dicts[loc_l + 1]
            out_real_s = dl_s(traj["h_ln2"][gs].reshape(T, n_tok, 768))
            out_real_d = dl_d(traj["h_ln2"][gs + 1].reshape(T, n_tok, 768))
            out_cf_d = dl_d(traj["h_cf_next"][gs].reshape(T, n_tok, 768))
            a_real_d, a_cf_d, pre_cf = out_real_d["a"], out_cf_d["a"], out_cf_d["u"]
            da_true = a_real_d - a_cf_d

            s_src = (out_real_s["a"].float() * dl_s.c[:, None, :].float()).reshape(T * n_tok, net.K).to(torch.bfloat16)
            s_ln1 = s_src.float().view(T * b_cur, 197, net.K) / traj["std_ln1"][gs].reshape(T * b_cur, 197, 1)
            inv2 = (traj["std_ln2"][gs].reshape(T * n_tok, 1) * dl_d.h_rms.clamp_min(1e-6)).reciprocal()
            aw_3d = traj["attn_w"][gs].reshape(T * b_cur, 12, 197, 197)

            M_eff = torch.matmul(A_layers[loc_l + 1], B_list[loc_l])
            dpre_hat = FactoredRegionalTransportFn.apply(
                M_eff, A_layers[loc_l], s_src, s_ln1, aw_3d, inv2,
                bases[loc_l]["e_hat_dst"], bases[loc_l]["d_src"], bases[loc_l]["d_attn_h"],
            ).view(T, n_tok, -1)
            u_hat = pre_cf + dpre_hat
            da_hat = native_gelu(u_hat) * (u_hat > dl_d.theta.view(1, 1, -1)).float() - a_cf_d

            act_src_idx = torch.nonzero(A_layers[loc_l].sum(dim=0) > 1e-2, as_tuple=False).squeeze(-1)
            perm_c = torch.arange(B_list[loc_l].shape[1], device=device)
            if act_src_idx.numel() > 1:
                perm_c[act_src_idx] = act_src_idx[torch.randperm(int(act_src_idx.numel()), generator=gen).to(device)]
            dpre_sh = FactoredRegionalTransportFn.apply(
                torch.matmul(A_layers[loc_l + 1], B_list[loc_l][:, perm_c]), A_layers[loc_l], s_src, s_ln1, aw_3d, inv2,
                bases[loc_l]["e_hat_dst"], bases[loc_l]["d_src"], bases[loc_l]["d_attn_h"],
            ).view(T, n_tok, -1)
            u_sh = pre_cf + dpre_sh
            da_sh = native_gelu(u_sh) * (u_sh > dl_d.theta.view(1, 1, -1)).float() - a_cf_d

            num_real[loc_l] += float(((da_true - da_hat) ** 2).sum().item())
            num_shuf[loc_l] += float(((da_true - da_sh) ** 2).sum().item())
            den_act[loc_l] += float((da_true ** 2).sum().item())
        del hb4_b, traj

    per_trans = []
    for loc_l in range(L - 1):
        gs, gd = net.layer_indices[loc_l], net.layer_indices[loc_l + 1]
        act_src = A_layers[loc_l].sum(dim=0) > 1e-2
        act_dst = A_layers[loc_l + 1].sum(dim=0) > 1e-2
        B_sub = B_list[loc_l][act_dst][:, act_src]
        pb_sub = birth_list[loc_l][act_dst]
        fr = float((num_real[loc_l] / den_act[loc_l].clamp_min(1e-12)).item())
        fs = float((num_shuf[loc_l] / den_act[loc_l].clamp_min(1e-12)).item())
        per_trans.append({
            "transition": f"B{DEFAULT_BLOCKS[gs]+1}->B{DEFAULT_BLOCKS[gd]+1}",
            "tau": round(float(net.flow.get_tau(loc_l).item()), 4),
            "fvu_act": round(fr, 6),
            "fvu_act_shuffled_B": round(fs, 6),
            "shuffle_B_deg": round(fs - fr, 6),
            "mean_reg_in_deg": round(float((B_sub > 1e-3).sum(dim=1).float().mean().item()), 2) if B_sub.numel() > 0 else 0.0,
            "splitting_out_gt1_frac": round(float(((B_sub > 1e-3).sum(dim=0) > 1).float().mean().item()), 4) if B_sub.numel() > 0 else 0.0,
            "merging_in_gt1_frac": round(float(((B_sub > 1e-3).sum(dim=1) > 1).float().mean().item()), 4) if B_sub.numel() > 0 else 0.0,
            "pi_birth_mean": round(float(pb_sub.mean().item()), 4) if pb_sub.numel() > 0 else 0.0,
            "newborn_regions_gt03_frac": round(float((pb_sub > 0.30).float().mean().item()), 4) if pb_sub.numel() > 0 else 0.0,
        })

    overall_real = float((num_real.sum() / den_act.sum().clamp_min(1e-12)).item())
    overall_shuf = float((num_shuf.sum() / den_act.sum().clamp_min(1e-12)).item())

    # Selective Real CLIP Dev Region Ablations (Top-K active learned regions)
    k_abl = min(top_k_abl, len(active_ids))
    abl_cids = list(active_ids[:k_abl])
    eval_fn = clip_pack["eval_fn"]
    acc_base = clip_pack["acc_base"]
    logits_base = clip_pack["logits_base"]
    log_p_base = [F.log_softmax(lg, dim=-1) for lg in logits_base]
    p_base = [lpb.exp() for lpb in log_p_base]

    abl_rows, shift_vecs = [], []
    for cid in abl_cids:
        acc_abl, logits_abl = eval_fn("regional", ablated_reg_id=cid)
        kl_t, dacc_t, parts = {}, {}, []
        for t_idx, task in enumerate(TASKS_3):
            log_q = F.log_softmax(logits_abl[t_idx], dim=-1)
            kl_t[task] = round(float((p_base[t_idx] * (log_p_base[t_idx] - log_q)).sum(dim=-1).mean().item()), 5)
            dacc_t[task] = round(acc_abl[task] - acc_base[task], 3)
            dl_t = (logits_abl[t_idx] - logits_base[t_idx]).reshape(-1)
            parts.append(dl_t / math.sqrt(float(dl_t.numel())))
        shift_vecs.append(torch.cat(parts, dim=0))
        abl_rows.append({
            "region_id": cid,
            "delta_acc_pp": {**dacc_t, "macro": round(acc_abl["macro"] - acc_base["macro"], 3)},
            "kl_div": {**kl_t, "mean": round(sum(kl_t.values()) / float(len(TASKS_3)), 5)},
        })

    S_mat = torch.stack(shift_vecs, dim=0)
    S_norm = S_mat / S_mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logit_cos_mat = (S_norm @ S_norm.T).numpy()

    return {
        "overall_fvu_act": round(overall_real, 6),
        "overall_fvu_act_shuffled_B": round(overall_shuf, 6),
        "shuffle_B_degradation_act": round(overall_shuf - overall_real, 6),
        "per_transition": per_trans,
        "ablated_regions": abl_rows,
        "logit_shift_cos_matrix": np.round(logit_cos_mat, 4).tolist(),
        "logit_shift_cos_stats": _offdiag_stats(logit_cos_mat),
    }


def make_figure(out_png: str, reg_res: dict, audit3: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=300)
    fig.subplots_adjust(hspace=0.35, wspace=0.26, top=0.90, bottom=0.07, left=0.06, right=0.97)

    # Panel A: Top-20 Learned Open-Set Regions (Variable q_c + Cross-Task Energy Shares)
    ax1 = axes[0, 0]
    top_r = reg_res["top_regions"][:20]
    y_p = np.arange(len(top_r))
    e_dtd = np.array([r["energy_share_of_regions"] * r["task_shares"]["DTD"] * 100.0 for r in top_r])
    e_car = np.array([r["energy_share_of_regions"] * r["task_shares"]["Cars"] * 100.0 for r in top_r])
    e_mni = np.array([r["energy_share_of_regions"] * r["task_shares"]["MNIST"] * 100.0 for r in top_r])
    ax1.barh(y_p, e_dtd, color="#1b9e77", label="DTD")
    ax1.barh(y_p, e_car, left=e_dtd, color="#d95f02", label="Cars")
    ax1.barh(y_p, e_mni, left=e_dtd + e_car, color="#7570b3", label="MNIST")
    ax1.set_yticks(y_p)
    ax1.set_yticklabels([f"R{r['region_id']} (q={r['total_q_c']})" for r in top_r], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of Regional Delta Energy (%)")
    ax1.set_title(
        f"A. Learned Open-Set Regions: Variable q_c & Cross-Task Sharing\n"
        f"C_active={reg_res['C_active']}/{reg_res['C_pool']} | Shared={reg_res['n_cross_task_shared_regions']} | "
        f"N50={reg_res['coverage_milestones']['N_50']} N80={reg_res['coverage_milestones']['N_80']}"
    )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Region-to-Region Cross-Layer Flow B_l (7 transitions)
    ax2 = axes[0, 1]
    pts = audit3["per_transition"]
    xt = np.arange(len(pts))
    f_r = [p["fvu_act"] for p in pts]
    f_s = [p["fvu_act_shuffled_B"] for p in pts]
    pb = [p["pi_birth_mean"] for p in pts]
    ax2.plot(xt, f_r, marker="o", linewidth=2.2, color="#2b5c8f", label="Real Region Flow B_l FVU")
    ax2.plot(xt, f_s, marker="s", linewidth=2.0, linestyle="--", color="#d73027", label="Shuffled B_l FVU")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([p["transition"] for p in pts], rotation=20)
    ax2.set_ylabel("Next-Layer Counterfactual FVU")
    ax2_r = ax2.twinx()
    ax2_r.bar(xt, pb, width=0.35, alpha=0.25, color="#e66101", label="Mean pi_birth (Newborn)")
    ax2_r.set_ylabel("Mean Birth Slot Mass (pi_birth)", color="#e66101")
    ax2.set_title(
        f"B. Region-to-Region Cross-Layer Causal Flow (7 Transitions)\n"
        f"Overall Real={audit3['overall_fvu_act']:.3f} vs Shuf={audit3['overall_fvu_act_shuffled_B']:.3f} "
        f"(Deg={audit3['shuffle_B_degradation_act']:+.4f})"
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Top-24 Learned Regions Held-Out Independence Matrix
    ax3 = axes[1, 0]
    ip = reg_res["independence_proofs"]
    cmat = np.abs(np.array(ip["task_centered_corr_matrix"]))
    np.fill_diagonal(cmat, np.nan)
    im = ax3.imshow(cmat, cmap="YlOrRd", vmin=0.0, vmax=0.75, aspect="auto")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04).set_label("|Task-Centered Pearson r|")
    tc_s, rn_s = ip["task_centered_corr_stats"], ip["random_null_task_centered_corr_stats"]
    ws_s, wn_s = ip["write_subspace_cos_stats"], ip["random_null_write_subspace_cos_stats"]
    ax3.set_title(
        f"C. Top-{cmat.shape[0]} Learned Regions Independence (val_b_fp)\n"
        f"|r| med={tc_s['median_abs']:.3f} (<0.25:{100*tc_s['frac_lt_025']:.1f}%, Null={rn_s['median_abs']:.3f}) | "
        f"Write cos={ws_s['median_abs']:.3f} (Null={wn_s['median_abs']:.3f}) | Sep={ip['between_over_within_ratio']:.2f}x"
    )
    ax3.set_xlabel("Learned Region Rank")
    ax3.set_ylabel("Learned Region Rank")

    # Panel D: Top-12 Learned Regions Real CLIP Dev Selective Ablations
    ax4 = axes[1, 1]
    arows = audit3["ablated_regions"]
    ya = np.arange(len(arows))
    h = 0.25
    ax4.barh(ya - h, [r["kl_div"]["DTD"] for r in arows], height=h, color="#1b9e77", label="DTD KL")
    ax4.barh(ya, [r["kl_div"]["Cars"] for r in arows], height=h, color="#d95f02", label="Cars KL")
    ax4.barh(ya + h, [r["kl_div"]["MNIST"] for r in arows], height=h, color="#7570b3", label="MNIST KL")
    ax4.set_yticks(ya)
    ax4.set_yticklabels([f"R{r['region_id']} ({r['delta_acc_pp']['macro']:+.2f}pp)" for r in arows], fontsize=8.2)
    ax4.invert_yaxis()
    ax4.set_xlabel("Real CLIP Dev KL(Base || Region Ablated)")
    lcos = audit3["logit_shift_cos_stats"]
    ax4.set_title(
        f"D. Real CLIP Dev Selective Region Ablations (6,189 Imgs)\n"
        f"12x12 Causal Logit-Shift |cos| med={lcos['median_abs']:.3f}, <0.25={100*lcos['frac_lt_025']:.1f}%"
    )
    ax4.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax4.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "MHRON 7.0 Complete 8-Layer (B5–B12) Hyperbolic Regional RW Network & Causal Audit",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_state = disable_tf32()

    net, dicts_anchor, ckpt = load_regional_ckpt(args.ckpt, device)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    experts = load_phase0_experts(device=device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device=device)
    blk_params = extract_frozen_block_linear_params(wrapper)
    splits = build_disjoint_fp_splits(
        wrapper, probe, experts, device=device, n_per_task=64, batch_imgs=24, seed=args.seed, layer_indices=net.layer_indices
    )

    audit1, clip_pack = run_audit1_and_clip_eval(net, wrapper, heads, probe, experts, enc.val_preprocess, device=device)
    reg_res = analyze_learned_regions_and_independence(net, splits, device=device, top_m_eval=24, seed=args.seed)
    audit2_geom = run_audit2_geometry(net, dicts_anchor, splits, device=device, n_per_layer=96, seed=args.seed)
    pack_a = audit2_geom.pop("_pack_a")
    a_b_cpu = audit2_geom.pop("_a_b_cpu")
    audit3 = run_audit3_regional_flow_and_ablations(
        net, splits, wrapper, blk_params, probe, experts, clip_pack,
        reg_res["active_region_ids_sorted"], device=device, top_k_abl=12, seed=args.seed,
    )

    # Free dev_pack before Audit 4
    del clip_pack
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    audit4 = run_audit4_cross_recon_heldout(net.dicts, pack_a, a_b_cpu, device, seed=args.seed)
    audit2_clean = audit2_geom

    out_png = os.path.join(args.out_dir, "mhron70_8layer_regions_overview.png")
    make_figure(out_png, reg_res, audit3)

    report = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "git_commit": get_git_commit(),
        "tf32_state": tf32_state,
        "layers": [f"B{DEFAULT_BLOCKS[x]+1}" for x in net.layer_indices],
        "audit1_rw_and_real_clip": audit1,
        "learned_regions_and_independence": {k: v for k, v in reg_res.items() if k != "active_region_ids_sorted"},
        "audit2_feature_geometry": audit2_clean,
        "audit3_regional_flow_and_ablations": audit3,
        "audit4_cross_recon": audit4,
        "out_png": out_png,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(args.out_dir, "audit_mhron70_regional.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ip = reg_res["independence_proofs"]
    print(
        f"[Audit 7.0 DONE] consec_delta={audit1['consecutive_delta_macro_pp']:+.3f}pp | "
        f"max_FVU={audit1['max_fvu_all']:.5f} mean_FVU={audit1['mean_fvu_all']:.5f} | "
        f"C_active={reg_res['C_active']}/{reg_res['C_pool']} (N50={reg_res['coverage_milestones']['N_50']}, N80={reg_res['coverage_milestones']['N_80']}, N90={reg_res['coverage_milestones']['N_90']}) | "
        f"sep={ip['between_over_within_ratio']:.2f}x tc_r={ip['task_centered_corr_stats']['median_abs']} w_cos={ip['write_subspace_cos_stats']['median_abs']} | "
        f"flow_shuf_deg={audit3['shuffle_B_degradation_act']:+.4f} logit_cos={audit3['logit_shift_cos_stats']['median_abs']} | "
        f"audit4_r2_gain={audit4['r2_gain']:+.5f} | t={report['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
