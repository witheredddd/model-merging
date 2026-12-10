"""
MHRON 7.0 Complete 8-Layer Audit & Verification Script (Per-Layer Capability-Centric Hyperbolic Crosscoder).

Evaluates checkpoints saved by train_mhron70_capability.py:
  - Audit 1: Held-out capability reconstruction FVU & Real CLIP Dev 6,189-image consecutive 8-layer replacement.
  - Audit 2: Per-layer & total active capability instances (C_active_per_layer, C_active_total/512), N50/N80/N90,
             variable q_eff, cross-task sharing & signed conflicts, Held-out Independence Proofs on val_b_fp,
             and Single-H^32 geometry validation (Spearman, AUROC, cross-view stability).
  - Audit 3: Cross-layer B_l real vs active-only-shuffled FVU across 7 transitions (NO s_birth),
             post-hoc newborn identification, cross-layer capability family extraction from {B_l},
             and Real CLIP Dev Selective Ablations on Top-12 highest-energy capability families.
  - Audit 4: Strict held-out kNN R^2 generalization gain in H^32 vs random baseline.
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
    load_phase0_experts,
    run_expert_trajectories,
)
from rw_set_lorentz import native_gelu  # noqa: E402
from capability_lorentz_net import CapabilityHyperbolicCrosscoder, single_lorentz_dist  # noqa: E402
from train_mhron70_capability import (  # noqa: E402
    _build_capability_dual_view_matrices,
    _extract_cap_transport_params,
    evaluate_capability_heldout,
)


def load_capability_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    layer_indices = list(ckpt["layer_indices"])
    c_per_layer = int(ckpt["c_per_layer"])
    q_max_per_layer = ckpt.get("q_max_per_layer", None)
    q_max = int(ckpt.get("q_max", 32))
    geom_dim = int(ckpt.get("geom_dim", 32))
    beta_pop = float(ckpt.get("beta_pop", 0.35))
    net = CapabilityHyperbolicCrosscoder(
        layer_indices=layer_indices, c_per_layer=c_per_layer, q_max_per_layer=q_max_per_layer,
        q_max=q_max, n_tasks=len(TASKS_3), geom_dim=geom_dim, beta_pop=beta_pop,
    ).to(device)
    net.banks.load_state_dict(ckpt["banks_state_dict"])
    net.proj.load_state_dict(ckpt["proj_state_dict"])
    net.flow.load_state_dict(ckpt["flow_state_dict"])
    net.eval()
    return net, ckpt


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


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def _binary_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """AUROC where smaller distance is positive (negate distance as score)."""
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.5
    s_pos = -pos_scores[:, None]
    s_neg = -neg_scores[None, :]
    wins = (s_pos > s_neg).astype(np.float64) + 0.5 * (s_pos == s_neg).astype(np.float64)
    return float(wins.mean())


@torch.no_grad()
def run_audit1_and_clip_eval(
    net: CapabilityHyperbolicCrosscoder,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    probe: dict,
    experts: Dict[str, object],
    val_preprocess,
    device: torch.device,
    bs: int = 64,
) -> Tuple[dict, dict]:
    """Audit 1: Held-out capability FVU + Real CLIP Dev 6,189-image native vs 8-layer capability replacement."""
    val_res = evaluate_capability_heldout(net, wrapper, probe, experts, device, eval_bs=32)
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}

    def _eval_clip(mode: str, ablated_members: Optional[Sequence[Tuple[int, int]]] = None) -> Tuple[Dict[str, float], List[torch.Tensor]]:
        accs = {}
        logits_by_task = []
        cap_masks = [torch.ones(net.c_per_layer, device=device, dtype=torch.float32) for _ in range(net.num_layers)]
        if ablated_members is not None:
            for loc_l, cid in ablated_members:
                cap_masks[loc_l][cid] = 0.0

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
                        if mode == "capability" and l in glob_to_loc:
                            loc_l = glob_to_loc[l]
                            y_base = blk.ls_2(mlp(h_l))
                            B_now = h_l.shape[1]
                            ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                dF_hat = net.banks[loc_l].forward_layer_single_task(
                                    t_idx, ht, cap_mask=cap_masks[loc_l]
                                )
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
    acc_cap, logits_cap_base = _eval_clip("capability")

    audit1 = {
        **val_res,
        "real_clip_dev_n_per_task": dev_pack["n_per_task"],
        "native_acc_pp": {k: round(v, 3) for k, v in acc_native.items()},
        "capability_consecutive_acc_pp": {k: round(v, 3) for k, v in acc_cap.items()},
        "consecutive_delta_macro_pp": round(acc_cap["macro"] - acc_native["macro"], 4),
    }
    return audit1, {"dev_pack": dev_pack, "eval_fn": _eval_clip, "acc_base": acc_cap, "logits_base": logits_cap_base}


@torch.no_grad()
def analyze_learned_capabilities_and_independence(
    net: CapabilityHyperbolicCrosscoder,
    splits: dict,
    device: torch.device,
    top_m_eval: int = 24,
    img_chunk: int = 24,
    seed: int = 42,
) -> dict:
    """
    Inventory all N_cap = L * C_l capability instances + Held-out Independence Proofs on val_b_fp
    vs matched random RW component subsets.
    """
    L = net.num_layers
    T = len(TASKS_3)
    C, q = net.c_per_layer, net.q_max
    val_h = splits["val_b_fp"]["h_ln2_layers"]  # [L, T, N_imgs, 197, 768]
    _, _, N_imgs, S_tok, _ = val_h.shape
    N_ctx = N_imgs * S_tok

    cap_energy_tlc = torch.zeros((T, L, C), dtype=torch.float64)
    cap_g_cnt_lc = torch.zeros((L, C), dtype=torch.float64)
    D_hats = [b.unit_write_vectors() for b in net.banks]

    for p0 in range(0, N_imgs, img_chunk):
        p1 = min(N_imgs, p0 + img_chunk)
        b_cur = p1 - p0
        for loc_l in range(L):
            hb = val_h[loc_l, :, p0:p1].reshape(T, b_cur * S_tok, 768).to(device)
            out = net.banks[loc_l].forward_layer(hb)
            w_cap = out["g_cap"].unsqueeze(-1) * out["ca"]  # [T, N, C, q]
            for c0 in range(0, C, 32):
                c1 = min(C, c0 + 32)
                yc = torch.einsum("tncq,cqd->tncd", w_cap[:, :, c0:c1], D_hats[loc_l][c0:c1])
                cap_energy_tlc[:, loc_l, c0:c1] += (yc * yc).sum(dim=(1, 3)).cpu().double()
            cap_g_cnt_lc[loc_l] += out["g_hard"].sum(dim=(0, 1)).cpu().double()
            del hb, out

    tot_cap_energy_lc = cap_energy_tlc.sum(dim=0)  # [L, C]
    cap_tot_sum = float(tot_cap_energy_lc.sum().clamp_min(1e-12).item())

    active_instances: List[Tuple[int, int]] = []
    for loc_l in range(L):
        s_abs = net.banks[loc_l].s.detach().abs().cpu()  # [T, C, q]
        s_norm = s_abs.pow(2).sum(dim=-1).sqrt()  # [T, C]
        for cid in range(C):
            if float(tot_cap_energy_lc[loc_l, cid]) > 1e-6 and float(s_norm[:, cid].max()) > 1e-3:
                active_instances.append((loc_l, cid))

    active_instances.sort(key=lambda lc: -float(tot_cap_energy_lc[lc[0], lc[1]]))

    caps_table = []
    cum_e = 0.0
    n_50, n_80, n_90 = None, None, None
    opp_conflicts = 0
    c_act_per_layer = [0 for _ in range(L)]

    for rank_i, (loc_l, cid) in enumerate(active_instances, start=1):
        c_act_per_layer[loc_l] += 1
        e_c = float(tot_cap_energy_lc[loc_l, cid].item())
        cum_e += e_c / cap_tot_sum
        if n_50 is None and cum_e >= 0.50:
            n_50 = rank_i
        if n_80 is None and cum_e >= 0.80:
            n_80 = rank_i
        if n_90 is None and cum_e >= 0.90:
            n_90 = rank_i

        t_shares = (cap_energy_tlc[:, loc_l, cid] / max(e_c, 1e-12)).tolist()
        n_act_t = sum(1 for sh in t_shares if sh >= 0.05)

        sl = net.banks[loc_l].s.detach().cpu()[:, cid, :]  # [T, q]
        q_eff_i = int((sl.abs() > 1e-3).any(dim=0).sum().item())
        has_opp = False
        if n_act_t >= 2:
            for ta in range(T):
                for tb in range(ta + 1, T):
                    if t_shares[ta] >= 0.05 and t_shares[tb] >= 0.05:
                        dot_ab = float((sl[ta] * sl[tb]).sum().item())
                        if dot_ab < -1e-4 * float(sl[ta].norm() * sl[tb].norm()):
                            has_opp = True
        if has_opp:
            opp_conflicts += 1

        glob_l = net.layer_indices[loc_l]
        caps_table.append({
            "rank": rank_i,
            "loc_l": loc_l,
            "block": f"B{DEFAULT_BLOCKS[glob_l]+1}",
            "cap_id": cid,
            "global_id": loc_l * C + cid,
            "energy_val": e_c,
            "energy_share": round(e_c / cap_tot_sum, 5),
            "q_eff": q_eff_i,
            "fire_rate": round(float(cap_g_cnt_lc[loc_l, cid].item()) / float(max(1, T * N_ctx)), 4),
            "task_shares": {TASKS_3[t]: round(float(t_shares[t]), 4) for t in range(T)},
            "n_active_tasks": n_act_t,
            "is_cross_task_shared": bool(n_act_t >= 2),
            "has_opposite_polarity_conflict": has_opp,
        })

    n_shared_3 = sum(1 for r in caps_table if r["n_active_tasks"] == 3)
    n_shared_2 = sum(1 for r in caps_table if r["n_active_tasks"] == 2)
    n_spec_1 = sum(1 for r in caps_table if r["n_active_tasks"] == 1)

    # Held-out Independence Proofs on Top-M_eval active capability instances vs matched random component subsets
    M_eval = min(top_m_eval, len(active_instances))
    eval_pairs = active_instances[:M_eval]

    rng = np.random.default_rng(seed + 19)
    rand_comp_idx = [
        torch.from_numpy(rng.choice(C * net.banks[eval_pairs[m_i][0]].q_max, size=net.banks[eval_pairs[m_i][0]].q_max, replace=False)).to(device)
        for m_i in range(M_eval)
    ]

    def _eval_corr_and_write(use_random: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        norms = torch.zeros((M_eval, T, N_ctx), dtype=torch.float32)
        grams = [torch.zeros((768, 768), device=device, dtype=torch.float32) for _ in range(M_eval)]
        by_layer: Dict[int, List[int]] = {}
        for m_i, (loc_l, _) in enumerate(eval_pairs):
            by_layer.setdefault(loc_l, []).append(m_i)

        for p0 in range(0, N_imgs, img_chunk):
            p1 = min(N_imgs, p0 + img_chunk)
            b_cur = p1 - p0
            for loc_l, m_list in by_layer.items():
                q_l = net.banks[loc_l].q_max
                hb = val_h[loc_l, :, p0:p1].reshape(T, b_cur * S_tok, 768).to(device)
                out = net.banks[loc_l].forward_layer(hb)
                w_all = out["g_cap"].unsqueeze(-1) * out["ca"]  # [T, N, C, q_l]
                D_l = D_hats[loc_l]
                if not use_random:
                    for m_i in m_list:
                        _, cid = eval_pairs[m_i]
                        wm = w_all[:, :, cid, :]  # [T, N, q_l]
                        ym = torch.matmul(wm, D_l[cid])  # [T, N, 768]
                        norms[m_i, :, p0 * S_tok : p1 * S_tok] = ym.norm(dim=-1).cpu()
                        if p0 == 0:
                            rms_w = torch.sqrt((wm * wm).mean(dim=(0, 1)).clamp_min(1e-12)).unsqueeze(-1)
                            W_ml = rms_w * D_l[cid]
                            grams[m_i].add_(W_ml.T @ W_ml)
                else:
                    w_flat = w_all.reshape(T, b_cur * S_tok, C * q_l)
                    D_flat = D_l.reshape(C * q_l, 768)
                    for m_i in m_list:
                        r_idx = rand_comp_idx[m_i]
                        wm = w_flat[:, :, r_idx]
                        ym = torch.matmul(wm, D_flat[r_idx])
                        norms[m_i, :, p0 * S_tok : p1 * S_tok] = ym.norm(dim=-1).cpu()
                        if p0 == 0:
                            rms_w = torch.sqrt((wm * wm).mean(dim=(0, 1)).clamp_min(1e-12)).unsqueeze(-1)
                            W_ml = rms_w * D_flat[r_idx]
                            grams[m_i].add_(W_ml.T @ W_ml)
                del hb, out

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

    return {
        "c_per_layer": C,
        "q_max_per_layer": list(net.q_max_per_layer),
        "N_cap": net.N_cap,
        "C_active_total": len(active_instances),
        "C_active_per_layer": c_act_per_layer,
        "n_shared_3_of_3": n_shared_3,
        "n_shared_2_of_3": n_shared_2,
        "n_specialized_1_of_3": n_spec_1,
        "n_cross_task_shared_capabilities": n_shared_3 + n_shared_2,
        "n_opposite_polarity_conflict_capabilities": opp_conflicts,
        "q_eff_quantiles": {
            "min": int(min(r["q_eff"] for r in caps_table)) if caps_table else 0,
            "median": round(float(np.median([r["q_eff"] for r in caps_table])), 1) if caps_table else 0.0,
            "p90": round(float(np.percentile([r["q_eff"] for r in caps_table], 90)), 1) if caps_table else 0.0,
            "max": int(max(r["q_eff"] for r in caps_table)) if caps_table else 0,
        },
        "coverage_milestones": {"N_50": n_50, "N_80": n_80, "N_90": n_90},
        "top_capabilities": caps_table[:40],
        "all_active_records": caps_table,
        "cap_energy_tlc": cap_energy_tlc,
        "independence_proofs": {
            "m_eval": M_eval,
            "pooled_corr_stats": _offdiag_stats(corr_pool),
            "task_centered_corr_stats": _offdiag_stats(corr_tc),
            "random_null_task_centered_corr_stats": _offdiag_stats(corr_tc_null),
            "task_centered_corr_matrix": np.round(corr_tc, 4).tolist(),
            "write_subspace_cos_stats": _offdiag_stats(w_cos),
            "random_null_write_subspace_cos_stats": _offdiag_stats(w_cos_null),
        },
        "active_instances_sorted": active_instances,
    }


@torch.no_grad()
def run_audit2_single_hyperbolic_geometry(
    net: CapabilityHyperbolicCrosscoder,
    splits: dict,
    active_instances: Sequence[Tuple[int, int]],
    device: torch.device,
) -> dict:
    """Audit 2: ONE single H^32 Spearman & AUROC on held-out val_b_fp + Cross-View consistency (exact 768D output S_func)."""
    val_gpu = {"h_ln2_layers": splits["val_b_fp"]["h_ln2_layers"].to(device)}
    d_val_A, _, diag_val, _ = _build_capability_dual_view_matrices(net, val_gpu, val_gpu, device)
    z_all, _ = net.encode_all_capabilities()
    d_H = float(net.proj.kappa_G.item()) * single_lorentz_dist(z_all, z_all)

    gids = [loc_l * net.c_per_layer + cid for loc_l, cid in active_instances if float(diag_val[loc_l * net.c_per_layer + cid]) > 1e-8]
    idx = torch.tensor(gids, dtype=torch.long, device=device)
    Na = int(idx.numel())
    iu = torch.triu_indices(Na, Na, offset=1, device=device)
    dH_pairs = d_H[idx][:, idx][iu[0], iu[1]].cpu().numpy() if Na >= 2 else np.array([])
    df_pairs = d_val_A[idx][:, idx][iu[0], iu[1]].cpu().numpy() if Na >= 2 else np.array([])

    sp = _spearman_corr(df_pairs, dH_pairs)
    q10 = float(np.percentile(df_pairs, 10)) if df_pairs.size > 0 else 0.0
    q50 = float(np.median(df_pairs)) if df_pairs.size > 0 else 1.0
    auroc = _binary_auroc(dH_pairs[df_pairs <= q10], dH_pairs[df_pairs >= q50])

    # Check train split View A <-> View B functional stability
    h_tr = splits["train_fp"]["h_ln2_layers"]
    T_p = h_tr.shape[1]
    idx_a = torch.cat([torch.arange(t * 64, t * 64 + 32, dtype=torch.long) for t in range(T_p)], dim=0)
    idx_b = torch.cat([torch.arange(t * 64 + 32, (t + 1) * 64, dtype=torch.long) for t in range(T_p)], dim=0)
    va = {"h_ln2_layers": h_tr[:, :, idx_a].to(device)}
    vb = {"h_ln2_layers": h_tr[:, :, idx_b].to(device)}
    dA, dB, diagA, diagB = _build_capability_dual_view_matrices(net, va, vb, device)
    gids_tr = [g for g in gids if float(diagA[g]) > 1e-8 and float(diagB[g]) > 1e-8]
    if len(gids_tr) >= 2:
        idx_t = torch.tensor(gids_tr, dtype=torch.long, device=device)
        iu_t = torch.triu_indices(len(gids_tr), len(gids_tr), offset=1, device=device)
        cv_sp = _spearman_corr(
            dA[idx_t][:, idx_t][iu_t[0], iu_t[1]].cpu().numpy(),
            dB[idx_t][:, idx_t][iu_t[0], iu_t[1]].cpu().numpy(),
        )
    else:
        cv_sp = 0.0

    return {
        "geom_dim": net.geom_dim,
        "kappa_G": round(float(net.proj.kappa_G.item()), 4),
        "n_active_eval": Na,
        "n_active_pairs": int(df_pairs.size),
        "heldout_val_spearman_r": round(sp, 4),
        "heldout_val_auroc_p10_vs_far50": round(auroc, 4),
        "cross_view_A_vs_B_func_spearman": round(cv_sp, 4),
    }


@torch.no_grad()
def _greedy_weighted_modularity(adj_w: np.ndarray) -> Tuple[List[int], float]:
    """Deterministic greedy modularity optimization on symmetric non-negative graph W_sym."""
    n = int(adj_w.shape[0])
    if n == 0:
        return [], 0.0
    m2 = float(adj_w.sum())
    if m2 <= 1e-12:
        return list(range(n)), 0.0

    k = adj_w.sum(axis=1)
    comm = list(range(n))
    tot = k.copy()
    nbrs = [np.nonzero(adj_w[i] > 1e-12)[0] for i in range(n)]

    for _ in range(40):
        moved = False
        for i in range(n):
            if len(nbrs[i]) == 0:
                continue
            ci = comm[i]
            tot[ci] -= k[i]
            k_i = k[i]
            # Sum weights from i to each neighbor community
            w_to_c: Dict[int, float] = {}
            for j in nbrs[i]:
                cj = comm[j]
                w_to_c[cj] = w_to_c.get(cj, 0.0) + float(adj_w[i, j])
            k_i_in_cur = w_to_c.get(ci, 0.0)
            best_c = ci
            best_gain = 0.0
            for c_cand, w_ic in w_to_c.items():
                if c_cand == ci:
                    continue
                gain = (w_ic - k_i_in_cur) - k_i * (tot[c_cand] - tot[ci]) / m2
                if gain > best_gain + 1e-10:
                    best_gain = gain
                    best_c = c_cand
            comm[i] = best_c
            tot[best_c] += k_i
            if best_c != ci:
                moved = True
        if not moved:
            break

    # Compact community IDs and compute Q
    remap: Dict[int, int] = {}
    comp_comm = []
    for c in comm:
        if c not in remap:
            remap[c] = len(remap)
        comp_comm.append(remap[c])

    q_val = 0.0
    for i in range(n):
        for j in nbrs[i]:
            if comp_comm[i] == comp_comm[j]:
                q_val += float(adj_w[i, j])
    for cid in range(len(remap)):
        s_c = sum(float(k[i]) for i in range(n) if comp_comm[i] == cid)
        q_val -= (s_c * s_c) / m2
    return comp_comm, float(q_val / m2)


@torch.no_grad()
def run_audit3_capability_flow_and_ablations(
    net: CapabilityHyperbolicCrosscoder,
    splits: dict,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    clip_pack: dict,
    cap_res: dict,
    device: torch.device,
    top_k_abl: int = 12,
    n_shuf: int = 8,
    seed: int = 42,
) -> dict:
    """
    Audit 3:
      - Cross-layer B_l real vs 8-shuffle paired counterfactual FVU across all 7 transitions
      - Column load / out-degree distribution, radial correlation, & effective parent count N_eff
      - Post-hoc node classification via paired 8-shuffle per-node causal gain Delta_v (NO ufvu>0.75 cutoff)
      - Multi-parent weighted capability evolution DAG + deterministic greedy modularity family extraction
      - Real CLIP Dev selective ablations (6,189 images) on Top-12 highest-energy capability families
    """
    L = net.num_layers
    C = net.c_per_layer
    T = len(TASKS_3)
    trans_params = _extract_cap_transport_params(wrapper)

    sel_idx = splits["audit3_sel_idx"][:48]
    N_sel = int(sel_idx.numel())
    gen = torch.Generator(device="cpu").manual_seed(seed + 303)

    num_real = torch.zeros(L - 1, dtype=torch.float64)
    num_shuf = torch.zeros((n_shuf, L - 1), dtype=torch.float64)
    den_act = torch.zeros(L - 1, dtype=torch.float64)
    inst_err_true = torch.zeros((L, C), device=device, dtype=torch.float64)
    inst_err_shuf = torch.zeros((n_shuf, L, C), device=device, dtype=torch.float64)
    inst_den = torch.zeros((L, C), device=device, dtype=torch.float64)
    inst_cf_e = torch.zeros((L, C), device=device, dtype=torch.float64)
    inst_real_e = torch.zeros((L, C), device=device, dtype=torch.float64)

    _, v_all = net.encode_all_capabilities()
    B_list: List[torch.Tensor] = []
    pi_list: List[torch.Tensor] = []
    perm_bank: List[List[torch.Tensor]] = [[] for _ in range(L - 1)]

    for loc_l in range(L - 1):
        B_l, pi_l = net.flow.compute_attention(v_all[net.layer_slice(loc_l)], v_all[net.layer_slice(loc_l + 1)], loc_l, update_ema=False)
        B_list.append(B_l)
        pi_list.append(pi_l)
        act_src = (net.banks[loc_l].s.abs() > net.banks[loc_l].eps_s).any(dim=(0, 2))
        act_src_idx = torch.nonzero(act_src, as_tuple=False).squeeze(-1)
        for _ in range(n_shuf):
            perm_c = torch.arange(C, device=device)
            if act_src_idx.numel() > 1:
                perm_c[act_src_idx] = act_src_idx[torch.randperm(int(act_src_idx.numel()), generator=gen).to(device)]
            perm_bank[loc_l].append(perm_c)

    for p0 in range(0, N_sel, 12):
        p1 = min(N_sel, p0 + 12)
        b_cur = p1 - p0
        n_tok = b_cur * 197
        hb4_b = probe["hb4"][:, sel_idx[p0:p1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        for loc_l in range(L - 1):
            if not net.is_adjacent_transition(loc_l):
                continue
            gs = net.layer_indices[loc_l]
            tp = trans_params[gs]
            bank_src, bank_dst = net.banks[loc_l], net.banks[loc_l + 1]
            q_src, q_dst = bank_src.q_max, bank_dst.q_max
            out_s = bank_src.forward_layer(traj["h_ln2"][gs].reshape(T, n_tok, 768))
            out_d = bank_dst.forward_layer(traj["h_ln2"][gs + 1].reshape(T, n_tok, 768))

            w_src = (out_s["g_cap"].unsqueeze(-1) * out_s["ca"]).view(T * b_cur, 197, C, q_src)
            Y_src = torch.einsum("bncq,cqd->bncd", w_src.float(), out_s["D_hat"].float())
            T_Y = net.flow.transport_capability_outputs(
                Y_src,
                traj["attn_w"][gs].reshape(T * b_cur, 12, 197, 197),
                traj["std_ln1"][gs].reshape(T * b_cur, 197, 1),
                traj["std_ln2"][gs].reshape(T * b_cur, 197, 1),
                float(bank_dst.h_bar_rms.item()),
                tp["ln1_w"], tp["ov_h"], tp["ls1_w"],
            )

            E_eff_dst = bank_dst.effective_read_vectors()
            E_hat_dst = E_eff_dst - E_eff_dst.mean(dim=-1, keepdim=True)
            th_dst = bank_dst.theta.view(1, C, q_dst)
            h_cf_tilde = bank_dst.calibrate_h_tilde(traj["h_cf_next"][gs].reshape(T * n_tok, 768))
            pre_cf = (torch.matmul(h_cf_tilde, E_eff_dst.view(bank_dst.M_tot, 768).T) + bank_dst.b_enc.view(1, -1)).view(T * n_tok, C, q_dst)
            a_cf = native_gelu(pre_cf) * (pre_cf > th_dst).float()
            a_real_d = out_d["a"].reshape(T * n_tok, C, q_dst)
            s_act_dst = (bank_dst.s.abs() > bank_dst.eps_s).any(dim=0).unsqueeze(0).float()
            da_true = (a_real_d - a_cf) * s_act_dst

            dpre_hat = net.flow.apply_routed_read_transport(B_list[loc_l], T_Y, E_hat_dst)
            u_hat = pre_cf + dpre_hat
            da_hat = (native_gelu(u_hat) * (u_hat > th_dst).float() - a_cf) * s_act_dst

            err_v = ((da_true - da_hat) ** 2).sum(dim=(0, 2)).double()
            den_v = (da_true ** 2).sum(dim=(0, 2)).double()
            inst_err_true[loc_l + 1] += err_v
            inst_den[loc_l + 1] += den_v
            inst_cf_e[loc_l + 1] += (a_cf ** 2).sum(dim=(0, 2)).double()
            inst_real_e[loc_l + 1] += (a_real_d ** 2).sum(dim=(0, 2)).double()
            num_real[loc_l] += float(err_v.sum().item())
            den_act[loc_l] += float(den_v.sum().item())

            for s_i in range(n_shuf):
                dpre_sh = net.flow.apply_routed_read_transport(B_list[loc_l][:, perm_bank[loc_l][s_i]], T_Y, E_hat_dst)
                u_sh = pre_cf + dpre_sh
                da_sh = (native_gelu(u_sh) * (u_sh > th_dst).float() - a_cf) * s_act_dst
                err_sh_v = ((da_true - da_sh) ** 2).sum(dim=(0, 2)).double()
                inst_err_shuf[s_i, loc_l + 1] += err_sh_v
                num_shuf[s_i, loc_l] += float(err_sh_v.sum().item())

            del out_s, out_d, w_src, Y_src, T_Y
        del hb4_b, traj

    active_list = list(cap_res["active_instances_sorted"])
    active_set = set(active_list)
    cap_energy_tlc = cap_res["cap_energy_tlc"]  # [T, L, C]
    tot_energy_lc = cap_energy_tlc.sum(dim=0)   # [L, C]
    cf_ret_lc = (inst_cf_e / inst_real_e.clamp_min(1e-12)).cpu()

    # Paired 8-shuffle per-node causal gain classification
    node_stats: Dict[Tuple[int, int], dict] = {}
    node_class_counts = {"b5_root": 0, "evolved": 0, "newborn": 0, "indeterminate": 0}
    newborn_by_trans = [0 for _ in range(L - 1)]
    evolved_by_trans = [0 for _ in range(L - 1)]

    layer_med_energies = []
    for loc_l in range(L):
        vals = [float(tot_energy_lc[loc_l, c].item()) for c in range(C) if (loc_l, c) in active_set]
        layer_med_energies.append(float(np.median(vals)) if vals else 0.0)

    for (loc_l, cid) in active_list:
        e_node = float(tot_energy_lc[loc_l, cid].item())
        if loc_l == 0:
            node_stats[(loc_l, cid)] = {"role": "b5_root", "delta_v": 0.0, "z_v": 0.0, "win_frac": 0.0, "fvu_true": 0.0, "fvu_shuf": 0.0}
            node_class_counts["b5_root"] += 1
        else:
            den_n = float(inst_den[loc_l, cid].clamp_min(1e-12).item())
            fvu_tr = float(inst_err_true[loc_l, cid].item()) / den_n
            fvu_sh_vec = (inst_err_shuf[:, loc_l, cid] / den_n).cpu().numpy()
            fvu_sh_m = float(fvu_sh_vec.mean())
            delta_v = fvu_sh_m - fvu_tr
            se_v = float(fvu_sh_vec.std(ddof=1)) / math.sqrt(float(n_shuf))
            z_v = delta_v / (se_v + 1e-6)
            win_frac = float((fvu_sh_vec > fvu_tr).mean())
            if delta_v > 0.01 and z_v >= 2.0 and win_frac >= 0.75:
                role = "evolved"
                evolved_by_trans[loc_l - 1] += 1
            elif e_node >= 0.10 * layer_med_energies[loc_l]:
                role = "newborn"
                newborn_by_trans[loc_l - 1] += 1
            else:
                role = "indeterminate"
            node_class_counts[role] += 1
            node_stats[(loc_l, cid)] = {
                "role": role,
                "delta_v": round(delta_v, 5),
                "z_v": round(z_v, 2),
                "win_frac": round(win_frac, 3),
                "fvu_true": round(fvu_tr, 5),
                "fvu_shuf": round(fvu_sh_m, 5),
            }

    # Build multi-parent weighted capability evolution DAG (NO single-parent argmax tree!)
    n_act = len(active_list)
    node_to_idx = {node: idx for idx, node in enumerate(active_list)}
    adj_sym = np.zeros((n_act, n_act), dtype=np.float64)
    in_edges: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], float]]] = {}
    out_deg_dag: Dict[Tuple[int, int], int] = {node: 0 for node in active_list}
    n_edges_dag = 0

    for (loc_l, cid) in active_list:
        if loc_l == 0 or node_stats[(loc_l, cid)]["role"] != "evolved":
            continue
        tl = loc_l - 1
        act_src_ids = [u for u in range(C) if (tl, u) in active_set]
        if not act_src_ids:
            continue
        b_vals = B_list[tl][cid, act_src_ids].cpu().numpy()
        b_sum = float(b_vals.sum())
        if b_sum <= 1e-12:
            continue
        delta_w = max(float(node_stats[(loc_l, cid)]["delta_v"]), 0.01)
        kept = [(act_src_ids[k], float(b_vals[k])) for k in range(len(act_src_ids)) if (float(b_vals[k]) / b_sum >= 0.15 and float(b_vals[k]) > 0.05)]
        if not kept:
            k_best = int(np.argmax(b_vals))
            if float(b_vals[k_best]) > 0.05:
                kept = [(act_src_ids[k_best], float(b_vals[k_best]))]

        v_idx = node_to_idx[(loc_l, cid)]
        for u_id, b_w in kept:
            u_node = (tl, u_id)
            u_idx = node_to_idx[u_node]
            ew = b_w * delta_w
            adj_sym[u_idx, v_idx] += ew
            adj_sym[v_idx, u_idx] += ew
            in_edges.setdefault((loc_l, cid), []).append((u_node, ew))
            out_deg_dag[u_node] += 1
            n_edges_dag += 1

    # Connected components count on the DAG
    visited = [False] * n_act
    n_weak_comp = 0
    for s_i in range(n_act):
        if visited[s_i]:
            continue
        n_weak_comp += 1
        stack = [s_i]
        visited[s_i] = True
        while stack:
            cur = stack.pop()
            for nb in np.nonzero(adj_sym[cur] > 1e-12)[0]:
                if not visited[int(nb)]:
                    visited[int(nb)] = True
                    stack.append(int(nb))

    # Extract data-driven capability families via deterministic weighted modularity
    comm_ids, modularity_q = _greedy_weighted_modularity(adj_sym)
    fam_groups: Dict[int, List[Tuple[int, int]]] = {}
    for idx_n, cid_comm in enumerate(comm_ids):
        fam_groups.setdefault(cid_comm, []).append(active_list[idx_n])

    tot_all_e = float(tot_energy_lc.sum().clamp_min(1e-12).item())
    families_list = []
    for members in fam_groups.values():
        fam_e_t = torch.zeros(T, dtype=torch.float64)
        for loc_l, cid in members:
            fam_e_t += cap_energy_tlc[:, loc_l, cid]
        fam_e = float(fam_e_t.sum().item())
        layers_present = sorted({m[0] for m in members})
        span_min = f"B{DEFAULT_BLOCKS[net.layer_indices[layers_present[0]]]+1}"
        span_max = f"B{DEFAULT_BLOCKS[net.layer_indices[layers_present[-1]]]+1}"
        t_shares = (fam_e_t / max(fam_e, 1e-12)).tolist()
        n_act_t = sum(1 for sh in t_shares if sh >= 0.05)
        members_sorted = sorted(members, key=lambda lc: (lc[0], -float(tot_energy_lc[lc[0], lc[1]].item())))
        rep = members_sorted[0]
        roles_in = {}
        for m in members:
            rl = node_stats[m]["role"]
            roles_in[rl] = roles_in.get(rl, 0) + 1
        families_list.append({
            "anchor": {"loc_l": rep[0], "block": f"B{DEFAULT_BLOCKS[net.layer_indices[rep[0]]]+1}", "cap_id": rep[1]},
            "roles": roles_in,
            "n_instances": len(members),
            "layer_span_count": len(layers_present),
            "layer_span": f"{span_min}..{span_max}" if len(layers_present) > 1 else span_min,
            "members": [[int(l), int(c)] for (l, c) in members_sorted],
            "energy_share": round(fam_e / tot_all_e, 5),
            "energy_val": fam_e,
            "task_shares": {TASKS_3[t]: round(float(t_shares[t]), 4) for t in range(T)},
            "n_active_tasks": n_act_t,
            "is_cross_task_shared": bool(n_act_t >= 2),
        })

    families_list.sort(key=lambda r: -r["energy_val"])
    f_50, f_80, f_90 = None, None, None
    cum_fe = 0.0
    for r_i, fam in enumerate(families_list, start=1):
        fam["family_rank"] = r_i
        cum_fe += fam["energy_share"]
        if f_50 is None and cum_fe >= 0.50:
            f_50 = r_i
        if f_80 is None and cum_fe >= 0.80:
            f_80 = r_i
        if f_90 is None and cum_fe >= 0.90:
            f_90 = r_i

    # 3 routing & radial-bias diagnostics per transition
    per_trans = []
    for loc_l in range(L - 1):
        gs, gd = net.layer_indices[loc_l], net.layer_indices[loc_l + 1]
        act_src = (net.banks[loc_l].s.abs() > net.banks[loc_l].eps_s).any(dim=(0, 2))
        act_dst = (net.banks[loc_l + 1].s.abs() > net.banks[loc_l + 1].eps_s).any(dim=(0, 2))
        B_sub = B_list[loc_l][act_dst][:, act_src]
        fr = float((num_real[loc_l] / den_act[loc_l].clamp_min(1e-12)).item())
        fs_vec = (num_shuf[:, loc_l] / den_act[loc_l].clamp_min(1e-12)).numpy()
        fs = float(fs_vec.mean())
        dst_ids = [cid for cid in range(C) if (loc_l + 1, cid) in active_set]
        mean_cf_ret = float(np.mean([float(cf_ret_lc[loc_l + 1, cid].item()) for cid in dst_ids])) if dst_ids else 0.0

        if B_sub.numel() > 0:
            col_load = B_sub.sum(dim=0)
            out_deg = (B_sub > 1e-3).sum(dim=0).float()
            in_deg = (B_sub > 1e-3).sum(dim=1).float()
            col_tot = col_load.sum().clamp_min(1e-12)
            p_col = (col_load / col_tot).clamp_min(1e-12)
            n_eff_parents = float(torch.exp(-(p_col * p_col.log()).sum()).item())
            pi_row = (B_sub / B_sub.sum(dim=1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-12)
            child_n_eff_in = float(torch.exp(-(pi_row * pi_row.log()).sum(dim=1)).mean().item())
            top1_share = float((col_load.max() / col_tot).item())
            top5_share = float((col_load.topk(min(5, int(col_load.numel()))).values.sum() / col_tot).item())
            r_src = v_all[net.layer_slice(loc_l)][act_src].norm(dim=-1).cpu().numpy()
            rad_corr_load = _spearman_corr(r_src, col_load.cpu().numpy())
            rad_corr_out = _spearman_corr(r_src, out_deg.cpu().numpy())
            n_used_par = int((col_load > 1e-3).sum().item())
            od_np = out_deg.cpu().numpy()
            od_med, od_p90, od_max = float(np.median(od_np)), float(np.percentile(od_np, 90)), int(np.max(od_np))
            mean_in = float(in_deg.mean().item())
            split_f = float((out_deg > 1).float().mean().item())
            merge_f = float((in_deg > 1).float().mean().item())
        else:
            n_eff_parents, child_n_eff_in, top1_share, top5_share = 0.0, 0.0, 0.0, 0.0
            rad_corr_load, rad_corr_out, n_used_par, od_med, od_p90, od_max, mean_in, split_f, merge_f = 0.0, 0.0, 0, 0.0, 0.0, 0, 0.0, 0.0, 0.0

        per_trans.append({
            "transition": f"B{DEFAULT_BLOCKS[gs]+1}->B{DEFAULT_BLOCKS[gd]+1}",
            "tau": round(float(net.flow.get_tau(loc_l).item()), 4),
            "fvu_act": round(fr, 6),
            "fvu_act_shuffled_B": round(fs, 6),
            "fvu_act_shuffled_std": round(float(fs_vec.std(ddof=1)), 6),
            "shuffle_B_deg": round(fs - fr, 6),
            "mean_cap_in_deg": round(mean_in, 2),
            "N_eff_parents": round(n_eff_parents, 2),
            "mean_child_N_eff_in": round(child_n_eff_in, 2),
            "n_used_parents": n_used_par,
            "top1_col_share": round(top1_share, 4),
            "top5_col_share": round(top5_share, 4),
            "out_deg_quantiles": {"median": round(od_med, 1), "p90": round(od_p90, 1), "max": od_max},
            "radial_spearman_col_load": round(rad_corr_load, 4),
            "radial_spearman_out_deg": round(rad_corr_out, 4),
            "splitting_out_gt1_frac": round(split_f, 4),
            "merging_in_gt1_frac": round(merge_f, 4),
            "evolved_count": evolved_by_trans[loc_l],
            "posthoc_newborn_count": newborn_by_trans[loc_l],
            "mean_cf_retention": round(mean_cf_ret, 4),
        })

    overall_real = float((num_real.sum() / den_act.sum().clamp_min(1e-12)).item())
    overall_shuf = float((num_shuf.mean(dim=0).sum() / den_act.sum().clamp_min(1e-12)).item())

    # Selective Real CLIP Dev Family Ablations (Top-K highest-energy capability families)
    k_abl = min(top_k_abl, len(families_list))
    eval_fn = clip_pack["eval_fn"]
    acc_base = clip_pack["acc_base"]
    logits_base = clip_pack["logits_base"]
    log_p_base = [F.log_softmax(lg, dim=-1) for lg in logits_base]
    p_base = [lpb.exp() for lpb in log_p_base]

    abl_rows, shift_vecs = [], []
    for fam in families_list[:k_abl]:
        members = [(int(l), int(c)) for (l, c) in fam["members"]]
        acc_abl, logits_abl = eval_fn("capability", ablated_members=members)
        kl_t, dacc_t, parts = {}, {}, []
        for t_idx, task in enumerate(TASKS_3):
            log_q = F.log_softmax(logits_abl[t_idx], dim=-1)
            kl_t[task] = round(float((p_base[t_idx] * (log_p_base[t_idx] - log_q)).sum(dim=-1).mean().item()), 5)
            dacc_t[task] = round(acc_abl[task] - acc_base[task], 3)
            dl_t = (logits_abl[t_idx] - logits_base[t_idx]).reshape(-1)
            parts.append(dl_t / math.sqrt(float(dl_t.numel())))
        shift_vecs.append(torch.cat(parts, dim=0))
        abl_rows.append({
            "family_rank": fam["family_rank"],
            "anchor": fam["anchor"],
            "layer_span": fam["layer_span"],
            "n_instances": fam["n_instances"],
            "delta_acc_pp": {**dacc_t, "macro": round(acc_abl["macro"] - acc_base["macro"], 3)},
            "kl_div": {**kl_t, "mean": round(sum(kl_t.values()) / float(len(TASKS_3)), 5)},
        })

    S_mat = torch.stack(shift_vecs, dim=0) if shift_vecs else torch.zeros(1, 1)
    S_norm = S_mat / S_mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    logit_cos_mat = (S_norm @ S_norm.T).numpy()

    return {
        "n_shuffles": n_shuf,
        "overall_fvu_act": round(overall_real, 6),
        "overall_fvu_act_shuffled_B": round(overall_shuf, 6),
        "shuffle_B_degradation_act": round(overall_shuf - overall_real, 6),
        "per_transition": per_trans,
        "evolution_dag": {
            "node_classes": node_class_counts,
            "n_evolution_edges": n_edges_dag,
            "n_splitting_parents": sum(1 for v in out_deg_dag.values() if v > 1),
            "n_merging_children": sum(1 for v in in_edges.values() if len(v) > 1),
            "n_weak_dag_components": n_weak_comp,
        },
        "capability_families": {
            "method": "multi_parent_weighted_dag_greedy_modularity",
            "modularity_Q": round(modularity_q, 4),
            "n_families_total": len(families_list),
            "n_multi_layer_families": sum(1 for r in families_list if r["layer_span_count"] >= 2),
            "n_posthoc_newborn_nodes": node_class_counts["newborn"],
            "n_evolved_nodes": node_class_counts["evolved"],
            "n_cross_task_shared_families": sum(1 for r in families_list if r["is_cross_task_shared"]),
            "coverage_milestones": {"N_50_families": f_50, "N_80_families": f_80, "N_90_families": f_90},
            "top_families": [{k: v for k, v in f.items() if k != "energy_val"} for f in families_list[:30]],
        },
        "ablated_families": abl_rows,
        "logit_shift_cos_matrix": np.round(logit_cos_mat, 4).tolist(),
        "logit_shift_cos_stats": _offdiag_stats(logit_cos_mat),
    }


@torch.no_grad()
def run_audit4_heldout_generalization(
    net: CapabilityHyperbolicCrosscoder,
    splits: dict,
    active_instances: Sequence[Tuple[int, int]],
    device: torch.device,
    k_nn: int = 5,
    img_chunk: int = 12,
    seed: int = 42,
) -> dict:
    """
    Audit 4: Strict held-out kNN R^2 generalization gain predicting each active capability instance's
    768D functional output norm profile on val_b_fp from H^32 neighbors vs matched random baseline.
    """
    val_h = splits["val_b_fp"]["h_ln2_layers"]  # [L, T, N_imgs, S_tok, 768]
    L, T, N_imgs, S_tok, _ = val_h.shape
    C = net.c_per_layer
    N_ctx = T * N_imgs * S_tok

    prof = torch.zeros((net.N_cap, N_ctx), dtype=torch.float32)
    w_comps = [b.component_importance_weights() for b in net.banks]

    for p0 in range(0, N_imgs, img_chunk):
        p1 = min(N_imgs, p0 + img_chunk)
        b_cur = p1 - p0
        for loc_l in range(L):
            h_sub = val_h[loc_l, :, p0:p1].to(device)  # [T, b_cur, S_tok, 768]
            y_l = net.banks[loc_l].compute_functional_output_field(h_sub, w_comp=w_comps[loc_l])  # [C, T*b_cur*S_tok, 768]
            norms_l = y_l.float().norm(dim=-1).view(C, T, b_cur * S_tok)
            for t in range(T):
                t_off = t * N_imgs * S_tok
                prof[net.layer_slice(loc_l), t_off + p0 * S_tok : t_off + p1 * S_tok] = norms_l[:, t].cpu()
            del h_sub, y_l

    gids = [loc_l * C + cid for (loc_l, cid) in active_instances]
    idx = torch.tensor(gids, dtype=torch.long)
    Na = int(idx.numel())
    if Na <= k_nn + 1:
        return {"n_active": Na, "k_nn": 0, "r2_hyp_knn": 0.0, "r2_random_knn": 0.0, "r2_gain": 0.0}

    z_all, _ = net.encode_all_capabilities()
    d_H = single_lorentz_dist(z_all[idx.to(device)], z_all[idx.to(device)]).cpu()
    d_H.fill_diagonal_(1e9)

    X = prof[idx].float()
    valid_rows = X.norm(dim=1) > 1e-8
    if int(valid_rows.sum().item()) <= k_nn + 1:
        return {"n_active": Na, "k_nn": 0, "r2_hyp_knn": 0.0, "r2_random_knn": 0.0, "r2_gain": 0.0}

    X = X[valid_rows]
    d_H = d_H[valid_rows][:, valid_rows]
    Na_v = int(X.shape[0])
    X_norm = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)

    k_use = min(k_nn, Na_v - 1)
    nn_idx = torch.topk(d_H, k=k_use, largest=False, dim=-1).indices
    w_nn = torch.softmax(-d_H.gather(1, nn_idx) / 0.25, dim=-1)

    X_hat_hyp = torch.zeros_like(X_norm)
    X_hat_rnd = torch.zeros_like(X_norm)
    gen = torch.Generator(device="cpu").manual_seed(seed + 404)
    for i in range(Na_v):
        X_hat_hyp[i] = (w_nn[i].unsqueeze(-1) * X_norm[nn_idx[i]]).sum(dim=0)
        pool = torch.tensor([j for j in range(Na_v) if j != i], dtype=torch.long)
        rp = pool[torch.randperm(int(pool.numel()), generator=gen)[:k_use]]
        X_hat_rnd[i] = X_norm[rp].mean(dim=0)

    den = ((X_norm - X_norm.mean(dim=1, keepdim=True)) ** 2).sum().clamp_min(1e-8)
    r2_hyp = float(1.0 - ((X_norm - X_hat_hyp) ** 2).sum() / den)
    r2_rnd = float(1.0 - ((X_norm - X_hat_rnd) ** 2).sum() / den)
    return {
        "n_active": Na_v,
        "k_nn": k_use,
        "r2_hyp_knn": round(r2_hyp, 5),
        "r2_random_knn": round(r2_rnd, 5),
        "r2_gain": round(r2_hyp - r2_rnd, 5),
    }


def make_figure(out_png: str, cap_res: dict, audit2: dict, audit3: dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.6, "axes.titleweight": "bold", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.6), dpi=300)
    fig.subplots_adjust(hspace=0.37, wspace=0.34, top=0.90, bottom=0.07, left=0.125, right=0.97)

    # Panel A: Top-20 Weighted-DAG Capability Families (Layer Span + Instance Count + Cross-Task Shares)
    ax1 = axes[0, 0]
    fam_info = audit3["capability_families"]
    top_f = fam_info["top_families"][:20]
    y_p = np.arange(len(top_f))
    e_dtd = np.array([r["energy_share"] * r["task_shares"]["DTD"] * 100.0 for r in top_f])
    e_car = np.array([r["energy_share"] * r["task_shares"]["Cars"] * 100.0 for r in top_f])
    e_mni = np.array([r["energy_share"] * r["task_shares"]["MNIST"] * 100.0 for r in top_f])
    ax1.barh(y_p, e_dtd, color="#1b9e77", label="DTD")
    ax1.barh(y_p, e_car, left=e_dtd, color="#d95f02", label="Cars")
    ax1.barh(y_p, e_mni, left=e_dtd + e_car, color="#7570b3", label="MNIST")
    ax1.set_yticks(y_p)
    ax1.set_yticklabels([f"F{r['family_rank']} ({r['layer_span']}, n={r['n_instances']})" for r in top_f], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of Total Reconstructed Delta Energy (%)")
    fm = fam_info["coverage_milestones"]
    ax1.set_title(
        f"A. Top-20 Capability Families (Multi-Parent DAG, Q={fam_info['modularity_Q']:.2f})\n"
        f"Instances={cap_res['C_active_total']}/{cap_res['N_cap']} | Families={fam_info['n_families_total']} "
        f"(N50={fm['N_50_families']} N80={fm['N_80_families']} N90={fm['N_90_families']})"
    )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: 7-Transition Capability Flow B_l + Effective Parent Count N_eff_parents
    ax2 = axes[0, 1]
    pts = audit3["per_transition"]
    xt = np.arange(len(pts))
    f_r = [p["fvu_act"] for p in pts]
    f_s = [p["fvu_act_shuffled_B"] for p in pts]
    neff = [p["N_eff_parents"] for p in pts]
    ax2.plot(xt, f_r, marker="o", linewidth=2.2, color="#2b5c8f", label="Real Capability Flow B_l FVU")
    ax2.plot(xt, f_s, marker="s", linewidth=2.0, linestyle="--", color="#d73027", label=f"8-Shuffled B_l FVU")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([p["transition"] for p in pts], rotation=20)
    ax2.set_ylabel("Next-Layer Counterfactual FVU")
    ax2_r = ax2.twinx()
    ax2_r.bar(xt, neff, width=0.35, alpha=0.26, color="#e66101", label="Effective Parent Count N_eff")
    ax2_r.set_ylabel("Effective Parent Count N_eff", color="#e66101")
    ax2.set_title(
        f"B. Capability Cross-Layer Hyperbolic Flow (H^{audit2['geom_dim']}, EMA Col-Pop)\n"
        f"Real={audit3['overall_fvu_act']:.3f} vs Shuf={audit3['overall_fvu_act_shuffled_B']:.3f} "
        f"(Deg={audit3['shuffle_B_degradation_act']:+.4f} | Evolved={fam_info['n_evolved_nodes']} NB={fam_info['n_posthoc_newborn_nodes']})"
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Top-24 Active Instances Held-Out Independence Matrix
    ax3 = axes[1, 0]
    ip = cap_res["independence_proofs"]
    cmat = np.abs(np.array(ip["task_centered_corr_matrix"]))
    np.fill_diagonal(cmat, np.nan)
    im = ax3.imshow(cmat, cmap="YlOrRd", vmin=0.0, vmax=0.75, aspect="auto")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04).set_label("|Task-Centered Pearson r|")
    tc_s, rn_s = ip["task_centered_corr_stats"], ip["random_null_task_centered_corr_stats"]
    ws_s = ip["write_subspace_cos_stats"]
    ax3.set_title(
        f"C. Top-{cmat.shape[0]} Instances Independence & Single-H^{audit2['geom_dim']} Fit\n"
        f"|r| med={tc_s['median_abs']:.3f} (Null={rn_s['median_abs']:.3f}) | W_cos={ws_s['median_abs']:.3f} | "
        f"H_r={audit2['heldout_val_spearman_r']:.3f} AUROC={audit2['heldout_val_auroc_p10_vs_far50']:.3f}"
    )
    ax3.set_xlabel("Learned Capability Instance Rank")
    ax3.set_ylabel("Learned Capability Instance Rank")

    # Panel D: Top-12 Cross-Layer Capability Families Real CLIP Dev Selective Ablations
    ax4 = axes[1, 1]
    arows = audit3["ablated_families"]
    ya = np.arange(len(arows))
    h = 0.25
    ax4.barh(ya - h, [r["kl_div"]["DTD"] for r in arows], height=h, color="#1b9e77", label="DTD KL")
    ax4.barh(ya, [r["kl_div"]["Cars"] for r in arows], height=h, color="#d95f02", label="Cars KL")
    ax4.barh(ya + h, [r["kl_div"]["MNIST"] for r in arows], height=h, color="#7570b3", label="MNIST KL")
    ax4.set_yticks(ya)
    ax4.set_yticklabels(
        [f"F{r['family_rank']} ({r['layer_span']}, {r['delta_acc_pp']['macro']:+.2f}pp)" for r in arows],
        fontsize=8.0,
    )
    ax4.invert_yaxis()
    ax4.set_xlabel("Real CLIP Dev KL(Base || Family Ablated)")
    lcos = audit3["logit_shift_cos_stats"]
    ax4.set_title(
        f"D. Real CLIP Dev Selective Family Ablations (6,189 Imgs)\n"
        f"12x12 Causal Logit-Shift |cos| med={lcos['median_abs']:.3f}, <0.25={100*lcos['frac_lt_025']:.1f}%"
    )
    ax4.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax4.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"MHRON 7.0 Complete 8-Layer (B5–B12) Per-Layer Capability-Centric Hyperbolic (H^{audit2['geom_dim']}) Crosscoder & Audit",
        fontsize=13.2, fontweight="bold", y=0.97,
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

    net, ckpt = load_capability_ckpt(args.ckpt, device)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    experts = load_phase0_experts(device=device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device=device)
    splits = build_disjoint_fp_splits(
        wrapper, probe, experts, device=device, n_per_task=64, batch_imgs=24, seed=args.seed, layer_indices=net.layer_indices
    )

    audit1, clip_pack = run_audit1_and_clip_eval(net, wrapper, heads, probe, experts, enc.val_preprocess, device=device)
    print(f"[Audit 1 DONE] consec_delta={audit1['consecutive_delta_macro_pp']:+.3f}pp max_FVU={audit1['max_fvu_all']:.5f}", flush=True)
    cap_res = analyze_learned_capabilities_and_independence(net, splits, device=device, top_m_eval=24, seed=args.seed)
    audit2 = run_audit2_single_hyperbolic_geometry(net, splits, cap_res["active_instances_sorted"], device=device)
    print(f"[Audit 2 DONE] C_act={cap_res['C_active_total']}/{cap_res['N_cap']} H_r={audit2['heldout_val_spearman_r']:.4f} AUROC={audit2['heldout_val_auroc_p10_vs_far50']:.4f}", flush=True)
    audit3 = run_audit3_capability_flow_and_ablations(
        net, splits, wrapper, probe, experts, clip_pack, cap_res, device=device, top_k_abl=12, seed=args.seed
    )
    print(f"[Audit 3 DONE] flow_fvu={audit3['overall_fvu_act']:.5f} shuf_deg={audit3['shuffle_B_degradation_act']:+.5f} families={audit3['capability_families']['n_families_total']}", flush=True)

    del clip_pack
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    audit4 = run_audit4_heldout_generalization(net, splits, cap_res["active_instances_sorted"], device=device, seed=args.seed)
    print(f"[Audit 4 DONE] r2_gain={audit4['r2_gain']:+.5f}", flush=True)

    out_png = os.path.join(args.out_dir, "mhron70_capability_overview.png")
    make_figure(out_png, cap_res, audit2, audit3)

    cap_export = {
        k: v for k, v in cap_res.items()
        if k not in ("active_instances_sorted", "all_active_records", "cap_energy_tlc")
    }
    report = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "git_commit": get_git_commit(),
        "tf32_state": tf32_state,
        "layers": [f"B{DEFAULT_BLOCKS[x]+1}" for x in net.layer_indices],
        "audit1_rw_and_real_clip": audit1,
        "learned_capabilities_and_independence": cap_export,
        "audit2_single_hyperbolic_geometry": audit2,
        "audit3_capability_flow_and_ablations": audit3,
        "audit4_heldout_generalization": audit4,
        "out_png": out_png,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(args.out_dir, "audit_mhron70_capability.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ip = cap_res["independence_proofs"]
    fm = audit3["capability_families"]
    print(
        f"[Audit 7.0 Capability DONE] consec_delta={audit1['consecutive_delta_macro_pp']:+.3f}pp | "
        f"max_FVU={audit1['max_fvu_all']:.5f} mean_FVU={audit1['mean_fvu_all']:.5f} | "
        f"C_act={cap_res['C_active_total']}/{cap_res['N_cap']} {cap_res['C_active_per_layer']} | "
        f"Families={fm['n_families_total']} (Q={fm['modularity_Q']:.3f}, N50={fm['coverage_milestones']['N_50_families']}, N80={fm['coverage_milestones']['N_80_families']}, Evolved={fm['n_evolved_nodes']}, NB={fm['n_posthoc_newborn_nodes']}) | "
        f"H^{audit2['geom_dim']}_r={audit2['heldout_val_spearman_r']:.3f} AUROC={audit2['heldout_val_auroc_p10_vs_far50']:.3f} | "
        f"tc_r={ip['task_centered_corr_stats']['median_abs']} w_cos={ip['write_subspace_cos_stats']['median_abs']} | "
        f"flow_shuf_deg={audit3['shuffle_B_degradation_act']:+.4f} logit_cos={audit3['logit_shift_cos_stats']['median_abs']} | "
        f"audit4_r2_gain={audit4['r2_gain']:+.5f} | t={report['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
