"""
MHRON 7.1 Complete 8-Layer Audit & Verification Script (Capability-Centric Hyperbolic Crosscoder).

Evaluates checkpoints saved by train_mhron70_capability.py:
  - Audit 1: Held-out capability reconstruction FVU & Real CLIP Dev 6,189-image consecutive 8-layer replacement
             + Cars 196-class accuracy distribution (Native vs MHRON).
  - Audit 2: Active capability instances (C_active/512), cross-task sharing & polarity conflicts,
             Held-out Independence Proofs on val_b_fp, and Single-H^32 unsigned ranking diagnostic
             (Spearman, AUROC, cross-view functional stability).
  - Audit 3: Cross-layer B_l 8-shuffle counterfactual FVU + True L1-L4 Cross-Layer Evolution Audit
             (L1 Continuation, L2 Homologous Refinement, L3 VJP Routed Dependency,
              L4 True Independent Birth via full upstream expert zeroing Exp_up < 0.15)
             + multi-parent weighted capability families & Real CLIP Dev Top-12 ablations.
  - Note: Audit 4 (kNN R^2) is explicitly withdrawn per protocol.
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
from data_pipeline_v71 import build_dual_view_cpu_h_ln2, build_or_load_probe_b4_v71  # noqa: E402
from train_mhron70_capability import (  # noqa: E402
    _build_capability_dual_view_matrices,
    _collect_diff_param_stats,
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
    rw_mode = str(ckpt.get("rw_mode", "jumpgelu"))
    net = CapabilityHyperbolicCrosscoder(
        layer_indices=layer_indices, c_per_layer=c_per_layer, q_max_per_layer=q_max_per_layer,
        q_max=q_max, n_tasks=len(TASKS_3), geom_dim=geom_dim, beta_pop=beta_pop, rw_mode=rw_mode,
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


def _cars_per_class_stats(logits_cars: torch.Tensor, labels_cars: torch.Tensor) -> dict:
    """Compute per-class accuracy distribution across all 196 Cars classes in CarsVal (814 imgs)."""
    preds = logits_cars.argmax(dim=-1).cpu().numpy()
    lbls = labels_cars.cpu().numpy()
    cls_ids = np.unique(lbls)
    accs = np.array([100.0 * float((preds[lbls == c] == c).mean()) for c in cls_ids], dtype=np.float64)
    return {
        "n_classes": int(cls_ids.size),
        "mean_class_acc_pp": round(float(accs.mean()), 3),
        "std_class_acc_pp": round(float(accs.std()), 3),
        "median_class_acc_pp": round(float(np.median(accs)), 3),
        "p10_class_acc_pp": round(float(np.percentile(accs, 10)), 3),
        "p90_class_acc_pp": round(float(np.percentile(accs, 90)), 3),
        "min_class_acc_pp": round(float(accs.min()), 3),
        "frac_classes_ge_80": round(float((accs >= 80.0).mean()), 4),
        "n_classes_zero_acc": int((accs < 1e-6).sum()),
        "per_class_accs": [round(float(x), 2) for x in accs.tolist()],
    }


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
    primary_val_split: str = "val_idx",
    strict_fp32_clip: bool = False,
) -> Tuple[dict, dict]:
    """Audit 1: Held-out capability FVU (plus val_a_fp ref if primary is val_b_fp) + Real CLIP Dev 6,189-image eval."""
    val_res = evaluate_capability_heldout(net, wrapper, probe, experts, device, eval_bs=32, split_key=primary_val_split)
    if primary_val_split != "val_a_fp" and "val_a_fp" in probe:
        val_res["val_a_fp_monitor_ref"] = evaluate_capability_heldout(
            net, wrapper, probe, experts, device, eval_bs=32, split_key="val_a_fp"
        )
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
                if strict_fp32_clip:
                    x = hb4_t[:, p0:p1].to(device, dtype=torch.float32)
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        for l, blk_idx in enumerate(blocks):
                            blk = v.transformer.resblocks[blk_idx]
                            mlp = blk.mlp
                            x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                            h_l = blk.ln_2(x)
                            if mode == "capability" and l in glob_to_loc:
                                loc_l = glob_to_loc[l]
                                u0 = F.linear(h_l, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                                y_base = blk.ls_2(F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())).float()
                                B_now = h_l.shape[1]
                                ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                                dF_hat = net.banks[loc_l].forward_layer_single_task(
                                    t_idx, ht, cap_mask=cap_masks[loc_l]
                                ).view(B_now, 197, 768).permute(1, 0, 2)
                                x = x + y_base + dF_hat
                            else:
                                ut = F.linear(h_l, mlp.c_fc.weight.float() + dW1[t_idx, l].float(), mlp.c_fc.bias.float() + db1[t_idx, l].float())
                                yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l].float(), mlp.c_proj.bias.float() + db2[t_idx, l].float())
                                x = x + blk.ls_2(yt).float()
                        xf = x.permute(1, 0, 2)
                        xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                        xf = v.ln_post(xf)
                        if v.proj is not None:
                            xf = xf @ v.proj.float()
                else:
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

    acc_native, logits_native = _eval_clip("native")
    acc_cap, logits_cap_base = _eval_clip("capability")
    cars_idx = TASKS_3.index("Cars")
    cars_lbl = dev_pack["lbl_list"][cars_idx]
    cars_nat_dist = _cars_per_class_stats(logits_native[cars_idx], cars_lbl)
    cars_cap_dist = _cars_per_class_stats(logits_cap_base[cars_idx], cars_lbl)

    audit1 = {
        **val_res,
        "real_clip_dev_n_per_task": dev_pack["n_per_task"],
        "native_acc_pp": {k: round(v, 3) for k, v in acc_native.items()},
        "capability_consecutive_acc_pp": {k: round(v, 3) for k, v in acc_cap.items()},
        "consecutive_delta_macro_pp": round(acc_cap["macro"] - acc_native["macro"], 4),
        "cars_196_class_distribution": {
            "native": {k: v for k, v in cars_nat_dist.items() if k != "per_class_accs"},
            "capability": {k: v for k, v in cars_cap_dist.items() if k != "per_class_accs"},
            "per_class_accs_native": cars_nat_dist["per_class_accs"],
            "per_class_accs_capability": cars_cap_dist["per_class_accs"],
        },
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
    val_h = splits["val_b_fp"]["h_ln2_layers"]
    val_layout = splits["val_b_fp"].get("layout", "LTNSD")
    if val_layout == "NLTSD":
        N_imgs, _, _, S_tok, _ = val_h.shape
    else:
        _, _, N_imgs, S_tok, _ = val_h.shape
    N_ctx = N_imgs * S_tok

    cap_energy_tlc = torch.zeros((T, L, C), dtype=torch.float64)
    cap_g_cnt_lc = torch.zeros((L, C), dtype=torch.float64)
    D_hats = [b.unit_write_vectors() for b in net.banks]

    def _get_hb(loc_l_i: int, p0_i: int, p1_i: int) -> torch.Tensor:
        bc = p1_i - p0_i
        if val_layout == "NLTSD":
            return val_h[p0_i:p1_i, loc_l_i].permute(1, 0, 2, 3).reshape(T, bc * S_tok, 768).to(device)
        return val_h[loc_l_i, :, p0_i:p1_i].reshape(T, bc * S_tok, 768).to(device)

    for p0 in range(0, N_imgs, img_chunk):
        p1 = min(N_imgs, p0 + img_chunk)
        for loc_l in range(L):
            hb = _get_hb(loc_l, p0, p1)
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
                hb = _get_hb(loc_l, p0, p1)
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
    """
    Audit 2: Unsigned functional similarity ranking diagnostic on held-out val_b_fp (Spearman & AUROC)
    + Cross-View stability on both held-out (val_a_fp <-> val_b_fp) and training anchor views.
    """
    d_val_A, d_val_B, diag_val_A, diag_val_B = _build_capability_dual_view_matrices(
        net, splits["val_a_fp"], splits["val_b_fp"], device, img_chunk=8
    )
    z_all, _ = net.encode_all_capabilities()
    d_H = float(net.proj.kappa_G.item()) * single_lorentz_dist(z_all, z_all)

    gids = [loc_l * net.c_per_layer + cid for loc_l, cid in active_instances if float(diag_val_B[loc_l * net.c_per_layer + cid]) > 1e-8]
    idx = torch.tensor(gids, dtype=torch.long, device=device)
    Na = int(idx.numel())
    iu = torch.triu_indices(Na, Na, offset=1, device=device)
    dH_pairs = d_H[idx][:, idx][iu[0], iu[1]].cpu().numpy() if Na >= 2 else np.array([])
    df_pairs = d_val_B[idx][:, idx][iu[0], iu[1]].cpu().numpy() if Na >= 2 else np.array([])

    sp = _spearman_corr(df_pairs, dH_pairs)
    q10 = float(np.percentile(df_pairs, 10)) if df_pairs.size > 0 else 0.0
    q50 = float(np.median(df_pairs)) if df_pairs.size > 0 else 1.0
    auroc = _binary_auroc(dH_pairs[df_pairs <= q10], dH_pairs[df_pairs >= q50])

    # Held-out cross-view functional distance stability (val_a_fp <-> val_b_fp)
    gids_val_cv = [g for g in gids if float(diag_val_A[g]) > 1e-8 and float(diag_val_B[g]) > 1e-8]
    if len(gids_val_cv) >= 2:
        idx_vc = torch.tensor(gids_val_cv, dtype=torch.long, device=device)
        iu_vc = torch.triu_indices(len(gids_val_cv), len(gids_val_cv), offset=1, device=device)
        heldout_cv_sp = _spearman_corr(
            d_val_A[idx_vc][:, idx_vc][iu_vc[0], iu_vc[1]].cpu().numpy(),
            d_val_B[idx_vc][:, idx_vc][iu_vc[0], iu_vc[1]].cpu().numpy(),
        )
    else:
        heldout_cv_sp = 0.0

    # Training anchor cross-view functional stability (392/task/view in v7.1 or 32/task/view in legacy)
    if "train_fp_a" in splits and "train_fp_b" in splits:
        va, vb = splits["train_fp_a"], splits["train_fp_b"]
    else:
        h_tr = splits["train_fp"]["h_ln2_layers"]
        T_p = h_tr.shape[1]
        n_half = int(h_tr.shape[2]) // (2 * T_p)
        idx_a = torch.cat([torch.arange(t * (2 * n_half), t * (2 * n_half) + n_half, dtype=torch.long) for t in range(T_p)], dim=0)
        idx_b = torch.cat([torch.arange(t * (2 * n_half) + n_half, (t + 1) * (2 * n_half), dtype=torch.long) for t in range(T_p)], dim=0)
        va = {"h_ln2_layers": h_tr[:, :, idx_a]}
        vb = {"h_ln2_layers": h_tr[:, :, idx_b]}

    dA, dB, diagA, diagB = _build_capability_dual_view_matrices(net, va, vb, device, img_chunk=8)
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
        "diagnostic_scope": "unsigned_functional_similarity_ranking_diagnostic_only",
        "geom_dim": net.geom_dim,
        "kappa_G": round(float(net.proj.kappa_G.item()), 4),
        "n_active_eval": Na,
        "n_active_pairs": int(df_pairs.size),
        "heldout_val_spearman_r": round(sp, 4),
        "heldout_val_auroc_p10_vs_far50": round(auroc, 4),
        "heldout_cross_view_A_vs_B_func_spearman": round(heldout_cv_sp, 4),
        "cross_view_A_vs_B_func_spearman": round(cv_sp, 4),
    }


def _select_balanced_audit_idx(idx_tensor: torch.Tensor, per_task: int = 16, n_tasks: int = 3) -> torch.Tensor:
    """Select balanced samples across all tasks (probe pools are stored per-task blocks)."""
    tot = int(idx_tensor.numel())
    block = tot // max(1, n_tasks)
    if block * n_tasks == tot and per_task <= block:
        return torch.cat([idx_tensor[t * block : t * block + per_task] for t in range(n_tasks)], dim=0)
    return idx_tensor[: min(tot, per_task * n_tasks)]


@torch.no_grad()
def run_true_l1_l4_audit(
    net: CapabilityHyperbolicCrosscoder,
    splits: dict,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    cap_res: dict,
    B_list: Sequence[torch.Tensor],
    node_to_family: Dict[Tuple[int, int], int],
    device: torch.device,
) -> dict:
    """
    Restore strict L1-L4 Cross-Layer Mechanistic Evolution Audit on held-out audit3_int_idx (16/task = 48 imgs):
      - L1 Continuation: upstream trigger reuse + downstream activation FVU_cont <= 0.05
      - L2 Homologous Refinement: P(g_u>0 | g_v>0) >= 0.80 AND CausalDrop(u->v) >= 0.15 (+ offline H^32 radial diagnostic)
      - L3 Cross-Capability Routed Dependency: VJP causal attribution / CausalDrop >= 0.15 across frozen CLIP transport
      - L4 True Independent Birth: deep residual + Exp_up(v) < 0.15 (>=85% retention under full upstream expert zeroing)
                                   + max_all_u VJP_attr < 0.15 + max CausalDrop < 0.15
    """
    from mhron60_common import lorentz_radius
    from capability_lorentz_net import safe_signed_scale

    L = net.num_layers
    C = net.c_per_layer
    T = len(TASKS_3)
    trans_params = _extract_cap_transport_params(wrapper)
    active_list = list(cap_res["active_instances_sorted"])
    active_set = set(active_list)
    tot_energy_lc = cap_res["cap_energy_tlc"].sum(dim=0)

    layer_med_e = []
    for loc_l in range(L):
        vals = [float(tot_energy_lc[loc_l, c].item()) for c in range(C) if (loc_l, c) in active_set]
        layer_med_e.append(float(np.median(vals)) if vals else 0.0)

    int_idx = _select_balanced_audit_idx(splits["audit3_int_idx"], per_task=16, n_tasks=T)
    N_int = int(int_idx.numel())
    experts_zero = {
        k: (torch.zeros_like(v) if isinstance(v, torch.Tensor) else v)
        for k, v in experts.items()
    }

    z_all, _ = net.encode_all_capabilities()
    rad_all = lorentz_radius(z_all).cpu()  # [L*C]

    # Accumulators for L4 Exp_up(v)
    exp_ratio_sum = torch.zeros((L, C), device=device, dtype=torch.float64)
    exp_act_cnt = torch.zeros((L, C), device=device, dtype=torch.float64)
    deep_res_num = torch.zeros((L, C), device=device, dtype=torch.float64)
    deep_res_den = torch.zeros((L, C), device=device, dtype=torch.float64)

    # Accumulators per transition loc_l in 0..L-2 over candidate edges [C_dst, C_src]
    vjp_num = [torch.zeros((C, C), device=device, dtype=torch.float64) for _ in range(L - 1)]
    vjp_den = [torch.zeros(C, device=device, dtype=torch.float64) for _ in range(L - 1)]
    g_v_cnt = [torch.zeros(C, device=device, dtype=torch.float64) for _ in range(L - 1)]
    g_uv_cnt = [torch.zeros((C, C), device=device, dtype=torch.float64) for _ in range(L - 1)]
    drop_num = [torch.zeros((C, C), device=device, dtype=torch.float64) for _ in range(L - 1)]
    drop_den = [torch.zeros(C, device=device, dtype=torch.float64) for _ in range(L - 1)]
    l1_err_num = [torch.zeros((C, C), device=device, dtype=torch.float64) for _ in range(L - 1)]
    l1_err_den = [torch.zeros(C, device=device, dtype=torch.float64) for _ in range(L - 1)]
    l1_real_den = [torch.zeros(C, device=device, dtype=torch.float64) for _ in range(L - 1)]

    for p0 in range(0, N_int, 12):
        p1 = min(N_int, p0 + 12)
        b_cur = p1 - p0
        n_tok = b_cur * 197
        hb4_b = probe["hb4"][:, int_idx[p0:p1]].to(device)
        traj_t = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        traj_0 = run_expert_trajectories(wrapper, hb4_b, experts_zero, return_counterfactual=False)

        out_real_layers = []
        for loc_l, gs in enumerate(net.layer_indices):
            bank = net.banks[loc_l]
            out_t = bank.forward_layer(traj_t["h_ln2"][gs].reshape(T, n_tok, 768))
            out_0 = bank.forward_layer(traj_0["h_ln2"][gs].reshape(T, n_tok, 768))
            out_real_layers.append(out_t)

            r_t = out_t["r_cap"].float()  # [T, n_tok, C]
            r_0 = out_0["r_cap"].float()  # [T, n_tok, C]
            act_m = (out_t["g_hard"] > 0.5)  # [T, n_tok, C]
            ratio = (torch.minimum(r_0, r_t) / (r_t + 1e-8)) * act_m.float()
            exp_ratio_sum[loc_l] += ratio.sum(dim=(0, 1)).double()
            exp_act_cnt[loc_l] += act_m.float().sum(dim=(0, 1)).double()
            del out_0

        for loc_l in range(L - 1):
            if not net.is_adjacent_transition(loc_l):
                continue
            gs = net.layer_indices[loc_l]
            tp = trans_params[gs]
            bank_src, bank_dst = net.banks[loc_l], net.banks[loc_l + 1]
            q_src, q_dst = bank_src.q_max, bank_dst.q_max
            out_s, out_d = out_real_layers[loc_l], out_real_layers[loc_l + 1]

            # Exact physical CLIP transport of each upstream capability output Y_{loc_l, u}
            w_src = (out_s["g_cap"].unsqueeze(-1) * out_s["ca"]).view(T * b_cur, 197, C, q_src)
            Y_src = torch.einsum("bncq,cqd->bncd", w_src.float(), out_s["D_hat"].float())
            T_Y = net.flow.transport_capability_outputs(
                Y_src,
                traj_t["attn_w"][gs].reshape(T * b_cur, 12, 197, 197),
                traj_t["std_ln1"][gs].reshape(T * b_cur, 197, 1),
                traj_t["std_ln2"][gs].reshape(T * b_cur, 197, 1),
                float(bank_dst.h_bar_rms.item()),
                tp["ln1_w"], tp["ov_h"], tp["ls1_w"],
            )  # [T*n_tok, C_src, 768]
            T_Y_phys = T_Y / safe_signed_scale(bank_dst.ln2_w, 1e-6).view(1, 1, 768)

            E_eff_dst = bank_dst.effective_read_vectors()  # [C_dst, q_dst, 768]
            E_hat_dst = E_eff_dst - E_eff_dst.mean(dim=-1, keepdim=True)
            th_dst_all = bank_dst.theta.view(1, C, q_dst)
            h_cf_tilde = bank_dst.calibrate_h_tilde(traj_t["h_cf_next"][gs].reshape(T * n_tok, 768))
            pre_cf_all = (torch.matmul(h_cf_tilde, E_eff_dst.view(bank_dst.M_tot, 768).T) + bank_dst.b_enc.view(1, -1)).view(T * n_tok, C, q_dst)
            pre_real_all = out_d["u"].reshape(T * n_tok, C, q_dst).float()
            a_real_all = out_d["a"].reshape(T * n_tok, C, q_dst).float()
            s_act_dst = (bank_dst.s.abs() > bank_dst.eps_s).any(dim=0)  # [C_dst, q_dst]
            is_diff_dst = (bank_dst.rw_mode == "differential")

            if is_diff_dst:
                E_ref_eff_dst = bank_dst.effective_ref_read_vectors()
                E_ref_hat_dst = E_ref_eff_dst - E_ref_eff_dst.mean(dim=-1, keepdim=True)
                pre_ref_cf_all = (torch.matmul(h_cf_tilde, E_ref_eff_dst.view(bank_dst.M_tot, 768).T) + bank_dst.b_ref.view(1, -1)).view(T * n_tok, C, q_dst)
                pre_ref_real_all = out_d["u_ref"].reshape(T * n_tok, C, q_dst).float()
                lam_dst_all = bank_dst.lam_diff.float().clamp(0.0, 1.5).view(1, C, q_dst)
                delta_cf_all = native_gelu(pre_cf_all) - lam_dst_all * native_gelu(pre_ref_cf_all)
                a_cf_all = delta_cf_all * (delta_cf_all.abs() > th_dst_all).float()
                dpre_B, dpre_ref_B = net.flow.apply_routed_dual_read_transport(B_list[loc_l], T_Y, E_hat_dst, E_ref_hat_dst)
                delta_B = native_gelu(pre_cf_all + dpre_B) - lam_dst_all * native_gelu(pre_ref_cf_all + dpre_ref_B)
                da_B = (delta_B * (delta_B.abs() > th_dst_all).float() - a_cf_all) * s_act_dst.unsqueeze(0).float()
            else:
                E_ref_eff_dst, E_ref_hat_dst, pre_ref_cf_all, pre_ref_real_all, lam_dst_all = None, None, None, None, None
                # Deep residual energy after subtracting B_l routed flow prediction
                a_cf_all = native_gelu(pre_cf_all) * (pre_cf_all > th_dst_all).float()
                dpre_B = net.flow.apply_routed_read_transport(B_list[loc_l], T_Y, E_hat_dst)
                u_B = pre_cf_all + dpre_B
                da_B = (native_gelu(u_B) * (u_B > th_dst_all).float() - a_cf_all) * s_act_dst.unsqueeze(0).float()
            da_true_all = (a_real_all - a_cf_all) * s_act_dst.unsqueeze(0).float()
            deep_res_num[loc_l + 1] += ((da_true_all - da_B) ** 2).sum(dim=(0, 2)).double()
            deep_res_den[loc_l + 1] += ((a_real_all * s_act_dst.unsqueeze(0).float()) ** 2).sum(dim=(0, 2)).double()
            del w_src, Y_src, T_Y

            # Joint active co-activation P(g_u>0 | g_v>0) across ALL (u, v)
            g_s = (out_s["g_hard"].reshape(T * n_tok, C) > 0.5).float()  # [N, C]
            g_d = (out_d["g_hard"].reshape(T * n_tok, C) > 0.5).float()  # [N, C]
            g_v_cnt[loc_l] += g_d.sum(dim=0).double()
            g_uv_cnt[loc_l] += torch.matmul(g_d.T, g_s).double()  # [C_dst, C_src]

            r_real_all = out_d["r_cap"].reshape(T * n_tok, C).float()
            inv_sq_q = 1.0 / math.sqrt(float(q_dst))

            for v in range(C):
                if (loc_l + 1, v) not in active_set:
                    continue
                s_mask_v = s_act_dst[v].unsqueeze(0).float()  # [1, q_dst]
                th_v = bank_dst.theta[v].view(1, 1, q_dst)
                pre_real_v = pre_real_all[:, v, :]  # [N, q_dst]
                pre_cf_v = pre_cf_all[:, v, :]      # [N, q_dst]
                a_real_v = a_real_all[:, v, :] * s_mask_v  # [N, q_dst]
                r_real_v = r_real_all[:, v]         # [N]
                gd_v = (g_d[:, v] > 0.5)            # [N]

                # Exact physical VJP perturbation across ALL 64 upstream u
                dpre_all_u = torch.matmul(T_Y_phys, E_eff_dst[v].T)  # [N, C_src, q_dst]
                dpre_true_v = (pre_real_v - pre_cf_v) * s_mask_v
                if is_diff_dst:
                    pre_ref_real_v = pre_ref_real_all[:, v, :]
                    pre_ref_cf_v = pre_ref_cf_all[:, v, :]
                    lam_v = lam_dst_all[:, v, :]  # [1, q_dst]
                    th_v_2d = th_v.squeeze(1)     # [1, q_dst]
                    dpre_ref_all_u = torch.matmul(T_Y_phys, E_ref_eff_dst[v].T)  # [N, C_src, q_dst]
                    dpre_ref_true_v = (pre_ref_real_v - pre_ref_cf_v) * s_mask_v
                    delta_real_v = native_gelu(pre_real_v) - lam_v * native_gelu(pre_ref_real_v)
                    delta_cf_v = native_gelu(pre_cf_v) - lam_v * native_gelu(pre_ref_cf_v)
                    m_uv = s_mask_v.unsqueeze(1) * ((delta_real_v.abs() > th_v_2d) | (delta_cf_v.abs() > th_v_2d)).unsqueeze(1).float()
                    vjp_num[loc_l][v] += (((dpre_all_u ** 2) + (lam_v.unsqueeze(1) ** 2) * (dpre_ref_all_u ** 2)) * m_uv).sum(dim=(0, 2)).double()
                    vjp_den[loc_l][v] += float(((dpre_true_v ** 2) + (lam_v ** 2) * (dpre_ref_true_v ** 2)).sum().item())
                else:
                    m_uv = s_mask_v.unsqueeze(1) * ((pre_real_v.unsqueeze(1) > th_v) | (pre_cf_v.unsqueeze(1) > th_v)).float()
                    vjp_num[loc_l][v] += ((dpre_all_u * m_uv) ** 2).sum(dim=(0, 2)).double()
                    vjp_den[loc_l][v] += float((dpre_true_v ** 2).sum().item())

                # Exact causal drop (ablating u from real) & L1 continuation delta error across ALL active u
                # Process C_src=64 in chunks of 16 to bound peak temp memory
                a_cf_v = a_cf_all[:, v, :] * s_mask_v
                da_true_v = a_real_v - a_cf_v
                act_gd_sum = float((r_real_v[gd_v]).sum().item())
                da_true_v_sq = float((da_true_v ** 2).sum().item())
                a_real_v_sq = float((a_real_v ** 2).sum().item())
                drop_den[loc_l][v] += act_gd_sum
                l1_err_den[loc_l][v] += da_true_v_sq
                l1_real_den[loc_l][v] += a_real_v_sq

                for u0 in range(0, C, 16):
                    u1 = min(C, u0 + 16)
                    dp_sub = dpre_all_u[:, u0:u1, :]  # [N, cu, q_dst]
                    if is_diff_dst:
                        dp_ref_sub = dpre_ref_all_u[:, u0:u1, :]
                        delta_ab = native_gelu(pre_real_v.unsqueeze(1) - dp_sub) - lam_v.unsqueeze(1) * native_gelu(pre_ref_real_v.unsqueeze(1) - dp_ref_sub)
                        a_ab = delta_ab * (delta_ab.abs() > th_v).float()
                        delta_cont = native_gelu(pre_cf_v.unsqueeze(1) + dp_sub) - lam_v.unsqueeze(1) * native_gelu(pre_ref_cf_v.unsqueeze(1) + dp_ref_sub)
                        a_cont = delta_cont * (delta_cont.abs() > th_v).float() * s_mask_v.unsqueeze(1)
                    else:
                        # Zeroing upstream u: pre_ab = pre_real_v - dpre_u
                        u_ab = pre_real_v.unsqueeze(1) - dp_sub
                        a_ab = native_gelu(u_ab) * (u_ab > th_v).float()
                        u_cont = pre_cf_v.unsqueeze(1) + dp_sub
                        a_cont = native_gelu(u_cont) * (u_cont > th_v).float() * s_mask_v.unsqueeze(1)
                    r_ab = a_ab.abs().sum(dim=-1) * inv_sq_q  # [N, cu]
                    if int(gd_v.sum().item()) > 0:
                        diff_r = (r_real_v[gd_v].unsqueeze(1) - r_ab[gd_v]).clamp_min(0.0)
                        drop_num[loc_l][v, u0:u1] += diff_r.sum(dim=0).double()
                    # L1 Continuation: u alone explains >=95% of upstream-driven delta (da_true_v = a_real_v - a_cf_v)
                    da_cont = a_cont - a_cf_v.unsqueeze(1)
                    l1_err_num[loc_l][v, u0:u1] += ((da_true_v.unsqueeze(1) - da_cont) ** 2).sum(dim=(0, 2)).double()
                if is_diff_dst:
                    del dpre_ref_all_u
                del dpre_all_u

        del traj_t, traj_0, hb4_b, out_real_layers

    # Aggregate L1-L4 node & edge statistics
    node_records = []
    class_counts = {
        "b5_root": 0,
        "L1_continuation": 0,
        "L2_refinement": 0,
        "L3_routed_dependent": 0,
        "L4_independent_birth": 0,
        "unverified_candidate": 0,
    }
    l2_radial_consistent_cnt = 0
    l2_edge_total = 0
    l3_cross_family_edges = 0
    l3_same_family_edges = 0

    for (loc_l, cid) in active_list:
        e_node = float(tot_energy_lc[loc_l, cid].item())
        exp_cnt = float(exp_act_cnt[loc_l, cid].clamp_min(1.0).item())
        exp_up = 1.0 - float((exp_ratio_sum[loc_l, cid] / exp_cnt).item()) if float(exp_act_cnt[loc_l, cid].item()) > 0 else 1.0
        exp_up = max(0.0, min(1.0, exp_up))

        if loc_l == 0:
            class_counts["b5_root"] += 1
            node_records.append({
                "loc_l": loc_l, "cap_id": cid, "l1_l4_class": "b5_root",
                "exp_up": round(exp_up, 4), "max_vjp": 0.0, "max_causal_drop": 0.0,
            })
            continue

        tl = loc_l - 1
        den_res = float(deep_res_den[loc_l, cid].clamp_min(1e-12).item())
        deep_res_frac = float(deep_res_num[loc_l, cid].item()) / den_res

        v_den = float(vjp_den[tl][cid].clamp_min(1e-12).item())
        vjp_vec = torch.sqrt((vjp_num[tl][cid] / v_den).clamp_min(0.0))  # [C_src]
        gv_c = float(g_v_cnt[tl][cid].clamp_min(1.0).item())
        cond_vec = g_uv_cnt[tl][cid] / gv_c  # P(g_u>0 | g_v>0)
        dr_den = float(drop_den[tl][cid].clamp_min(1e-12).item())
        drop_vec = drop_num[tl][cid] / dr_den
        l1_den = float(l1_err_den[tl][cid].clamp_min(1e-12).item())
        l1_r_den = float(l1_real_den[tl][cid].clamp_min(1e-12).item())
        has_nontrivial_delta = (float(l1_err_den[tl][cid].item()) / l1_r_den) >= 0.05
        fvu_cont_vec = l1_err_num[tl][cid] / l1_den

        act_src_ids = [u for u in range(C) if (tl, u) in active_set]
        best_l1_u, best_l1_fvu = None, 999.0
        best_l2_u, best_l2_drop = None, -1.0
        best_vjp_u, max_vjp = None, 0.0
        best_drop_u, max_drop = None, 0.0

        fam_v = node_to_family.get((loc_l, cid), -1)
        r_v = float(rad_all[loc_l * C + cid].item())

        for u in act_src_ids:
            vjp_u = float(vjp_vec[u].item())
            cond_u = float(cond_vec[u].item())
            drop_u = float(drop_vec[u].item())
            fvu_u = float(fvu_cont_vec[u].item())
            if vjp_u > max_vjp:
                max_vjp, best_vjp_u = vjp_u, u
            if drop_u > max_drop:
                max_drop, best_drop_u = drop_u, u
            if has_nontrivial_delta and fvu_u <= 0.05 and cond_u >= 0.80 and fvu_u < best_l1_fvu:
                best_l1_u, best_l1_fvu = u, fvu_u
            if cond_u >= 0.80 and drop_u >= 0.15:
                l2_edge_total += 1
                if r_v > float(rad_all[tl * C + u].item()):
                    l2_radial_consistent_cnt += 1
                if drop_u > best_l2_drop:
                    best_l2_u, best_l2_drop = u, drop_u
            if max(vjp_u, drop_u) >= 0.15:
                fam_u = node_to_family.get((tl, u), -2)
                if fam_u != fam_v:
                    l3_cross_family_edges += 1
                else:
                    l3_same_family_edges += 1

        if best_l1_u is not None:
            cls_label = "L1_continuation"
        elif best_l2_u is not None:
            cls_label = "L2_refinement"
        elif max(max_vjp, max_drop) >= 0.15:
            cls_label = "L3_routed_dependent"
        elif (e_node >= 0.10 * layer_med_e[loc_l] and deep_res_frac > 0.05) and (exp_up < 0.15) and (max_vjp < 0.15) and (max_drop < 0.15):
            cls_label = "L4_independent_birth"
        else:
            cls_label = "unverified_candidate"

        class_counts[cls_label] += 1
        node_records.append({
            "loc_l": loc_l,
            "block": f"B{DEFAULT_BLOCKS[net.layer_indices[loc_l]]+1}",
            "cap_id": cid,
            "l1_l4_class": cls_label,
            "exp_up": round(exp_up, 4),
            "retention_under_zero_up": round(1.0 - exp_up, 4),
            "deep_res_frac": round(deep_res_frac, 4),
            "max_vjp": round(max_vjp, 4),
            "max_causal_drop": round(max_drop, 4),
            "best_l1_fvu": round(best_l1_fvu, 4) if best_l1_u is not None else None,
        })

    deep_nodes = [r for r in node_records if r["loc_l"] >= 1]
    l4_nodes = [r for r in deep_nodes if r["l1_l4_class"] == "L4_independent_birth"]
    unv_nodes = [r for r in deep_nodes if r["l1_l4_class"] == "unverified_candidate"]

    return {
        "n_audit_images": N_int,
        "node_class_counts": class_counts,
        "l2_homologous_edges": l2_edge_total,
        "l2_offline_hyp_radial_consistent_frac": round(l2_radial_consistent_cnt / max(1, l2_edge_total), 4),
        "l3_strong_vjp_or_drop_edges": {
            "cross_family": l3_cross_family_edges,
            "same_family": l3_same_family_edges,
        },
        "l4_mean_retention_under_zero_up": round(float(np.mean([r["retention_under_zero_up"] for r in l4_nodes])), 4) if l4_nodes else None,
        "deep_mean_exp_up": round(float(np.mean([r["exp_up"] for r in deep_nodes])), 4) if deep_nodes else None,
        "unverified_candidate_count": len(unv_nodes),
        "sample_l4_nodes": l4_nodes[:12],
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

    sel_idx = _select_balanced_audit_idx(splits["audit3_sel_idx"], per_task=16, n_tasks=T)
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
            is_diff_dst = (bank_dst.rw_mode == "differential")
            if is_diff_dst:
                E_ref_eff_dst = bank_dst.effective_ref_read_vectors()
                E_ref_hat_dst = E_ref_eff_dst - E_ref_eff_dst.mean(dim=-1, keepdim=True)
                pre_ref_cf = (torch.matmul(h_cf_tilde, E_ref_eff_dst.view(bank_dst.M_tot, 768).T) + bank_dst.b_ref.view(1, -1)).view(T * n_tok, C, q_dst)
                lam_dst = bank_dst.lam_diff.float().clamp(0.0, 1.5).view(1, C, q_dst)
                delta_cf = native_gelu(pre_cf) - lam_dst * native_gelu(pre_ref_cf)
                a_cf = delta_cf * (delta_cf.abs() > th_dst).float()
            else:
                E_ref_hat_dst, pre_ref_cf, lam_dst = None, None, None
                a_cf = native_gelu(pre_cf) * (pre_cf > th_dst).float()
            a_real_d = out_d["a"].reshape(T * n_tok, C, q_dst)
            s_act_dst = (bank_dst.s.abs() > bank_dst.eps_s).any(dim=0).unsqueeze(0).float()
            da_true = (a_real_d - a_cf) * s_act_dst

            if is_diff_dst:
                dpre_hat, dpre_ref_hat = net.flow.apply_routed_dual_read_transport(B_list[loc_l], T_Y, E_hat_dst, E_ref_hat_dst)
                delta_hat = native_gelu(pre_cf + dpre_hat) - lam_dst * native_gelu(pre_ref_cf + dpre_ref_hat)
                da_hat = (delta_hat * (delta_hat.abs() > th_dst).float() - a_cf) * s_act_dst
            else:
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
                if is_diff_dst:
                    dpre_sh, dpre_ref_sh = net.flow.apply_routed_dual_read_transport(B_list[loc_l][:, perm_bank[loc_l][s_i]], T_Y, E_hat_dst, E_ref_hat_dst)
                    delta_sh = native_gelu(pre_cf + dpre_sh) - lam_dst * native_gelu(pre_ref_cf + dpre_ref_sh)
                    da_sh = (delta_sh * (delta_sh.abs() > th_dst).float() - a_cf) * s_act_dst
                else:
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

    node_to_family = {active_list[idx_n]: comm_ids[idx_n] for idx_n in range(n_act)}
    l1_l4_res = run_true_l1_l4_audit(
        net=net, splits=splits, wrapper=wrapper, probe=probe, experts=experts,
        cap_res=cap_res, B_list=B_list, node_to_family=node_to_family, device=device,
    )

    return {
        "n_shuffles": n_shuf,
        "overall_fvu_act": round(overall_real, 6),
        "overall_fvu_act_shuffled_B": round(overall_shuf, 6),
        "shuffle_B_degradation_act": round(overall_shuf - overall_real, 6),
        "per_transition": per_trans,
        "true_l1_l4_audit": l1_l4_res,
        "exploratory_routing_dag": {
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
            "n_unexplained_routing_candidates": node_class_counts["newborn"],
            "n_evolved_nodes": node_class_counts["evolved"],
            "n_cross_task_shared_families": sum(1 for r in families_list if r["is_cross_task_shared"]),
            "coverage_milestones": {"N_50_families": f_50, "N_80_families": f_80, "N_90_families": f_90},
            "top_families": [{k: v for k, v in f.items() if k != "energy_val"} for f in families_list[:30]],
        },
        "ablated_families": abl_rows,
        "logit_shift_cos_matrix": np.round(logit_cos_mat, 4).tolist(),
        "logit_shift_cos_stats": _offdiag_stats(logit_cos_mat),
    }


def make_figure(out_png: str, audit1: dict, cap_res: dict, audit2: dict, audit3: dict, baseline: Optional[dict] = None, data_mode: str = "v71_d") -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.6, "axes.titleweight": "bold", "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.6), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.32, top=0.90, bottom=0.08, left=0.10, right=0.97)
    is_v73 = (data_mode == "v73_diff")
    is_v72 = (data_mode == "v72_expr")
    is_e = (data_mode == "v71_e_taskfocus")
    use_indom = is_e or is_v72 or is_v73
    cur_tag = "7.3 Diff" if is_v73 else ("7.2 Expr" if is_v72 else ("7.1 Exp E (75/25)" if is_e else "7.1 Exp D"))
    base_tag = "7.2 Expr: Cars In-Dom" if is_v73 else ("7.1 Exp D: Cars Pooled" if use_indom else "7.0 Baseline: Cars FVU")
    base_bar = "MHRON 7.2 Expr" if is_v73 else ("MHRON 7.1 Exp D" if use_indom else "MHRON 7.0 Baseline")

    # Panel A: Per-Layer Cars & 3-Task FVU (In-Domain if Exp E / 7.2 / 7.3 else Pooled, plus Baseline Cars FVU)
    ax1 = axes[0, 0]
    layers = audit1["in_domain_per_layer"] if (use_indom and "in_domain_per_layer" in audit1) else audit1["per_layer"]
    xl = np.arange(len(layers))
    blocks_lbl = [r["block"] for r in layers]
    cars_cur = [r["fvu_by_task"]["Cars"] for r in layers]
    dtd_cur = [r["fvu_by_task"]["DTD"] for r in layers]
    mnist_cur = [r["fvu_by_task"]["MNIST"] for r in layers]
    fvu_sfx = "In-Dom" if (use_indom and "in_domain_per_layer" in audit1) else "FVU"
    ax1.plot(xl, dtd_cur, marker="o", linewidth=2.0, color="#1b9e77", label=f"{cur_tag}: DTD {fvu_sfx}")
    ax1.plot(xl, cars_cur, marker="s", linewidth=2.4, color="#d95f02", label=f"{cur_tag}: Cars {fvu_sfx}")
    ax1.plot(xl, mnist_cur, marker="^", linewidth=2.0, color="#7570b3", label=f"{cur_tag}: MNIST {fvu_sfx}")
    if baseline and "audit1_rw_and_real_clip" in baseline:
        b_a1 = baseline["audit1_rw_and_real_clip"]
        b_layers = b_a1["in_domain_per_layer"] if (is_v73 and "in_domain_per_layer" in b_a1) else b_a1["per_layer"]
        cars_b = [r["fvu_by_task"]["Cars"] for r in b_layers]
        ax1.plot(xl, cars_b, marker="s", linewidth=1.8, linestyle="--", color="#e6ab02", alpha=0.9, label=base_tag)
    ax1.set_xticks(xl)
    ax1.set_xticklabels(blocks_lbl)
    ax1.set_ylabel("Held-Out RW Reconstruction FVU")
    if (is_v72 or is_v73) and "in_domain_mean_fvu_all" in audit1:
        fvu_title_line = (
            f"{audit1.get('split_key','val_b_fp')}: InDom={audit1['in_domain_mean_fvu_all']:.4f}/{audit1['in_domain_max_fvu_all']:.4f} "
            f"| Off={audit1['offdiag_mean_fvu_all']:.4f} | L0_u={audit1['mean_l0_used_all']:.1f} | C={cap_res['C_active_total']}/{cap_res['N_cap']}"
        )
    elif is_e and "in_domain_mean_fvu_all" in audit1:
        fvu_title_line = (
            f"InDom Mean={audit1['in_domain_mean_fvu_all']:.4f} Max={audit1['in_domain_max_fvu_all']:.4f} | "
            f"Pooled Mean={audit1['mean_fvu_all']:.4f} | C_act={cap_res['C_active_total']}/{cap_res['N_cap']}"
        )
    else:
        fvu_title_line = f"Mean FVU={audit1['mean_fvu_all']:.4f} | Max FVU={audit1['max_fvu_all']:.4f} | C_act={cap_res['C_active_total']}/{cap_res['N_cap']}"
    ax1.set_title(f"A. Per-Layer Held-Out RW FVU (Cars & 3-Task Balance)\n{fvu_title_line}")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Real CLIP Dev Accuracy (6,189 imgs) + Cars 196-Class Accuracy Distribution
    ax2 = axes[0, 1]
    t_names = ["DTD (375)", "Cars (814)", "MNIST (5000)", "Macro Avg"]
    t_keys = ["DTD", "Cars", "MNIST", "macro"]
    nat_vals = [audit1["native_acc_pp"][k] for k in t_keys]
    cap_vals = [audit1["capability_consecutive_acc_pp"][k] for k in t_keys]
    xb = np.arange(len(t_keys))
    w = 0.25
    ax2.bar(xb - w, nat_vals, width=w, color="#4d4d4d", label="Native Phase 0 Expert")
    if baseline and "audit1_rw_and_real_clip" in baseline:
        v_b_vals = [baseline["audit1_rw_and_real_clip"]["capability_consecutive_acc_pp"][k] for k in t_keys]
        ax2.bar(xb, v_b_vals, width=w, color="#fdae61", label=base_bar)
        ax2.bar(xb + w, cap_vals, width=w, color="#2b83ba", label=f"MHRON {cur_tag}")
    else:
        ax2.bar(xb + w * 0.5, cap_vals, width=w, color="#2b83ba", label=f"MHRON {cur_tag}")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(t_names)
    ax2.set_ylim(55.0, 104.0)
    ax2.set_ylabel("Real CLIP Dev Accuracy (%)")
    cc_d = audit1["cars_196_class_distribution"]["capability"]
    ax2.set_title(
        f"B. Real CLIP Dev 8-Layer Consecutive Acc & Cars 196-Class Stability\n"
        f"Cars={audit1['capability_consecutive_acc_pp']['Cars']:.2f}% (Native={audit1['native_acc_pp']['Cars']:.2f}%) | "
        f"Cars196 med={cc_d['median_class_acc_pp']:.1f}% std={cc_d['std_class_acc_pp']:.1f}%"
    )
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: True L1-L4 Cross-Layer Evolution Audit & 7-Transition Routing
    ax3 = axes[1, 0]
    l4_info = audit3["true_l1_l4_audit"]["node_class_counts"]
    pts = audit3["per_transition"]
    xt = np.arange(len(pts))
    f_r = [p["fvu_act"] for p in pts]
    f_s = [p["fvu_act_shuffled_B"] for p in pts]
    neff = [p["N_eff_parents"] for p in pts]
    ax3.plot(xt, f_r, marker="o", linewidth=2.2, color="#2b5c8f", label="Real Flow B_l FVU")
    ax3.plot(xt, f_s, marker="s", linewidth=2.0, linestyle="--", color="#d73027", label="8-Shuffled B_l FVU")
    ax3.set_xticks(xt)
    ax3.set_xticklabels([p["transition"] for p in pts], rotation=20)
    ax3.set_ylabel("Next-Layer Counterfactual FVU")
    ax3_r = ax3.twinx()
    ax3_r.bar(xt, neff, width=0.35, alpha=0.25, color="#e66101", label="Effective Parent Count N_eff")
    ax3_r.set_ylabel("Effective Parent Count N_eff", color="#e66101")
    ax3.set_title(
        f"C. Cross-Layer Flow & True L1-L4 Audit (Deg={audit3['shuffle_B_degradation_act']:+.4f})\n"
        f"L1={l4_info['L1_continuation']} L2={l4_info['L2_refinement']} L3={l4_info['L3_routed_dependent']} "
        f"L4={l4_info['L4_independent_birth']} Unv={l4_info['unverified_candidate']} | CV={audit2['cross_view_A_vs_B_func_spearman']:.3f}"
    )
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)
    ax3.grid(True, linestyle="--", alpha=0.35)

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
    fm = audit3["capability_families"]
    ax4.set_title(
        f"D. Top-12 Families Real CLIP Dev Ablations (Q={fm['modularity_Q']:.2f}, Fam={fm['n_families_total']})\n"
        f"12x12 Logit-Shift |cos| med={lcos['median_abs']:.3f}, <0.25={100*lcos['frac_lt_025']:.1f}%"
    )
    ax4.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax4.grid(axis="x", linestyle="--", alpha=0.35)

    suptitle_str = (
        f"MHRON 7.3 Unified Differential RW + Functional Seed + Terminal Fidelity (alpha=0.25, H^{audit2['geom_dim']})"
        if is_v73
        else (
            f"MHRON 7.2 Expression Enhancement (q_max=48/64, Native LN2-Seed, L0_used, Delayed 300/900, alpha=0.25, H^{audit2['geom_dim']})"
            if is_v72
            else (
                f"MHRON 7.1 Experiment E (Task-Focused 75% Own + 25% Shared + L1-L4 Audit, H^{audit2['geom_dim']})"
                if is_e
                else f"MHRON 7.1 Experiment D (Data Coverage Fix + fp_refresh=50 + True L1-L4 Audit, H^{audit2['geom_dim']})"
            )
        )
    )
    fig.suptitle(suptitle_str, fontsize=13.0, fontweight="bold", y=0.97)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--data_mode", type=str, default="v71_d", choices=["v71_d", "v71_e_taskfocus", "v72_expr", "v73_diff", "v70_legacy"])
    parser.add_argument("--baseline_json", type=str, default="")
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

    is_v73 = (args.data_mode == "v73_diff")
    is_v72 = (args.data_mode == "v72_expr")
    is_e = (args.data_mode == "v71_e_taskfocus")
    is_v71 = args.data_mode in ("v71_d", "v71_e_taskfocus", "v72_expr", "v73_diff")
    if is_v71:
        probe = build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, device=device, seed=args.seed)
        splits = {
            "val_a_fp": build_dual_view_cpu_h_ln2(wrapper, probe, experts, "val_a_fp", device, net.layer_indices, batch_imgs=24),
            "val_b_fp": build_dual_view_cpu_h_ln2(wrapper, probe, experts, "val_b_fp", device, net.layer_indices, batch_imgs=24),
            "train_fp_a": build_dual_view_cpu_h_ln2(wrapper, probe, experts, "train_fp_a", device, net.layer_indices, batch_imgs=24),
            "train_fp_b": build_dual_view_cpu_h_ln2(wrapper, probe, experts, "train_fp_b", device, net.layer_indices, batch_imgs=24),
            "audit3_sel_idx": probe["audit3_sel"],
            "audit3_int_idx": probe["audit3_int"],
        }
    else:
        probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device=device)
        splits = build_disjoint_fp_splits(
            wrapper, probe, experts, device=device, n_per_task=64, batch_imgs=24, seed=args.seed, layer_indices=net.layer_indices
        )

    primary_val_split = "val_b_fp" if ((is_v72 or is_v73) and "val_b_fp" in probe) else "val_idx"
    audit1, clip_pack = run_audit1_and_clip_eval(
        net, wrapper, heads, probe, experts, enc.val_preprocess, device=device,
        primary_val_split=primary_val_split, strict_fp32_clip=is_v73,
    )
    in_dom_s = f" in_dom_max={audit1['in_domain_max_fvu_all']:.5f}" if "in_domain_max_fvu_all" in audit1 else ""
    print(f"[Audit 1 DONE][{audit1.get('split_key','val_idx')}] consec_delta={audit1['consecutive_delta_macro_pp']:+.3f}pp Cars={audit1['capability_consecutive_acc_pp']['Cars']:.3f}% max_FVU={audit1['max_fvu_all']:.5f}{in_dom_s} L0_used={audit1['mean_l0_used_all']:.1f}", flush=True)
    cap_res = analyze_learned_capabilities_and_independence(net, splits, device=device, top_m_eval=24, seed=args.seed)
    audit2 = run_audit2_single_hyperbolic_geometry(net, splits, cap_res["active_instances_sorted"], device=device)
    print(f"[Audit 2 DONE] C_act={cap_res['C_active_total']}/{cap_res['N_cap']} H_r={audit2['heldout_val_spearman_r']:.4f} AUROC={audit2['heldout_val_auroc_p10_vs_far50']:.4f} CV_tr={audit2['cross_view_A_vs_B_func_spearman']:.4f} CV_val={audit2['heldout_cross_view_A_vs_B_func_spearman']:.4f}", flush=True)
    audit3 = run_audit3_capability_flow_and_ablations(
        net, splits, wrapper, probe, experts, clip_pack, cap_res, device=device, top_k_abl=12, seed=args.seed
    )
    l4_c = audit3["true_l1_l4_audit"]["node_class_counts"]
    print(f"[Audit 3 DONE] flow_fvu={audit3['overall_fvu_act']:.5f} shuf_deg={audit3['shuffle_B_degradation_act']:+.5f} families={audit3['capability_families']['n_families_total']} L1-L4={l4_c}", flush=True)

    del clip_pack
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_path = args.baseline_json.strip()
    if not base_path:
        if is_v73:
            base_path = "/root/autodl-tmp/mhron_v70/results_8layer_v72_expr/audit_mhron70_capability.json"
        elif is_e or is_v72:
            base_path = "/root/autodl-tmp/mhron_v70/results_8layer_v71_d/audit_mhron70_capability.json"
        else:
            base_path = "/root/autodl-tmp/mhron_v70/results_8layer_final/audit_mhron70_capability.json"
    baseline_data = None
    if base_path and os.path.exists(base_path):
        with open(base_path, "r", encoding="utf-8") as bf:
            baseline_data = json.load(bf)

    png_name = "mhron73_diff_overview.png" if is_v73 else ("mhron72_expr_overview.png" if is_v72 else ("mhron71_expE_overview.png" if is_e else "mhron71_expD_overview.png"))
    out_png = os.path.join(args.out_dir, png_name)
    make_figure(out_png, audit1, cap_res, audit2, audit3, baseline=baseline_data, data_mode=args.data_mode)

    cap_export = {
        k: v for k, v in cap_res.items()
        if k not in ("active_instances_sorted", "all_active_records", "cap_energy_tlc")
    }
    exp_label = (
        "MHRON_7.3_Differential_RW_Terminal_alpha025"
        if is_v73
        else (
            "MHRON_7.2_Expression_Enhancement_alpha025"
            if is_v72
            else (
                "MHRON_7.1_Experiment_E_taskfocus_75own_25cross"
                if is_e
                else ("MHRON_7.1_Experiment_D_data_coverage_and_fp_refresh_50" if is_v71 else "MHRON_7.0_Audit")
            )
        )
    )
    report = {
        "experiment_label": exp_label,
        "rw_mode": net.rw_mode,
        "data_mode": args.data_mode,
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(args.ckpt),
        "git_commit": get_git_commit(),
        "tf32_state": tf32_state,
        "layers": [f"B{DEFAULT_BLOCKS[x]+1}" for x in net.layer_indices],
        "diff_param_stats": _collect_diff_param_stats(net),
        "audit1_rw_and_real_clip": audit1,
        "learned_capabilities_and_independence": cap_export,
        "audit2_single_hyperbolic_geometry": audit2,
        "audit3_capability_flow_and_ablations": audit3,
        "audit4_status": "withdrawn_per_protocol_knn_r2_removed",
        "out_png": out_png,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(args.out_dir, "audit_mhron70_capability.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ip = cap_res["independence_proofs"]
    fm = audit3["capability_families"]
    tag_done = "Audit 7.3 Diff DONE" if is_v73 else ("Audit 7.2 Expr DONE" if is_v72 else ("Audit 7.1 ExpE DONE" if is_e else "Audit 7.1 ExpD DONE"))
    print(f"[3x3 FVU Mean Across Layers ({audit1.get('split_key','val_idx')})] {audit1['fvu_3x3_mean_across_layers']}", flush=True)
    print(
        f"[{tag_done}] consec_delta={audit1['consecutive_delta_macro_pp']:+.3f}pp (Cars={audit1['capability_consecutive_acc_pp']['Cars']:.2f}%) | "
        f"max_FVU={audit1['max_fvu_all']:.5f} mean_FVU={audit1['mean_fvu_all']:.5f}{in_dom_s} off_mean={audit1['offdiag_mean_fvu_all']:.5f} | "
        f"L0_used={audit1['mean_l0_used_all']:.1f} L0_eff={audit1['mean_l0_eff_all']:.1f} C_act={cap_res['C_active_total']}/{cap_res['N_cap']} | "
        f"Families={fm['n_families_total']} (Q={fm['modularity_Q']:.3f}) | True_L1_L4={l4_c} | "
        f"AUROC={audit2['heldout_val_auroc_p10_vs_far50']:.3f} CV_tr={audit2['cross_view_A_vs_B_func_spearman']:.3f} | "
        f"flow_shuf_deg={audit3['shuffle_B_degradation_act']:+.4f} logit_cos={audit3['logit_shift_cos_stats']['median_abs']} | "
        f"t={report['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
