"""MHRON V8.3 Frozen-7004e62 Targeted Diagnostics:
  - D2-Part A: Post-Hoc Forensic Anatomy of 4.1x L0 Expansion + Matched-L0 Pruning Sweep
  - D1:        5-Fold Stratified Factor-ID Holdout (Oracle-NNLS Ceiling + 5-Fold OOF + Strict Both-Enc-Dec Fold 0)
  - D2-Part B: Head-to-Head Output Coordinates (Packet vs Packet-L1 vs Canonical-Indexed c_prim vs Canonical-Keyed c_prim)
  - D3:        Direct Fingerprint Identifiability (SNR, Collisions, Sign-Flip, RKHS Ridge) + Post-Decoder Composition.

Strictly freezes 7004e62 (`stage2_v83` code & checkpoints untouched) and `test_dataset_loads == 0`.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR
from stage2_b5_b12 import REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import (
    TAU_A,
    TAU_H,
    compute_split_fingerprints_and_affinities_b5_b12,
    evaluate_space_split_b5_b12,
)
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu, log_origin_smooth
from stage2_final.g2_lorentz_space import assign_3x3_cells
from stage2_pre_ec.provenance_v82 import compute_transitive_stage_provenance, verify_four_way_split_isolation
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import ResBlock
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    load_experts,
    load_v71_probe,
)
from stage2_v83.step1_v83_microbasis_and_dataset import (
    _pick_stratified_sub_positions,
    collapse_alpha_to_unique_rw_slots,
    eval_unique_slots,
)
from stage2_v83.step2_v83_direct_upper_bound import (
    DirectUpperBoundModel,
    Entmax15STEFn,
    NonNegativeBlockHeads,
    evaluate_physical_rw_fvu,
)
from stage2_v83.step3_v83_g2_flow_and_decoder import V83FactorEncoder, V83NonNegativeFactorDecoder
from stage2_v83.step4_v83_blind_audit_and_73_families import evaluate_full_clip_rw_tasks
from stage2_v83_diag import B512_CACHE_DIR, BLOCKS_8, REPORTS_DIR, V83_ARTIFACTS_DIR, V83_CACHE_DIR, V83_REPORTS_DIR


class ReluSTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(z)
        return F.relu(z)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (z,) = ctx.saved_tensors
        return grad_out * torch.where(z > 0, torch.ones_like(z), torch.sigmoid(4.0 * z))


@torch.no_grad()
def evaluate_c_prim_physical_rw_fvu(
    pred_c_by_b: Dict[int, torch.Tensor],
    true_c_by_b: Dict[int, torch.Tensor],
    micro: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
    prune_eps: float = 1e-12,
) -> dict:
    """Execute physical primitive coefficients c_prim [N_b, P_l] directly on blind audit3_int hidden states."""
    fvus, cos_c, l0_preds, l0_trues, min_cs = [], [], [], [], []
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        h_b = h_aud_by_b[b].to(DEVICE)
        eps_tot = (eps0_rms ** 2) * float(len(h_b))
        r_u = bas["prim_r"].to(DEVICE)
        b_u = bas["prim_b"].to(DEVICE)
        tau_u = bas["prim_tau"].to(DEVICE)
        w_u = bas["prim_w"].to(DEVICE)
        a_u = torch.empty((len(h_b), bas["p_l_unique"]), device=DEVICE, dtype=torch.float32)
        for p0 in range(0, len(h_b), 4096):
            p1 = min(len(h_b), p0 + 4096)
            pre_c = F.linear(h_b[p0:p1], r_u, b_u)
            a_u[p0:p1] = pre_c * (pre_c > tau_u)
        del r_u, b_u, tau_u

        pc = pred_c_by_b[b].to(DEVICE)
        tc = true_c_by_b[b].to(DEVICE)
        min_cs.append(float(pc.min()))
        for idx in range(len(pc)):
            cp, ct = pc[idx], tc[idx]
            kp = cp.abs() > prune_eps
            kt = ct.abs() > prune_eps
            n_kp, n_kt = int(kp.sum().item()), int(kt.sum().item())
            l0_preds.append(n_kp)
            l0_trues.append(n_kt)
            yp = (a_u[:, kp] @ (w_u[kp] * cp[kp][:, None])) if n_kp > 0 else torch.zeros_like(h_b)
            yt = (a_u[:, kt] @ (w_u[kt] * ct[kt][:, None])) if n_kt > 0 else torch.zeros_like(h_b)
            fvu = float((yp - yt).square().sum(dtype=torch.float64)) / max(float(yt.square().sum(dtype=torch.float64)) + eps_tot, 1e-12)
            fvus.append(fvu)
            cos_c.append(float(F.cosine_similarity(cp.unsqueeze(0), ct.unsqueeze(0)).item()))
        del a_u, w_u
        torch.cuda.empty_cache()

    arr = np.array(fvus, dtype=np.float64)
    return {
        "n_evaluated": int(len(arr)),
        "rw_exec_fvu_mean": round(float(arr.mean()), 5),
        "rw_exec_fvu_median": round(float(np.median(arr)), 5),
        "rw_exec_fvu_p90": round(float(np.quantile(arr, 0.90)), 5),
        "rw_exec_pass_le_005": round(float((arr <= 0.05).mean()), 4),
        "rw_exec_pass_le_010": round(float((arr <= 0.10).mean()), 4),
        "rw_exec_pass_le_015": round(float((arr <= 0.15).mean()), 4),
        "prim_coeff_cos_mean": round(float(np.mean(cos_c)), 4),
        "pred_unique_prim_l0_mean": round(float(np.mean(l0_preds)), 1),
        "true_unique_prim_l0_mean": round(float(np.mean(l0_trues)), 1),
        "min_pred_c_global": float(min(min_cs)),
    }


def _decode_frozen_7004e62_variant(
    vdata: dict,
    pkey: str,
    op_mode: str,
    x_aud: torch.Tensor,
    s_aud: torch.Tensor,
    micro: dict,
    m_l_by_blk: Dict[int, int],
) -> Dict[int, torch.Tensor]:
    geom, dim = vdata["geometry"], int(vdata["lat_dim"])
    enc = V83FactorEncoder(geometry=geom, lat_dim=dim, op_mode=op_mode).to(DEVICE)
    dec = V83NonNegativeFactorDecoder(geometry=geom, lat_dim=dim, m_l_by_block=m_l_by_blk).to(DEVICE)
    enc.load_state_dict(vdata[pkey]["encoder"])
    dec.load_state_dict(vdata[pkey]["decoder"])
    enc.eval()
    dec.eval()
    with torch.no_grad():
        z = enc.encode(x_aud.to(DEVICE), s_aud.to(DEVICE))
        out = {}
        for b in BLOCKS_8:
            fids = torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long)
            out[b] = dec.forward_block(z[fids], b).cpu()
    return out


@torch.no_grad()
def run_d2_part_a_l0_anatomy(
    models_ckpt: dict,
    ub_ckpt: dict,
    fp_ab: dict,
    micro: dict,
    grams: dict,
    catalog: List[dict],
    h_aud_by_b: Dict[int, torch.Tensor],
    wrapper,
    heads: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    eps0_rms: float,
) -> dict:
    """Post-hoc forensic dissection of 4.1x L0 expansion + matched-L0 pruning sweep on frozen 7004e62 checkpoints."""
    t0 = time.time()
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    op_mode = str(models_ckpt["op_mode"])
    x_aud, s_aud = fp_ab["x_even_aud"], fp_ab["s_hat_aud"]

    preds_map = {
        "lorentz_64d_phase2": _decode_frozen_7004e62_variant(models_ckpt["variants"]["lorentz_64d"], "phase2_frozen", op_mode, x_aud, s_aud, micro, m_l_by_blk),
        "lorentz_64d_phase3": _decode_frozen_7004e62_variant(models_ckpt["variants"]["lorentz_64d"], "phase3_joint", op_mode, x_aud, s_aud, micro, m_l_by_blk),
        "lorentz_32d_phase3": _decode_frozen_7004e62_variant(models_ckpt["variants"]["lorentz_32d"], "phase3_joint", op_mode, x_aud, s_aud, micro, m_l_by_blk),
        "euclidean_64d_phase3": _decode_frozen_7004e62_variant(models_ckpt["variants"]["euclidean_64d"], "phase3_joint", op_mode, x_aud, s_aud, micro, m_l_by_blk),
    }
    ub_m = DirectUpperBoundModel("even", m_l_by_blk).to(DEVICE)
    ub_m.load_state_dict(ub_ckpt["even_state"])
    ub_m.eval()
    h_ub = ub_m.encode_hidden(x_aud.to(DEVICE), s_aud.to(DEVICE))
    preds_map["direct_even"] = {
        b: ub_m.decode_block_from_hidden(h_ub[torch.tensor(micro["fids_by_block"][b], device=DEVICE)], b).cpu()
        for b in BLOCKS_8
    }

    mass_decomp = {}
    for mname, pred_by_b in preds_map.items():
        own_fr, same_fr, cross_fr, top_off_cos = [], [], [], []
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            fids_b = micro["fids_by_block"][b]
            a_t = micro["alpha_true_by_block"][b].to(DEVICE)
            m_a = grams[("audit3_int", b)].to(DEVICE)
            pkt_own = torch.tensor([int(p["owner_fid"]) for p in bas["packets"]], device=DEVICE)
            pkt_task = torch.tensor([int(p["task_idx"]) for p in bas["packets"]], device=DEVICE)
            diag_m = m_a.diagonal().clamp_min(1e-12).sqrt()
            pa = pred_by_b[b].to(DEVICE)
            for pos, fid in enumerate(fids_b):
                t_idx = catalog[fid]["task_idx"]
                v = pa[pos]
                tot = float(v.sum().clamp_min(1e-12))
                own_m = pkt_own == fid
                same_m = (pkt_task == t_idx) & (~own_m)
                cross_m = pkt_task != t_idx
                own_fr.append(float(v[own_m].sum()) / tot)
                same_fr.append(float(v[same_m].sum()) / tot)
                cross_fr.append(float(v[cross_m].sum()) / tot)

                v_off = v.clone()
                v_off[own_m] = 0.0
                if float(v_off.max()) > 1e-12:
                    k_top = int(v_off.argmax())
                    yt = a_t[pos]
                    num = float((yt @ m_a[:, k_top]).abs())
                    den = float((yt @ m_a @ yt).clamp_min(1e-12).sqrt() * diag_m[k_top])
                    top_off_cos.append(num / max(den, 1e-12))
        mass_decomp[mname] = {
            "own_factor_packet_mass_frac": round(float(np.mean(own_fr)), 4),
            "same_task_other_factor_mass_frac": round(float(np.mean(same_fr)), 4),
            "cross_task_factor_mass_frac": round(float(np.mean(cross_fr)), 4),
            "top_off_support_packet_func_cos_mean": round(float(np.mean(top_off_cos)), 4),
        }

    # Pruning & Matched-True-L0 sweep on frozen Lorentz-64D Phase 3
    p3_pred = preds_map["lorentz_64d_phase3"]
    true_c_by_b = {}
    raw_c_by_b = {}
    k_true_by_b = {}
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        r_mat = bas["R_mat"].to(DEVICE)
        tc = micro["alpha_true_by_block"][b].to(DEVICE) @ r_mat.T
        pc = p3_pred[b].to(DEVICE) @ r_mat.T
        true_c_by_b[b] = tc.cpu()
        raw_c_by_b[b] = pc.cpu()
        k_true_by_b[b] = (tc.abs() > 1e-12).sum(dim=1).cpu()

    prune_sweep = []
    sweep_specs = [("rel_eta", e) for e in (1e-12, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2)] + [("topk_mult", m) for m in (2.0, 1.5, 1.0)]
    for kind, param in sweep_specs:
        pruned_c_by_b = {}
        clip_slots = {}
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            fids_b = micro["fids_by_block"][b]
            r_u = bas["prim_r"].to(DEVICE)
            b_u = bas["prim_b"].to(DEVICE)
            tau_u = bas["prim_tau"].to(DEVICE)
            w_u = bas["prim_w"].to(DEVICE)
            w_norm = w_u.norm(dim=1)
            pc = raw_c_by_b[b].to(DEVICE)
            e_mat = pc.abs() * w_norm[None, :]
            out_pc = torch.zeros_like(pc)
            if kind == "rel_eta":
                e_max = e_mat.max(dim=1, keepdim=True).values.clamp_min(1e-12)
                keep_m = e_mat > (float(param) * e_max)
                out_pc[keep_m] = pc[keep_m]
            else:
                kt_b = k_true_by_b[b]
                for i_r in range(len(pc)):
                    k_lim = max(1, int(round(float(param) * float(kt_b[i_r]))))
                    nnz = int((e_mat[i_r] > 1e-12).sum().item())
                    k_keep = min(k_lim, nnz)
                    if k_keep > 0:
                        top_idx = torch.topk(e_mat[i_r], k_keep).indices
                        out_pc[i_r, top_idx] = pc[i_r, top_idx]
            pruned_c_by_b[b] = out_pc.cpu()

            for t_idx in range(3):
                t_pos = [p for p, fid in enumerate(fids_b) if catalog[fid]["task_idx"] == t_idx]
                c_sum = out_pc[t_pos].sum(dim=0)
                keep = c_sum.abs() > 1e-12
                clip_slots[(b, t_idx)] = (
                    r_u[keep], b_u[keep], tau_u[keep], w_u[keep] * c_sum[keep][:, None],
                    phys["biases"][(b, t_idx)].float().to(DEVICE),
                )
        rw_m = evaluate_c_prim_physical_rw_fvu(pruned_c_by_b, true_c_by_b, micro, h_aud_by_b, eps0_rms, prune_eps=1e-12)
        acc_m, _ = evaluate_full_clip_rw_tasks(wrapper, heads, probe, probes, phys, clip_slots, ("audit3_int",))
        prune_sweep.append({
            "mode": f"{kind}={param}",
            "rw_exec_fvu_mean": rw_m["rw_exec_fvu_mean"],
            "rw_exec_fvu_median": rw_m["rw_exec_fvu_median"],
            "pass_le_005": rw_m["rw_exec_pass_le_005"],
            "pass_le_015": rw_m["rw_exec_pass_le_015"],
            "pred_unique_prim_l0_mean": rw_m["pred_unique_prim_l0_mean"],
            "true_unique_prim_l0_mean": rw_m["true_unique_prim_l0_mean"],
            "8block_clip_audit3_int_acc": acc_m,
        })

    print(f"[D2-Part A] Done in {time.time() - t0:.1f}s | Lorentz-64D own_mass={mass_decomp['lorentz_64d_phase3']['own_factor_packet_mass_frac']:.4f}", flush=True)
    return {"support_and_task_origin_mass": mass_decomp, "lorentz_64d_phase3_pruning_sweep": prune_sweep}


def build_5fold_stratified_factor_splits(micro: dict, catalog: List[dict], seed: int = 2026) -> List[int]:
    rng = np.random.default_rng(seed)
    fold_of_fid = [-1] * len(catalog)
    for b in BLOCKS_8:
        fids_b = micro["fids_by_block"][b]
        for t_idx in range(3):
            t_fids = [f for f in fids_b if catalog[f]["task_idx"] == t_idx]
            perm = rng.permutation(len(t_fids))
            for rank_i, p_idx in enumerate(perm):
                fold_of_fid[t_fids[int(p_idx)]] = int(rank_i % 5)
    assert all(f in (0, 1, 2, 3, 4) for f in fold_of_fid)
    return fold_of_fid


@torch.no_grad()
def run_oracle_nnls_train_span(
    fold_of_fid: List[int],
    micro: dict,
    grams: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
) -> Tuple[dict, np.ndarray]:
    """D1.0: Exact non-negative least squares over 80% Factor-Train packets predicting 20% unseen factors."""
    t0 = time.time()
    oof_pred_by_b = {b: torch.zeros_like(micro["alpha_true_by_block"][b]) for b in BLOCKS_8}
    for fold in range(5):
        for b in BLOCKS_8:
            bas = micro["basis_by_block"][b]
            fids_b = micro["fids_by_block"][b]
            a_t = micro["alpha_true_by_block"][b].to(DEVICE)
            tr_pkt = torch.tensor([fold_of_fid[int(p["owner_fid"])] != fold for p in bas["packets"]], device=DEVICE, dtype=torch.bool)
            ho_pos = [p for p, f in enumerate(fids_b) if fold_of_fid[f] == fold]
            if not ho_pos:
                continue
            m_avg = 0.5 * (grams[("train_fp_a", b)] + grams[("train_fp_b", b)]).to(DEVICE)
            m_tt = m_avg[tr_pkt][:, tr_pkt].double()
            rhs = (a_t[ho_pos].double() @ m_avg[:, tr_pkt].double())
            L_lip = float(torch.linalg.eigvalsh(m_tt)[-1].item()) * 1.05
            step = 1.0 / max(L_lip, 1e-8)

            x = torch.zeros_like(rhs)
            y = x.clone()
            t_k = 1.0
            for _ in range(250):
                grad = y @ m_tt - rhs
                x_next = (y - step * grad).clamp_min(0.0)
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
                y = x_next + ((t_k - 1.0) / t_next) * (x_next - x)
                x, t_k = x_next, t_next

            full_alpha = torch.zeros((len(ho_pos), bas["m_l"]), device=DEVICE, dtype=torch.float32)
            full_alpha[:, tr_pkt] = x.float()
            oof_pred_by_b[b][ho_pos] = full_alpha.cpu()

    rw_res = evaluate_physical_rw_fvu(oof_pred_by_b, micro["alpha_true_by_block"], micro, h_aud_by_b, eps0_rms)
    # Also compute per-fid exact FVU on audit3_int to partition the 3 overlap/novelty buckets cleanly
    fvu_per_fid = np.zeros(len(fold_of_fid), dtype=np.float64)
    for b in BLOCKS_8:
        m_aud = grams[("audit3_int", b)].to(DEVICE)
        fids_b = micro["fids_by_block"][b]
        fvs = gram_fvu(oof_pred_by_b[b].to(DEVICE), micro["alpha_true_by_block"][b].to(DEVICE), m_aud, eps0_rms).cpu().numpy()
        for fid_v, val_v in zip(fids_b, fvs.tolist()):
            fvu_per_fid[fid_v] = float(val_v)

    buckets = {
        "shared_recoverable_le_015": {"count": int((fvu_per_fid <= 0.15).sum()), "mean_oracle_fvu": round(float(fvu_per_fid[fvu_per_fid <= 0.15].mean()), 5) if (fvu_per_fid <= 0.15).any() else None},
        "partially_covered_015_050": {"count": int(((fvu_per_fid > 0.15) & (fvu_per_fid <= 0.50)).sum()), "mean_oracle_fvu": round(float(fvu_per_fid[(fvu_per_fid > 0.15) & (fvu_per_fid <= 0.50)].mean()), 5) if ((fvu_per_fid > 0.15) & (fvu_per_fid <= 0.50)).any() else None},
        "unique_novel_gt_050": {"count": int((fvu_per_fid > 0.50).sum()), "mean_oracle_fvu": round(float(fvu_per_fid[fvu_per_fid > 0.50].mean()), 5) if (fvu_per_fid > 0.50).any() else None},
    }
    print(f"[D1.0 Oracle-NNLS] Done in {time.time() - t0:.1f}s | OOF RW FVU={rw_res['rw_exec_fvu_mean']:.4f} | buckets={ {k: v['count'] for k, v in buckets.items()} }", flush=True)
    return {"overall_oof_rw": rw_res, "oracle_buckets": buckets}, fvu_per_fid


def _eval_bucket_fvu_and_own_mass(
    pred_by_b: Dict[int, torch.Tensor],
    pos_list_by_b: Dict[int, List[int]],
    micro: dict,
    grams: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    oracle_fvu_per_fid: np.ndarray,
    eps0_rms: float,
) -> dict:
    sub_pred = {b: pred_by_b[b][pos_list_by_b[b]] for b in BLOCKS_8}
    sub_true = {b: micro["alpha_true_by_block"][b][pos_list_by_b[b]] for b in BLOCKS_8}
    rw = evaluate_physical_rw_fvu(sub_pred, sub_true, micro, h_aud_by_b, eps0_rms)

    fvs_all, own_m_l, orac_l = [], [], []
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        fids_b = micro["fids_by_block"][b]
        pkt_own = torch.tensor([int(p["owner_fid"]) for p in bas["packets"]], device=DEVICE)
        pos_l = pos_list_by_b[b]
        if not pos_l:
            continue
        pa = sub_pred[b].to(DEVICE)
        ta = sub_true[b].to(DEVICE)
        fvs = gram_fvu(pa, ta, grams[("audit3_int", b)].to(DEVICE), eps0_rms).cpu().tolist()
        for idx_l, p in enumerate(pos_l):
            fid = fids_b[p]
            fvs_all.append(fvs[idx_l])
            orac_l.append(float(oracle_fvu_per_fid[fid]))
            v = pa[idx_l]
            own_m_l.append(float(v[pkt_own == fid].sum() / v.sum().clamp_min(1e-12)))

    fvs_arr = np.array(fvs_all, dtype=np.float64)
    or_arr = np.array(orac_l, dtype=np.float64)
    m1 = or_arr <= 0.15
    m2 = (or_arr > 0.15) & (or_arr <= 0.50)
    m3 = or_arr > 0.50
    return {
        **rw,
        "own_factor_packet_mass_frac": round(float(np.mean(own_m_l)), 5),
        "by_oracle_bucket": {
            "shared_recoverable_le_015": round(float(fvs_arr[m1].mean()), 5) if m1.any() else None,
            "partially_covered_015_050": round(float(fvs_arr[m2].mean()), 5) if m2.any() else None,
            "unique_novel_gt_050": round(float(fvs_arr[m3].mean()), 5) if m3.any() else None,
        },
    }


def _train_packet_decoder_with_frozen_z(
    z_views: List[Tuple[torch.Tensor, str]],
    z_val_f: torch.Tensor,
    z_val_64: torch.Tensor,
    z_aud: torch.Tensor,
    tr_pos_by_b: Dict[int, List[int]],
    geometry: str,
    lat_dim: int,
    m_l_by_blk: Dict[int, int],
    micro: dict,
    grams_gpu: dict,
    eps0_rms: float,
    epochs: int = 180,
    seed: int = 2026,
) -> Dict[int, torch.Tensor]:
    torch.manual_seed(seed)
    dec = V83NonNegativeFactorDecoder(geometry=geometry, lat_dim=lat_dim, m_l_by_block=m_l_by_blk).to(DEVICE)
    fids_tr = {b: torch.tensor([micro["fids_by_block"][b][p] for p in tr_pos_by_b[b]], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    a_tr = {b: micro["alpha_true_by_block"][b][tr_pos_by_b[b]].to(DEVICE) for b in BLOCKS_8}
    opt = torch.optim.AdamW(dec.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_val, best_st = float("inf"), None
    for ep in range(1, epochs + 1):
        dec.train()
        opt.zero_grad(set_to_none=True)
        z1, g1 = z_views[(ep - 1) % len(z_views)]
        z2, g2 = z_views[(ep + 4) % len(z_views)]
        loss = z1.new_zeros(())
        for b in BLOCKS_8:
            fids = fids_tr[b]
            l1 = gram_fvu(dec.forward_block(z1[fids], b), a_tr[b], grams_gpu[(g1, b)], eps0_rms).mean()
            l2 = gram_fvu(dec.forward_block(z2[fids], b), a_tr[b], grams_gpu[(g2, b)], eps0_rms).mean()
            loss = loss + 0.5 * (l1 + l2) / float(len(BLOCKS_8))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            dec.eval()
            with torch.no_grad():
                vs = []
                for b in BLOCKS_8:
                    fids = fids_tr[b]
                    mv = grams_gpu[("val_b_fp", b)]
                    f_a = gram_fvu(dec.forward_block(z_val_f[fids], b), a_tr[b], mv, eps0_rms).mean()
                    f_b = gram_fvu(dec.forward_block(z_val_64[fids], b), a_tr[b], mv, eps0_rms).mean()
                    vs.append(float(0.5 * (f_a + f_b)))
                sc = float(np.mean(vs))
                if sc < best_val:
                    best_val = sc
                    best_st = copy.deepcopy(dec.state_dict())

    dec.load_state_dict(best_st)
    dec.eval()
    with torch.no_grad():
        return {b: dec.forward_block(z_aud[torch.tensor(micro["fids_by_block"][b], device=DEVICE)], b).cpu() for b in BLOCKS_8}


def _train_direct_on_factor_split(
    x_views: List[Tuple[torch.Tensor, torch.Tensor, str]],
    x_val_f: Tuple[torch.Tensor, torch.Tensor],
    x_val_64: Tuple[torch.Tensor, torch.Tensor],
    x_aud: Tuple[torch.Tensor, torch.Tensor],
    tr_pos_by_b: Dict[int, List[int]],
    m_l_by_blk: Dict[int, int],
    micro: dict,
    grams_gpu: dict,
    x_stats_cat: torch.Tensor,
    eps0_rms: float,
    epochs: int = 180,
    seed: int = 2026,
) -> Dict[int, torch.Tensor]:
    torch.manual_seed(seed)
    m = DirectUpperBoundModel("even", m_l_by_blk).to(DEVICE)
    m.set_even_stats(x_stats_cat)
    fids_tr = {b: torch.tensor([micro["fids_by_block"][b][p] for p in tr_pos_by_b[b]], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    a_tr = {b: micro["alpha_true_by_block"][b][tr_pos_by_b[b]].to(DEVICE) for b in BLOCKS_8}
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-5)

    best_val, best_st = float("inf"), None
    for ep in range(1, epochs + 1):
        m.train()
        opt.zero_grad(set_to_none=True)
        x1, s1, g1 = x_views[(ep - 1) % len(x_views)]
        x2, s2, g2 = x_views[(ep + 4) % len(x_views)]
        h1, h2 = m.encode_hidden(x1, s1), m.encode_hidden(x2, s2)
        loss = h1.new_zeros(())
        for b in BLOCKS_8:
            fids = fids_tr[b]
            l1 = gram_fvu(m.decode_block_from_hidden(h1[fids], b), a_tr[b], grams_gpu[(g1, b)], eps0_rms).mean()
            l2 = gram_fvu(m.decode_block_from_hidden(h2[fids], b), a_tr[b], grams_gpu[(g2, b)], eps0_rms).mean()
            loss = loss + 0.5 * (l1 + l2) / float(len(BLOCKS_8))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            m.eval()
            with torch.no_grad():
                hv1 = m.encode_hidden(x_val_f[0], x_val_f[1])
                hv2 = m.encode_hidden(x_val_64[0], x_val_64[1])
                vs = []
                for b in BLOCKS_8:
                    fids = fids_tr[b]
                    mv = grams_gpu[("val_b_fp", b)]
                    vs.append(float(0.5 * (
                        gram_fvu(m.decode_block_from_hidden(hv1[fids], b), a_tr[b], mv, eps0_rms).mean()
                        + gram_fvu(m.decode_block_from_hidden(hv2[fids], b), a_tr[b], mv, eps0_rms).mean()
                    )))
                sc = float(np.mean(vs))
                if sc < best_val:
                    best_val = sc
                    best_st = copy.deepcopy(m.state_dict())

    m.load_state_dict(best_st)
    m.eval()
    with torch.no_grad():
        ha = m.encode_hidden(x_aud[0], x_aud[1])
        return {b: m.decode_block_from_hidden(ha[torch.tensor(micro["fids_by_block"][b], device=DEVICE)], b).cpu() for b in BLOCKS_8}


def _train_strict_fold0_encoder_no_holdout(
    tr_fids: np.ndarray,
    fp_ab: dict,
    real_subviews: dict,
    comp_a: dict,
    comp_b: dict,
    comp_val: dict,
    layers_np: np.ndarray,
    w_inter: dict,
    epochs: int = 160,
    seed: int = 2026,
) -> V83FactorEncoder:
    """D1.2: Train G2 Encoder strictly on the 80% Factor-Train subset so unseen factors never appear even in G2 slates."""
    torch.manual_seed(seed)
    tr_set = set(tr_fids.tolist())
    n_tr = len(tr_fids)
    tr_layers = layers_np[tr_fids]
    rng = np.random.default_rng(seed)

    def subset_slates(c_ref: dict, pure_ref: bool) -> dict:
        a_in = ((c_ref["s_resp"] + c_ref["s_act"] + c_ref["s_write"]) / 3.0).numpy()[tr_fids][:, tr_fids]
        cells = assign_3x3_cells(c_ref["rms"].numpy()[tr_fids], c_ref["fire_rate"].numpy()[tr_fids])
        rr, cc = np.triu_indices(n_tr, k=1)
        diff_m = tr_layers[rr] != tr_layers[cc]
        if pure_ref:
            pa_mat = c_ref["s_act"].numpy()[tr_fids][:, tr_fids]
            pw_mat = c_ref["s_write"].numpy()[tr_fids][:, tr_fids]
        else:
            pa_mat = np.minimum(comp_a["s_act"].numpy(), comp_b["s_act"].numpy())[tr_fids][:, tr_fids]
            pw_mat = np.minimum(comp_a["s_write"].numpy(), comp_b["s_write"].numpy())[tr_fids][:, tr_fids]
        qa = float(np.quantile(pa_mat[rr[diff_m], cc[diff_m]], 0.90))
        qw = float(np.quantile(pw_mat[rr[diff_m], cc[diff_m]], 0.90))

        ic_arr = np.zeros((n_tr, 48), dtype=np.int64)
        ip_arr = np.zeros((n_tr, 48), dtype=np.float32)
        for a in range(n_tr):
            same = np.where((tr_layers == tr_layers[a]) & (np.arange(n_tr) != a))[0]
            ord_s = same[np.argsort(-a_in[a, same])]
            pos12 = ord_s[:12]
            med = ord_s[12: min(len(ord_s) // 2, 72)]
            med_pick = med[np.linspace(0, len(med) - 1, 12, dtype=int)] if len(med) >= 12 else ord_s[12:24]
            used = set(pos12.tolist()) | set(med_pick.tolist())
            low = np.array([x for x in ord_s[len(ord_s) // 2:] if int(x) not in used], dtype=np.int64)
            same_c = low[cells[low] == cells[a]]
            if len(same_c) >= 16:
                neg_c = rng.choice(same_c, size=16, replace=False)
            else:
                rem = np.array([x for x in low if int(x) not in set(same_c.tolist())], dtype=np.int64)
                pad_n = 16 - len(same_c)
                neg_c = np.concatenate((same_c, rng.choice(rem, size=pad_n, replace=len(rem) < pad_n)))
            rem_g = np.array([x for x in low if int(x) not in set(neg_c.tolist())], dtype=np.int64)
            neg_g = rng.choice(rem_g, size=8, replace=len(rem_g) < 8)
            row_c = np.concatenate((pos12, med_pick, neg_c, neg_g))
            ic_arr[a] = row_c
            ip_arr[a] = F.softmax(torch.tensor(a_in[a, row_c], dtype=torch.float32) / TAU_A, dim=0).numpy()

        return {
            "intra_cand": torch.tensor(ic_arr, device=DEVICE, dtype=torch.long),
            "intra_p": torch.tensor(ip_arr, device=DEVICE, dtype=torch.float32),
        }

    sl_a = subset_slates(comp_a, False)
    sl_b = subset_slates(comp_b, False)
    sl_v = subset_slates(comp_val, True)

    tr_idx_gpu = torch.tensor(tr_fids, device=DEVICE, dtype=torch.long)
    xA, sA = fp_ab["x_even_A"][tr_fids].to(DEVICE), fp_ab["s_hat_A"][tr_fids].to(DEVICE)
    xB, sB = fp_ab["x_even_B"][tr_fids].to(DEVICE), fp_ab["s_hat_B"][tr_fids].to(DEVICE)
    xV, sV = fp_ab["x_even_val"][tr_fids].to(DEVICE), fp_ab["s_hat_val"][tr_fids].to(DEVICE)
    sub_a_list = [k for k in real_subviews if k.startswith("A_sub")]
    sub_b_list = [k for k in real_subviews if k.startswith("B_sub")]

    enc = V83FactorEncoder("lorentz", 64, "even").to(DEVICE)
    enc.set_even_stats(torch.cat((xA, xB), dim=0))
    opt = torch.optim.AdamW(enc.parameters(), lr=1.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    ar_n = torch.arange(n_tr, device=DEVICE)[:, None]

    best_kl, best_st = float("inf"), None
    for ep in range(1, epochs + 1):
        enc.train()
        opt.zero_grad(set_to_none=True)
        ska, skb = sub_a_list[(ep - 1) % 4], sub_b_list[(ep - 1) % 4]
        xa_in, sa_in = (xA, sA) if ep % 3 == 1 else (real_subviews[ska]["x_even"][tr_fids].to(DEVICE), real_subviews[ska]["s_hat"][tr_fids].to(DEVICE))
        xb_in, sb_in = (xB, sB) if ep % 3 == 2 else (real_subviews[skb]["x_even"][tr_fids].to(DEVICE), real_subviews[skb]["s_hat"][tr_fids].to(DEVICE))
        za, zb = enc.encode(xa_in, sa_in), enc.encode(xb_in, sb_in)
        da = enc.dist_sq(za[ar_n], za[sl_a["intra_cand"]])
        db = enc.dist_sq(zb[ar_n], zb[sl_b["intra_cand"]])
        la = (sl_a["intra_p"] * (sl_a["intra_p"].clamp_min(1e-12).log() - F.log_softmax(-da / TAU_H, dim=1))).sum(dim=1).mean()
        lb = (sl_b["intra_p"] * (sl_b["intra_p"].clamp_min(1e-12).log() - F.log_softmax(-db / TAU_H, dim=1))).sum(dim=1).mean()
        loss = 0.5 * (la + lb) + 0.15 * enc.dist_sq(za, zb).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            enc.eval()
            with torch.no_grad():
                zv = enc.encode(xV, sV)
                dv = enc.dist_sq(zv[ar_n], zv[sl_v["intra_cand"]])
                kv = float((sl_v["intra_p"] * (sl_v["intra_p"].clamp_min(1e-12).log() - F.log_softmax(-dv / TAU_H, dim=1))).sum(dim=1).mean())
                if kv < best_kl:
                    best_kl = kv
                    best_st = copy.deepcopy(enc.state_dict())
    enc.load_state_dict(best_st)
    enc.eval().requires_grad_(False)
    return enc


def run_d1_factor_holdout(
    fold_of_fid: List[int],
    oracle_fvu_per_fid: np.ndarray,
    models_ckpt: dict,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    comp_pack: dict,
    w_inter: dict,
    layers_np: np.ndarray,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
) -> dict:
    """D1.1 & D1.2: 5-Fold Stratified OOF Unseen G1 Factor Holdout + Strict Both-Enc-Dec Fold 0."""
    t0 = time.time()
    micro = mb_pack["micro"]
    catalog = mb_pack["catalog"]
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items()}
    real_sub = ds_pack["real_subviews"]

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    xVal64, sVal64 = real_sub["val_64"]["x_even"].to(DEVICE), real_sub["val_64"]["s_hat"].to(DEVICE)
    xAud, sAud = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)

    x_views_gpu = [(xA, sA, "train_fp_a"), (xB, sB, "train_fp_b")]
    for k in sorted(real_sub.keys()):
        if k.startswith("A_sub"):
            x_views_gpu.append((real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE), "train_fp_a"))
        elif k.startswith("B_sub"):
            x_views_gpu.append((real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE), "train_fp_b"))
    x_stats_cat = torch.cat((xA, xB), dim=0)

    results_cv = {}
    for vtag, geom, ldim, mkey, pkey in (
        ("lorentz_64d_p1_frozen_enc", "lorentz", 64, "lorentz_64d", "phase2_frozen"),
        ("lorentz_64d_p3_frozen_enc", "lorentz", 64, "lorentz_64d", "phase3_joint"),
        ("euclidean_64d_p1_frozen_enc", "euclidean", 64, "euclidean_64d", "phase2_frozen"),
    ):
        enc = V83FactorEncoder(geom, ldim, "even").to(DEVICE)
        enc.load_state_dict(models_ckpt["variants"][mkey][pkey]["encoder"])
        enc.eval().requires_grad_(False)
        with torch.no_grad():
            z_views = [(enc.encode(xv, sv), gv) for xv, sv, gv in x_views_gpu]
            z_vf = enc.encode(xVal, sVal)
            z_v64 = enc.encode(xVal64, sVal64)
            z_au = enc.encode(xAud, sAud)

        oof_pred = {b: torch.zeros_like(micro["alpha_true_by_block"][b]) for b in BLOCKS_8}
        seen_fold0_pred = None
        seen_fold0_pos = None
        for fold in range(5):
            tr_pos = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] != fold] for b in BLOCKS_8}
            ho_pos = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] == fold] for b in BLOCKS_8}
            pred_f = _train_packet_decoder_with_frozen_z(
                z_views, z_vf, z_v64, z_au, tr_pos, geom, ldim, m_l_by_blk, micro, grams_gpu, eps0_rms, epochs=180, seed=2026 + fold
            )
            for b in BLOCKS_8:
                oof_pred[b][ho_pos[b]] = pred_f[b][ho_pos[b]]
            if fold == 0:
                seen_fold0_pred = pred_f
                seen_fold0_pos = tr_pos

        all_pos = {b: list(range(len(micro["fids_by_block"][b]))) for b in BLOCKS_8}
        oof_m = _eval_bucket_fvu_and_own_mass(oof_pred, all_pos, micro, mb_pack["grams"], h_aud_by_b, oracle_fvu_per_fid, eps0_rms)
        seen_m = _eval_bucket_fvu_and_own_mass(seen_fold0_pred, seen_fold0_pos, micro, mb_pack["grams"], h_aud_by_b, oracle_fvu_per_fid, eps0_rms)
        results_cv[vtag] = {"unseen_5fold_oof_audit3_int": oof_m, "seen_fold0_train_audit3_int": seen_m}
        print(f"  [D1.1 {vtag:27s}] unseen OOF RW FVU={oof_m['rw_exec_fvu_mean']:.4f} (med={oof_m['rw_exec_fvu_median']:.4f}, own_mass={oof_m['own_factor_packet_mass_frac']:.4f}) | seen F0={seen_m['rw_exec_fvu_mean']:.4f}", flush=True)

    # Direct-512D (bottleneck-free) 5-fold Factor-ID CV
    oof_dir = {b: torch.zeros_like(micro["alpha_true_by_block"][b]) for b in BLOCKS_8}
    seen_dir0, seen_pos0 = None, None
    for fold in range(5):
        tr_pos = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] != fold] for b in BLOCKS_8}
        ho_pos = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] == fold] for b in BLOCKS_8}
        pred_d = _train_direct_on_factor_split(
            x_views_gpu, (xVal, sVal), (xVal64, sVal64), (xAud, sAud), tr_pos, m_l_by_blk, micro, grams_gpu, x_stats_cat, eps0_rms, epochs=180, seed=2026 + fold
        )
        for b in BLOCKS_8:
            oof_dir[b][ho_pos[b]] = pred_d[b][ho_pos[b]]
        if fold == 0:
            seen_dir0, seen_pos0 = pred_d, tr_pos
    all_pos = {b: list(range(len(micro["fids_by_block"][b]))) for b in BLOCKS_8}
    oof_dm = _eval_bucket_fvu_and_own_mass(oof_dir, all_pos, micro, mb_pack["grams"], h_aud_by_b, oracle_fvu_per_fid, eps0_rms)
    seen_dm = _eval_bucket_fvu_and_own_mass(seen_dir0, seen_pos0, micro, mb_pack["grams"], h_aud_by_b, oracle_fvu_per_fid, eps0_rms)
    results_cv["direct_512d_even"] = {"unseen_5fold_oof_audit3_int": oof_dm, "seen_fold0_train_audit3_int": seen_dm}
    print(f"  [D1.1 {'direct_512d_even':27s}] unseen OOF RW FVU={oof_dm['rw_exec_fvu_mean']:.4f} (med={oof_dm['rw_exec_fvu_median']:.4f}, own_mass={oof_dm['own_factor_packet_mass_frac']:.4f}) | seen F0={seen_dm['rw_exec_fvu_mean']:.4f}", flush=True)

    # D1.2: Strict Both-Encoder-and-Decoder Holdout on Fold 0
    tr_fids_0 = np.array([f for f in range(len(catalog)) if fold_of_fid[f] != 0], dtype=np.int64)
    ho_pos_0 = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] == 0] for b in BLOCKS_8}
    tr_pos_0 = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] != 0] for b in BLOCKS_8}
    enc_f0 = _train_strict_fold0_encoder_no_holdout(
        tr_fids_0, fp_ab, real_sub, comp_pack["comp_a"], comp_pack["comp_b"], comp_pack["comp_val"], layers_np, w_inter, epochs=160, seed=2026
    )
    with torch.no_grad():
        z_v0 = [(enc_f0.encode(xv, sv), gv) for xv, sv, gv in x_views_gpu]
        z_vf0, z_v640, z_au0 = enc_f0.encode(xVal, sVal), enc_f0.encode(xVal64, sVal64), enc_f0.encode(xAud, sAud)
    pred_strict = _train_packet_decoder_with_frozen_z(
        z_v0, z_vf0, z_v640, z_au0, tr_pos_0, "lorentz", 64, m_l_by_blk, micro, grams_gpu, eps0_rms, epochs=180, seed=3026
    )
    strict_ho_m = _eval_bucket_fvu_and_own_mass(pred_strict, ho_pos_0, micro, mb_pack["grams"], h_aud_by_b, oracle_fvu_per_fid, eps0_rms)
    # Compare against Fold 0 of D1.1 lorentz_64d_p1_frozen_enc
    d12_res = {
        "strict_enc_and_dec_fold0_unseen": strict_ho_m,
        "note": "Encoder trained with G2 slates strictly restricted to 80% Factor-Train; Decoder trained on 80% Factor-Train; evaluated on 270 held-out factors on audit3_int.",
    }
    print(f"  [D1.2 strict_enc_dec_fold0] unseen(270) RW FVU={strict_ho_m['rw_exec_fvu_mean']:.4f} (med={strict_ho_m['rw_exec_fvu_median']:.4f})", flush=True)
    return {"fold_5cv_results": results_cv, "d12_strict_both_holdout_fold0": d12_res, "runtime_sec": round(time.time() - t0, 2)}


class PacketL1Decoder(nn.Module):
    def __init__(self, lat_dim: int, m_l_by_blk: Dict[int, int]):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(lat_dim, 512), nn.LayerNorm(512), nn.SiLU(), ResBlock(512), ResBlock(512), nn.Linear(512, 512), nn.SiLU()
        )
        self.heads = nn.ModuleDict({str(b): nn.Linear(512, m_l_by_blk[b]) for b in BLOCKS_8})
        for b in BLOCKS_8:
            nn.init.normal_(self.heads[str(b)].weight, std=0.01)
            nn.init.constant_(self.heads[str(b)].bias, -0.05)

    def forward_block(self, z: torch.Tensor, block: int) -> torch.Tensor:
        return ReluSTEFn.apply(self.heads[str(block)](self.trunk(log_origin_smooth(z))))


class CanonicalIndexedHead(nn.Module):
    """z -> u(z) -> Softplus(g) * Entmax15STE(Linear(512, P_l) / tau_p) over fixed deduplicated Stage-I primitives."""

    def __init__(self, lat_dim: int, p_l: int, tau_p: float = 0.5):
        super().__init__()
        self.tau_p = float(tau_p)
        self.trunk = nn.Sequential(
            nn.Linear(lat_dim, 512), nn.LayerNorm(512), nn.SiLU(), ResBlock(512), ResBlock(512), nn.Linear(512, 512), nn.SiLU()
        )
        self.gain = nn.Linear(512, 1)
        self.logits = nn.Linear(512, p_l)
        nn.init.zeros_(self.gain.weight)
        nn.init.constant_(self.gain.bias, math.log(math.e - 1.0))
        nn.init.normal_(self.logits.weight, std=0.02)
        nn.init.zeros_(self.logits.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.trunk(log_origin_smooth(z))
        sc = F.softplus(self.gain(h))
        return sc * Entmax15STEFn.apply(self.logits(h) / self.tau_p)


class CanonicalKeyedHead(nn.Module):
    """Coordinate-free keyed dictionary: primitive key K(psi_p) matches decoder query q(z); zero private indices."""

    def __init__(self, lat_dim: int, psi_dim: int = 1540, key_dim: int = 256, tau_p: float = 0.5):
        super().__init__()
        self.scale_k = 1.0 / (math.sqrt(float(key_dim)) * float(tau_p))
        self.query_net = nn.Sequential(
            nn.Linear(lat_dim, 512), nn.LayerNorm(512), nn.SiLU(), ResBlock(512), nn.Linear(512, key_dim)
        )
        self.gain = nn.Linear(lat_dim, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.constant_(self.gain.bias, math.log(math.e - 1.0))
        self.key_net = nn.Sequential(
            nn.Linear(psi_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, key_dim)
        )

    def forward(self, z: torch.Tensor, psi_p: torch.Tensor) -> torch.Tensor:
        u = log_origin_smooth(z)
        q = self.query_net(u)
        k = self.key_net(psi_p)
        sc = F.softplus(self.gain(u))
        return sc * Entmax15STEFn.apply((q @ k.T) * self.scale_k)


def run_d2_part_b_output_interfaces(
    fold_of_fid: List[int],
    models_ckpt: dict,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    probes: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
) -> dict:
    """D2-Part B: Compare Packet vs Packet-ReluL1 vs Canonical-Indexed vs Canonical-Keyed on both T2 (all) & D1-Fold0 (unseen)."""
    t0 = time.time()
    micro = mb_pack["micro"]
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items()}
    real_sub = ds_pack["real_subviews"]

    enc = V83FactorEncoder("lorentz", 64, "even").to(DEVICE)
    enc.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase2_frozen"]["encoder"])
    enc.eval().requires_grad_(False)

    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    xVal64, sVal64 = real_sub["val_64"]["x_even"].to(DEVICE), real_sub["val_64"]["s_hat"].to(DEVICE)
    xAud, sAud = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)
    with torch.no_grad():
        z_views = [(enc.encode(xA, sA), "train_fp_a"), (enc.encode(xB, sB), "train_fp_b")]
        for k in sorted(real_sub.keys()):
            if k.startswith("A_sub"):
                z_views.append((enc.encode(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)), "train_fp_a"))
            elif k.startswith("B_sub"):
                z_views.append((enc.encode(real_sub[k]["x_even"].to(DEVICE), real_sub[k]["s_hat"].to(DEVICE)), "train_fp_b"))
        z_vf, z_v64, z_au = enc.encode(xVal, sVal), enc.encode(xVal64, sVal64), enc.encode(xAud, sAud)

    # 1) Baseline Packet-Entmax15STE + Packet-ReluSTE-L1 across T2 & D1-Fold0
    all_pos = {b: list(range(len(micro["fids_by_block"][b]))) for b in BLOCKS_8}
    tr0_pos = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] != 0] for b in BLOCKS_8}
    ho0_pos = {b: [p for p, f in enumerate(micro["fids_by_block"][b]) if fold_of_fid[f] == 0] for b in BLOCKS_8}

    out_interfaces = {}

    # 1a) Packet-Entmax15STE
    pred_ent_all = _train_packet_decoder_with_frozen_z(
        z_views, z_vf, z_v64, z_au, all_pos, "lorentz", 64, m_l_by_blk, micro, grams_gpu, eps0_rms, epochs=220, seed=2026
    )
    pred_ent_f0 = _train_packet_decoder_with_frozen_z(
        z_views, z_vf, z_v64, z_au, tr0_pos, "lorentz", 64, m_l_by_blk, micro, grams_gpu, eps0_rms, epochs=180, seed=2026
    )
    out_interfaces["packet_entmax15_ste"] = {
        "T2_all_factors_audit3_int": evaluate_physical_rw_fvu(pred_ent_all, micro["alpha_true_by_block"], micro, h_aud_by_b, eps0_rms),
        "D1_fold0_unseen_audit3_int": evaluate_physical_rw_fvu(
            {b: pred_ent_f0[b][ho0_pos[b]] for b in BLOCKS_8},
            {b: micro["alpha_true_by_block"][b][ho0_pos[b]] for b in BLOCKS_8},
            micro, h_aud_by_b, eps0_rms,
        ),
    }

    # 1b) Packet-ReluSTE-L1
    def run_pkt_relu(pos_by_b: Dict[int, List[int]], epochs: int) -> Dict[int, torch.Tensor]:
        torch.manual_seed(2026)
        dec = PacketL1Decoder(64, m_l_by_blk).to(DEVICE)
        fids_tr = {b: torch.tensor([micro["fids_by_block"][b][p] for p in pos_by_b[b]], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
        a_tr = {b: micro["alpha_true_by_block"][b][pos_by_b[b]].to(DEVICE) for b in BLOCKS_8}
        n_prim_pkt = {
            b: torch.tensor([len(pk["prim_ids"]) for pk in micro["basis_by_block"][b]["packets"]], device=DEVICE, dtype=torch.float32)
            for b in BLOCKS_8
        }
        opt = torch.optim.AdamW(dec.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        best_v, best_st = float("inf"), None
        for ep in range(1, epochs + 1):
            dec.train()
            opt.zero_grad(set_to_none=True)
            z1, g1 = z_views[(ep - 1) % len(z_views)]
            z2, g2 = z_views[(ep + 4) % len(z_views)]
            loss = z1.new_zeros(())
            for b in BLOCKS_8:
                fids = fids_tr[b]
                p1, p2 = dec.forward_block(z1[fids], b), dec.forward_block(z2[fids], b)
                l1 = gram_fvu(p1, a_tr[b], grams_gpu[(g1, b)], eps0_rms).mean()
                l2 = gram_fvu(p2, a_tr[b], grams_gpu[(g2, b)], eps0_rms).mean()
                reg_l1 = 1.5e-5 * 0.5 * ((p1 @ n_prim_pkt[b]).mean() + (p2 @ n_prim_pkt[b]).mean())
                loss = loss + (0.5 * (l1 + l2) + reg_l1) / float(len(BLOCKS_8))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep % 20 == 0 or ep == epochs:
                dec.eval()
                with torch.no_grad():
                    vs = []
                    for b in BLOCKS_8:
                        fids = fids_tr[b]
                        mv = grams_gpu[("val_b_fp", b)]
                        vs.append(float(0.5 * (
                            gram_fvu(dec.forward_block(z_vf[fids], b), a_tr[b], mv, eps0_rms).mean()
                            + gram_fvu(dec.forward_block(z_v64[fids], b), a_tr[b], mv, eps0_rms).mean()
                        )))
                    sc = float(np.mean(vs))
                    if sc < best_v:
                        best_v = sc
                        best_st = copy.deepcopy(dec.state_dict())
        dec.load_state_dict(best_st)
        dec.eval()
        with torch.no_grad():
            return {b: dec.forward_block(z_au[torch.tensor(micro["fids_by_block"][b], device=DEVICE)], b).cpu() for b in BLOCKS_8}

    pred_relul1_all = run_pkt_relu(all_pos, 220)
    pred_relul1_f0 = run_pkt_relu(tr0_pos, 180)
    out_interfaces["packet_reluste_l1"] = {
        "T2_all_factors_audit3_int": evaluate_physical_rw_fvu(pred_relul1_all, micro["alpha_true_by_block"], micro, h_aud_by_b, eps0_rms),
        "D1_fold0_unseen_audit3_int": evaluate_physical_rw_fvu(
            {b: pred_relul1_f0[b][ho0_pos[b]] for b in BLOCKS_8},
            {b: micro["alpha_true_by_block"][b][ho0_pos[b]] for b in BLOCKS_8},
            micro, h_aud_by_b, eps0_rms,
        ),
    }

    # 2) Canonical physical c_prim heads (Indexed, Indexed PureFunc, Keyed) trained block-by-block in FP32
    tok_sub_42 = probes["tok_sub_indices"]
    rng_tr_a = _pick_stratified_sub_positions(probes["splits"]["train_fp_a"], seed=701, per_task=8)
    rng_tr_b = _pick_stratified_sub_positions(probes["splits"]["train_fp_b"], seed=702, per_task=8)
    rng_va = _pick_stratified_sub_positions(probes["splits"]["val_b_fp"], seed=703, per_task=6)

    true_c_all = {b: (micro["alpha_true_by_block"][b] @ micro["basis_by_block"][b]["R_mat"].T) for b in BLOCKS_8}
    true_c_ho0 = {b: true_c_all[b][ho0_pos[b]] for b in BLOCKS_8}

    preds_canon = {
        "canon_indexed_all": {}, "canon_indexed_f0": {},
        "canon_indexed_pure_all": {}, "canon_indexed_pure_f0": {},
        "canon_keyed_all": {}, "canon_keyed_f0": {},
    }
    own_prim_mass_f0 = {k: [] for k in ("canon_indexed_f0", "canon_indexed_pure_f0", "canon_keyed_f0")}

    gen_t = torch.Generator(device=DEVICE).manual_seed(2026)
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        p_l = int(bas["p_l_unique"])
        fids_b = micro["fids_by_block"][b]
        fids_b_gpu = torch.tensor(fids_b, device=DEVICE, dtype=torch.long)

        r_u = bas["prim_r"].to(DEVICE)
        b_u = bas["prim_b"].to(DEVICE)
        tau_u = bas["prim_tau"].to(DEVICE)
        w_u = bas["prim_w"].to(DEVICE)
        w_norm = w_u.norm(dim=1)
        r_norm = r_u.norm(dim=1)
        psi_p = torch.cat((
            F.normalize(r_u, dim=1),
            F.normalize(w_u, dim=1),
            r_norm.clamp_min(1e-6).log()[:, None],
            w_norm.clamp_min(1e-6).log()[:, None],
            b_u[:, None],
            tau_u[:, None],
        ), dim=1)  # [P_l, 1540]

        h_ta = probes["splits"]["train_fp_a"]["h"][b][rng_tr_a][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)
        h_tb = probes["splits"]["train_fp_b"]["h"][b][rng_tr_b][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)
        h_va = probes["splits"]["val_b_fp"]["h"][b][rng_va][:, tok_sub_42, :].reshape(-1, 768).float().to(DEVICE)
        a_ta = (F.linear(h_ta, r_u, b_u) * (F.linear(h_ta, r_u, b_u) > tau_u))
        a_tb = (F.linear(h_tb, r_u, b_u) * (F.linear(h_tb, r_u, b_u) > tau_u))
        a_va = (F.linear(h_va, r_u, b_u) * (F.linear(h_va, r_u, b_u) > tau_u))
        c_true_b = true_c_all[b].to(DEVICE)

        def stoch_func_fvu(pred_c: torch.Tensor, true_c: torch.Tensor, a_split: torch.Tensor) -> torch.Tensor:
            t_idx = torch.randint(0, len(a_split), (64,), generator=gen_t, device=DEVICE)
            r_proj = torch.randn((768, 64), generator=gen_t, device=DEVICE)
            w_proj = w_u @ r_proj  # [P_l, 64]
            diff_c = pred_c - true_c
            a_sub = a_split[t_idx]  # [64, P_l]
            err_sq = pred_c.new_zeros((len(pred_c),))
            den_sq = pred_c.new_zeros((len(pred_c),))
            for t0_c in range(0, 64, 16):
                t1_c = t0_c + 16
                ac = a_sub[t0_c:t1_c]  # [16, P_l]
                yd = torch.einsum("np,tp,pd->ntd", diff_c, ac, w_proj)
                yt = torch.einsum("np,tp,pd->ntd", true_c, ac, w_proj)
                err_sq = err_sq + yd.square().sum(dim=(1, 2))
                den_sq = den_sq + yt.square().sum(dim=(1, 2))
            den_sq = den_sq + (64.0 * 64.0 * (eps0_rms ** 2))
            return (err_sq / den_sq).mean()

        @torch.no_grad()
        def val_func_fvu(pred_c: torch.Tensor, true_c: torch.Tensor) -> float:
            diff_c = pred_c - true_c
            err_sq = pred_c.new_zeros((len(pred_c),))
            den_sq = pred_c.new_zeros((len(pred_c),))
            for t0_c in range(0, min(256, len(a_va)), 32):
                t1_c = min(len(a_va), t0_c + 32)
                ac = a_va[t0_c:t1_c]
                yd = torch.einsum("np,tp,pd->ntd", diff_c, ac, w_u)
                yt = torch.einsum("np,tp,pd->ntd", true_c, ac, w_u)
                err_sq = err_sq + yd.square().sum(dim=(1, 2))
                den_sq = den_sq + yt.square().sum(dim=(1, 2))
            den_sq = den_sq + (float(min(256, len(a_va))) * (eps0_rms ** 2))
            return float((err_sq / den_sq).mean())

        def train_canon_one(kind_c: str, pos_l: List[int], coord_w: float, epochs: int) -> torch.Tensor:
            torch.manual_seed(2026 + b)
            mod = CanonicalIndexedHead(64, p_l, 0.5).to(DEVICE) if kind_c == "indexed" else CanonicalKeyedHead(64, 1540, 256, 0.5).to(DEVICE)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
            fids_tr = fids_b_gpu[pos_l]
            c_tr = c_true_b[pos_l]
            best_v, best_st = float("inf"), None
            for ep in range(1, epochs + 1):
                mod.train()
                opt.zero_grad(set_to_none=True)
                z1, g1 = z_views[(ep - 1) % len(z_views)]
                a_sp = a_ta if g1 == "train_fp_a" else a_tb
                pc = mod(z1[fids_tr]) if kind_c == "indexed" else mod(z1[fids_tr], psi_p)
                loss = stoch_func_fvu(pc, c_tr, a_sp)
                if coord_w > 0.0:
                    cos_w = F.cosine_similarity(pc * w_norm[None, :], c_tr * w_norm[None, :], dim=1).mean()
                    loss = loss + coord_w * (1.0 - cos_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
                sched.step()
                if ep % 40 == 0 or ep == epochs:
                    mod.eval()
                    with torch.no_grad():
                        pv = mod(z_vf[fids_tr]) if kind_c == "indexed" else mod(z_vf[fids_tr], psi_p)
                        sc = val_func_fvu(pv, c_tr)
                        if sc < best_v:
                            best_v = sc
                            best_st = copy.deepcopy(mod.state_dict())
            mod.load_state_dict(best_st)
            mod.eval()
            with torch.no_grad():
                return (mod(z_au[fids_b_gpu]) if kind_c == "indexed" else mod(z_au[fids_b_gpu], psi_p)).cpu()

        preds_canon["canon_indexed_all"][b] = train_canon_one("indexed", all_pos[b], 0.15, 200)
        p_i0 = train_canon_one("indexed", tr0_pos[b], 0.15, 180)
        preds_canon["canon_indexed_f0"][b] = p_i0[ho0_pos[b]]

        preds_canon["canon_indexed_pure_all"][b] = train_canon_one("indexed", all_pos[b], 0.0, 200)
        p_ip0 = train_canon_one("indexed", tr0_pos[b], 0.0, 180)
        preds_canon["canon_indexed_pure_f0"][b] = p_ip0[ho0_pos[b]]

        preds_canon["canon_keyed_all"][b] = train_canon_one("keyed", all_pos[b], 0.15, 200)
        p_k0 = train_canon_one("keyed", tr0_pos[b], 0.15, 180)
        preds_canon["canon_keyed_f0"][b] = p_k0[ho0_pos[b]]

        for k_name, p_ho in (("canon_indexed_f0", preds_canon["canon_indexed_f0"][b]), ("canon_indexed_pure_f0", preds_canon["canon_indexed_pure_f0"][b]), ("canon_keyed_f0", preds_canon["canon_keyed_f0"][b])):
            tc_ho = true_c_ho0[b]
            for r_i in range(len(p_ho)):
                nz_m = tc_ho[r_i].abs() > 1e-12
                own_prim_mass_f0[k_name].append(float(p_ho[r_i, nz_m].sum() / p_ho[r_i].sum().clamp_min(1e-12)))

        del r_u, b_u, tau_u, w_u, psi_p, h_ta, h_tb, h_va, a_ta, a_tb, a_va
        torch.cuda.empty_cache()

    for label, ka, kf in (
        ("canonical_indexed_c_prim", "canon_indexed_all", "canon_indexed_f0"),
        ("canonical_indexed_purefunc_c_prim", "canon_indexed_pure_all", "canon_indexed_pure_f0"),
        ("canonical_keyed_c_prim", "canon_keyed_all", "canon_keyed_f0"),
    ):
        m_all = evaluate_c_prim_physical_rw_fvu(preds_canon[ka], true_c_all, micro, h_aud_by_b, eps0_rms)
        m_ho0 = evaluate_c_prim_physical_rw_fvu(preds_canon[kf], true_c_ho0, micro, h_aud_by_b, eps0_rms)
        m_ho0["own_factor_true_prim_mass_frac"] = round(float(np.mean(own_prim_mass_f0[kf])), 5)
        out_interfaces[label] = {"T2_all_factors_audit3_int": m_all, "D1_fold0_unseen_audit3_int": m_ho0}
        print(f"  [D2-B {label:32s}] T2_rw={m_all['rw_exec_fvu_mean']:.4f} (L0={m_all['pred_unique_prim_l0_mean']:.1f}) | F0_unseen={m_ho0['rw_exec_fvu_mean']:.4f} (L0={m_ho0['pred_unique_prim_l0_mean']:.1f}, own_mass={m_ho0['own_factor_true_prim_mass_frac']:.4f})", flush=True)

    return {"output_interfaces_comparison": out_interfaces, "runtime_sec": round(time.time() - t0, 2)}


@torch.no_grad()
def _compute_s_raw_for_split(sname: str, catalog: List[dict], probes: dict, probe: dict, phys: dict, bases: dict, sel_pos: torch.Tensor = None) -> torch.Tensor:
    """Compute unnormalized S_raw = (1/N_tok) * Phi^T @ Y in R^{1348 x 128 x 768}."""
    n_f = len(catalog)
    tok_sub_42 = probes["tok_sub_indices"]
    tok_42_orig = probes["tok_84_orig_indices"][tok_sub_42]
    meta = probes["splits"][sname]
    if sel_pos is None:
        sel_pos = torch.arange(len(meta["task_ids"]), dtype=torch.long)
    n_tok = int(len(sel_pos)) * int(len(tok_sub_42))

    mu_in, sd_in, p_in = bases["mu_in"].to(DEVICE), bases["sd_in"].to(DEVICE), bases["P_in"].to(DEVICE)
    mu_b4, sd_b4, p_ctx = bases["mu_b4"].to(DEVICE), bases["sd_b4"].to(DEVICE), bases["P_ctx"].to(DEVICE)
    g_sel = meta["global_indices"][sel_pos]
    hb4_flat = probe["hb4"][tok_42_orig][:, g_sel].permute(1, 0, 2).reshape(n_tok, 768).float().to(DEVICE)
    phi_ctx = F.silu(((hb4_flat - mu_b4) / sd_b4) @ p_ctx)

    s_raw_out = torch.empty((n_f, 128, 768), dtype=torch.float32)
    mod_to_fids: Dict[Tuple[int, int], List[int]] = {(b, t): [] for b in BLOCKS_8 for t in range(3)}
    for item in catalog:
        mod_to_fids[(item["block"], item["task_idx"])].append(item["fid"])
    for b in BLOCKS_8:
        h_l = meta["h"][b][sel_pos][:, tok_sub_42, :].reshape(n_tok, 768).float().to(DEVICE)
        phi = torch.cat((F.silu(((h_l - mu_in) / sd_in) @ p_in), phi_ctx), dim=1)
        for t_idx in range(3):
            fids = mod_to_fids[(b, t_idx)]
            if not fids:
                continue
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            af = activate_phys(h_l, th)
            wf = th[:, 770:]
            for fid in fids:
                it = catalog[fid]
                pids = it["prim_ids"].to(DEVICE)
                pw = it["prim_weights"].to(DEVICE) * float(it["gamma"])
                yc = (af[:, pids] * pw[None, :]) @ wf[pids]
                s_raw_out[fid] = ((phi.T @ yc) / float(n_tok)).cpu()
    return s_raw_out


@torch.no_grad()
def run_d3_identifiability_and_composition(
    fold_of_fid: List[int],
    models_ckpt: dict,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    probes: dict,
    probe: dict,
    phys: dict,
    g2_ckpt: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
) -> dict:
    """D3.1 Model-Free Fingerprint Audit, D3.2 Coordinate-Free RKHS Ridge, D3.3 Post-Decoder Composition."""
    t0 = time.time()
    micro = mb_pack["micro"]
    catalog = mb_pack["catalog"]
    grams = mb_pack["grams"]
    bases = g2_ckpt["bases"]
    synth_tr, synth_ho = ds_pack["synth_train"], ds_pack["synth_holdout"]
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}

    sel_tr_a64 = _pick_stratified_sub_positions(probes["splits"]["train_fp_a"], seed=101, per_task=64)
    sel_va64 = _pick_stratified_sub_positions(probes["splits"]["val_b_fp"], seed=301, per_task=64)
    sraw_A = _compute_s_raw_for_split("train_fp_a", catalog, probes, probe, phys, bases)
    sraw_A64 = _compute_s_raw_for_split("train_fp_a", catalog, probes, probe, phys, bases, sel_pos=sel_tr_a64)
    sraw_V64 = _compute_s_raw_for_split("val_b_fp", catalog, probes, probe, phys, bases, sel_pos=sel_va64)
    sraw_Aud = _compute_s_raw_for_split("audit3_int", catalog, probes, probe, phys, bases)

    # Exact linear composition of S_raw for synth_train & synth_holdout (on matching 64/task tokens)
    def build_synth_sraw(specs_by_b: dict, base_sraw: torch.Tensor) -> torch.Tensor:
        rows = []
        for b in BLOCKS_8:
            for sp in specs_by_b[b]:
                acc = torch.zeros((128, 768), dtype=torch.float32)
                for fid_s, w_s in zip(sp["fids"], sp["weights"]):
                    acc.add_(base_sraw[int(fid_s)], alpha=float(w_s))
                rows.append(acc)
        return torch.stack(rows, dim=0)

    sraw_syn_trA = build_synth_sraw(synth_tr["specs_by_block"], sraw_A64)
    sraw_ho_val = build_synth_sraw(synth_ho["specs_by_block"], sraw_V64)
    sraw_ho_aud = build_synth_sraw(synth_ho["specs_by_block"], sraw_Aud)

    # Frozen Lorentz-64D Phase 3 tangent embeddings
    enc_p3 = V83FactorEncoder("lorentz", 64, "even").to(DEVICE)
    enc_p3.load_state_dict(models_ckpt["variants"]["lorentz_64d"]["phase3_joint"]["encoder"])
    enc_p3.eval()
    u_A = log_origin_smooth(enc_p3.encode(fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE))).cpu()
    u_V = log_origin_smooth(enc_p3.encode(fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE))).cpu()
    u_Aud = log_origin_smooth(enc_p3.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))).cpu()
    u_syn_trA = log_origin_smooth(enc_p3.encode(synth_tr["x_even_A"].to(DEVICE), synth_tr["s_hat_A"].to(DEVICE))).cpu()
    u_ho_val = log_origin_smooth(enc_p3.encode(synth_ho["x_even_val"].to(DEVICE), synth_ho["s_hat_val"].to(DEVICE))).cpu()
    u_ho_aud = log_origin_smooth(enc_p3.encode(synth_ho["x_even_aud"].to(DEVICE), synth_ho["s_hat_aud"].to(DEVICE))).cpu()

    # D3.1: Model-Free Fingerprint Identifiability + Near-Collisions + Sign-Flip Check
    xA_n = F.normalize(fp_ab["x_even_A"], dim=1).to(DEVICE)
    xAud_n = F.normalize(fp_ab["x_even_aud"], dim=1).to(DEVICE)
    sA_f = fp_ab["s_hat_A"].flatten(1).to(DEVICE)
    sAud_f = fp_ab["s_hat_aud"].flatten(1).to(DEVICE)
    srA_f = sraw_A.flatten(1).to(DEVICE)
    srAud_f = sraw_Aud.flatten(1).to(DEVICE)

    def rep_vec(kind_r: str, is_aud: bool) -> torch.Tensor:
        if kind_r == "x_even":
            return xAud_n if is_aud else xA_n
        elif kind_r == "x_even_plus_s_hat":
            x = xAud_n if is_aud else xA_n
            s = F.normalize(sAud_f if is_aud else sA_f, dim=1)
            return F.normalize(torch.cat((x, s), dim=1), dim=1)
        elif kind_r == "s_raw_unnorm":
            return (srAud_f if is_aud else srA_f)
        else:
            return (u_Aud if is_aud else u_A).to(DEVICE)

    d31_res = {}
    for kind_r in ("x_even", "x_even_plus_s_hat", "s_raw_unnorm", "lorentz_64d_tangent"):
        va, vb = rep_vec(kind_r, False), rep_vec(kind_r, True)
        if kind_r == "s_raw_unnorm":
            d_mat = torch.cdist(va, vb, p=2.0)
        else:
            d_mat = torch.cdist(va, vb, p=2.0)
        self_d = d_mat.diagonal()
        other_mask = ~torch.eye(len(va), device=DEVICE, dtype=torch.bool)
        snr = float(d_mat[other_mask].mean() / self_d.mean().clamp_min(1e-12))
        top1 = float((d_mat.argmin(dim=1) == torch.arange(len(va), device=DEVICE)).float().mean())

        # Same-block near-collision rate on audit3_int: top 1% closest pairs whose functional FVU > 0.25
        coll_cnt, tot_close = 0, 0
        for b in BLOCKS_8:
            fids = micro["fids_by_block"][b]
            m_aud = grams[("audit3_int", b)].to(DEVICE)
            a_t = micro["alpha_true_by_block"][b].to(DEVICE)
            vb_blk = vb[fids]
            d_bb = torch.cdist(vb_blk, vb_blk, p=2.0)
            rr, cc = torch.triu_indices(len(fids), len(fids), offset=1, device=DEVICE)
            dp = d_bb[rr, cc]
            k_close = max(1, int(0.01 * len(dp)))
            c_idx = torch.topk(-dp, k_close).indices
            for p_idx in c_idx.tolist():
                i1, i2 = int(rr[p_idx]), int(cc[p_idx])
                f12 = float(gram_fvu(a_t[i1 : i1 + 1], a_t[i2 : i2 + 1], m_aud, eps0_rms).item())
                f21 = float(gram_fvu(a_t[i2 : i2 + 1], a_t[i1 : i1 + 1], m_aud, eps0_rms).item())
                if min(f12, f21) > 0.25:
                    coll_cnt += 1
                tot_close += 1
        d31_res[kind_r] = {
            "cross_view_snr_other_over_self": round(snr, 3),
            "top1_cross_view_nn_acc": round(top1, 4),
            "top1pct_closest_pair_collision_frac_fvu_gt_025": round(coll_cnt / max(tot_close, 1), 4),
        }

    # Explicit Sign-Flip check (-Y_i vs +Y_i): op_mode='even' has 0.0 distance under Y -> -Y!
    enc_signed_check = enc_p3.op_mode  # 'even'
    z_pos = enc_p3.encode(fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE))
    z_neg = enc_p3.encode(fp_ab["x_even_aud"].to(DEVICE), -fp_ab["s_hat_aud"].to(DEVICE))
    sign_flip_lorentz_dist = float((log_origin_smooth(z_pos) - log_origin_smooth(z_neg)).norm(dim=-1).max())
    sign_flip_sraw_dist = float((sraw_Aud - (-sraw_Aud)).flatten(1).norm(dim=-1).mean())
    d31_sign_flip = {
        "winning_op_mode_in_7004e62": enc_signed_check,
        "max_encoder_z_dist_between_Y_and_negY": round(sign_flip_lorentz_dist, 6),
        "mean_S_raw_L2_dist_between_Y_and_negY": round(sign_flip_sraw_dist, 4),
    }

    # D3.2: Coordinate-Free Function-Space RKHS / Linear Ridge Identifiability
    def _build_kernel(xa: torch.Tensor, xb: torch.Tensor, linear_only: bool) -> torch.Tensor:
        if linear_only:
            return xa @ xb.T
        xa_n, xb_n = F.normalize(xa, dim=1), F.normalize(xb, dim=1)
        sim = xa_n @ xb_n.T
        dsq = (2.0 - 2.0 * sim).clamp_min(0.0)
        return 0.5 * sim + 0.5 * torch.exp(-2.0 * dsq)

    def _feat_pack(feat_name: str):
        if feat_name == "x_even":
            mu = fp_ab["x_even_A"].mean(0).to(DEVICE)
            sd = fp_ab["x_even_A"].std(0).clamp_min(1e-4).to(DEVICE)
            return {
                "tr": (fp_ab["x_even_A"].to(DEVICE) - mu) / sd,
                "va": (fp_ab["x_even_val"].to(DEVICE) - mu) / sd,
                "au": (fp_ab["x_even_aud"].to(DEVICE) - mu) / sd,
                "syn_tr": (synth_tr["x_even_A"].to(DEVICE) - mu) / sd,
                "syn_va": (synth_ho["x_even_val"].to(DEVICE) - mu) / sd,
                "syn_au": (synth_ho["x_even_aud"].to(DEVICE) - mu) / sd,
                "linear": False,
            }
        elif feat_name == "x_even_plus_s_hat":
            mu = fp_ab["x_even_A"].mean(0).to(DEVICE)
            sd = fp_ab["x_even_A"].std(0).clamp_min(1e-4).to(DEVICE)
            sc = math.sqrt(float(128 * 768))
            def cat_f(xe, sh):
                return torch.cat((F.normalize((xe.to(DEVICE) - mu) / sd, dim=1), F.normalize(sh.flatten(1).to(DEVICE) * sc, dim=1)), dim=1)
            return {
                "tr": cat_f(fp_ab["x_even_A"], fp_ab["s_hat_A"]),
                "va": cat_f(fp_ab["x_even_val"], fp_ab["s_hat_val"]),
                "au": cat_f(fp_ab["x_even_aud"], fp_ab["s_hat_aud"]),
                "syn_tr": cat_f(synth_tr["x_even_A"], synth_tr["s_hat_A"]),
                "syn_va": cat_f(synth_ho["x_even_val"], synth_ho["s_hat_val"]),
                "syn_au": cat_f(synth_ho["x_even_aud"], synth_ho["s_hat_aud"]),
                "linear": False,
            }
        elif feat_name == "s_raw_linear":
            return {
                "tr": sraw_A.flatten(1).to(DEVICE),
                "va": sraw_V64.flatten(1).to(DEVICE),
                "au": sraw_Aud.flatten(1).to(DEVICE),
                "syn_tr": sraw_syn_trA.flatten(1).to(DEVICE),
                "syn_va": sraw_ho_val.flatten(1).to(DEVICE),
                "syn_au": sraw_ho_aud.flatten(1).to(DEVICE),
                "linear": True,
            }
        else:
            return {
                "tr": u_A.to(DEVICE), "va": u_V.to(DEVICE), "au": u_Aud.to(DEVICE),
                "syn_tr": u_syn_trA.to(DEVICE), "syn_va": u_ho_val.to(DEVICE), "syn_au": u_ho_aud.to(DEVICE),
                "linear": False,
            }

    n_syn_tr_b = len(synth_tr["alphas_by_block"][5])
    n_syn_ho_b = len(synth_ho["alphas_by_block"][5])
    d32_res = {}
    for fname in ("x_even", "x_even_plus_s_hat", "s_raw_linear", "lorentz_64d_tangent"):
        fpk = _feat_pack(fname)
        is_lin = fpk["linear"]
        t2_fvus, d1_oof_fvus, t4_syn_fvus = [], [], []
        for b_idx, b in enumerate(BLOCKS_8):
            fids = micro["fids_by_block"][b]
            a_real = micro["alpha_true_by_block"][b].to(DEVICE)
            m_val = grams[("val_b_fp", b)].to(DEVICE)
            m_aud = grams[("audit3_int", b)].to(DEVICE)

            # (i) Known factors cross-view T2
            xtr, xva, xau = fpk["tr"][fids], fpk["va"][fids], fpk["au"][fids]
            ktr = _build_kernel(xtr, xtr, is_lin)
            kva, kau = _build_kernel(xva, xtr, is_lin), _build_kernel(xau, xtr, is_lin)
            sc_k = float(ktr.diagonal().mean().clamp_min(1e-8))
            best_l, best_vf = 1e-2, 1e9
            for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                w_v = kva @ torch.linalg.pinv(ktr + (lam * sc_k) * torch.eye(len(xtr), device=DEVICE))
                fv = float(gram_fvu(w_v @ a_real, a_real, m_val, eps0_rms).mean())
                if fv < best_vf:
                    best_vf, best_l = fv, lam
            w_au = kau @ torch.linalg.pinv(ktr + (best_l * sc_k) * torch.eye(len(xtr), device=DEVICE))
            t2_fvus.extend(gram_fvu(w_au @ a_real, a_real, m_aud, eps0_rms).cpu().tolist())

            # (ii) 5-Fold Unseen Real Factor Holdout D1 OOF
            for fold in range(5):
                tr_p = [p for p, f in enumerate(fids) if fold_of_fid[f] != fold]
                ho_p = [p for p, f in enumerate(fids) if fold_of_fid[f] == fold]
                if not ho_p:
                    continue
                ktr_f = ktr[tr_p][:, tr_p]
                kva_f = kva[tr_p][:, tr_p]
                kau_f = kau[ho_p][:, tr_p]
                sc_f = float(ktr_f.diagonal().mean().clamp_min(1e-8))
                bl_f, bvf_f = 1e-2, 1e9
                for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                    w_vf = kva_f @ torch.linalg.pinv(ktr_f + (lam * sc_f) * torch.eye(len(tr_p), device=DEVICE))
                    fv_f = float(gram_fvu(w_vf @ a_real[tr_p], a_real[tr_p], m_val, eps0_rms).mean())
                    if fv_f < bvf_f:
                        bvf_f, bl_f = fv_f, lam
                w_hf = kau_f @ torch.linalg.pinv(ktr_f + (bl_f * sc_f) * torch.eye(len(tr_p), device=DEVICE))
                d1_oof_fvus.extend(gram_fvu(w_hf @ a_real[tr_p], a_real[ho_p], m_aud, eps0_rms).cpu().tolist())

            # (iii) Unseen Synthetic Mixtures T4
            st0, st1 = b_idx * n_syn_tr_b, (b_idx + 1) * n_syn_tr_b
            sh0, sh1 = b_idx * n_syn_ho_b, (b_idx + 1) * n_syn_ho_b
            xtr_s = torch.cat((fpk["tr"][fids], fpk["syn_tr"][st0:st1]), dim=0)
            atr_s = torch.cat((a_real, synth_tr["alphas_by_block"][b].to(DEVICE)), dim=0)
            ktr_s = _build_kernel(xtr_s, xtr_s, is_lin)
            kva_s = _build_kernel(fpk["syn_va"][sh0:sh1], xtr_s, is_lin)
            kau_s = _build_kernel(fpk["syn_au"][sh0:sh1], xtr_s, is_lin)
            sc_s = float(ktr_s.diagonal().mean().clamp_min(1e-8))
            a_ho_s = synth_ho["alphas_by_block"][b].to(DEVICE)
            bl_s, bvf_s = 1e-2, 1e9
            for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                w_vs = kva_s @ torch.linalg.pinv(ktr_s + (lam * sc_s) * torch.eye(len(xtr_s), device=DEVICE))
                fvs = float(gram_fvu(w_vs @ atr_s, a_ho_s, m_val, eps0_rms).mean())
                if fvs < bvf_s:
                    bvf_s, bl_s = fvs, lam
            w_hs = kau_s @ torch.linalg.pinv(ktr_s + (bl_s * sc_s) * torch.eye(len(xtr_s), device=DEVICE))
            t4_syn_fvus.extend(gram_fvu(w_hs @ atr_s, a_ho_s, m_aud, eps0_rms).cpu().tolist())

        d32_res[fname] = {
            "known_cross_view_T2_fvu_mean": round(float(np.mean(t2_fvus)), 5),
            "unseen_factor_D1_5fold_oof_fvu_mean": round(float(np.mean(d1_oof_fvus)), 5),
            "unseen_synth_T4_fvu_mean": round(float(np.mean(t4_syn_fvus)), 5),
        }
        print(f"  [D3.2 RKHS {fname:20s}] T2={d32_res[fname]['known_cross_view_T2_fvu_mean']:.4f} | D1_unseen={d32_res[fname]['unseen_factor_D1_5fold_oof_fvu_mean']:.4f} | T4_synth={d32_res[fname]['unseen_synth_T4_fvu_mean']:.4f}", flush=True)

    # D3.3: Post-Decoder RW Linear Composition vs Pre-Encoder Mixture Re-Encoding on all 768 synth_holdout
    d33_res = {}
    for vname, pkey in (("lorentz_64d", "phase2_frozen"), ("lorentz_64d", "phase3_joint"), ("lorentz_32d", "phase3_joint"), ("euclidean_64d", "phase3_joint")):
        vdata = models_ckpt["variants"][vname]
        pred_aud_factors = _decode_frozen_7004e62_variant(vdata, pkey, str(models_ckpt["op_mode"]), fp_ab["x_even_aud"], fp_ab["s_hat_aud"], micro, m_l_by_blk)
        post_alpha_by_b, pruned_c_by_b, true_c_syn_by_b = {}, {}, {}
        intra_g, cross_g = [], []
        for b_idx, b in enumerate(BLOCKS_8):
            bas = micro["basis_by_block"][b]
            r_mat = bas["R_mat"].to(DEVICE)
            w_norm = bas["prim_w"].to(DEVICE).norm(dim=1)
            pa_b = pred_aud_factors[b].to(DEVICE)
            specs = synth_ho["specs_by_block"][b]
            comp_a_b = torch.zeros((len(specs), bas["m_l"]), device=DEVICE, dtype=torch.float32)
            pruned_c_b = torch.zeros((len(specs), bas["p_l_unique"]), device=DEVICE, dtype=torch.float32)
            true_c_b = synth_ho["alphas_by_block"][b].to(DEVICE) @ r_mat.T
            for i_s, sp in enumerate(specs):
                for f_id, w_v in zip(sp["fids"], sp["weights"]):
                    _, pos = micro["fid_to_blk_pos"][int(f_id)]
                    comp_a_b[i_s].add_(pa_b[pos], alpha=float(w_v))
                c_raw = r_mat @ comp_a_b[i_s]
                k_true = max(1, int((true_c_b[i_s].abs() > 1e-12).sum().item()))
                e_vec = c_raw.abs() * w_norm
                nnz = int((e_vec > 1e-12).sum().item())
                top_idx = torch.topk(e_vec, min(k_true, nnz)).indices
                pruned_c_b[i_s, top_idx] = c_raw[top_idx]

            post_alpha_by_b[b] = comp_a_b.cpu()
            pruned_c_by_b[b] = pruned_c_b.cpu()
            true_c_syn_by_b[b] = true_c_b.cpu()
            fvs = gram_fvu(comp_a_b, synth_ho["alphas_by_block"][b].to(DEVICE), grams[("audit3_int", b)].to(DEVICE), eps0_rms).cpu().tolist()
            for v_f, sp in zip(fvs, specs):
                if sp["is_cross_task"]:
                    cross_g.append(v_f)
                else:
                    intra_g.append(v_f)

        rw_post = evaluate_physical_rw_fvu(post_alpha_by_b, synth_ho["alphas_by_block"], micro, h_aud_by_b, eps0_rms)
        rw_post_1x = evaluate_c_prim_physical_rw_fvu(pruned_c_by_b, true_c_syn_by_b, micro, h_aud_by_b, eps0_rms)
        d33_res[f"{vname}|{pkey}"] = {
            "post_decoder_rw_compose_raw": {**rw_post, "intra_mean": round(float(np.mean(intra_g)), 5), "cross_mean": round(float(np.mean(cross_g)), 5)},
            "post_decoder_rw_compose_matched_1x_l0": rw_post_1x,
        }
        print(f"  [D3.3 {vname:13s}|{pkey:13s}] Post-Dec raw={rw_post['rw_exec_fvu_mean']:.4f} (med={rw_post['rw_exec_fvu_median']:.4f}, L0={rw_post['pred_unique_prim_l0_mean']:.1f}) | matched_1x={rw_post_1x['rw_exec_fvu_mean']:.4f} (L0={rw_post_1x['pred_unique_prim_l0_mean']:.1f})", flush=True)

    return {
        "d31_model_free_fingerprint_audit": d31_res,
        "d31_sign_flip_blindness": d31_sign_flip,
        "d32_coordinate_free_rkhs_ridge": d32_res,
        "d33_post_decoder_rw_composition_768_blind": d33_res,
        "runtime_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step4_rep = json.loads((V83_REPORTS_DIR / "step4_v83_blind_decoder_and_flow_report.json").read_text())
    assert step4_rep["provenance"]["H_unified"] == "0792123cb1b26492bdcb966d937c0a66a267b493fb6b8879162f9042dfb003c7"
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(B512_CACHE_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(B512_ARTIFACTS_DIR / "g2_space_models_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)
    models_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_models.pt", map_location="cpu", weights_only=False)
    ub_ckpt = torch.load(V83_ARTIFACTS_DIR / "v83_direct_upper_bound.pt", map_location="cpu", weights_only=False)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    isolation = verify_four_way_split_isolation(probe, probes)
    assert isolation["test_dataset_loads"] == 0

    micro = mb_pack["micro"]
    catalog = mb_pack["catalog"]
    eps0_rms = float(mb_pack["eps0_rms"])
    eps0_s = float(mb_pack["eps0_s"])
    bases = g2_ckpt["bases"]
    w_inter = g2_ckpt["w_inter"]
    layers_np = np.array([it["layer"] for it in catalog], dtype=np.int64)
    tok_sub_42 = probes["tok_sub_indices"]
    h_aud_by_b = {b: probes["splits"]["audit3_int"]["h"][b][:, tok_sub_42, :].reshape(-1, 768).float() for b in BLOCKS_8}

    d2_a = run_d2_part_a_l0_anatomy(
        models_ckpt, ub_ckpt, fp_ab, micro, mb_pack["grams"], catalog, h_aud_by_b, wrapper, heads, probe, probes, phys, eps0_rms
    )
    fold_of_fid = build_5fold_stratified_factor_splits(micro, catalog, seed=2026)
    d1_oracle, oracle_fvu_per_fid = run_oracle_nnls_train_span(fold_of_fid, micro, mb_pack["grams"], h_aud_by_b, eps0_rms)

    comp_a = compute_split_fingerprints_and_affinities_b5_b12("train_fp_a", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_b = compute_split_fingerprints_and_affinities_b5_b12("train_fp_b", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_val = compute_split_fingerprints_and_affinities_b5_b12("val_b_fp", catalog, probes, probe, phys, bases, eps0_rms, eps0_s=eps0_s)
    comp_pack = {"comp_a": comp_a, "comp_b": comp_b, "comp_val": comp_val}

    d1_cv = run_d1_factor_holdout(
        fold_of_fid, oracle_fvu_per_fid, models_ckpt, fp_ab, ds_pack, mb_pack, comp_pack, w_inter, layers_np, h_aud_by_b, eps0_rms
    )
    d2_b = run_d2_part_b_output_interfaces(fold_of_fid, models_ckpt, fp_ab, ds_pack, mb_pack, probes, h_aud_by_b, eps0_rms)
    d3 = run_d3_identifiability_and_composition(
        fold_of_fid, models_ckpt, fp_ab, ds_pack, mb_pack, probes, probe, phys, g2_ckpt, h_aud_by_b, eps0_rms
    )

    prov = compute_transitive_stage_provenance(
        "MHRON_V83_Frozen7004e62_Diagnostics_D1_D2_D3",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step4_upstream_H_unified": step4_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"frozen_baseline_commit": "7004e62", "diagnostics": ["D1", "D2", "D3"], "ec_loop_executed": False},
    )
    rep = {
        "frozen_baseline_commit": "7004e62d9e31e081a62d37bf56054cc578ad40c0",
        "data_split_isolation": isolation,
        "D1_factor_id_holdout": {"d10_oracle_nnls_train_span": d1_oracle, **d1_cv},
        "D2_l0_anatomy_and_output_coordinates": {"d2a_posthoc_l0_anatomy_and_pruning": d2_a, **d2_b},
        "D3_fingerprint_identifiability_and_composition": d3,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(rep, REPORTS_DIR / "v83_d1_d2_d3_diagnostics_report.json")
    print(f"[V8.3 Diagnostics D1-D3] COMPLETE in {time.time() - t0:.1f}s (test_dataset_loads={isolation['test_dataset_loads']})", flush=True)


if __name__ == "__main__":
    main()
