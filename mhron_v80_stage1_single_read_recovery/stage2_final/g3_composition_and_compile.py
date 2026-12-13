"""MHRON V8.0 Stage II — Gate G3: Capability Composition, Explicit Output Bias Debiasing,
Pre-Locked Validation Selection, Blind audit3_int Structural Check & One-Shot test_dataset Evaluation.
"""
import datetime
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_slim import ARTIFACTS_DIR as SLIM_ARTIFACTS_DIR
from stage2_slim.cache_utils import verify_or_tag_cache
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import lorentz_dist_sq_matrix
from stage2_slim.sparse_native_solver import (
    build_or_load_test_hb4_cache,
    eval_compiled_delta_on_states,
    evaluate_clip_test_datasets,
    get_ls2_vec,
    propagate_compiled_ln2,
    solve_sparse_native_mlp,
)
from stage2_final import ARTIFACTS_DIR, REPORTS_DIR
from stage2_final.g2_lorentz_space import LorentzFactorEncoder
from stage2_v80.data_splits import (
    BLOCKS,
    DEVICE,
    TASKS,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)


def compose_explicit_output_bias(
    raw_biases: Dict[Tuple[int, int], torch.Tensor],
    block: int,
    task_energy_fracs: Dict[int, float],
    device: torch.device = DEVICE,
) -> Tuple[torch.Tensor, dict]:
    """
    Explicit constant out_bias_phys combination rule:
      (G_bias)_{uv} = max(0, cos(b_{t_u, l}, b_{t_v, l}))
      beta = (G_bias + 1e-3 * I)^{-1} eta
      b_{S, l} = sum_u beta_u b_{t_u, l}
    Preserves orthogonal offsets cleanly without M-fold DC drift inflation when biases overlap.
    """
    active_tasks = sorted([t for t, ef in task_energy_fracs.items() if ef > 1e-8])
    if not active_tasks:
        return torch.zeros(768, device=device, dtype=torch.float32), {"tasks": [], "beta": [], "norm": 0.0}

    b_vecs = [raw_biases[(block, t)].float().to(device) for t in active_tasks]
    eta = torch.tensor([float(task_energy_fracs[t]) for t in active_tasks], device=device, dtype=torch.float32)
    m = len(active_tasks)
    if m == 1:
        beta = eta
    else:
        b_mat = torch.stack(b_vecs, dim=0)  # [M, 768]
        b_norm = b_mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        b_unit = b_mat / b_norm
        g_bias = (b_unit @ b_unit.T).clamp_min(0.0)
        beta = torch.linalg.solve(g_bias + 1e-3 * torch.eye(m, device=device, dtype=torch.float32), eta)

    b_out = torch.zeros(768, device=device, dtype=torch.float32)
    for idx_u, bv in enumerate(b_vecs):
        b_out = b_out + beta[idx_u] * bv

    meta = {
        "tasks": [TASKS[t] for t in active_tasks],
        "eta": [round(float(x), 4) for x in eta.tolist()],
        "beta": [round(float(x), 4) for x in beta.tolist()],
        "bias_out_l2": round(float(b_out.norm()), 4),
    }
    return b_out, meta


@torch.no_grad()
def build_executable_slots_for_factors(
    catalog: List[dict],
    raw_thetas: Dict[Tuple[int, int], torch.Tensor],
    raw_biases: Dict[Tuple[int, int], torch.Tensor],
    block: int,
    factor_weights: Dict[int, float],
    device: torch.device = DEVICE,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], dict]:
    """
    Collapse weighted overlapping factors into exact executable 5-tuple (r, b, tau, w_eff, b_{S,l})
    plus explicit output-bias metadata.
    """
    by_task_fids: Dict[int, List[Tuple[int, float]]] = {}
    task_energy_fracs: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}

    for fid, wt in factor_weights.items():
        if abs(wt) <= 1e-8:
            continue
        item = catalog[fid]
        if item["block"] != block:
            continue
        t_idx = item["task_idx"]
        by_task_fids.setdefault(t_idx, []).append((fid, float(wt)))
        g_orig = max(abs(item["gamma"]), 1e-6)
        task_energy_fracs[t_idx] += item["p_bar"] * min(abs(float(wt)) / g_orig, 1.0)

    for t in range(3):
        task_energy_fracs[t] = min(1.0, task_energy_fracs[t])

    r_l, b_l, t_l, w_l = [], [], [], []
    for t_idx, pairs in sorted(by_task_fids.items()):
        th = raw_thetas[(block, t_idx)].to(device)
        prim_coeff = torch.zeros(th.shape[0], device=device, dtype=torch.float32)
        for fid, wt in pairs:
            item = catalog[fid]
            pids = item["prim_ids"].to(device)
            pw = item["prim_weights"].to(device) * float(wt)
            prim_coeff.index_add_(0, pids, pw)
        keep = prim_coeff.abs() > 1e-6
        if keep.any():
            th_k = th[keep]
            c_k = prim_coeff[keep]
            r_l.append(th_k[:, :768])
            b_l.append(th_k[:, 768])
            t_l.append(th_k[:, 769])
            w_l.append(th_k[:, 770:] * c_k[:, None])

    b_out, bias_meta = compose_explicit_output_bias(raw_biases, block, task_energy_fracs, device=device)
    if not r_l:
        em = torch.empty((0, 768), device=device, dtype=torch.float32)
        ev = torch.empty((0,), device=device, dtype=torch.float32)
        return (em, ev, ev, em, b_out), bias_meta
    slots = (torch.cat(r_l, 0), torch.cat(b_l, 0), torch.cat(t_l, 0), torch.cat(w_l, 0), b_out)
    return slots, bias_meta


@torch.no_grad()
def compute_train_signed_factor_cosine(
    catalog: List[dict],
    probes: dict,
    precomp: dict,
    eps0_rms: float,
) -> Dict[int, torch.Tensor]:
    """Compute signed Frobenius cosine matrix [N_Fb, N_Fb] per block STRICTLY on train_fp_a U train_fp_b."""
    tok_sub = probes["tok_sub_indices"]
    out: Dict[int, torch.Tensor] = {}
    for b in BLOCKS:
        fids_b = [item["fid"] for item in catalog if item["block"] == b]
        n_fb = len(fids_b)
        fid_to_pos = {fid: pos for pos, fid in enumerate(fids_b)}
        h_ab = torch.cat(
            (probes["splits"]["train_fp_a"]["h"][b][:, tok_sub, :], probes["splits"]["train_fp_b"]["h"][b][:, tok_sub, :]),
            dim=0,
        ).reshape(-1, 768).float()
        n_tok = len(h_ab)

        a_by_t = {}
        for t in range(3):
            a_parts = [activate_phys(hc.to(DEVICE), precomp["thetas"][(b, t)].to(DEVICE)).cpu() for hc in h_ab.split(4096)]
            a_by_t[t] = torch.cat(a_parts, dim=0)

        gram = torch.zeros((n_fb, n_fb), device=DEVICE, dtype=torch.float32)
        nsq = torch.zeros(n_fb, device=DEVICE, dtype=torch.float32)
        for p0 in range(0, n_tok, 1024):
            p1 = min(n_tok, p0 + 1024)
            tc = p1 - p0
            y_c = torch.empty((n_fb, tc * 768), device=DEVICE, dtype=torch.float16)
            for t in range(3):
                ac = a_by_t[t][p0:p1].to(DEVICE)
                wf = precomp["thetas"][(b, t)][:, 770:].to(DEVICE)
                for fid in fids_b:
                    item = catalog[fid]
                    if item["task_idx"] != t:
                        continue
                    pids = item["prim_ids"].to(DEVICE)
                    pw = item["prim_weights"].to(DEVICE) * item["gamma"]
                    yc = (ac[:, pids] * pw[None, :]) @ wf[pids]
                    y_c[fid_to_pos[fid]] = yc.reshape(-1).half()
            yf = y_c.float()
            gram.addmm_(yf, yf.T)
            nsq += yf.square().sum(dim=1)
        rn = nsq.clamp_min(0.0).sqrt()
        cos_mat = (gram / (rn[:, None] * rn[None, :] + (eps0_rms ** 2) * float(n_tok))).clamp(-1.0, 1.0).cpu()
        cos_mat.fill_diagonal_(1.0)
        out[b] = cos_mat
        del a_by_t, gram
        torch.cuda.empty_cache()
    return out


def apply_composition_policy(
    policy: str,
    catalog: List[dict],
    block: int,
    base_weights: Dict[int, float],
    z_all: torch.Tensor,
    q05_cross_d: float,
    signed_cos_blk: torch.Tensor,
    tau_signed: float = 0.15,
) -> Tuple[Dict[int, float], dict]:
    """
    Non-dogmatic Lorentz candidate proposal:
      - S0_additive_union: unweighted factor weights
      - S1_geom_dup_attenuate: for geometry-proposed cross-task pairs (d_H <= q05) with r_signed >= tau_signed
        (default 0.15, >5x background q95(|r_signed|) on sparse token-response matrices),
        attenuate redundant double-counting via w_a /= (1 + sum_{cross_dup} r_signed)
      - S2_geom_dup_and_opposition_damp: S1 + damp pairs with r_signed <= -tau_signed by 0.75
    """
    if policy == "S0_additive_union":
        return dict(base_weights), {"proposed_pairs": 0, "dup_attenuated_pairs": 0, "opp_damped_pairs": 0}

    fids_b = [item["fid"] for item in catalog if item["block"] == block]
    fid_to_pos = {fid: pos for pos, fid in enumerate(fids_b)}
    sel_fids = sorted(base_weights.keys())
    if len(sel_fids) < 2:
        return dict(base_weights), {"proposed_pairs": 0, "dup_attenuated_pairs": 0, "opp_damped_pairs": 0}

    sel_t = torch.tensor(sel_fids, device=z_all.device, dtype=torch.long)
    d_sel = lorentz_dist_sq_matrix(z_all[sel_t], z_all[sel_t]).clamp_min(0.0).sqrt().cpu()

    dup_sum: Dict[int, float] = {fid: 0.0 for fid in sel_fids}
    opp_flag: Dict[int, bool] = {fid: False for fid in sel_fids}
    n_prop, n_dup, n_opp = 0, 0, 0

    for i in range(len(sel_fids)):
        fi = sel_fids[i]
        ti = catalog[fi]["task_idx"]
        pi = fid_to_pos[fi]
        for j in range(i + 1, len(sel_fids)):
            fj = sel_fids[j]
            if catalog[fj]["task_idx"] == ti:
                continue
            dij = float(d_sel[i, j])
            if dij <= q05_cross_d:
                n_prop += 1
                pj = fid_to_pos[fj]
                rs = float(signed_cos_blk[pi, pj])
                if rs >= tau_signed:
                    n_dup += 1
                    dup_sum[fi] += rs
                    dup_sum[fj] += rs
                elif policy == "S2_geom_dup_and_opposition_damp" and rs <= -tau_signed:
                    n_opp += 1
                    opp_flag[fi] = True
                    opp_flag[fj] = True

    out_w = {}
    for fid, w0 in base_weights.items():
        w_new = float(w0) / (1.0 + dup_sum[fid])
        if opp_flag[fid]:
            w_new *= 0.75
        out_w[fid] = w_new
    return out_w, {"proposed_pairs": n_prop, "dup_attenuated_pairs": n_dup, "opp_damped_pairs": n_opp}


def select_top_factors(catalog: List[dict], t_idx: int, block: int, energy_frac: float = 1.0, top_k: int = None) -> Dict[int, float]:
    cands = sorted(
        [item for item in catalog if item["task_idx"] == t_idx and item["block"] == block],
        key=lambda x: x["p_bar"],
        reverse=True,
    )
    if top_k is not None:
        return {item["fid"]: item["gamma"] for item in cands[:top_k]}
    if energy_frac >= 0.9999:
        return {item["fid"]: item["gamma"] for item in cands}
    picked = {}
    acc = 0.0
    tot = sum(item["p_bar"] for item in cands)
    for item in cands:
        picked[item["fid"]] = item["gamma"]
        acc += item["p_bar"]
        if acc >= energy_frac * tot:
            break
    return picked


def build_g3_cooccurrence_proof(catalog: List[dict]) -> dict:
    """Programmatically build full [N_factors, N_factors] and [3, 3] co-occurrence matrices before cross-task merge."""
    n_f = len(catalog)
    co_fac = np.zeros((n_f, n_f), dtype=np.int64)
    co_task = np.zeros((3, 3), dtype=np.int64)

    prior_sets = []
    # 1) Gate G3 lambda calibration on B5 (3 single tasks)
    for t_idx in range(3):
        fids = [item["fid"] for item in catalog if item["block"] == 5 and item["task_idx"] == t_idx]
        prior_sets.append(fids)
    # 2) Single-expert compilation across {B5, B6, B7} x {MNIST, Cars, DTD}
    for t_idx in range(3):
        for b in BLOCKS:
            fids = [item["fid"] for item in catalog if item["block"] == b and item["task_idx"] == t_idx]
            prior_sets.append(fids)

    for fids in prior_sets:
        idx = np.array(fids, dtype=np.int64)
        co_fac[np.ix_(idx, idx)] += 1
        ts = sorted({catalog[f]["task_idx"] for f in fids})
        for ti in ts:
            for tj in ts:
                co_task[ti, tj] += 1

    cross_fac_pairs = 0
    for i in range(n_f):
        ti = catalog[i]["task_idx"]
        diff = [j for j in range(n_f) if catalog[j]["task_idx"] != ti]
        cross_fac_pairs += int(co_fac[i, diff].sum())
    cross_task_sets = int(co_task.sum() - np.trace(co_task))
    assert cross_fac_pairs == 0 and cross_task_sets == 0
    return {
        "matrix_shape_factor": [n_f, n_f],
        "matrix_shape_task": [3, 3],
        "task_order": list(TASKS),
        "task_cooccurrence_matrix_3x3": co_task.tolist(),
        "total_cross_task_factor_pair_cooccurrences": int(cross_fac_pairs),
        "total_cross_task_set_cooccurrences": int(cross_task_sets),
        "all_cross_task_combinations_strictly_unseen": True,
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t_start = time.time()

    # Hard G1 & G2 gate blockers
    for rname, key in (("g1_factor_discovery_report.json", "g1_passed"), ("g2_lorentz_organization_report.json", "g2_passed")):
        rp = REPORTS_DIR / rname
        if not rp.exists():
            raise RuntimeError(f"Hard Gate Blocker: missing {rp}")
        rdata = json.loads(rp.read_text(encoding="utf-8"))
        if not rdata.get(key, False):
            raise RuntimeError(f"Hard Gate Blocker: {key} is False in {rp}")

    cache_prov = {
        "probes_base_B567": verify_or_tag_cache(SLIM_ARTIFACTS_DIR / "probes_base_B567.pt", code_version="route_a_v1"),
        "precomp_1b": verify_or_tag_cache(SLIM_ARTIFACTS_DIR / "precomp_1b.pt", code_version="route_a_v1"),
    }
    probes = torch.load(SLIM_ARTIFACTS_DIR / "probes_base_B567.pt", map_location="cpu", weights_only=False)
    precomp = torch.load(SLIM_ARTIFACTS_DIR / "precomp_1b.pt", map_location="cpu", weights_only=False)
    g2_ckpt = torch.load(ARTIFACTS_DIR / "g2_lorentz_models.pt", map_location="cpu", weights_only=False)

    catalog = g2_ckpt["catalog"]
    raw_thetas = precomp["thetas"]
    raw_biases = precomp["biases"]
    eps0_rms = float(g2_ckpt["eps0_rms"])

    cooccurrence_proof = build_g3_cooccurrence_proof(catalog)
    print("[Gate G3] Co-occurrence proof verified (0 cross-task co-occurrences).", flush=True)

    # Load seed-2026 Lorentz encoder for non-dogmatic cross-task candidate proposal
    enc_model = LorentzFactorEncoder().to(DEVICE)
    enc_model.load_state_dict(g2_ckpt["joint_runs"][0]["state_dict"])
    enc_model.eval().requires_grad_(False)
    with torch.no_grad():
        z_all = enc_model.encode(g2_ckpt["x_even_A"].to(DEVICE), g2_ckpt["s_hat_A"].to(DEVICE))
        q05_cross_d: Dict[int, float] = {}
        for b in BLOCKS:
            fids_b = [item["fid"] for item in catalog if item["block"] == b]
            ft = torch.tensor(fids_b, device=DEVICE, dtype=torch.long)
            db = lorentz_dist_sq_matrix(z_all[ft], z_all[ft]).clamp_min(0.0).sqrt().cpu().numpy()
            tb = np.array([catalog[f]["task_idx"] for f in fids_b])
            rr, cc = np.triu_indices(len(fids_b), k=1)
            q05_cross_d[b] = float(np.quantile(db[rr[tb[rr] != tb[cc]], cc[tb[rr] != tb[cc]]], 0.05))

    signed_cos_train = compute_train_signed_factor_cosine(catalog, probes, precomp, eps0_rms)

    # Lorentz Cross-Task Proposal Enrichment Diagnostic strictly on train_fp_a U train_fp_b
    tau_signed = 0.15
    lorentz_proposal_diagnostics = {}
    with torch.no_grad():
        for b in BLOCKS:
            fids_b = [item["fid"] for item in catalog if item["block"] == b]
            ft = torch.tensor(fids_b, device=DEVICE, dtype=torch.long)
            db = lorentz_dist_sq_matrix(z_all[ft], z_all[ft]).clamp_min(0.0).sqrt().cpu().numpy()
            tb = np.array([catalog[f]["task_idx"] for f in fids_b])
            rr, cc = np.triu_indices(len(fids_b), k=1)
            m_ct = tb[rr] != tb[cc]
            d_ct = db[rr[m_ct], cc[m_ct]]
            s_ct = signed_cos_train[b].numpy()[rr[m_ct], cc[m_ct]]
            m_q05 = d_ct <= q05_cross_d[b]
            s_q05 = s_ct[m_q05]
            n_all = int(len(s_ct))
            n_q05 = int(len(s_q05))
            n_sig_all = int((np.abs(s_ct) >= tau_signed).sum())
            n_sig_q05 = int((np.abs(s_q05) >= tau_signed).sum())
            frac_all = n_sig_all / max(n_all, 1)
            frac_q05 = n_sig_q05 / max(n_q05, 1)
            lorentz_proposal_diagnostics[f"B{b}"] = {
                "q05_cross_d": round(float(q05_cross_d[b]), 5),
                "tau_signed": tau_signed,
                "total_cross_task_pairs": n_all,
                "proposed_pairs_in_q05": n_q05,
                "q95_abs_signed_cos_all": round(float(np.quantile(np.abs(s_ct), 0.95)), 5),
                "sig_abs_count_all": n_sig_all,
                "sig_abs_count_in_q05": n_sig_q05,
                "sig_pos_count_in_q05": int((s_q05 >= tau_signed).sum()),
                "sig_neg_count_in_q05": int((s_q05 <= -tau_signed).sum()),
                "enrichment_ratio_in_q05": round(frac_q05 / max(frac_all, 1e-12), 3),
                "min_signed_in_q05": round(float(s_q05.min()), 5) if n_q05 > 0 else 0.0,
                "max_signed_in_q05": round(float(s_q05.max()), 5) if n_q05 > 0 else 0.0,
            }
            print(
                f"  [Lorentz Proposal B{b}] q05_d={q05_cross_d[b]:.3f} n_q05={n_q05}/{n_all} "
                f"|r|>={tau_signed}: {n_sig_q05}/{n_sig_all} (enrichment={lorentz_proposal_diagnostics[f'B{b}']['enrichment_ratio_in_q05']:.2f}x, "
                f"range=[{lorentz_proposal_diagnostics[f'B{b}']['min_signed_in_q05']:.3f}, {lorentz_proposal_diagnostics[f'B{b}']['max_signed_in_q05']:.3f}])",
                flush=True,
            )

    # NOTE: Zero test_dataset loading during Phase A!
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    idx_ab = torch.cat((probes["splits"]["train_fp_a"]["global_indices"], probes["splits"]["train_fp_b"]["global_indices"]), dim=0)
    hb4_ab = probe["hb4"][:, idx_ab]
    val_meta = probes["splits"]["val_b_fp"]
    hb4_val = probe["hb4"][:, val_meta["global_indices"]]
    hb4_aud = probe["hb4"][:, probes["splits"]["audit3_int"]["global_indices"]]
    tok_84 = torch.tensor([0] + list(range(1, 197, 2))[:83], dtype=torch.long)

    h_base_ab = {
        b: torch.cat((probes["splits"]["train_fp_a"]["h"][b][:, tok_84, :], probes["splits"]["train_fp_b"]["h"][b][:, tok_84, :]), dim=0).reshape(-1, 768)
        for b in BLOCKS
    }
    h_base_val = {b: val_meta["h"][b].reshape(-1, 768) for b in BLOCKS}
    h_base_audit = {b: probes["splits"]["audit3_int"]["h"][b].reshape(-1, 768) for b in BLOCKS}

    val_caches: Dict[str, dict] = {}
    for t_idx, task in enumerate(TASKS):
        t_mask = val_meta["task_ids"] == t_idx
        val_caches[task] = {"hb4": hb4_val[:, t_mask].cpu(), "labels": val_meta["labels"][t_mask].cpu()}

    v = wrapper.visual
    blocks_idx = wrapper.block_indices

    # ================= PHASE A: Calibration & Selection STRICTLY on val_b_fp =================
    print("\n[Gate G3 Phase A] Calibrating Prox-GroupAdam lambda on B5 val_b_fp...", flush=True)
    blk5 = v.transformer.resblocks[blocks_idx[0]]
    sweep_rows = []
    b5_full_slots = {}
    for t_idx in range(3):
        fw = select_top_factors(catalog, t_idx, 5)
        b5_full_slots[t_idx], _ = build_executable_slots_for_factors(catalog, raw_thetas, raw_biases, 5, fw)

    for lam_c in (1e-3, 3e-3, 6e-3, 1e-2, 1.5e-2):
        vals_e, vals_ce, vals_sp, vals_k = [], [], [], []
        any_zero = False
        for t_idx in range(3):
            sol = solve_sparse_native_mlp(
                blk5, h_base_ab[5], b5_full_slots[t_idx], eps0_rms,
                lam=lam_c, gamma=1e-4, lr=2e-4, prox_steps=800, polish_steps=250, seed=2026 + t_idx, fail_on_empty_support=False,
            )
            if sol["solver_failed_all_zero_neurons"] or sol["k_active"] == 0:
                any_zero = True
            ev = eval_compiled_delta_on_states(blk5, h_base_val[5], sol, b5_full_slots[t_idx], eps0_rms)
            vals_e.append(round(ev["e_native"], 6))
            vals_ce.append(round(ev["centered_e_native"], 6))
            vals_sp.append(sol["sparsity_active_frac"])
            vals_k.append(sol["k_active"])
        sweep_rows.append({
            "lam": lam_c,
            "any_zero_support": any_zero,
            "val_e_native_mean": round(sum(vals_e) / 3.0, 5),
            "val_e_native_max": round(max(vals_e), 5),
            "per_task_val_e_native": vals_e,
            "val_centered_e_native_mean": round(sum(vals_ce) / 3.0, 5),
            "active_frac_mean": round(sum(vals_sp) / 3.0, 4),
            "per_task_k_active": vals_k,
        })
        print(f"  lam={lam_c:.5f}: val_E={sum(vals_e)/3.0:.5f} max_E={max(vals_e):.5f} act={100*sum(vals_sp)/3.0:.1f}% k={vals_k}", flush=True)

    valid_lams = [r for r in sweep_rows if not r["any_zero_support"]]
    feas = (
        [r for r in valid_lams if r["val_e_native_mean"] <= 0.05 and r["val_e_native_max"] <= 0.10 and r["active_frac_mean"] < 0.80]
        or [r for r in valid_lams if r["val_e_native_mean"] <= 0.06 and r["val_e_native_max"] <= 0.12 and r["active_frac_mean"] < 0.85]
        or [r for r in valid_lams if r["val_e_native_max"] <= 0.12]
    )
    chosen_lam = min(feas, key=lambda r: r["active_frac_mean"]) if feas else min(valid_lams, key=lambda r: r["val_e_native_max"])
    LOCKED_CFG = {"lam": float(chosen_lam["lam"]), "gamma": 1e-4, "lr": 2e-4, "prox_steps": 800, "polish_steps": 250, "batch_size": 2048}

    # Task Arithmetic alpha calibration strictly on val_b_fp
    def build_ta_layers(t_tuple: Tuple[int, ...], alpha: float) -> Dict[int, dict]:
        return {
            l: {
                "dW1": alpha * sum(experts["dW1"][t, l].float() for t in t_tuple),
                "db1": alpha * sum(experts["db1"][t, l].float() for t in t_tuple),
                "dW2": alpha * sum(experts["dW2"][t, l].float() for t in t_tuple),
                "db2": alpha * sum(experts["db2"][t, l].float() for t in t_tuple),
            }
            for l in range(3)
        }

    merge_pairs = {
        "MNIST+Cars_unseen": (0, 1),
        "MNIST+DTD_unseen": (0, 2),
        "Cars+DTD_unseen": (1, 2),
        "MNIST+Cars+DTD_unseen": (0, 1, 2),
    }
    val_ta_calibration = {}
    val_selected_ta_alphas = {}
    for mname, t_tuple in merge_pairs.items():
        rows = []
        best_a, best_m = None, -1.0
        for a in (0.3, 0.5, 0.7, 1.0):
            acc_v = evaluate_clip_test_datasets(wrapper, heads, val_caches, native_params_by_layer=build_ta_layers(t_tuple, a))
            mv = round(sum(acc_v.values()) / 3.0, 3)
            rows.append({"alpha": a, "val_b_fp": acc_v, "val_mean": mv})
            if mv > best_m:
                best_m, best_a = mv, a
        val_ta_calibration[mname] = rows
        val_selected_ta_alphas[mname] = best_a

    # Helper to compile any weight_map_by_block {5: {fid: w}, 6: ..., 7: ...} sequentially B5->B6->B7
    def compile_sequential(cname: str, weight_map_by_blk: Dict[int, Dict[int, float]]) -> dict:
        native_by_l, rw_by_l, slots_meta, layer_info = {}, {}, {}, {}
        h_aud_stream = {}
        for l_idx, b in enumerate(BLOCKS):
            blk = v.transformer.resblocks[blocks_idx[l_idx]]
            slots, bmeta = build_executable_slots_for_factors(catalog, raw_thetas, raw_biases, b, weight_map_by_blk[b])
            rw_by_l[l_idx] = slots
            slots_meta[b] = bmeta
            if l_idx == 0:
                h_opt = h_base_ab[b]
                h_aud_nat = h_base_audit[b]
                shift_rel = 0.0
            else:
                h_ab_c = propagate_compiled_ln2(wrapper, hb4_ab, l_idx, native_params_by_layer=native_by_l)[:, tok_84, :].reshape(-1, 768)
                h_opt = torch.cat((h_base_ab[b][::2], h_ab_c[::2]), dim=0)
                h_aud_nat = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, native_params_by_layer=native_by_l).reshape(-1, 768)
                h_aud_rw = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, rw_slots_by_layer=rw_by_l).reshape(-1, 768)
                shift_rel = float((h_aud_nat - h_aud_rw).norm() / h_aud_nat.norm().clamp_min(1e-12))

            h_aud_stream[l_idx] = h_aud_nat
            sol = solve_sparse_native_mlp(
                blk, h_opt, slots, eps0_rms, **LOCKED_CFG,
                seed=3026 + sum(ord(c) for c in cname) + b, fail_on_empty_support=True,
            )
            native_by_l[l_idx] = sol
            ev_aud_c = eval_compiled_delta_on_states(blk, h_aud_nat, sol, slots, eps0_rms)
            ev_aud_b = eval_compiled_delta_on_states(blk, h_base_audit[b], sol, slots, eps0_rms)
            layer_info[f"B{b}"] = {
                "n_factors": len(weight_map_by_blk[b]),
                "bias_meta": bmeta,
                "k_active": sol["k_active"],
                "sparsity_active_frac": sol["sparsity_active_frac"],
                "e_opt": round(sol["e_opt"], 6),
                "param_norms": {
                    "read_delta_frob": round(sol["read_delta_frob"], 4),
                    "write_delta_phys_frob": round(sol["write_delta_phys_frob"], 4),
                    "bias_out_phys_l2": round(sol["bias_out_phys_l2"], 4),
                    "total_param_phys_frob": round(sol["total_param_phys_frob"], 4),
                },
                "audit_compiled_upstream_stream": {k: round(val, 6) for k, val in ev_aud_c.items()},
                "audit_base_stream": {k: round(val, 6) for k, val in ev_aud_b.items()},
                "upstream_nat_vs_rw_state_rel_diff": round(shift_rel, 5),
            }
        return {"native": native_by_l, "rw": rw_by_l, "layers": layer_info, "bias_meta": slots_meta}

    # Select cross-task composition policy S0 / S1 / S2 strictly on val_b_fp
    print("\n[Gate G3 Phase A] Evaluating composition policies (S0, S1, S2) strictly on val_b_fp...", flush=True)
    policies = ("S0_additive_union", "S1_geom_dup_attenuate", "S2_geom_dup_and_opposition_damp")
    val_policy_table: Dict[str, dict] = {p: {"per_merge": {}, "overall_val_mean": 0.0} for p in policies}
    compiled_merges_by_policy: Dict[str, Dict[str, dict]] = {p: {} for p in policies}
    policy_proposal_stats: Dict[str, Dict[str, dict]] = {p: {} for p in policies}

    for pol in policies:
        means = []
        for mname, t_tuple in merge_pairs.items():
            w_by_b, prop_by_b = {}, {}
            for b in BLOCKS:
                base_w = {}
                for t in t_tuple:
                    base_w.update(select_top_factors(catalog, t, b))
                w_pol, p_st = apply_composition_policy(pol, catalog, b, base_w, z_all, q05_cross_d[b], signed_cos_train[b], tau_signed=tau_signed)
                w_by_b[b] = w_pol
                prop_by_b[f"B{b}"] = p_st
            no_changes = all(
                st["dup_attenuated_pairs"] == 0 and st["opp_damped_pairs"] == 0 for st in prop_by_b.values()
            )
            if pol != "S0_additive_union" and no_changes and mname in compiled_merges_by_policy["S0_additive_union"]:
                comp_res = compiled_merges_by_policy["S0_additive_union"][mname]
                acc_val_nat = val_policy_table["S0_additive_union"]["per_merge"][mname]["val_b_fp"]
                mv = val_policy_table["S0_additive_union"]["per_merge"][mname]["val_mean"]
            else:
                comp_res = compile_sequential(f"{pol}_{mname}", w_by_b)
                acc_val_nat = evaluate_clip_test_datasets(wrapper, heads, val_caches, native_params_by_layer=comp_res["native"])
                mv = round(sum(acc_val_nat.values()) / 3.0, 3)
            means.append(mv)
            val_policy_table[pol]["per_merge"][mname] = {"val_b_fp": acc_val_nat, "val_mean": mv, "proposal_stats": prop_by_b}
            compiled_merges_by_policy[pol][mname] = comp_res
            policy_proposal_stats[pol][mname] = prop_by_b
        val_policy_table[pol]["overall_val_mean"] = round(float(np.mean(means)), 3)
        print(f"  Policy {pol}: overall val_b_fp mean = {val_policy_table[pol]['overall_val_mean']:.3f}", flush=True)

    # Lock policy maximizing overall_val_mean (tie-break: S1 > S0 > S2)
    pref_order = {"S1_geom_dup_attenuate": 2, "S0_additive_union": 1, "S2_geom_dup_and_opposition_damp": 0}
    locked_policy = max(policies, key=lambda p: (val_policy_table[p]["overall_val_mean"], pref_order[p]))

    lock_payload = {
        "locked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "selection_split": "val_b_fp",
        "test_dataset_accessed_before_lock": False,
        "tau_signed": tau_signed,
        "locked_solver_config": LOCKED_CFG,
        "lambda_calibration_sweep_val_b5": sweep_rows,
        "val_selected_ta_alphas": val_selected_ta_alphas,
        "val_ta_calibration": val_ta_calibration,
        "val_composition_policy_comparison": val_policy_table,
        "locked_composition_policy": locked_policy,
    }
    lock_bytes = json.dumps(lock_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    lock_payload["selection_lock_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
    atomic_json(lock_payload, REPORTS_DIR / "g3_selection_lock.json")
    print(f"\n[Gate G3] LOCKED & HASHED selection BEFORE loading test_dataset -> policy={locked_policy} lock_sha={lock_payload['selection_lock_sha256'][:12]}...", flush=True)

    # ================= PHASE B: Compile Remaining Specs, Blind audit3_int & ONE-SHOT test_dataset =================
    single_compiled = {}
    for t_idx, task in enumerate(TASKS):
        w_map = {b: select_top_factors(catalog, t_idx, b) for b in BLOCKS}
        single_compiled[task] = compile_sequential(f"single_{task}", w_map)
    print("[Gate G3 Phase B] Single-expert compilation complete (MNIST, Cars, DTD).", flush=True)

    partial_specs = {
        "partial_50pct_Cars": {b: select_top_factors(catalog, 1, b, energy_frac=0.50) for b in BLOCKS},
        "partial_50pct_DTD": {b: select_top_factors(catalog, 2, b, energy_frac=0.50) for b in BLOCKS},
        "Cars+DTD_50pct_unseen": {
            b: {**select_top_factors(catalog, 1, b, energy_frac=0.50), **select_top_factors(catalog, 2, b, energy_frac=0.50)}
            for b in BLOCKS
        },
    }
    partial_compiled = {}
    for pname, raw_w in partial_specs.items():
        w_map = {
            b: apply_composition_policy(locked_policy, catalog, b, raw_w[b], z_all, q05_cross_d[b], signed_cos_train[b], tau_signed=tau_signed)[0]
            for b in BLOCKS
        }
        partial_compiled[pname] = compile_sequential(pname, w_map)
    print("[Gate G3 Phase B] Partial-subset compilation complete.", flush=True)

    # Mandatory shifted-state Stage-I RW validity check on B6/B7 for Cars+DTD_unseen & MNIST+Cars+DTD_unseen (audit3_int)
    ood_state_rw_fvu = {}
    for mname in ("Cars+DTD_unseen", "MNIST+Cars+DTD_unseen"):
        comp_m = compiled_merges_by_policy[locked_policy][mname]
        ood_state_rw_fvu[mname] = {}
        for l_idx in (1, 2):
            b = BLOCKS[l_idx]
            h_aud_nat = propagate_compiled_ln2(wrapper, hb4_aud, l_idx, native_params_by_layer=comp_m["native"]).reshape(-1, 768)
            row = {}
            for t_idx_c, tc_name in enumerate(TASKS):
                if t_idx_c == 0 and mname == "Cars+DTD_unseen":
                    continue
                th = raw_thetas[(b, t_idx_c)].to(DEVICE)
                ob = raw_biases[(b, t_idx_c)].to(DEVICE)
                sq_e, sq_t = 0.0, 0.0
                for hc in h_aud_nat.split(4096):
                    hc_d = hc.to(DEVICE)
                    pre = F.linear(hc_d, th[:, :768], th[:, 768])
                    pred = (pre * (pre > th[:, 769])) @ th[:, 770:] + ob
                    tgt = sup.compute_target_diff_fp32(wrapper, hc_d, experts, t_idx_c, l_idx)
                    sq_e += float((pred - tgt).square().sum(dtype=torch.float64))
                    sq_t += float(tgt.square().sum(dtype=torch.float64))
                row[tc_name] = round(sq_e / max(sq_t, 1e-12), 5)
            ood_state_rw_fvu[mname][f"B{b}"] = row
    print("[Gate G3 Phase B] audit3_int OOD-state RW FVU check complete.", flush=True)

    # NOW load official test_dataset ONCE!
    print("\n[Gate G3 Phase B] Loading official test_dataset ONCE for frozen evaluation...", flush=True)
    test_caches = build_or_load_test_hb4_cache(wrapper, enc.val_preprocess)
    acc_base = evaluate_clip_test_datasets(wrapper, heads, test_caches)

    single_expert_report = {}
    for t_idx, task in enumerate(TASKS):
        cres = single_compiled[task]
        acc_b567_nat = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, native_params_by_layer=cres["native"])[task]
        acc_b567_rw = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, rw_slots_by_layer=cres["rw"])[task]
        acc_b567_tru = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, expert_override=(experts, t_idx), expert_layers=(0, 1, 2))[task]

        acc_full_nat = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, native_params_by_layer=cres["native"], tail_expert_override=(experts, t_idx))[task]
        acc_full_rw = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, rw_slots_by_layer=cres["rw"], tail_expert_override=(experts, t_idx))[task]
        acc_full_tru = evaluate_clip_test_datasets(wrapper, heads, {task: test_caches[task]}, expert_override=(experts, t_idx), expert_layers=tuple(range(8)))[task]

        single_expert_report[task] = {
            "layers": cres["layers"],
            "b567_only_base_tail_clip_acc": {
                "base": acc_base[task], "true_expert": acc_b567_tru, "factor_rw": acc_b567_rw, "sparse_native": acc_b567_nat,
            },
            "full_expert_b567_replacement_clip_acc": {
                "true_expert_b5_to_b12": acc_full_tru, "factor_rw_plus_exp_b8_12": acc_full_rw, "sparse_native_plus_exp_b8_12": acc_full_nat,
            },
        }
    print("[Gate G3 Phase B] Single-expert test_dataset evaluation complete.", flush=True)

    partial_reports = {}
    for pname, pres in partial_compiled.items():
        acc_nat = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=pres["native"])
        acc_rw = evaluate_clip_test_datasets(wrapper, heads, test_caches, rw_slots_by_layer=pres["rw"])
        partial_reports[pname] = {
            "layers": pres["layers"],
            "clip_test_acc": {"factor_rw": acc_rw, "sparse_native": acc_nat, "mean_sparse_native": round(sum(acc_nat.values()) / 3.0, 3)},
        }
    print("[Gate G3 Phase B] Partial-subset test_dataset evaluation complete.", flush=True)

    merge_test_reports = {}
    for mname, t_tuple in merge_pairs.items():
        avg_alpha = 1.0 / float(len(t_tuple))
        ta_alpha = val_selected_ta_alphas[mname]
        acc_avg = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=build_ta_layers(t_tuple, avg_alpha))
        acc_ta = acc_avg if abs(ta_alpha - avg_alpha) < 1e-6 else evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=build_ta_layers(t_tuple, ta_alpha))

        res_s0 = compiled_merges_by_policy["S0_additive_union"][mname]
        res_sel = compiled_merges_by_policy[locked_policy][mname]
        acc_s0_nat = evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=res_s0["native"])
        acc_sel_rw = evaluate_clip_test_datasets(wrapper, heads, test_caches, rw_slots_by_layer=res_sel["rw"])
        acc_sel_nat = acc_s0_nat if locked_policy == "S0_additive_union" else evaluate_clip_test_datasets(wrapper, heads, test_caches, native_params_by_layer=res_sel["native"])

        merge_test_reports[mname] = {
            "layers_locked_policy": res_sel["layers"],
            "comparison_table_b567_test_acc": {
                "base_clip": {**acc_base, "mean": round(sum(acc_base.values()) / 3.0, 3)},
                "param_avg": {**acc_avg, "alpha": round(avg_alpha, 4), "mean": round(sum(acc_avg.values()) / 3.0, 3)},
                "ta_val_selected": {**acc_ta, "alpha": ta_alpha, "mean": round(sum(acc_ta.values()) / 3.0, 3)},
                "factor_rw": {**acc_sel_rw, "mean": round(sum(acc_sel_rw.values()) / 3.0, 3)},
                "s0_additive_sparse_native": {**acc_s0_nat, "mean": round(sum(acc_s0_nat.values()) / 3.0, 3)},
                f"locked_{locked_policy}_sparse_native": {**acc_sel_nat, "mean": round(sum(acc_sel_nat.values()) / 3.0, 3)},
            },
        }
        print(
            f"  [G3 Test {mname}] avg={merge_test_reports[mname]['comparison_table_b567_test_acc']['param_avg']['mean']:.2f} "
            f"ta={merge_test_reports[mname]['comparison_table_b567_test_acc']['ta_val_selected']['mean']:.2f} "
            f"S0={merge_test_reports[mname]['comparison_table_b567_test_acc']['s0_additive_sparse_native']['mean']:.2f} "
            f"Locked={merge_test_reports[mname]['comparison_table_b567_test_acc'][f'locked_{locked_policy}_sparse_native']['mean']:.2f}",
            flush=True,
        )

    atomic_save(
        {
            "locked_solver_config": LOCKED_CFG,
            "locked_composition_policy": locked_policy,
            "single_compiled": {t: v["native"] for t, v in single_compiled.items()},
            "unseen_merges": {m: v["native"] for m, v in compiled_merges_by_policy[locked_policy].items()},
        },
        ARTIFACTS_DIR / "g3_compiled_models.pt",
    )

    max_single_aud_e = max(
        single_expert_report[t]["layers"][f"B{b}"]["audit_compiled_upstream_stream"]["e_native"]
        for t in TASKS for b in BLOCKS
    )
    g3_passed = max_single_aud_e <= 0.15

    report = {
        "scope_note": "Mechanisms validated on {MNIST, Cars, DTD} x {B5, B6, B7}; B8-B12 stay at base W_0 unless marked own-expert tail.",
        "cache_provenance": cache_prov,
        "cooccurrence_proof": cooccurrence_proof,
        "lorentz_cross_task_proposal_diagnostics": lorentz_proposal_diagnostics,
        "selection_lock_sha256": lock_payload["selection_lock_sha256"],
        "locked_solver_config": LOCKED_CFG,
        "locked_composition_policy": locked_policy,
        "base_clip_test_acc": acc_base,
        "single_experts": single_expert_report,
        "partial_subsets": partial_reports,
        "ood_state_rw_fvu_audit3_int": ood_state_rw_fvu,
        "unseen_cross_task_merges": merge_test_reports,
        "g3_passed": bool(g3_passed),
        "runtime_sec": round(time.time() - t_start, 2),
    }
    atomic_json(report, REPORTS_DIR / "g3_composition_compile_report.json")
    print(f"[Gate G3] COMPLETE (g3_passed={g3_passed}) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
