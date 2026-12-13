"""Gate 1A: 8-split raw provenance check, Stage I val_a_fp recheck, and function-driven disjoint Capability Groups."""
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from mhron60_common import MERGING_FR_ROOT, get_dataset
from stage2_slim import ARTIFACTS_DIR, REPORTS_DIR
from stage2_v80.data_splits import (
    BLOCKS,
    DEVICE,
    PROBE_TASKS,
    TASKS,
    V71_CACHE_PATH,
    WIDTH,
    atomic_json,
    atomic_save,
    get_raw_train_subset_indices,
    get_split_indices,
    load_experts,
    load_v71_probe,
    probe_task_id,
)
from stage2_v80.stage1_freeze import (
    ARTIFACTS_DIR as V80_ARTIFACTS_DIR,
    MAX_FVU,
    MAX_MEAN_L0,
    load_frozen_block_theta,
)


def sha256_int_list(vals: List[int]) -> str:
    h = hashlib.sha256()
    payload = json.dumps(sorted(int(x) for x in vals), separators=(",", ":")).encode("utf-8")
    h.update(payload)
    return h.hexdigest()


@torch.no_grad()
def verify_provenance_and_splits(enc, probe: dict) -> dict:
    """Verify 21-pair raw index disjointness + test_dataset counts + Stage I manifest hashes."""
    print("[Gate 1A] Verifying 8-split raw provenance...", flush=True)
    ds_picks = get_raw_train_subset_indices(enc.val_preprocess, probe)
    split_names = list(ds_picks.keys())
    raw_provenance: Dict[str, dict] = {}
    disjoint_checks: Dict[str, dict] = {}

    for t_idx, task in enumerate(TASKS):
        raw_provenance[task] = {}
        for sname in split_names:
            idxs = ds_picks[sname][t_idx]
            raw_provenance[task][sname] = {
                "count": len(idxs),
                "sorted_indices_sha256": sha256_int_list(idxs),
            }
        pair_count = 0
        max_overlap = 0
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1 = set(ds_picks[split_names[i]][t_idx])
                s2 = set(ds_picks[split_names[j]][t_idx])
                inter = len(s1 & s2)
                assert inter == 0, f"Overlap on {task}: {split_names[i]} vs {split_names[j]}"
                max_overlap = max(max_overlap, inter)
                pair_count += 1
        disjoint_checks[task] = {"pairs_checked": pair_count, "max_overlap": max_overlap}

    # Check untouched test_dataset counts without evaluating on it
    test_counts = {}
    data_loc = str(Path(MERGING_FR_ROOT) / "datasets")
    for task in TASKS:
        ds = get_dataset(task, enc.val_preprocess, location=data_loc, batch_size=64, num_workers=0)
        test_counts[task] = int(len(ds.test_dataset))

    s1_manifest_path = V80_ARTIFACTS_DIR / "stage1_manifest.json"
    s1_manifest = json.loads(s1_manifest_path.read_text())
    ckpt_sha_verified = {}
    for b in BLOCKS:
        ckpt_sha_verified[str(b)] = {}
        for task in TASKS:
            row = s1_manifest["blocks"][str(b)][task]
            pt_path = _REPO_ROOT / row["pt_relpath"]
            actual_sha = sup.sha256_file(str(pt_path))
            assert actual_sha == row["sha256"], f"Stage I SHA256 mismatch at {pt_path}"
            ckpt_sha_verified[str(b)][task] = actual_sha

    report = {
        "v71_probe_cache": V71_CACHE_PATH,
        "v71_probe_sha256": sup.sha256_file(V71_CACHE_PATH),
        "stage1_manifest_sha256": s1_manifest["manifest_sha256"],
        "stage1_checkpoint_sha256_verified": ckpt_sha_verified,
        "raw_disjoint_checks": disjoint_checks,
        "raw_split_provenance": raw_provenance,
        "test_dataset_counts": test_counts,
        "b12_or_b5_12_scope_note": "Frozen Stage I library covers {MNIST, Cars, DTD} x {B5, B6, B7} (9 modules); B8-B12 remain at base CLIP parameters in this mechanism study.",
    }
    atomic_json(report, REPORTS_DIR / "data_provenance_manifest.json")
    print("[Gate 1A] Provenance saved:", REPORTS_DIR / "data_provenance_manifest.json", flush=True)
    return report


@torch.no_grad()
def recheck_stage1_val_a(wrapper, experts: dict, probe: dict) -> dict:
    """Read-only Stage I recheck on untouched val_a_fp (196 images/task) for all 9 modules."""
    print("[Gate 1A] Running independent Stage I val_a_fp recheck...", flush=True)
    out: Dict[str, dict] = {"split": "val_a_fp", "blocks": {}, "all_passed": True}
    val_a_all = probe["val_a_fp"]
    for block in BLOCKS:
        layer = block - 5
        theta_blk, bias_blk, _, _ = load_frozen_block_theta(block, device=DEVICE)
        out["blocks"][str(block)] = {}
        for t_idx, task in enumerate(TASKS):
            p_tid = probe_task_id(t_idx)
            ids = val_a_all[probe["dom"][val_a_all] == p_tid]
            hb4 = probe["hb4"][:, ids]
            h_list, tgt_list = [], []
            for part in hb4.split(24, dim=1):
                h_l = sup.forward_to_block_ln2_fp32(wrapper, part.to(DEVICE), experts, t_idx, layer)
                tgt = sup.compute_target_diff_fp32(wrapper, h_l, experts, t_idx, layer)
                h_list.append(h_l.flatten(0, 1))
                tgt_list.append(tgt.flatten(0, 1))
            h_flat = torch.cat(h_list, dim=0)
            tgt_flat = torch.cat(tgt_list, dim=0)
            sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
            th = theta_blk[sl]
            ob = bias_blk[t_idx]

            sq_err = 0.0
            tgt_sq = 0.0
            sum_pred = torch.zeros(768, device=DEVICE, dtype=torch.float64)
            sum_tgt = torch.zeros(768, device=DEVICE, dtype=torch.float64)
            l0_sum = 0.0
            active_mask = torch.zeros(WIDTH, device=DEVICE, dtype=torch.bool)
            read_t, bias_t, tau_t, write_t = th[:, :768], th[:, 768], th[:, 769], th[:, 770:]
            for h_c, t_c in zip(h_flat.split(4096), tgt_flat.split(4096)):
                pre = F.linear(h_c, read_t, bias_t)
                on = pre > tau_t
                act = pre * on
                pred = act @ write_t + ob
                sq_err += float((pred - t_c).square().sum(dtype=torch.float64))
                tgt_sq += float(t_c.square().sum(dtype=torch.float64))
                sum_pred += pred.sum(dim=0, dtype=torch.float64)
                sum_tgt += t_c.sum(dim=0, dtype=torch.float64)
                l0_sum += float(on.sum(dtype=torch.float64))
                active_mask |= on.any(dim=0)

            n_tok = len(h_flat)
            fvu = sq_err / max(tgt_sq, 1e-12)
            centered_err = sq_err - float(((sum_pred - sum_tgt) ** 2).sum()) / n_tok
            centered_tot = tgt_sq - float((sum_tgt ** 2).sum()) / n_tok
            centered_fvu = centered_err / max(centered_tot, 1e-12)
            mean_l0 = l0_sum / n_tok
            passed = (fvu <= MAX_FVU) and (mean_l0 <= MAX_MEAN_L0)
            out["all_passed"] = out["all_passed"] and passed
            out["blocks"][str(block)][task] = {
                "n_images": int(ids.numel()),
                "n_tokens": int(n_tok),
                "fvu": round(fvu, 6),
                "centered_fvu": round(centered_fvu, 6),
                "mean_l0": round(mean_l0, 2),
                "active_on_val_a": int(active_mask.sum()),
                "passed": bool(passed),
            }
            print(f"  val_a_fp B{block} {task}: FVU={fvu:.5f} L0={mean_l0:.1f} active={int(active_mask.sum())} pass={passed}", flush=True)
    atomic_json(out, REPORTS_DIR / "stage1_val_a_recheck.json")
    assert out["all_passed"], "Stage I val_a_fp recheck failed!"
    return out


@torch.no_grad()
def extract_base_probes(wrapper, probe: dict) -> dict:
    """Extract strict FP32 base-stream h_ln2 states for B5, B6, B7 across all 5 Stage-II splits."""
    cache_path = ARTIFACTS_DIR / "probes_base_B567.pt"
    if cache_path.exists():
        print("[Gate 1A] Loading cached base probes:", cache_path, flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("[Gate 1A] Extracting base-stream h_ln2 probes for B5, B6, B7...", flush=True)
    split_cfg = {
        "train_fp_a": 128,
        "train_fp_b": 128,
        "val_b_fp": 128,
        "audit3_sel": 64,
        "audit3_int": 64,
    }
    # Deterministic token subsample indices for compact fast Stage II probe matrix: CLS (0) + 41 strided spatial patches = 42/img
    tok_sub = torch.tensor([0] + list(range(1, 197, 5))[:41], dtype=torch.long)  # 42 tokens/img -> 16128 for 384 imgs

    payload: Dict[str, object] = {"tok_sub_indices": tok_sub, "splits": {}}
    v = wrapper.visual
    blocks = wrapper.block_indices

    for sname, n_per_task in split_cfg.items():
        idx_parts, dom_parts, lbl_parts, hb4_parts = [], [], [], []
        for t_idx in range(3):
            g_idx = get_split_indices(probe, sname, t_idx, n_imgs=n_per_task, seed=2026)
            idx_parts.append(g_idx)
            dom_parts.append(torch.full((len(g_idx),), t_idx, dtype=torch.long))
            lbl_parts.append(probe["labels"][g_idx].long())
            hb4_parts.append(probe["hb4"][:, g_idx].float())
        hb4_cat = torch.cat(hb4_parts, dim=1)  # [197, N_img, 768]
        n_img = hb4_cat.shape[1]

        h_by_block = {b: torch.empty((n_img, 197, 768), dtype=torch.float32) for b in BLOCKS}
        with torch.amp.autocast(device_type="cuda", enabled=False):
            for p0 in range(0, n_img, 32):
                p1 = min(n_img, p0 + 32)
                x = hb4_cat[:, p0:p1].to(DEVICE).float()
                for l_idx, blk_num in enumerate(BLOCKS):
                    blk = v.transformer.resblocks[blocks[l_idx]]
                    mlp = blk.mlp
                    x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x_mid)
                    h_by_block[blk_num][p0:p1] = h_l.permute(1, 0, 2).cpu()
                    if l_idx < len(BLOCKS) - 1:
                        x = x_mid + blk.ls_2(mlp(h_l)).float()

        payload["splits"][sname] = {
            "global_indices": torch.cat(idx_parts, dim=0),
            "task_ids": torch.cat(dom_parts, dim=0),
            "labels": torch.cat(lbl_parts, dim=0),
            "h": h_by_block,
        }
        print(f"  extracted {sname}: {n_img} imgs x 197 tokens x 3 blocks", flush=True)

    atomic_save(payload, cache_path)
    return payload


@torch.no_grad()
def upgma_disjoint_groups(
    a_normed: torch.Tensor,
    w_normed: torch.Tensor,
    max_size: int = 32,
    min_aff: float = 0.10,
    max_clusters: int = 320,
) -> List[List[int]]:
    """
    GPU-accelerated average-linkage (UPGMA) clustering with exact size <= max_size cap.
    Affinity: W_ij = 0.5 * (1 + |cos(w_i, w_j)|) * |cos(a_i, a_j)| in [0, 1].
    """
    n = a_normed.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    # Exact symmetric affinity matrix [n, n] on GPU
    ra = (a_normed @ a_normed.T).abs().clamp(0.0, 1.0)
    wc = (w_normed @ w_normed.T).abs().clamp(0.0, 1.0)
    W = 0.5 * (1.0 + wc) * ra
    W.fill_diagonal_(-1.0)

    sizes = torch.ones(n, device=W.device, dtype=torch.long)
    alive = torch.ones(n, device=W.device, dtype=torch.bool)
    members: List[List[int]] = [[i] for i in range(n)]

    while True:
        alive_idx = torch.where(alive)[0]
        m = len(alive_idx)
        if m <= 1:
            break

        W_sub = W[alive_idx][:, alive_idx]
        sz_sub = sizes[alive_idx]
        feas = (sz_sub[:, None] + sz_sub[None, :]) <= max_size
        feas.fill_diagonal_(False)
        if not feas.any():
            break

        masked = W_sub.masked_fill(~feas, -1.0)
        best_val, best_col = masked.max(dim=1)
        # Mutual best pairs (Reciprocal Nearest Neighbors)
        ar = torch.arange(m, device=W.device)
        is_rnn = (best_col[best_col] == ar) & (ar < best_col)

        thr = min_aff if m <= max_clusters else 0.01
        valid_rnn = is_rnn & (best_val >= thr)
        if not valid_rnn.any():
            # If stopped above max_clusters with RNN empty (e.g. non-RNN cycle at boundary), merge single global best
            if m > max_clusters:
                flat_idx = int(masked.argmax())
                r0, c0 = flat_idx // m, flat_idx % m
                if float(masked[r0, c0]) > 0.0:
                    pairs = [(int(alive_idx[min(r0, c0)]), int(alive_idx[max(r0, c0)]))]
                else:
                    break
            else:
                break
        else:
            src_local = torch.where(valid_rnn)[0]
            dst_local = best_col[src_local]
            # Sort descending by affinity and respect cluster count floor if needed
            pair_vals = best_val[src_local]
            order = torch.argsort(pair_vals, descending=True)
            pairs = []
            for k in order.tolist():
                u = int(alive_idx[src_local[k]])
                v = int(alive_idx[dst_local[k]])
                pairs.append((min(u, v), max(u, v)))
                if m - len(pairs) <= max_clusters and float(pair_vals[k]) < min_aff:
                    break

        if not pairs:
            break

        for u, v in pairs:
            su = int(sizes[u])
            sv = int(sizes[v])
            new_row = (su * W[u] + sv * W[v]) / float(su + sv)
            W[u] = new_row
            W[:, u] = new_row
            W[u, u] = -1.0
            W[v, :] = -1.0
            W[:, v] = -1.0
            sizes[u] = su + sv
            alive[v] = False
            members[u].extend(members[v])
            members[v] = []

    return [members[i] for i in torch.where(alive)[0].tolist()]


@torch.no_grad()
def fast_group_effective_rank(a_g: torch.Tensor, w_g: torch.Tensor) -> float:
    """Exact spectral entropy effective rank of Y_G = A_G @ W_G via small QR factorization."""
    # a_g: [N_tok, k], w_g: [k, 768]
    if a_g.shape[1] == 0:
        return 0.0
    if a_g.shape[1] == 1:
        nrm = float(a_g.norm() * w_g.norm())
        return 1.0 if nrm > 1e-12 else 0.0
    _, ra = torch.linalg.qr(a_g, mode="r")       # [k, k]
    _, rw = torch.linalg.qr(w_g.T, mode="r")     # [k, k]
    s = torch.linalg.svdvals(ra @ rw.T)          # [k]
    p = s.square()
    tot = p.sum()
    if float(tot) <= 1e-12:
        return 0.0
    p = (p / tot).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def build_capability_groups(probes: dict, probe: dict, wrapper, experts: dict) -> dict:
    """Build disjoint functional capability groups on View A and verify on View B & val_b_fp."""
    print("[Gate 1A] Building disjoint functional Capability Groups...", flush=True)
    tok_sub = probes["tok_sub_indices"]

    def get_view_tokens(sname: str, blk: int) -> torch.Tensor:
        return probes["splits"][sname]["h"][blk][:, tok_sub, :].reshape(-1, 768).to(DEVICE)

    groups_all: List[dict] = []
    module_stats: Dict[str, dict] = {}
    all_b_excess: List[float] = []
    all_b_z: List[float] = []

    gen_cpu = torch.Generator(device="cpu").manual_seed(2026)

    for block in BLOCKS:
        layer = block - 5
        theta_blk, bias_blk, _, _ = load_frozen_block_theta(block, device=DEVICE)
        qA = get_view_tokens("train_fp_a", block)
        qB = get_view_tokens("train_fp_b", block)
        qV_full = probes["splits"]["val_b_fp"]["h"][block].reshape(-1, 768).to(DEVICE)
        task_ids_V = probes["splits"]["val_b_fp"]["task_ids"]

        module_stats[str(block)] = {}
        for t_idx, task in enumerate(TASKS):
            t0 = time.time()
            sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
            th = theta_blk[sl]
            ob = bias_blk[t_idx]
            read_t, bias_t, tau_t, write_t = th[:, :768], th[:, 768], th[:, 769], th[:, 770:]

            def calc_a(q_mat: torch.Tensor) -> torch.Tensor:
                pre = F.linear(q_mat, read_t, bias_t)
                return pre * (pre > tau_t)  # [N_tok, 8192]

            aA = calc_a(qA)  # [16128, 8192]
            aB = calc_a(qB)
            w_norm = write_t.norm(dim=1)
            aA_norm = aA.norm(dim=0)
            aB_norm = aB.norm(dim=0)
            active_mask = (aA_norm * w_norm) > 1e-7
            active_local = torch.where(active_mask)[0]
            silent_local = torch.where(~active_mask)[0]

            aA_act_n = aA[:, active_local].T / aA_norm[active_local, None].clamp_min(1e-12)
            aB_act_n = aB[:, active_local].T / aB_norm[active_local, None].clamp_min(1e-12)
            w_act_n = F.normalize(write_t[active_local], dim=1)

            clusters_rel = upgma_disjoint_groups(aA_act_n, w_act_n, max_size=32, min_aff=0.10, max_clusters=320)

            # Assert exact disjoint partition of active_local
            covered = [idx for grp in clusters_rel for idx in grp]
            assert len(covered) == len(set(covered)) == len(active_local), "Groups must be strictly disjoint partition!"

            # Build View B full pairwise matrix for cohesion permutation/random-control verification
            raB = (aB_act_n @ aB_act_n.T).abs().clamp(0.0, 1.0)
            wcB = (w_act_n @ w_act_n.T).abs().clamp(0.0, 1.0)
            WB = 0.5 * (1.0 + wcB) * raB

            # Constant bias capability group (group_local_id = 0)
            bias_norm_A = float(ob.norm() * math.sqrt(float(len(qA))))
            groups_all.append({
                "gid": len(groups_all),
                "task": task,
                "task_idx": t_idx,
                "block": block,
                "layer": layer,
                "is_bias": True,
                "local_ids": torch.empty(0, dtype=torch.long),
                "global_ids": torch.empty(0, dtype=torch.long),
                "const_bias": ob.cpu(),
                "size": 0,
                "eff_rank_A": 1.0 if float(ob.norm()) > 1e-7 else 0.0,
                "energy_A_frob": bias_norm_A,
            })

            sizes_list, ranks_list, b_cohesion_list, rand_cohesion_list, nonzero_cnt = [], [], [], [], 0
            n_act = len(active_local)
            for grp_rel in clusters_rel:
                grp_t = torch.tensor(grp_rel, device=DEVICE, dtype=torch.long)
                loc_ids = active_local[grp_t]
                glob_ids = loc_ids + t_idx * WIDTH

                y_g_A = aA[:, loc_ids] @ write_t[loc_ids]
                en_frob = float(y_g_A.norm())
                if en_frob > 1e-5:
                    nonzero_cnt += 1
                erank = fast_group_effective_rank(aA[:, loc_ids], write_t[loc_ids])

                k = len(grp_rel)
                sizes_list.append(k)
                ranks_list.append(erank)
                if k >= 2:
                    sub_W = WB[grp_t][:, grp_t]
                    mean_b = float((sub_W.sum() - sub_W.diagonal().sum()) / (k * (k - 1)))
                    # Matched-size 32 random subsets on View B
                    r_vals = []
                    for _ in range(32):
                        rp = torch.randperm(n_act, generator=gen_cpu)[:k].to(DEVICE)
                        rw = WB[rp][:, rp]
                        r_vals.append(float((rw.sum() - rw.diagonal().sum()) / (k * (k - 1))))
                    r_med = float(np.median(r_vals))
                    r_std = float(np.std(r_vals))
                    b_cohesion_list.append(mean_b)
                    rand_cohesion_list.append(r_med)
                    all_b_excess.append(mean_b - r_med)
                    all_b_z.append((mean_b - r_med) / max(r_std, 1e-6))

                groups_all.append({
                    "gid": len(groups_all),
                    "task": task,
                    "task_idx": t_idx,
                    "block": block,
                    "layer": layer,
                    "is_bias": False,
                    "local_ids": loc_ids.cpu(),
                    "global_ids": glob_ids.cpu(),
                    "const_bias": None,
                    "size": k,
                    "eff_rank_A": erank,
                    "energy_A_frob": en_frob,
                })

            # Exact block-sum preservation check on val_b_fp (both base stream & own expert stream)
            # 1) Base stream val_b_fp (chunked to keep VRAM low)
            silent_diff_sq_base = 0.0
            full_norm_sq_base = 0.0
            for q_c in qV_full.split(8192):
                aV_c = calc_a(q_c)
                out_full_c = aV_c @ write_t + ob
                out_act_c = aV_c[:, active_local] @ write_t[active_local] + ob
                silent_diff_sq_base += float((out_full_c - out_act_c).square().sum(dtype=torch.float64))
                full_norm_sq_base += float(out_full_c.square().sum(dtype=torch.float64))
            silent_rel_err_base = math.sqrt(silent_diff_sq_base / max(full_norm_sq_base, 1e-12))

            # 2) Own-task expert stream val_b_fp
            val_b_meta = probes["splits"]["val_b_fp"]
            own_ids = val_b_meta["global_indices"][val_b_meta["task_ids"] == t_idx]
            h_own_list, tgt_own_list = [], []
            for part in probe["hb4"][:, own_ids].split(24, dim=1):
                h_l = sup.forward_to_block_ln2_fp32(wrapper, part.to(DEVICE), experts, t_idx, layer)
                tgt = sup.compute_target_diff_fp32(wrapper, h_l, experts, t_idx, layer)
                h_own_list.append(h_l.flatten(0, 1))
                tgt_own_list.append(tgt.flatten(0, 1))
            h_own = torch.cat(h_own_list, dim=0)
            tgt_own = torch.cat(tgt_own_list, dim=0)
            sq_full_own, sq_grp_own, sq_tgt_own = 0.0, 0.0, 0.0
            sq_sil_own, sq_out_own = 0.0, 0.0
            for h_c, t_c in zip(h_own.split(8192), tgt_own.split(8192)):
                a_c = calc_a(h_c)
                out_full_c = a_c @ write_t + ob
                out_grp_c = a_c[:, active_local] @ write_t[active_local] + ob
                sq_full_own += float((out_full_c - t_c).square().sum(dtype=torch.float64))
                sq_grp_own += float((out_grp_c - t_c).square().sum(dtype=torch.float64))
                sq_tgt_own += float(t_c.square().sum(dtype=torch.float64))
                sq_sil_own += float((out_full_c - out_grp_c).square().sum(dtype=torch.float64))
                sq_out_own += float(out_full_c.square().sum(dtype=torch.float64))
            fvu_full_own = sq_full_own / max(sq_tgt_own, 1e-12)
            fvu_grp_own = sq_grp_own / max(sq_tgt_own, 1e-12)
            silent_rel_err_own = math.sqrt(sq_sil_own / max(sq_out_own, 1e-12))

            beat_frac = float(np.mean([b > r for b, r in zip(b_cohesion_list, rand_cohesion_list)])) if b_cohesion_list else 1.0
            stat_row = {
                "n_active_on_A": int(len(active_local)),
                "n_silent_on_A": int(len(silent_local)),
                "n_primitive_groups": int(len(clusters_rel)),
                "n_multi_groups": int(len(b_cohesion_list)),
                "nonzero_net_energy_frac": round(nonzero_cnt / max(len(clusters_rel), 1), 6),
                "group_size_mean": round(float(np.mean(sizes_list)), 2),
                "group_size_median": round(float(np.median(sizes_list)), 2),
                "group_size_max": int(np.max(sizes_list)),
                "eff_rank_median": round(float(np.median(ranks_list)), 2),
                "eff_rank_p90": round(float(np.percentile(ranks_list, 90)), 2),
                "view_b_mean_cohesion": round(float(np.mean(b_cohesion_list)), 4) if b_cohesion_list else 0.0,
                "view_b_random_median": round(float(np.mean(rand_cohesion_list)), 4) if rand_cohesion_list else 0.0,
                "view_b_beat_random_frac": round(beat_frac, 4),
                "val_b_base_silent_rel_diff": silent_rel_err_base,
                "val_b_own_silent_rel_diff": silent_rel_err_own,
                "val_b_own_full_fvu": round(fvu_full_own, 6),
                "val_b_own_grouped_fvu": round(fvu_grp_own, 6),
                "elapsed_sec": round(time.time() - t0, 2),
            }
            module_stats[str(block)][task] = stat_row
            print(
                f"  B{block} {task}: act={len(active_local)} grps={len(clusters_rel)} "
                f"sz_med={stat_row['group_size_median']} rank_p90={stat_row['eff_rank_p90']} "
                f"B_coh={stat_row['view_b_mean_cohesion']:.3f}>rand={stat_row['view_b_random_median']:.3f} ({100*beat_frac:.1f}%) "
                f"own_FVU={fvu_grp_own:.5f}",
                flush=True,
            )

    w_stat, w_pval = stats.wilcoxon(all_b_excess, alternative="greater")
    summary = {
        "total_groups_including_bias": len(groups_all),
        "total_primitive_groups": sum(1 for g in groups_all if not g["is_bias"]),
        "total_bias_groups": sum(1 for g in groups_all if g["is_bias"]),
        "view_b_multi_group_count": len(all_b_excess),
        "view_b_mean_excess_cohesion": float(np.mean(all_b_excess)),
        "view_b_mean_zscore": float(np.mean(all_b_z)),
        "view_b_beat_random_frac_all": float(np.mean([x > 0 for x in all_b_excess])),
        "view_b_wilcoxon_stat": float(w_stat),
        "view_b_wilcoxon_pval": float(w_pval),
        "modules": module_stats,
    }
    atomic_save({"groups": groups_all, "summary": summary}, ARTIFACTS_DIR / "groups_library.pt")
    atomic_json(summary, REPORTS_DIR / "gate1a_groups_report.json")
    print(f"[Gate 1A] Total groups={len(groups_all)}, View-B beat random={100*summary['view_b_beat_random_frac_all']:.2f}%, p={w_pval:.2e}", flush=True)
    return summary


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    verify_provenance_and_splits(enc, probe)
    recheck_stage1_val_a(wrapper, experts, probe)
    probes_base = extract_base_probes(wrapper, probe)
    build_capability_groups(probes_base, probe, wrapper, experts)
    print("[Gate 1A] COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
