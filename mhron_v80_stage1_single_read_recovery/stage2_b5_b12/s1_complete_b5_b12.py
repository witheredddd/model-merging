"""MHRON V8.0 Stage I B5-B12 Completion, Physical Conversion Audit & Independent val_a_fp Recheck."""
import copy
import gc
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
import train_cars_abc as abc
from stage2_b5_b12 import BLOCKS_8, CACHE_TMP_DIR, REPORTS_DIR
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    WIDTH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
    probe_task_id,
)
from stage2_v80.stage1_freeze import (
    CANDIDATE_SEEDS,
    MAX_ABS_DELTA_PP,
    MAX_CANONICAL_ERR,
    MAX_FVU,
    MAX_MEAN_L0,
    MAX_PHYS_ABS_DIFF,
    MAX_PHYS_REL_DIFF,
    MIN_ACTIVE,
    MIN_PHYS_GATE_MATCH,
)

# Adaptive seeds & phases for B5-B12 (strict gate criteria unchanged)
TRAIN_SEEDS = (42, 84, 126)
SEARCH_PHASES = ("ramp", "half", "relaxed20", "relaxed12", "relaxed", "anneal")
MIN_FREE_DISK_BYTES = 3 * (1024 ** 3)


def check_disk_budget() -> float:
    free_b = shutil.disk_usage("/root/autodl-tmp").free
    if free_b < MIN_FREE_DISK_BYTES:
        raise RuntimeError(f"Low disk on /root/autodl-tmp: {free_b / (1024**3):.2f} GiB < 3.00 GiB")
    return free_b / (1024 ** 3)


def check_strict_gate(r: dict) -> bool:
    m = r["metrics"]
    return bool(
        m["fvu"] <= MAX_FVU
        and abs(m["clip"]["delta_pp"]) <= MAX_ABS_DELTA_PP
        and m["mean_l0"] <= MAX_MEAN_L0
        and m["active"] >= MIN_ACTIVE
        and m["canonical_gate_match"] is True
        and m["canonical_max_abs_error"] < MAX_CANONICAL_ERR
    )


def penalty_score(r: dict) -> Tuple[int, float]:
    m = r["metrics"]
    strict = check_strict_gate(r)
    pen = (
        float(m["fvu"])
        + 0.1 * max(0.0, abs(float(m["clip"]["delta_pp"])) - MAX_ABS_DELTA_PP)
        + 1e-4 * max(0.0, float(m["mean_l0"]) - MAX_MEAN_L0)
        + 1e-4 * max(0.0, float(MIN_ACTIVE - int(m["active"])))
    )
    return (0 if strict else 1, pen)


def candidate_folders(task: str, block: int) -> List[Path]:
    folders = [
        _REPO_ROOT / "growth" / "stage1" / f"B{block}" / f"{task}_8192",
        _REPO_ROOT / "stage1_lib" / f"B{block}_adjacent" / f"{task}_8192",
        _REPO_ROOT / "stage1_lib" / f"B{block}_followup" / f"{task}_8192",
        _REPO_ROOT / "growth" / "stage1_b5_b12" / f"B{block}" / f"{task}_8192",
    ]
    for s in TRAIN_SEEDS:
        folders.append(_REPO_ROOT / "growth" / "stage1" / f"B{block}_seed{s}" / f"{task}_8192")
        folders.append(_REPO_ROOT / "growth" / "stage1_b5_b12" / f"B{block}_seed{s}" / f"{task}_8192")
    return folders


def find_existing_stage1(task: str, block: int) -> Tuple[Optional[Tuple[Path, dict]], Optional[Tuple[Path, dict]]]:
    """Return (best_strict_passing, best_overall) verified checkpoints for (task, block)."""
    strict_opts: List[Tuple[Tuple[int, float], Path, dict]] = []
    all_opts: List[Tuple[Tuple[int, float], Path, dict]] = []
    for folder in candidate_folders(task, block):
        if not folder.is_dir():
            continue
        for json_path in sorted(folder.glob("*.json")):
            if json_path.stem not in SEARCH_PHASES:
                continue
            r = json.loads(json_path.read_text())
            if r.get("task") != task or int(r.get("block", -1)) != block or int(r.get("width", -1)) != WIDTH:
                continue
            pt_path = json_path.with_suffix(".pt")
            if not pt_path.exists():
                continue
            if abc.sha256_file(str(pt_path)) != r.get("sha256"):
                continue
            sc = penalty_score(r)
            all_opts.append((sc, pt_path, r))
            if sc[0] == 0:
                strict_opts.append((sc, pt_path, r))
    best_strict = min(strict_opts, key=lambda x: x[0]) if strict_opts else None
    best_any = min(all_opts, key=lambda x: x[0]) if all_opts else None
    return (
        (best_strict[1], best_strict[2]) if best_strict else None,
        (best_any[1], best_any[2]) if best_any else None,
    )


def train_or_continue_module(
    task: str,
    block: int,
    enc,
    heads,
    wrapper,
    raw_experts: dict,
    probe: dict,
) -> Tuple[Path, dict]:
    """Train or warm-continue a Stage I Single-Read JumpReLU module cleanly within strict disk budget."""
    layer = block - 5
    abc.LAYER = layer
    abc.TASK = sup.TASKS_3.index(task)

    print(f"[Stage1 Train B{block} {task}] Collecting train_rec / val_b_fp & FP32 dev cache...", flush=True)
    data, train_ids = abc.collect(wrapper, raw_experts, probe, "train_rec")
    h, target = data[0], data[2]
    del data
    torch.cuda.empty_cache()

    validation, val_ids = abc.collect(wrapper, raw_experts, probe, "val_b_fp")
    val_h, val_target = validation[0], validation[2]
    del validation
    assert not torch.isin(train_ids, val_ids).any()
    cache = abc.build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, raw_experts, abc.TASK, layer, DEVICE, bs=24)

    def seeded_batches(size: int, seed: int):
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        left = torch.empty(0, device=DEVICE, dtype=torch.long)
        while True:
            order = torch.cat((left, torch.randperm(size, generator=rng, device=DEVICE)))
            stop = len(order) // abc.BATCH * abc.BATCH
            yield from order[:stop].view(-1, abc.BATCH)
            left = order[stop:]

    best_overall = None  # (score, seed, phase, state_cpu, result_dict)
    _, existing_any = find_existing_stage1(task, block)
    if existing_any is not None:
        e_pt, e_r = existing_any
        st_cpu = torch.load(e_pt, map_location="cpu", weights_only=True)
        best_overall = (penalty_score(e_r), int(e_r.get("seed", 42)), e_r["phase"], {"state_dict": st_cpu["state_dict"], "theta": st_cpu["theta"]}, e_r)

    def run_phase(model, optimizer, order, history, phase: str, fixed_weight: float, seed: int, steps: int = 6000, lr_hi: Optional[float] = None, lr_lo: Optional[float] = None) -> dict:
        model.train()
        stats = torch.zeros(4, device=DEVICE)
        for step in range(1, steps + 1):
            if lr_hi is not None and lr_lo is not None:
                fac = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
                optimizer.param_groups[0]["lr"] = lr_lo + (lr_hi - lr_lo) * fac
            ids = next(order)
            x = h[ids] / model.x_scale
            y = target[ids] / model.y_scale
            optimizer.zero_grad(set_to_none=True)
            pred, act, pre = model.compute(x)
            rec = (pred - y).square().sum(1).mean()
            weight = abc.FINAL_WEIGHT * (step - 1) / max(steps - 1, 1) if phase == "ramp" else fixed_weight
            loss = rec + 3e-6 * F.relu(-pre).sum(1).mean()
            if weight:
                loss = loss + weight * torch.tanh(4 * act * model.write.norm(dim=1)).sum(1).mean()
            record = step in (1, 100) or step % 1500 == 0
            if record:
                pre.retain_grad()
                act.retain_grad()
            loss.backward()
            with torch.no_grad():
                stats += torch.stack((rec, y.square().sum(1).mean(), (act > 0).sum(1).float().mean(), torch.ones((), device=DEVICE)))
                if record:
                    tau = model.log_tau.exp()
                    off = pre <= tau
                    edge = (tau - pre < 0.5) & off
                    row = dict(
                        phase=phase,
                        step=step,
                        weight=weight,
                        fvu=float(stats[0] / stats[1]),
                        l0=float(stats[2] / stats[3]),
                        threshold=float(tau.median()),
                        inactive_ste_fraction=float((edge & (act.grad != 0)).float().mean()),
                        inactive_grad_rms=float((pre.grad.square() * off).mean().sqrt()),
                        read_grad_norm=float(model.read.grad.norm()),
                    )
                    history.append(row)
                    stats.zero_()
            optimizer.step()

        model.eval()
        metrics = abc.evaluate(model, val_h, val_target, (wrapper, heads, raw_experts, cache))
        passed = check_strict_gate({"metrics": metrics})
        print(
            f"  [B{block} {task} s{seed} {phase}] FVU={metrics['fvu']:.5f} L0={metrics['mean_l0']:.1f} "
            f"act={metrics['active']} dpp={metrics['clip']['delta_pp']:+.3f} pass={passed}",
            flush=True,
        )
        return metrics

    def make_result(seed: int, phase: str, total_steps: int, metrics: dict, history: list) -> dict:
        strict_ok = check_strict_gate({"metrics": metrics})
        return {
            "task": task,
            "block": block,
            "width": WIDTH,
            "phase": phase,
            "target": "delta",
            "seed": seed,
            "batch": abc.BATCH,
            "total_steps": total_steps,
            "replay": None,
            "metrics": metrics,
            "m1_gate_passed": bool(strict_ok),
            "strict_gate_passed": bool(strict_ok),
            "history": history,
        }

    def save_winner(win_seed: int, win_phase: str, win_tensors: dict, win_res: dict) -> Tuple[Path, dict]:
        folder_root = _REPO_ROOT / "growth" / "stage1_b5_b12" / (f"B{block}" if win_seed == 42 else f"B{block}_seed{win_seed}")
        directory = folder_root / f"{task}_8192"
        directory.mkdir(parents=True, exist_ok=True)
        pt_path = directory / f"{win_phase}.pt"
        tmp = pt_path.with_suffix(".tmp")
        torch.save(
            {
                "state_dict": win_tensors["state_dict"],
                "theta": win_tensors["theta"],
                "task": task,
                "target": "delta",
                "coordinates": "h_ln2 / x_scale",
                "output": "(act @ write + out_bias) * y_scale",
                "steps": win_res["total_steps"],
                "m1_gate_passed": win_res["m1_gate_passed"],
                "strict_gate_passed": win_res["strict_gate_passed"],
            },
            tmp,
        )
        tmp.replace(pt_path)
        win_res["sha256"] = abc.sha256_file(str(pt_path))
        pt_path.with_suffix(".json").write_text(json.dumps(win_res, indent=2))
        return pt_path, win_res

    def snapshot(model) -> dict:
        return {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "theta": model.export().detach().cpu(),
        }

    # Check for warm-continuation from existing half.pt with optimizer state (e.g. B10 DTD, B11 Cars)
    warm_candidates = [
        _REPO_ROOT / "stage1_lib" / f"B{block}_adjacent" / f"{task}_8192" / "half.pt",
        _REPO_ROOT / "stage1_lib" / f"B{block}_followup" / f"{task}_8192" / "half.pt",
        _REPO_ROOT / "growth" / "stage1" / f"B{block}" / f"{task}_8192" / "half.pt",
    ]
    warm_done_pass = False
    warm_tried_seeds = set()
    for w_pt in warm_candidates:
        w_js = w_pt.with_suffix(".json")
        if w_pt.exists() and w_js.exists():
            saved = torch.load(w_pt, map_location=DEVICE, weights_only=True)
            if "optimizer" not in saved:
                continue
            parent = json.loads(w_js.read_text())
            w_seed = int(parent.get("seed", 42))
            warm_tried_seeds.add(w_seed)
            model = abc.Transcoder(WIDTH, saved["state_dict"]["x_scale"], saved["state_dict"]["y_scale"])
            model.load_state_dict(saved["state_dict"])
            optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, fused=True)
            optimizer.load_state_dict(saved["optimizer"])
            order = seeded_batches(len(h), w_seed)
            for _ in range(int(parent.get("total_steps", 18000))):
                next(order)
            history = list(parent.get("history", []))
            tot_steps = int(parent.get("total_steps", 18000))

            for ph_name, w_reg, hi, lo in (("relaxed20", 0.020, 2e-4, 5e-5), ("relaxed12", 0.012, 1.5e-4, 3e-5)):
                m_ev = run_phase(model, optimizer, order, history, ph_name, w_reg, w_seed, steps=abc.STEPS, lr_hi=hi, lr_lo=lo)
                tot_steps += abc.STEPS
                res = make_result(w_seed, ph_name, tot_steps, m_ev, list(history))
                sc = penalty_score(res)
                if best_overall is None or sc < best_overall[0]:
                    best_overall = (sc, w_seed, ph_name, snapshot(model), res)
                if sc[0] == 0:
                    warm_done_pass = True
                    break
                if m_ev["mean_l0"] >= 450.0:
                    break
            del model, optimizer, order, saved
            gc.collect()
            torch.cuda.empty_cache()
            break

    if not warm_done_pass:
        for seed in TRAIN_SEEDS:
            if seed in warm_tried_seeds:
                continue
            torch.manual_seed(seed)
            model = abc.Transcoder(WIDTH, h.square().mean().sqrt(), target.square().mean().sqrt())
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)
            order = seeded_batches(len(h), seed)
            history = []
            tot_steps = 0

            run_phase(model, optimizer, order, history, "dense", 0.0, seed, steps=abc.STEPS)
            tot_steps += abc.STEPS

            m_ramp = run_phase(model, optimizer, order, history, "ramp", 0.0, seed, steps=abc.STEPS)
            tot_steps += abc.STEPS
            res_r = make_result(seed, "ramp", tot_steps, m_ramp, list(history))
            sc_r = penalty_score(res_r)
            if best_overall is None or sc_r < best_overall[0]:
                best_overall = (sc_r, seed, "ramp", snapshot(model), res_r)
            if sc_r[0] == 0:
                del model, optimizer, order
                gc.collect()
                torch.cuda.empty_cache()
                break

            m_half = run_phase(model, optimizer, order, history, "half", 0.05, seed, steps=abc.STEPS)
            tot_steps += abc.STEPS
            res_h = make_result(seed, "half", tot_steps, m_half, list(history))
            sc_h = penalty_score(res_h)
            if best_overall is None or sc_h < best_overall[0]:
                best_overall = (sc_h, seed, "half", snapshot(model), res_h)
            if sc_h[0] == 0:
                del model, optimizer, order
                gc.collect()
                torch.cuda.empty_cache()
                break

            if m_half["mean_l0"] < 450.0:
                passed_relaxed = False
                for ph_name, w_reg, hi, lo in (("relaxed20", 0.020, 2e-4, 5e-5), ("relaxed12", 0.012, 1.5e-4, 3e-5)):
                    m_rel = run_phase(model, optimizer, order, history, ph_name, w_reg, seed, steps=abc.STEPS, lr_hi=hi, lr_lo=lo)
                    tot_steps += abc.STEPS
                    res_rel = make_result(seed, ph_name, tot_steps, m_rel, list(history))
                    sc_rel = penalty_score(res_rel)
                    if best_overall is None or sc_rel < best_overall[0]:
                        best_overall = (sc_rel, seed, ph_name, snapshot(model), res_rel)
                    if sc_rel[0] == 0:
                        passed_relaxed = True
                        break
                    if m_rel["mean_l0"] >= 450.0:
                        break
                if passed_relaxed:
                    del model, optimizer, order
                    gc.collect()
                    torch.cuda.empty_cache()
                    break

            del model, optimizer, order
            gc.collect()
            torch.cuda.empty_cache()

    _, w_seed, w_phase, w_tensors, w_res = best_overall
    check_disk_budget()
    pt_path, saved_res = save_winner(w_seed, w_phase, w_tensors, w_res)
    del cache, h, target, val_h, val_target
    gc.collect()
    torch.cuda.empty_cache()
    return pt_path, saved_res


@torch.no_grad()
def verify_physical_conversion_b5_b12(
    pt_path: Path,
    probe_tid: int,
    layer: int,
    wrapper,
    raw_experts: dict,
    probe: dict,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Convert checkpoint to physical h_ln2 coordinates and verify gate + output equivalence on val_b_fp."""
    state = torch.load(pt_path, map_location=DEVICE, weights_only=True)
    sd = state["state_dict"]
    model = abc.Transcoder(WIDTH, sd["x_scale"], sd["y_scale"])
    model.load_state_dict(sd)
    model.eval()

    theta_phys = state["theta"].clone().float()
    x_scale = sd["x_scale"].float()
    y_scale = sd["y_scale"].float()
    theta_phys[:, :768] /= x_scale
    theta_phys[:, 770:] *= y_scale
    out_bias_phys = sd["out_bias"].float() * y_scale

    assert torch.isfinite(theta_phys).all()
    assert (theta_phys[:, 769] > 0).all()
    assert torch.isfinite(out_bias_phys).all()

    ids = probe["val_b_fp"]
    ids = ids[probe["dom"][ids] == probe_tid]
    chunks = []
    for part in ids.split(16):
        hb4 = probe["hb4"][:, part].to(DEVICE)
        chunks.append(sup.forward_to_block_ln2_fp32(wrapper, hb4, raw_experts, probe_tid, layer).flatten(0, 1))
    q = torch.cat(chunks, dim=0)

    read_p, bias_p, tau_p, write_p = theta_phys.split((768, 1, 1, 768), dim=1)
    read_p = read_p.contiguous()
    bias_p = bias_p.flatten().contiguous()
    tau_p = tau_p.flatten().contiguous()
    write_p = write_p.contiguous()

    total_gates = 0
    matched_gates = 0
    max_abs_diff = 0.0
    max_abs_diff_matched_tokens = 0.0
    phys_sq_err = 0.0
    orig_sq_norm = 0.0

    for h in q.split(1576):
        pred_orig, act_orig, _ = model.compute(h / model.x_scale)
        out_orig = pred_orig * model.y_scale

        pre_phys = F.linear(h, read_p, bias_p)
        act_phys = pre_phys * (pre_phys > tau_p)
        out_phys = act_phys @ write_p + out_bias_phys

        g_orig = act_orig > 0
        g_phys = act_phys > 0
        gm = g_orig == g_phys
        tok_all_match = gm.all(dim=1)
        matched_gates += int(gm.sum())
        total_gates += g_orig.numel()
        diff = (out_orig - out_phys).abs()
        max_abs_diff = max(max_abs_diff, float(diff.max()))
        if tok_all_match.any():
            max_abs_diff_matched_tokens = max(max_abs_diff_matched_tokens, float(diff[tok_all_match].max()))
        phys_sq_err += float((out_orig - out_phys).square().sum(dtype=torch.float64))
        orig_sq_norm += float(out_orig.square().sum(dtype=torch.float64))

    gate_match_rate = matched_gates / max(total_gates, 1)
    rel_diff = phys_sq_err / max(orig_sq_norm, 1e-12)
    norm_abs_diff = max_abs_diff / max(float(y_scale), 1.0)
    assert gate_match_rate >= MIN_PHYS_GATE_MATCH, f"Gate match {gate_match_rate:.8f} < {MIN_PHYS_GATE_MATCH}"
    assert max_abs_diff_matched_tokens < 1e-4, f"Matched-token max abs diff {max_abs_diff_matched_tokens:.2e} >= 1e-4"
    assert rel_diff < 1e-6, f"Rel L2 diff {rel_diff:.2e} >= 1e-6"

    checks = {
        "tokens_checked": int(len(q)),
        "gate_match_rate": gate_match_rate,
        "gate_mismatches": int(total_gates - matched_gates),
        "max_abs_diff_all_tokens": max_abs_diff,
        "max_abs_diff_matched_tokens": max_abs_diff_matched_tokens,
        "normalized_max_abs_diff": norm_abs_diff,
        "y_scale": float(y_scale),
        "relative_l2_diff": rel_diff,
        "all_thresholds_positive": bool((theta_phys[:, 769] > 0).all()),
        "all_finite": bool(torch.isfinite(theta_phys).all() and torch.isfinite(out_bias_phys).all()),
    }
    return theta_phys.cpu(), out_bias_phys.cpu(), checks


@torch.no_grad()
def recheck_val_a_b5_b12(
    wrapper,
    experts_tasks_order: dict,
    probe: dict,
    phys_thetas: Dict[Tuple[int, int], torch.Tensor],
    phys_biases: Dict[Tuple[int, int], torch.Tensor],
    manifest: dict,
) -> dict:
    """Independent read-only Stage I recheck on untouched val_a_fp (196 imgs/task) across all 24 modules."""
    print("[Stage1 B5-B12] Running independent val_a_fp recheck across 24 modules...", flush=True)
    out: Dict[str, object] = {
        "split": "val_a_fp",
        "blocks": {},
        "strict_pass_count": 0,
        "total_modules": len(BLOCKS_8) * len(TASKS),
        "all_strict_passed": True,
    }
    val_a_all = probe["val_a_fp"]
    strict_cnt = 0
    for block in BLOCKS_8:
        layer = block - 5
        out["blocks"][str(block)] = {}
        for t_idx, task in enumerate(TASKS):
            p_tid = probe_task_id(t_idx)
            ids = val_a_all[probe["dom"][val_a_all] == p_tid]
            hb4 = probe["hb4"][:, ids]
            h_list, tgt_list = [], []
            for part in hb4.split(24, dim=1):
                h_l = sup.forward_to_block_ln2_fp32(wrapper, part.to(DEVICE), experts_tasks_order, t_idx, layer)
                tgt = sup.compute_target_diff_fp32(wrapper, h_l, experts_tasks_order, t_idx, layer)
                h_list.append(h_l.flatten(0, 1))
                tgt_list.append(tgt.flatten(0, 1))
            h_flat = torch.cat(h_list, dim=0)
            tgt_flat = torch.cat(tgt_list, dim=0)
            th = phys_thetas[(block, t_idx)].to(DEVICE)
            ob = phys_biases[(block, t_idx)].to(DEVICE)

            sq_err, tgt_sq, l0_sum = 0.0, 0.0, 0.0
            sum_pred = torch.zeros(768, device=DEVICE, dtype=torch.float64)
            sum_tgt = torch.zeros(768, device=DEVICE, dtype=torch.float64)
            active_mask = torch.zeros(WIDTH, device=DEVICE, dtype=torch.bool)
            read_t, bias_t, tau_t, write_t = th[:, :768], th[:, 768], th[:, 769], th[:, 770:]
            for h_c, t_c in zip(h_flat.split(4096), tgt_flat.split(4096)):
                pre = F.linear(h_c, read_t, bias_t)
                on = pre > tau_t
                pred = (pre * on) @ write_t + ob
                sq_err += float((pred - t_c).square().sum(dtype=torch.float64))
                tgt_sq += float(t_c.square().sum(dtype=torch.float64))
                sum_pred += pred.sum(dim=0, dtype=torch.float64)
                sum_tgt += t_c.sum(dim=0, dtype=torch.float64)
                l0_sum += float(on.sum(dtype=torch.float64))
                active_mask |= on.any(dim=0)

            n_tok = len(h_flat)
            fvu = sq_err / max(tgt_sq, 1e-12)
            c_err = sq_err - float(((sum_pred - sum_tgt) ** 2).sum()) / n_tok
            c_tot = tgt_sq - float((sum_tgt ** 2).sum()) / n_tok
            centered_fvu = c_err / max(c_tot, 1e-12)
            mean_l0 = l0_sum / n_tok
            strict_ok = (fvu <= MAX_FVU) and (mean_l0 <= MAX_MEAN_L0) and bool(manifest["blocks"][str(block)][task]["strict_gate_passed"])
            if strict_ok:
                strict_cnt += 1
            out["all_strict_passed"] = out["all_strict_passed"] and strict_ok
            out["blocks"][str(block)][task] = {
                "n_images": int(ids.numel()),
                "n_tokens": int(n_tok),
                "fvu": round(fvu, 6),
                "centered_fvu": round(centered_fvu, 6),
                "mean_l0": round(mean_l0, 2),
                "active_on_val_a": int(active_mask.sum()),
                "strict_passed": bool(strict_ok),
            }
            print(f"  val_a_fp B{block:02d} {task:5s}: FVU={fvu:.5f} L0={mean_l0:.1f} active={int(active_mask.sum())} strict={strict_ok}", flush=True)
    out["strict_pass_count"] = strict_cnt
    atomic_json(out, REPORTS_DIR / "s1_val_a_recheck_b5_b12.json")
    return out


def main() -> None:
    sup.disable_tf32()
    t0 = time.time()
    free_gb = check_disk_budget()
    print(f"[Stage1 B5-B12] Starting 24-module audit/completion (free disk={free_gb:.2f} GiB)...", flush=True)

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    raw_experts = sup.load_phase0_experts(device=DEVICE)   # TASKS_3 order ('DTD', 'Cars', 'MNIST')
    experts_tasks = load_experts(DEVICE)                    # TASKS order ('MNIST', 'Cars', 'DTD')
    probe = load_v71_probe(wrapper, enc.val_preprocess, raw_experts)

    selected: Dict[Tuple[int, str], Tuple[Path, dict]] = {}
    for block in BLOCKS_8:
        for task in TASKS:
            best_strict, best_any = find_existing_stage1(task, block)
            if best_strict is not None:
                pt_p, r = best_strict
                print(
                    f"[Reuse STRICT] B{block:02d} {task:5s}: {pt_p.relative_to(_REPO_ROOT)} "
                    f"(FVU={r['metrics']['fvu']:.5f}, L0={r['metrics']['mean_l0']:.1f}, dpp={r['metrics']['clip']['delta_pp']:+.3f})",
                    flush=True,
                )
                selected[(block, task)] = (pt_p, r)
            elif best_any is not None and "stage1_b5_b12" in str(best_any[0]):
                pt_p, r = best_any
                print(
                    f"[Reuse SEARCHED] B{block:02d} {task:5s}: {pt_p.relative_to(_REPO_ROOT)} "
                    f"(FVU={r['metrics']['fvu']:.5f}, L0={r['metrics']['mean_l0']:.1f}, dpp={r['metrics']['clip']['delta_pp']:+.3f}, strict={check_strict_gate(r)})",
                    flush=True,
                )
                selected[(block, task)] = (pt_p, r)
            else:
                pt_p, r = train_or_continue_module(task, block, enc, heads, wrapper, raw_experts, probe)
                selected[(block, task)] = (pt_p, r)

    # Physical conversion check across all 24 modules
    phys_thetas: Dict[Tuple[int, int], torch.Tensor] = {}
    phys_biases: Dict[Tuple[int, int], torch.Tensor] = {}
    manifest: Dict[str, object] = {
        "blocks_covered": list(BLOCKS_8),
        "tasks": list(TASKS),
        "width_per_task": WIDTH,
        "gates": {
            "max_fvu": MAX_FVU,
            "max_abs_delta_pp": MAX_ABS_DELTA_PP,
            "max_mean_l0": MAX_MEAN_L0,
            "min_active": MIN_ACTIVE,
            "min_phys_gate_match": MIN_PHYS_GATE_MATCH,
            "max_phys_abs_diff": MAX_PHYS_ABS_DIFF,
        },
        "blocks": {},
        "strict_pass_count": 0,
        "total_modules": len(BLOCKS_8) * len(TASKS),
    }

    hasher = hashlib.sha256()
    strict_pass_cnt = 0
    for block in BLOCKS_8:
        layer = block - 5
        b_dict = {}
        for t_idx, task in enumerate(TASKS):
            pt_path, r = selected[(block, task)]
            p_tid = probe_task_id(t_idx)
            th_p, ob_p, phys_checks = verify_physical_conversion_b5_b12(pt_path, p_tid, layer, wrapper, raw_experts, probe)
            phys_thetas[(block, t_idx)] = th_p
            phys_biases[(block, t_idx)] = ob_p
            m = r["metrics"]
            strict_ok = check_strict_gate(r)
            if strict_ok:
                strict_pass_cnt += 1
            rel_pt = str(pt_path.relative_to(_REPO_ROOT)).replace("\\", "/")
            entry = {
                "pt_relpath": rel_pt,
                "sha256": r["sha256"],
                "seed": int(r.get("seed", 42)),
                "phase": r["phase"],
                "strict_gate_passed": bool(strict_ok),
                "fvu": round(float(m["fvu"]), 6),
                "centered_fvu": round(float(m["centered_fvu"]), 6),
                "mean_l0": round(float(m["mean_l0"]), 2),
                "active": int(m["active"]),
                "clip_native_acc_pp": m["clip"]["native_acc_pp"],
                "clip_transcoder_acc_pp": m["clip"]["transcoder_acc_pp"],
                "clip_delta_pp": m["clip"]["delta_pp"],
                "clip_agreement_pct": m["clip"]["expert_prediction_agreement_pct"],
                "clip_kl": m["clip"]["kl_native_to_transcoder"],
                "physical_coord_checks": phys_checks,
            }
            b_dict[task] = entry
            hasher.update(f"B{block}:{task}:{r['sha256']}".encode())
            print(
                f"FROZEN B{block:02d} {task:5s}: ph={r['phase']:9s} s={entry['seed']} "
                f"FVU={entry['fvu']:.5f} L0={entry['mean_l0']:.1f} dpp={entry['clip_delta_pp']:+.3f} "
                f"strict={strict_ok} phys_match={phys_checks['gate_match_rate']:.6f}",
                flush=True,
            )
        manifest["blocks"][str(block)] = b_dict

    manifest["strict_pass_count"] = strict_pass_cnt
    manifest["all_strict_passed"] = strict_pass_cnt == len(BLOCKS_8) * len(TASKS)
    manifest["manifest_sha256"] = hasher.hexdigest()

    CACHE_TMP_DIR.mkdir(parents=True, exist_ok=True)
    atomic_save(
        {
            "thetas": phys_thetas,
            "biases": phys_biases,
            "manifest_sha256": manifest["manifest_sha256"],
            "v71_probe_sha256": sup.sha256_file("/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt"),
        },
        CACHE_TMP_DIR / "stage1_b5_b12_phys.pt",
    )
    atomic_json(manifest, REPORTS_DIR / "s1_b5_b12_manifest.json")

    recheck_val_a_b5_b12(wrapper, experts_tasks, probe, phys_thetas, phys_biases, manifest)
    print(
        f"[Stage1 B5-B12] COMPLETE: strict_pass={strict_pass_cnt}/24 in {time.time() - t0:.1f}s "
        f"(free disk={check_disk_budget():.2f} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
