"""Freeze and complete Stage I Single-Read JumpReLU modules for B5, B6, B7 across MNIST, Cars, DTD."""
import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
import train_cars_abc as abc
from stage2_v80.data_splits import ARTIFACTS_DIR, BLOCKS, DEVICE, TASKS, WIDTH, atomic_json, load_v71_probe

# Strict Stage I freezing criteria (P1 fix: explicit L0 & active gates)
MAX_FVU = 0.05
MAX_ABS_DELTA_PP = 0.30
MAX_MEAN_L0 = 500.0
MIN_ACTIVE = 2000
MAX_CANONICAL_ERR = 1e-4
MIN_PHYS_GATE_MATCH = 0.99999
MAX_PHYS_ABS_DIFF = 1e-3
MAX_PHYS_REL_DIFF = 1e-8
CANDIDATE_SEEDS = (42, 84, 126, 252)


def find_passing_stage1(task: str, block: int) -> Optional[Tuple[float, Path, dict]]:
    """Find best passing Stage I checkpoint satisfying FVU, CLIP delta, L0 sparsity, and SHA256."""
    base_dir = _REPO_ROOT / "growth" / "stage1"
    folders = [base_dir / f"B{block}" / f"{task}_8192"]
    for seed in CANDIDATE_SEEDS:
        folders.append(base_dir / f"B{block}_seed{seed}" / f"{task}_8192")

    options: List[Tuple[float, Path, dict]] = []
    for folder in folders:
        if not folder.is_dir():
            continue
        for json_path in sorted(folder.glob("*.json")):
            if json_path.stem not in ("ramp", "half"):
                continue
            r = json.loads(json_path.read_text())
            m = r["metrics"]
            pt_path = json_path.with_suffix(".pt")
            if not pt_path.exists():
                continue
            if not (
                r.get("task") == task
                and r.get("block") == block
                and r.get("width") == WIDTH
                and r.get("m1_gate_passed") is True
                and m["fvu"] <= MAX_FVU
                and abs(m["clip"]["delta_pp"]) <= MAX_ABS_DELTA_PP
                and m["mean_l0"] <= MAX_MEAN_L0
                and m["active"] >= MIN_ACTIVE
                and m["canonical_gate_match"] is True
                and m["canonical_max_abs_error"] < MAX_CANONICAL_ERR
            ):
                continue
            if abc.sha256_file(str(pt_path)) != r.get("sha256"):
                continue
            options.append((float(m["fvu"]), pt_path, r))
    return min(options, key=lambda x: x[0], default=None)


def train_stage1_seed(task: str, block: int, seed: int, enc, heads, wrapper, experts, probe) -> None:
    """Train exact adjacent.py Stage I recipe (dense -> ramp -> half) for (task, block, seed)."""
    layer = block - 5
    abc.LAYER = layer
    abc.TASK = sup.TASKS_3.index(task)
    folder_root = _REPO_ROOT / "growth" / "stage1" / (f"B{block}" if seed == 42 else f"B{block}_seed{seed}")
    directory = folder_root / f"{task}_8192"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "half.json").exists():
        return

    print(f"[Stage1 Train] task={task} block=B{block} seed={seed}", flush=True)
    data, train_ids = abc.collect(wrapper, experts, probe, "train_rec")
    h, target = data[0], data[2]
    del data
    torch.cuda.empty_cache()
    validation, val_ids = abc.collect(wrapper, experts, probe, "val_b_fp")
    val_h, val_target = validation[0], validation[2]
    del validation
    assert not torch.isin(train_ids, val_ids).any()
    cache = abc.build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, experts, abc.TASK, layer, DEVICE, bs=24)

    torch.manual_seed(seed)
    model = abc.Transcoder(WIDTH, h.square().mean().sqrt(), target.square().mean().sqrt())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)

    def seeded_batches(size: int):
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        left = torch.empty(0, device=DEVICE, dtype=torch.long)
        while True:
            order = torch.cat((left, torch.randperm(size, generator=rng, device=DEVICE)))
            stop = len(order) // abc.BATCH * abc.BATCH
            yield from order[:stop].view(-1, abc.BATCH)
            left = order[stop:]

    order = seeded_batches(len(h))
    history = []

    def phase_train(phase: str, fixed_weight: float = 0.0) -> None:
        model.train()
        stats = torch.zeros(4, device=DEVICE)
        for step in range(1, abc.STEPS + 1):
            ids = next(order)
            x = h[ids] / model.x_scale
            y = target[ids] / model.y_scale
            optimizer.zero_grad(set_to_none=True)
            pred, act, pre = model.compute(x)
            rec = (pred - y).square().sum(1).mean()
            weight = abc.FINAL_WEIGHT * (step - 1) / (abc.STEPS - 1) if phase == "ramp" else fixed_weight
            loss = rec + 3e-6 * F.relu(-pre).sum(1).mean()
            if weight:
                loss = loss + weight * torch.tanh(4 * act * model.write.norm(dim=1)).sum(1).mean()
            record = step in (1, 100) or step % 1000 == 0
            if record:
                pre.retain_grad()
                act.retain_grad()
            loss.backward()
            with torch.no_grad():
                stats += torch.stack(
                    (rec, y.square().sum(1).mean(), (act > 0).sum(1).float().mean(), torch.ones((), device=DEVICE))
                )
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
                    print(f"B{block}_{task}_s{seed}", json.dumps(row), flush=True)
                    stats.zero_()
            optimizer.step()

    def save_phase(phase: str, total_steps: int) -> None:
        model.eval()
        metrics = abc.evaluate(model, val_h, val_target, (wrapper, heads, experts, cache))
        passed = metrics["fvu"] <= MAX_FVU and abs(metrics["clip"]["delta_pp"]) <= MAX_ABS_DELTA_PP
        result = dict(
            task=task,
            block=block,
            width=WIDTH,
            phase=phase,
            target="delta",
            seed=seed,
            batch=abc.BATCH,
            total_steps=total_steps,
            replay=None,
            metrics=metrics,
            m1_gate_passed=passed,
            history=history,
        )
        pt_path = directory / f"{phase}.pt"
        tmp = pt_path.with_suffix(".tmp")
        torch.save(
            dict(
                state_dict=model.state_dict(),
                optimizer=optimizer.state_dict(),
                theta=model.export().detach(),
                task=task,
                target="delta",
                coordinates="h_ln2 / x_scale",
                output="(act @ write + out_bias) * y_scale",
                steps=total_steps,
                m1_gate_passed=passed,
            ),
            tmp,
        )
        tmp.replace(pt_path)
        result["sha256"] = abc.sha256_file(str(pt_path))
        pt_path.with_suffix(".json").write_text(json.dumps(result, indent=2))
        print("DONE", f"B{block}", task, f"seed={seed}", phase, metrics["fvu"], metrics["mean_l0"], metrics["clip"]["delta_pp"], flush=True)

    phase_train("dense", 0.0)
    phase_train("ramp", 0.0)
    save_phase("ramp", 12000)
    phase_train("half", 0.05)
    save_phase("half", 18000)
    del cache, h, target, val_h, val_target, model, optimizer, order
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def verify_physical_conversion(pt_path: Path, task_idx: int, layer: int, wrapper, experts, probe) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Convert checkpoint to physical h_ln2 coordinates and verify gate + output equivalence on val_b_fp."""
    state = torch.load(pt_path, map_location=DEVICE, weights_only=True)
    assert state["m1_gate_passed"] is True
    sd = state["state_dict"]

    # Build original Transcoder module to compare against
    model = abc.Transcoder(WIDTH, sd["x_scale"], sd["y_scale"])
    model.load_state_dict(sd)
    model.eval()

    # Physical h_ln2 coordinate conversion
    theta_phys = state["theta"].clone().float()
    x_scale = sd["x_scale"].float()
    y_scale = sd["y_scale"].float()
    theta_phys[:, :768] /= x_scale
    theta_phys[:, 770:] *= y_scale
    out_bias_phys = sd["out_bias"].float() * y_scale

    assert torch.isfinite(theta_phys).all()
    assert (theta_phys[:, 769] > 0).all()
    assert torch.isfinite(out_bias_phys).all()

    # Collect val_b_fp hidden states in FP32 (using sup.TASKS_3 indexing for probe & raw phase0 experts)
    probe_tid = sup.TASKS_3.index(TASKS[task_idx])
    ids = probe["val_b_fp"]
    ids = ids[probe["dom"][ids] == probe_tid]
    chunks = []
    for part in ids.split(16):
        hb4 = probe["hb4"][:, part].to(DEVICE)
        chunks.append(sup.forward_to_block_ln2_fp32(wrapper, hb4, experts, probe_tid, layer).flatten(0, 1))
    q = torch.cat(chunks, dim=0)

    # Compare original coordinate evaluation vs physical-coordinate execution
    read_p, bias_p, tau_p, write_p = theta_phys.split((768, 1, 1, 768), dim=1)
    read_p = read_p.contiguous()
    bias_p = bias_p.flatten().contiguous()
    tau_p = tau_p.flatten().contiguous()
    write_p = write_p.contiguous()

    total_gates = 0
    matched_gates = 0
    max_abs_diff = 0.0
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
        matched_gates += int((g_orig == g_phys).sum())
        total_gates += g_orig.numel()
        max_abs_diff = max(max_abs_diff, float((out_orig - out_phys).abs().max()))
        phys_sq_err += float((out_orig - out_phys).square().sum(dtype=torch.float64))
        orig_sq_norm += float(out_orig.square().sum(dtype=torch.float64))

    gate_match_rate = matched_gates / max(total_gates, 1)
    rel_diff = phys_sq_err / max(orig_sq_norm, 1e-12)
    assert gate_match_rate >= MIN_PHYS_GATE_MATCH, f"Gate match {gate_match_rate:.8f} < {MIN_PHYS_GATE_MATCH}"
    assert max_abs_diff < MAX_PHYS_ABS_DIFF, f"Max abs diff {max_abs_diff:.2e} >= {MAX_PHYS_ABS_DIFF}"
    assert rel_diff < MAX_PHYS_REL_DIFF, f"Rel L2 diff {rel_diff:.2e} >= {MAX_PHYS_REL_DIFF}"

    checks = {
        "tokens_checked": int(len(q)),
        "gate_match_rate": gate_match_rate,
        "gate_mismatches": int(total_gates - matched_gates),
        "max_abs_diff": max_abs_diff,
        "relative_l2_diff": rel_diff,
        "all_thresholds_positive": bool((theta_phys[:, 769] > 0).all()),
        "all_finite": bool(torch.isfinite(theta_phys).all() and torch.isfinite(out_bias_phys).all()),
    }
    return theta_phys.cpu(), out_bias_phys.cpu(), checks


def load_frozen_block_theta(block: int, device=DEVICE) -> Tuple[torch.Tensor, torch.Tensor, List[str], dict]:
    """Load verified physical-coordinate Stage I parameters for a block using manifest."""
    manifest_path = ARTIFACTS_DIR / "stage1_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["blocks"][str(block)]
    thetas, biases, hashes = [], [], []
    for task in TASKS:
        row = entries[task]
        pt_path = _REPO_ROOT / row["pt_relpath"]
        assert abc.sha256_file(str(pt_path)) == row["sha256"], f"SHA256 mismatch for {pt_path}"
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
        sd = state["state_dict"]
        th = state["theta"].clone().float()
        th[:, :768] /= sd["x_scale"].float()
        th[:, 770:] *= sd["y_scale"].float()
        ob = sd["out_bias"].float() * sd["y_scale"].float()
        thetas.append(th)
        biases.append(ob)
        hashes.append(row["sha256"])
    return torch.cat(thetas, dim=0).to(device), torch.stack(biases, dim=0).to(device), hashes, manifest


def main() -> None:
    sup.disable_tf32()
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = sup.load_phase0_experts(device=DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    # Ensure every (block, task) in B5, B6, B7 has a passing Stage I checkpoint
    for block in BLOCKS:
        for task in TASKS:
            found = find_passing_stage1(task, block)
            if found is not None:
                continue
            for seed in CANDIDATE_SEEDS:
                train_stage1_seed(task, block, seed, enc, heads, wrapper, experts, probe)
                found = find_passing_stage1(task, block)
                if found is not None:
                    break
            if found is None:
                raise RuntimeError(f"Stage I failed all candidate seeds {CANDIDATE_SEEDS} for B{block} {task}!")

    # Verify physical coordinate conversion & write manifest
    manifest: Dict[str, object] = {
        "blocks_covered": list(BLOCKS),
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
    }
    hasher = hashlib.sha256()
    for block in BLOCKS:
        layer = block - 5
        b_dict = {}
        for t_idx, task in enumerate(TASKS):
            _, pt_path, r = find_passing_stage1(task, block)
            _, _, phys_checks = verify_physical_conversion(pt_path, t_idx, layer, wrapper, experts, probe)
            m = r["metrics"]
            rel_pt = str(pt_path.relative_to(_REPO_ROOT)).replace("\\", "/")
            entry = {
                "pt_relpath": rel_pt,
                "sha256": r["sha256"],
                "seed": r["seed"],
                "phase": r["phase"],
                "fvu": m["fvu"],
                "centered_fvu": m["centered_fvu"],
                "mean_l0": m["mean_l0"],
                "active": m["active"],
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
                f"FROZEN B{block} {task}: phase={r['phase']} seed={r['seed']} "
                f"FVU={m['fvu']:.5f} L0={m['mean_l0']:.1f} delta={m['clip']['delta_pp']:+.3f}pp "
                f"phys_gate_match={phys_checks['gate_match_rate']:.6f} max_diff={phys_checks['max_abs_diff']:.2e}",
                flush=True,
            )
        manifest["blocks"][str(block)] = b_dict

    manifest["manifest_sha256"] = hasher.hexdigest()
    atomic_json(manifest, ARTIFACTS_DIR / "stage1_manifest.json")
    print("MANIFEST_SHA256", manifest["manifest_sha256"], flush=True)


if __name__ == "__main__":
    main()
