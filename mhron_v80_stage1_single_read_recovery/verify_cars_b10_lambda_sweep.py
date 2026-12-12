"""Validate the three full Cars B10 runs and print comparable metrics."""

import hashlib
import json
import sys
from pathlib import Path

import torch


def verify_run(root, coefficient):
    run = root / f"lambda_{coefficient}"
    assert (run / "exit_code").read_text().strip() == "0", run
    report = json.loads((run / "stage1_Cars_B10_report.json").read_text())
    model_path = run / "stage1_primitives_Cars_B10.pt"
    with model_path.open("rb") as model_file:
        assert hashlib.file_digest(model_file, "sha256").hexdigest() == report["ckpt_sha256"]
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    expected_args = {"task": "Cars", "block": 10, "seed": 42, "batch": 8, "width": 4096,
                     "steps": 6000, "smoke": False, "lambda_sp": float(coefficient)}
    assert all(report["args"][key] == value for key, value in expected_args.items())
    assert report["train_steps"] == report["training_history"][-1]["step"] == 6000
    assert report["training_history"][-1]["lambda_sp"] == float(coefficient)
    visits = report["training_visits"]
    assert (visits["own@own"], visits["own@base"], visits["other@other"]) == (24000, 12000, 12000)
    assert state["format"] == report["format"] == "single_read_jumprelu_v1"
    theta = state["canonical_theta"]
    assert list(theta.shape) == [4096, 1538] and torch.isfinite(theta).all()
    assert (theta[:, 769] > 0).all()
    assert float((theta[:, 770:].norm(dim=-1) - 1).abs().max()) < 1e-5

    own = report["val_b_own"]
    clip = report["real_clip_single_layer"]
    assert own["images"] == 196 and own["tokens"] == 38612
    assert own["canonical_gate_match"] and own["canonical_max_abs_error"] < 1e-4
    assert clip["n_images"] == 814 and clip["strict_fp32_end_to_end"]
    gate = own["fvu"] <= 0.05 and abs(clip["delta_pp"]) <= 0.3
    assert state["m1_gate_passed"] == report["m1_gate_passed"] == gate

    return {
        "lambda_sp": float(coefficient),
        "own_fvu": own["fvu"],
        "own_l0": own["mean_l0"],
        "own_active_primitives": round(4096 * (1 - own["dead_fraction"])),
        "weighted_multicontext_fvu": report["val_b_weighted_multicontext_fvu"],
        "clip_delta_pp": clip["delta_pp"],
        "clip_kl_native_to_transcoder": clip["kl_native_to_transcoder"],
        "clip_prediction_agreement_pct": clip["expert_prediction_agreement_pct"],
        "m1_gate_passed": gate,
        "training_seconds": report["elapsed_sec"],
    }


if __name__ == "__main__":
    sweep_root = Path(sys.argv[1])
    for value in ("0", "1e-7", "5e-7"):
        print(json.dumps(verify_run(sweep_root, value)), flush=True)
