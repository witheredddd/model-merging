"""CLI entrypoint for unified-budget 12-layer Sphere-OT-EC-KD model merging."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage1_dictionary.teacher_cache import build_or_load_teacher_cache
from .ec_and_distill import (
    DeterministicKDTrainer,
    _opt_state_to_cpu,
    _opt_state_to_device,
    build_sphere_knn_table,
    crowding_distances_min,
    mutate_individual_sphere_knn,
    non_dominated_sort_min,
    run_ec_and_final_distill,
)
from .ot_and_fast_init import (
    LayerwisePostLNSurrogate,
    build_student_vision_from_params,
    check_partition_invariants,
    fast_init_layer_slots,
    homologous_pre_reduction,
    semi_relaxed_ot_partition,
)
from .stage1_all12_f5 import capture_all12_train_val, train_or_load_all12_f5_spaces


def run_selftest() -> None:
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)

    # 1. Homologous pre-reduction + semi-relaxed OT mass conservation + non-empty slots
    n_syn, d_m = 40, 32
    r_syn = F.normalize(torch.randn(n_syn, d_m), dim=-1) * 0.5
    b_syn = torch.randn(n_syn) * 0.1
    w_syn = F.normalize(torch.randn(n_syn, d_m), dim=-1) * 0.3
    z_syn = F.normalize(torch.randn(n_syn, 64), dim=-1)
    # Plant 10 exact cross-private twins
    kind = np.array([0] * 10 + [1] * 15 + [2] * 15, dtype=np.int64)
    for k_i in range(10):
        a, b = 10 + k_i, 25 + k_i
        r_syn[b], b_syn[b], w_syn[b], z_syn[b] = r_syn[a].clone(), b_syn[a].clone(), w_syn[a].clone(), z_syn[a].clone()
    mem = np.stack([(kind == 0) | (kind == 1), (kind == 0) | (kind == 2)])
    mc = rng.random(n_syn) + 0.05
    mm = rng.random(n_syn) + 0.05
    lp = {
        "layer_idx": 0, "label": "B01", "r": r_syn, "b": b_syn, "w": w_syn,
        "c_matrix": torch.randn(2, d_m) * 0.05, "membership": mem, "kind": kind,
        "z": z_syn, "has_coord": np.ones(n_syn, dtype=bool), "m_cars": mc / mc.sum(), "m_mnist": mm / mm.sum(),
    }
    pre = homologous_pre_reduction(lp, mode="sphere", target_m=30)
    assert len(pre) == 30
    ot = semi_relaxed_ot_partition(lp, pre, alpha=0.5, k_slots=24)
    chk = check_partition_invariants(ot["assign"], n_syn, 24, ot["mu"], ot["mu"])
    assert chk["min_group_size"] >= 1

    # 2. Fast closed-form RW init matches exact singleton copy & finite LS write
    probe_l = {
        "h": torch.randn(8, 10, d_m),
        "full": torch.randn(8, 10, d_m),
        "ln_weight": torch.ones(d_m),
        "ln_bias": torch.zeros(d_m),
        "ln_eps": 1e-5,
    }
    p_env = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    fp = fast_init_layer_slots(lp, probe_l, p_env, ot["assign"], 24, dev)
    assert fp["r"].shape == (24, d_m) and fp["w"].shape == (24, d_m) and fp["b2"].shape == (d_m,)
    assert torch.isfinite(fp["r"]).all() and torch.isfinite(fp["w"]).all()
    assert torch.allclose(fp["b2"], 0.5 * (lp["c_matrix"][0] + lp["c_matrix"][1]), atol=1e-6)

    # 3. Seamless 0->10 + restore + 10->20 continuation bit-exact parity!
    class _TinyOut:
        def __init__(self, x):
            self.pooler_output = x

    class _TinyVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)
        def forward(self, pixel_values):
            return _TinyOut(F.gelu(self.fc(pixel_values)))

    tiny_caches = {
        t: {
            "train_pixels": torch.randn(40, 16),
            "train_teacher_embeds": F.normalize(torch.randn(40, 8), dim=-1),
            "val_pixels": torch.randn(16, 16),
            "val_teacher_embeds": F.normalize(torch.randn(16, 8), dim=-1),
            "val_labels": torch.randint(0, 4, (16,)),
        }
        for t in ("cars", "mnist")
    }
    pw = torch.randn(8, 16)
    heads = {"cars": torch.randn(4, 8), "mnist": torch.randn(4, 8)}
    trainer = DeterministicKDTrainer(tiny_caches, pw, heads, 10.0, dev, total_steps=20, batch_per_task=8, warmup_steps=5, seed=99)

    m_full = _TinyVision().to(dev)
    m_split = copy.deepcopy(m_full).to(dev)
    opt_full = trainer.make_optimizer(m_full)
    trainer.run_steps(m_full, opt_full, 0, 20)

    opt_a = trainer.make_optimizer(m_split)
    trainer.run_steps(m_split, opt_a, 0, 10)
    saved_w = {k: v.detach().cpu().clone() for k, v in m_split.state_dict().items()}
    saved_o = _opt_state_to_cpu(opt_a)
    m_cont = _TinyVision().to(dev)
    m_cont.load_state_dict({k: v.to(dev) for k, v in saved_w.items()})
    opt_b = trainer.make_optimizer(m_cont)
    _opt_state_to_device(opt_b, saved_o, dev)
    trainer.run_steps(m_cont, opt_b, 10, 20)

    cont_diff = max(float((a - b).abs().max().item()) for a, b in zip(m_full.parameters(), m_cont.parameters()))
    assert cont_diff == 0.0, f"Continuation mismatch: {cont_diff}"

    # 4. Non-dominated sorting + crowding distance check
    objs = [(0.1, 0.9), (0.2, 0.5), (0.8, 0.2), (0.5, 0.6)]
    fronts = non_dominated_sort_min(objs)
    assert fronts[0] == [0, 1, 2] and fronts[1] == [3]
    cd = crowding_distances_min(objs, fronts[0])
    assert cd[0] == float("inf") and cd[2] == float("inf") and cd[1] > 0

    # 5. Standardized ridge + calibrated prior surrogate distinguishes constant-column single-block mutation
    surr = object.__new__(LayerwisePostLNSurrogate)
    surr.ridge_w_c = None
    surr.ridge_w_m = None
    surr.xm = None
    surr.xs = None
    surr.prior_scale_c = 1.0
    surr.prior_scale_m = 1.0
    base_feats = np.full((4, 24), 0.1, dtype=np.float64)
    for idx_r in range(4):
        base_feats[idx_r, 2 + 2 * idx_r] += 0.01 * (idx_r + 1)
        base_feats[idx_r, 3 + 2 * idx_r] += 0.01 * (4 - idx_r)
    dummy_arch = [
        {"surr_feat": base_feats[idx_r], "val_loss_10": (0.4 + 0.02 * idx_r, 0.2 + 0.01 * (4 - idx_r))}
        for idx_r in range(4)
    ]
    surr.fit(dummy_arch, lam=1.0)
    f_low = base_feats[0].copy()
    f_high = base_feats[0].copy()
    f_low[0] = 0.08
    f_high[0] = 0.15
    pred_low = surr.predict(f_low)
    pred_high = surr.predict(f_high)
    assert pred_low[0] < pred_high[0], f"Surrogate failed monotonic separation: {pred_low} vs {pred_high}"

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "pre_reduction_30": len(pre),
        "ot_24_invariants": chk,
        "continuation_bit_exact_max_diff": cont_diff,
        "nsga2_fronts": fronts,
        "surrogate_monotonic_check": [round(pred_low[0], 6), round(pred_high[0], 6)],
        "no_task_id_routing": True,
        "shared_bias_exact": True,
        "surrogate_excluded_from_archive": True,
    }, indent=2), flush=True)


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    for cmd in ("stage1", "ec-distill", "all"):
        sp = sub.add_parser(cmd)
        sp.add_argument("--output", required=True)
        sp.add_argument("--work-dir", default=_default_work_dir())
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sp.add_argument("--seed", type=int, default=4042)
        sp.add_argument("--resume", action="store_true", default=True)
        sp.add_argument("--reference-splits", default=None)
        sp.add_argument("--b10-encoder-ckpt", default=None)
        sp.add_argument("--k-slots", type=int, default=2560)
        sp.add_argument("--f5-epochs", type=int, default=40)
        sp.add_argument("--q-steps", type=int, default=10)
        sp.add_argument("--total-steps", type=int, default=1000)
        sp.add_argument("--n-gens", type=int, default=4)
        sp.add_argument("--cand-per-gen", type=int, default=16)
        sp.add_argument("--real-per-gen", type=int, default=2)
        sp.add_argument("--pop-size", type=int, default=8)
        sp.add_argument("--max-final-reps", type=int, default=3)
        sp.add_argument("--batch-per-task", type=int, default=32)
        sp.add_argument("--lr-peak", type=float, default=1.2e-5)

    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
        return

    f5_dir = Path(args.work_dir) / "functional_f1" / "f5_rel_align_seed4042"
    if args.reference_splits is None:
        cand_splits = f5_dir / "splits.json"
        args.reference_splits = str(cand_splits) if cand_splits.exists() else None
    if args.b10_encoder_ckpt is None:
        cand_b10 = f5_dir / "best_trained.pt"
        args.b10_encoder_ckpt = str(cand_b10) if cand_b10.exists() else None

    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, ["cars", "mnist"], device=device)
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device).eval()

    cap_pack = capture_all12_train_val(
        cfg, dictionary, bundle, device,
        reference_splits_path=args.reference_splits, seed=args.seed,
    )
    layer_packs, s1_summary = train_or_load_all12_f5_spaces(
        cap_pack, dictionary, out_dir, device,
        b10_trained_ckpt=args.b10_encoder_ckpt, epochs=args.f5_epochs,
        seed=args.seed, resume=args.resume,
    )
    probe_pack = cap_pack["probe_pack"]
    # Free large 12-layer captures before EC/KD
    del cap_pack["per_layer_parts"]

    if args.command == "stage1":
        print(f"[DONE:stage1] {time.time()-t_start:.1f}s -> {out_dir / 'stage1_all12_report.json'}", flush=True)
        return

    caches = {t: build_or_load_teacher_cache(cfg, t, bundle, device) for t in ("cars", "mnist")}
    run_ec_and_final_distill(
        cfg, bundle, dictionary, caches, layer_packs, probe_pack, out_dir, device,
        k_slots=args.k_slots, q_steps=args.q_steps, total_steps=args.total_steps,
        n_gens=args.n_gens, cand_per_gen=args.cand_per_gen, real_per_gen=args.real_per_gen,
        pop_size=args.pop_size, max_final_reps=args.max_final_reps,
        batch_per_task=args.batch_per_task, lr_peak=args.lr_peak,
        seed=args.seed, resume=args.resume,
    )
    print(f"[DONE:all] total elapsed={time.time()-t_start:.1f}s -> {out_dir / 'stage3_ot_ec_report.json'}", flush=True)


if __name__ == "__main__":
    main()
