# Stage 3–6: Unified-Budget 12-Layer Sphere–OT–EC–KD Small-Dictionary Model Merging

This document covers the complete, self-contained runnable pipeline implemented in `native_mlp/stage3_ot_ec_merge/` (plus the preceding B10 diagnostic scripts in `native_mlp/stage2_functional/`).

## 1. Environment Setup

Install runtime dependencies (Python 3.10+, CUDA GPU recommended for full 12-layer training; `selftest` runs cleanly on both CUDA and CPU):

```bash
pip install -r native_mlp/requirements.txt
```

## 2. Directory Structure

```text
native_mlp/
├── common/                         # Shared CLIP loading, native ops, and official test evaluation
├── stage0_diagnosis/               # MLP-only expert training & sparsity diagnostics
├── stage1_dictionary/              # 50,734-atom progressive shared dictionary & teacher caches
├── stage2_functional/
│   ├── direct_functional_f5.py     # F5 relation-alignment spherical Encoder (B10)
│   ├── audit_direct_sphere_npz.py  # Sphere NPZ diagnostic helper
│   ├── direct_functional_stl.py    # Native STL (SimSiam) controlled baseline
│   ├── test_direct_functional_stl.py
│   ├── mass_weighted_sphere_fusion.py
│   └── full_b10_neighbor_distill_audit.py  # Full 5,504-atom B10 neighbor distillation audit
├── stage3_ot_ec_merge/
│   ├── __init__.py
│   ├── stage1_all12_f5.py          # Single-pass 12-layer capture, physical oracles, F5 training/reuse
│   ├── ot_and_fast_init.py         # Homologous pre-reduction, semi-relaxed OT, fast LS init, surrogate
│   ├── ec_and_distill.py           # Short-horizon (q=10) KD, sphere-KNN EC, 10->1000 continuation, test eval
│   └── run_pipeline.py             # Unified CLI entrypoint (`selftest`, `stage1`, `ec-distill`, `all`)
├── outputs/native_mlp/reports/     # Compact JSON reports and training logs (no binary weights)
└── requirements.txt
```

## 3. Quick Verification (`selftest`)

Run from the repository root (`model-merging/`). These tests validate partition invariants, fast LS initialization, bit-exact `0 -> 10 -> 20` optimizer continuation, NSGA-II non-dominated sorting, and monotonic surrogate separation:

```bash
# GPU or CPU auto-detected
python -m native_mlp.stage3_ot_ec_merge.run_pipeline selftest

# Force CPU-only verification
CUDA_VISIBLE_DEVICES="" python -m native_mlp.stage3_ot_ec_merge.run_pipeline selftest

# Companion B10 diagnostic selftests
python -m native_mlp.stage2_functional.full_b10_neighbor_distill_audit selftest
python -m native_mlp.stage2_functional.test_direct_functional_stl
```

## 4. End-to-End Runnable Workflow

> Paths default to `/root/autodl-tmp/native_mlp/outputs/native_mlp` when present, otherwise `./native_mlp/outputs/native_mlp`. Pass `--work-dir <DIR>` explicitly to override.

1. **Stage 0 (Single-task MLP-only experts)**: `native_mlp/stage0_diagnosis/train_mlp_only.py` (produces frozen `cars` and `mnist` experts under `<work-dir>/checkpoints`).
2. **Stage 1 (50,734-atom progressive shared dictionary)**: `native_mlp/stage1_dictionary/train_progressive.py` (produces the shared 12-layer RW dictionary checkpoint and `<work-dir>/teacher_caches/`).
3. **Stage 2 (Optional B10 F5 & full 5,504-atom neighbor distillation audit)**:
   ```bash
   python -m native_mlp.stage2_functional.full_b10_neighbor_distill_audit run \
     --output <work-dir>/full_b10_neighbor_distill_seed4042
   ```
4. **Stage 3–6 (Unified-budget 12-layer `K = 2,560` Sphere–OT–EC–KD merging)**:
   ```bash
   python -m native_mlp.stage3_ot_ec_merge.run_pipeline all \
     --output <work-dir>/stage3_ot_ec_k2560_seed4042 \
     --work-dir <work-dir> \
     --k-slots 2560 \
     --f5-epochs 40 \
     --q-steps 10 \
     --total-steps 1000 \
     --n-gens 4 \
     --cand-per-gen 16 \
     --real-per-gen 2 \
     --lr-peak 1.2e-5
   ```
   - On a fresh machine where `functional_f1/f5_rel_align_seed4042/best_trained.pt` is absent, `B10` automatically falls through to train its exact 40-epoch F5 Encoder alongside `B01..B09, B11, B12`.
   - Use subcommand `stage1` to build and cache all 12 spherical spaces (`spheres/layer_B{01..12}_sphere.pt`), or `ec-distill` to resume directly into OT seeding, EC, continuation, and official `test_ds` evaluation.

## 5. Architecture Invariants & Protocol Guarantees

- **Uniform compressed width (`K_l = 2,560`)**: Compresses `50,734` Stage-1 dictionary primitives into `30,720` shared RW primitives across `B01..B12` (`16.7%` narrower than one `3,072`-wide expert, `58.3%` smaller than two experts).
- **Zero Task ID & single shared output bias**: Every input passes through the exact same `student_vision` instance with frozen shared `fc2.bias` $c_l^S = \frac{1}{2}(c_{l,\mathrm{Cars}} + c_{l,\mathrm{MNIST}})$. Teacher task masks are used solely when computing initialization targets.
- **Zero `test_ds` leakage**: All 12-layer capture, F5 Encoder training, probe LS initialization, teacher KD caches, and EC `q = 10` evaluations read strictly from `train_ds`. Official `test_ds` (`8,041` Cars + `10,000` MNIST) is loaded once at the final step after all training completes.
- **Archive integrity**: The standardized-ridge + calibrated-prior surrogate screens `16` offspring per generation so only `2` run real `q = 10` training; surrogate predictions never enter the real Pareto archive.
- **Bit-exact continuation**: Representative solutions selected from the `q = 10` Pareto front inherit their exact `step-10` weights and AdamW optimizer state for `10 -> 1,000` continuation under a deterministic batch stream (`max_diff == 0.0` verified by `selftest`).

## 6. Official Untouched `test_ds` Benchmark (`seed=4042`)

Raw JSON reports and logs are saved under `native_mlp/outputs/native_mlp/reports/stage3_ot_ec_k2560_seed4042_*`.

| Model | Width `K_l` | Cars Top-1 (`8,041`) | vs Teacher | Cars KL | Cars Agree / Cos | MNIST Top-1 (`10,000`) | vs Teacher | MNIST KL | MNIST Agree / Cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `teacher_cars` / `teacher_mnist` | 3,072 (separate) | `80.84%` | `0.00 pt` | — | — | `99.72%` | `0.00 pt` | — | — |
| `base_clip_3072` | 3,072 | `64.66%` | `-16.18 pt` | `0.7167` | `0.6682` / `0.4349` | `51.79%` | `-47.93 pt` | `1.7595` | `0.5179` / `0.0697` |
| `weight_avg_3072` (`0.5 W_C + 0.5 W_M`) | 3,072 | `76.02%` | `-4.81 pt` | `0.3478` | `0.8179` / `0.7559` | `99.25%` | `-0.47 pt` | `0.0356` | `0.9944` / `0.7749` |
| `k3072_hom_fast_0step` (0-step hom. init) | 3,072 | `80.50%` | `-0.34 pt` | `0.0960` | `0.9127` / `0.9028` | `99.30%` | `-0.42 pt` | `0.0198` | `0.9954` / `0.8760` |
| `k2560_seed_s1_0step` (0-step OT seed) | **2,560** | `55.19%` | `-25.64 pt` | `1.3765` | `0.5673` / `0.5378` | `99.05%` | `-0.67 pt` | `0.0551` | `0.9924` / `0.6826` |
| **`final_pareto_single_k2560` (`G1_C09`, 1,000 steps)** | **2,560** | **`79.75%`** | **`-1.08 pt`** | **`0.2897`** | **`0.8540` / `0.8970`** | **`99.48%`** | **`-0.24 pt`** | **`0.0071`** | **`0.9971` / `0.9959`** |
