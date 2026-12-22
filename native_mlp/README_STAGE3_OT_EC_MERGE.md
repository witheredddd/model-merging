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

## 7. 4-Task (`Cars + MNIST + DTD + EuroSAT`) Controlled Ablation & Efficiency Study

The 4-task extension lives in two self-contained modules under `native_mlp/stage3_ot_ec_merge/` (keeping the 2-task pipeline above intact and backward-compatible):

- `prepare_4tasks.py`: builds local OpenAI CLIP zero-shot heads for `dtd` (47 classes) and `eurosat` (10 classes), trains MLP-only vision experts (`all_non_mlp_bit_identical = True`), builds teacher caches, and extends the shared dictionary to **4 tasks (`120,559 / 147,456` active primitives, `val_mse <= 0.005`, `writeback rel_l2_diff < 5e-6`)**.
- `multitask_ablation.py`: runs the complete 4-task Stage 1–6 pipeline with **exact vectorized rank-1 LayerNorm screening/mass computation** (`4.1×` speedup per layer, `max_diff = 4.80e-09` vs reference) and GPU-batched `twin_1nn` diagnostic, comparing `Plain-KD` (`1,000` steps), `OT-KD` (`1,030` steps), `OT-Random-KD` (`1,110` steps), and `OT-EC-KD` (`1,110` steps) under fixed `K_l = 2,560`, zero Task ID, single shared frozen `fc2.bias`, and `batch_per_task = 16` (`total_batch_size = 64`).

### Run Commands

```bash
# Quick invariant selftest (CUDA or CPU; checks rank-1 LN eq., GPU twin 1-NN, 0->10->20 continuation, 4D NSGA-II/surrogate)
python -m native_mlp.stage3_ot_ec_merge.multitask_ablation selftest

# Full 4-task ablation & efficiency curve benchmark (resume reuses cached spheres/layer_B*_sphere.pt)
python -m native_mlp.stage3_ot_ec_merge.multitask_ablation all \
  --resume \
  --output <work-dir>/stage3_4task_k2560_seed4042 \
  --work-dir <work-dir>
```

### Official Untouched `test_ds` Summary (`25,321` images, `seed=4042`)

Raw JSON reports, efficiency curve plot, and run log are included under `native_mlp/outputs/native_mlp/reports/` (`mlp_only_training_dtd_eurosat_report.json`, `stage1_train_cars_mnist_dtd_eurosat.json`, `stage1_4task_all12_report.json`, `stage3_4task_k2560_seed4042_budget_lock.json`, `stage3_4task_ablation_report.json`, `stage3_4task_ablation_efficiency_curves.png`, `stage3_4task_k2560.log`).

| Model (No Task ID, Shared Bias) | Total Steps | Cars (KL) | MNIST (KL) | DTD (KL) | EuroSAT (KL) | 4-Task Mean (Retention) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Separate Full Teachers (`K=3,072 × 4`) | — | `80.84%` | `99.72%` | `79.20%` | `98.89%` | `89.66%` (`100.00%`) |
| `weight_avg_3072` (`K=3,072`) | 0 | `71.05%` (`0.504`) | `96.54%` (`0.383`) | `55.64%` (`1.091`) | `90.70%` (`0.303`) | `78.48%` (`86.67%`) |
| `Plain-KD` (`K=2,560`) | `1,000` | `70.15%` (`0.717`) | `99.18%` (`0.023`) | `76.01%` (`0.444`) | `98.20%` (`0.029`) | `85.89%` (`95.38%`) |
| `OT-KD` / `OT-Random-KD` / `OT-EC-KD` (`S1_Hybrid_Bal`) | `1,030 / 1,110` | `76.99%` (`0.343`) | **`99.28%`** (`0.018`) | `78.51%` (`0.228`) | `98.59%` (`0.009`) | `88.34%` (`98.41%`) |
| `extra: RAND_best_child` (`R07`) | `1,110` | `76.73%` (`0.344`) | `99.25%` (`0.018`) | `78.67%` (`0.231`) | `98.61%` (`0.009`) | `88.32%` (`98.37%`) |
| `extra: EC_pareto_dig_sat` (`G4_C14`) | `1,110` | `77.03%` (`0.342`) | **`99.28%`** (`0.018`) | `78.78%` (`0.226`) | `98.59%` (`0.010`) | `88.42%` (`98.50%`) |
| **`extra: EC_pareto_fine_tex` (`G2_C02`)** | `1,110` | **`77.14%`** (`0.344`) | `99.27%` (`0.018`) | **`78.94%`** (`0.227`) | **`98.63%`** (`0.009`) | **`88.49%`** (**`98.60%`**) |

> On `val_cache` equal-step curves, `OT-KD` already surpasses `Plain-KD@1000` in **mean accuracy at step `150` (`6.7×` fewer steps)**, **all 4 task accuracies at step `300` (`3.3×` fewer steps)**, and **all 4 task KD losses at step `400` (`2.5×` fewer steps)**.

## 8. 8-Task `K = 2,560` Hybrid-OT & `K = 3,072` v1 Sphere-OT (`90,133` Official `test_ds` Images)

All 8-task experiments use the frozen MLP-only CLIP ViT-B/16 experts (`Cars E2 = 88.47%`, `MNIST = 99.72%`, `DTD = 79.20%`, `EuroSAT = 98.89%`, `GTSRB = 99.06%`, `RESISC45 = 96.92%`, `SUN397 = 76.64%`, `SVHN = 97.53%`; 8-teacher mean **`92.05%`**), shared `271,725`-atom dictionary across `B01..B12`, frozen 12-layer F5 spherical encoders, zero Task ID routing, and a single shared frozen `fc2.bias`.

> **Honest attribution note on `Hybrid-OT`**: In the `Hybrid-OT` control (`K = 2,560` and `K = 3,072`), **`97.45%`** of the initial compression (`271,725 → 36,864`) comes from parameter-cosine pre-reduction (`param_ref`) *before* spherical OT. All `Sphere-OT` v1 and v2 experiments use **`0% param_ref`**.

### Zero-Cost Step-vs-1,000 Rank-Consistency Audit (`audit_step400_rank_consistency.py`)
Across all 11 historical 8-task runs (`stage3_8task_step400_rank_audit.json`), `step 10` Spearman rank correlation vs. `step 1,000` is only **`ρ = +0.0909`** (initialization noise), whereas `step 400` rises to **`ρ = +0.4273`** (per-task mean **`+0.5131`**) and `step 500` reaches **`ρ = +0.7091`** (per-task mean **`+0.6977`**). This motivated upgrading the EC real evaluation budget from `10` steps to **`400` steps** in `Sphere-OT-v2`.

## 9. 8-Task `K = 3,072` Repaired Pure `Sphere-OT-v2` + Surrogate-Assisted `400`-Step EC (`0% param_ref`)

Implemented in `native_mlp/stage3_ot_ec_merge/sphere_ot_v2_400step_ec.py` (see also `native_mlp/SCHEME_SPHERE_OT_V2_EC400.md`), eliminating `param_ref` completely with three pure-spherical repairs:
- **Repair A (Layer-local clean `z^{S,0}`)**: measures all `3,072/3,072` medoid slots per layer on clean multi-expert `(H_l, B_l)` states (`B05..B08` `cos(z^{S,0}, z^L_med)` `p10`: `-0.3738..-0.1003 → +0.5879..+0.6462`).
- **Repair B (Capacity-balanced log-domain Sinkhorn OT + sparse `top_m=4` + singleton-safe medoid floor)**: `tau_cap=2.0, eps=0.015, iters=80`, reducing empty slots from `~320` to **`0`** across all 12 layers and max load hubness from `47.04×` to **`14.82×`**.
- **Repair C (Sign-consistent transport read gate + `3072×3072` Trust-Region Joint Cholesky write solve)**: deterministic closed-form parameter init across `25,216` calibration tokens (`eta=0.15, ridge_lambda=1e-3`), lifting **0-step official `test_ds` student accuracy from `41.04%` (`kl=1.904`) to `80.68%` (`kl=0.444`)**.
- **Surrogate-Assisted `400`-Step MOEA/D + GGA + LNS EC**: `20` initial `400`-step seeds + `4` gens × `500` surrogate-screened candidates (`2,000` screened, `12` real `400`-step evals = `32` total). Online `104D → 8D` Ridge surrogate LOO improved across generations (`n=20`: `MAE=0.001789, ρ=0.8947` → **`n=32`: `MAE=0.001444, meanL ρ=0.9131, per-task ρ=0.9136`**). All 6 Pareto reps inherit their own `step-400` checkpoint & AdamW state to `step 1,000`.

### Official Untouched `test_ds` Single-Model Student Comparison (`90,133` images, `seed=4042`)

Each row below is **one single unified native CLIP ViT-B/16 model** (`217 MB` `.pt`, zero Task ID, exact writeback to `fc1`/`fc2`) evaluated across all 8 tasks:

| Single Unified Model (`K_l`) | `param_ref` | Cars | MNIST | DTD | EuroSAT | GTSRB | RESISC45 | SUN397 | SVHN | **8-Task Mean** | **Mean KL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Separate 8 Teachers (`3,072 × 8`) | — | `88.47%` | `99.72%` | `79.20%` | `98.89%` | `99.06%` | `96.92%` | `76.64%` | `97.53%` | `92.05%` | — |
| `base_clip_3072` (0-step) | — | `64.66%` | `51.79%` | `45.00%` | `53.63%` | `43.44%` | `66.35%` | `65.54%` | `51.98%` | `55.30%` | `1.369` |
| `weight_avg_3072` (0-step) | — | `69.80%` | `91.95%` | `49.79%` | `77.07%` | `59.21%` | `76.08%` | `67.00%` | `72.76%` | `70.46%` | `0.835` |
| `K=2,560 Plain-KD` (1,000-step) | `0%` | `72.09%` | `99.26%` | `74.04%` | `97.81%` | `95.43%` | `92.21%` | `68.09%` | `95.19%` | `86.77%` | `0.276` |
| `K=2,560 Hybrid-OT S0_Bal` (1,000-step) | `97.45%` | `80.16%` | `99.25%` | `76.81%` | `98.24%` | `97.51%` | `93.86%` | `69.66%` | `96.11%` | `88.95%` | `0.162` |
| `K=3,072 v1 Sphere-OT S0` (0-step) | `0%` | `37.32%` | `62.73%` | `36.97%` | `26.48%` | `39.87%` | `32.56%` | `52.16%` | `40.22%` | `41.04%` | `1.904` |
| `K=3,072 v1 Sphere-Voronoi` (1,000-step) | `0%` | `78.12%` | `99.22%` | `76.86%` | `97.98%` | `96.83%` | `92.52%` | `69.73%` | `95.51%` | `88.35%` | `0.201` |
| `K=3,072 v1 Sphere-OT S0` (1,000-step) | `0%` | `78.11%` | `99.26%` | `76.06%` | `98.00%` | `96.95%` | `92.49%` | `69.80%` | `95.72%` | `88.30%` | `0.198` |
| `K=3,072 v1 EC G4_C39` (1,000-step) | `0%` | `78.32%` | `99.24%` | `76.49%` | `98.04%` | `96.93%` | `92.54%` | `69.75%` | `95.62%` | `88.37%` | `0.199` |
| `K=3,072 Plain-KD` (1,000-step) | `0%` | `82.45%` | `99.34%` | `77.13%` | `98.28%` | `97.77%` | `94.41%` | `72.74%` | `96.27%` | `89.80%` | `0.101` |
| `K=3,072 Hybrid-OT-KD` (1,000-step) | `97.45%` | `82.89%` | `99.28%` | `77.07%` | `98.30%` | `97.93%` | `94.52%` | **`72.90%`** | `96.54%` | `89.93%` | `0.095` |
| **`K=3,072 v2 Sphere-OT S0` (0-step)** | **`0%`** | `70.03%` | `98.71%` | `55.64%` | `94.52%` | `85.31%` | `79.21%` | `66.52%` | `95.49%` | **`80.68%`** | **`0.444`** |
| **`K=3,072 v2 S14_CarsDTD` (#1 best)** | **`0%`** | **`84.84%`** | `99.45%` | **`78.78%`** | `98.50%` | `98.46%` | `94.59%` | `71.60%` | `96.82%` | **`90.38%`** | **`0.092`** |
| `K=3,072 v2 S21_Dir4` | `0%` | `83.78%` | `99.43%` | `78.40%` | `98.31%` | `98.40%` | **`96.03%`** | `71.43%` | `96.69%` | `90.31%` | `0.095` |
| `K=3,072 v2 S00_Bal` | `0%` | `83.01%` | `99.50%` | `78.03%` | `98.48%` | `98.67%` | `94.94%` | `71.90%` | `96.96%` | `90.19%` | `0.097` |
| `K=3,072 v2 G4_C004` *(EC evolved)* | `0%` | `82.63%` | `99.48%` | `77.82%` | `98.44%` | `98.56%` | `95.75%` | `71.77%` | `96.89%` | `90.17%` | `0.097` |
| `K=3,072 v2 G1_C330` *(EC evolved)* | `0%` | `82.71%` | **`99.53%`** | `77.71%` | `98.48%` | `98.61%` | `94.60%` | `71.78%` | `96.94%` | `90.05%` | `0.102` |
| `K=3,072 v2 S10_SignDigit` | `0%` | `82.23%` | `99.50%` | `77.98%` | **`98.54%`** | **`98.74%`** | `94.46%` | `71.55%` | **`97.08%`** | `90.01%` | `0.105` |

> **Key Honest Findings**:
> 1. All 6 single unified `Sphere-OT-v2 / EC` models (`0% param_ref`) **outperform `Plain-KD_3072` (`89.80%`), `Hybrid-OT-KD_3072` (`89.93%`), and v1 `Sphere-OT` (`88.30%`)** on official `test_ds`.
> 2. Recommended **single final merged model**: **`S14_CarsDTD_3072_v2_step1000.pt`** (`90.38%` mean, `kl=0.092`, **`98.18%` of 8-teacher mean**).
> 3. **Trade-off & EC limitation**: EC improved `5/9` MOEA/D directions at `step 400` and discovered the peak `MNIST` model (`G1_C330 = 99.53%`), while the best scalar 8-task means on `test_ds` came from the preference-OT seeds (`S14_CarsDTD = 90.38%`, `S21_Dir4 = 90.31%`). All `v2` models traded `~1.0–1.3 pt` on `SUN397` (`71.43%–71.90%` vs `Hybrid-OT 72.90%`) for large gains on `Cars`, `DTD`, `GTSRB`, `RESISC45`, and `SVHN`.

### Artifacts & Plots (`native_mlp/outputs/native_mlp/reports/`)
- `stage3_8task_k3072_sphere_ot_v2_ec400_report.json` & `stage3_8task_k3072_sphere_ot_v2_verify_init_report.json`
- `stage3_8task_k3072_v2_ec400_pareto_front.png` & `stage3_8task_k3072_v2_ec400_efficiency_curves.png`
- `stage3_8task_k3072_pareto_front.png` & `stage3_8task_k2560_pareto_front.png` (refreshed de-overlapped 4-panel plots)
- `stage3_8task_step400_rank_audit.json` & `stage3_8task_k3072_v2_ec400.log`


