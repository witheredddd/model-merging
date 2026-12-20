# Stage 2 Functional (`native_mlp/stage2_functional`) — F1 Pilot, A/B/C Isolation & C2/B2 Audits

This directory contains:
1. The **7 unmodified reference files** from `F1_spherical_function_learning.zip` (SHA-256 identical to the original archive): `__init__.py`, `__main__.py`, `core.py`, `data.py`, `selftest.py`, `synthetic_demo.py`, `train.py`.
2. **`isolate_abc.py`**: Three-stage causal isolation (`A / B / C`) on 32 random real CLIP ViT-B/16 B10 primitives (`8 shared + 12 Cars-private + 12 MNIST-private`) plus `16` held-out diagnostic primitives (`UNSEEN16`, marked `dev_diagnostic_set`), comparing verbatim F1 `FunctionEncoder` (`C1`) against `DeltaGatedFunctionEncoder` (`C2`, bias-free multiplicative $\Delta$-gating preventing silent-token background leak).
3. **`audit_c2_subspace_and_neighbors.py`**: Exact seed-42 reproduction plus three supplementary audits:
   - **Audit 1**: Frozen-Decoder 8-restart free-$z$ optimization on `Seen-32` (positive control) and `UNSEEN16` (`dev_diagnostic_set`), optimizing strictly on `val_ctx` and evaluating on disjoint `val_qry`.
   - **Audit 2**: Exact FP64 SVD & subspace projection residual audit of `NativeObserver` output heads (`W_w, W_r ∈ R^{768×256}`), empirical `S^63` output span, and `teacher32_span` across all `5,504` Stage-1 B10 dictionary atoms.
   - **Audit 3**: Untrained Step-0 `C2` vs trained `C2_frozen` / `C2_joint` (and `B2_free_z` on `Seen-32`) exhaustive same-pool native donor substitution and pairwise functional/gate geometry correlation audit.

Existing `native_mlp/stage2_vmf_distill/` and Stage-1 checkpoints were **not** modified.

## Commands (run on GPU from repo root)

```bash
# 1. Self-test & official F1 pilot (zero bytes changed in F1 core)
python -u -m native_mlp.stage2_functional selftest
python -u -m native_mlp.stage2_functional train \
  --work-dir /root/autodl-tmp/native_mlp/outputs/native_mlp \
  --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/pilot_seed42 \
  --device cuda --capture-batch 1

# 2. A/B/C isolation
python -u -m native_mlp.stage2_functional.isolate_abc \
  --work-dir /root/autodl-tmp/native_mlp/outputs/native_mlp \
  --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/isolate_abc_seed42 \
  --device cuda

# 3. Supplementary audits (Free-z on frozen Decoder, FP64 SVD subspace, Untrained vs Trained neighbors)
python -u -m native_mlp.stage2_functional.audit_c2_subspace_and_neighbors \
  --work-dir /root/autodl-tmp/native_mlp/outputs/native_mlp \
  --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/c2_subspace_and_neighbors_seed42 \
  --device cuda
```

> Note on `--capture-batch 1`: On `NVIDIA vGPU-32GB` (`torch 2.5.1+cu124`, `sdpa`, FP32, TF32 disabled), batch-16 vs batch-4 tiling introduces `~0.0016–0.0044` drift in `h`/`b`. Using `--capture-batch 1` makes the physical zero-write ViT forward oracle exact (`input_max_abs_error = 0.0`, `delta_max_abs_error = 5.72e-6..7.63e-6`, `active_max_relative_squared_error = 1.65e-9..1.31e-7`).

## Key Verified Results

All raw JSON reports and logs are saved in `native_mlp/outputs/native_mlp/reports/`.

### 1. Official F1 Pilot (`stage2_f1_pilot_seed42_report.json`)
- Physical zero-write ViT oracle: 4/4 passed (`input=0.0`, `delta<=7.63e-6`, `rel_sq<=1.31e-7`); `native_oracle`: `rel=1.08e-11, cos=1.0`.
- `best_epoch=25`, `test.seen rel=1.0188 (cos=0.0306, opt_scale_rel=0.9982, z_med=0.9484)`, `test.unseen rel=1.0566 (cos=0.0060, opt_scale_rel=0.9998, z_med=0.9844)` — narrow-cone collapse, worse than zero-change baseline `1.0`.

### 2. A / B / C Isolation (`stage2_f1_isolate_abc_seed42_report.json`)
On the same 32 real B10 atoms (different training budgets/inits, not an equal-budget ranking):
- `A1_f1_lr80@80`: `VAL_IMG rel=1.3907, cos=0.0638` (Step-1 `TR rel=10434.06`).
- `A2_direct_rw@800`: `TR rel=0.8712`, `VAL_IMG rel=1.6476, cos=0.2533`.
- `B1_f1_default@800`: `VAL_IMG rel=0.3323, cos=0.8164, opt=0.2800, z_med=-0.001, w_cos=0.9985, r_cos=0.7643`.
- `B2_calibrated@800`: `VAL_IMG rel=0.3201, cos=0.7931, opt=0.2878, z_med=0.001, w_cos=0.9999, r_cos=0.7386`.
- `C1_frozen@600`: `VAL_IMG rel=0.3263, cos=0.7871, cosB=0.920` | `UNSEEN16 rel=7.8490, cos=-0.0003`.
- `C1_joint@20`: `z_med=1.000, VAL_IMG rel=1.1625` (reproduces pilot narrow-cone lock); `@600`: `VAL_IMG rel=0.4522, cos=0.7248, z_med=0.121` | `UNSEEN16 rel=3.9815, cos=-0.0031`.
- `C2_frozen@20`: `VAL_IMG rel=0.3767, cos=0.7632, cosB=0.850`; `@600`: `VAL_IMG rel=0.3173, cos=0.7935, cosB=0.955` | `UNSEEN16 rel=8.1350, cos=0.0442`.
- `C2_joint@600`: `VAL_IMG rel=0.3631, cos=0.7782, z_med=0.053, w_cos=0.9998` | `UNSEEN16 rel=8.3014, cos=0.0362`.

### 3. Supplementary Audits (`stage2_f1_c2_subspace_and_neighbors_seed42_report.json`)
Bit-exact reproduction of `B2_calibrated` (`0.3201`), `C2_frozen` (`0.3173`), and `C2_joint` (`0.3631`).

- **Audit 1 — Frozen-Decoder 8-Restart Free-$z$ (opt on `val_ctx`, eval on `val_qry`)**:
  - `B2_dec -> Seen32`: `ctx_rel=0.2569`, `QRY rel=0.3402 (cos=0.7786, w_cos=0.9917, r_cos=0.7312, cosB=0.7445)`.
  - `B2_dec -> Unseen16 (dev)`: `ctx_rel=1.0807 (cos=0.0674)`, `QRY rel=1.2740 (cos=0.0553, opt=0.9937, w_cos=0.1250, r_cos=0.0661)`.
  - `C2jt_dec -> Seen32`: `ctx_rel=0.2843`, `QRY rel=0.3955 (cos=0.7665, w_cos=0.9936, r_cos=0.6813)`.
  - `C2jt_dec -> Unseen16 (dev)`: `ctx_rel=1.0742 (cos=0.0747)`, `QRY rel=1.1397 (cos=0.0627, opt=0.9927, w_cos=0.1512, r_cos=0.0788)`.
- **Audit 2 — Exact FP64 SVD & Subspace Audit (5,504 B10 atoms)**:
  - **Correction**: `matrix_rank(W_w) = 256` (full rank 256, NOT algebraically restricted to 32D as previously misstated).
  - **Spectral concentration after training on 32 atoms**:
    - `untrained_step0 w`: `pr_eff_rank=191.9`, `cum_energy@32=0.258`, `pr_emp_c=68.2`, `top32_svd` proj `seen/unseen/rest = 0.042 / 0.040 / 0.042`.
    - `B2_calibrated w`: `pr_eff_rank=31.3`, `cum_energy@32=0.951`, `pr_emp_c=22.1`, `top32_svd_vs_teacher32_mean_sq_cos=0.9974`, `col256` proj `1.000 / 0.333 / 0.341`, `top32_svd` proj `0.997 / 0.046 / 0.050`.
    - `C2_joint w`: `pr_eff_rank=31.7`, `cum_energy@32=0.953`, `pr_emp_c=19.3`, `top32_svd_vs_teacher32_mean_sq_cos=0.9970`, `col256` proj `1.000 / 0.338 / 0.342`, `top32_svd` proj `0.997 / 0.046 / 0.051`.
- **Audit 3 — Untrained Step-0 vs Trained `C2` / `B2` Neighbor & Donor Substitution**:
  - `all_supported (n=96)` pairwise Spearman vs untrained Step-0:
    - `C2_untrained_step0`: `d_cos=+0.169, w_cos=+0.175, gate=+0.000, nn1 d_cos=0.004`.
    - `C2_frozen_ep600`: `d_cos=+0.343, w_cos=+0.329, gate=-0.048, nn1 d_cos=0.013`.
    - `C2_joint_ep600`: `d_cos=+0.276, w_cos=+0.271, gate=-0.126, nn1 d_cos=0.010`.
  - `seen_32 (n=32)`: `B2_free_z` shows near-zero geometry (`d_cos=+0.040, w_cos=+0.004, nn1 d_cos=0.001`), whereas `C2_joint_ep600` achieves `d_cos=+0.259, w_cos=+0.227` and `same_membership nn_rel=9.02` (pool mean `39.08`, untrained `95.71`).
  - Donor substitution quality on random B10 pools remains weak overall (`pool_best_rel=1.18..1.71 > 1.0`, `nn_true_cos ~ 0.01`), and `UNSEEN16` has been used as a development diagnostic set (`dev_diagnostic_set`) rather than a blind final test set.

## Scientific Boundaries
- `C2` demonstrates stable primitive discrimination, seen-primitive functional prediction (`VAL_IMG rel ≈ 0.317, cos ≈ 0.794`), and improved write/delta pairwise Spearman correlation over untrained initialization across 96 atoms (`+0.169 → +0.343`), **not** verified unseen-primitive prediction (`cos ≈ 0.04`) or verified functional donor substitutability (`pool_best_rel > 1.0`).
- If exploring a direct conditional functional decoder (Experiment D), feed **only** $(H_q, z_k)$ into the trainable decoder ($\widehat{E}_k(x_q) = G_\psi(H_q, z_k)$) and keep $B_{k,q}^-$ strictly outside inside the frozen exact LayerNorm observation interface.
