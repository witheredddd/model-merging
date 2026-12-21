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

## F2 Mainline Update: `direct_functional.py` (`seed=1042`, 1,280 B10 Primitives) & FP64 SVD Fix

- **FP64 SVD bug fixed** in `audit_c2_subspace_and_neighbors.py` (`L418-L429`): both `net` and final linear heads now execute in `float64` before SVD (`fp64_native_observer_centered_rank = 256` verified in `direct_functional.py selftest`). Note: prior JSON `empirical_output_rank = 768` in `stage2_f1_c2_subspace_and_neighbors_seed42_report.json` came from the old FP32→FP64 cast and should **not** be used.
- **Added `direct_functional.py`**:
  - Clean `DirectFunctionEncoder` (removed `log_rms` stats, removed `orthogonal skip_proj + zero-init`, restored `consistency=0.05`, zero `BatchNorm`, zero RW/ID/Task inputs).
  - Decoupled full-rank `768D` `ConditionalEffectPredictor` $\widehat{E}_k(x_q) = G_\psi(H_q, z_k)$ (never reads $B^-_{k,q}$), followed externally by frozen exact `ln_effect`.
  - Fresh `seed=1042`, `1,280` real B10 primitives (`train=960 / val=160 / blind unseen=160`), `120` equal-visit epochs.
  - Raw text artifacts saved in `native_mlp/outputs/native_mlp/reports/stage2_f2_direct_seed1042_{report.json,history.jsonl,oracle.json,splits.json,per_atom_evaluation.json}` and `stage2_f2_direct_seed1042.log`.
  - Full checkpoints (`best.pt`, `untrained_step0_encoder.pt`), coordinates (`.pt`), and `[N,N]` matrices (`.npz`) are persisted on the remote GPU run directory (git-ignored).
- **Summary of `direct_f2_seed1042`** (`best_epoch=55`, `best_val_score_rel=1.0885`):
  - `test.seen (96)`: `rel=0.9962`, `cos=0.2514`, `swapped_rel=2.8767`, `z_med=0.5029` (note: `val_seen` continued improving to `0.8054, cos=0.4353, z_med=0.292` at `ep 120`).
  - `test.unseen (160)`: `rel=1.1335`, `cos=0.0744`, `swapped_rel=1.6699`, `z_med=0.5619` (unseen `rel` still `> 1.0`).
  - Neighborhood Spearman (`trained` vs `untrained_step0`):
    - `seen.all_pairs (4,560)`: `gate: +0.0301→+0.3296`, `r_cos: +0.0157→+0.2499`, `cp_delta: +0.0850→+0.1359`, `win_prob vs random: 0.5440→0.7147`.
    - `seen.cross_private (1,024)`: `gate: +0.0861→+0.2747`, `r_cos: +0.0184→+0.1912`, `cp_delta: +0.0394→+0.1360`, `win_prob vs random: 0.4199→0.7412`.
    - `unseen.all_pairs (12,720)`: `gate: -0.0238→+0.0344`, `r_cos: +0.0221→+0.1484`, `cp_delta: +0.1035→+0.1096`, `win_prob vs random: 0.6167→0.6437`.
    - `unseen.cross_private (4,096)`: `gate: -0.0241→+0.0279`, `r_cos: +0.0044→+0.1079`, `cp_delta: +0.0873→+0.1101`, `win_prob vs random: 0.6328→0.6504`.
  - **Known invalid subsection in this run**: `_distill_pair_batch` used unscaled `lr=1e-2` without a duplicate-pair positive control, collapsing all schemes (including `oracle_common_delta_ref` and `native_w_cos_ref`) to `pool_total_rel_err ≈ 0.996–1.044`. Do **not** draw conclusions from `joint_rw_distillation_on_blind_unseen` in `stage2_f2_direct_seed1042_report.json` until re-run with calibrated optimization and a positive control.

## F3 Mainline Update: Encoder-Only `direct_functional.py` (`seed=2042`, 2,048 B10 Primitives)

- **Architecture**: Deleted all Decoders (`encoder_params=2,799,744`, `decoder_params=0`). `DirectFunctionEncoder` uses change-driven Attention with delayed compression from uncompressed `768D` `Delta_k` and strictly bias-free RMSNorm/Set Attention (`Delta==0 => z==0` permanently).
- **Teacher relation**: Exact vectorized rank-1 LayerNorm bidirectional controlled-replacement distance $D_{\mathrm{func}}$ (`evidenced_frac=0.9996`, `retest_spearman_dfunc=+0.9696` across disjoint physical images), trained with `margin=0.05` triplet ranking loss + `consistency=0.05`.
- **Commands**:
  ```bash
  python -u -m native_mlp.stage2_functional.direct_functional selftest
  python -u -m native_mlp.stage2_functional.direct_functional train \
    --work-dir /root/autodl-tmp/native_mlp/outputs/native_mlp \
    --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/encoder_only_seed2042 \
    --device cuda --seed 2042
  # After fixing _bipartite_match(..., valid_ab=v_cm) typo at L1002:
  python -u -m native_mlp.stage2_functional.direct_functional finalize \
    --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/encoder_only_seed2042 \
    --device cuda
  ```
- **Artifacts** (in `native_mlp/outputs/native_mlp/reports/`): `stage2_f3_encoder_only_seed2042_{config.json,report.json,teacher_relation_precheck.json,oracle.json,history.jsonl,per_atom_evaluation.json,splits.json,neighbor_matrices_test_seen.npz,neighbor_matrices_test_unseen.npz}`, `stage2_f3_encoder_only_seed2042.log`, and `stage2_f3_encoder_only_seed2042_finalize.log`. (Large `.pt` checkpoints remain on the remote run directory, git-ignored.)
- **Summary of `encoder_only_seed2042`** (`best_epoch=50`, `best_val_score_rel_loss=0.50179`, `train=1536 / val=256 / unseen=256`, `train_elapsed_s=751.8`, `finalize_elapsed_s=207.97`):
  - **Checks**: `selftest PASS` (`zero_delta_max_z=0.0`, FP64 rank-1 identity `8.88e-16`), 4/4 physical ablation oracle (`input=0.0`, `rel_sq<=1.07e-7`), 3/3 distillation positive controls (`pool_rel=0.0, cos=1.0`).
  - **Blind `test.seen` (96, 64-atom subsample `n_triplets=318`)**: `trained` `rel_loss=0.40804, acc=0.9528, ctx_cos=0.9770, all_pairs sp=+0.1018 win_p=0.6210, cross_priv sp=+0.0796 win_p=0.4941` vs `step0` `rel_loss=0.68647, acc=0.5660, ctx_cos=0.8736, all_pairs sp=+0.1296 win_p=0.6320, cross_priv sp=+0.1640 win_p=0.5566`.
  - **Blind `test.unseen` (256, 64-atom subsample `n_triplets=69`)**: `trained` `rel_loss=0.69300, acc=0.5217, ctx_cos=0.8717, all_pairs sp=+0.0915 win_p=0.5438, cross_priv sp=+0.0963 win_p=0.5159` vs `step0` `rel_loss=0.69032, acc=0.5217, ctx_cos=0.8432, all_pairs sp=+0.1212 win_p=0.6055, cross_priv sp=+0.1103 win_p=0.6091`.
  - **Masked-teacher fixed-denominator `48->24` micro-distillation (blind `test.unseen`)**:
    - `intra_cars_48to24`: `trained_z=0.4495 (cos=0.6176)` | `untrained_z0=1.2791 (cos=0.4586)` | `random=0.6717 (cos=0.5380)` | `oracle_dfunc_ref=0.4673 (cos=0.5945)`.
    - `intra_mnist_48to24`: `trained_z=0.5325 (cos=0.5460)` | `untrained_z0=0.5791 (cos=0.5117)` | `random=0.7445 (cos=0.4843)` | `oracle_dfunc_ref=0.4084 (cos=0.5886)`.
    - `cross_private_48to24`: `trained_z=0.7072 (cos=0.3622)` | `untrained_z0=0.6206 (cos=0.4755)` | `random=0.8117 (cos=0.3449)` | `oracle_dfunc_ref=0.8945 (cos=0.3433)`.
- **Verified read-only audit caveats (no retraining)**:
  1. `compute_bidirectional_dfunc` conditions on `(da_norm_sq >= active_sq) & (db_sq >= active_sq)` (`L323, L411`), dropping states where anchor fires and candidate stays silent.
  2. `margin=0.05` targets only extreme tails (`90%` of `D_func` lies in `[0.987, 1.013]`); on full `256×256` `test.unseen`, `step0` achieves higher triplet accuracy than `trained` (`0.7729` vs `0.7075` at `0.05`, `0.5808` vs `0.5652` at `0.01`).
  3. `_eval_relation_metrics` subsamples `n > 64 -> 64` (`L636–638`), evaluating only `69 / 13,873` triplets on `test.unseen`.
  4. Distillation uses `w_init = 0.5*(w_a + w_b)`, `lr=1e-3` (while positive controls used `lr=1e-2`), `32` random images, and one fixed 48-atom slice (`top-3` teachers hold `31.3%` of `intra_cars` eval energy; `cross_private` `ic[:24] x im[:24]` has `min D_func = 0.9676` and excludes all 4 unseen homologous twins `D_func = 0.0034..0.0131`, which both `trained` and `step0` rank `#1/104`).

## F4 Repair & Diagnostic Audit (`direct_functional_f4.py`, `audit_f3_matrices.py`, `seed=3042`)

- **Added `audit_f3_matrices.py`** and **`direct_functional_f4.py`** (continuous similarity MSE repair with `np.int64` JSON serialization fix via `_json_default`). Existing F1/F2/F3 source files were left untouched.
- **Artifacts** (in `native_mlp/outputs/native_mlp/reports/`):
  - `stage2_f3_encoder_only_seed2042_matrix_audit.json` (quantifies F3 low-rank collapse: `participation_rank: 27.87 -> 5.54`, `top6_energy: 35.18% -> 99.99%`, `33/37` false cross-private neighbors with `cos>0.9 & D_func>0.95`).
  - `stage2_f4_audit_f3_seed2042.{log}` / `_{oracle,report}.json` (`48->32` mixed distillation audit of F3).
  - `stage2_f4_continuous_seed3042.{log}` / `_{config.json,history.jsonl,oracle.json,per_atom_evaluation.json,report.json,splits.json,step0_validation.json,teacher_relation_precheck.json,matrix_audit.json,neighbor_matrices_test_seen.npz,neighbor_matrices_test_unseen.npz}` (continuous MSE at `lr=3e-4` spiked at Ep 1 and early-stopped back to Ep 0; motivated F5's scale-invariant relation alignment loss).

## F5 Mainline Update: Functional Relation Alignment + Marginal-Cost Native RW Fusion (`direct_functional_f5.py`, `seed=4042`)

- **Key changes vs F3/F4**:
  - Kept the exact `2,799,744`-parameter `DirectFunctionEncoder` (`decoder_params=0`, `Delta==0 => z==0`, no Gaussian/vMF, no orthogonality/uniformity penalty).
  - Replaced triplet margin / absolute MSE with **Functional Relation Alignment Loss** over all evidenced pairs in each batch subgraph (`batch_anchors=24`, `lr=3e-5`, 40 epochs, no early stopping, separate `untrained_step0_encoder.pt` and `best_trained.pt`).
  - Added exact **candidate-proposed marginal-cost fusion** ($\Delta C_{ij} = C_{ij} - C_i - C_j$) solved by capacity-constrained HiGHS MILP under strictly equal candidate edge budgets (`B=120` on `48->32`, `B=480` on `192->128`), with minimal-matching feasibility seeding + symmetric degree-capped expansion (fixing hub-star edge monopolization on near-zero-energy teachers) and per-group gradient norm clipping (`chunk_size_invariance_param_diff=5.96e-8`).
- **Commands**:
  ```bash
  python -u -m native_mlp.stage2_functional.direct_functional_f5 selftest
  python -u -m native_mlp.stage2_functional.direct_functional_f5 train \
    --work-dir /root/autodl-tmp/native_mlp/outputs/native_mlp \
    --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/f5_rel_align_seed4042 \
    --device cuda --seed 4042
  python -u -m native_mlp.stage2_functional.direct_functional_f5 fusion-only \
    --output /root/autodl-tmp/native_mlp/outputs/native_mlp/functional_f1/f5_rel_align_seed4042 \
    --device cuda
  python native_mlp/stage2_functional/audit_f3_matrices.py \
    native_mlp/outputs/native_mlp/reports/stage2_f5_rel_align_seed4042_neighbor_matrices_test_seen.npz \
    native_mlp/outputs/native_mlp/reports/stage2_f5_rel_align_seed4042_neighbor_matrices_test_unseen.npz \
    --output /tmp/f5_matrix_audit.json
  ```
- **Artifacts** (in `native_mlp/outputs/native_mlp/reports/`): `stage2_f5_rel_align_seed4042.{log}`, `stage2_f5_rel_align_seed4042_fusion_only.log`, and `stage2_f5_rel_align_seed4042_{config.json,history.jsonl,oracle.json,per_atom_evaluation.json,report.json,splits.json,step0_validation.json,teacher_relation_precheck.json,matrix_audit.json,neighbor_matrices_test_seen.npz,neighbor_matrices_test_unseen.npz}`. (Large `.pt` checkpoints are git-ignored.)
- **Verified Summary (`f5_rel_align_seed4042`, `best_trained_epoch=40`)**:
  - **Checks**: `selftest PASS` (`hub_star_trap_feasibility=PASS`, `chunk_size_invariance_param_diff=5.96e-8`, `fast_rank1_opt_loss_diff=2.40e-8`, 5/5 distillation positive controls), `train retest_spearman=+0.9782`, CLIP ViT-B/16 tail parity (`Cars 5.72e-6`, `MNIST 3.81e-6`).
  - **Q1 — Unseen functional relation & geometry (`val_unseen` / blind `test.unseen`, `N=256`)**:
    - `val_unseen relation_loss`: `0.4868 -> 0.3594` (`beat_step0=True`).
    - Blind `test.unseen` (`trained` vs `step0`): `relation_loss 0.6338 -> 0.5133`, `align_omega +0.3662 -> +0.4867`, `align_uniform +0.1205 -> +0.1872`, `all_pairs Spearman +0.1363 -> +0.2200`, `cross_private Spearman +0.1423 -> +0.2449`, `triplet_acc 0.7696 -> 0.8499` (`n=11,862`), `participation_rank 27.44 -> 49.78` (`top6_energy 35.80% -> 19.58%`), `pair_calibration_mse 0.03228 -> 0.01581`, false cross-private neighbors (`cos>0.9 & D_func>0.95`): `0 / 2` (2 true homologous pairs matched, 0 false positives), full `104x104` bipartite `mean_dfunc 0.97817 -> 0.96606` (ref `0.95183`).
    - Caveat: `D_func` remains tightly concentrated near `1.0` (`5%-95%` quantiles `[0.9876, 1.0122]`, only 3 cross-private pairs `<0.9`, `min=0.00286`).
  - **Q2 — Equal-budget marginal-cost fusion (`2x 48->32 B=120` + `macro 192->128 B=480`)**:
    - Marginal-cost MILP dominates non-marginal `rank1`: 3-pool mean `macro` drops from `0.2218` (`naive_rank1_no_marginal`) to `0.1514` (`rank1_only`).
    - Across the 3 pools (`mean_macro / mean_dCsum`): `rank1_plus_step0_z 0.1406 / 0.0625`, `rank1_plus_trained_z 0.1425 / 0.0603` (lowest `val_qry` `dCsum`), `trained_z_only 0.1430 / 0.0631` (best `macro_192to128` at `0.1273 / 0.0499`), `rank1_plus_random 0.1440 / 0.0654`, `step0_z_only 0.1444 / 0.0670`, `rank1_only 0.1514 / 0.0713`.
    - Honest finding: `trained_z` clearly beats `rank1_only` and achieves the lowest `dCsum`, but its blind `test_qry` margin over `step0_z`/`random` diversification is small (`~0.002`) and pool-dependent.
  - **Q3 — Per-task retention & CLIP ViT-B/16 Top-1**:
    - `rank1_plus_trained_z` 3-pool mean functional retention (`1 - joint_rel_err`): `Cars 83.63%`, `MNIST 87.88%` (`macro_192to128`: `trained_z_only` reaches `Cars 86.65%`, `MNIST 87.90%`).
    - Zero Top-1 drop across all marginal-cost arms on 64 `test_qry` images/task (`Cars 0.8281-0.8438` vs teacher `0.8281`, `MNIST 1.0000` vs teacher `1.0000`); note that even `zeroed_pool_baseline` preserves Top-1 on these small B10 slices (`0.9%-3.5%` of 5,504 atoms), so `joint_rel_err` and `kl_to_teacher` (`Cars 0.01087 -> 0.00079`, `13.8x` lower) carry the discriminative signal.
