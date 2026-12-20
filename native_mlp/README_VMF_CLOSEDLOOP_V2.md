# Stage 2 v2 — Closed-Loop Deterministic Spherical Functional Space (`native_mlp/stage2_vmf_distill`)

This update records the **10-Contract mathematical alignment fixes** (`C1–C10`), the **true native-expert-state ablation environment**, and the **Stage-2 v2 closed-loop deterministic spherical functional space** (`G1–G4` verification on frozen Stage-1 `Cars B10 + MNIST B10`, `layer_idx = 9`).

## Key Fixes & Architecture Upgrades
- **Exact shared LayerNorm intervention interface (`probe_cache.py`)**: All Teacher, Student, and Distillation paths call `apply_ln11_intervention(B, effect, ln11_weight, ln11_bias, ln11_eps)` directly. Removed legacy `U0` inversion, `ln11_weight.clamp_min(1e-6)`, and post-LN amplitude fudge multipliers (`C1/C2 max_abs_err = 0.0`).
- **True native-expert computational states (`B10NativeAblationCache`)**:
  $$B_{e,-k}(x) = B_e(x) - f_k(H_e(x)), \qquad \Delta_{e,k}(x) = \operatorname{LN}_{\mathrm{shared}}(B_e(x)) - \operatorname{LN}_{\mathrm{shared}}(B_{e,-k}(x))$$
  Selected **`2,688`** B10 atoms (`2,016` train / `336` val / `336` unseen) with zero `H_test` leakage (`selection_uses_test_set = false`), including all **`640` bilingual shared atoms** (`480 / 80 / 80`) active in both Cars and MNIST native expert states at `||Delta||_F >= 0.15`.
- **100% primitive-independent deterministic encoder (`models.py`)**: `DeterministicFunctionalEncoder` removes all `BatchNorm1d` modules (`C3 max_abs_diff = 7.45e-8`), aligns all `197` tokens via peak-magnitude token anchoring to preserve signed QuickGELU two-lobe profiles, uses 4-head learned token gating + zero-initialized residual `set_head[-1]` (eliminating Step-0 narrow-cone collapse: `pw_z = 0.0200`), and passes zero raw RW parameters / Task ID / Layer ID / Primitive ID.
- **Step-0 calibrated `FunctionalPredictor` & telemetry**: Calibrated initial biases (`||r_hat|| = 0.3633`, `b_hat = -0.4000`, `||w_hat|| = 0.1269`) reduce Step-1 `qset_rel` from `76,642` to `24.49`, with explicit logging of true/predicted gates, RW norms, functional delta norms, `pw_z`, and per-module gradient norms.
- **Two-term closed-loop objective + masked co-active geometry (`closed_loop_v2.py`)**:
  - `Arm 0 (pred_only)`: `qset_dir_energy`, `lambda_geo = 0.0, lambda_same = 0.0, lambda_bi = 0.0`.
  - `Arm A (qset_rel + L_geo)`: exact query-set relative-L2 prediction loss + co-active pairwise functional similarity `L_geo` (`lambda_geo = 2.0, lambda_same = 0.2, lambda_bi = 0.5`).
  - `Arm B (dir_energy + L_geo)`: scale-stabilized exact-`LN11` directional cosine + log-energy prediction loss + co-active `L_geo` (`lambda_geo = 2.0, lambda_same = 0.2, lambda_bi = 0.5`).
  - Note: Pairs without common genuinely active probe observations are strictly excluded from `L_geo` to preserve time-multiplexed mergeability.
- **Distillation stability fix (`contract_tests.py`, `closed_loop_v2.py`)**: Closed-form ridge least-squares write init + parameter-grouped `AdamW` (`lr_r=1.5e-4, lr_b=5e-4, lr_w=1.5e-3`) + strict best-loss checkpointing (`C6 dup_exact = 4.45e-12`, `dup_2to1 = 2.93e-3`).
- **vMF / SSW accuracy note (`vmf.py`)**: `exact_ssw_distance_matrix_symmetric` removes the deprecated `1/sqrt(kappa)` Gaussian proxy and computes the exact circular 1D $W_1$ distance over finite drawn samples and random projections (not a closed-form continuous vMF Wasserstein distance). Early vMF sampling is paused during Stage-2 v2 (`ec_status = "not_run"`).

## CLI
```bash
cd /root/autodl-tmp
/root/miniconda3/bin/python -u -m native_mlp.stage2_vmf_distill selftest
/root/miniconda3/bin/python -u -m native_mlp.stage2_vmf_distill verify-contracts --seed 42
/root/miniconda3/bin/python -u -m native_mlp.stage2_vmf_distill run-v2-closedloop --total-steps 2000 --run-tag v2_closedloop
```

## Summary of Results (`Test-512` Native Expert States, `734.2s`, `peak_vram = 5026.9 MiB`)

### G1 / G2 — Functional Prediction & Unseen Generalization (**PASS**)
| Method | G1 Seen `qset cos_F` | G1 Swap Acc | G2 Unseen `qset cos_F` | G2 Swap Acc | G2 Shared `cos(z_C, z_M)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `64D Raw-RW PCA` | `0.0304` | — | `0.0259` | — | — |
| `64D Func-PCA` (linear ceiling) | `0.0750` | — | `0.0571` | — | — |
| `Free-z-32` (`K=32` memorization) | `0.4097` | — | — | — | — |
| `Free-z-Full` (`K=2016`) | `0.0372` | — | — | — | — |
| `Arm 0` (`pred_only, λ=0`) | `0.0121` | `68.8%` | `0.0064` | `55.5%` | `0.6993` |
| `Arm A` (`qset_rel + L_geo`) | **`0.1138`** | **`96.1%`** | **`0.0887`** (`1.55×`) | **`100.0%`** | **`0.8971`** |
| `Arm B` (`dir_energy + L_geo`) | **`0.1368`** | **`97.7%`** | **`0.0967`** (`1.69×`) | **`99.2%`** | **`0.8780`** |

Cross-expert transfer on `80` unseen shared atoms (zero Task ID): `Cars ctx -> MNIST qry` reaches `cos_F = 0.0877 / 0.0933` (vs random `z`: `-0.0003`); `MNIST ctx -> Cars qry` is `0.0070 / 0.0066` due to low-entropy MNIST inputs under-constraining natural-image triggers.

### G3 — Spatial Validity on Disjoint Co-Active `Test-512` Pairs (**PASS**)
| Method (`32,640` Seen / `39,896` Unseen pairs) | Seen `Spearman ρ` | Unseen `Spearman ρ` | Unseen `NN1 s_ij` (rand `0.00008`) |
| --- | ---: | ---: | ---: |
| `Free-z-32` / `Free-z-Full` | `0.0150` / `-0.0018` | — | — |
| `Arm 0` (`λ=0`) | `0.0057` | `-0.0089` | `0.00046` |
| `64D Raw-RW PCA` | `0.2613` | `0.1591` | `0.00727` |
| `Arm A` (`qset_rel + L_geo`) | **`0.3771`** | **`0.2525`** | **`0.00758`** (`95×`) |
| `Arm B` (`dir_energy + L_geo`) | **`0.4014`** | **`0.2662`** | **`0.00858`** (`107×`) |

### G4 — Expert-Masked `4 -> 2` Native RW Distillation (**Solver Fixed; Intra-Expert Advantage Not Yet Passed**)
- `C6` sanity passed: `dup_exact_2w = 4.45e-12`, `dup_2to1_1w = 2.93e-3`.
- Across `32` intra-expert `4 -> 2` groups on `Test-512` active relative L2 error:
  - `unopt_top2_trunc = 0.2287` (`cos = 0.8577`), `arm0_pred_only_nn = 0.3144` (`cos = 0.7457`, `p = 0.00036` worse), `armB_dir_energy_geo_nn = 0.2215` (`cos = 0.8638`), `matched_random = 0.1756` (`cos = 0.8556`), `armA_qset_rel_geo_nn = 0.1745` (`cos = 0.8786`, `p = 0.978`), `signed_raw_rw_nn = 0.1730` (`cos = 0.8773`, `p = 0.978`).
  - Diagnosis: within a single expert B10 MLP, even brute-force `Oracle Best-NN` among 336 atoms has mean true `s_ij` of only `0.026–0.033` (near-orthogonal primitives), and each method forms its own 4-atom teacher denominator. True merging redundancy evaluation should target cross-expert fusion (`Cars <-> MNIST`) and fixed-pool partitioning.

## Artifacts
- Contract verification: `outputs/native_mlp/reports/stage2_vmf_b10_contract_verification.{json,png,log}`
- Stage-2 v2 closed-loop: `outputs/native_mlp/reports/stage2_vmf_b10_v2_closedloop.{json,png,log}`
- Large checkpoints (`*.pt`) and tarballs (`*.tar.gz`) remain excluded by `.gitignore`.
