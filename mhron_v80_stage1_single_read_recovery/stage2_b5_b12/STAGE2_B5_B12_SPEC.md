# MHRON V8.0 Full `B5–B12` Stage I + Stage II Specification (`stage2_b5_b12/`)

## 0. Scope, Provenance & Split Isolation
- **Coverage**: All **24 modules** `{MNIST, Cars, DTD} x {B5, B6, B7, B8, B9, B10, B11, B12}` (`BLOCKS_8 = (5..12)`, `WIDTH = 8192` Single-Read JumpReLU RW primitives).
- **Cryptographic Provenance (`provenance.py`)**: Every stage computes $H_{\mathrm{unified}} = \operatorname{SHA256}(H_{\mathrm{data}}, H_{\mathrm{weights}}, H_{\mathrm{code}}, H_{\mathrm{config}})$ chaining `probe_b4_v71_stratified.pt`, Stage I manifest, code files, and `test_dataset_b4_fp32.pt`.
- **8-Split Isolation**:
  - `train_rec`: Stage I recovery training ONLY.
  - `val_a_fp`: Independent read-only Stage I FVU/sparsity recheck ONLY.
  - `train_fp_a` & `train_fp_b`: View A / View B factor discovery, Lorentz/Euclidean encoder training, Local Region + $D_{\mathrm{func}}$ training, and native solver training states.
  - `val_b_fp`: Stage I CLIP check, OOS M2M partner/ridge mapping fit (`Q_map`), G2/P4 checkpoint selection, G3 `lam` / TA `alpha` / composition policy selection.
  - `audit3_int`: Blind structural audit (`Q_test` for OOS M2M, re-encoded G2 evaluation, P4 Region/Jacobian/Pullback/$v_3$/Nabla native response, G3 OOD propagation).
  - `test_dataset`: Touched **once** strictly after `g3_b5_b12_selection_lock.json` is written and SHA256-signed (enforced by runtime `TEST_DATASET_ACCESS_COUNTER`).

## 1. Stage I Completion Across `B5–B12` (`s1_complete_b5_b12.py`)
- Reuse verified existing passing checkpoints (`B5–B7`, `B9 Cars`, `B10 MNIST/Cars`).
- Warm-continue `B10 DTD` and `B11 Cars` from `half.pt` into `relaxed20` (`w=0.020`) / `relaxed12` (`w=0.012`), and train missing `B8–B12` modules (`dense -> ramp -> half -> relaxed20 -> relaxed12`, seeds `42, 84, 126`).
- Report strict gate (`fvu <= 0.05`, `|delta_pp| <= 0.30`, `mean_l0 <= 500`, `active >= 2000`), physical conversion gate match, and independent `val_a_fp` recheck transparently.

## 2. Stage II G1 & G2 (`g1_factors_b5_b12.py`, `g2_space_lorentz_vs_euclid.py`)
- **G1**: Per-module overlapping factor discovery (`K=64, beta_coh=0.05`, `Entmax15`, no redundant $s_{i,m}$; context gate $g_m(x)$ auxiliary-only during training). Strict out-of-sample $S_{\mathrm{M2M}}$ fit on `val_b_fp` and evaluated frozen on `audit3_int` (+ 500 row-permuted View-B nulls, 24-module cluster bootstrap & 192-image task-stratified bootstrap).
- **G2**: Unconstrained-radius (`emergency_norm_guard > 14.0` only; no `tanh` radial cap) `Lorentz-64D` ($\kappa=-1$) vs capacity-matched `Euclidean-64D` vs `Lorentz intra-only` (`lam_inter=0`), each across 3 seeds (`2026, 2027, 2028`). Audited primarily on out-of-sample re-encoded `audit3_int` embeddings (`z_eval = encode(comp_eval)`) + cross-view retrieval/ordinal consistency + all 4 inter-layer metrics (`inter_all_pairs_auroc`, `inter_per_anchor_auroc_mean`, `inter_high_conf_recall16`, `inter_best_pos_vs_slate_med_auroc`), with strict intra/cross-task/inter-layer/impl sub-gates.

## 3. P4 Region, Jacobian/Pullback & Nabla Native Audit (`p4_region_jacobian_native_audit.py`)
- Executable RW micro-basis $\{B_{\ell, k}\}$ per block $\ell \in \{5..12\}$ ($M_\ell \le 480$, zero basis error), odd-equivariant $s_i$, smooth $D_{\mathrm{func}}^{(\ell)}(u(z), s_i)$, and anisotropic $A_i = U_i \operatorname{diag}(\sigma_i) \in \mathbb{R}^{64 \times 8}$.
- Blind `audit3_int` checks: View-A anchor & re-encoded `audit3_int` anchor fidelity, feasible region acceptance vs matched-radius isotropic & fixed geodesic shells, exact $J_\Psi(\mu_i)$ & Pullback $G_F(\mu_i)$ ($S_F$, dead-zone rate, $r_{\mathrm{eff}}$), $v_3$ interference-decoupling directions, and 72-capability Nabla Differential Native Response $(E_{\mathrm{response}}, \mathrm{CosSim}, R_{\mathrm{amp}})$ for Lorentz vs Euclidean.

## 4. Gate G3 Full 8-Block (`B5–B12`) Static Compilation Diagnostic (`g3_full_b5_b12_compile.py`)
- Explicitly framed as a static compilation & composition rule diagnostic (**not** Stage III EC).
- Pre-lock `val_b_fp` calibration & SHA256 signature (`g3_b5_b12_selection_lock.json`), Lorentz vs Euclidean cross-task proposal enrichment, single-expert 8-block compilation & CLIP check, static cross-task comparison (`factor_rw_s0_additive`, `factor_rw_locked_policy`, `s0_additive_sparse_native`, `locked_sparse_native` vs `Param Avg` & `val-selected TA`), `audit3_int` OOD RW FVU, and Stage III EC budget telemetry.
