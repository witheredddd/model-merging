# Stage III B5 Multi-Expert Function-Preserving Nonlinear Sparse Neuron Recovery Specification

## 1. Objective
Validate whether an active native QuickGELU CLIP MLP at block **B5** (`resblocks[4]`, `width <= 3072`) can recover multiple task experts' actual nonlinear domain computations without additive output proxies ($F_A + F_B$) or parameter-space linear averaging barriers.

## 2. Supervision & Data Isolation
- **Training supervision (`search_fit = train_fp_a U train_fp_b`)**: 256 images/task × 197 tokens = 50,432 tokens per task (`(H_A, Y_A=F_A(H_A))` and `(H_B, Y_B=F_B(H_B))`), strictly supervised per expert domain.
- **Validation (`val_b_fp`)**: 128 images/task × 197 tokens = 25,216 tokens per task for tuning all hyperparameters (`alpha_TA`, `alpha_RM`, `beta_zip`, Group-Lasso `gamma_refit`, Stage-2 early stopping checkpoint incl. step 0).
- **Blind Audit (`audit3_int`)**: 64 images/task × 197 tokens = 12,608 tokens per task (`test_dataset_loads == 0` strictly asserted).

## 3. Methods (A-G)
- **A / B**: Unmodified Expert A / Expert B (`width = 3072`).
- **C1 / C2**: Task Arithmetic (`alpha = 0.5` and `alpha*` tuned on `val_b_fp`).
- **D**: RegMean (Jin et al., ICLR 2023) exact closed-form linear regression on `c_fc` & `c_proj` (`alpha_RM` tuned on `val_b_fp`).
- **E**: ZipIt! (Stoica et al., ICLR 2024) standardized Pearson activation greedy merging `6144 -> 3072` (`beta_zip` tuned on `val_b_fp`, with `W0 + W0 -> W0` self-merge invariance test `< 1e-6`).
- **F1**: Neuron-Group Sparse Recovery (`6144 -> <=3072`):
  - `F1_stage1_dictionary`: Centered FP64 Gram + variance-normalized Group-Lasso via warm-started FISTA + `lambda` bisection (`<= 3072` neurons) + debiased Ridge refit (`gamma_refit` tuned on `val_b_fp`).
  - `F1_stage2_joint`: 300-step AdamW nonlinear polish strictly zero-masking unselected slots (best `val_b_fp` ckpt incl. step 0).
  - Sparsity capacity curve at `K in {1536, 2048, 2560, 3072}` on `(Cars, DTD)`.
- **F2**: G1/G2-Guided Sparse Recovery (`<= 7168 -> <=3072`), augmenting the 6144 bank with up to 1,024 aligned cross-expert midpoint neurons (`corr >= 0.90, cos(w1) >= 0.85`) and modulating Group-Lasso penalty via frozen B5 V8.4 Lorentz/G1 cross-task isolation scores (`0` retraining of G1/G2).
- **G0 / G**: Unconstrained 6144 capacity upper bound (`0.5*(F_A+F_B)` and optimal 6144 Ridge readout).

## 4. Five Mandatory Blind Audit Gates (`audit3_int`)
1. **Gate 1**: Full MLP output FVU and expert differential shift $\Delta F$ FVU ($\Delta F_t = F_t - F_0$).
2. **Gate 2**: Native 8-block CLIP accuracy & KL under **Protocol 1** (pure B5 plug-in with native B6..B12) and **Protocol 2** (shared multi-task TA-0.5 B6..B12 backbone).
3. **Gate 3**: Active native neuron count (`<= 3072`) + A/B/midpoint breakdown.
4. **Gate 4**: Unseen generalization gap (`train_fit` vs `val_b_fp` vs `audit3_int`).
5. **Gate 5**: Shared vs task-specific capability retention (`cos(dF_A, dF_B) >= 0.50`, `|cos| < 0.20`, `cos <= -0.20`) and internal redundant neuron pairs.
