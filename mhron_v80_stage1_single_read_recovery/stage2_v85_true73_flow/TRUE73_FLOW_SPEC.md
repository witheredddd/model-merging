# MHRON V8.5: True 7.3 `3x3` Shared-Bank Cross-Layer Flow Reproduction

## 1. Exact Fixes Over V8.4 Track-B
1. **True `(Expert Trajectory s, Input Image Domain t)` `3x3` Supervision**:
   - Batch ordered explicitly as `T_dom = 3` image domains (`MNIST`, `Cars`, `DTD`) × `n_per_dom` images × all **197 FULL tokens** (`tok_keep_flat` removed).
   - Evaluates the **entire shared layer bank** `B_l: C_l -> C_{l+1}` on `(expert s, domain t)` instead of slicing `B_l` into 9 isolated `b_sub` matrices.
   - Uses 7.3 native-priority matrix `W_{s,t}` (`2/3` on `s == t`, `1/6` on `s != t`).
2. **100% Full RW Read Bucket Evaluation**:
   - Zero `Q_FLOW_PRIM = 12` truncation: downstream factors are bucketed by primitive count (`<= 28` factors/bucket) and evaluated over **100% of each factor's Stage-I RW primitives**.
3. **Unfrozen Joint `L_flow -> B_l -> v_live -> enc` Training**:
   - Compares `v85_true73_frozen_lorentz_64d` (`phase2_frozen` locked) vs `v85_true73_joint_lorentz_64d` (unfrozen `V83FactorEncoder`, `lr_enc=3e-4`, causal gradient chain unbroken + dual-view anchor) vs `v85_true73_joint_euclidean_64d`.
4. **Clean L1-L4 & Real 8-Block CLIP Family Ablations (`audit3_int`)**:
   - Primary `routed_73_strict_counts` requires actual learned `B_l` routing (`R^2_flow >= 0.15`, `shuf_deg > 0.02`, routed drop `>= 0.15`) on own expert `s == task(v)`; unrouted potential VJP & cross-task effects are reported separately (`intra_only_potential_vjp_counts`, `cross_task_separate_ledger`).
   - Independent audits measure hyperbolic coordinate shift, Experiment B intra-task hierarchy preservation on `z_joint`, and Top-12 verified routed family 8-block CLIP selective ablations vs 4 matched-size random controls.
