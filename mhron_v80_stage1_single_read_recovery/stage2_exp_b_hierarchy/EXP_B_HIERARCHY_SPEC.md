# Experiment B Specification: Intra-Task Hyperbolic Capability Hierarchy Diagnosis, Emergence & Blind Causal Verification

## 1. Strict Scope
- **Experiment B ONLY** (no Experiment A, no Experiment C, zero edits to any frozen `stage2_*` or `stage3_*` packages).
- **Strictly Intra-Task**: `MNIST`, `Cars`, `DTD` analyzed independently within each task's own native expert trajectory, own images, and own G1 capability factors (`zero` cross-task edges).
- **Zero `test_dataset` access**: `test_dataset_loads == 0` enforced.

## 2. Three Modules & Four Pillars
1. **Section 1 — Root-Cause Diagnosis & Dual-View Asymmetric Functional Hierarchy Discovery (`train_fp_a` + `train_fp_b` only)**:
   - Discovers dual-view verified `Parent -> Child` asymmetric functional containment edges (`breadth ratio >= 1.25`, `Contain_A,B(P|C) >= 0.72`, `asymmetry >= 0.12`, `Lift >= 1.25`, physical coupling >= threshold), reduces transitively to Hasse immediate-parent forest `T_t`.
   - Quantifies why frozen V8.4 `Slate-KL` flattened hierarchy (symmetric cosine suppression of coarse-to-fine containment, `TAU_A=0.08` 1-NN collapse).
2. **Section 2 — Matched Geometric Models (`7` variants, zero Layer/Task/Depth ID & zero radial forcing on Symmetric models)**:
   - Frozen `V8.4 Lorentz-64D`, `V8.4 Euclidean-64D`.
   - `expb_sym_hier_lorentz_64d`, `expb_sym_hier_euclidean_64d`, `expb_sym_hier_lorentz_16d`, `expb_sym_hier_euclidean_16d` trained with identical symmetric tree-metric stress + multi-tier ranking + dual-view stability + isotropic origin L2 (`1e-3 * ||v||^2`).
   - Asymmetric reference `expb_cone_lorentz_64d` (explicitly labeled entailment cone).
   - Preserved `V84RegionDecoder` (`PacketL1`) blind RW FVU & 8-block CLIP accuracy check on `expb_sym_hier_lorentz_64d`.
3. **Section 3 — Blind `audit3_int` Verification of Pillars B1–B4 (re-encoded `z_aud`)**:
   - **B1**: Parent-child containment persistence, geometric retrieval & tree distortion, and real 8-block CLIP matched-size causal ablations.
   - **B2**: Multi-child branching forest stats and empirical Gromov `delta_rel`.
   - **B3**: Emergent hierarchy depth vs hyperbolic radius `r_H(z_aud)` monotonicity without radial forcing.
   - **B4**: Sibling separability (token IoU, class divergence, tangent branching angle, subtree nearest-anchor classification, and real 8-block CLIP logit-shift distinctness).
