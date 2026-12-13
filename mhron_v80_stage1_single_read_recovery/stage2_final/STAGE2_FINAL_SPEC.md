# MHRON V8.0 Stage II Final Architecture Specification (`stage2_final/`)

## 0. Frozen Boundaries & Excluded Modules
- **Frozen Stage-I Base**: 9 Stage-I Single-Read JumpReLU modules `{MNIST, Cars, DTD} x {B5, B6, B7}`, each with `8,192` primitives `theta_{t,l,i} = (r, b, tau, w)` and physical output bias `out_bias_phys b_{t,l} in R^{768}`.
- **Strict 8-Split Isolation**:
  - `train_fp_a` and `train_fp_b` (unlabeled public probes): all factor discovery and encoder training.
  - `val_b_fp`: capacity ablation `(K, beta_coh)`, checkpoint selection, solver `lam` calibration, Task Arithmetic `alpha` calibration, and G3 composition policy selection.
  - `audit3_sel` & `audit3_int`: blind structural audits for G1, G2, and G3 (`audit3_int` untouched during calibration).
  - `test_dataset`: loaded and evaluated **once** strictly after `g3_selection_lock.json` is written and SHA256-locked.
- **Lorentz-only Constraint**: Single shared hyperboloid $\mathbb{H}^{64}$ ($\kappa = -1$), zero Task-ID / Layer-ID in encoder inputs, zero cross-layer causal/Flow/CLT modules, zero synthetic-Read `D_func` decoder, zero forced radial depth ordering.

---

## 1. Gate G1 — Identifiable Overlapping Functional Factor Discovery (`g1_factor_discovery.py`)
1. **Clean Parameterization (No redundant $s_{i,m}$ & Decoupled Auxiliary Context Scale)**:
   For each module $(t, \ell)$ on view $v \in \{A, B\}$, active primitives $\mathcal{A}_{t,\ell}^{(v)} = \{i : \|a_i(Q_\ell^{(v)})\|_2 \|w_i\|_2 > 10^{-7}\}$ receive non-negative sparse overlapping membership via `1.5-Entmax` ($\tau_\pi = 0.30$):
   $$\pi_{i, \cdot} = \operatorname{Entmax}_{1.5}(\Xi_{i, \cdot} / \tau_\pi) \in \Delta^{K-1}, \qquad C_{t,\ell,m}(h) = \sum_{i \in \mathcal{A}} \pi_{i,m}\, a_i(h)\, w_i$$
   Signed calling scale lives solely in $\gamma_{t,\ell,m} \in \mathbb{R}$ (initialized to $1.0$), reconstructing $\widehat{F}_{t,\ell}(h) = b_{t,\ell} + \sum_{m=1}^K \gamma_{t,\ell,m}\, C_{t,\ell,m}(h)$.
2. **Breaking Simplex Non-Identifiability Without Static Gain Drift**:
   Context prototypes $\{\hat{c}_m\}_{m=1}^K \subset \mathbb{S}^{767}$ initialize from energy-weighted farthest-first / spherical K-means++ on triggered layer-$\ell$ standardized input centroids $\mu_i^{\mathrm{in}}$, initializing $\Xi_{i,m}^{(0)} = 1.5 \cos(\mu_i^{\mathrm{in}}, \hat{c}_m)$. During steps `1..260`, an image-level context gate $g_m(x) = \sigma((\tilde{\bar{h}}_\ell(x)^\top \hat{c}_m + b_{g,m})/0.25)$ paired with an independent positive training-only context scale $\alpha_{\mathrm{ctx}} = \operatorname{softplus}(\cdot) > 0$ ($\bar{g} \le 0.30$, $\max_m \bar{p}_m \le 3.5/K$, $\max_{m \neq m'} |\cos_F| \le 0.85$) discovers conditional specialization without pulling static $\gamma_{t,\ell,m}$ away from exact conservation (`5.0 * L_blk_static + L_blk_ctx`), followed by steps `261..300` polishing $\gamma$ alone with frozen $\pi$ so Stage-I static FVU $\le 0.005$ and total expert FVU $\le 0.030$.
3. **Capacity & Coherence Ablation (`val_b_fp`) and Multi-to-Multi Cross-View Stability**:
   Compare $K \in \{32, 64, 128\}$ ($\beta_{\mathrm{coh}} = 0.0$) and $K = 64$ ($\beta_{\mathrm{coh}} = 0.05$) trained independently on View A and View B. Measure **Many-to-Many Sparse Functional Coverage** $\mathcal{S}_{\mathrm{M2M}}(A, B)$: fitting each active factor $Y_a^{(A)}$ on held-out tokens via top-3 unsigned neighbors in $\{Y_b^{(B)}\}$ with ridge LS ($\lambda_{\mathrm{ls}} = 10^{-4}$), and testing on `audit3_int` against **500 module-level row-permuted View-B null factorizations** + **2,000 module-stratified cluster bootstrap resamples**.

---

## 2. Gate G2 — Multi-Resolution Functional Fingerprint & Shared Lorentz-64D Space (`g2_lorentz_space.py`)
1. **Explicit Multi-Resolution Fingerprint $\Psi(C_{\ell, c})$**:
   Retains both **actual layer input** $h_\ell$ and **shared B4 context** $h_{B4}$ on aligned image/token probes ($64$-D PCA/SVD bases fit solely on `train_fp_a`; exact variance retained reported explicitly):
   - Actual-layer trigger mean & variance moments $m^{\mathrm{in},(1)}, m^{\mathrm{in},(2)} \in \mathbb{R}^{768}$;
   - Shared B4 context trigger mean $m^{\mathrm{ctx}} \in \mathbb{R}^{768}$;
   - Unsigned residual write Gram projection $g^{\mathrm{write}} = [\operatorname{triu}(U_{\mathrm{out}}^\top \widehat{G} U_{\mathrm{out}}) \in \mathbb{R}^{2080},\; \operatorname{diag}(\widehat{G}) \in \mathbb{R}^{768}] \in \mathbb{R}^{2848}$, where $\widehat{G} = \frac{Y^\top Y}{\|Y^\top Y\|_F + \epsilon_G}$;
   - Scalar statistics $\eta \in \mathbb{R}^3$: $[\log(\operatorname{RMS}(Y)+10^{-8}),\; \rho_{\mathrm{fire}}(Y),\; \operatorname{RMS}_{\mathrm{CLS}}(Y)/(\operatorname{RMS}(Y)+\epsilon)]$;
   - Input–output cross-operator $\widehat{S} \in \mathbb{R}^{128 \times 768}$ using $\Phi_n = [\operatorname{SiLU}(\tilde{h}_{\ell,n}^\top P_{\mathrm{in}}),\; \operatorname{SiLU}(\tilde{h}_{B4,n}^\top P_{\mathrm{ctx}})]$.
2. **Implementation Invariants (`T_c` & Sign Flip)**:
   Verified directly by re-evaluating $C_{\ell,c}'(h_\ell)$ under $T_c(\theta) = (cr, cb, c\tau, w/c)$ ($c \in \{0.2, 5.0\}$) and exact $C_{\ell,c} \mapsto -C_{\ell,c}$, reported separately under `"implementation_invariants"`.
3. **Intra-Layer (Primary) & High-Confidence Inter-Layer (Auxiliary) Supervision**:
   - Report $(S_{\mathrm{resp}}, S_{\mathrm{activation}}, S_{\mathrm{write}})$ View-A $\leftrightarrow$ View-B reproducibility separately for intra- and inter-layer pairs. Inter-layer affinity measures shared residual-stream functional similarity only (no causal inheritance claim).
   - Closed-form KL objectives ($\tau_A = 0.08, \tau_H = 1.0$, $\lambda_{\mathrm{intra}} = 1.0, \lambda_{\mathrm{inter}} = 0.25$) using $3\times 3$ `(energy tertile x firing-rate tertile)` matched negative slates; 3 seeds (`2026, 2027, 2028`) + `intra_only` ($\lambda_{\mathrm{inter}} = 0$) ablation audited blindly on `audit3_int`.

---

## 3. Gate G3 — Composition, Explicit Output Bias Debiasing & Native Compilation (`g3_composition_and_compile.py`)
1. **Explicit Output Bias Debiasing (`compose_explicit_output_bias`)**:
   Given task set $\mathcal{T} = (t_1,\dots,t_M)$ and retained energy fractions $\eta_{\mathcal{T},\ell} \in [0,1]$, compute positive cosine matrix $(G_{\mathrm{bias}})_{uv} = \max(0, \cos(b_{t_u,\ell}, b_{t_v,\ell}))$, solve $\beta_{\mathcal{T},\ell} = (G_{\mathrm{bias}} + 10^{-3} I_M)^{-1} \eta_{\mathcal{T},\ell}$, and set $b_{\mathcal{S},\ell} = \sum_{u=1}^M \beta_{u,\ell} b_{t_u,\ell}$.
2. **Candidate Proposal + Validation Selection Before `test_dataset`**:
   $\mathbb{H}^{64}$ distances $d_{\mathbb{H}} \le q_{0.05}(d_{\mathbb{H}}^{\mathrm{cross}})$ propose candidate cross-task pairs with signed Frobenius response threshold $|r_{\mathrm{signed}}| \ge 0.15$ (`S0_additive_union`, `S1_geom_dup_attenuate`, `S2_geom_dup_and_opposition_damp`), calibrated strictly on `val_b_fp` alongside calibrated `Prox-GroupAdam` solver parameters (`lr = 2e-4`, `prox_steps = 800`, `polish_steps = 250`, $\lambda \in \{1\times 10^{-3}, 3\times 10^{-3}, 6\times 10^{-3}, 1\times 10^{-2}, 1.5\times 10^{-2}\}$ selected on B5 `val_b_fp`) and Task Arithmetic `alpha`, locked into `g3_selection_lock.json`, and then audited blindly on `audit3_int` (`B5->B6->B7` compiled state propagation + `centered_e_native` + 5-part norm breakdown) and once on `test_dataset`.
