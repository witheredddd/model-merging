# Stage 2 — V1 Spherical Neural Process for Functional Primitives (`native_mlp/stage2_vmf_distill`)

## Overview
Implements **功能原语的球面概率变换学习方案 V1** on top of the frozen public Stage-1 dictionary (`shared_dictionary_cars_mnist.pt`, layer `B10`, `layer_idx = 9`):

- **One primitive ↔ one function ↔ one spherical distribution** $q_\theta(z \mid \mathcal{C}_k) = \mathrm{vMF}(\mu_k, \kappa_k)$ on $\mathbb{S}^{63}$ ($64\text{D}$).
- **Three-module end-to-end Spherical Neural Process** (`models.py`):
  1. `TransformationEncoder`: $(H_i, U_i^0, V_{k,i}, s_{k,i}) \to e_{k,i} \in \mathbb{R}^{512}$ (`197` tokens, `128D` attention, `4` heads, `8` PMA queries; `V` scaled by $\sqrt{T \cdot D}$ without per-token LayerNorm to preserve true token amplitude $\rho_t$).
  2. `ProbabilisticSetEncoder`: $\{e_{k,1}, \dots, e_{k,N}\} \to \mathrm{vMF}(\mu_k \in \mathbb{S}^{63}, \kappa_k > 0)$ with `skip_q=False` on initial PMA read and affine-free `BatchNorm1d(64, affine=False)` before spherical normalization (zero extra loss terms, deterministic single-item `eval()` inference).
  3. `FunctionalPredictor`: $(H_q, U_q^0, z_k) \to (\widehat{V}_{k,q}, \log \widehat{s}_{k,q})$ via shared global `write_basis` and exact finite-amplitude `LN11` difference map (zero Task ID, Layer ID, Primitive ID, RW parameters, or query ground-truth leakage).
- **Exact vMF & SSW math** (`vmf.py`): overflow-free FP64 `log C_d(kappa)` and differentiable `A_d(kappa)`, exact analytic `KL(q_{C+Q} || q_C)`, 32-node Gauss-Legendre implicit reparameterization sampler `vmf_rsample`, and symmetric midpoint-median circular `SSW`.
- **Two-term objective**: $\mathcal{L} = \mathbb{E}_{z_k \sim q_{C+Q}}[\mathcal{L}_{\mathrm{func}}] + \beta_t D_{\mathrm{KL}}(q_{C+Q}\,\|\,q_C)$ with `n_mc = 2` shared across `4` query images per episode.

## CLI
```bash
cd /root/autodl-tmp
/root/miniconda3/bin/python -u -m native_mlp.stage2_vmf_distill selftest
/root/miniconda3/bin/python -u -m native_mlp.stage2_vmf_distill profile --steps 200
/root/miniconda3/bin/python -u -m native_mlp.stage2_vmf_distill run-b10 --run-tag v1_snp \
  --total-steps 3200 --episodes-per-step 16 --n-ctx 8 --n-qry 4 --n-mc 2 \
  --lr 1e-3 --lambda-s 0.15 --beta-max 0.005 --val-every 400
```

## Round-1 `B10` Results (`v1_snp`, `best_step = 2800`, `383.1s`, `peak_vram = 4975.8 MB`, `ec_status = not_run`)
Strict 3-way splits on both images (`train 704 / val 320 / official test 512`) and primitives (`train 768 / val 128 / test_unseen 128`).
Native-vs-public visibility (`||ReLU(QuickGELU(H r_k + b1_k))||_2 > 0.05`): Cars `100.0% / 100.0%` (`0` hidden), MNIST `97.17% / 99.41%` (`13` hidden), `5,429 / 5,504` eligible.

| Validation (Official Test-512 Images) | Seen Train (`768`) | Unseen Test (`128`) |
| --- | ---: | ---: |
| Val 1: `cos_F` (`Ctx-8` vs `rand z`) | `0.0576` vs `0.0040` | `0.0198` vs `-0.0003` |
| Val 1: `tok_norm_profile_cos` | `0.5321` | `0.5304` |
| Val 1: `log s` MAE / Pearson `r` | `0.4847` / `0.5121` | `0.5182` / `0.3579` |
| Val 2: Same-Image Swap 2-way Acc | `96.35%` (`match 0.0793` / `swap 0.0072`) | `76.56%` (`match 0.0201` / `swap 0.0007`) |
| Val 2: Swapped Amplitude Shift `r` | `0.6818` | `0.3255` |
| Val 3: Cross-Context `cos(mu1, mu2)` mean (med) | `0.9651` (`0.9966`) | `0.9610` (`0.9947`) |
| Val 3: `kappa` Pearson `r` | `0.9599` (`136–142`) | `0.9392` (`136–142`) |
| Val 3: `within / random SSW` | `0.3401` | `0.3455` |
| Val 3: `SSW` Self-Retrieval Top-1 / Top-5 | `8.46%` / `33.72%` | `38.28%` / `80.47%` |

- **B11 Full-Attention Propagation Audit**: Pearson `r = 0.6195` (`p = 1.2e-30`), Spearman `rho = 0.4901` (`p = 4.4e-18`).
- **SSW Candidate Filter Audit**: `100.0%` Recall@1/@5/@10 in Top-32 candidates (overall & bottom-25% `kappa`).
- **Known caveat on Val 5 (Distillation `4 -> 2`)**: All 3 grouping methods (`SSW`, `Raw RW`, `Random`) reported `test_rel_err_active ≈ 1.000` (`cos ≈ 0.000`) because `_distill_micro_cluster_real_rw` used Adam `lr = 1.5e-2`, which is too large for `~0.1`-norm RW vectors and overwrites `smart_init` on step 1. Needs re-running with a smaller student LR (e.g. `1e-3` / `5e-4`) before interpreting neighborhood distillation quality.

## Artifacts
- Profile report: `outputs/native_mlp/reports/stage2_vmf_b10_profile.json`
- Full report: `outputs/native_mlp/reports/stage2_vmf_b10_v1_snp.json`
- Diagnostics figure: `outputs/native_mlp/reports/stage2_vmf_b10_v1_snp_diagnostics.png`
- Large checkpoints/distributions (`*.pt`) are excluded by `.gitignore`.
