"""Stage 0 — Five Diagnostic Figures & Summary Report (`stage0_diagnosis/report.py`)."""
from __future__ import annotations

import json
from typing import Any, Dict, List
import numpy as np

from ..common.native_ops import atomic_write_json
from ..config import UnifiedExperimentConfig, layer_label


def run_stage0_report(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Renders the 5 Stage 0 12-layer diagnostic plots and writes a compact JSON overview."""
    src_json = cfg.reports_path / "stage0_12layer_sparsity_and_structure.json"
    if not src_json.exists():
        raise FileNotFoundError(f"Missing {src_json}; run `stage0 --step analyze` first.")
    data = json.loads(src_json.read_text(encoding="utf-8"))

    labels = [layer_label(i) for i in range(cfg.num_layers)]
    pair_labels = [f"{layer_label(i)}->{layer_label(i + 1)}" for i in range(cfg.num_layers - 1)]
    generated_plots: List[str] = []

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x12 = np.arange(len(labels))
        x11 = np.arange(len(pair_labels))
        fig_dir = cfg.reports_path / "stage0_figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        # Figure 1: 12-layer Local Sparsity K90 across tasks (native_contrib vs ft_mod on expert trajectory)
        fig1, ax = plt.subplots(figsize=(9.5, 4.5))
        for t in data["tasks"]:
            exp_obs = data["tasks"][t]["expert"]["observables"]
            k90_nat = [exp_obs["native_contrib"]["per_layer"][l]["whole_image_sparsity"]["k90_mean_on_nonzero"] for l in labels]
            k90_mod = [exp_obs["ft_mod"]["per_layer"][l]["whole_image_sparsity"]["k90_mean_on_nonzero"] for l in labels]
            ax.plot(x12, k90_nat, "o-", label=f"{t} native_contrib K90")
            ax.plot(x12, k90_mod, "s--", label=f"{t} ft_mod K90")
        ax.set_xticks(x12); ax.set_xticklabels(labels)
        ax.set_ylabel("Whole-Image K_90 (out of 3072)")
        ax.set_title("Stage 0 Fig 1: B1-B12 Local Sparsity (K_90)")
        ax.legend()
        fig1.tight_layout()
        p1 = fig_dir / "fig1_12layer_local_sparsity_k90.png"
        fig1.savefig(p1, dpi=180); plt.close(fig1)
        generated_plots.append(str(p1))

        # Figure 2: N_local vs N_global Richness
        fig2, ax = plt.subplots(figsize=(9.5, 4.5))
        for t in data["tasks"]:
            pl = data["tasks"][t]["expert"]["observables"]["ft_mod"]["per_layer"]
            ax.plot(x12, [pl[l]["local_vs_global_richness"]["n_local"] for l in labels], "o--", label=f"{t} N_local (ft_mod)")
            ax.plot(x12, [pl[l]["local_vs_global_richness"]["n_global"] for l in labels], "s-", label=f"{t} N_global (ft_mod)")
        ax.set_xticks(x12); ax.set_xticklabels(labels)
        ax.set_ylabel("Effective Primitive Count")
        ax.set_title("Stage 0 Fig 2: Individual Sparsity (N_local) vs. Global Richness (N_global)")
        ax.legend()
        fig2.tight_layout()
        p2 = fig_dir / "fig2_local_vs_global_richness.png"
        fig2.savefig(p2, dpi=180); plt.close(fig2)
        generated_plots.append(str(p2))

        # Figure 3: Within-layer Split-Half Co-activation Reproducibility
        fig3, ax = plt.subplots(figsize=(9.5, 4.5))
        for t in data["tasks"]:
            pl = data["tasks"][t]["expert"]["observables"]["ft_mod"]["per_layer"]
            ax.plot(x12, [pl[l]["coactivation_reproducibility"]["split_half_top16_overlap"] for l in labels], "o-", label=f"{t} Split-Half Top-16 Overlap")
        ax.axhline(16.0 / 3071.0, linestyle=":", color="#666666", label="Random Baseline (16/3071)")
        ax.set_xticks(x12); ax.set_xticklabels(labels)
        ax.set_ylabel("Top-16 Neighbor Overlap Fraction")
        ax.set_title("Stage 0 Fig 3: B1-B12 Within-Layer Co-Activation Reproducibility")
        ax.legend()
        fig3.tight_layout()
        p3 = fig_dir / "fig3_within_layer_coactivation_repro.png"
        fig3.savefig(p3, dpi=180); plt.close(fig3)
        generated_plots.append(str(p3))

        # Figure 4: Image-Pair Profile Cosine (Same-Class vs Diff-Class vs Cross-Task)
        fig4, ax = plt.subplots(figsize=(9.5, 4.5))
        for t in data["tasks"]:
            pl = data["tasks"][t]["expert"]["observables"]["ft_mod"]["per_layer"]
            ax.plot(x12, [pl[l]["image_pair_profile_similarity"]["same_task_same_class_cos"] for l in labels], "o-", label=f"{t} Same-Class")
            ax.plot(x12, [pl[l]["image_pair_profile_similarity"]["same_task_diff_class_cos"] for l in labels], "s--", label=f"{t} Diff-Class")
        ax.set_xticks(x12); ax.set_xticklabels(labels)
        ax.set_ylabel("Cosine Similarity on sqrt(e(x))")
        ax.set_title("Stage 0 Fig 4: B1-B12 Image-Pair Response Profile Similarity")
        ax.legend()
        fig4.tight_layout()
        p4 = fig_dir / "fig4_image_pair_profile_similarity.png"
        fig4.savefig(p4, dpi=180); plt.close(fig4)
        generated_plots.append(str(p4))

        # Figure 5: Adjacent-Layer Ridge Predictability (True vs Within-Class Shuffle vs Global Shuffle)
        fig5, ax = plt.subplots(figsize=(10.5, 4.5))
        for t in data["tasks"]:
            rg = data["tasks"][t]["expert"]["observables"]["ft_mod"]["adjacent_layer_ridge_11pairs"]
            ax.plot(x11, [rg[p]["true"]["variance_weighted_r2"] for p in pair_labels], "o-", label=f"{t} True")
            ax.plot(x11, [rg[p]["within_class_shuffle"]["variance_weighted_r2"] for p in pair_labels], "s--", label=f"{t} Within-Class Shuffle")
            ax.plot(x11, [rg[p]["global_shuffle"]["variance_weighted_r2"] for p in pair_labels], "^:", label=f"{t} Global Shuffle")
        ax.set_xticks(x11); ax.set_xticklabels(pair_labels, rotation=25)
        ax.set_ylabel("Held-Out Variance-Weighted R^2")
        ax.set_title("Stage 0 Fig 5: 11-Pair Adjacent-Layer Predictability & Shuffle Controls")
        ax.legend()
        fig5.tight_layout()
        p5 = fig_dir / "fig5_adjacent_layer_ridge_controls.png"
        fig5.savefig(p5, dpi=180); plt.close(fig5)
        generated_plots.append(str(p5))
    except Exception:
        pass

    compact = {"source_analysis": str(src_json), "generated_figures": generated_plots}
    out_rep = cfg.reports_path / "stage0_report_manifest.json"
    atomic_write_json(out_rep, compact)
    return compact
