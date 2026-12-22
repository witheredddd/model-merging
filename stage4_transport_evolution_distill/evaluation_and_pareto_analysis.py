"""Official 90,133-Image Test Evaluation, Step-Rank Consistency Audit & 4-Panel Pareto Visualization
(`stage4_transport_evolution_distill/evaluation_and_pareto_analysis.py`).

Strictly isolated post-training evaluation and analysis utilities:
  1. `evaluate_models_on_official_testset` : Single-pass DataLoader evaluation across all 8 official
     `test_ds` splits (`90,133` images total), computing student accuracy, teacher retention diff,
     `KL(p_T || p_S)`, top-1 agreement, and visual embedding cosine similarity.
  2. `plot_pareto_analysis_figure`         : Publication-grade 4-panel Pareto analysis figure.
  3. `audit_distillation_rank_consistency` : Zero-cost Spearman `rho` and Kendall `tau_b` rank-consistency
     audit across intermediate distillation checkpoints (`0..800` vs `1,000` and official `test_ds`).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from core.architecture import (
    atomic_write_json,
    build_student_vision_from_params,
    configure_precision,
    load_frozen_base_bundle,
    load_trained_vision_checkpoint,
)
from core.config import ProjectConfig
from core.datasets import load_task_splits


NAT_GROUP: List[str] = ["cars", "dtd", "sun397"]
SDL_GROUP: List[str] = ["mnist", "eurosat", "gtsrb", "resisc45", "svhn"]
TASK_SHORT_LABELS: Dict[str, str] = {
    "cars": "Cars",
    "mnist": "MNIST",
    "dtd": "DTD",
    "eurosat": "EuroSAT",
    "gtsrb": "GTSRB",
    "resisc45": "RESISC45",
    "sun397": "SUN397",
    "svhn": "SVHN",
}


# --- 1. Single-Pass Official 90,133-Image Test-Set Evaluation (`evaluate-testset`) ---

@torch.no_grad()
def evaluate_models_on_official_testset(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    reference_report_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Streams each task's official `test_ds` ONCE after all training is complete (`90,133` images total)."""
    t0 = time.time()
    try:
        import torch.multiprocessing as tmp_mp

        tmp_mp.set_sharing_strategy("file_system")
    except Exception:
        pass

    torch.set_num_threads(4)
    configure_precision(disable_tf32=cfg.disable_tf32, seed=cfg.fusion.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    out_dir = Path(output_dir_override) if output_dir_override else cfg.fusion_output_dir(eff_version)
    tasks = tuple(cfg.shared_dict.task_order)

    pre_rep_path = out_dir / "pre_test_v2_ec400_report.json"
    if not pre_rep_path.exists():
        raise FileNotFoundError(
            f"Pre-test report missing at {pre_rep_path}. Run `python main.py evolve-and-distill` first."
        )
    pre_rep = json.loads(pre_rep_path.read_text(encoding="utf-8"))

    ref_rep_p = Path(reference_report_override) if reference_report_override else cfg.legacy_reference_report_path()
    v1_rep = json.loads(ref_rep_p.read_text(encoding="utf-8")) if (ref_rep_p and ref_rep_p.exists()) else None

    bundle = load_frozen_base_bundle(cfg, tasks=tasks, device="cpu")
    base_vis_cpu = bundle.base_vision.cpu().float().eval()

    model_specs: List[Tuple[str, Any]] = []
    s0_0step_p = out_dir / "sphere_ot_v2_S0_0step.pt"
    if s0_0step_p.exists():
        ck0 = torch.load(s0_0step_p, map_location="cpu", weights_only=False)
        model_specs.append((
            "sphere_ot_v2_S0_0step_3072",
            build_student_vision_from_params(base_vis_cpu, ck0["rw_params"], torch.device("cpu")),
        ))
        del ck0

    seen_ids = set()
    for grp in ("Multi-Pref-Sphere-OT-v2", "Sphere-OT-EC-v2"):
        for _role_lbl, r in pre_rep["runs"].get(grp, {}).items():
            cid = r["id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            ck = torch.load(r["ckpt_1000_path"], map_location="cpu", weights_only=False)
            model_specs.append((
                f"final_v2_{cid}_3072",
                build_student_vision_from_params(base_vis_cpu, ck["rw_params"], torch.device("cpu")),
            ))
            del ck
    gc.collect()

    proj_w = bundle.visual_projection_weight.detach().float().to(device)
    logit_scale = float(bundle.logit_scale)
    model_names = [m[0] for m in model_specs]
    s_gpu = [(mn, mv.to(device).float().eval()) for mn, mv in model_specs]
    del model_specs
    gc.collect()

    vram_alloc = (torch.cuda.memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    print(f"[stage4-test] Loaded {len(s_gpu)} models onto {device} (VRAM={vram_alloc:.0f} MiB)", flush=True)

    results: Dict[str, Dict[str, Any]] = {mn: {} for mn in model_names}
    teacher_accs: Dict[str, float] = {}

    for task in tasks:
        tt = time.time()
        _tr_unused, test_ds, _ = load_task_splits(task, cfg, bundle.image_processor)
        hw = F.normalize(bundle.heads[task].detach().float().to(device), p=2, dim=-1)
        loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=False)
        t_vis = load_trained_vision_checkpoint(
            cfg.resolve_expert_ckpt(task, version_tag=eff_version),
            base_vision_template=base_vis_cpu,
            cache_dir=cfg.cache_dir,
            device=device,
        ).float().eval()

        n_tot = 0
        t_corr = 0
        acc_corr = {mn: 0 for mn in model_names}
        acc_agr = {mn: 0 for mn in model_names}
        acc_kl = {mn: 0.0 for mn in model_names}
        acc_cos = {mn: 0.0 for mn in model_names}

        for px, lb in loader:
            px_d = px.to(device=device, dtype=torch.float32)
            lb_d = lb.to(device=device, dtype=torch.long)
            n_tot += int(lb_d.shape[0])

            t_emb = F.normalize(F.linear(t_vis(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
            t_lg = logit_scale * (t_emb @ hw.T)
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_prob = t_logp.exp()
            t_pred = t_lg.argmax(dim=-1)
            t_corr += int((t_pred == lb_d).sum().item())

            for mn, sv in s_gpu:
                s_emb = F.normalize(F.linear(sv(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
                s_lg = logit_scale * (s_emb @ hw.T)
                s_logp = F.log_softmax(s_lg, dim=-1)
                s_pred = s_lg.argmax(dim=-1)
                acc_corr[mn] += int((s_pred == lb_d).sum().item())
                acc_agr[mn] += int((s_pred == t_pred).sum().item())
                acc_kl[mn] += float((t_prob * (t_logp - s_logp)).sum(dim=-1).sum().item())
                acc_cos[mn] += float((s_emb * t_emb).sum(dim=-1).sum().item())

        t_acc = t_corr / max(n_tot, 1)
        teacher_accs[task] = round(t_acc, 5)
        for mn in model_names:
            s_acc = acc_corr[mn] / max(n_tot, 1)
            results[mn][task] = {
                "num_samples": n_tot,
                "student_accuracy": round(s_acc, 5),
                "teacher_accuracy": round(t_acc, 5),
                "accuracy_retention_diff": round(s_acc - t_acc, 5),
                "kl_teacher_to_student": round(acc_kl[mn] / max(n_tot, 1), 6),
                "top1_agreement": round(acc_agr[mn] / max(n_tot, 1), 5),
                "embed_cosine_mean": round(acc_cos[mn] / max(n_tot, 1), 5),
            }

        fin_mns = [mn for mn in model_names if mn.startswith("final_v2_")]
        stu_str = " ".join(
            f"{mn.replace('final_v2_', '').replace('_3072', '')}={results[mn][task]['student_accuracy'] * 100:.2f}%"
            for mn in fin_mns
        )
        best_s = max((results[mn][task]["student_accuracy"] for mn in fin_mns), default=0.0)
        print(
            f"  [test] {task:8s} ({n_tot:5d} imgs) {time.time() - tt:.1f}s | "
            f"best_student={best_s * 100:.2f}% | {stu_str} (teacher={t_acc * 100:.2f}%)",
            flush=True,
        )
        del t_vis, loader, test_ds, _tr_unused
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    merged_off: Dict[str, Any] = {f"teacher_{t}": {"accuracy": teacher_accs[t]} for t in tasks}
    if v1_rep is not None and "official_test_ds" in v1_rep:
        v1_off = v1_rep["official_test_ds"]
        for ref_k in (
            "base_clip_3072",
            "weight_avg_3072",
            "sphere_ot_S0_0step_3072",
            "final_Plain-KD_3072",
            "final_Hybrid-OT-KD_3072",
            "final_Sphere-Voronoi_3072",
            "final_Sphere-OT_S0_3072",
        ):
            if ref_k in v1_off:
                merged_off[f"v1ref_{ref_k}" if "sphere_ot_S0" in ref_k else ref_k] = v1_off[ref_k]
    for mn in model_names:
        merged_off[mn] = results[mn]

    pre_rep["official_test_ds"] = merged_off
    pre_rep["eval_test_elapsed_s"] = round(time.time() - t0, 2)
    final_path = out_dir / "stage3_8task_k3072_sphere_ot_v2_ec400_report.json"
    atomic_write_json(final_path, pre_rep)

    print("\n=== OFFICIAL UNTOUCHED 8-TASK test_ds SUMMARY (90,133 IMAGES) ===", flush=True)
    t_mean = float(np.mean([teacher_accs[t] for t in tasks]))
    print(f"  {'teachers (8 full models)':34s}: mean={t_mean:.5f} | " + " ".join(f"{t[:3]}={teacher_accs[t]:.4f}" for t in tasks), flush=True)
    for mn, res in merged_off.items():
        if "accuracy" in res:
            continue
        m_acc = float(np.mean([res[t]["student_accuracy"] for t in tasks]))
        m_kl = float(np.mean([res[t]["kl_teacher_to_student"] for t in tasks]))
        print(
            f"  {mn:34s}: mean={m_acc:.5f} kl={m_kl:.3f} | "
            + " ".join(f"{t[:3]}={res[t]['student_accuracy']:.4f}" for t in tasks),
            flush=True,
        )
    print(f"[DONE:evaluate-testset] elapsed={time.time() - t0:.1f}s -> {final_path}", flush=True)
    return pre_rep


# --- 2. Publication-Grade 4-Panel Pareto Figure (`plot_pareto_analysis_figure`) ---

def _norm_vec(val_dict: Dict[str, Dict[str, float]], tasks: List[str], ref_scale: List[float]) -> np.ndarray:
    return np.array([val_dict[t]["kd_loss"] / max(ref_scale[i], 1e-8) for i, t in enumerate(tasks)], dtype=np.float64)


def _tchebycheff(vec: np.ndarray, lam: np.ndarray, ideal: np.ndarray) -> float:
    return float(np.max(lam * np.maximum(vec - ideal, 0.0)))


def _pareto_2d_min(pts: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
    nd: List[Tuple[float, float, str]] = []
    for i, (xi, yi, li) in enumerate(pts):
        dominated = False
        for j, (xj, yj, _) in enumerate(pts):
            if j != i and (xj <= xi and yj <= yi) and (xj < xi or yj < yi):
                dominated = True
                break
        if not dominated:
            nd.append((xi, yi, li))
    nd.sort(key=lambda p: (p[0], p[1]))
    return nd


def _group_mean_kl(res: Dict[str, Any], group: List[str]) -> float:
    return float(np.mean([res[t]["kl_teacher_to_student"] for t in group]))


def _group_mean_loss(val_dict: Dict[str, Dict[str, float]], tasks: List[str], ref_scale: List[float], group: List[str]) -> float:
    idx = [tasks.index(t) for t in group]
    return float(np.mean([val_dict[tasks[i]]["kd_loss"] / max(ref_scale[i], 1e-8) for i in idx]))


def _short_model_label(key: str) -> str:
    s = key
    for prefix in ("final_v2_", "final_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    for suffix in ("_k2560", "_k3072", "_3072"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    s = s.replace("Hybrid-OT-KD", "Hybrid-OT").replace("OT-KD_S0_Bal", "Hybrid-OT (S0)")
    s = s.replace("Sphere-OT_S0", "v1 SpOT (S0)").replace("Sphere-Voronoi", "v1 Voronoi")
    return s


def _compute_moead_init_vs_final(
    report: Dict[str, Any], val_key: str, seeds_key: str, arch_key: str, ref_key: str
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str], List[str]]:
    tasks = report["tasks"]
    ref = report[ref_key]
    ideal = np.array(report["final_ideal_point"], dtype=np.float64)
    dirs = report["moead_directions"]
    seeds = report[seeds_key]
    archive = report[arch_key]
    by_id = {r["id"]: r for r in archive}

    seed_vecs = [_norm_vec(s[val_key], tasks, ref) for s in seeds]
    inc_ids = report["moead_incumbents_final"]

    labels, init_vals, fin_vals, init_ids, fin_ids = [], [], [], [], []
    for d_idx, d_info in enumerate(dirs):
        lam = np.array(d_info["lambda"], dtype=np.float64)
        g_init, init_id = min(((_tchebycheff(v, lam, ideal), seeds[si]["id"]) for si, v in enumerate(seed_vecs)), key=lambda x: x[0])
        fin_id = inc_ids[d_idx]
        g_fin = _tchebycheff(_norm_vec(by_id[fin_id][val_key], tasks, ref), lam, ideal)
        did = d_info["id"]
        if "bal" in did.lower():
            lbl = "d0\nBal"
        else:
            tname = did.split("_", 1)[1] if "_" in did else did
            lbl = f"d{d_idx}\n{TASK_SHORT_LABELS.get(tname, tname[:5])}"
        labels.append(lbl)
        init_vals.append(g_init)
        fin_vals.append(g_fin)
        init_ids.append(init_id)
        fin_ids.append(fin_id)
    return labels, np.array(init_vals), np.array(fin_vals), init_ids, fin_ids


def _deoverlap_annotations(ax: Any, items: List[Tuple[float, float, str, str]], *, fontsize: float = 6.3, max_labels: int = 12) -> None:
    if not items:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xr = max(xlim[1] - xlim[0], 1e-6)
    yr = max(ylim[1] - ylim[0], 1e-6)
    x_mid = 0.5 * (xlim[0] + xlim[1])

    left_pts = sorted([p for p in items if p[0] <= x_mid], key=lambda p: p[1], reverse=True)
    right_pts = sorted([p for p in items if p[0] > x_mid], key=lambda p: p[1], reverse=True)

    for side, group in (("left", left_pts), ("right", right_pts)):
        if not group:
            continue
        show = group[:max_labels]
        min_dy = yr * 0.088
        n = len(show)
        if side == "left":
            xs_anchor = max(xlim[0] + 0.03 * xr, min(p[0] for p in show) + 0.055 * xr)
            ha = "left"
        else:
            xs_anchor = min(xlim[1] + 0.0 * xr - 0.03 * xr, max(p[0] for p in show) - 0.055 * xr)
            ha = "right"

        ys = [p[1] for p in show]
        span = max(ys[0] - ys[-1], 0.0)
        if span < min_dy * (n - 1):
            center = float(np.clip(np.mean(ys), ylim[0] + 0.5 * min_dy * n + 0.03 * yr, ylim[1] - 0.5 * min_dy * n - 0.03 * yr))
            ys_adj = [center + (0.5 * (n - 1) - i) * min_dy for i in range(n)]
        else:
            ys_adj = list(ys)
            for i in range(1, n):
                if ys_adj[i - 1] - ys_adj[i] < min_dy:
                    ys_adj[i] = ys_adj[i - 1] - min_dy
            lo_bound = ylim[0] + 0.05 * yr
            if ys_adj[-1] < lo_bound:
                shift = lo_bound - ys_adj[-1]
                ys_adj = [y + shift for y in ys_adj]

        for (px, py, lbl, clr), ty in zip(show, ys_adj):
            ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(xs_anchor, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=fontsize,
                color="#0f172a",
                arrowprops=dict(arrowstyle="-", color=clr, lw=0.6, alpha=0.55, shrinkA=1, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=6,
            )


def plot_pareto_analysis_figure(
    report: Dict[str, Any],
    out_path: Path,
    *,
    title: str = "8-Task Merging (K=3,072): Pure Spherical-OT + Surrogate-Assisted 400-Step EC",
    subtitle: str = "0% param_ref · Layer-local z^{S,0} · Balanced Sinkhorn (top-4, 0 empty) · Joint Cholesky init · 2,000 screened -> 32x400-step real KD.",
    mode: str = "k3072_v2",
) -> Path:
    """Generates the 4-panel publication-grade Pareto trade-off and accuracy-retention figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })

    is_v2 = mode == "k3072_v2"
    is_k3072 = mode in ("k3072_v1", "k3072_v2")
    seeds_key = "seeds_q400" if is_v2 else "seeds_q10"
    arch_key = "ec_archive_q400" if is_v2 else "ec_archive_q10"
    val_key = "val_400" if is_v2 else "val_10"
    ref_key = "ref_loss400_scale" if is_v2 else "ref_loss10_scale"
    mean_key = "mean_norm_L400" if is_v2 else "mean_norm_L10"
    q_lbl = f"q={report.get('q_steps', 400)}" if is_v2 else "q=10"

    tasks = report["tasks"]
    ref = report[ref_key]
    seeds = report[seeds_key]
    archive = report[arch_key]
    seed_ids = {s["id"] for s in seeds}
    offspring = [r for r in archive if r["id"] not in seed_ids]
    official = report["official_test_ds"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.8), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.875, bottom=0.075, wspace=0.22, hspace=0.32)
    fig.suptitle(title, fontsize=13.8, fontweight="bold", y=0.962)
    fig.text(0.5, 0.922, subtitle, ha="center", va="center", fontsize=9.8, color="#475569")

    # Panel (a): Screening-step 2D Group Trade-off
    ax = axes[0, 0]
    seed_pts = [(_group_mean_loss(s[val_key], tasks, ref, NAT_GROUP), _group_mean_loss(s[val_key], tasks, ref, SDL_GROUP), s["id"]) for s in seeds]
    off_pts = [(_group_mean_loss(r[val_key], tasks, ref, NAT_GROUP), _group_mean_loss(r[val_key], tasks, ref, SDL_GROUP), r["id"]) for r in offspring]

    s_lbl = (
        f"Initial Spherical-OT seeds ({len(seeds)})"
        if is_k3072
        else f"Initial Hybrid-OT seeds ({len(seeds)})"
    )
    ax.scatter([p[0] for p in seed_pts], [p[1] for p in seed_pts], s=58, c="#2563eb", marker="o", alpha=0.85, edgecolors="white", linewidths=0.7, label=s_lbl, zorder=3)
    ax.scatter([p[0] for p in off_pts], [p[1] for p in off_pts], s=74, c="#ea580c", marker="^", alpha=0.92, edgecolors="white", linewidths=0.7, label=f"EC evolved offspring ({len(offspring)}, real {q_lbl})", zorder=4)

    all_q = seed_pts + off_pts
    nd2d = _pareto_2d_min(all_q)
    if nd2d:
        ax.plot([p[0] for p in nd2d], [p[1] for p in nd2d], "--", color="#dc2626", lw=1.3, alpha=0.8, label="2D group Pareto front", zorder=2)
        for px, py, _ in nd2d:
            ax.scatter([px], [py], s=112, facecolors="none", edgecolors="#dc2626", linewidths=1.2, zorder=5)

    xs_a = [p[0] for p in all_q]
    ys_a = [p[1] for p in all_q]
    pad_x = max((max(xs_a) - min(xs_a)) * 0.14, 0.002)
    pad_y = max((max(ys_a) - min(ys_a)) * 0.16, 0.002)
    ax.set_xlim(min(xs_a) - pad_x, max(xs_a) + pad_x)
    ax.set_ylim(min(ys_a) - pad_y, max(ys_a) + pad_y)

    ann_ids = {p[2] for p in nd2d} | {"S0_Bal", "S00_Bal"}
    if offspring:
        ann_ids.add(min(offspring, key=lambda r: r[mean_key])["id"])
    ann_items = [(px, py, pid, "#dc2626" if pid in {p[2] for p in nd2d} else "#64748b") for px, py, pid in all_q if pid in ann_ids]
    _deoverlap_annotations(ax, ann_items, fontsize=6.6, max_labels=10)

    ax.set_title(f"(a) {q_lbl} 2D Group Trade-off (Lower Is Better)")
    ax.set_xlabel("Natural / Scene / Texture Norm. KD Loss\n(Cars, DTD, SUN397)")
    ax.set_ylabel("Sign / Digit / Landcover Norm. KD Loss\n(MNIST, EuroSAT, GTSRB, RESISC45, SVHN)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): MOEA/D 9-Direction Tchebycheff
    ax = axes[0, 1]
    d_labels, g_init, g_fin, init_ids, fin_ids = _compute_moead_init_vs_final(report, val_key, seeds_key, arch_key, ref_key)
    x_idx = np.arange(len(d_labels))
    w = 0.36
    ax.bar(x_idx - w / 2, g_init, width=w, color="#93c5fd", edgecolor="#2563eb", linewidth=0.7, label=f"Best Initial Seed ({q_lbl})")
    ax.bar(x_idx + w / 2, g_fin, width=w, color="#f97316", edgecolor="#c2410c", linewidth=0.7, label=f"Final MOEA/D Incumbent ({q_lbl})")

    improved_cnt = 0
    for i in range(len(x_idx)):
        if fin_ids[i] != init_ids[i] and g_fin[i] < g_init[i] - 1e-9:
            improved_cnt += 1
            pct = (g_fin[i] - g_init[i]) / max(g_init[i], 1e-9) * 100.0
            ax.annotate(f"★\n{pct:+.1f}%", (x_idx[i] + w / 2, g_fin[i]), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.4, color="#9a3412", fontweight="bold")
        elif fin_ids[i] != init_ids[i]:
            ax.annotate("★", (x_idx[i] + w / 2, g_fin[i]), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color="#9a3412")

    ax.set_xticks(x_idx)
    ax.set_xticklabels(d_labels, fontsize=7.6)
    ax.set_ylim(0, float(max(np.max(g_init), np.max(g_fin))) * 1.26)
    ax.set_title(f"(b) MOEA/D 9-Direction Tchebycheff Loss ({improved_cnt}/9 Improved by EC)")
    ax.set_ylabel("Weighted Tchebycheff Distance $g_{tch}$ (Lower Better)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (c): Post-1,000 Official test_ds 2D KL Trade-off
    ax = axes[1, 0]
    skip_prefixes = ("teacher_", "base_clip", "weight_avg", "plain_kd_k", "ot_seed_", "voronoi_0step", "hybrid_ot_0step", "sphere_ot_0step", "v1ref_", "raw_D_S0")
    final_models = [
        (k, v)
        for k, v in official.items()
        if "accuracy" not in v and not any(k.startswith(p) for p in skip_prefixes) and "0step" not in k.lower()
    ]
    pts_c = [
        (_group_mean_kl(v, NAT_GROUP), _group_mean_kl(v, SDL_GROUP), k, float(np.mean([v[t]["student_accuracy"] for t in tasks])) * 100.0)
        for k, v in final_models
    ]

    def _style_for_key(k: str) -> Tuple[str, str, str, int]:
        kl = k.lower()
        if "plain" in kl:
            return ("#475569", "D", "Plain-KD", 88)
        if "hybrid" in kl or (mode == "k2560" and "ot-kd_s0" in kl):
            return ("#059669", "P", "Hybrid-OT-KD (param_ref)", 110)
        if "voronoi" in kl:
            return ("#64748b", "s", "v1 Voronoi (τ=0)", 72)
        if is_v2 and "final_v2_" in kl:
            base_id = k.replace("final_v2_", "").replace("_3072", "")
            if base_id.startswith("G"):
                return ("#ea580c", "^", "Spherical-OT + EC (0% param_ref)", 92)
            if base_id == "S00_Bal":
                return ("#7c3aed", "*", "Spherical-OT (S00_Bal)", 135)
            return ("#2563eb", "o", "Multi-Pref Spherical-OT", 78)
        return ("#94a3b8", "s", "v1 Ref", 68)

    seen_leg = set()
    for x, y, k, _acc in pts_c:
        clr, mrk, grp, sz = _style_for_key(k)
        ax.scatter([x], [y], s=sz, c=clr, marker=mrk, edgecolors="white", linewidths=0.7, label=(grp if grp not in seen_leg else None), zorder=4)
        seen_leg.add(grp)

    nd_c = _pareto_2d_min([(p[0], p[1], p[2]) for p in pts_c])
    if len(nd_c) >= 2:
        ax.plot([p[0] for p in nd_c], [p[1] for p in nd_c], "--", color="#dc2626", lw=1.25, alpha=0.8, label="Official test 2D Pareto front", zorder=3)

    if pts_c:
        xs_c = [p[0] for p in pts_c]
        ys_c = [p[1] for p in pts_c]
        px_c = max((max(xs_c) - min(xs_c)) * 0.16, 0.01)
        py_c = max((max(ys_c) - min(ys_c)) * 0.22, 0.008)
        ax.set_xlim(min(xs_c) - px_c, max(xs_c) + px_c)
        ax.set_ylim(min(ys_c) - py_c, max(ys_c) + py_c)
        ann_c = [(x, y, f"{_short_model_label(k)} ({m_acc:.2f}%)", _style_for_key(k)[0]) for x, y, k, m_acc in sorted(pts_c, key=lambda p: -p[3])]
        _deoverlap_annotations(ax, ann_c, fontsize=6.3, max_labels=10)

    ax.set_title("(c) Post-1,000 Official test_ds (90,133 imgs) 2D KL Trade-off")
    ax.set_xlabel("Natural / Scene / Texture Mean Test KL\n(Cars, DTD, SUN397)")
    ax.set_ylabel("Sign / Digit / Landcover Mean Test KL\n(MNIST, EuroSAT, GTSRB, RESISC45, SVHN)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (d): Per-Task Official test_ds Accuracy Gap vs. Teachers
    ax = axes[1, 1]
    t_accs = np.array([official[f"teacher_{t}"]["accuracy"] * 100.0 for t in tasks])
    x_t = np.arange(len(tasks))

    def _find_key(pred: Any) -> Optional[str]:
        for k, _ in final_models:
            if pred(k):
                return k
        return None

    picked: List[Tuple[str, str, str, str]] = []
    kp = _find_key(lambda k: "plain" in k.lower())
    if kp:
        picked.append((kp, "Plain-KD", "#475569", "D"))
    kh = _find_key(lambda k: "hybrid" in k.lower())
    if kh:
        picked.append((kh, "Hybrid-OT-KD (param_ref)", "#059669", "P"))
    kv1 = _find_key(lambda k: "final_sphere-ot_s0" in k.lower())
    if kv1:
        picked.append((kv1, "v1 Sphere-OT (S0)", "#94a3b8", "s"))
    kv2_s0 = _find_key(lambda k: k == "final_v2_S00_Bal_3072")
    if kv2_s0:
        picked.append((kv2_s0, "Spherical-OT (S00_Bal)", "#7c3aed", "*"))
    ot_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if k.startswith("final_v2_") and not k.replace("final_v2_", "").startswith("G")]
    if ot_c:
        b_ot = max(ot_c, key=lambda p: p[1])[0]
        if b_ot != kv2_s0:
            picked.append((b_ot, f"Best MP-Spherical-OT ({_short_model_label(b_ot)})", "#2563eb", "o"))
    ec_c = [(k, np.mean([v[t]["student_accuracy"] for t in tasks])) for k, v in final_models if k.startswith("final_v2_G")]
    if ec_c:
        b_ec = max(ec_c, key=lambda p: p[1])[0]
        picked.append((b_ec, f"Best Spherical-OT+EC ({_short_model_label(b_ec)})", "#ea580c", "^"))

    ax.axhline(0.0, color="#0f172a", lw=0.9, alpha=0.5, label="Individual Teacher (0.0 pp)")
    kd_mins: List[float] = []
    for key, lbl, clr, mrk in picked:
        s_accs = np.array([official[key][t]["student_accuracy"] * 100.0 for t in tasks])
        diffs = s_accs - t_accs
        kd_mins.extend(diffs.tolist())
        ax.plot(x_t, diffs, "-", color=clr, marker=mrk, ms=5.8, lw=1.7, label=f"{lbl} ({float(np.mean(s_accs)):.2f}%)", alpha=0.92, zorder=4)

    ax.set_xticks(x_t)
    ax.set_xticklabels([f"{TASK_SHORT_LABELS.get(t, t)}\n({t_accs[i]:.1f}%)" for i, t in enumerate(tasks)], fontsize=7.6)
    ax.set_ylabel("Accuracy Gap vs. Own Teacher (pp)")
    ax.set_title("(d) Per-Task Official test_ds Accuracy Gap vs. 8 Teachers")
    if kd_mins:
        ax.set_ylim(max(min(kd_mins) - 1.8, -16.0), 1.6)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_path}", flush=True)
    return out_path


# --- 3. Zero-Cost Intermediate Distillation Step Rank-Consistency Audit ---

def _mean_finite(xs: Sequence[float]) -> float:
    vals = [v for v in xs if not math.isnan(v)]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _rankdata_stdlib(a: Sequence[float]) -> List[float]:
    n = len(a)
    order = sorted(range(n), key=lambda i: a[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 3:
        return float("nan")
    rx, ry = _rankdata_stdlib(x), _rankdata_stdlib(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    dx = [v - mx for v in rx]
    dy = [v - my for v in ry]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return (sum(a * b for a, b in zip(dx, dy)) / denom) if denom > 0.0 else float("nan")


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 3:
        return float("nan")
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                tx += 1
                ty += 1
            elif dx == 0.0:
                tx += 1
            elif dy == 0.0:
                ty += 1
            elif dx * dy > 0.0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return ((conc - disc) / denom) if denom > 0.0 else float("nan")


def _extract_runs_from_report(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    runs: Dict[str, Dict[str, Any]] = {}
    r = report.get("runs", {})
    for k in ("Plain-KD", "Hybrid-OT-KD", "Sphere-Voronoi-KD", "Sphere-OT-KD"):
        if k in r and isinstance(r[k], dict) and "id" in r[k]:
            runs[r[k]["id"]] = r[k]
    for grp in ("Multi-Pref-Sphere-OT-KD", "Sphere-OT-EC-KD", "Multi-Pref-Sphere-OT-v2", "Sphere-OT-EC-v2"):
        if grp in r and isinstance(r[grp], dict):
            for _label, entry in r[grp].items():
                runs[entry["id"]] = entry
    return runs


def _map_id_to_test_key(cid: str, official: Dict[str, Any]) -> Optional[str]:
    candidates = {
        "Plain-KD": ["final_Plain-KD_3072"],
        "Hybrid-OT_3072": ["final_Hybrid-OT-KD_3072"],
        "Sphere-Voronoi": ["final_Sphere-Voronoi_3072"],
        "S0_Bal": ["final_Sphere-OT_S0_3072"],
    }.get(cid, [f"final_v2_{cid}_3072", f"final_{cid}_3072"])
    for k in candidates:
        if k in official:
            return k
    return None


def _compute_subset_rank_stats(
    runs: Dict[str, Dict[str, Any]],
    subset_ids: List[str],
    tasks: List[str],
    official: Dict[str, Any],
    final_step: int = 1000,
) -> Dict[str, Any]:
    by_step: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = {}
    for cid in subset_ids:
        by_step[cid] = {int(c["step"]): c["val"] for c in runs[cid]["curve"] if "val" in c}

    eval_steps = sorted({st for cid in subset_ids for st in by_step[cid].keys() if st < final_step})
    out: Dict[str, Any] = {"n_models": len(subset_ids), "model_ids": subset_ids, "steps": {}}

    for st in eval_steps:
        valid = [cid for cid in subset_ids if st in by_step[cid] and final_step in by_step[cid]]
        if len(valid) < 3:
            continue
        x_loss_m = [_mean_finite([by_step[c][st][t]["kd_loss"] for t in tasks]) for c in valid]
        y_loss_m = [_mean_finite([by_step[c][final_step][t]["kd_loss"] for t in tasks]) for c in valid]
        x_acc_m = [_mean_finite([by_step[c][st][t]["acc"] for t in tasks]) for c in valid]
        y_acc_m = [_mean_finite([by_step[c][final_step][t]["acc"] for t in tasks]) for c in valid]

        per_task_rho_loss = {
            t: round(spearman_rho([float(by_step[c][st][t]["kd_loss"]) for c in valid], [float(by_step[c][final_step][t]["kd_loss"]) for c in valid]), 4)
            for t in tasks
        }
        per_task_rho_acc = {
            t: round(spearman_rho([float(by_step[c][st][t]["acc"]) for c in valid], [float(by_step[c][final_step][t]["acc"]) for c in valid]), 4)
            for t in tasks
        }

        test_valid = [(c, _map_id_to_test_key(c, official)) for c in valid]
        test_valid = [(c, tk) for c, tk in test_valid if tk is not None]
        test_stats: Dict[str, Any] = {}
        if len(test_valid) >= 3:
            xt_l = [_mean_finite([by_step[c][st][t]["kd_loss"] for t in tasks]) for c, _ in test_valid]
            yt_kl = [_mean_finite([official[tk][t]["kl_teacher_to_student"] for t in tasks]) for _, tk in test_valid]
            xt_a = [_mean_finite([by_step[c][st][t]["acc"] for t in tasks]) for c, _ in test_valid]
            yt_a = [_mean_finite([official[tk][t]["student_accuracy"] for t in tasks]) for _, tk in test_valid]
            test_stats = {
                "mean_loss_vs_test_kl_spearman": round(spearman_rho(xt_l, yt_kl), 4),
                "mean_loss_vs_test_kl_kendall": round(kendall_tau_b(xt_l, yt_kl), 4),
                "mean_acc_vs_test_acc_spearman": round(spearman_rho(xt_a, yt_a), 4),
                "mean_acc_vs_test_acc_kendall": round(kendall_tau_b(xt_a, yt_a), 4),
            }

        out["steps"][str(st)] = {
            "n_valid": len(valid),
            "val_final_mean_loss_spearman": round(spearman_rho(x_loss_m, y_loss_m), 4),
            "val_final_mean_loss_kendall": round(kendall_tau_b(x_loss_m, y_loss_m), 4),
            "val_final_mean_acc_spearman": round(spearman_rho(x_acc_m, y_acc_m), 4),
            "val_final_mean_acc_kendall": round(kendall_tau_b(x_acc_m, y_acc_m), 4),
            "val_final_per_task_loss_spearman_mean": round(_mean_finite(list(per_task_rho_loss.values())), 4),
            "val_final_per_task_acc_spearman_mean": round(_mean_finite(list(per_task_rho_acc.values())), 4),
            "val_final_per_task_loss_spearman": per_task_rho_loss,
            "val_final_per_task_acc_spearman": per_task_rho_acc,
            "official_test": test_stats,
        }
    return out


def audit_distillation_rank_consistency(report: Dict[str, Any], source_name: str, out_path: Path) -> Dict[str, Any]:
    """Audits Spearman & Kendall rank correlation between intermediate steps and final 1,000-step / test performance."""
    tasks = list(report["tasks"])
    official = report.get("official_test_ds", {})
    final_step = int(report.get("total_steps", 1000))
    runs = _extract_runs_from_report(report)
    all_ids = sorted(runs.keys())
    sp_ids = [cid for cid in all_ids if cid not in ("Plain-KD", "Hybrid-OT_3072")]

    audit = {
        "source_report": source_name,
        "tasks": tasks,
        "all_runs": _compute_subset_rank_stats(runs, all_ids, tasks, official, final_step=final_step),
        "spherical_runs": _compute_subset_rank_stats(runs, sp_ids, tasks, official, final_step=final_step),
    }
    atomic_write_json(out_path, audit)
    print(f"[SAVED] {out_path}", flush=True)
    return audit


def run_pareto_and_rank_analysis(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    report_path_override: Optional[str] = None,
    pareto_fig_override: Optional[str] = None,
    rank_audit_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Top-level post-evaluation analysis (`main.py analyze-pareto`)."""
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    out_dir = cfg.fusion_output_dir(eff_version)
    rep_p = Path(report_path_override) if report_path_override else (out_dir / "stage3_8task_k3072_sphere_ot_v2_ec400_report.json")
    if not rep_p.exists():
        raise FileNotFoundError(
            f"Final Stage 4 report not found at {rep_p}. Run `python main.py evaluate-testset` first."
        )
    rep = json.loads(rep_p.read_text(encoding="utf-8"))

    fig_out = Path(pareto_fig_override) if pareto_fig_override else (rep_p.parent / "stage4_8task_k3072_pareto_front.png")
    audit_out = Path(rank_audit_override) if rank_audit_override else (rep_p.parent / "stage4_8task_step_rank_audit.json")

    mode = "k3072_v2" if "seeds_q400" in rep else ("k3072_v1" if rep.get("k_student") == 3072 else "k2560")
    plot_pareto_analysis_figure(rep, fig_out, mode=mode)
    audit = audit_distillation_rank_consistency(rep, str(rep_p), audit_out)
    return {"pareto_figure": str(fig_out), "rank_audit_json": str(audit_out), "models_audited": audit["all_runs"]["n_models"]}
