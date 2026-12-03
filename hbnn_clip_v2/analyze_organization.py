import itertools
import json
import math
import os
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, load_clip_and_heads, load_4task_datasets, evaluate_task
from hypernet import HBNNHyperNetwork
from hbnn_layers import lorentz_exp_o
from vit_wrapper import FrozenCLIPViTWithDelta


def lorentz_geodesic_dist_matrix(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """
    Pairwise Lorentz geodesic distance for tangent vectors v [N, d] mapped via Exp_o^c.
    Uses cancellation-free 2 * asinh(0.5 * sqrt(-<y_a - y_b, y_a - y_b>_L)) identity:
      -<y_a - y_b, y_a - y_b>_L = ||s_a - s_b||^2 - (y0_a - y0_b)^2 >= 0? Wait:
      In Minkowski signature (-, +, ..., +), y_a, y_b on hyperboloid satisfy:
      <y_a, y_b>_L = -y0_a y0_b + <s_a, s_b>, and d = arcosh(-c <y_a, y_b>_L) / sqrt(c).
      Let delta = s_a - s_b, y0_diff = (||s_a||^2 - ||s_b||^2) / (y0_a + y0_b).
      Then -2 - 2 c <y_a, y_b>_L = c (||s_a - s_b||^2 - y0_diff^2),
      so d = 2 * asinh(0.5 * sqrt(c * max(0, ||s_a - s_b||^2 - y0_diff^2))) / sqrt(c).
    Zero cancellation at small distances!
    """
    s, _ = lorentz_exp_o(v, c=c)  # [N, d]
    s_sq = (s * s).sum(dim=-1, keepdim=True)  # [N, 1]
    y0 = torch.sqrt(1.0 / c + s_sq)  # [N, 1]
    diff_s_sq = ((s.unsqueeze(1) - s.unsqueeze(0)) ** 2).sum(dim=-1)  # [N, N]
    y0_diff = (s_sq - s_sq.t()) / (y0 + y0.t())  # [N, N]
    chord_sq = (c * (diff_s_sq - y0_diff * y0_diff)).clamp_min(0.0)
    return 2.0 * torch.arcsinh(0.5 * torch.sqrt(chord_sq)) / math.sqrt(c)


def load_hyper_from_ckpt(ckpt_path: str, clip_visual, device: torch.device) -> Tuple[HBNNHyperNetwork, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    hyper = HBNNHyperNetwork(
        clip_visual,
        num_tasks=len(TASKS_4),
        num_states=args.get("num_states", 8),
        ctrl_dim=16,
        bfc_hidden_dim=128,
        carrier_hidden_dim=args.get("carrier_hidden", 256),
        geometry=args["geometry"],
        c=1.0,
        r_max=6.0,
    ).to(device)
    hyper.load_state_dict(ckpt["hyper_state"])
    hyper.eval()
    return hyper, ckpt


@torch.no_grad()
def analyze_model(
    name: str,
    ckpt_path: str,
    wrapper: FrozenCLIPViTWithDelta,
    heads: Dict[str, object],
    datasets_dict: Dict[str, object],
    ref_images: torch.Tensor,
    ref_base_psi: torch.Tensor,
    device: torch.device,
) -> Dict:
    print(f"\n================ Analyzing {name} ({ckpt_path}) ================")
    hyper, ckpt = load_hyper_from_ckpt(ckpt_path, wrapper.visual, device)
    K = hyper.K
    T = len(TASKS_4)

    # 1. Exact FP32 merged accuracy, CE, and per-layer eta
    fp32_eval = {}
    eta_by_task = {}
    full_deltas = {}
    for t_idx, task in enumerate(TASKS_4):
        dW1, dW2, info = hyper.forward_task_deltas(t_idx)
        full_deltas[task] = (dW1, dW2)
        ev = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, dW1, dW2, use_bf16=False)
        fp32_eval[task] = ev
        eta_by_task[task] = [float(x) for x in info["eta_layer"].tolist()]
        print(f"  [FP32 Eval] {task:8s}: Acc={ev['acc']:.2f}%, CE={ev['ce']:.4f}, eta={[round(x,4) for x in eta_by_task[task]]}")

    # 2. Control-space & BFC geometry across all 32 states
    all_v = torch.cat([hyper.controls[t].detach().float() for t in range(T)], dim=0)  # [32, 16]
    u_all, bfc_diag = hyper.capability_net(all_v)
    v_zero = torch.zeros((1, hyper.ctrl_dim), device=device, dtype=torch.float32)
    u_zero, _ = hyper.capability_net(v_zero)
    du_all = u_all - u_zero  # [32, 128]

    r_ctrl = bfc_diag["r_ctrl"].view(T, K).cpu()
    r_bfc1 = bfc_diag["r_bfc1"].view(T, K).cpu()
    r_bfc2 = bfc_diag["r_bfc2"].view(T, K).cpu()

    if hyper.geometry == "hyperbolic":
        dist_mat = lorentz_geodesic_dist_matrix(all_v, c=hyper.c).cpu()
    else:
        dist_mat = torch.cdist(all_v, all_v, p=2).cpu()

    v_unit = F.normalize(all_v, p=2, dim=-1, eps=1e-8)
    ang_cos = (v_unit @ v_unit.t()).cpu()

    # Intra-task vs inter-task geometry stats
    intra_dists, inter_dists = [], []
    intra_cos, inter_cos = [], []
    pair_task_cos = {f"{TASKS_4[a]}-{TASKS_4[b]}": [] for a in range(T) for b in range(a, T)}
    pair_task_dist = {f"{TASKS_4[a]}-{TASKS_4[b]}": [] for a in range(T) for b in range(a, T)}
    for i in range(T * K):
        ti = i // K
        for j in range(i + 1, T * K):
            tj = j // K
            d_ij = float(dist_mat[i, j].item())
            c_ij = float(ang_cos[i, j].item())
            a, b = min(ti, tj), max(ti, tj)
            pair_task_cos[f"{TASKS_4[a]}-{TASKS_4[b]}"].append(c_ij)
            pair_task_dist[f"{TASKS_4[a]}-{TASKS_4[b]}"].append(d_ij)
            if ti == tj:
                intra_dists.append(d_ij)
                intra_cos.append(c_ij)
            else:
                inter_dists.append(d_ij)
                inter_cos.append(c_ij)

    geom_summary = {
        "r_ctrl_mean_per_task": {TASKS_4[t]: float(r_ctrl[t].mean().item()) for t in range(T)},
        "r_ctrl_per_state": {TASKS_4[t]: [round(float(x), 4) for x in r_ctrl[t].tolist()] for t in range(T)},
        "r_bfc1_mean_per_task": {TASKS_4[t]: float(r_bfc1[t].mean().item()) for t in range(T)},
        "r_bfc2_mean_per_task": {TASKS_4[t]: float(r_bfc2[t].mean().item()) for t in range(T)},
        "intra_task_dist_mean": sum(intra_dists) / len(intra_dists),
        "inter_task_dist_mean": sum(inter_dists) / len(inter_dists),
        "intra_task_ang_cos_mean": sum(intra_cos) / len(intra_cos),
        "inter_task_ang_cos_mean": sum(inter_cos) / len(inter_cos),
        "pair_task_ang_cos_mean": {k: sum(v) / len(v) for k, v in pair_task_cos.items()},
        "pair_task_dist_mean": {k: sum(v) / len(v) for k, v in pair_task_dist.items()},
    }
    print(
        f"  [Geom] r_ctrl mean={ {k: round(v,3) for k,v in geom_summary['r_ctrl_mean_per_task'].items()} }, "
        f"r_bfc2 mean={ {k: round(v,3) for k,v in geom_summary['r_bfc2_mean_per_task'].items()} }"
    )
    print(
        f"  [Geom] intra_dist={geom_summary['intra_task_dist_mean']:.3f}, inter_dist={geom_summary['inter_task_dist_mean']:.3f}, "
        f"intra_cos={geom_summary['intra_task_ang_cos_mean']:.3f}, inter_cos={geom_summary['inter_task_ang_cos_mean']:.3f}"
    )

    # 3. 4x128 Task-Channel Sharing Structure (A_tj)
    _, a_mat = hyper.shared_regularizer()  # [4, 128]
    a_cpu = a_mat.cpu()
    # Subtract eps baseline floor (~1e-4) and define active threshold
    a_max = float(a_cpu.max().item())
    a_mean = float(a_cpu.mean().item())
    thresh = max(0.05 * a_max, 0.10 * a_mean, 1e-3)
    active = a_cpu > thresh  # [4, 128] bool

    subset_counts = {}
    for mask_bits in itertools.product([0, 1], repeat=T):
        n_active = sum(mask_bits)
        label = "DEAD" if n_active == 0 else "+".join(TASKS_4[t] for t in range(T) if mask_bits[t])
        match = torch.ones(a_cpu.shape[1], dtype=torch.bool)
        for t in range(T):
            match &= (active[t] == bool(mask_bits[t]))
        subset_counts[label] = int(match.sum().item())

    # Task pairwise cosine similarity over 128-channel A_t
    a_unit = F.normalize(a_cpu, p=2, dim=-1, eps=1e-8)
    a_cos_mat = (a_unit @ a_unit.t()).tolist()

    # Effective number of channels per task (participation ratio)
    channel_pr_per_task = {}
    for t_idx, task in enumerate(TASKS_4):
        p = (a_cpu[t_idx] ** 2) / ((a_cpu[t_idx] ** 2).sum() + 1e-12)
        channel_pr_per_task[task] = float((1.0 / (p ** 2).sum().clamp_min(1e-12)).item())

    n_dead = subset_counts["DEAD"]
    n_univ = subset_counts["+".join(TASKS_4)]
    n_exclusive = sum(subset_counts[t] for t in TASKS_4)
    n_2or3 = 128 - n_dead - n_univ - n_exclusive
    channel_summary = {
        "threshold": thresh,
        "a_max": a_max,
        "a_mean": a_mean,
        "dead_channels": n_dead,
        "universal_4task_channels": n_univ,
        "shared_2or3_channels": n_2or3,
        "exclusive_1task_channels": n_exclusive,
        "subset_counts": subset_counts,
        "channel_pr_per_task": channel_pr_per_task,
        "task_channel_cos_matrix": {
            TASKS_4[i]: {TASKS_4[j]: round(a_cos_mat[i][j], 4) for j in range(T)}
            for i in range(T)
        },
        "A_matrix": a_cpu.tolist(),
    }
    print(
        f"  [Channels thresh={thresh:.4f}] dead={n_dead}/128, 4-task={n_univ}, 2or3-task={n_2or3}, "
        f"exclusive={n_exclusive} ({ {t: subset_counts[t] for t in TASKS_4} })"
    )

    # 4. Leave-One-State-Out (LOSO) & Per-State Functional Deltas
    loso_results = {task: [] for task in TASKS_4}
    state_psis = []  # [32, N_ref * 512]
    state_psi_per_task_norm = []  # [32, 4] (norm of delta_psi on each task's 32 ref images)

    for t_idx, task in enumerate(TASKS_4):
        full_dW1, full_dW2 = full_deltas[task]
        base_ev = fp32_eval[task]
        for k in range(K):
            dk1, dk2 = hyper.forward_single_state_delta(t_idx, k)
            ev_minus = evaluate_task(
                wrapper, heads[task], datasets_dict[task].test_loader, device,
                full_dW1 - dk1, full_dW2 - dk2, use_bf16=False
            )
            d_acc = ev_minus["acc"] - base_ev["acc"]
            d_ce = ev_minus["ce"] - base_ev["ce"]
            dk_rel = float(
                (torch.sqrt((dk1 ** 2).sum() + (dk2 ** 2).sum()) /
                 torch.sqrt((hyper.w1_base_norms ** 2).sum() + (hyper.w2_base_norms ** 2).sum())).item()
            )
            loso_results[task].append({
                "k": k,
                "r_ctrl": float(r_ctrl[t_idx, k].item()),
                "r_bfc2": float(r_bfc2[t_idx, k].item()),
                "delta_rel_norm": dk_rel,
                "acc_without_k": ev_minus["acc"],
                "delta_acc": d_acc,
                "delta_ce": d_ce,
            })

            # Functional output delta on 128 shared reference images
            feats_k = wrapper(ref_images, dk1, dk2, use_bf16=False)
            psi_k = F.normalize(feats_k, p=2, dim=-1)
            d_psi = psi_k - ref_base_psi  # [128, 512]
            state_psis.append(d_psi.reshape(-1).cpu())
            # 32 images per task
            per_t_norms = [float(torch.linalg.norm(d_psi[ti * 32 : (ti + 1) * 32]).item()) for ti in range(T)]
            state_psi_per_task_norm.append(per_t_norms)

    psi_mat = torch.stack(state_psis, dim=0)  # [32, 128*512]
    psi_unit = F.normalize(psi_mat, p=2, dim=-1, eps=1e-8)
    psi_cos = (psi_unit @ psi_unit.t())

    # Summarize LOSO active states and functional cosine similarities
    loso_summary = {}
    for task in TASKS_4:
        items = loso_results[task]
        n_essential_acc = sum(1 for x in items if x["delta_acc"] <= -0.25)
        n_essential_ce = sum(1 for x in items if x["delta_ce"] >= 0.01)
        max_ce_drop = max(x["delta_ce"] for x in items)
        loso_summary[task] = {
            "n_essential_acc_0.25pp": n_essential_acc,
            "n_essential_ce_0.01": n_essential_ce,
            "max_loso_delta_ce": max_ce_drop,
        }
        print(
            f"  [LOSO {task:8s}] essential(dAcc<=-0.25pp)={n_essential_acc}/8, "
            f"essential(dCE>=0.01)={n_essential_ce}/8, max_dCE={max_ce_drop:.4f}"
        )

    # Functional similarity vs geometric/channel alignment
    intra_psi_cos, inter_psi_cos = [], []
    # Also check correlation between state functional cos and control angular cos across inter-task pairs
    inter_ang_list, inter_psi_list = [], []
    # Also check correlation between r_ctrl and own-task functional specificity ratio
    r_list, own_spec_list, dce_list = [], [], []
    for i in range(T * K):
        ti, ki = i // K, i % K
        tot_norm_sq = sum(x * x for x in state_psi_per_task_norm[i]) + 1e-12
        own_frac = (state_psi_per_task_norm[i][ti] ** 2) / tot_norm_sq
        r_list.append(float(r_ctrl[ti, ki].item()))
        own_spec_list.append(own_frac)
        dce_list.append(loso_results[TASKS_4[ti]][ki]["delta_ce"])
        for j in range(i + 1, T * K):
            tj = j // K
            pc = float(psi_cos[i, j].item())
            if ti == tj:
                intra_psi_cos.append(pc)
            else:
                inter_psi_cos.append(pc)
                inter_ang_list.append(float(ang_cos[i, j].item()))
                inter_psi_list.append(pc)

    def pearson(xs, ys):
        if len(xs) < 3:
            return 0.0
        xt = torch.tensor(xs, dtype=torch.float64)
        yt = torch.tensor(ys, dtype=torch.float64)
        xt = xt - xt.mean()
        yt = yt - yt.mean()
        denom = torch.sqrt((xt * xt).sum() * (yt * yt).sum()).item()
        return float((xt * yt).sum().item() / denom) if denom > 1e-12 else 0.0

    # Pairwise inter-task mean functional cos
    pair_task_psi_cos = {f"{TASKS_4[a]}-{TASKS_4[b]}": [] for a in range(T) for b in range(a, T)}
    for i in range(T * K):
        ti = i // K
        for j in range(i + 1, T * K):
            tj = j // K
            a, b = min(ti, tj), max(ti, tj)
            pair_task_psi_cos[f"{TASKS_4[a]}-{TASKS_4[b]}"].append(float(psi_cos[i, j].item()))

    func_summary = {
        "intra_state_psi_cos_mean": sum(intra_psi_cos) / len(intra_psi_cos),
        "inter_state_psi_cos_mean": sum(inter_psi_cos) / len(inter_psi_cos),
        "corr_inter_ang_vs_psi_cos": pearson(inter_ang_list, inter_psi_list),
        "corr_r_ctrl_vs_own_task_spec": pearson(r_list, own_spec_list),
        "corr_r_ctrl_vs_loso_dce": pearson(r_list, dce_list),
        "pair_task_psi_cos_mean": {k: sum(v) / len(v) for k, v in pair_task_psi_cos.items()},
    }
    print(
        f"  [Func] intra_psi_cos={func_summary['intra_state_psi_cos_mean']:.3f}, "
        f"inter_psi_cos={func_summary['inter_state_psi_cos_mean']:.3f}, "
        f"corr(ang, psi_cos)={func_summary['corr_inter_ang_vs_psi_cos']:.3f}, "
        f"corr(r, spec)={func_summary['corr_r_ctrl_vs_own_task_spec']:.3f}"
    )

    return {
        "name": name,
        "ckpt_path": ckpt_path,
        "fp32_eval": fp32_eval,
        "eta_by_task": eta_by_task,
        "geom_summary": geom_summary,
        "channel_summary": channel_summary,
        "loso_summary": loso_summary,
        "loso_details": loso_results,
        "func_summary": func_summary,
    }


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    # Fixed 128-image unlabeled reference batch (32 per task from train split)
    ref_list = []
    for task in TASKS_4:
        imgs, _ = next(iter(datasets_dict[task].train_loader))
        ref_list.append(imgs[:32])
    ref_images = torch.cat(ref_list, dim=0).to(device)
    with torch.no_grad():
        ref_base_psi = F.normalize(wrapper(ref_images, None, None, use_bf16=False), p=2, dim=-1)

    candidates = [
        ("joint4_hyp_share_final", "checkpoints/joint4_hyp_share_final.pt"),
        ("joint4_euc_share_final", "checkpoints/joint4_euc_share_final.pt"),
        ("joint4_hyp_noshare_final", "checkpoints/joint4_hyp_noshare_final.pt"),
    ]

    all_reports = {}
    for name, path in candidates:
        if os.path.exists(path):
            rep = analyze_model(
                name, path, wrapper, heads, datasets_dict, ref_images, ref_base_psi, device
            )
            best_path = path.replace("_final.pt", "_best.pt")
            if os.path.exists(best_path):
                hyp_b, ck_b = load_hyper_from_ckpt(best_path, wrapper.visual, device)
                best_step = ck_b.get("step", -1)
                if best_step != 1500:
                    best_eval = {}
                    with torch.no_grad():
                        for t_idx, task in enumerate(TASKS_4):
                            dw1, dw2, _ = hyp_b.forward_task_deltas(t_idx)
                            best_eval[task] = evaluate_task(
                                wrapper, heads[task], datasets_dict[task].test_loader, device, dw1, dw2, use_bf16=False
                            )
                    rep["best_ckpt_step"] = best_step
                    rep["best_ckpt_fp32_eval"] = best_eval
                else:
                    rep["best_ckpt_step"] = best_step
                    rep["best_ckpt_fp32_eval"] = rep["fp32_eval"]
            all_reports[name] = rep

    with open("results/organization_analysis.json", "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)
    print("\nSaved organization analysis to results/organization_analysis.json")


if __name__ == "__main__":
    main()
