import json
import os
from typing import Dict
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, load_clip_and_heads, load_4task_datasets, evaluate_task
from hrpen_net import HRPENNetwork
from vit_wrapper import FrozenCLIPViTWithDelta


def load_hrpen_from_ckpt(ckpt_path: str, clip_visual, device: torch.device) -> HRPENNetwork:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    hrpen = HRPENNetwork(
        clip_visual,
        num_tasks=len(TASKS_4),
        geometry=args["geometry"],
        init_scale_s=args.get("init_scale_s", 0.30),
    ).to(device)
    hrpen.load_state_dict(ckpt["hrpen_state"])
    hrpen.eval()
    return hrpen


@torch.no_grad()
def analyze_run(
    name: str,
    geometry: str,
    wrapper: FrozenCLIPViTWithDelta,
    heads: Dict,
    datasets_dict: Dict,
    ref_images: torch.Tensor,
    ref_base_psi: torch.Tensor,
    device: torch.device,
) -> Dict:
    print(f"\n================ Analyzing {name} ({geometry}) ================")
    final_ckpt = f"checkpoints/{name}_final.pt"
    snap_ckpt = f"checkpoints/{name}_snapshots.pt"
    json_path = f"results/{name}.json"

    hrpen = load_hrpen_from_ckpt(final_ckpt, wrapper.visual, device)
    snaps = torch.load(snap_ckpt, map_location="cpu", weights_only=False)
    with open(json_path, encoding="utf-8") as f:
        run_json = json.load(f)

    final_step = max(snaps.keys())
    snap_final = snaps[final_step]

    # 1. Step-depth ablation: S=1 vs S=2 vs S=3 readout at final checkpoint
    depth_ablation = {}
    for stop_s in [1, 2, 3]:
        depth_ablation[f"S={stop_s}"] = {}
        for t_idx, task in enumerate(TASKS_4):
            dw1, dw2 = hrpen.forward_task_deltas_at_step(t_idx, stop_s)
            ev = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, dw1, dw2, use_bf16=False)
            depth_ablation[f"S={stop_s}"][task] = ev
        mean_s = sum(depth_ablation[f"S={stop_s}"][t]["acc"] for t in TASKS_4) / 4.0
        s_str = " ".join(f"{t}:{depth_ablation[f'S={stop_s}'][t]['acc']:.2f}%" for t in TASKS_4)
        print(f"  [Depth S={stop_s}] mean={mean_s:.2f}% | {s_str}")

    # 2. Cross-task displacement similarity & neuron-level overlap from final snapshot
    disp_R = torch.stack([snap_final["tasks"][t]["delta_R"].float() for t in TASKS_4], dim=0)  # [4, N, 32]
    disp_W = torch.stack([snap_final["tasks"][t]["delta_W"].float() for t in TASKS_4], dim=0)  # [4, N, 32]
    disp_R_flat = F.normalize(disp_R.reshape(4, -1), p=2, dim=-1)
    disp_W_flat = F.normalize(disp_W.reshape(4, -1), p=2, dim=-1)
    disp_R_cos = (disp_R_flat @ disp_R_flat.t()).tolist()
    disp_W_cos = (disp_W_flat @ disp_W_flat.t()).tolist()

    # Active-neuron overlap (neurons whose displacement norm exceeds 0.5 * median task displacement)
    norm_R = torch.linalg.norm(disp_R, dim=-1)  # [4, N]
    norm_W = torch.linalg.norm(disp_W, dim=-1)  # [4, N]
    norm_R_cos = (F.normalize(norm_R, p=2, dim=-1) @ F.normalize(norm_R, p=2, dim=-1).t()).tolist()
    norm_W_cos = (F.normalize(norm_W, p=2, dim=-1) @ F.normalize(norm_W, p=2, dim=-1).t()).tolist()

    # Dynamic k-NN neighbor graph Jaccard overlap at final evolution step (step s=2)
    jaccard_R = [[0.0] * 4 for _ in range(4)]
    jaccard_W = [[0.0] * 4 for _ in range(4)]
    nbr_R_tasks = [snap_final["tasks"][t]["edges"][-1]["nbr_R"][:, :16] for t in TASKS_4]
    nbr_W_tasks = [snap_final["tasks"][t]["edges"][-1]["nbr_W"][:, :16] for t in TASKS_4]
    for a in range(4):
        for b in range(a, 4):
            ov_r = (nbr_R_tasks[a].unsqueeze(2) == nbr_R_tasks[b].unsqueeze(1)).any(dim=-1).float().sum(dim=-1)
            j_r = float((ov_r / (32.0 - ov_r)).mean().item())
            ov_w = (nbr_W_tasks[a].unsqueeze(2) == nbr_W_tasks[b].unsqueeze(1)).any(dim=-1).float().sum(dim=-1)
            j_w = float((ov_w / (32.0 - ov_w)).mean().item())
            jaccard_R[a][b] = jaccard_R[b][a] = round(j_r, 4)
            jaccard_W[a][b] = jaccard_W[b][a] = round(j_w, 4)

    # 3. Functional output delta alignment, generated dW cosine, and task_cond geometry across the 4 tasks
    psis = []
    dw_vecs = []
    for t_idx, task in enumerate(TASKS_4):
        dw1, dw2, _ = hrpen.forward_task_deltas(t_idx)
        dw_flat = torch.cat([dw1.reshape(-1), dw2.reshape(-1)], dim=0).float()
        dw_vecs.append(F.normalize(dw_flat, p=2, dim=0).cpu())
        feats_t = wrapper(ref_images, dw1, dw2, use_bf16=False)
        psi_t = F.normalize(feats_t, p=2, dim=-1) - ref_base_psi
        psis.append(psi_t.reshape(-1).cpu())
    psi_mat = F.normalize(torch.stack(psis, dim=0), p=2, dim=-1)
    psi_cos = (psi_mat @ psi_mat.t()).tolist()
    dw_mat = torch.stack(dw_vecs, dim=0)
    dw_cos = (dw_mat @ dw_mat.t()).tolist()

    cond_mat = torch.stack([p.detach().float().cpu() for p in hrpen.task_conds], dim=0)
    task_cond_norms = {TASKS_4[i]: round(float(cond_mat[i].norm().item()), 4) for i in range(4)}
    cond_normed = F.normalize(cond_mat, p=2, dim=-1)
    task_cond_cos = (cond_normed @ cond_normed.t()).tolist()

    def _named_mat(mat):
        return {TASKS_4[i]: {TASKS_4[j]: round(mat[i][j], 4) for j in range(4)} for i in range(4)}

    print("  [Disp R cos] MNIST-SVHN:", round(disp_R_cos[1][2], 4), "DTD-EuroSAT:", round(disp_R_cos[0][3], 4))
    print("  [Jaccard R ] MNIST-SVHN:", jaccard_R[1][2], "DTD-EuroSAT:", jaccard_R[0][3])
    print("  [dW cos    ] MNIST-SVHN:", round(dw_cos[1][2], 4), "DTD-EuroSAT:", round(dw_cos[0][3], 4))
    print("  [Func Psi  ] MNIST-SVHN:", round(psi_cos[1][2], 4), "DTD-EuroSAT:", round(psi_cos[0][3], 4))

    return {
        "name": name,
        "geometry": geometry,
        "final_fp32_eval": run_json["final_fp32_eval"],
        "best_mean_acc": run_json["best_mean_acc"],
        "elapsed_sec": run_json["elapsed_sec"],
        "peak_vram_gb": run_json["peak_vram_gb"],
        "final_eta": run_json["step_logs"][-1]["eta"],
        "final_radii": run_json["step_logs"][-1]["radii"],
        "depth_ablation": depth_ablation,
        "task_cond_norms": task_cond_norms,
        "task_cond_cos": _named_mat(task_cond_cos),
        "disp_R_cos": _named_mat(disp_R_cos),
        "disp_W_cos": _named_mat(disp_W_cos),
        "norm_R_cos": _named_mat(norm_R_cos),
        "norm_W_cos": _named_mat(norm_W_cos),
        "jaccard_R_s2": _named_mat(jaccard_R),
        "jaccard_W_s2": _named_mat(jaccard_W),
        "dw_cos": _named_mat(dw_cos),
        "func_psi_cos": _named_mat(psi_cos),
        "diag_history": run_json["diag_history"],
    }


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(
        cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device
    )
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    ref_list = []
    for task in TASKS_4:
        imgs, _ = next(iter(datasets_dict[task].train_loader))
        ref_list.append(imgs[:32])
    ref_images = torch.cat(ref_list, dim=0).to(device)
    with torch.no_grad():
        ref_base_psi = F.normalize(wrapper(ref_images, None, None, use_bf16=False), p=2, dim=-1)

    report = {}
    for name, geom in [("joint4_hrpen_lor", "lorentz"), ("joint4_hrpen_euc", "euclidean")]:
        if os.path.exists(f"checkpoints/{name}_final.pt"):
            report[name] = analyze_run(
                name, geom, wrapper, heads, datasets_dict, ref_images, ref_base_psi, device
            )

    with open("results/hrpen_organization_analysis.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved results/hrpen_organization_analysis.json")


if __name__ == "__main__":
    main()
