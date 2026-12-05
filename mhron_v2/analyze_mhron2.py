import argparse
import json
import math
import os
from typing import Dict, List

import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, evaluate_task, load_4task_datasets, load_clip_and_heads
from mhron_net import MHRON2Net
from vit_wrapper import FrozenCLIPViTWithDelta


def load_mhron(ckpt_path: str, clip_visual, calib_imgs, device: torch.device) -> MHRON2Net:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    num_tasks = 1 if args["mode"] == "single_svhn" else len(TASKS_4)
    net = MHRON2Net(
        clip_visual,
        calib_images=calib_imgs,
        num_tasks=num_tasks,
        num_points=int(args.get("num_points", 4)),
        num_regions=int(args.get("num_regions", 32)),
        geometry=args["geometry"],
        use_native_stream=bool(args.get("use_native_stream", 1)),
        use_spatial_contrast=bool(args.get("use_spatial_contrast", 0)),
        use_cone=bool(args.get("use_cone", 1)),
        use_gromov=bool(args.get("use_gromov", 1)),
        use_qk=bool(args.get("use_qk", 1)),
        use_ov=bool(args.get("use_ov", 1)),
        use_res_routing=bool(args.get("use_res_routing", 1)),
        use_hier_loss=bool(args.get("use_hier_loss", 1)),
        nat_init_scale=float(args.get("nat_init_scale", 10.0)),
        perturb_std=float(args.get("perturb_std", 0.06)),
        use_checkpoint=False,
    ).to(device)
    net.load_state_dict(ckpt["mhron_state"])
    net.eval()
    return net


@torch.no_grad()
def tangent_jacobian_erank(net: MHRON2Net, task_id: int, eps: float = 1e-3) -> Dict:
    """Estimate 32d tangent-space Jacobian effective rank erank(J_F(z)) via central finite differences."""
    v_t = net.task_v[task_id].float()
    alphas = net.task_alphas(task_id)
    cols = []
    # Probe Jacobian wrt primary point (highest alpha * ||dW||) and mean over all 4 points
    p_main = int(torch.argmax(alphas).item())
    for dim_i in range(net.d):
        e_d = torch.zeros_like(v_t[p_main])
        e_d[dim_i] = eps
        v_plus = [v_t[k] + (e_d if k == p_main else 0.0) for k in range(v_t.shape[0])]
        v_minus = [v_t[k] - (e_d if k == p_main else 0.0) for k in range(v_t.shape[0])]
        d1p, d2p, _ = net.forward_capability_field(v_plus, alphas)
        d1m, d2m, _ = net.forward_capability_field(v_minus, alphas)
        col = torch.cat([(d1p - d1m).reshape(-1), (d2p - d2m).reshape(-1)], dim=0) / (2.0 * eps)
        cols.append(col[::16])  # deterministic 1/16 stride subsample (~2.3M -> ~147k dims) for fast SVD
    J = torch.stack(cols, dim=1)  # [M_sub, 32]
    svals = torch.linalg.svdvals(J)
    p = (svals ** 2) / (svals ** 2).sum().clamp_min(1e-16)
    ent = -torch.sum(p * torch.log(p.clamp_min(1e-16)))
    erank = float(torch.exp(ent).item())
    return {
        "primary_pt": p_main,
        "erank": round(erank, 2),
        "top5_svals": [round(float(x), 4) for x in svals[:5].tolist()],
        "s1_over_sum": round(float((svals[0] / svals.sum().clamp_min(1e-12)).item()), 4),
    }


@torch.no_grad()
def audit_soft_inclusion_dag(ent_in: torch.Tensor, ema_I: torch.Tensor) -> Dict:
    """Audit directedness, transitivity, and acyclicity of the Soft Directed Inclusion graph Ent(r' -> r) > 0."""
    R = ent_in.shape[0]
    pos = (ent_in > 0.0)
    pos.fill_diagonal_(False)
    n_edges = int(pos.sum().item())
    mutual = int((pos & pos.t()).sum().item()) // 2
    tri_tot = tri_ok = 0
    for i in range(R):
        for j in range(R):
            if i == j or not pos[i, j]:
                continue
            for k in range(R):
                if k == i or k == j or not pos[j, k]:
                    continue
                tri_tot += 1
                if pos[i, k]:
                    tri_ok += 1
    corr_hier = float(torch.corrcoef(torch.stack([ent_in[~torch.eye(R, dtype=torch.bool, device=ent_in.device)], ema_I[~torch.eye(R, dtype=torch.bool, device=ent_in.device)]]))[0, 1].item())
    return {
        "n_pos_edges": n_edges,
        "mutual_pairs": mutual,
        "transitivity_frac": round(tri_ok / max(tri_tot, 1), 4),
        "ent_vs_emaI_pearson": round(corr_hier, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    calib_list = []
    for t in TASKS_4:
        im, _ = next(iter(datasets_dict[t].train_loader))
        calib_list.append(im[:32])
    calib_imgs = torch.cat(calib_list, dim=0)

    models = (
        ["s1_mhron2_lor", "s1_mhron2_euc", "s1_mhron2_nocone", "s1_mhron2_noqk", "s1_mhron2_noov", "s1_mhron2_nores"]
        if args.stage == "stage1"
        else ["joint4_mhron2_lor", "joint4_mhron2_euc", "joint4_mhron2_nocone", "joint4_mhron2_noqk", "joint4_mhron2_noov", "joint4_mhron2_nores"]
    )
    out = {}
    for name in models:
        ckpt_p = f"checkpoints/{name}_final.pt"
        if not os.path.exists(ckpt_p):
            continue
        print(f"\n=== Analyzing {name} ===")
        net = load_mhron(ckpt_p, enc.model.visual, calib_imgs, device)
        run_json = json.load(open(f"results/{name}.json", encoding="utf-8"))
        with torch.no_grad():
            f, aR, aW = net.encode_neurons()
            reg_ctx = net.build_region_context(f, aR, aW)
            dag_audit = audit_soft_inclusion_dag(reg_ctx["ent_in"], net.ema_I)

        rec = {
            "final_fp32_eval": run_json["final_fp32_eval"],
            "best_mean_acc": run_json["best_mean_acc"],
            "elapsed_sec": run_json["elapsed_sec"],
            "peak_vram_gb": run_json["peak_vram_gb"],
            "dag_audit": dag_audit,
        }
        if args.stage == "stage2":
            rec["jacobian_erank"] = {t: tangent_jacobian_erank(net, idx) for idx, t in enumerate(TASKS_4)}
            with torch.no_grad():
                v_4, a_4 = [], []
                for idx_t in range(4):
                    v_4.extend([p for p in net.task_v[idx_t]])
                    a_4.extend([0.5 * a for a in net.task_alphas(idx_t)])
                dw1_4, dw2_4, _ = net.forward_capability_field(v_4, a_4)
            ev4 = {t: evaluate_task(wrapper, heads[t], datasets_dict[t].test_loader, device, dw1_4, dw2_4, use_bf16=False) for t in TASKS_4}
            rec["ec_4pt_scale05"] = {"mean": round(sum(ev4[t]["acc"] for t in TASKS_4) / 4.0, 2), "tasks": ev4}
            print(f"  [EC 4pt s0.5] mean={rec['ec_4pt_scale05']['mean']}% | dag={dag_audit} | erank={ {t: rec['jacobian_erank'][t]['erank'] for t in TASKS_4} }")
        out[name] = rec

    out_path = f"results/{args.stage}_mhron2_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
