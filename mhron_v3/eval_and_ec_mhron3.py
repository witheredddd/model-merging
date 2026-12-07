import argparse
import itertools
import json
import os
import torch

from data_and_heads import (
    TASKS_4,
    evaluate_task,
    load_4task_datasets,
    load_4task_test_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator
from vit_wrapper import FrozenCLIPViTWithDelta


def _eval_vec(wrapper, heads, ds_dict, device, dW1, dW2, use_bf16=False):
    out = {}
    for t in TASKS_4:
        out[t] = evaluate_task(wrapper, heads[t], ds_dict[t].test_loader, device, dW1, dW2, use_bf16=use_bf16)["acc"]
    out["mean"] = sum(out[t] for t in TASKS_4) / 4.0
    return out


@torch.no_grad()
def _export_equiv(wrapper, heads, test_dict, d1, d2, device):
    entry_flags = {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    per_task = {}
    try:
        for t in TASKS_4:
            imgs, _ = next(iter(test_dict[t].test_loader))
            imgs = imgs.to(device)
            f_split = wrapper(imgs, d1, d2, use_bf16=False)
            f_merged = wrapper.forward_merged_fp32(imgs, d1, d2)
            diff = (f_split - f_merged).float()
            max_abs = float(diff.abs().max().item())
            rel_l2 = float(
                (torch.linalg.norm(diff) / (torch.linalg.norm(f_merged.float()) + 1e-12)).item()
            )
            p_split = heads[t](f_split).argmax(dim=-1)
            p_merged = heads[t](f_merged).argmax(dim=-1)
            pred_agree = float((p_split == p_merged).float().mean().item())
            per_task[t] = {
                "max_abs": max_abs,
                "rel_l2": rel_l2,
                "pred_agree": pred_agree,
            }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
    return {
        "export_fp32_max_feat_diff": max(v["max_abs"] for v in per_task.values()),
        "export_fp32_rel_l2_diff": max(v["rel_l2"] for v in per_task.values()),
        "export_pred_agreement": min(v["pred_agree"] for v in per_task.values()),
        "export_equiv_per_task": per_task,
        "export_tf32_flags_at_entry": entry_flags,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--ckpt_select", choices=["last", "best", "given"], default="last")
    parser.add_argument("--save_prefix", type=str, required=True)
    parser.add_argument("--export_weights", type=int, default=1)
    args = parser.parse_args()

    requested = args.ckpt
    if args.ckpt_select == "last" and requested.endswith("_best.pt"):
        used_ckpt = requested[:-len("_best.pt")] + "_last.pt"
    elif args.ckpt_select == "best" and requested.endswith("_last.pt"):
        used_ckpt = requested[:-len("_last.pt")] + "_best.pt"
    else:
        used_ckpt = requested
    if not os.path.exists(used_ckpt):
        raise FileNotFoundError(
            f"Resolved checkpoint not found: {used_ckpt} (requested={requested}, ckpt_select={args.ckpt_select})"
        )

    device = torch.device("cuda")
    ckpt = torch.load(used_ckpt, map_location=device, weights_only=False)
    ckpt_step = int(ckpt["step"])
    print(f"[CkptSelect] select={args.ckpt_select} requested={requested} used={used_ckpt} step={ckpt_step}")
    margs = ckpt["args"]

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    test_dict = load_4task_test_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )

    net = MHRON3Net(
        enc.model.visual, calib, num_tasks=4,
        num_quad=margs["num_quad"], geometry=margs["geometry"],
        use_cone=bool(margs["use_cone"]), use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]), use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]), use_checkpoint=False,
    )
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    with torch.no_grad():
        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)

    # 1. Single-task & Direct 6 Pairs & 4-Task Joint Calling on Validation Split + Linear Delta Baseline (FP32)
    single_deltas = []
    single_val = {}
    single_test = {}
    for tid, t in enumerate(TASKS_4):
        with torch.no_grad():
            d1, d2, _ = net.forward_ec_deltas_with_ctx([1.0 if k == tid else 0.0 for k in range(4)], f_ctx, pR_ctx, pW_ctx, geo_ctx)
        single_deltas.append((d1, d2))
        single_val[t] = evaluate_task(wrapper, heads[t], val_dict[t].test_loader, device, d1, d2, use_bf16=False)["acc"]
        single_test[t] = evaluate_task(wrapper, heads[t], test_dict[t].test_loader, device, d1, d2, use_bf16=False)["acc"]

    pairs_val = {}
    for i, j in itertools.combinations(range(4), 2):
        al = [0.0] * 4
        al[i], al[j] = 1.0, 1.0
        d1_f, d2_f, _ = net.forward_ec_deltas_with_ctx(al, f_ctx, pR_ctx, pW_ctx, geo_ctx)
        res_f = _eval_vec(wrapper, heads, val_dict, device, d1_f, d2_f, use_bf16=False)
        d1_lin = single_deltas[i][0] + single_deltas[j][0]
        d2_lin = single_deltas[i][1] + single_deltas[j][1]
        res_lin = _eval_vec(wrapper, heads, val_dict, device, d1_lin, d2_lin, use_bf16=False)
        pairs_val[f"{TASKS_4[i]}+{TASKS_4[j]}"] = {
            "calling_mean_pair": 0.5 * (res_f[TASKS_4[i]] + res_f[TASKS_4[j]]),
            "linear_mean_pair": 0.5 * (res_lin[TASKS_4[i]] + res_lin[TASKS_4[j]]),
            "calling_all4_mean": res_f["mean"],
            "linear_all4_mean": res_lin["mean"],
            "calling_detail": res_f,
            "linear_detail": res_lin,
        }

    # Direct equal 4-task union (1,1,1,1) vs linear sum (FP32)
    d1_u, d2_u, _ = net.forward_ec_deltas_with_ctx([1.0, 1.0, 1.0, 1.0], f_ctx, pR_ctx, pW_ctx, geo_ctx)
    union_val = _eval_vec(wrapper, heads, val_dict, device, d1_u, d2_u, use_bf16=False)
    d1_ul = sum(x[0] for x in single_deltas)
    d2_ul = sum(x[1] for x in single_deltas)
    union_lin_val = _eval_vec(wrapper, heads, val_dict, device, d1_ul, d2_ul, use_bf16=False)

    # 2. EC Validation-Split Pareto Search over alpha = s * pi (deterministic seed=42; BF16 search -> FP32 re-eval)
    torch.manual_seed(42)
    gen = torch.Generator(device="cpu").manual_seed(42)
    cand_alphas = [[1.0, 1.0, 1.0, 1.0], [0.25, 0.25, 0.25, 0.25]]
    for s_val in (0.8, 1.2, 1.6, 2.0, 2.6, 3.2):
        for _ in range(12):
            pi = torch.distributions.Dirichlet(torch.ones(4)).sample().tolist()
            cand_alphas.append([s_val * p for p in pi])
    ec_archive = []
    best_ec = {"val": {"mean": -1.0}, "alpha": None}
    for al in cand_alphas:
        d1, d2, _ = net.forward_ec_deltas_with_ctx(al, f_ctx, pR_ctx, pW_ctx, geo_ctx)
        res = _eval_vec(wrapper, heads, val_dict, device, d1, d2, use_bf16=True)
        ec_archive.append({"alpha": al, "val": res})
        if res["mean"] > best_ec["val"]["mean"]:
            best_ec = {"alpha": al, "val": res}

    # Local evolutionary mutation around top-1 on Validation
    cur_al = torch.tensor(best_ec["alpha"], dtype=torch.float32)
    for _ in range(24):
        noise = torch.randn(4, generator=gen) * 0.25
        trial = (cur_al + noise).clamp_min(0.0)
        al_t = trial.tolist()
        d1, d2, _ = net.forward_ec_deltas_with_ctx(al_t, f_ctx, pR_ctx, pW_ctx, geo_ctx)
        res = _eval_vec(wrapper, heads, val_dict, device, d1, d2, use_bf16=True)
        ec_archive.append({"alpha": al_t, "val": res})
        if res["mean"] > best_ec["val"]["mean"]:
            best_ec = {"alpha": al_t, "val": res}
            cur_al = trial

    # Re-evaluate top-1 locked_alpha on Val in strict FP32
    locked_alpha = best_ec["alpha"]
    d1_lock, d2_lock, _ = net.forward_ec_deltas_with_ctx(locked_alpha, f_ctx, pR_ctx, pW_ctx, geo_ctx)
    best_ec = {"alpha": locked_alpha, "val": _eval_vec(wrapper, heads, val_dict, device, d1_lock, d2_lock, use_bf16=False)}

    # 3. Locked EC static export & final evaluation on TRUE HELD-OUT TEST SPLITS (strict FP32)
    test_zs = _eval_vec(wrapper, heads, test_dict, device, None, None, use_bf16=False)
    test_union = _eval_vec(wrapper, heads, test_dict, device, d1_u, d2_u, use_bf16=False)
    test_union_lin = _eval_vec(wrapper, heads, test_dict, device, d1_ul, d2_ul, use_bf16=False)
    test_locked = _eval_vec(wrapper, heads, test_dict, device, d1_lock, d2_lock, use_bf16=False)

    # Strict FP32 explicit W0 + dW weight-merge equivalence check on 1 test batch per task
    equiv = _export_equiv(wrapper, heads, test_dict, d1_lock, d2_lock, device)
    export_fp32_max_feat_diff = equiv["export_fp32_max_feat_diff"]
    export_fp32_rel_l2_diff = equiv["export_fp32_rel_l2_diff"]
    export_pred_agreement = equiv["export_pred_agreement"]

    os.makedirs("results", exist_ok=True)
    if args.export_weights:
        torch.save(
            {
                "locked_alpha": locked_alpha,
                "dW1": d1_lock.cpu(),
                "dW2": d2_lock.cpu(),
                "block_indices": net.block_indices,
                "calib_meta": calib_meta,
                "train_args": margs,
                "val_locked": best_ec["val"],
                "test_locked": test_locked,
                "export_fp32_max_feat_diff": export_fp32_max_feat_diff,
                "export_fp32_rel_l2_diff": export_fp32_rel_l2_diff,
                "export_pred_agreement": export_pred_agreement,
                "export_equiv_per_task": equiv["export_equiv_per_task"],
                "export_tf32_flags_at_entry": equiv["export_tf32_flags_at_entry"],
                "ckpt_select": args.ckpt_select,
                "ckpt_requested": requested,
                "ckpt_used": used_ckpt,
                "ckpt_step": ckpt_step,
            },
            f"checkpoints/{args.save_prefix}_locked_static_deltas.pt",
        )

    out_summary = {
        "ckpt": used_ckpt,
        "ckpt_select": args.ckpt_select,
        "ckpt_requested": requested,
        "ckpt_used": used_ckpt,
        "ckpt_step": ckpt_step,
        "single_val": single_val,
        "single_val_mean": sum(single_val.values()) / 4.0,
        "single_test": single_test,
        "single_test_mean": sum(single_test.values()) / 4.0,
        "pairs_val": pairs_val,
        "union_val": union_val,
        "union_linear_val": union_lin_val,
        "ec_best_val": best_ec,
        "ec_archive": ec_archive,
        "test_zeroshot": test_zs,
        "test_union": test_union,
        "test_union_linear": test_union_lin,
        "test_locked": test_locked,
        "export_fp32_max_feat_diff": export_fp32_max_feat_diff,
        "export_fp32_rel_l2_diff": export_fp32_rel_l2_diff,
        "export_pred_agreement": export_pred_agreement,
        "export_equiv_per_task": equiv["export_equiv_per_task"],
        "export_tf32_flags_at_entry": equiv["export_tf32_flags_at_entry"],
    }
    with open(f"results/{args.save_prefix}_stageD.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(
        f"STAGE_D_DONE {args.save_prefix} | Val SingleMean={out_summary['single_val_mean']:.2f}%, "
        f"Union={union_val['mean']:.2f}% (Lin={union_lin_val['mean']:.2f}%), EC={best_ec['val']['mean']:.2f}% | "
        f"Test ZS={test_zs['mean']:.2f}%, Test Union={test_union['mean']:.2f}%, Test Locked EC={test_locked['mean']:.2f}%, "
        f"fp32_diff={export_fp32_max_feat_diff:.2e}, rel_l2={export_fp32_rel_l2_diff:.2e}, "
        f"agree={export_pred_agreement:.4f} | ckpt_step={ckpt_step}"
    )


if __name__ == "__main__":
    main()
