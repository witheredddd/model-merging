import math
import time
import torch
import torch.nn.functional as F

from data_and_heads import (
    TASKS_4,
    load_4task_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator
from vit_wrapper import FrozenCLIPViTWithDelta


def _sequential_grads(net, wrapper, heads, batches, device, use_bf16: bool = True):
    net.train()
    net.zero_grad(set_to_none=True)
    for tid, tname in enumerate(TASKS_4):
        imgs, labels = batches[tid]
        hb4 = wrapper.extract_b4(imgs, use_bf16=use_bf16)
        dW1, dW2, _ = net.forward_task_deltas(tid)
        feats = wrapper.forward_from_b5(hb4, dW1, dW2, use_bf16=use_bf16)
        loss_t = F.cross_entropy(heads[tname](feats).float(), labels) / 4.0
        loss_t.backward()
    return {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in net.named_parameters()}


def _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16: bool = True):
    net.train()
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)
    ctx_keys = ("phi_R", "phi_W", "chi_ov_in", "chi_ov_out", "chi_qk_in", "chi_qk_out", "kappa_ov", "kappa_qk")
    ctx_tensors = [f_ctx, pR_ctx, pW_ctx] + [geo_ctx[k] for k in ctx_keys]
    grad_ctx_acc = [torch.zeros_like(t) for t in ctx_tensors]
    ctx_used = [False] * len(ctx_tensors)

    for tid, tname in enumerate(TASKS_4):
        imgs, labels = batches[tid]
        hb4 = wrapper.extract_b4(imgs, use_bf16=use_bf16)
        ctx_leaves = [t.detach().requires_grad_(True) for t in ctx_tensors]
        f_l, pR_l, pW_l = ctx_leaves[0], ctx_leaves[1], ctx_leaves[2]
        geo_l = {k: ctx_leaves[3 + idx] for idx, k in enumerate(ctx_keys)}
        a_field = net.compute_task_field(tid)
        dW1, dW2, _ = net.forward_from_calling_field_with_ctx(a_field, f_l, pR_l, pW_l, geo_l)
        feats = wrapper.forward_from_b5(hb4, dW1, dW2, use_bf16=use_bf16)
        loss_t = F.cross_entropy(heads[tname](feats).float(), labels) / 4.0
        loss_t.backward()
        for i_c, lf in enumerate(ctx_leaves):
            if lf.grad is not None:
                grad_ctx_acc[i_c].add_(lf.grad)
                ctx_used[i_c] = True
        del hb4, ctx_leaves, f_l, pR_l, pW_l, geo_l, a_field, dW1, dW2, feats, loss_t

    active_pairs = [(t, g) for t, g, used in zip(ctx_tensors, grad_ctx_acc, ctx_used) if used]
    if active_pairs:
        torch.autograd.backward([p[0] for p in active_pairs], [p[1] for p in active_pairs])
    return {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in net.named_parameters()}


def _compare_grads(ga, gb, label: str):
    missing_a = [n for n, g in ga.items() if g is None]
    missing_b = [n for n, g in gb.items() if g is None]
    assert missing_a == missing_b, f"[{label}] grad presence mismatch: {missing_a} vs {missing_b}"
    diff_sq = 0.0
    ref_sq = 0.0
    max_abs = 0.0
    worst_name = ""
    for n in ga:
        if ga[n] is None:
            continue
        d = (ga[n] - gb[n]).float()
        ma = float(d.abs().max().item())
        if ma > max_abs:
            max_abs = ma
            worst_name = n
        diff_sq += float((d ** 2).sum().item())
        ref_sq += float((ga[n].float() ** 2).sum().item())
    rel_l2 = math.sqrt(diff_sq) / (math.sqrt(ref_sq) + 1e-12)
    print(f"[{label}] max_abs_diff={max_abs:.3e} ({worst_name}), rel_l2_diff={rel_l2:.3e}, missing={missing_b}")
    assert max_abs < 1e-5, f"[{label}] max_abs_diff={max_abs} >= 1e-5"
    assert rel_l2 < 1e-5, f"[{label}] rel_l2_diff={rel_l2} >= 1e-5"


def main():
    device = torch.device("cuda")
    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    batches = []
    for t in TASKS_4:
        im, lb = next(iter(datasets_dict[t].train_loader))
        batches.append((im.to(device), lb.to(device)))

    # Strict FP32 gradient equivalence (disable TF32 & BF16 rounding)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for geom, use_ov in (("lorentz", True), ("euclidean", True), ("lorentz", False)):
        torch.manual_seed(42)
        net = MHRON3Net(
            enc.model.visual, calib, num_tasks=4, num_quad=128, geometry=geom,
            use_cone=True, use_res_native=True, use_ov=use_ov, use_qk=True, use_local=True,
            use_checkpoint=True,
        )
        ga = _sequential_grads(net, wrapper, heads, batches, device, use_bf16=False)
        gb = _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16=False)
        _compare_grads(ga, gb, f"{geom}_use_ov={use_ov}_fp32")
        del net, ga, gb
        torch.cuda.empty_cache()

    # Warmed-up joint4 M=128 runtime benchmark (TF32=True, use_bf16=True matching train_mhron3.py)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    net = MHRON3Net(
        enc.model.visual, calib, num_tasks=4, num_quad=128, geometry="lorentz",
        use_cone=True, use_res_native=True, use_ov=True, use_qk=True, use_local=True,
        use_checkpoint=True,
    )
    _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(3):
        _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16=True)
    torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[joint4 shared-geo M=128] {ms:.1f} ms/step (~{ms*1500/60000:.1f} min for 1500 steps) | peak VRAM={vram:.2f} GB")
    assert vram < 24.0, f"VRAM {vram:.2f} GB >= 24 GB"
    assert ms < 9000.0, f"ms/step {ms:.1f} >= 9000 ms"
    print("JOINT4_SHARED_GEO_VERIFIED!")


if __name__ == "__main__":
    main()
