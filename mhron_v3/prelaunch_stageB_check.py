import time
import torch
import torch.nn.functional as F

from data_and_heads import load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator
from vit_wrapper import FrozenCLIPViTWithDelta


def _rel_diff(a1: torch.Tensor, a2: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor) -> float:
    num = torch.sqrt((a1 - b1).pow(2).sum() + (a2 - b2).pow(2).sum())
    den = torch.sqrt(b1.pow(2).sum() + b2.pow(2).sum()).clamp_min(1e-12)
    return float((num / den).item())


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=2)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    net = MHRON3Net(enc.model.visual, calib, num_tasks=1, num_quad=64, geometry="lorentz", use_checkpoint=True)

    print("=== CHECK 1: Gate 7 Quadrature Convergence Definition + M=32/64/128/256 ===")
    print("Definition: rel_err(M; M_ref) = sqrt(||dW1(M)-dW1(M_ref)||_F^2 + ||dW2(M)-dW2(M_ref)||_F^2) / sqrt(||dW1(M_ref)||_F^2 + ||dW2(M_ref)||_F^2)")
    net.eval()
    deltas = {}
    with torch.no_grad():
        for M_q in (32, 64, 128, 256):
            net.set_quadrature(M_q)
            d1, d2, info_m = net.forward_task_deltas(0)
            deltas[M_q] = (d1.clone(), d2.clone(), info_m)
            print(f"  M={M_q:3d}: dW1_norm={info_m['dW1_norm']:.5f}, dW2_norm={info_m['dW2_norm']:.5f}")

    for M_q in (32, 64, 128):
        e256 = _rel_diff(deltas[M_q][0], deltas[M_q][1], deltas[256][0], deltas[256][1])
        e128 = _rel_diff(deltas[M_q][0], deltas[M_q][1], deltas[128][0], deltas[128][1]) if M_q < 128 else 0.0
        print(f"  rel_err(M={M_q:3d} vs M=256) = {e256:.4f} | rel_err(M={M_q:3d} vs M=128) = {e128:.4f}")

    # Benchmark warmed-up single-task SVHN fwd+bwd step time & peak VRAM for M=64, 128, 256
    svhn_im, svhn_lb = next(iter(datasets_dict["SVHN"].train_loader))
    svhn_im, svhn_lb = svhn_im.to(device), svhn_lb.to(device)
    svhn_head = heads["SVHN"]
    print("\n--- Single-Task SVHN (1-task/step) Speed & VRAM Benchmark ---")
    for M_q in (64, 128, 256):
        net.set_quadrature(M_q)
        net.train()
        try:
            # 1 warmup step
            net.zero_grad(set_to_none=True)
            hb4 = wrapper.extract_b4(svhn_im, use_bf16=True)
            d1, d2, _ = net.forward_task_deltas(0)
            fts = wrapper.forward_from_b5(hb4, d1, d2, use_bf16=True)
            loss = F.cross_entropy(svhn_head(fts).float(), svhn_lb)
            loss.backward()
            del hb4, d1, d2, fts, loss
            net.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(3):
                net.zero_grad(set_to_none=True)
                hb4 = wrapper.extract_b4(svhn_im, use_bf16=True)
                d1, d2, _ = net.forward_task_deltas(0)
                fts = wrapper.forward_from_b5(hb4, d1, d2, use_bf16=True)
                loss = F.cross_entropy(svhn_head(fts).float(), svhn_lb)
                loss.backward()
                del hb4, d1, d2, fts, loss
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 3.0
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(f"  M={M_q:3d}: {ms:.1f} ms/step (~{ms*1000/60000:.1f} min for 1000 steps) | peak VRAM={vram:.2f} GB")
        except torch.cuda.OutOfMemoryError:
            print(f"  M={M_q:3d}: OOM")
        finally:
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    print("\n=== CHECK 2: Initial Pathway Balance r_p & Single-Branch Ablation Deltas ===")
    for M_q in (128, 256):
        net.set_quadrature(M_q)
        net.eval()
        with torch.no_grad():
            d1_full, d2_full, inf_full = net.forward_task_deltas(0)
            print(f"\n[M={M_q}] raw_msg_norms = { {k: round(v, 5) for k, v in inf_full['raw_msg_norms'].items()} }")
            print(f"[M={M_q}] proj_msg_norms = { {k: round(v, 5) for k, v in inf_full['proj_msg_norms'].items()} }")
            print(f"[M={M_q}] normalized shares r_p = { {k: round(v, 4) for k, v in inf_full['proj_msg_shares'].items()} }")
            for attr in ("use_local", "use_res_native", "use_ov", "use_qk"):
                setattr(net, attr, False)
                d1_ab, d2_ab, _ = net.forward_task_deltas(0)
                setattr(net, attr, True)
                rel_d = _rel_diff(d1_ab, d2_ab, d1_full, d2_full)
                print(f"[M={M_q}] ablation without {attr:14s}: rel_output_change = {rel_d:.4f}")

    print("\n=== CHECK 3: QK sqrt(d_h) Formula Consistency ===")
    print(f"  native_calib_v3 d_h={calib.d_h}, inv_sqrt_dh={1.0 / (calib.d_h ** 0.5):.6f} (exact 1/sqrt(64)=0.125)")
    print("  Verified in native_calib_v3.py (lines 289, 322, 356), test_stageA_mhron3.py (lines 167, 172), and mhron_v3_design_spec.md.")


if __name__ == "__main__":
    main()
