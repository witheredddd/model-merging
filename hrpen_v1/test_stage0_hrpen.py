import math
import time
import torch
import torch.nn.functional as F

from lorentz_ops import (
    lorentz_busemann,
    lorentz_dist_sq,
    lorentz_exp_from_o_tangent,
    lorentz_exp_o,
    lorentz_log_o,
    lorentz_logmap_to_o,
    lorentz_radius,
    smooth_bound,
)
from hrpen_net import HRPENNetwork
from vit_wrapper import FrozenCLIPViTWithDelta
from data_and_heads import load_clip_and_heads, load_4task_datasets, evaluate_task


def gate1_lorentz_fp64_and_fp32():
    print("=== GATE 1: Lorentz dist_sq, Log, Exp, PT, Busemann FP64 gradcheck & FP32 audit ===")
    torch.manual_seed(0)
    d = 8
    # Points covering origin (r=0), near-origin (1e-4), small (0.5), medium (1.0), large (2.7, 5.0)
    dir0 = F.normalize(torch.randn(d, dtype=torch.float64), p=2, dim=-1)
    dir1 = F.normalize(torch.randn(d, dtype=torch.float64), p=2, dim=-1)
    p = torch.stack([
        torch.zeros(d, dtype=torch.float64),
        dir0 * 1e-4,
        dir0 * math.sinh(0.5),
        dir0 * math.sinh(1.0),
        dir0 * math.sinh(2.7),
        dir0 * math.sinh(5.0),
    ], dim=0).requires_grad_(True)
    # Include exact coincidence (index 0, 1, 3), parallel, antiparallel, and orthogonal pairs
    q = torch.stack([
        torch.zeros(d, dtype=torch.float64),              # exact coincidence at origin
        dir0 * 1e-4,                                      # exact coincidence near origin
        -dir0 * math.sinh(0.5),                           # antiparallel r=0.5
        dir0 * math.sinh(1.0),                            # exact coincidence at r=1.0
        dir1 * math.sinh(2.7),                            # distinct at r=2.7
        -dir0 * math.sinh(5.0),                           # exact antiparallel at r=5.0
    ], dim=0).requires_grad_(True)

    ok_d2 = torch.autograd.gradcheck(lorentz_dist_sq, (p, q), eps=1e-6, atol=1e-4, rtol=1e-3)
    ok_log = torch.autograd.gradcheck(lorentz_logmap_to_o, (p, q), eps=1e-6, atol=1e-4, rtol=1e-3)
    u = torch.stack([
        torch.zeros(d, dtype=torch.float64),
        dir1 * 1e-4,
        dir0 * 0.2,
        dir1 * 0.45,
        -dir0 * 0.3,
        dir1 * 0.49,
    ], dim=0).requires_grad_(True)
    ok_exp = torch.autograd.gradcheck(lorentz_exp_from_o_tangent, (p, u), eps=1e-6, atol=1e-4, rtol=1e-3)
    xi = dir0.unsqueeze(0).expand_as(p).clone().requires_grad_(True)
    ok_bus = torch.autograd.gradcheck(
        lambda ps, x: lorentz_busemann(ps, F.normalize(x, p=2, dim=-1)),
        (p, xi),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    print(f"  FP64 gradcheck -> dist_sq={ok_d2}, logmap_to_o={ok_log}, exp_from_o={ok_exp}, busemann={ok_bus}")
    assert ok_d2 and ok_log and ok_exp and ok_bus

    # FP32 vs FP64 numerical audit across r=0..5
    p32, q32, u32, xi32 = p.detach().float(), q.detach().float(), u.detach().float(), xi.detach().float()
    d2_64 = lorentz_dist_sq(p.detach(), q.detach()).float()
    d2_32 = lorentz_dist_sq(p32, q32)
    log_64 = lorentz_logmap_to_o(p.detach(), q.detach()).float()
    log_32 = lorentz_logmap_to_o(p32, q32)
    exp_64 = lorentz_exp_from_o_tangent(p.detach(), u.detach()).float()
    exp_32 = lorentz_exp_from_o_tangent(p32, u32)
    bus_64 = lorentz_busemann(p.detach(), F.normalize(xi.detach(), p=2, dim=-1)).float()
    bus_32 = lorentz_busemann(p32, F.normalize(xi32, p=2, dim=-1))

    # Check exact round-trip: Exp_p(PT_{o->p}(PT_{p->o}(Log_p(q)))) == q
    q_rt = lorentz_exp_from_o_tangent(p.detach(), lorentz_logmap_to_o(p.detach(), q.detach()))
    rt_err = (q_rt - q.detach()).abs().max().item()
    print(
        f"  FP32 vs FP64 max_abs_err -> dist_sq={(d2_64-d2_32).abs().max():.2e}, "
        f"logmap={(log_64-log_32).abs().max():.2e}, exp={(exp_64-exp_32).abs().max():.2e}, "
        f"busemann={(bus_64-bus_32).abs().max():.2e}, roundtrip_err={rt_err:.2e}"
    )
    assert rt_err < 1e-9
    assert (d2_64 - d2_32).abs().max().item() < 1e-3
    assert (log_64 - log_32).abs().max().item() < 1e-4


def gate2_smooth_bound():
    print("=== GATE 2: Bound(0) == 0 and D Bound(0) == I ===")
    d = 16
    z0 = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    y0 = smooth_bound(z0, eta_max=0.5)
    assert y0.abs().max().item() == 0.0
    jac = torch.autograd.functional.jacobian(lambda x: smooth_bound(x, eta_max=0.5), z0)
    jac_err = (jac - torch.eye(d, dtype=torch.float64)).abs().max().item()

    pts = torch.stack([
        torch.zeros(d, dtype=torch.float64),
        torch.randn(d, dtype=torch.float64) * 1e-4,
        torch.randn(d, dtype=torch.float64) * 0.5,
        torch.randn(d, dtype=torch.float64) * 2.0,
    ], dim=0).requires_grad_(True)
    ok_bnd = torch.autograd.gradcheck(lambda x: smooth_bound(x, eta_max=0.5), (pts,), eps=1e-6, atol=1e-5, rtol=1e-4)
    norms = torch.linalg.norm(smooth_bound(pts, eta_max=0.5), dim=-1)
    assert (norms <= 0.5 + 1e-12).all()
    print(f"  Bound(0) max={y0.abs().max():.2e}, ||D Bound(0) - I||_max={jac_err:.2e}, gradcheck={ok_bnd}")
    assert jac_err < 1e-12 and ok_bnd


def gates3_to_9_clip_integration(device):
    print("=== GATES 3..9: HRPEN v1.1 Architecture, Gradient, Isolation, Determinism & GPU Profiling ===")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(
        cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device
    )
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()

    hrpen_lor = HRPENNetwork(enc.model.visual, num_tasks=4, geometry="lorentz").to(device)
    hrpen_euc = HRPENNetwork(enc.model.visual, num_tasks=4, geometry="euclidean").to(device)

    # Gate 9: Parameterization & compute-budget parity
    n_lor = sum(p.numel() for p in hrpen_lor.parameters())
    n_euc = sum(p.numel() for p in hrpen_euc.parameters())
    print(f"  Gate 9 Param count -> Lorentz={n_lor:,}, Euclidean={n_euc:,}")
    assert n_lor == n_euc, f"Param count mismatch: {n_lor} vs {n_euc}"
    with torch.no_grad():
        _, pR0_l, pW0_l = hrpen_lor.encode_initial_state()
        _, pR0_e, pW0_e = hrpen_euc.encode_initial_state()
        r_lor = lorentz_radius(pR0_l).mean().item()
        r_euc = torch.linalg.norm(pR0_e, dim=-1).mean().item()
        print(f"  Gate 9 Initial radius mean -> Lorentz={r_lor:.4f}, Euclidean={r_euc:.4f}")
        assert 0.7 <= r_lor <= 1.2 and 0.7 <= r_euc <= 1.2

    imgs = torch.randn(4, 3, 224, 224, device=device)
    with torch.no_grad():
        base_out = wrapper(imgs, None, None, use_bf16=False)

    # Gate 3: Zero task condition strictly recovers frozen CLIP ViT
    saved_z = hrpen_lor.task_conds[0].data.clone()
    with torch.no_grad():
        hrpen_lor.task_conds[0].zero_()
        dW1_z, dW2_z, _ = hrpen_lor.forward_task_deltas(0)
        max_dw_z = max(dW1_z.abs().max().item(), dW2_z.abs().max().item())
        z_out = wrapper(imgs, dW1_z, dW2_z, use_bf16=False)
        z_err = (base_out - z_out).abs().max().item()
        print(f"  Gate 3 (z_t=0) max|dW|={max_dw_z:.2e}, max|ViT_out_err|={z_err:.2e}")
        assert max_dw_z == 0.0 and z_err == 0.0
        hrpen_lor.task_conds[0].data.copy_(saved_z)

    # Gate 5: Cross-unit isolation test (ablate_cross_unit=True with z_t != 0 => dW == 0)
    with torch.no_grad():
        hrpen_lor.ablate_cross_unit = True
        dW1_ab, dW2_ab, _ = hrpen_lor.forward_task_deltas(0)
        ab_err = max(dW1_ab.abs().max().item(), dW2_ab.abs().max().item())
        print(f"  Gate 5 (ablate_cross_unit=True, z_t!=0) max|dW|={ab_err:.2e}")
        assert ab_err == 0.0
        hrpen_lor.ablate_cross_unit = False

    # Gate 6: Softplus decoder zero condition & cross-neuron Jacobian diversity
    with torch.no_grad():
        f, pR0, pW0 = hrpen_lor.encode_initial_state()
        dw1_zero, dw2_zero, _, _ = hrpen_lor.decode_deltas(f, pR0, pW0, pR0, pW0)
        assert dw1_zero.abs().max().item() == 0.0 and dw2_zero.abs().max().item() == 0.0
        sig_bR = torch.sigmoid(hrpen_lor.cond_R(f))  # [24576, 768]
        sig_bW = torch.sigmoid(hrpen_lor.cond_W(f))  # [24576, 768]
        std_across_neurons_R = sig_bR.std(dim=0).mean().item()
        std_across_neurons_W = sig_bW.std(dim=0).mean().item()
        # Sample 128 neurons, compute pairwise cosine of sigmoid(b_i) (which modulates diag(sigma(b_i)) P)
        s_sub = F.normalize(sig_bR[:128], p=2, dim=-1)
        off_cos = (s_sub @ s_sub.t())[~torch.eye(128, dtype=torch.bool, device=device)].mean().item()
        print(
            f"  Gate 6 Softplus zero_err=0.00e+00, cross-neuron std(sigma(b)) R={std_across_neurons_R:.4f}, "
            f"W={std_across_neurons_W:.4f}, mean_cos(sigma(b_i),sigma(b_j))={off_cos:.4f}"
        )
        assert std_across_neurons_R > 0.15 and std_across_neurons_W > 0.15 and off_cos < 0.95

    # Gate 7: Split-branch vs static merged FP32 equivalence & deterministic repeated export
    hrpen_lor.eval()
    with torch.no_grad():
        dW1_a, dW2_a, info_a = hrpen_lor.forward_task_deltas(0)
        dW1_b, dW2_b, _ = hrpen_lor.forward_task_deltas(0)
        det_err = max((dW1_a - dW1_b).abs().max().item(), (dW2_a - dW2_b).abs().max().item())
        split_out = wrapper(imgs, dW1_a, dW2_a, use_bf16=False)
        merged_out = wrapper.forward_merged_fp32(imgs, dW1_a, dW2_a)
        split_err = (split_out - merged_out).abs().max().item()
        rel_err = split_err / max(merged_out.abs().max().item(), 1e-8)
        print(f"  Gate 7 deterministic export err={det_err:.2e}, split vs merged FP32 max_abs_err={split_err:.2e} (rel={rel_err:.2e})")
        assert det_err == 0.0 and split_err <= 5e-5 and rel_err <= 1e-5

    # Gate 8 & Gate 4: Real GPU profiling (k-NN latency, 3-step evo, end-to-end batch=64 forward+backward, VRAM, eta, grads)
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=2)
    zs_dtd = evaluate_task(wrapper, heads["DTD"], datasets_dict["DTD"].test_loader, device, None, None, use_bf16=False)
    init_dtd = evaluate_task(wrapper, heads["DTD"], datasets_dict["DTD"].test_loader, device, dW1_a, dW2_a, use_bf16=False)
    print(f"  Gate 8 initial eta_layer (B5..B12): {[round(x, 6) for x in info_a['eta_layer'].tolist()]}")
    print(f"  Gate 8 DTD Val ZeroShot={zs_dtd['acc']:.2f}% (CE={zs_dtd['ce']:.4f}) vs Init HRPEN={init_dtd['acc']:.2f}% (CE={init_dtd['ce']:.4f})")
    assert abs(zs_dtd["acc"] - init_dtd["acc"]) < 2.0, "Initial HRPEN drifted too far from zero-shot!"
    ev_diag = hrpen_lor.collect_evolution_diagnostics(0, include_snapshot=False)
    print(f"  Gate 8 init evo telemetry -> D_P_R={[round(x,5) for x in ev_diag['D_P_R']]}, D_K_R={[round(x,5) for x in ev_diag['D_K_R']]}, PR_R={[round(x['mean'],2) for x in ev_diag['PR_R']]}")

    # Profile retrieval & evolution latency
    hrpen_lor.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        hrpen_lor.retrieve_dynamic_neighbors(pR0, pW0)
    torch.cuda.synchronize()
    knn_ms = (time.perf_counter() - t0) / 3.0 * 1000.0

    imgs_64, labels_64 = next(iter(datasets_dict["DTD"].train_loader))
    imgs_64, labels_64 = imgs_64.to(device), labels_64.to(device)

    # Warmup 1 step then time & measure peak VRAM on step 2
    dW1_w, dW2_w, _ = hrpen_lor.forward_task_deltas(0)
    loss_w = F.cross_entropy(heads["DTD"](wrapper(imgs_64, dW1_w, dW2_w, use_bf16=True)).float(), labels_64)
    loss_w.backward()
    hrpen_lor.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    dW1_g, dW2_g, _ = hrpen_lor.forward_task_deltas(0)
    t_gen = (time.perf_counter() - t1)
    feats = wrapper(imgs_64, dW1_g, dW2_g, use_bf16=True)
    logits = heads["DTD"](feats)
    loss = F.cross_entropy(logits.float(), labels_64)
    loss.backward()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t1) * 1000.0
    gen_ms = t_gen * 1000.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  Gate 8 GPU Profile (batch=64) -> single kNN={knn_ms:.1f} ms, 3-step gen_fwd={gen_ms:.1f} ms, full fwd+bwd step={step_ms:.1f} ms, peak VRAM={peak_gb:.2f} GB")

    # Gate 4: Both R and W branches (and all core modules) receive finite, non-zero gradients
    key_modules = [
        "enc_trunk", "anchor_head", "self_ref_net", "xi_base_head", "xi_task_net",
        "raw_tau_d", "raw_tau_B", "value_net", "res_net",
        "cond_R", "cond_W", "P_R", "P_W", "s_R", "s_W", "task_conds.0"
    ]
    grad_report = {}
    for km in key_modules:
        norms = [
            p.grad.detach().float().norm().item()
            for n, p in hrpen_lor.named_parameters()
            if n.startswith(km) and p.grad is not None
        ]
        all_fin = all(
            torch.isfinite(p.grad).all().item()
            for n, p in hrpen_lor.named_parameters()
            if n.startswith(km) and p.grad is not None
        )
        tot_g = math.sqrt(sum(g * g for g in norms))
        grad_report[km] = tot_g
        assert len(norms) > 0 and all_fin and tot_g > 0.0, f"Gate 4 failed for {km}: norm={tot_g}, finite={all_fin}"
    print("  Gate 4 Gradient check PASSED for all 16 R/W/shared components:", {k: round(v, 5) for k, v in grad_report.items()})
    print("  ALL 9 HRPEN v1.1 STAGE 0 GATES PASSED!")


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gate1_lorentz_fp64_and_fp32()
    gate2_smooth_bound()
    gates3_to_9_clip_integration(dev)
