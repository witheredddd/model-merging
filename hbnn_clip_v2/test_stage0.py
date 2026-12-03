import math
import torch
import torch.nn.functional as F

from hbnn_layers import (
    lorentz_exp_o,
    lorentz_log_o,
    lorentz_busemann,
    SharedCapabilityNetwork,
)
from hypernet import HBNNHyperNetwork
from vit_wrapper import FrozenCLIPViTWithDelta
from data_and_heads import load_clip_and_heads, load_4task_datasets, evaluate_task


def gate1_fp64_gradcheck():
    print("=== GATE 1: FP64 torch.autograd.gradcheck ===")
    torch.manual_seed(0)
    d = 8
    out_d = 6
    xi_raw = torch.randn(out_d, d, dtype=torch.float64)
    xi = F.normalize(xi_raw, p=2, dim=-1).requires_grad_(True)

    # Construct test spatial points covering r=0, r~1e-4, r=0.5, r=2.5, r=6.0, parallel, antiparallel
    dir0 = xi[0].detach()
    pts = torch.stack([
        torch.zeros(d, dtype=torch.float64),                # r = 0
        dir0 * 1e-4,                                        # r ~ 1e-4
        dir0 * 0.5,                                         # r = 0.5 (small branch, parallel)
        -dir0 * 0.5,                                        # r = 0.5 (small branch, antiparallel)
        dir0 * math.sinh(2.5),                              # r = 2.5 (large branch, exact parallel!)
        -dir0 * math.sinh(2.5),                             # r = 2.5 (large branch, exact antiparallel!)
        dir0 * math.sinh(6.0),                              # r = 6.0 (large branch, exact parallel)
        torch.randn(d, dtype=torch.float64) * 2.0,          # random medium/large
    ], dim=0).requires_grad_(True)

    ok_bus = torch.autograd.gradcheck(
        lambda s_in, x_in: lorentz_busemann(s_in, F.normalize(x_in, p=2, dim=-1), c=1.0),
        (pts, xi),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    print(f"  lorentz_busemann gradcheck: {ok_bus}")
    assert ok_bus, "lorentz_busemann gradcheck failed!"

    # 2-layer stacked Exp_o -> BFC1 -> BFC2 -> Log_o
    net = SharedCapabilityNetwork(in_dim=8, hidden_dim=12, out_dim=12, geometry="hyperbolic", c=1.0).double()
    v_test = torch.stack([
        torch.zeros(8, dtype=torch.float64),
        torch.randn(8, dtype=torch.float64) * 1e-4,
        torch.randn(8, dtype=torch.float64) * 0.5,
        torch.randn(8, dtype=torch.float64) * 1.5,
    ], dim=0).requires_grad_(True)

    def stack_fn(v_in, w1, a1, b1, w2, a2, b2):
        # Bind parameters explicitly for gradcheck
        net.layer1.weight.data.copy_(w1.data)
        net.layer1.raw_alpha.data.copy_(a1.data)
        net.layer1.bias.data.copy_(b1.data)
        net.layer2.weight.data.copy_(w2.data)
        net.layer2.raw_alpha.data.copy_(a2.data)
        net.layer2.bias.data.copy_(b2.data)
        s0, _ = lorentz_exp_o(v_in, c=1.0)
        xi1 = F.normalize(w1, p=2, dim=-1)
        al1 = F.softplus(a1).clamp(max=10.0)
        s1 = F.silu(-al1 * lorentz_busemann(s0, xi1, c=1.0) + b1)
        xi2 = F.normalize(w2, p=2, dim=-1)
        al2 = F.softplus(a2).clamp(max=10.0)
        s2 = F.silu(-al2 * lorentz_busemann(s1, xi2, c=1.0) + b2)
        u, _ = lorentz_log_o(s2, c=1.0)
        return u

    ok_stack = torch.autograd.gradcheck(
        stack_fn,
        (
            v_test,
            net.layer1.weight.detach().clone().requires_grad_(True),
            net.layer1.raw_alpha.detach().clone().requires_grad_(True),
            net.layer1.bias.detach().clone().requires_grad_(True),
            net.layer2.weight.detach().clone().requires_grad_(True),
            net.layer2.raw_alpha.detach().clone().requires_grad_(True),
            net.layer2.bias.detach().clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
    print(f"  2-layer stacked BFC gradcheck: {ok_stack}")
    assert ok_stack, "2-layer stacked BFC gradcheck failed!"


def gate2_fp32_and_scale_alignment(device):
    print("=== GATE 2: FP32 Finite Gradients & Hyperbolic vs Euclidean Scale Alignment ===")
    torch.manual_seed(42)
    hyp = SharedCapabilityNetwork(16, 128, 128, geometry="hyperbolic", c=1.0).to(device)
    euc = SharedCapabilityNetwork(16, 128, 128, geometry="euclidean", c=1.0).to(device)
    # Copy identical initial weights to compare curvature vs c->0 limit
    euc.load_state_dict(hyp.state_dict())

    v = (torch.randn(32, 16, device=device) * 0.03).requires_grad_(True)
    u_hyp, d_hyp = hyp(v)
    u_euc, d_euc = euc(v)

    hyp_norm = torch.linalg.norm(u_hyp, dim=-1).mean().item()
    euc_norm = torch.linalg.norm(u_euc, dim=-1).mean().item()
    rel_diff = abs(hyp_norm - euc_norm) / max(euc_norm, 1e-8)
    print(f"  Initial ||u_hyp||={hyp_norm:.5f}, ||u_euc||={euc_norm:.5f}, rel_diff={rel_diff*100:.2f}%")
    assert rel_diff < 0.15, f"Scale mismatch too large: {rel_diff}"

    loss = (u_hyp ** 2).sum()
    loss.backward()
    assert torch.isfinite(v.grad).all() and v.grad.norm().item() > 1e-6, "Control grad dead or non-finite!"
    for name, p in hyp.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
        assert p.grad.norm().item() > 0.0, f"Zero grad in {name}"
    print("  All FP32 gradients finite & non-zero.")


def gate3_4_5_clip_integration(device):
    print("=== GATES 3, 4, 5: Zero-Anchor, Init Scale Calibration, Split-vs-Merged & Summed-vs-State Equivalence ===")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()

    hyper = HBNNHyperNetwork(
        enc.model.visual,
        num_tasks=4,
        num_states=8,
        ctrl_dim=16,
        bfc_hidden_dim=128,
        carrier_hidden_dim=256,
        geometry="hyperbolic",
        c=1.0,
        wout_g_max=2.0,
        wout_init_g=0.03,
        init_ctrl_std=0.03,
    ).to(device)

    imgs = torch.randn(4, 3, 224, 224, device=device)
    with torch.no_grad():
        base_out = enc.model.visual(imgs).float()
        wrap_base_out = wrapper(imgs, None, None, use_bf16=False)
        base_diff = (base_out - wrap_base_out).abs().max().item()
        print(f"  Wrapper vs original CLIP visual max_abs_err: {base_diff:.2e}")
        assert base_diff <= 1e-5, f"Wrapper mismatch: {base_diff}"

    # Gate 3: Zero-anchor
    saved_ctrl = hyper.controls[0].data.clone()
    with torch.no_grad():
        hyper.controls[0].zero_()
        dW1_z, dW2_z, _ = hyper.forward_task_deltas(0)
        assert dW1_z.abs().max().item() == 0.0 and dW2_z.abs().max().item() == 0.0
        zero_out = wrapper(imgs, dW1_z, dW2_z, use_bf16=False)
        zero_err = (wrap_base_out - zero_out).abs().max().item()
        print(f"  Gate 3 (Z=0) max_abs_err: {zero_err:.2e}")
        assert zero_err == 0.0
        hyper.controls[0].data.copy_(saved_ctrl)

    # Gate 4: Init scale calibration & initial DTD Val accuracy
    with torch.no_grad():
        dW1, dW2, info = hyper.forward_task_deltas(0)
        etas = info["eta_layer"].tolist()
        print(f"  Gate 4 initial eta_layer (B5..B12): {[round(x, 6) for x in etas]}")
        assert all(1e-3 <= x <= 1e-2 for x in etas), f"Initial eta out of [1e-3, 1e-2]: {etas}"

    # Gate 5: Split-branch vs merged FP32 AND summed m vs sum_k dW_{t,k}
    with torch.no_grad():
        split_out = wrapper(imgs, dW1, dW2, use_bf16=False)
        merged_out = wrapper.forward_merged_fp32(imgs, dW1, dW2)
        split_err = (split_out - merged_out).abs().max().item()

        sum_dW1 = torch.zeros_like(dW1)
        sum_dW2 = torch.zeros_like(dW2)
        for k in range(hyper.K):
            dk1, dk2 = hyper.forward_single_state_delta(0, k)
            sum_dW1 += dk1
            sum_dW2 += dk2
        state_dw_err = max((sum_dW1 - dW1).abs().max().item(), (sum_dW2 - dW2).abs().max().item())
        state_out = wrapper.forward_merged_fp32(imgs, sum_dW1, sum_dW2)
        state_out_err = (merged_out - state_out).abs().max().item()
        out_norm = merged_out.abs().max().item()

        print(f"  Gate 5 split vs merged FP32 max_abs_err: {split_err:.2e} (rel={split_err/out_norm:.2e})")
        print(f"  Gate 5 summed m vs sum_k dW_k max_abs_err: {state_dw_err:.2e}, merged output err: {state_out_err:.2e} (rel={state_out_err/out_norm:.2e})")
        assert split_err <= 5e-5 and state_dw_err <= 1e-6 and state_out_err <= 5e-5

    # Gate 4b: DTD Val initial Acc/CE vs Zero-shot
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=2)
    zs_dtd = evaluate_task(wrapper, heads["DTD"], datasets_dict["DTD"].test_loader, device, None, None, use_bf16=False)
    init_dtd = evaluate_task(wrapper, heads["DTD"], datasets_dict["DTD"].test_loader, device, dW1, dW2, use_bf16=False)
    print(f"  DTD Val Zero-shot: acc={zs_dtd['acc']:.2f}%, ce={zs_dtd['ce']:.4f}")
    print(f"  DTD Val Init HBNN: acc={init_dtd['acc']:.2f}%, ce={init_dtd['ce']:.4f}")
    assert abs(zs_dtd["acc"] - init_dtd["acc"]) < 2.0, "Initial HBNN drifted too far from zero-shot!"

    # VRAM & Gradient flow check with batch=64
    torch.cuda.reset_peak_memory_stats(device)
    imgs_64, labels_64 = next(iter(datasets_dict["DTD"].train_loader))
    imgs_64, labels_64 = imgs_64.to(device), labels_64.to(device)
    dW1_g, dW2_g, _ = hyper.forward_task_deltas(0)
    feats = wrapper(imgs_64, dW1_g, dW2_g, use_bf16=True)
    logits = heads["DTD"](feats)
    loss = F.cross_entropy(logits.float(), labels_64)
    loss.backward()
    r_share, _ = hyper.shared_regularizer()
    (0.01 * r_share).backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  End-to-end backward peak VRAM (batch=64): {peak_gb:.2f} GB")
    for name, p in hyper.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {name}"
    print("  ALL STAGE 0 GATES PASSED!")


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gate1_fp64_gradcheck()
    gate2_fp32_and_scale_alignment(dev)
    gate3_4_5_clip_integration(dev)
