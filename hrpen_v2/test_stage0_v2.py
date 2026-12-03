import math
import time
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hcf_net import HyperbolicCapabilityField
from lorentz_ops import euc_busemann, euc_dist_sq, lorentz_busemann, lorentz_dist_sq, lorentz_exp_o, lorentz_radius
from vit_wrapper import FrozenCLIPViTWithDelta


def test_gate1_geom_and_response(device: torch.device):
    print("=== GATE 1: Lorentz/Euc Geometric Ops & Field Response g_{i,m}(z) Gradcheck + g(o)==0 ===")
    torch.manual_seed(0)
    a = torch.randn(4, 32, dtype=torch.float64, device=device) * 0.8
    v = torch.randn(4, 32, dtype=torch.float64, device=device) * 0.9
    v[0] = 0.0  # include origin
    xi = F.normalize(torch.randn(4, 32, dtype=torch.float64, device=device), p=2, dim=-1)
    tau_d = torch.tensor([1.0], dtype=torch.float64, device=device, requires_grad=True)
    tau_B = torch.tensor([1.0], dtype=torch.float64, device=device, requires_grad=True)

    a_p = lorentz_exp_o(a).detach().requires_grad_(True)
    v_in = v.clone().requires_grad_(True)
    xi_in = xi.clone().requires_grad_(True)

    def g_lor(ap, vi, xir, td, tB):
        z = lorentz_exp_o(vi)
        d2 = lorentz_dist_sq(ap, z)
        b = lorentz_busemann(z, F.normalize(xir, p=2, dim=-1))
        return torch.exp(-d2 / (2.0 * td * td)) * torch.tanh(-b / tB)

    def g_euc(ap, vi, xir, td, tB):
        d2 = euc_dist_sq(ap, vi)
        b = euc_busemann(vi, F.normalize(xir, p=2, dim=-1))
        return torch.exp(-d2 / (2.0 * td * td)) * torch.tanh(-b / tB)

    assert torch.autograd.gradcheck(g_lor, (a_p, v_in, xi_in, tau_d, tau_B), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradcheck(g_euc, (a.detach().requires_grad_(True), v_in, xi_in, tau_d, tau_B), eps=1e-6, atol=1e-4, rtol=1e-3)

    with torch.no_grad():
        val_o_lor = g_lor(a_p[:1], torch.zeros_like(v_in[:1]), xi_in[:1], tau_d, tau_B).abs().max().item()
        val_o_euc = g_euc(a[:1], torch.zeros_like(v_in[:1]), xi_in[:1], tau_d, tau_B).abs().max().item()
    assert val_o_lor == 0.0 and val_o_euc == 0.0
    print(f"  FP64 gradcheck PASSED (Lorentz & Euclidean) | g(o) max_abs: lor={val_o_lor:.2e}, euc={val_o_euc:.2e}")


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)

    test_gate1_geom_and_response(device)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    hcf_lor = HyperbolicCapabilityField(enc.model.visual, num_tasks=4, geometry="lorentz", use_native_stream=True).to(device)
    hcf_euc = HyperbolicCapabilityField(enc.model.visual, num_tasks=4, geometry="euclidean", use_native_stream=True).to(device)
    hcf_nonat = HyperbolicCapabilityField(enc.model.visual, num_tasks=4, geometry="lorentz", use_native_stream=False).to(device)

    p_lor = sum(p.numel() for p in hcf_lor.parameters() if p.requires_grad)
    p_euc = sum(p.numel() for p in hcf_euc.parameters() if p.requires_grad)
    p_nonat = sum(p.numel() for p in hcf_nonat.parameters() if p.requires_grad)
    assert p_lor == p_euc, f"Param mismatch: {p_lor} vs {p_euc}"
    print(f"\n=== GATE 8a: Param Parity -> Lor={p_lor:,}, Euc={p_euc:,}, NoNative={p_nonat:,} ===")

    with torch.no_grad():
        _, aR_l, aW_l = hcf_lor.encode_neurons()
        _, aR_e, aW_e = hcf_euc.encode_neurons()
        r_lor = float(lorentz_radius(aR_l).mean().item())
        r_euc = float(torch.linalg.norm(aR_e, dim=-1).mean().item())
    print(f"  Initial anchor radius mean -> Lor={r_lor:.4f}, Euc={r_euc:.4f}")

    # Gate 2: Zero origin v_t = 0 -> exact CLIP ViT recovery
    imgs, labels = next(iter(datasets_dict["SVHN"].train_loader))
    imgs, labels = imgs.to(device), labels.to(device)
    with torch.no_grad():
        base_out = wrapper(imgs, None, None, use_bf16=False)
        for tag, mod in [("Lorentz", hcf_lor), ("Euclidean", hcf_euc), ("NoNative", hcf_nonat)]:
            mod.eval()
            dw1_0, dw2_0, _ = mod.forward_capability_field([torch.zeros(32, device=device)], [1.0])
            out_0 = wrapper(imgs, dw1_0, dw2_0, use_bf16=False)
            max_dw = max(float(dw1_0.abs().max().item()), float(dw2_0.abs().max().item()))
            max_out = float((out_0 - base_out).abs().max().item())
            assert max_dw == 0.0 and max_out == 0.0, f"{tag} zero-origin failed: {max_dw}, {max_out}"
            print(f"=== GATE 2 [{tag}] Zero-Origin -> max|dW|={max_dw:.2e}, max|ViT_out_err|={max_out:.2e} ===")

    # Gate 3: Fast factorized residual-stream matrix aggregation vs explicit pairwise sum
    with torch.no_grad():
        hcf_lor.eval()
        f, aR, aW = hcf_lor.encode_neurons()
        z = hcf_lor._exp_o(hcf_lor.task_v[0].float())
        h_test = torch.randn_like(f) * 0.1
        g_R, g_W, _, _ = hcf_lor.compute_field_responses(f, h_test, aR, aW, [z], [1.0])
        M_R_fast, _, _ = hcf_lor._compute_messages(f, h_test, g_R, g_W)
        # Explicit pairwise check on target layer l=0 across all k=0..7
        v_W = (
            g_W.unsqueeze(-1) * hcf_lor.V_W(f).view(hcf_lor.N, hcf_lor.M_ch, hcf_lor.ch_dim)
            + hcf_lor.U_W(h_test).view(hcf_lor.N, hcf_lor.M_ch, hcf_lor.ch_dim)
        ).view(hcf_lor.L, hcf_lor.M, hcf_lor.M_ch, hcf_lor.ch_dim)
        fh = torch.cat([f, h_test], dim=-1)
        rel_R = (hcf_lor.rel_R_net(fh) / math.sqrt(hcf_lor.rel_dim)).view(hcf_lor.L, hcf_lor.M, hcf_lor.rel_dim)
        rel_W = (hcf_lor.rel_W_net(fh) / math.sqrt(hcf_lor.rel_dim)).view(hcf_lor.L, hcf_lor.M, hcf_lor.rel_dim)
        nat_s, rel_s = hcf_lor._channel_scales()
        A_R = F.softmax(hcf_lor.A_R_logits, dim=-1)  # [4, 8, 8]
        M_R_l0_pair = torch.zeros((hcf_lor.M, hcf_lor.M_ch, hcf_lor.ch_dim), device=device)
        inv_sqrt_M = 1.0 / math.sqrt(float(hcf_lor.M))
        for k in range(hcf_lor.L):
            C_nat = (hcf_lor.wR_cal[0] @ hcf_lor.wW_cal[k].t()) * inv_sqrt_M
            C_rel = (rel_R[0] @ rel_W[k].t()) * inv_sqrt_M
            C_tot = nat_s * C_nat + rel_s * C_rel  # [3072, 3072]
            for m in range(hcf_lor.M_ch):
                M_R_l0_pair[:, m, :] += A_R[m, 0, k] * (C_tot @ v_W[k, :, m, :])
        err_agg = float((M_R_fast[:hcf_lor.M] - M_R_l0_pair.reshape(hcf_lor.M, hcf_lor.D_f)).abs().max().item())
        assert err_agg < 1e-4, f"Aggregation equivalence error too high: {err_agg}"
        print(f"\n=== GATE 3: Factorized vs Explicit Pairwise Aggregation max_abs_err = {err_agg:.3e} ===")

    # Gate 4: Message-passing ablation necessity
    with torch.no_grad():
        hcf_lor.ablate_messages = True
        dw1_ab, dw2_ab, _ = hcf_lor.forward_task_deltas(0)
        hcf_lor.ablate_messages = False
        max_ab = max(float(dw1_ab.abs().max().item()), float(dw2_ab.abs().max().item()))
        assert max_ab == 0.0
        print(f"=== GATE 4: ablate_messages=True (z!=0) -> max|dW| = {max_ab:.2e} ===")

    # Gate 5: Gradient flow check across all components (Full & NoNative)
    for tag, mod in [("Lorentz-Full", hcf_lor), ("NoNative", hcf_nonat)]:
        mod.train()
        mod.zero_grad(set_to_none=True)
        dw1, dw2, _ = mod.forward_task_deltas(0)
        feats = wrapper(imgs, dw1, dw2, use_bf16=True)
        logits = heads["SVHN"](feats)
        loss = F.cross_entropy(logits.float(), labels)
        loss.backward()
        zero_or_bad = []
        comp_norms = {}
        for pname, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if "task_v." in pname and pname != "task_v.0":
                continue
            if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().max().item() == 0.0:
                zero_or_bad.append(pname)
            else:
                grp = pname.split(".")[0]
                comp_norms[grp] = round(comp_norms.get(grp, 0.0) + float(p.grad.norm().item()), 5)
        assert not zero_or_bad, f"[{tag}] Missing/zero/nonfinite grads: {zero_or_bad}"
        print(f"=== GATE 5 [{tag}] All {len(comp_norms)} param groups finite non-zero grads ===")
        print("  norms:", comp_norms)

    # Gate 6: Multi-point EC API test (K=1 match & K=2 non-additivity)
    with torch.no_grad():
        hcf_lor.eval()
        dw1_t0, dw2_t0, _ = hcf_lor.forward_task_deltas(0)
        dw1_k1, dw2_k1, _ = hcf_lor.forward_capability_field([hcf_lor.task_v[0]], [1.0])
        k1_err = max(float((dw1_t0 - dw1_k1).abs().max().item()), float((dw2_t0 - dw2_k1).abs().max().item()))
        dw1_t1, dw2_t1, _ = hcf_lor.forward_task_deltas(1)
        dw1_c, dw2_c, _ = hcf_lor.forward_capability_field([hcf_lor.task_v[0], hcf_lor.task_v[1]], [1.0, 1.0])
        nonadd = float(torch.linalg.norm(dw1_c - (dw1_t0 + dw1_t1)).item()) + float(torch.linalg.norm(dw2_c - (dw2_t0 + dw2_t1)).item())
        assert k1_err == 0.0 and nonadd > 1e-6
        print(f"\n=== GATE 6: EC Multi-Point API -> K=1 err={k1_err:.2e}, K=2 ||G(z1,z2)-G(z1)-G(z2)||_F={nonadd:.5f} ===")

    # Gate 7: Deterministic export & split-vs-merged FP32 equivalence
    with torch.no_grad():
        dw1_a, dw2_a, info = hcf_lor.forward_task_deltas(2)
        dw1_b, dw2_b, _ = hcf_lor.forward_task_deltas(2)
        det_err = max(float((dw1_a - dw1_b).abs().max().item()), float((dw2_a - dw2_b).abs().max().item()))
        out_split = wrapper(imgs[:16], dw1_a, dw2_a, use_bf16=False)
        out_merged = wrapper.forward_merged_fp32(imgs[:16], dw1_a, dw2_a)
        merge_abs = float((out_split - out_merged).abs().max().item())
        merge_rel = merge_abs / float(out_merged.abs().max().item())
        assert det_err == 0.0 and merge_abs < 1e-4
        print(f"=== GATE 7: deterministic err={det_err:.2e}, split vs merged FP32 max_abs={merge_abs:.2e} (rel={merge_rel:.2e}) ===")

    # Gate 8b: Init eta_l, SVHN init eval, GPU timing & peak VRAM
    eta_init = [round(float(x), 6) for x in info["eta_layer"].tolist()]
    ev_zs = evaluate_task(wrapper, heads["SVHN"], datasets_dict["SVHN"].test_loader, device, None, None, use_bf16=False)
    ev_init = evaluate_task(wrapper, heads["SVHN"], datasets_dict["SVHN"].test_loader, device, dw1_a, dw2_a, use_bf16=False)

    torch.cuda.reset_peak_memory_stats(device)
    hcf_lor.train()
    for _ in range(2):
        hcf_lor.zero_grad(set_to_none=True)
        d1, d2, _ = hcf_lor.forward_task_deltas(0)
        f_out = wrapper(imgs, d1, d2, use_bf16=True)
        F.cross_entropy(heads["SVHN"](f_out).float(), labels).backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        hcf_lor.zero_grad(set_to_none=True)
        d1, d2, _ = hcf_lor.forward_task_deltas(0)
        f_out = wrapper(imgs, d1, d2, use_bf16=True)
        F.cross_entropy(heads["SVHN"](f_out).float(), labels).backward()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) / 3.0 * 1000.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    diag0 = hcf_lor.collect_field_diagnostics(2)
    print(f"=== GATE 8b: Init & Budget ===")
    print(f"  init eta_layer (B5..B12): {eta_init}")
    print(f"  SVHN Val ZeroShot={ev_zs['acc']:.2f}% (CE={ev_zs['ce']:.4f}) vs Init HCF={ev_init['acc']:.2f}% (CE={ev_init['ce']:.4f})")
    print(f"  init diag: dh_norms={diag0['dh_norms']}, dh_step_cos={diag0['dh_step_cos']}, nat_frac_R={diag0['msg_ratios'][0]['nat_frac_R']}")
    print(f"  GPU Profile (bs=64): single-task fwd+bwd={step_ms:.1f} ms | peak VRAM={peak_gb:.2f} GB")
    print("  ALL 8 HRPEN v2 STAGE 0 GATES PASSED!")


if __name__ == "__main__":
    main()
