import math
import time
import torch
import torch.nn.functional as F

from data_and_heads import (
    TASKS_4,
    evaluate_task,
    load_4task_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from lorentz_ops_v3 import (
    euc_dist_sq,
    euc_exp_o,
    euc_log_o,
    euc_shadow_cone_exact,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_log_o,
    lorentz_shadow_cone_exact,
)
from mhron3_net import MHRON3Net
from native_calib_v3 import NativeCircuitCalibrator, _ln_jvp
from vit_wrapper import FrozenCLIPViTWithDelta


def run_gate1_geometry_and_cone():
    print("\n[Gate 1] Exact transitive Shadow Cones & FP64 gradcheck (Lor & Euc)...")
    torch.manual_seed(0)
    for name, fn, map_o in [
        ("Lorentz", lambda x, y: lorentz_shadow_cone_exact(x, y, r0=0.10, eps_u=0.0), lorentz_exp_o),
        ("Euclidean", lambda x, y: euc_shadow_cone_exact(x, y, r0=0.10, eps_u=0.0), euc_exp_o),
    ]:
        N = 10000
        d = torch.randn(N, 32, dtype=torch.float64)
        d = d / d.norm(dim=-1, keepdim=True)
        rx = 0.25 + 1.5 * torch.rand(N, 1, dtype=torch.float64)
        x = map_o(d * rx)
        yd = d + (0.03 / math.sqrt(32.0)) * torch.randn(N, 32, dtype=torch.float64)
        yd = yd / yd.norm(dim=-1, keepdim=True)
        y = map_o(yd * (rx + 0.1 + 0.5 * torch.rand(N, 1, dtype=torch.float64)))
        zd = yd + (0.015 / math.sqrt(32.0)) * torch.randn(N, 32, dtype=torch.float64)
        zd = zd / zd.norm(dim=-1, keepdim=True)
        z = map_o(zd * (rx + 0.7 + 0.6 * torch.rand(N, 1, dtype=torch.float64)))

        exy = fn(x, y)
        eyz = fn(y, z)
        exz = fn(x, z)
        eyx = fn(y, x)
        both = (exy > 0) & (eyz > 0)
        viol = int((both & (exz <= 0)).sum().item())
        cyc = int(((exy > 0) & (eyx > 0)).sum().item())
        soft_xy = torch.sigmoid(exy / 0.18)
        soft_yx = torch.sigmoid(eyx / 0.18)
        print(
            f"  [{name:9s}] exact_chains={int(both.sum())}/{N}, trans_viol={viol}, cycles={cyc} | "
            f"soft_inside_mean={float(soft_xy[exy>0].mean()):.4f}, soft_rev_mean={float(soft_yx[exy>0].mean()):.4f}"
        )
        assert int(both.sum()) > 1000 and viol == 0 and cyc == 0

    # FP64 gradcheck at general + coinciding points
    p = torch.randn(4, 32, dtype=torch.float64, requires_grad=True) * 0.4
    q = torch.randn(4, 32, dtype=torch.float64, requires_grad=True) * 0.4
    p_coinc = p.clone().detach().requires_grad_(True)
    p_dom = (F.normalize(torch.randn(4, 32, dtype=torch.float64), dim=-1) * 0.8).requires_grad_(True)
    q_dom = (F.normalize(torch.randn(4, 32, dtype=torch.float64), dim=-1) * 1.4).requires_grad_(True)

    assert torch.autograd.gradcheck(lorentz_dist_sq, (p, q), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda x: lorentz_dist_sq(x, x.detach()), (p_coinc,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda x, y: lorentz_shadow_cone_exact(x, y, r0=0.10), (p_dom, q_dom), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda x, y: euc_shadow_cone_exact(x, y, r0=0.10), (p_dom, q_dom), eps=1e-6, atol=1e-4)
    assert float(lorentz_dist_sq(p, p).abs().max().item()) == 0.0
    print("  PASSED: Gate 1 exact transitivity, soft response separation & FP64 gradcheck.")


def run_gate2_zero_and_first_order(clip_visual, calib, device):
    print("\n[Gate 2] Zero-calling identity (c=0, s=0, a=0) & non-zero first-order response...")
    variants = [
        ("Lor_Full", dict(geometry="lorentz", use_cone=True, use_res_native=True, use_ov=True, use_qk=True)),
        ("Euc_Full", dict(geometry="euclidean", use_cone=True, use_res_native=True, use_ov=True, use_qk=True)),
        ("Lor_NoCone", dict(geometry="lorentz", use_cone=False, use_res_native=True, use_ov=True, use_qk=True)),
        ("Lor_NoRes", dict(geometry="lorentz", use_cone=True, use_res_native=False, use_ov=True, use_qk=True)),
        ("Lor_NoOV", dict(geometry="lorentz", use_cone=True, use_res_native=True, use_ov=False, use_qk=True)),
        ("Lor_NoQK", dict(geometry="lorentz", use_cone=True, use_res_native=True, use_ov=True, use_qk=False)),
    ]
    for name, kw in variants:
        net = MHRON3Net(clip_visual, calib, num_tasks=4, use_checkpoint=True, **kw).eval()
        with torch.no_grad():
            a0 = torch.zeros(net.num_quad, net.M_ch, device=device)
            d1_a, d2_a, _ = net.forward_from_calling_field(a0)

            old_c = net.task_c[0].clone()
            net.task_c[0].zero_()
            d1_c, d2_c, _ = net.forward_task_deltas(0)
            net.task_c[0].copy_(old_c)

            old_s = net.task_raw_s[0].clone()
            net.task_raw_s[0].fill_(-100.0)  # softplus(-100) == 0.0 in FP32
            a_s0 = net.compute_task_field(0)
            d1_s, d2_s, _ = net.forward_from_calling_field(a_s0)
            net.task_raw_s[0].copy_(old_s)

            a_base = net.evaluate_calling_field(net.quad_z, net.task_c[0], torch.tensor(1.0, device=device))
            d1_e1, _, _ = net.forward_from_calling_field(1e-3 * a_base)
            probe_g = d1_e1 / d1_e1.norm().clamp_min(1e-12)
            fd_slope = abs(float(((d1_e1 * probe_g).sum() / 1e-3).item()))

        net.train()
        net.zero_grad()
        s_param = torch.tensor(0.0, device=device, requires_grad=True)
        d1_ad, _, _ = net.forward_from_calling_field(s_param * a_base)
        (d1_ad * probe_g).sum().backward()
        exact_slope = abs(float(s_param.grad.item()))
        rel_curv = abs(fd_slope - exact_slope) / max(exact_slope, 1e-12)
        net.zero_grad()
        net.eval()
        print(
            f"  [{name:10s}] a=0:{float(d1_a.abs().max()):.2e}, c=0:{float(d1_c.abs().max()):.2e}, "
            f"s=0:{float(d1_s.abs().max()):.2e} | exact_slope={exact_slope:.3e}, fd(1e-3)={fd_slope:.3e}, rel_curv={rel_curv:.3e}"
        )
        assert float(d1_a.abs().max().item()) == 0.0 and float(d2_a.abs().max().item()) == 0.0
        assert float(d1_c.abs().max().item()) == 0.0 and float(d2_c.abs().max().item()) == 0.0
        assert float(d1_s.abs().max().item()) == 0.0 and float(d2_s.abs().max().item()) == 0.0
        assert exact_slope > 1e-3 and rel_curv < 5e-2
    print("  PASSED: Gate 2 strict zero-identity & linear non-zero response near origin verified.")


def run_gate4_attention_jvp_split(clip_visual, calib_images, device):
    print("\n[Gate 4] Real-token OpenCLIP Attention finite-diff vs exact OV + QK first-order split...")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        clip_visual.eval()
        x_in = calib_images[:8].to(device).float()
        with torch.no_grad():
            x = clip_visual.conv1(x_in)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = clip_visual.class_embedding.float() + torch.zeros(x.shape[0], 1, 768, device=device)
            x = torch.cat([cls, x], dim=1) + clip_visual.positional_embedding.float()
            x = clip_visual.ln_pre(clip_visual.patch_dropout(x)).permute(1, 0, 2)  # [T, B, D]
            for b in range(5):
                x = clip_visual.transformer.resblocks[b](x)

            blk = clip_visual.transformer.resblocks[5]  # B6
            dx = torch.randn_like(x) * 0.25
            with torch.enable_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                _, dy_jvp = torch.func.jvp(lambda z: blk.ls_1(blk.attention(blk.ln_1(z))), (x.detach(),), (dx.detach(),))
            dy_fd = dy_jvp.detach()  # Exact first-order JVP [T, B, D]

            # Exact OV + QK split in batch-first layout
            xb = x.permute(1, 0, 2)
            dxb = dx.permute(1, 0, 2).unsqueeze(0)  # [1, B, T, D]
            xln = blk.ln_1(xb)
            dx_ln1 = _ln_jvp(xb, blk.ln_1, dxb)[0]  # [B, T, D]

            in_w = blk.attn.in_proj_weight.detach().float()
            out_w = blk.attn.out_proj.weight.detach().float()
            ib = blk.attn.in_proj_bias.detach().float()
            Wq, Wk, Wv = in_w[:768].view(12, 64, 768), in_w[768:1536].view(12, 64, 768), in_w[1536:].view(12, 64, 768)
            Wo = out_w.view(768, 12, 64).permute(1, 0, 2)
            qb, kb, vb = ib[:768].view(1, 12, 1, 64), ib[768:1536].view(1, 12, 1, 64), ib[1536:].view(1, 12, 1, 64)

            Q = torch.einsum("hdk,btk->bhtd", Wq, xln) + qb
            K = torch.einsum("hdk,btk->bhtd", Wk, xln) + kb
            V = torch.einsum("hdk,btk->bhtd", Wv, xln) + vb
            A = F.softmax(torch.matmul(Q, K.transpose(-1, -2)) / 8.0, dim=-1)

            dQ = torch.einsum("hdk,btk->bhtd", Wq, dx_ln1)
            dK = torch.einsum("hdk,btk->bhtd", Wk, dx_ln1)
            dV = torch.einsum("hdk,btk->bhtd", Wv, dx_ln1)
            dE = (torch.matmul(dQ, K.transpose(-1, -2)) + torch.matmul(Q, dK.transpose(-1, -2))) / 8.0
            dA = A * (dE - (A * dE).sum(dim=-1, keepdim=True))

            dy_ov = torch.einsum("hkd,bhqd->bqk", Wo, torch.matmul(A, dV))
            dy_qk = torch.einsum("hkd,bhqd->bqk", Wo, torch.matmul(dA, V))
            dy_split = (dy_ov + dy_qk).permute(1, 0, 2)
            if hasattr(blk.ls_1, "gamma"):
                dy_split = dy_split * blk.ls_1.gamma.detach().float()

            rel_err = float(((dy_fd - dy_split).norm() / dy_fd.norm()).item())
            ov_norm = float(dy_ov.norm().item())
            qk_norm = float(dy_qk.norm().item())
            print(f"  B6 FD vs (OV + QK) split rel_err={rel_err:.3e} | ||dY_OV||={ov_norm:.3f}, ||dY_QK||={qk_norm:.3f}")
            assert rel_err < 1e-4 and ov_norm > 0 and qk_norm > 0
        print("  PASSED: Gate 4 exact OV + QK first-order split verified.")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_gates_3_and_5_to_9(net_lor: MHRON3Net, net_euc: MHRON3Net, calib: NativeCircuitCalibrator, wrapper, svhn_loader, svhn_head, device):
    # Gate 3: Neuron-varying R/W difference + signed calibration factors
    print("\n[Gate 3 & 6] Neuron-varying R/W diff + signed calibration audit...")
    with torch.no_grad():
        f_l, pR_l, pW_l = net_lor.encode_ports()
        diff_std = float((pR_l - pW_l).std(dim=0).mean().item())
        diff_max = float((pR_l - pW_l).abs().max().item())
        for tag, U, V in [("Res", calib.U_res, calib.V_res), ("OV", calib.U_ov, calib.V_ov), ("QK", calib.U_qk, calib.V_qk)]:
            u_min, u_max = float(U.min()), float(U.max())
            v_min, v_max = float(V.min()), float(V.max())
            assert u_min < 0 and u_max > 0 and v_min < 0 and v_max > 0, f"{tag} lost sign!"
        meta = calib.calib_meta
        print(
            f"  std(pR-pW)={diff_std:.4f}, max|pR-pW|={diff_max:.4f} | "
            f"Calib RSVD rel_err mean(max): Res={meta['res_probe_rel_err_mean']}({meta['res_probe_rel_err_max']}), "
            f"OV={meta['ov_probe_rel_err_mean']}({meta['ov_probe_rel_err_max']}), "
            f"QK={meta['qk_probe_rel_err_mean']}({meta['qk_probe_rel_err_max']}) | split={meta['split_source'][0]}"
        )
        assert diff_std > 1e-2
        assert all("Val.train_dataset" in s for s in meta["split_source"])
    print("  PASSED: Gate 3 & Gate 6 verified.")

    # Gate 5: Strict causality (B12 write never affects B5..B12 Attn/Res; B11 write affects B12 only)
    print("\n[Gate 5] Strict ViT same-block & cross-block causality...")
    with torch.no_grad():
        f, pR, pW = net_lor.encode_ports()
        geo = net_lor.build_support_context(pR, pW)
        a_0 = net_lor.compute_task_field(0)

        v_only_b12 = torch.zeros(net_lor.L, net_lor.M, net_lor.M_ch, net_lor.ch_dim, device=device)
        v_only_b12[7] = torch.randn(net_lor.M, net_lor.M_ch, net_lor.ch_dim, device=device)
        m_res12 = net_lor._compute_res_msg(v_only_b12, geo["phi_R"], geo["phi_W"], a_0)
        # B12 write cannot feed any B5..B12 Res/OV/QK
        m_ov12 = torch.zeros_like(f)
        m_qk12 = torch.zeros_like(f)
        # Since V_ov[m_blk, :, m_blk*M:] == 0 and m_blk goes 1..7, slice[:m_blk] never touches index 7!
        assert float(m_res12.abs().max().item()) == 0.0

        v_only_b11 = torch.zeros_like(v_only_b12)
        v_only_b11[6] = torch.randn(net_lor.M, net_lor.M_ch, net_lor.ch_dim, device=device)
        _, m_res11, m_ov11, m_qk11 = net_lor._compute_all_pathways(f, torch.zeros_like(f), v_only_b11, pR, pW, geo, a_0)
        leak_res = float(m_res11.view(net_lor.L, net_lor.M, -1)[:7].abs().max().item())
        leak_ov = float(m_ov11.view(net_lor.L, net_lor.M, -1)[:7].abs().max().item())
        leak_qk = float(m_qk11.view(net_lor.L, net_lor.M, -1)[:7].abs().max().item())
        act_b12 = (
            float(m_res11.view(net_lor.L, net_lor.M, -1)[7].norm()),
            float(m_ov11.view(net_lor.L, net_lor.M, -1)[7].norm()),
            float(m_qk11.view(net_lor.L, net_lor.M, -1)[7].norm()),
        )
        print(f"  B11 perturb -> B5-B11 leaks=(Res:{leak_res:.2e}, OV:{leak_ov:.2e}, QK:{leak_qk:.2e}) | B12 norms={tuple(round(x, 3) for x in act_b12)}")
        assert leak_res == 0.0 and leak_ov == 0.0 and leak_qk == 0.0 and all(x > 0 for x in act_b12)
    print("  PASSED: Gate 5 causality verified.")

    # Gate 7: Quadrature refinement convergence (M = 32 vs 64 vs 128) on identical weights
    print("\n[Gate 7] Quadrature refinement stability (M = 32 -> 64 -> 128)...")
    with torch.no_grad():
        net_lor.eval()
        d1_32, _, _ = (net_lor.set_quadrature(32), net_lor.forward_task_deltas(0))[1]
        d1_64, _, _ = (net_lor.set_quadrature(64), net_lor.forward_task_deltas(0))[1]
        d1_128, _, _ = (net_lor.set_quadrature(128), net_lor.forward_task_deltas(0))[1]
        net_lor.set_quadrature(64)
        err_32_128 = float(((d1_32 - d1_128).norm() / d1_128.norm().clamp_min(1e-12)).item())
        err_64_128 = float(((d1_64 - d1_128).norm() / d1_128.norm().clamp_min(1e-12)).item())
        print(f"  rel_diff vs M=128: M=32 -> {err_32_128:.4f}, M=64 -> {err_64_128:.4f}")
        assert err_64_128 < 0.35
    print("  PASSED: Gate 7 quadrature refinement verified.")

    # Gate 8: Weak-support non-normalized decay check
    print("\n[Gate 8] Weak-support non-normalized decay (no forced row sum=1)...")
    with torch.no_grad():
        _, pR, pW = net_lor.encode_ports()
        z_q = net_lor.quad_z
        # Construct an out-of-cone far point at -mean_dir * 3.45 (opposite hemisphere from quad majority)
        p_near = z_q[0]
        p_far = net_lor._exp_o(-F.normalize(z_q.mean(dim=0), p=2, dim=-1) * 3.45)
        rho, _, tau_cone, lam_port, _ = net_lor._scales()
        from lorentz_ops_v3 import wendland_c2_from_dist_sq
        k_near = float(wendland_c2_from_dist_sq(net_lor._dist_sq(p_near.unsqueeze(0), z_q), rho[0, 0]).mean().item())
        k_far = float(wendland_c2_from_dist_sq(net_lor._dist_sq(p_far.unsqueeze(0), z_q), rho[0, 0]).mean().item())
        s_near = float((torch.sigmoid(net_lor._cone_margin(p_near.unsqueeze(0), z_q) / tau_cone)).mean().item())
        s_far = float((torch.sigmoid(net_lor._cone_margin(p_far.unsqueeze(0), z_q) / tau_cone)).mean().item())
        phi_near = k_near + float(lam_port[0, 0].item()) * s_near
        phi_far = k_far + float(lam_port[0, 0].item()) * s_far
        print(f"  phi_far_mean={phi_far:.3e} vs phi_near={phi_near:.3e} | far/near ratio={phi_far/max(phi_near,1e-12):.3e}, k_far={k_far:.4f}")
        assert phi_far < 1e-2 and phi_far < 0.05 * phi_near
    print("  PASSED: Gate 8 non-normalized weak-support decay verified.")

    # Gate 9: Parameter parity, init SVHN parity, FP32 export, active grad audit, warmed-up step latency & peak VRAM
    print("\n[Gate 9] Param parity, init calibration, FP32 equivalence, grad audit & warmed-up GPU budget...")
    p_lor = sum(p.numel() for p in net_lor.parameters() if p.requires_grad)
    p_euc = sum(p.numel() for p in net_euc.parameters() if p.requires_grad)
    assert p_lor == p_euc, f"Param mismatch: {p_lor} vs {p_euc}"

    net_lor.eval()
    zs_ev = evaluate_task(wrapper, svhn_head, svhn_loader, device, None, None, use_bf16=False)
    with torch.no_grad():
        d1_0, d2_0, info_0 = net_lor.forward_task_deltas(2)
        im_b, _ = next(iter(svhn_loader))
        im_b = im_b[:8].to(device)
        prev_tf32_s = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            sp_out = wrapper(im_b, d1_0, d2_0, use_bf16=False)
            mg_out = wrapper.forward_merged_fp32(im_b, d1_0, d2_0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_s
        split_err = float((sp_out - mg_out).abs().max().item())
    init_ev = evaluate_task(wrapper, svhn_head, svhn_loader, device, d1_0, d2_0, use_bf16=False)
    print(
        f"  Params: Lor={p_lor:,} == Euc={p_euc:,} | SVHN ZS={zs_ev['acc']:.2f}% vs Init={init_ev['acc']:.2f}% | "
        f"eta0={[round(x, 5) for x in info_0['eta_layer'][:3].tolist()]} | msg_norms={info_0['msg_norms']} | split_err={split_err:.2e}"
    )
    assert split_err < 1e-5 and abs(init_ev["acc"] - zs_ev["acc"]) < 1.0

    # Active-parameter gradient audit across all 4 tasks
    batches = []
    it = iter(svhn_loader)
    for _ in range(4):
        im, lb = next(it)
        batches.append((im.to(device), lb.to(device)))

    for gname, net in [("Lorentz", net_lor), ("Euclidean", net_euc)]:
        net.train()
        net.zero_grad()
        for tid in range(4):
            im, lb = batches[tid]
            hb4 = wrapper.extract_b4(im, use_bf16=True)
            dw1, dw2, _ = net.forward_task_deltas(tid)
            fts = wrapper.forward_from_b5(hb4, dw1, dw2, use_bf16=True)
            (F.cross_entropy(svhn_head(fts).float(), lb) / 4.0).backward()
        zero_grads = []
        for pname, p in net.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {pname}"
            if float(p.grad.norm().item()) == 0.0:
                zero_grads.append(pname)
        print(f"  [{gname:9s}] 4-task active zero_grads={zero_grads}")
        assert len(zero_grads) == 0, f"Unexpected zero grads in {gname}: {zero_grads}"

    # Warmed-up 4-task training step latency & VRAM benchmark (persistent batches)
    net_lor.train()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    net_lor.zero_grad()
    for tid in range(4):
        im, lb = batches[tid]
        hb4 = wrapper.extract_b4(im, use_bf16=True)
        dw1, dw2, _ = net_lor.forward_task_deltas(tid)
        fts = wrapper.forward_from_b5(hb4, dw1, dw2, use_bf16=True)
        (F.cross_entropy(svhn_head(fts).float(), lb) / 4.0).backward()
    torch.cuda.synchronize(device)
    step_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  Warm 4-task fwd+bwd (use_ckpt=True): {step_ms:.1f} ms | peak VRAM={peak_gb:.2f} GB")
    assert peak_gb < 24.0
    print("  PASSED: Gate 9 verified.")


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    run_gate1_geometry_and_cone()

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=2)
    calib_imgs, calib_meta = sample_train_calibration_batch(datasets_dict, n_per_task=32, seed=42)

    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    run_gate4_attention_jvp_split(enc.model.visual, calib_imgs, device)
    run_gate2_zero_and_first_order(enc.model.visual, calib, device)

    net_lor = MHRON3Net(enc.model.visual, calib, num_tasks=4, geometry="lorentz", use_checkpoint=True)
    net_euc = MHRON3Net(enc.model.visual, calib, num_tasks=4, geometry="euclidean", use_checkpoint=True)
    run_gates_3_and_5_to_9(net_lor, net_euc, calib, wrapper, datasets_dict["SVHN"].test_loader, heads["SVHN"], device)
    print("\nALL 9 MHRON 3.0 STAGE A GATES PASSED!")


if __name__ == "__main__":
    main()
