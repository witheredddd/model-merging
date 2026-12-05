import math
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_and_heads import evaluate_task, load_4task_datasets, load_clip_and_heads
from lorentz_ops import (
    euc_gromov_prod,
    euc_shadow_cone_entail,
    euc_smooth_dist,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_gromov_prod,
    lorentz_shadow_cone_entail,
    lorentz_smooth_dist,
)
from mhron_net import MHRON2Net
from vit_wrapper import FrozenCLIPViTWithDelta


def run_gate1_fp64_gradcheck():
    print("\n[Gate 1] FP64 gradcheck & zero-diagonal smooth distance...")
    torch.manual_seed(0)
    p = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    q = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    p_co = p.clone().detach().requires_grad_(True)
    p_zero = torch.zeros(2, 8, dtype=torch.float64, requires_grad=True)

    # Coincidence zero checks
    assert float(lorentz_smooth_dist(p, p).max().item()) < 1e-14
    assert float(euc_smooth_dist(p, p).max().item()) < 1e-14
    assert float(lorentz_dist_sq(p, p).max().item()) < 1e-14

    # Bounded-radius points for shadow cone (matches network domain r >= 0.20)
    src_r = torch.randn(3, 8, dtype=torch.float64)
    src_r = (src_r / src_r.norm(dim=-1, keepdim=True) * 0.85).requires_grad_(True)
    dst_r = torch.randn(3, 8, dtype=torch.float64)
    dst_r = (dst_r / dst_r.norm(dim=-1, keepdim=True) * 1.45).requires_grad_(True)

    assert torch.autograd.gradcheck(lambda a, b: lorentz_dist_sq(a, b).sum(), (p, q), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a: lorentz_dist_sq(a, a.detach()).sum(), (p_co,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a: lorentz_dist_sq(a, q[:2]).sum(), (p_zero,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a, b: lorentz_smooth_dist(a, b).sum(), (p, q), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a, b: lorentz_gromov_prod(a, b).sum(), (p, q), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a, b: lorentz_shadow_cone_entail(a, b).sum(), (src_r, dst_r), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a, b: euc_gromov_prod(a, b).sum(), (p, q), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda a, b: euc_shadow_cone_entail(a, b).sum(), (src_r, dst_r), eps=1e-6, atol=1e-4)
    print("  PASSED: FP64 gradcheck & d(x,x)==0 verified for Lor & Euc.")


def run_gate2_shadow_cone_dag():
    print("\n[Gate 2] Shadow Cone directed asymmetry & multi-parent synthesis...")
    # Parent 1 and Parent 2 along distinct orthogonal unit axes at r=0.5, Child along normalized average at r=1.8
    d = 16
    e1 = torch.zeros(d); e1[0] = 1.0
    e2 = torch.zeros(d); e2[1] = 1.0
    ec = F.normalize(e1 + e2, p=2, dim=0)
    # Place parent1/parent2 at r=0.45, child at r=1.6 along same subspace? Wait: aperture at r=0.45 is asin(0.9*0.05/sinh(0.452))~5.5 deg
    # Test single-parent cone containment + reverse asymmetry AND multi-parent overlap at wider r=0.20 (aperture ~ 13 deg)
    v_p1 = e1 * 0.25
    v_p2 = F.normalize(e1 + 0.15 * e2, p=2, dim=0) * 0.25
    v_child = F.normalize(e1 + 0.075 * e2, p=2, dim=0) * 1.40

    for name, exp_fn, ent_fn in [
        ("Lorentz", lorentz_exp_o, lorentz_shadow_cone_entail),
        ("Euclidean", lambda x: x, euc_shadow_cone_entail),
    ]:
        p1, p2, ch = exp_fn(v_p1), exp_fn(v_p2), exp_fn(v_child)
        e_p1_ch = float(ent_fn(p1, ch).item())
        e_ch_p1 = float(ent_fn(ch, p1).item())
        e_p2_ch = float(ent_fn(p2, ch).item())
        e_ch_p2 = float(ent_fn(ch, p2).item())
        print(f"  [{name:9s}] Ent(p1->ch)={e_p1_ch:+.4f}, Ent(ch->p1)={e_ch_p1:+.4f} | Ent(p2->ch)={e_p2_ch:+.4f}, Ent(ch->p2)={e_ch_p2:+.4f}")
        assert e_p1_ch > 0.0 and e_p2_ch > 0.0, f"{name}: child should lie inside BOTH parent cones"
        assert e_ch_p1 < 0.0 and e_ch_p2 < 0.0, f"{name}: reverse entailment must be negative"
        assert abs(e_p1_ch - e_ch_p1) > 1.0, f"{name}: asymmetry too weak"
    print("  PASSED: Shadow Cone is strictly directed/asymmetric and supports multi-parent DAG.")


def run_gate3_zero_identity(wrapper, clip_visual, calib_imgs, device):
    print("\n[Gate 3] Tri-path exact zero-identity (z_p=o, s=0, D(h=0)-D(0))...")
    torch.manual_seed(7)
    test_x = torch.randn(4, 3, 224, 224, device=device)
    with torch.no_grad():
        base_out = wrapper(test_x, None, None, use_bf16=False)

    configs = [
        ("Lor_Full", dict(geometry="lorentz")),
        ("Euc_Full", dict(geometry="euclidean")),
        ("Lor_NoCone", dict(geometry="lorentz", use_cone=False)),
        ("Lor_NoQK", dict(geometry="lorentz", use_qk=False)),
        ("Lor_NoOV", dict(geometry="lorentz", use_ov=False)),
        ("Lor_NoRes", dict(geometry="lorentz", use_res_routing=False)),
    ]
    for tag, kw in configs:
        net = MHRON2Net(clip_visual, calib_images=calib_imgs, num_tasks=4, num_points=4, **kw).to(device).eval()
        with torch.no_grad():
            f, _, _ = net.encode_neurons()
            d1_dec0, d2_dec0 = net.decode_deltas(f, torch.zeros_like(f))
            err_dec0 = max(float(d1_dec0.abs().max().item()), float(d2_dec0.abs().max().item()))

            v_zero = [torch.zeros(net.d, device=device) for _ in range(4)]
            d1_zo, d2_zo, _ = net.forward_capability_field(v_zero, [0.25] * 4, amp_s=1.0)
            out_zo = wrapper(test_x, d1_zo, d2_zo, use_bf16=False)
            err_dw_zo = max(float(d1_zo.abs().max().item()), float(d2_zo.abs().max().item()))
            err_out_zo = float((out_zo - base_out).abs().max().item())

            v_nz = [p for p in net.task_v[0]]
            d1_s0, d2_s0, _ = net.forward_capability_field(v_nz, [0.25] * 4, amp_s=0.0)
            out_s0 = wrapper(test_x, d1_s0, d2_s0, use_bf16=False)
            err_dw_s0 = max(float(d1_s0.abs().max().item()), float(d2_s0.abs().max().item()))
            err_out_s0 = float((out_s0 - base_out).abs().max().item())

            print(f"  [{tag:10s}] dec(0)={err_dec0:.2e} | z=o dW={err_dw_zo:.2e}, out={err_out_zo:.2e} | s=0 dW={err_dw_s0:.2e}, out={err_out_s0:.2e}")
            assert max(err_dec0, err_dw_zo, err_out_zo, err_dw_s0, err_out_s0) < 1e-12
    print("  PASSED: Exact zero-identity verified across all variants.")


def run_gate4_clip_native_ops(net, clip_visual, calib_imgs, device):
    print("\n[Gate 4a/4b/4c] CLIP Native QK/OV decomposition, LN1 Jacobian & real-token MHA equivalence...")
    cops = net.clip_ops
    print("  [Bias Audit]", cops.bias_audit)
    with torch.no_grad():
        # Check analytical LN1 Jacobian against autograd.functional.jacobian on a single token vector
        blk0 = clip_visual.transformer.resblocks[net.block_indices[0]]
        x_single = torch.randn(1, 768, device=device, dtype=torch.float64)
        g = blk0.ln_1.weight.detach().double()
        eps = float(blk0.ln_1.eps)
        def _ln_fn(v):
            mu = v.mean(-1, keepdim=True)
            xc = v - mu
            var = (xc * xc).mean(-1, keepdim=True)
            return g * xc * torch.rsqrt(var + eps)
        J_auto = torch.autograd.functional.jacobian(_ln_fn, x_single).squeeze(0).squeeze(1)
        mu = x_single.mean(-1, keepdim=True)
        xc = x_single - mu
        inv_std = torch.rsqrt((xc * xc).mean(-1, keepdim=True) + eps)
        n_norm = xc * inv_std
        eye = torch.eye(768, dtype=torch.float64, device=device)
        ones = torch.full((768, 768), 1.0 / 768.0, dtype=torch.float64, device=device)
        J_ana = g.unsqueeze(1) * (inv_std * (eye - ones) - (n_norm.t() @ n_norm) * inv_std / 768.0)
        j_err = float((J_auto - J_ana).abs().max().item())
        print(f"  [LN1 Jacobian check] max_abs_err={j_err:.3e}")
        assert j_err < 1e-10

        f, aR, aW = net.encode_neurons()
        reg_ctx = net.build_region_context(f, aR, aW)
        P_R, P_W = reg_ctx["P_R"], reg_ctx["P_W"]

        # Gate 4a: QK factorized vs explicit (1/sqrt(d_h)) J_ln1^T W_Q^T W_K J_ln1
        psi_fac = cops.compute_qk_compat(P_R, P_W)  # [8, 12, 32, 32]
        max_4a = 0.0
        for l_s in range(cops.L):
            J = cops.J_ln1[l_s]
            for h_i in range(cops.H):
                B_exp = (1.0 / math.sqrt(cops.d_h)) * J.t() @ cops.Wq_raw[l_s, h_i].t() @ cops.Wk_raw[l_s, h_i] @ J
                psi_exp = P_R[l_s] @ B_exp @ P_W[l_s].t()
                max_4a = max(max_4a, float((psi_fac[l_s, h_i] - psi_exp).abs().max().item()))
        print(f"  [Gate 4a QK explicit vs factorized] max_abs_err={max_4a:.3e}")
        assert max_4a < 1e-5

        # Gate 4b: OV compatibility & content transform vs explicit W_O W_V J_ln1
        chi_fac = cops.compute_ov_compat(P_R, P_W)
        x_in = torch.randn(cops.L, net.R, 768, device=device)
        A_lh = reg_ctx["A_lh"]
        g_ov = net.g_ov_head
        y_fac = cops.apply_ov_per_head(x_in, A_lh, g_ov)
        max_4b_chi, max_4b_y = 0.0, 0.0
        for l_s in range(cops.L):
            J = cops.J_ln1[l_s]
            y_exp = torch.zeros_like(y_fac[l_s])
            for h_i in range(cops.H):
                C_exp = cops.Wo[l_s, h_i] @ cops.Wv_raw[l_s, h_i] @ J
                chi_exp = P_R[l_s] @ C_exp @ P_W[l_s].t()
                max_4b_chi = max(max_4b_chi, float((chi_fac[l_s, h_i] - chi_exp).abs().max().item()))
                y_exp = y_exp + g_ov[l_s, h_i] * ((A_lh[l_s, h_i] @ x_in[l_s]) @ C_exp.t())
            max_4b_y = max(max_4b_y, float((y_fac[l_s] - y_exp).abs().max().item()))
        print(f"  [Gate 4b OV compat/apply vs explicit] chi_err={max_4b_chi:.3e}, y_err={max_4b_y:.3e}")
        assert max(max_4b_chi, max_4b_y) < 1e-5

        # Gate 4c: Real-token end-to-end OpenCLIP MHA equivalence across B5-B12
        v = clip_visual
        imgs = calib_imgs[:4].to(device).float()
        x = v.conv1(imgs)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.float() + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=torch.float32, device=device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.float()
        x = v.ln_pre(v.patch_dropout(x)).permute(1, 0, 2)
        blk_map = {idx: s for s, idx in enumerate(net.block_indices)}
        max_4c = 0.0
        for idx, blk in enumerate(v.transformer.resblocks):
            if idx in blk_map:
                s = blk_map[idx]
                ref_out = blk.attention(blk.ln_1(x))
                our_out = cops.forward_mha_reference(s, x, blk.ln_1)
                max_4c = max(max_4c, float((ref_out - our_out).abs().max().item()))
            x = blk(x)
        print(f"  [Gate 4c real-token MHA vs OpenCLIP] max_abs_err={max_4c:.3e}")
        assert max_4c < 1e-5
    print("  PASSED: Gate 4a/4b/4c verified.")


def run_gates_5_to_11(wrapper, clip_visual, svhn_loader, svhn_head, calib_imgs, device):
    net_lor = MHRON2Net(clip_visual, calib_images=calib_imgs, num_tasks=4, num_points=4, geometry="lorentz").to(device)
    net_euc = MHRON2Net(clip_visual, calib_images=calib_imgs, num_tasks=4, num_points=4, geometry="euclidean").to(device)

    # Gate 5: Dual normalizations + Wendland Gaussian positioning tail outside support
    print("\n[Gate 5] Dual normalization invariants & Gaussian tail gradient...")
    net_lor.eval()
    with torch.no_grad():
        f, aR, aW = net_lor.encode_neurons()
        _, _, m_tR, m_tW, a_scat = net_lor.compute_region_memberships(aR, aW)
        err_mR = float((m_tR.sum(dim=1) - 1.0).abs().max().item())
        err_mW = float((m_tW.sum(dim=1) - 1.0).abs().max().item())
        err_sc = float((a_scat.sum(dim=2) - 1.0).abs().max().item())
        assert max(err_mR, err_mW, err_sc) < 1e-4

    net_tail = MHRON2Net(clip_visual, calib_images=calib_imgs, num_tasks=4, num_points=4, geometry="lorentz").to(device)
    with torch.no_grad():
        # Push region 0 far outside rho_reg so Wendland is strictly 0 while tail provides smooth positioning grad
        net_tail.region_raw_rad.data[0] = 6.0  # near r_max = 3.50
        f_t, aR_t, aW_t = net_tail.encode_neurons()
        u0 = net_tail.region_points()[0]
        _, rho_reg, _ = net_tail._rho_tau_scales()
        d_r0 = torch.sqrt(net_tail._dist_sq(aR_t, u0.view(1, 1, -1)).clamp_min(0.0))
        inside_frac = float((d_r0[:, 0] < rho_reg[0, 0]).float().mean().item())
    net_tail.zero_grad()
    _, aR_g, aW_g = net_tail.encode_neurons()
    m_R_g, _, _, _, _ = net_tail.compute_region_memberships(aR_g.detach(), aW_g.detach())
    loss_pos = (m_R_g[:, :, 0] ** 2).sum()
    loss_pos.backward()
    g_dir0 = float(net_tail.region_dir.grad[0].norm().item())
    g_rad0 = float(net_tail.region_raw_rad.grad[0].abs().item())
    print(f"  norm_errs=({err_mR:.2e},{err_mW:.2e},{err_sc:.2e}) | far-region inside_wendland={inside_frac:.4f}, grad_dir0={g_dir0:.3e}, grad_rad0={g_rad0:.3e}")
    assert (g_dir0 > 0.0 or g_rad0 > 0.0)
    print("  PASSED: Dual normalizations & smooth positioning gradient verified.")

    # Gate 6: Residual causal mask (l' <= l) + zero static contamination
    print("\n[Gate 6] Residual causal mask (l' <= l) & zero static contamination...")
    net_lor.eval()
    with torch.no_grad():
        f, aR, aW = net_lor.encode_neurons()
        reg_ctx = net_lor.build_region_context(f, aR, aW)
        A_res = reg_ctx["A_res"]  # [L, R, L, R]
        upper_leak = 0.0
        for ld in range(net_lor.L):
            for ls in range(ld + 1, net_lor.L):
                upper_leak = max(upper_leak, float(A_res[ld, :, ls, :].abs().max().item()))
        assert upper_leak == 0.0

        # Zero static contamination: h=0, M_hlof=0 => M_ov=0, M_res=0 even though e_rl != 0
        z_0 = torch.zeros_like(f)
        M_ov_z, M_res_z = net_lor._compute_mhron_messages(z_0, z_0, z_0, reg_ctx, apply_scale=True)
        assert float(M_ov_z.abs().max().item()) == 0.0 and float(M_res_z.abs().max().item()) == 0.0

        # Perturb block B12 dynamic M_hlof only -> blocks B5..B11 M_res must change by exactly 0.0!
        M_test = torch.zeros_like(f)
        M_test.view(net_lor.L, net_lor.M, net_lor.D_f)[7] = torch.randn(net_lor.M, net_lor.D_f, device=device)
        _, M_res_p = net_lor._compute_mhron_messages(z_0, M_test, M_test, reg_ctx, apply_scale=True)
        low_leak = float(M_res_p.view(net_lor.L, net_lor.M, net_lor.D_f)[:7].abs().max().item())
        high_act = float(M_res_p.view(net_lor.L, net_lor.M, net_lor.D_f)[7].abs().max().item())
        print(f"  upper_attn_leak={upper_leak:.2e} | B5-B11 leak from B12={low_leak:.2e} | B12 act={high_act:.3e}")
        assert low_leak == 0.0 and high_act > 0.0
    print("  PASSED: Causal Residual routing & zero static contamination verified.")

    # Gate 7: HLOF strict locality & all 32 regions alive
    print("\n[Gate 7] HLOF compact support locality & 32 regions alive...")
    with torch.no_grad():
        f, aR, aW = net_lor.encode_neurons()
        xi_R, xi_W = net_lor._step_directions(f, torch.zeros_like(f))
        v_far = net_lor.task_v[0][0] / net_lor.task_v[0][0].norm().clamp_min(1e-6) * 2.5
        z0 = net_lor._exp_o(v_far)
        kR, kW, cR, cW = net_lor.compute_point_field(aR, aW, xi_R, xi_W, z0)
        M_hR, M_hW = net_lor._compute_hlof_messages(f, torch.zeros_like(f), aR, aW, z0.unsqueeze(0), torch.tensor([1.0], device=device))
        uncov_R = ~(kR > 0).any(dim=-1)
        uncov_W = ~(kW > 0).any(dim=-1)
        leak_hR = float(M_hR[uncov_R].abs().max().item()) if uncov_R.any() else 0.0
        leak_hW = float(M_hW[uncov_W].abs().max().item()) if uncov_W.any() else 0.0
        reg_ctx = net_lor.build_region_context(f, aR, aW)
        m_W = reg_ctx["m_W"].reshape(net_lor.N, net_lor.R)
        ceff_r = (m_W.sum(0) ** 2) / (float(net_lor.N) * (m_W ** 2).sum(0).clamp_min(1e-12))

        f_e, aR_e, aW_e = net_euc.encode_neurons()
        reg_ctx_e = net_euc.build_region_context(f_e, aR_e, aW_e)
        m_W_e = reg_ctx_e["m_W"].reshape(net_euc.N, net_euc.R)
        ceff_r_euc = (m_W_e.sum(0) ** 2) / (float(net_euc.N) * (m_W_e ** 2).sum(0).clamp_min(1e-12))
        print(
            f"  uncovered_R={int(uncov_R.sum().item())}/{net_lor.N}, leak_hR={leak_hR:.2e}, leak_hW={leak_hW:.2e} | "
            f"Lor C_eff in [{float(ceff_r.min()):.4f}, {float(ceff_r.max()):.4f}] | "
            f"Euc C_eff in [{float(ceff_r_euc.min()):.4f}, {float(ceff_r_euc.max()):.4f}]"
        )
        assert int(uncov_R.sum().item()) > 0 and leak_hR == 0.0 and leak_hW == 0.0
        assert float(ceff_r.min().item()) > 0.05 and float(ceff_r.max().item()) < 0.75
        assert float(ceff_r_euc.min().item()) > 0.05 and float(ceff_r_euc.max().item()) < 0.75
    print("  PASSED: Gate 7 verified.")

    # Gate 8 & Gate 9: Auxiliary losses, stop-grad EMA, and param-group gradient audit
    print("\n[Gate 8 & 9] L_hier / L_cov / L_stab + parameter gradient audit (Lor & Euc)...")
    for gname, net in [("Lorentz", net_lor), ("Euclidean", net_euc)]:
        net.train()
        net.zero_grad()
        ema_before = net.ema_I.clone()
        imgs, labels = next(iter(svhn_loader))
        imgs, labels = imgs.to(device), labels.to(device)
        dW1, dW2, info = net.forward_task_deltas(0, apply_perturb=False)
        feats = wrapper(imgs, dW1, dW2, use_bf16=False)
        loss_ce = F.cross_entropy(svhn_head(feats), labels)
        l_h, l_c, l_s, aux_st = net.compute_aux_losses(info["x_dyn_norms"], info["reg_ctx"], update_ema=True)
        tot_loss = loss_ce + 0.02 * l_h + 0.05 * l_c + 1e-3 * l_s
        tot_loss.backward()
        assert not net.ema_I.requires_grad
        ema_diff = float((net.ema_I - ema_before).abs().max().item())

        inactive_prefixes = ("task_v.1", "task_v.2", "task_v.3", "task_raw_s.1", "task_raw_s.2", "task_raw_s.3", "task_raw_pi.1", "task_raw_pi.2", "task_raw_pi.3")
        zero_grads = []
        for pname, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in pname for k in inactive_prefixes):
                assert p.grad is None, f"Inactive task param {pname} should have None grad"
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {pname}"
            gn = float(p.grad.norm().item())
            if gn == 0.0:
                zero_grads.append(pname)
        print(f"  [{gname:9s}] loss_ce={float(loss_ce):.4f}, l_hier={aux_st['l_hier']:.4f}, l_cov={aux_st['l_cov']:.4f}, ema_diff={ema_diff:.3e}, zero_grads={zero_grads}")
        assert len(zero_grads) == 0, f"Unexpected zero grads in {gname}: {zero_grads}"
    print("  PASSED: Gate 8 & Gate 9 verified.")

    # Gate 10 & 11: Param parity, init scale calibration, export consistency & GPU budget
    print("\n[Gate 10 & 11] Param parity, init calibration, FP32 equivalence & GPU budget...")
    p_lor = sum(p.numel() for p in net_lor.parameters() if p.requires_grad)
    p_euc = sum(p.numel() for p in net_euc.parameters() if p.requires_grad)
    assert p_lor == p_euc, f"Param mismatch: {p_lor} vs {p_euc}"
    diag0 = net_lor.collect_mhron_diagnostics(2)  # SVHN
    print(f"  Params: Lor={p_lor:,} == Euc={p_euc:,} | SVHN init msg_shares={diag0['msg_shares'][0]} | cone_asym={diag0['cone_asym_mean']}")

    net_lor.eval()
    zs_ev = evaluate_task(wrapper, svhn_head, svhn_loader, device, None, None, use_bf16=False)
    with torch.no_grad():
        d1_a, d2_a, info_a = net_lor.forward_task_deltas(2, apply_perturb=False)
        d1_b, d2_b, _ = net_lor.forward_task_deltas(2, apply_perturb=False)
        assert float((d1_a - d1_b).abs().max().item()) == 0.0
    init_ev = evaluate_task(wrapper, svhn_head, svhn_loader, device, d1_a, d2_a, use_bf16=False)
    imgs_b, _ = next(iter(svhn_loader))
    imgs_b = imgs_b[:8].to(device)
    with torch.no_grad():
        sp_out = wrapper(imgs_b, d1_a, d2_a, use_bf16=False)
        mg_out = wrapper.forward_merged_fp32(imgs_b, d1_a, d2_a)
        split_err = float((sp_out - mg_out).abs().max().item())
    print(f"  SVHN ZeroShot={zs_ev['acc']:.2f}% vs Init MHRON2={init_ev['acc']:.2f}% | eta0={[round(x,5) for x in info_a['eta_layer'][:3].tolist()]} | split_vs_merged={split_err:.2e}")
    assert split_err < 1e-5

    # Benchmark single 4-task training step VRAM & latency (use_checkpoint=False)
    net_lor.train()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    net_lor.zero_grad()
    dyn_list = []
    for tid in range(4):
        im, lb = next(iter(svhn_loader))
        im, lb = im.to(device), lb.to(device)
        hb4 = wrapper.extract_b4(im, use_bf16=True)
        dw1, dw2, inf = net_lor.forward_task_deltas(tid)
        fts = wrapper.forward_from_b5(hb4, dw1, dw2, use_bf16=True)
        ce = F.cross_entropy(svhn_head(fts).float(), lb)
        (ce / 4.0).backward()
        dyn_list.append(inf["x_dyn_norms"])
    lh, lc, ls, _ = net_lor.compute_aux_losses(torch.stack(dyn_list).mean(0), update_ema=True)
    (0.02 * lh + 0.05 * lc + 1e-3 * ls).backward()
    step_ms = (time.perf_counter() - t0) * 1000.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"  4-task fwd+bwd+aux (use_ckpt=False): {step_ms:.1f} ms | peak VRAM={peak_gb:.2f} GB")
    assert peak_gb < 22.0
    print("  PASSED: Gate 10 & 11 verified.")


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    run_gate1_fp64_gradcheck()
    run_gate2_shadow_cone_dag()

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=2)

    calib_list = []
    for t in ("DTD", "MNIST", "SVHN", "EuroSAT"):
        im, _ = next(iter(datasets_dict[t].train_loader))
        calib_list.append(im[:32])
    calib_imgs = torch.cat(calib_list, dim=0)  # 128 images across 4 tasks

    run_gate3_zero_identity(wrapper, enc.model.visual, calib_imgs, device)
    net_tmp = MHRON2Net(enc.model.visual, calib_images=calib_imgs, num_tasks=4, num_points=4, geometry="lorentz").to(device)
    run_gate4_clip_native_ops(net_tmp, enc.model.visual, calib_imgs, device)
    del net_tmp
    torch.cuda.empty_cache()

    run_gates_5_to_11(wrapper, enc.model.visual, datasets_dict["SVHN"].test_loader, heads["SVHN"], calib_imgs, device)
    print("\nALL 11 MHRON 2.0 STAGE 0 GATES PASSED!")


if __name__ == "__main__":
    main()
