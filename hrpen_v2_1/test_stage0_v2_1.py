import copy
import math
import time
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hlof_net import HyperbolicLocalOperatorField
from lorentz_ops import (
    euc_dist_sq,
    euc_hyperplane_signed_dist,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_hyperplane_signed_dist,
    lorentz_log_o,
    lorentz_radius,
    wendland_c2_from_dist_sq,
)
from vit_wrapper import FrozenCLIPViTWithDelta


def test_gate1_geom_and_zero(enc, heads, datasets_dict, wrapper, device):
    print("=== GATE 1: FP64 Gradcheck & Zero-Condition Identity ===")
    torch.manual_seed(0)
    rho = torch.tensor([1.8], dtype=torch.float64, device=device, requires_grad=True)
    tau = torch.tensor([1.0], dtype=torch.float64, device=device, requires_grad=True)
    va = torch.randn(6, 16, dtype=torch.float64, device=device) * 0.6
    va_far = F.normalize(torch.randn(1, 16, dtype=torch.float64, device=device), p=2, dim=-1) * 2.8  # d > rho
    va_all = torch.cat([va, va_far], dim=0)
    vz = torch.randn(7, 16, dtype=torch.float64, device=device) * 0.5
    vz[0] = 0.0          # origin z == o
    va_all[1] = vz[1]    # exact coincidence a == z
    xi = F.normalize(torch.randn(7, 16, dtype=torch.float64, device=device), p=2, dim=-1)

    def field_lor(va_in, vz_in, xi_in, rho_in, tau_in):
        ap = lorentz_exp_o(va_in)
        zp = lorentz_exp_o(vz_in)
        d2 = lorentz_dist_sq(ap, zp)
        k = wendland_c2_from_dist_sq(d2, rho_in)
        s = lorentz_hyperplane_signed_dist(zp, F.normalize(xi_in, p=2, dim=-1))
        b = k * torch.tanh(s / tau_in)
        return k * (b - b.mean())

    def field_euc(va_in, vz_in, xi_in, rho_in, tau_in):
        d2 = euc_dist_sq(va_in, vz_in)
        k = wendland_c2_from_dist_sq(d2, rho_in)
        s = euc_hyperplane_signed_dist(vz_in, F.normalize(xi_in, p=2, dim=-1))
        b = k * torch.tanh(s / tau_in)
        return k * (b - b.mean())

    assert torch.autograd.gradcheck(
        field_lor,
        (va_all.clone().requires_grad_(True), vz.clone().requires_grad_(True), xi.clone().requires_grad_(True), rho, tau),
        eps=1e-6, atol=1e-4, rtol=1e-3,
    )
    assert torch.autograd.gradcheck(
        field_euc,
        (va_all.clone().requires_grad_(True), vz.clone().requires_grad_(True), xi.clone().requires_grad_(True), rho, tau),
        eps=1e-6, atol=1e-4, rtol=1e-3,
    )
    print("  FP64 gradcheck PASSED (Lorentz & Euclidean: origin, coincidence, inside & outside support)")


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    test_gate1_geom_and_zero(enc, heads, datasets_dict, wrapper, device)

    hlof_lor = HyperbolicLocalOperatorField(enc.model.visual, num_tasks=4, num_points=4, geometry="lorentz", use_spatial_contrast=True).to(device)
    hlof_euc = HyperbolicLocalOperatorField(enc.model.visual, num_tasks=4, num_points=4, geometry="euclidean", use_spatial_contrast=True).to(device)
    hlof_1pt = HyperbolicLocalOperatorField(enc.model.visual, num_tasks=4, num_points=1, geometry="lorentz", use_spatial_contrast=True).to(device)
    hlof_noc = HyperbolicLocalOperatorField(enc.model.visual, num_tasks=4, num_points=4, geometry="lorentz", use_spatial_contrast=False).to(device)

    imgs, labels = next(iter(datasets_dict["SVHN"].train_loader))
    imgs, labels = imgs.to(device), labels.to(device)

    # Gate 1b: Zero-origin and zero-weight identities
    with torch.no_grad():
        base_out = wrapper(imgs, None, None, use_bf16=False)
        for tag, mod in [("Lorentz", hlof_lor), ("Euclidean", hlof_euc), ("Lor-1pt", hlof_1pt), ("Lor-NoContrast", hlof_noc)]:
            mod.eval()
            dw1_0, dw2_0, _ = mod.forward_capability_field([torch.zeros(32, device=device)], [1.0])
            out_0 = wrapper(imgs, dw1_0, dw2_0, use_bf16=False)
            max_dw0 = max(float(dw1_0.abs().max().item()), float(dw2_0.abs().max().item()))
            max_out0 = float((out_0 - base_out).abs().max().item())

            dw1_a, dw2_a, _ = mod.forward_capability_field([mod.task_v[0][0].detach()], [0.0])
            out_a = wrapper(imgs, dw1_a, dw2_a, use_bf16=False)
            max_dwa = max(float(dw1_a.abs().max().item()), float(dw2_a.abs().max().item()))
            max_outa = float((out_a - base_out).abs().max().item())
            assert max_dw0 == 0.0 and max_out0 == 0.0 and max_dwa == 0.0 and max_outa == 0.0
            print(f"  Zero-identity [{tag:14s}]: z=o max|dW|={max_dw0:.2e} max|out|={max_out0:.2e} | alpha=0 max|dW|={max_dwa:.2e}")

    # Gate 2: Constant-field nullspace
    print("\n=== GATE 2: Constant-Field Nullspace ===")
    with torch.no_grad():
        for tag, mod, expect_zero in [("Lorentz", hlof_lor, True), ("Euclidean", hlof_euc, True), ("Lor-NoContrast", hlof_noc, False)]:
            dw1_cb, dw2_cb, _ = mod.forward_capability_field([mod.task_v[0][0].detach()], [1.0], override_const_b=0.5, override_const_k=None)
            dw1_ck, dw2_ck, _ = mod.forward_capability_field([mod.task_v[0][0].detach()], [1.0], override_const_b=0.5, override_const_k=0.5)
            max_cb = max(float(dw1_cb.abs().max().item()), float(dw2_cb.abs().max().item()))
            max_ck = max(float(dw1_ck.abs().max().item()), float(dw2_ck.abs().max().item()))
            if expect_zero:
                assert max_cb == 0.0 and max_ck == 0.0, f"{tag} violated constant nullspace: {max_cb}, {max_ck}"
            else:
                assert max_cb > 1e-4 and max_ck > 1e-4
            print(f"  [{tag:14s}] const_b max|dW|={max_cb:.2e} | const_b+k max|dW|={max_ck:.2e} (expected_zero={expect_zero})")

    # Gate 3: Strict geometric locality (uncovered neurons strictly receive zero message/state/delta)
    print("\n=== GATE 3: Strict Geometric Locality ===")
    with torch.no_grad():
        mod_loc = copy.deepcopy(hlof_lor)
        mod_loc.eval()
        f, aR, aW = mod_loc.encode_neurons()
        xi_R0, xi_W0 = mod_loc._step_directions(f, torch.zeros_like(f))
        v_probe = mod_loc.task_v[0][0].detach()
        z_probe = mod_loc._exp_o(v_probe)
        # Set rho to 25th percentile of distances to z_probe so ~25% per-channel covered and clear uncovered set exist
        d_probe = torch.sqrt(mod_loc._dist_sq(aR, z_probe.view(1, 1, mod_loc.d)).clamp_min(0.0))
        rho_q25 = max(0.35, min(3.5, float(torch.quantile(d_probe[::4].reshape(-1), 0.25).item())))
        p_narrow = (rho_q25 - mod_loc.rho_min) / (mod_loc.rho_max - mod_loc.rho_min)
        mod_loc.raw_rho.fill_(math.log(p_narrow / (1.0 - p_narrow)))
        k_R, k_W, c_R, c_W = mod_loc.compute_point_field(aR, aW, xi_R0, xi_W0, z_probe)
        uncov = ((k_R == 0.0) & (k_W == 0.0)).all(dim=-1)
        cov = ((k_R > 0.0) | (k_W > 0.0)).any(dim=-1)
        assert int(uncov.sum().item()) > 100 and int(cov.sum().item()) > 100
        M_R, M_W, _ = mod_loc._compute_operator_messages(
            f, torch.zeros_like(f), aR, aW, z_probe.unsqueeze(0), torch.tensor([1.0], device=device)
        )
        max_M_uncov = max(float(M_R[uncov].abs().max().item()), float(M_W[uncov].abs().max().item()))
        dw1_loc, dw2_loc, _ = mod_loc.forward_capability_field([v_probe], [1.0])
        dw1_n = dw1_loc.reshape(mod_loc.N, 768)
        dw2_n = dw2_loc.transpose(1, 2).reshape(mod_loc.N, 768)
        max_dw_uncov = max(float(dw1_n[uncov].abs().max().item()), float(dw2_n[uncov].abs().max().item()))
        max_dw_cov = max(float(dw1_n[cov].abs().max().item()), float(dw2_n[cov].abs().max().item()))
        assert max_M_uncov == 0.0 and max_dw_uncov == 0.0 and max_dw_cov > 1e-6
        print(f"  uncovered={int(uncov.sum())}/{mod_loc.N}, covered={int(cov.sum())}/{mod_loc.N} | max|M_uncov|={max_M_uncov:.2e}, max|dW_uncov|={max_dw_uncov:.2e}, max|dW_cov|={max_dw_cov:.2e}")

    # Gate 4: Explicit O(N^2) Bilateral Operator Factorization Equivalence (P=4 summed)
    print("\n=== GATE 4: Bilateral Operator Factorization Equivalence (P=4) ===")
    with torch.no_grad():
        hlof_lor.eval()
        f, aR, aW = hlof_lor.encode_neurons()
        h_test = torch.randn_like(f) * 0.1
        z_stack = hlof_lor._exp_o(hlof_lor.task_v[0].float())
        alpha_vec = hlof_lor.task_alphas(0)
        M_R_fast, M_W_fast, _ = hlof_lor._compute_operator_messages(f, h_test, aR, aW, z_stack, alpha_vec)

        xi_R, xi_W = hlof_lor._step_directions(f, h_test)
        base_W = (hlof_lor.V_W(f) + hlof_lor.U_W(h_test)).view(hlof_lor.L, hlof_lor.M, hlof_lor.M_ch, hlof_lor.ch_dim)
        fh = torch.cat([f, h_test], dim=-1)
        rel_R = (hlof_lor.rel_R_net(fh) / math.sqrt(hlof_lor.rel_dim)).view(hlof_lor.L, hlof_lor.M, hlof_lor.rel_dim)
        rel_W = (hlof_lor.rel_W_net(fh) / math.sqrt(hlof_lor.rel_dim)).view(hlof_lor.L, hlof_lor.M, hlof_lor.rel_dim)
        nat_s, rel_s = hlof_lor._channel_scales()
        A_R = F.softmax(hlof_lor.A_R_logits, dim=-1)
        inv_sqrt_M = 1.0 / math.sqrt(float(hlof_lor.M))

        M_R_l0_explicit = torch.zeros((hlof_lor.M, hlof_lor.M_ch, hlof_lor.ch_dim), device=device)
        for p_idx in range(4):
            k_R, _, _, c_W = hlof_lor.compute_point_field(aR, aW, xi_R, xi_W, z_stack[p_idx])
            k_R_l0 = k_R[:hlof_lor.M]
            c_W_layers = c_W.view(hlof_lor.L, hlof_lor.M, hlof_lor.M_ch)
            for k in range(hlof_lor.L):
                C_nat = (hlof_lor.wR_cal[0] @ hlof_lor.wW_cal[k].t()) * inv_sqrt_M
                C_rel = (rel_R[0] @ rel_W[k].t()) * inv_sqrt_M
                C_tot = nat_s * C_nat + rel_s * C_rel
                for m in range(hlof_lor.M_ch):
                    T_0k_m = k_R_l0[:, m].unsqueeze(1) * C_tot * (A_R[m, 0, k] * c_W_layers[k, :, m].unsqueeze(0))
                    M_R_l0_explicit[:, m, :] += alpha_vec[p_idx] * (T_0k_m @ base_W[k, :, m, :])
        err_op = float((M_R_fast[:hlof_lor.M] - M_R_l0_explicit.reshape(hlof_lor.M, hlof_lor.D_f)).abs().max().item())
        assert err_op < 1e-4, f"Operator factorization error too high: {err_op}"
        print(f"  Factorized vs Explicit T_m(z_p) (l=0, P=4) max_abs_err = {err_op:.3e}")

    # Gate 5: Set Permutation & Weighted-Measure Split Invariance
    print("\n=== GATE 5: Set Permutation & Measure Split Invariance ===")
    with torch.no_grad():
        v_pts = [hlof_lor.task_v[0][i].detach() for i in range(4)]
        a_pts = hlof_lor.task_alphas(0).detach()
        dw1_ref, dw2_ref, _ = hlof_lor.forward_capability_field(v_pts, a_pts)
        perm_idx = [2, 0, 3, 1]
        dw1_perm, dw2_perm, _ = hlof_lor.forward_capability_field([v_pts[i] for i in perm_idx], [a_pts[i] for i in perm_idx])
        err_perm = max(float((dw1_ref - dw1_perm).abs().max().item()), float((dw2_ref - dw2_perm).abs().max().item()))

        v_split = [v_pts[0], v_pts[0]] + v_pts[1:]
        a_split = [0.5 * a_pts[0], 0.5 * a_pts[0], a_pts[1], a_pts[2], a_pts[3]]
        dw1_spl, dw2_spl, _ = hlof_lor.forward_capability_field(v_split, a_split)
        err_split = max(float((dw1_ref - dw1_spl).abs().max().item()), float((dw2_ref - dw2_spl).abs().max().item()))
        assert err_perm < 1e-6 and err_split < 1e-6
        print(f"  Permutation max_abs_err={err_perm:.3e} | Weighted-measure split max_abs_err={err_split:.3e}")

    # Gate 6: Overlapping non-additivity & Disjoint 0-overlap local additivity
    print("\n=== GATE 6: Capability Interaction (Overlap vs 0-Overlap) ===")
    with torch.no_grad():
        # 6a: Overlapping real points
        vA_ov, vB_ov = hlof_lor.task_v[0][0].detach(), hlof_lor.task_v[1][0].detach()
        d1A, d2A, _ = hlof_lor.forward_capability_field([vA_ov], [1.0])
        d1B, d2B, _ = hlof_lor.forward_capability_field([vB_ov], [1.0])
        d1AB, d2AB, _ = hlof_lor.forward_capability_field([vA_ov, vB_ov], [1.0, 1.0])
        nonadd_ov = float(torch.linalg.norm(d1AB - (d1A + d1B)) + torch.linalg.norm(d2AB - (d2A + d2B)))
        assert nonadd_ov > 1e-5

        # 6b: Strict 0-overlap points via triangle inequality (rho=0.45, d(zA, zB) > 2*0.45)
        mod_disj = copy.deepcopy(hlof_lor)
        mod_disj.eval()
        p_small = (0.45 - mod_disj.rho_min) / (mod_disj.rho_max - mod_disj.rho_min)
        mod_disj.raw_rho.fill_(math.log(p_small / (1.0 - p_small)))
        f, aR, aW = mod_disj.encode_neurons()
        xi_R0, xi_W0 = mod_disj._step_directions(f, torch.zeros_like(f))
        zA_cand = aR[0, 0]
        d_all = torch.sqrt(lorentz_dist_sq(aR[:, 0], zA_cand.unsqueeze(0)).clamp_min(0.0))
        far_idx = int(torch.argmax(d_all).item())
        zB_cand = aR[far_idx, 0]
        vA_d, vB_d = lorentz_log_o(zA_cand), lorentz_log_o(zB_cand)
        kRA, kWA, _, _ = mod_disj.compute_point_field(aR, aW, xi_R0, xi_W0, zA_cand)
        kRB, kWB, _, _ = mod_disj.compute_point_field(aR, aW, xi_R0, xi_W0, zB_cand)
        actA = ((kRA > 0) | (kWA > 0)).any(dim=-1)
        actB = ((kRB > 0) | (kWB > 0)).any(dim=-1)
        ov_cnt = int((actA & actB).sum().item())
        assert ov_cnt == 0 and int(actA.sum().item()) > 0 and int(actB.sum().item()) > 0
        g1A, g2A, _ = mod_disj.forward_capability_field([vA_d], [1.0])
        g1B, g2B, _ = mod_disj.forward_capability_field([vB_d], [1.0])
        g1AB, g2AB, _ = mod_disj.forward_capability_field([vA_d, vB_d], [1.0, 1.0])
        err_disj = max(float((g1AB - (g1A + g1B)).abs().max().item()), float((g2AB - (g2A + g2B)).abs().max().item()))
        assert err_disj < 1e-6, f"Disjoint non-additivity unexpected: {err_disj}"
        print(f"  Overlapping ||G(A,B)-G(A)-G(B)||_F={nonadd_ov:.5f} | Disjoint (activeA={int(actA.sum())}, activeB={int(actB.sum())}, overlap={ov_cnt}) max|err|={err_disj:.3e}")

    # Gate 7: Gradient Flow & Non-dead Coverage across all 4 points and models
    print("\n=== GATE 7: Gradient Flow & Initial Receptive-Field Coverage ===")
    for tag, mod in [("Lorentz", hlof_lor), ("Euclidean", hlof_euc), ("Lor-NoContrast", hlof_noc)]:
        mod.train()
        mod.zero_grad(set_to_none=True)
        d1, d2, _ = mod.forward_task_deltas(0, apply_perturb=True)
        feats = wrapper(imgs, d1, d2, use_bf16=True)
        loss = F.cross_entropy(heads["SVHN"](feats).float(), labels)
        loss.backward()
        bad = []
        grp_norms = {}
        for pname, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if ("task_v." in pname and pname != "task_v.0") or ("task_raw_alpha." in pname and pname != "task_raw_alpha.0"):
                continue
            if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().max().item() == 0.0:
                bad.append(pname)
            else:
                grp = pname.split(".")[0]
                grp_norms[grp] = round(grp_norms.get(grp, 0.0) + float(p.grad.norm().item()), 5)
        assert not bad, f"[{tag}] Missing/zero grads: {bad}"
        pt_v_grads = [round(float(mod.task_v[0].grad[p_i].norm().item()), 5) for p_i in range(4)]
        pt_a_grads = [round(float(mod.task_raw_alpha[0].grad[p_i].abs().item()), 5) for p_i in range(4)]
        diag0 = mod.collect_field_diagnostics(0)
        assert all(c > 0.25 for c in diag0["cov_union_pts"])
        print(f"  [{tag:14s}] {len(grp_norms)} param groups finite!=0 | pt_cov={diag0['cov_union_pts']} | pt_v_grad={pt_v_grads} | pt_a_grad={pt_a_grads}")
        print(f"    raw_rho_grad={grp_norms['raw_rho']}, raw_tau_s_grad={grp_norms['raw_tau_s']}, log_nat_grad={grp_norms['log_nat_scale']}")

    # Gate 8: Fair Geometry Parity
    p_lor = sum(p.numel() for p in hlof_lor.parameters() if p.requires_grad)
    p_euc = sum(p.numel() for p in hlof_euc.parameters() if p.requires_grad)
    assert p_lor == p_euc
    d_lor0 = hlof_lor.collect_field_diagnostics(0)
    d_euc0 = hlof_euc.collect_field_diagnostics(0)
    print(f"\n=== GATE 8: Fair Geometry Parity -> Lor={p_lor:,} == Euc={p_euc:,} params ===")
    print(f"  Lor init: ancR/W=({d_lor0['anchor_radius_R']},{d_lor0['anchor_radius_W']}), z_rad={d_lor0['z_radius_mean']}, cov_R={d_lor0['cov_R_pts']}, rho_R={d_lor0['rho_R']}, c_rms={d_lor0['c_rms_pts']}, dh={d_lor0['dh_norms']}, natR={d_lor0['msg_ratios'][0]['nat_frac_R']}, eta0={[round(x,5) for x in d_lor0['eta_layer'][:3]]}")
    print(f"  Euc init: ancR/W=({d_euc0['anchor_radius_R']},{d_euc0['anchor_radius_W']}), z_rad={d_euc0['z_radius_mean']}, cov_R={d_euc0['cov_R_pts']}, rho_R={d_euc0['rho_R']}, c_rms={d_euc0['c_rms_pts']}, dh={d_euc0['dh_norms']}, natR={d_euc0['msg_ratios'][0]['nat_frac_R']}, eta0={[round(x,5) for x in d_euc0['eta_layer'][:3]]}")

    # Gate 9: Export determinism, split vs merged FP32, SVHN init eval, & GPU checkpoint budget
    print("\n=== GATE 9: Export Consistency & 4080S Speed/VRAM Profile (bs=64, P=4) ===")
    hlof_lor.eval()
    with torch.no_grad():
        dw1_a, dw2_a, _ = hlof_lor.forward_task_deltas(2, apply_perturb=False)
        dw1_b, dw2_b, _ = hlof_lor.forward_task_deltas(2, apply_perturb=False)
        det_err = max(float((dw1_a - dw1_b).abs().max().item()), float((dw2_a - dw2_b).abs().max().item()))
        out_split = wrapper(imgs[:16], dw1_a, dw2_a, use_bf16=False)
        out_merged = wrapper.forward_merged_fp32(imgs[:16], dw1_a, dw2_a)
        merge_abs = float((out_split - out_merged).abs().max().item())
        assert det_err == 0.0 and merge_abs < 1e-4
    ev_zs = evaluate_task(wrapper, heads["SVHN"], datasets_dict["SVHN"].test_loader, device, None, None, use_bf16=False)
    ev_init = evaluate_task(wrapper, heads["SVHN"], datasets_dict["SVHN"].test_loader, device, dw1_a, dw2_a, use_bf16=False)
    print(f"  deterministic err={det_err:.2e} | split vs merged FP32 max_abs={merge_abs:.2e}")
    print(f"  SVHN Val ZeroShot={ev_zs['acc']:.2f}% (CE={ev_zs['ce']:.4f}) vs Init HLOF={ev_init['acc']:.2f}% (CE={ev_init['ce']:.4f})")

    for ckpt_flag in [True, False]:
        hlof_lor.use_checkpoint = ckpt_flag
        hlof_lor.train()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            hlof_lor.zero_grad(set_to_none=True)
            d1, d2, _ = hlof_lor.forward_task_deltas(0, apply_perturb=True)
            F.cross_entropy(heads["SVHN"](wrapper(imgs, d1, d2, use_bf16=True)).float(), labels).backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            hlof_lor.zero_grad(set_to_none=True)
            d1, d2, _ = hlof_lor.forward_task_deltas(0, apply_perturb=True)
            F.cross_entropy(heads["SVHN"](wrapper(imgs, d1, d2, use_bf16=True)).float(), labels).backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 3.0 * 1000.0
        vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"  GPU Profile [use_checkpoint={str(ckpt_flag):5s}]: single-task fwd+bwd={ms:.1f} ms | peak VRAM={vram:.2f} GB")

    print("\nALL 9 HRPEN v2.1 (HLOF) STAGE 0 GATES PASSED!")


if __name__ == "__main__":
    main()
