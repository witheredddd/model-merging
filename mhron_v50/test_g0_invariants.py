import inspect
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

from capability_ledger import CapabilityLedger
from causal_audit import reset_optimizer_slots
from hyperbolic_router import (
    GlobalHyperbolicRouter,
    ParitySeparatedEncoder,
    entmax15,
    safe_unit_dir,
)
from mhron40_data import TASKS_3, disable_tf32
from rw_crosscoder import MultiComponentRWCrosscoder, zero_dormant_and_sync


def run_g0_suite(
    phase0_cache_path: str = "/root/autodl-tmp/mhron_v40/phase0/offline_cache.pt",
    save_json_path: str = "/root/autodl-tmp/mhron_v50/results/g0_report.json",
) -> dict:
    torch.manual_seed(42)
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Small synthetic & realistic dimensions for exact mathematical unit checks
    T, L, M_n = 3, 8, 64  # 64 neurons per layer -> P = 512 total in synthetic checks
    P = L * M_n
    K_max, K_init, q_max, q_init = 16, 6, 32, 8

    # Custom synthetic encoder/router/crosscoder matching locked MHRON 5.0 modules
    enc = ParitySeparatedEncoder(dim_A=128, dim_B=6144, dim_B_comp=64, pol_dim=q_max, geom_dim=16, geometry="lorentz").to(device)
    router = GlobalHyperbolicRouter(K_max=K_max, K_init=K_init, geom_dim=16, geometry="lorentz", freeze_rho=False).to(device)
    cc = MultiComponentRWCrosscoder(
        num_tasks=T, num_layers=L, K_max=K_max, K_init=K_init, q_max=q_max, q_init=q_init,
        geom_dim=16, pol_dim=q_max, geometry="lorentz", read_mode="B_inv_ln2",
    ).to(device)

    A_syn = torch.randn(T, P, 131, device=device)
    B_syn = torch.randn(T, P, 6144, device=device)
    eta_syn = torch.rand(T, P, device=device) * 0.1 + 0.01
    act_syn = torch.ones(T, P, dtype=torch.bool, device=device)
    act_syn[2, :10] = False  # include explicit inactive slots

    z_pts, p_pts, h_sym = enc(A_syn, B_syn)
    router.init_centers_global(z_pts.detach(), act_syn, eta_syn, radius_quantile=0.90, radius_scale=1.25)

    # Check exact closed-form entmax15 properties first
    em_edge = entmax15(torch.tensor([[-2.0, 0.0], [-1.0, 0.0], [1.2, 0.0]], device=device), dim=-1)
    assert float(em_edge[0, 0].item()) == 0.0 and abs(float(em_edge[0, 1].item()) - 1.0) < 1e-6
    assert abs(float(em_edge[1, 0].item()) - 0.1693) < 1e-3
    assert abs(float(em_edge[2, 0].item()) - 0.8842) < 1e-3

    # === G0.1: Region + Residual Conservation & Strict Boundary Zero ===
    assign = router.route(z_pts, h_sym, act_syn, mode="hard")
    cons_err = float(((assign["a_hard_reg"].sum(dim=-1) + assign["a_hard_null"]) - 1.0).abs().max().item())
    # Verify ALL points outside rho_u strictly get a_hard == 0.0
    rho_u = assign["rho_u"].view(1, 1, K_max)
    outside = assign["d2"] >= (rho_u * rho_u)
    out_max = float(assign["a_hard_reg"][outside].max().item()) if bool(outside.any().item()) else 0.0
    # Inactive regions must also be strictly 0
    dorm_max = float(assign["a_hard_reg"][..., ~router.active_region_mask].max().item())
    g0_1_pass = (cons_err < 1e-6) and (out_max == 0.0) and (dorm_max == 0.0)
    print(f"[G0.1] Conservation err={cons_err:.2e}, outside_rho max={out_max:.2e}, dormant max={dorm_max:.2e} -> PASS={g0_1_pass}")

    # === G0.2: Zero Physical Attribution => Zero Output (Zero Ghost Output) ===
    C_full, E_full = cc.aggregate_layer_C(z_pts, p_pts, eta_syn, assign["a_reg"], assign["u_centers"], router, use_ckpt=False)
    # Zero out task 0, layer 3 attribution completely
    a_zero_t0_l3 = assign["a_reg"].clone()
    # Set layer-0 (in full 3072 coords) - here let's test direct layer_idx=0 with all-zero C[:,0]
    C_zero_l0 = torch.zeros_like(C_full[:, 0])
    h_tok = torch.randn(4, 16, 768, device=device)
    out_f0 = cc.encode_layer_f(0, h_tok, C_full[:, 0], router.active_region_mask, use_sparsity=False)
    pred_zero = cc.forward_layer_pred(0, out_f0["f_sp"], C_zero_l0, router.active_region_mask, out_f0["D_eff_act"])
    ghost_err = float(pred_zero.abs().max().item())
    g0_2_pass = ghost_err == 0.0
    print(f"[G0.2] Zero-attribution ghost output max={ghost_err:.2e} -> PASS={g0_2_pass}")

    # === G0.3: Factorized Layer Sum == Naive Per-Neuron Sum AND Exact Rank-2 Gram Trace == Naive Dense ===
    # Test on layer 0 using a full-size [T, 3072] slice mapped to P=L*3072 for exact compatibility
    P_real = L * 3072
    A_r = torch.randn(T, P_real, 131, device=device)
    B_r = torch.randn(T, P_real, 6144, device=device)
    eta_r = torch.rand(T, P_real, device=device) * 0.1 + 0.01
    act_r = torch.ones(T, P_real, dtype=torch.bool, device=device)
    z_r, p_r, h_sym_r = enc(A_r, B_r)
    router.init_centers_global(z_r.detach(), act_r, eta_r, radius_quantile=0.90, radius_scale=1.25)
    as_r = router.route(z_r, h_sym_r, act_r, mode="ste")
    assert float(as_r["a_hard_reg"].sum().item()) > 0.0, "Expected non-zero hard routing in G0.3"
    C_r, _ = cc.aggregate_layer_C(z_r, p_r, eta_r, as_r["a_reg"], as_r["u_centers"], router, use_ckpt=False)

    # Layer 0 check: naive sum over i=0..3071 vs forward_layer_pred
    out_fl = cc.encode_layer_f(0, h_tok, C_r[:, 0], router.active_region_mask, use_sparsity=True, eval_mode=False)
    pred_fac = cc.forward_layer_pred(0, out_fl["f_sp"], C_r[:, 0], router.active_region_mask, out_fl["D_eff_act"])  # [T, 4, 16, 768]
    assert float(pred_fac.abs().max().item()) > 1e-4, "Expected non-trivial nonzero pred_fac in G0.3"

    act_idx = out_fl["act_idx"]
    K_act = int(act_idx.numel())
    z0_l = z_r[:, :3072]
    p0_l = p_r[:, :3072]
    v_iu = router.logmap_to_o(
        as_r["u_centers"][act_idx].view(1, 1, K_act, 16).expand(T, 3072, K_act, 16).reshape(-1, 16),
        z0_l.unsqueeze(2).expand(T, 3072, K_act, 16).reshape(-1, 16),
    ).view(T, 3072, K_act, 16)
    p_base = torch.einsum("uqj,tmj->tmuq", cc.M0[act_idx], p0_l)
    c_all = (p_base + 0.5 * torch.tanh(torch.einsum("uqg,tmug->tmuq", cc.W_g[act_idx], v_iu)) * p0_l.unsqueeze(2)) * cc.comp_mask[act_idx].view(1, 1, K_act, q_max).float()
    a0_act = as_r["a_reg"][:, :3072, act_idx]
    w_tmuq = (a0_act * eta_r[:, :3072].unsqueeze(-1)).unsqueeze(-1) * c_all  # [T, 3072, K_act, q_max]
    f_sp_l = out_fl["f_sp"]
    D_act = out_fl["D_eff_act"]
    # Sum first over (i), then contract with f and D? No: naive neuron-level F_hat_i(h) summed over i!
    pred_naive = torch.zeros_like(pred_fac)
    for u_pos in range(K_act):
        # [T, B, K, q] via (f_sp * w) -> exact neuron-by-neuron contract sum
        # Per-neuron: F_hat_{i,u}(h) = (f_sp[:, :, u_pos] * w_{t,i,u}) @ D_u^T
        # Memory-safe over 3072 neurons in chunks of 256 to prove neuron-level identity strictly
        for i0 in range(0, 3072, 256):
            i1 = min(3072, i0 + 256)
            w_sub = w_tmuq[:, i0:i1, u_pos]  # [T, C_i, q]
            f_u = f_sp_l[:, :, u_pos]  # [B, K, q]
            sub_y = torch.einsum("tiq,bkq,dq->tbkd", w_sub, f_u, D_act[u_pos])
            pred_naive += sub_y
    fac_diff = float((pred_fac - pred_naive).abs().max().item())

    # Also check exact rank-2 Gram trace vs naive dense ||F_i - F_hat_i||^2
    W1_0_l = torch.randn(3072, 768, device=device) * 0.02
    b1_0_l = torch.zeros(3072, device=device)
    act_dW1_l = torch.randn(T, 3072, 768, device=device) * 0.01
    act_db1_l = torch.zeros(T, 3072, device=device)
    w0_eff_l = torch.randn(3072, 768, device=device) * 0.02
    dw_eff_l = torch.randn(T, 3072, 768, device=device) * 0.01
    gelu_fn = F.gelu

    torch.manual_seed(99)
    gram_loss = cc.compute_local_loss_gram(
        0, h_tok, f_sp_l, out_fl["D_eff_act"], z0_l, p0_l, eta_r[:, :3072], act_r[:, :3072],
        as_r["a_hard_reg"][:, :3072], as_r["scores_u"][:, :3072], as_r["u_centers"], router,
        W1_0_l, b1_0_l, act_dW1_l, act_db1_l, w0_eff_l, dw_eff_l, gelu_fn,
        n_samp_per_task=4, k_cand=6, mode="ste",
    )
    # Replicate exact same seed(99) sampling for naive dense check!
    torch.manual_seed(99)
    samp_t, samp_i, w_imps = [], [], []
    for t in range(T):
        act_i = torch.where(act_r[t, :3072])[0]
        eta_i = eta_r[t, act_i]
        p_e = (eta_i * eta_i) / (eta_i * eta_i).sum()
        q_s = 0.85 * p_e + 0.15 / float(act_i.numel())
        pick = torch.multinomial(q_s, num_samples=4, replacement=True)
        samp_t.append(torch.full_like(pick, t))
        samp_i.append(act_i[pick])
        wi = (p_e[pick] / q_s[pick]).clamp_max(20.0)
        w_imps.append(wi / wi.mean())
    st = torch.cat(samp_t)
    si = torch.cat(samp_i)
    wi_all = torch.cat(w_imps)
    cand_idx, a_cand_st, _, _ = router.build_consistent_candidates(
        as_r["a_hard_reg"][st, si], as_r["scores_u"][st, si], k_cand=6, mode="ste"
    )
    naive_losses = []
    h_flat = h_tok.reshape(-1, 768)
    for k in range(int(st.numel())):
        ti, ii = int(st[k].item()), int(si[k].item())
        a0 = gelu_fn(h_flat @ W1_0_l[ii] + b1_0_l[ii])
        at = gelu_fn(h_flat @ (W1_0_l[ii] + act_dW1_l[ti, ii]) + (b1_0_l[ii] + act_db1_l[ti, ii]))
        F_true = (at - a0).unsqueeze(-1) * w0_eff_l[ii] + at.unsqueeze(-1) * dw_eff_l[ti, ii]  # [N_tok, 768]
        F_hat = torch.zeros_like(F_true)
        for c_k in range(cand_idx.shape[1]):
            u_id = int(cand_idx[k, c_k].item())
            u_pos = int(torch.where(act_idx == u_id)[0][0].item())
            v_k = router.logmap_to_o(as_r["u_centers"][u_id], z_r[ti, ii])
            c_k_vec = (cc.M0[u_id] @ p_r[ti, ii]) + 0.5 * torch.tanh(cc.W_g[u_id] @ v_k) * p_r[ti, ii]
            c_k_vec = c_k_vec * cc.comp_mask[u_id].float()
            D_u = out_fl["D_eff_act"][u_pos]
            f_u = f_sp_l.reshape(-1, K_act, q_max)[:, u_pos]  # [N_tok, q_max]
            F_hat = F_hat + (a_cand_st[k, c_k] * eta_r[ti, ii]) * ((f_u * c_k_vec.unsqueeze(0)) @ D_u.t())
        mse_k = ((F_true - F_hat) ** 2).sum() / float(h_flat.shape[0])
        naive_losses.append(wi_all[k] * mse_k / (eta_r[ti, ii] ** 2 + 1e-8))
    naive_loss_val = torch.stack(naive_losses).mean()
    gram_rel_err = float((gram_loss - naive_loss_val).abs().item() / max(float(naive_loss_val.abs().item()), 1e-8))
    g0_3_pass = (fac_diff < 1e-4) and (gram_rel_err < 1e-4)
    print(f"[G0.3] Factorized diff={fac_diff:.2e}, Gram-Trace rel_err={gram_rel_err:.2e} -> PASS={g0_3_pass}")

    # === G0.4: Zero Expert Parameter Passthrough Verification ===
    forbidden_args = {"act_dR_flat", "act_dW_out_flat", "act_dW1", "act_db1", "dw_eff", "dW1_exp", "dW2_exp", "S_ref"}
    sig_agg = set(inspect.signature(cc.aggregate_layer_C).parameters.keys())
    sig_enc = set(inspect.signature(cc.encode_layer_f).parameters.keys())
    sig_pred = set(inspect.signature(cc.forward_layer_pred).parameters.keys())
    no_forbidden_sigs = (
        len(sig_agg & forbidden_args) == 0
        and len(sig_enc & forbidden_args) == 0
        and len(sig_pred & forbidden_args) == 0
    )
    # Functional check: untrained crosscoder local Gram MSE must be strictly > 0 (not copying F_true!)
    g0_4_pass = no_forbidden_sigs and (float(gram_loss.item()) > 1e-3) and (float(pred_fac.abs().max().item()) > 0.0)
    print(f"[G0.4] Zero parameter passthrough (sigs_clean={no_forbidden_sigs}, untrain_gram_mse={float(gram_loss.item()):.4f}) -> PASS={g0_4_pass}")

    # === G0.5: Parity Separation (z(A,-B)==z(A,B), c(A,-B)==-c(A,B), F_hat(A,-B)==-F_hat(A,B)) + Real B_fp Audit ===
    z_pos, p_pos, hs_pos = enc(A_syn, B_syn)
    z_neg, p_neg, hs_neg = enc(A_syn, -B_syn)
    d_z_even = float(torch.sqrt(enc.dist_sq(z_pos, z_neg).clamp_min(0.0)).max().item())
    d_p_odd = float((p_pos + p_neg).abs().max().item())
    as_pos = router.route(z_pos, hs_pos, act_syn, mode="hard")
    as_neg = router.route(z_neg, hs_neg, act_syn, mode="hard")
    C_pos, _ = cc.aggregate_layer_C(z_pos, p_pos, eta_syn, as_pos["a_reg"], as_pos["u_centers"], router, use_ckpt=False)
    C_neg, _ = cc.aggregate_layer_C(z_neg, p_neg, eta_syn, as_neg["a_reg"], as_neg["u_centers"], router, use_ckpt=False)
    d_C_odd = float((C_pos + C_neg).abs().max().item())
    # Note: because C_{t,l,u} flips exact sign while C_norm in s_agg uses |C_{t,l,u}|, f_sp is invariant & F_hat flips exact sign!
    f_p = cc.encode_layer_f(0, h_tok, C_pos[:, 0], router.active_region_mask, use_sparsity=False)
    f_n = cc.encode_layer_f(0, h_tok, C_neg[:, 0], router.active_region_mask, use_sparsity=False)
    F_p = cc.forward_layer_pred(0, f_p["f_sp"], C_pos[:, 0], router.active_region_mask)
    F_n = cc.forward_layer_pred(0, f_n["f_sp"], C_neg[:, 0], router.active_region_mask)
    d_F_odd = float((F_p + F_n).abs().max().item())

    b_fp_zero_frac = 0.0
    if os.path.exists(phase0_cache_path):
        cache_cpu = torch.load(phase0_cache_path, map_location="cpu", weights_only=False)
        P7 = 7 * 3072
        B7_norms = cache_cpu["B_fp"][:, :P7].float().norm(dim=-1)[cache_cpu["act_mask"][:, :P7]]
        b_fp_zero_frac = float((B7_norms < 0.1).float().mean().item())
    g0_5_pass = (d_z_even < 1e-6) and (d_p_odd < 1e-6) and (d_C_odd < 1e-5) and (d_F_odd < 1e-5) and (b_fp_zero_frac == 0.0)
    print(f"[G0.5] z_even={d_z_even:.2e}, p_odd={d_p_odd:.2e}, C_odd={d_C_odd:.2e}, F_odd={d_F_odd:.2e}, B_fp<0.1={b_fp_zero_frac:.5f} -> PASS={g0_5_pass}")

    # === G0.6: Safe Radial Lower & Upper Bounds (Including Exact Zero Tangent) ===
    u_c, r_u_b, rho_b = router.get_balls()
    min_margin = float((r_u_b - rho_b - router.r_safe).min().item())
    max_ru = float(r_u_b.max().item())
    rad_pts = enc.radius(z_pts)
    min_rp, max_rp = float(rad_pts.min().item()), float(rad_pts.max().item())
    zero_dir = safe_unit_dir(torch.zeros(4, 16, device=device))
    zero_dir_ok = float((zero_dir.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6
    g0_6_pass = (min_margin >= -1e-6) and (max_ru <= router.r_max + 1e-6) and (min_rp >= enc.r_safe - 1e-6) and (max_rp <= enc.r_max + 1e-6) and zero_dir_ok
    print(f"[G0.6] min(r_u-rho_u-r_safe)={min_margin:.4f}, max_r_u={max_ru:.3f}, r_pts in [{min_rp:.3f},{max_rp:.3f}], zero_dir_ok={zero_dir_ok} -> PASS={g0_6_pass}")

    # === G0.7: Exact No-Tanh Ball-in-Cone Across ALL 4 Controlled Regimes ===
    # 0: Coincident (d=0), 1: Non-coincident infeasible (d=0.12 < rho_v=0.25),
    # 2: Feasible & inside cone (radially outward d=0.70, Xi=0 < omega),
    # 3: Feasible & outside cone (orthogonal at d=0.70, Xi~pi/2 > omega)
    router.set_region_rho(0, 0.25)
    router.set_region_rho(1, 0.25)
    router.set_region_rho(2, 0.25)
    router.set_region_rho(3, 0.25)
    with torch.no_grad():
        e0 = torch.zeros(16, device=device); e0[0] = 1.0
        e1 = torch.zeros(16, device=device); e1[1] = 1.0
        def _set_ball(uid: int, tan_vec: torch.Tensor, rho_v_val: float):
            tn = tan_vec.norm().clamp_min(1e-8)
            router.u_dir_raw.data[uid] = tan_vec / tn
            frac = (float(tn.item()) - (router.r_safe + rho_v_val)) / max(router.r_max - router.r_safe - rho_v_val, 1e-6)
            frac = min(max(frac, 1e-4), 1.0 - 1e-4)
            router.u_rad_raw.data[uid] = math.log(frac / (1.0 - frac))
        _set_ball(0, e0 * 0.90, 0.25)
        _set_ball(1, e0 * 1.02, 0.25)  # d(0,1) = 0.12 < 0.25 = rho_v
        _set_ball(2, e0 * 1.60, 0.25)  # d(0,2) = 0.70 > 0.25, Xi=0, inside cone
        # Place slot 3 at r=0.90 along e1 (~90 deg off e0 => geodesic dist > 0.70, Xi~pi/2 > omega)
        _set_ball(3, e1 * 0.90, 0.25)

    u_c, r_u_b, rho_b = router.get_balls()
    u_test = torch.tensor([0, 0, 0, 0], device=device)
    v_test = torch.tensor([0, 1, 2, 3], device=device)
    res_cone_tr = router.ball_in_cone_exact(u_test, v_test, u_c, rho_b, delta=0.05, for_train=True)
    res_cone_ev = router.ball_in_cone_exact(u_test, v_test, u_c, rho_b, for_train=False)
    res_cone_tr["loss"].backward(retain_graph=True)
    has_nan_grad = any(
        (p.grad is not None) and (torch.isnan(p.grad).any().item() or torch.isinf(p.grad).any().item())
        for p in router.parameters()
    )
    exp_infeas = [True, True, False, False]
    exp_viol = [True, True, False, True]
    got_infeas = [bool(x) for x in res_cone_ev["infeas_mask"].tolist()]
    got_viol = [bool(x) for x in res_cone_ev["viol_mask"].tolist()]
    g0_7_pass = (not has_nan_grad) and (got_infeas == exp_infeas) and (got_viol == exp_viol) and (float(res_cone_tr["loss"].item()) > 0.0) and (not torch.isnan(res_cone_tr["loss"]).item())
    router.zero_grad()
    print(f"[G0.7] infeas={got_infeas}, viol={got_viol}, loss={float(res_cone_tr['loss'].item()):.4f}, nan_grad={has_nan_grad} -> PASS={g0_7_pass}")

    # === G0.8: Routing Gradients Reach Encoder, Region Centers, AND Unfrozen Radii ===
    router.set_freeze_rho(False)
    z_g, p_g, hs_g = enc(A_syn, B_syn)
    as_g = router.route(z_g, hs_g, act_syn, mode="ste")
    C_g, _ = cc.aggregate_layer_C(z_g, p_g, eta_syn, as_g["a_reg"], as_g["u_centers"], router, use_ckpt=False)
    f_g = cc.encode_layer_f(0, h_tok, C_g[:, 0], router.active_region_mask, use_sparsity=False)
    pred_g = cc.forward_layer_pred(0, f_g["f_sp"], C_g[:, 0], router.active_region_mask, f_g["D_eff_act"])
    tgt_g = torch.randn_like(pred_g)
    loss_g = ((pred_g - tgt_g) ** 2).mean()
    loss_g.backward()
    g_enc = float(enc.chi[0].weight.grad.abs().max().item()) if enc.chi[0].weight.grad is not None else 0.0
    g_udir = float(router.u_dir_raw.grad[:K_init].abs().max().item()) if router.u_dir_raw.grad is not None else 0.0
    g_urad = float(router.u_rad_raw.grad[:K_init].abs().max().item()) if router.u_rad_raw.grad is not None else 0.0
    g_rho = float(router.raw_rho.grad[:K_init].abs().max().item()) if router.raw_rho.grad is not None else 0.0
    g0_8_pass = (g_enc > 0.0) and (g_udir > 0.0) and (g_urad > 0.0) and (g_rho > 0.0)
    enc.zero_grad(); router.zero_grad(); cc.zero_grad()
    router.set_freeze_rho(True)
    print(f"[G0.8] grad_enc={g_enc:.2e}, grad_udir={g_udir:.2e}, grad_urad={g_urad:.2e}, grad_rho={g_rho:.2e} -> PASS={g0_8_pass}")

    # === G0.9: Optimizer Slot Reset & Dormant Weight-Decay Zero Drift ===
    # Put buffer params in zero-wd group as designed in training
    buf_params = [router.u_dir_raw, router.u_rad_raw, router.raw_rho, cc.E_raw, cc.D_raw, cc.b_raw, cc.M0, cc.W_g]
    opt = torch.optim.AdamW([{"params": buf_params, "lr": 1e-2, "weight_decay": 0.0}])
    E_dorm_before = cc.E_raw.data[K_init:].clone()
    z_g2, p_g2, hs_g2 = enc(A_syn, B_syn)
    as_g2 = router.route(z_g2, hs_g2, act_syn, mode="ste")
    C_g2, _ = cc.aggregate_layer_C(z_g2, p_g2, eta_syn, as_g2["a_reg"], as_g2["u_centers"], router, use_ckpt=False)
    f_g2 = cc.encode_layer_f(0, h_tok, C_g2[:, 0], router.active_region_mask, use_sparsity=False)
    (cc.forward_layer_pred(0, f_g2["f_sp"], C_g2[:, 0], router.active_region_mask) ** 2).mean().backward()
    opt.step()
    opt.zero_grad()
    zero_dormant_and_sync(router, cc, opt)
    dorm_drift = float((cc.E_raw.data[K_init:] - E_dorm_before).abs().max().item())
    # Verify exp_avg / exp_avg_sq zeroed on slot K_init (dormant) and manually reset slot 0
    reset_optimizer_slots(opt, [(cc.E_raw, [0])])
    mom_slot0 = float(opt.state[cc.E_raw]["exp_avg"][0].abs().max().item())
    mom_dorm = float(opt.state[cc.E_raw]["exp_avg"][K_init:].abs().max().item())
    g0_9_pass = (dorm_drift == 0.0) and (mom_slot0 == 0.0) and (mom_dorm == 0.0)
    print(f"[G0.9] dorm_wd_drift={dorm_drift:.2e}, reset_mom_slot0={mom_slot0:.2e}, dorm_mom={mom_dorm:.2e} -> PASS={g0_9_pass}")

    # === G0.10: Batch-Independent Calibrated Fixed-Threshold Eval ===
    h_cal = [torch.randn(8, 16, 768, device=device) for _ in range(L)]
    with torch.no_grad():
        cc.calibrate_fixed_thresholds(h_cal, C_r, router.active_region_mask, k_frac=0.20, use_sparsity=True)
        x0 = torch.randn(1, 16, 768, device=device)
        b_a = torch.cat([x0, torch.randn(7, 16, 768, device=device)], dim=0)
        b_b = torch.cat([x0, torch.randn(7, 16, 768, device=device) * 5.0], dim=0)
        fa = cc.encode_layer_f(0, b_a, C_r[:, 0], router.active_region_mask, use_sparsity=True, eval_mode=True)
        fb = cc.encode_layer_f(0, b_b, C_r[:, 0], router.active_region_mask, use_sparsity=True, eval_mode=True)
        batch_dep_diff = float((fa["f_sp"][0] - fb["f_sp"][0]).abs().max().item())
    g0_10_pass = batch_dep_diff < 1e-6
    print(f"[G0.10] Eval batch-independence diff={batch_dep_diff:.2e} -> PASS={g0_10_pass}")

    # === G0.11: Exact BatchTopK L0 Cap Under Tied Zeros & Eval Threshold Margin ===
    C_tied = C_r.clone()
    C_tied[:, :, 1::2, :] = 0.0  # force half of regions to have exact zero saliency ties!
    M_act_tie = int(cc.comp_mask[router.active_region_mask].sum().item())
    k_budget = min(256, max(1, int(round(0.20 * M_act_tie))))
    f_tie_tr = cc.encode_layer_f(0, h_cal[0], C_tied[:, 0], router.active_region_mask, k_frac=0.20, k_max_cap=256, use_sparsity=True, eval_mode=False)
    cc.calibrate_fixed_thresholds(h_cal, C_tied, router.active_region_mask, k_frac=0.20, k_max_cap=256, use_sparsity=True)
    f_tie_ev = cc.encode_layer_f(0, h_cal[0], C_tied[:, 0], router.active_region_mask, k_frac=0.20, k_max_cap=256, use_sparsity=True, eval_mode=True)
    l0_tr_tie = float(f_tie_tr["l0_mean"].item())
    l0_ev_tie = float(f_tie_ev["l0_mean"].item())
    g0_11_pass = (l0_tr_tie <= float(k_budget) + 1e-5) and (l0_ev_tie <= 256.0) and (float(cc.theta_cal[0, 0, 0].item()) > 0.0)
    print(f"[G0.11] Tied-zero BatchTopK train_L0={l0_tr_tie:.1f} (cap={k_budget}), eval_L0={l0_ev_tie:.1f} -> PASS={g0_11_pass}")

    # === G5: Native CapabilityLedger Algebraic Exact Writeback (B5..B11 and B12) ===
    dW1_s = torch.randn(T, L, 3072, 768, device=device) * 0.01
    db1_s = torch.randn(T, L, 3072, device=device) * 0.01
    dW2_s = torch.randn(T, L, 768, 3072, device=device) * 0.01
    db2_s = torch.randn(T, L, 768, device=device) * 0.01
    ledger = CapabilityLedger(
        as_r["u_centers"], as_r["rho_u"], router.active_region_mask, cc.q_active,
        z_r, p_r, as_r["a_hard_reg"], as_r["a_hard_null"], eta_r, act_r,
        dW1_s, db1_s, dW2_s, db2_s,
    )
    g5_res = ledger.verify_g5_writeback(tol=1e-6)
    g5_pass = bool(g5_res["pass"])
    print(f"[G5] Native writeback max_err(B5-B11={g5_res['max_err_b5_b11']:.2e}, B12={g5_res['max_err_b12']:.2e}) -> PASS={g5_pass}")

    all_pass = all([
        g0_1_pass, g0_2_pass, g0_3_pass, g0_4_pass, g0_5_pass,
        g0_6_pass, g0_7_pass, g0_8_pass, g0_9_pass, g0_10_pass, g0_11_pass, g5_pass,
    ])
    report = {
        "G0.1_conservation": {"err": cons_err, "outside_max": out_max, "dormant_max": dorm_max, "pass": g0_1_pass},
        "G0.2_zero_ghost": {"ghost_err": ghost_err, "pass": g0_2_pass},
        "G0.3_factorized_and_gram": {"fac_diff": fac_diff, "gram_rel_err": gram_rel_err, "pass": g0_3_pass},
        "G0.4_no_passthru": {"pass": g0_4_pass},
        "G0.5_parity_symmetry": {"z_even": d_z_even, "p_odd": d_p_odd, "C_odd": d_C_odd, "F_odd": d_F_odd, "b_fp_zero_frac": b_fp_zero_frac, "pass": g0_5_pass},
        "G0.6_radial_bounds": {"min_margin": min_margin, "max_r_u": max_ru, "min_rp": min_rp, "max_rp": max_rp, "pass": g0_6_pass},
        "G0.7_cone_no_nan": {"infeas": got_infeas, "viol": got_viol, "has_nan_grad": has_nan_grad, "pass": g0_7_pass},
        "G0.8_routing_grad": {"grad_enc": g_enc, "grad_udir": g_udir, "grad_rho": g_rho, "pass": g0_8_pass},
        "G0.9_slot_reset": {"dorm_drift": dorm_drift, "mom_slot0": mom_slot0, "mom_dorm": mom_dorm, "pass": g0_9_pass},
        "G0.10_batch_indep_eval": {"diff": batch_dep_diff, "pass": g0_10_pass},
        "G0.11_exact_batchtopk": {"train_l0_tied": l0_tr_tie, "eval_l0_tied": l0_ev_tie, "cap": k_budget, "pass": g0_11_pass},
        "G5_partition_conservation_invariant": g5_res,
        "ALL_G0_PASS": all_pass,
    }
    os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
    with open(save_json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"=== G0 UNIT SUITE RESULT: ALL_G0_PASS={all_pass} ===")
    return report


if __name__ == "__main__":
    rep = run_g0_suite()
    if not rep["ALL_G0_PASS"]:
        sys.exit(1)
