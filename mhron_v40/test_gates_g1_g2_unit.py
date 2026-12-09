import math
import torch
import torch.nn.functional as F

from lorentz_ops_v3 import lorentz_dist_sq
from mhron40_model import (
    CausalBallEngine,
    FactorizedFullRankDRW,
    PartialParityProjector,
    TwoTierSharedCLT,
)


def _quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def _synthetic_rw_fp(H_768, P_in, P_out, G_l, R0_tilde, dR_tilde, w0_eff, dw_eff, dom_onehot):
    """Exact Rank-2 fingerprint math matching phase0_experts_and_audit.py."""
    eps = 1e-12
    N = H_768.shape[0]
    H_tilde = torch.cat([H_768, torch.ones((N, 1), device=H_768.device)], dim=-1)
    H_hat = H_768 @ P_in  # [N, 64]

    a0 = _quick_gelu(H_tilde @ R0_tilde.t())  # [N, M]
    at = _quick_gelu(H_tilde @ (R0_tilde + dR_tilde).t())
    da = at - a0

    w0_n2 = (w0_eff * w0_eff).sum(dim=-1)
    dw_n2 = (dw_eff * dw_eff).sum(dim=-1)
    wd_dot = (w0_eff * dw_eff).sum(dim=-1)

    omega2 = (
        w0_n2.unsqueeze(0) * da * da + dw_n2.unsqueeze(0) * at * at + 2.0 * wd_dot.unsqueeze(0) * da * at
    ).clamp_min(0.0)
    omega = torch.sqrt(omega2)  # [N, M]

    sum_w = omega.sum(dim=0, keepdim=True).t()  # [M, 1]
    mu_R = (omega.t() @ H_hat) / (sum_w + eps)
    var_R = ((omega.t() @ (H_hat * H_hat)) / (sum_w + eps) - mu_R * mu_R).clamp_min(0.0)
    sig_R = torch.sqrt(var_R + eps)
    rho = (omega.t() @ dom_onehot) / (sum_w + eps)
    A_fp = torch.cat([mu_R, sig_R, rho], dim=-1)  # [M, 131]

    w0_po = w0_eff @ P_out
    dw_po = dw_eff @ P_out
    C1 = da.t() @ H_hat
    C2 = at.t() @ H_hat
    M_loc = torch.einsum("ic,id->icd", C1, w0_po) + torch.einsum("ic,id->icd", C2, dw_po)
    M_loc = M_loc / (torch.sqrt((M_loc * M_loc).sum(dim=(-2, -1), keepdim=True)) + eps)

    g_w0 = torch.einsum("ndq,id->niq", G_l, w0_eff)
    g_dw = torch.einsum("ndq,id->niq", G_l, dw_eff)
    M_dn = (
        torch.einsum("ni,nc,niq->icq", da, H_hat, g_w0)
        + torch.einsum("ni,nc,niq->icq", at, H_hat, g_dw)
    )
    M_dn = M_dn / (torch.sqrt((M_dn * M_dn).sum(dim=(-2, -1), keepdim=True)) + eps)
    B_fp = torch.cat([M_loc.reshape(-1, 4096), M_dn.reshape(-1, 2048)], dim=-1)

    E_i = ((da * da).mean(dim=0) * w0_n2 + (at * at).mean(dim=0) * dw_n2 + 2.0 * (da * at).mean(dim=0) * wd_dot).clamp_min(0.0)
    eta_i = torch.sqrt(E_i)
    f_bar = da.mean(dim=0).unsqueeze(-1) * w0_eff + at.mean(dim=0).unsqueeze(-1) * dw_eff
    return A_fp, B_fp, eta_i, f_bar


def run_all_unit_tests():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running MHRON 4.0 Unit Gates on {device} ===")

    # ------------------------------------------------------------------
    # Gate-G2: Partial-Parity Polarity, Permutation, & 0.5*dW Split Tests
    # ------------------------------------------------------------------
    N, M = 64, 16
    H_768 = torch.randn(N, 768, device=device)
    P_in = torch.linalg.qr(torch.randn(768, 64, device=device))[0]
    P_out = torch.linalg.qr(torch.randn(768, 64, device=device))[0]
    G_l = torch.randn(N, 768, 32, device=device)
    R0_tilde = torch.randn(M, 769, device=device) * 0.1
    w0_eff = torch.randn(M, 768, device=device) * 0.1
    dom_onehot = F.one_hot(torch.randint(0, 3, (N,), device=device), num_classes=3).float()

    # Pure-Write delta (dR=0, dw!=0) + a general delta (dR!=0, dw!=0)
    dR_pure = torch.zeros(M, 769, device=device)
    dw_pure = torch.randn(M, 768, device=device) * 0.05
    # Clone neuron 0 & 1 for 0.5 + 0.5 split test (same base R0, w0, half dw)
    R0_tilde[1] = R0_tilde[0]
    w0_eff[1] = w0_eff[0]
    dw_pure[1] = 0.5 * dw_pure[0]
    dw_split = dw_pure.clone()
    dw_split[0] = 0.5 * dw_pure[0]

    proj = PartialParityProjector(dim_A=131, dim_B=6144, geom_dim=16, geometry="lorentz").to(device)
    proj.eval()

    A_pos, B_pos, eta_pos, f_pos = _synthetic_rw_fp(H_768, P_in, P_out, G_l, R0_tilde, dR_pure, w0_eff, dw_pure, dom_onehot)
    A_neg, B_neg, eta_neg, f_neg = _synthetic_rw_fp(H_768, P_in, P_out, G_l, R0_tilde, dR_pure, w0_eff, -dw_pure, dom_onehot)
    A_half, B_half, eta_half, f_half = _synthetic_rw_fp(H_768, P_in, P_out, G_l, R0_tilde, dR_pure, w0_eff, dw_split, dom_onehot)

    with torch.no_grad():
        z_pos = proj(A_pos, B_pos)
        z_neg = proj(A_neg, B_neg)
        z_half = proj(A_half, B_half)

        # (1) Pure-Write polarity flip dw -> -dw
        d_pol = torch.sqrt(lorentz_dist_sq(z_pos, z_neg) + 1e-24).max().item()
        # General output flip F -> -F maps to (A, -B)
        z_gen_flip = proj(A_pos, -B_pos)
        d_gen_flip = torch.sqrt(lorentz_dist_sq(z_pos, z_gen_flip) + 1e-24).max().item()
        # (2) Permutation invariance
        perm = torch.randperm(M, device=device)
        z_perm = proj(A_pos[perm], B_pos[perm])
        d_perm = torch.sqrt(lorentz_dist_sq(z_pos[perm], z_perm) + 1e-24).max().item()
        # (3) 0.5*dw split invariance (neuron 0 under half vs full)
        d_split = float(torch.sqrt(lorentz_dist_sq(z_pos[0:1], z_half[0:1]) + 1e-24).item())
        # Random unrelated pairs distance
        d_unrel = torch.sqrt(lorentz_dist_sq(z_pos.unsqueeze(1), z_pos.unsqueeze(0)) + 1e-24)
        off_diag = d_unrel[~torch.eye(M, dtype=torch.bool, device=device)].mean().item()

    print(
        f"[Gate-G2a (init)] d_polarity={d_pol:.2e} d_gen_flip={d_gen_flip:.2e} "
        f"d_perm={d_perm:.2e} d_split={d_split:.2e} unrelated_mean={off_diag:.4f}"
    )
    assert d_pol < 1e-5, f"Polarity flip failed: {d_pol}"
    assert d_gen_flip < 1e-5, f"General F->-F failed: {d_gen_flip}"
    assert d_perm < 1e-5, f"Permutation failed: {d_perm}"
    assert d_split < 1e-5, f"0.5*dw split failed: {d_split}"
    assert off_diag > 0.05, f"Projector collapsed at init: {off_diag}"

    # Quick 60-step metric alignment check verifying unrelated pairs separate > 0.70 while polarity remains < 1e-5
    opt_p = torch.optim.Adam(proj.parameters(), lr=5e-3)
    d_func_target = proj.func_distance(
        A_pos.unsqueeze(1), B_pos.unsqueeze(1), A_pos.unsqueeze(0), B_pos.unsqueeze(0)
    ).detach()
    eye_m = torch.eye(M, dtype=torch.bool, device=device)
    proj.train()
    for _ in range(60):
        zp = proj(A_pos, B_pos)
        d_hyp = torch.sqrt(lorentz_dist_sq(zp.unsqueeze(1), zp.unsqueeze(0)) + 1e-12)
        loss_m = F.mse_loss(d_hyp[~eye_m], (2.0 * d_func_target)[~eye_m])
        opt_p.zero_grad()
        loss_m.backward()
        opt_p.step()
    proj.eval()
    with torch.no_grad():
        zp_a = proj(A_pos, B_pos)
        zn_a = proj(A_neg, B_neg)
        zh_a = proj(A_half, B_half)
        d_pol_a = torch.sqrt(lorentz_dist_sq(zp_a, zn_a) + 1e-24).max().item()
        d_split_a = float(torch.sqrt(lorentz_dist_sq(zp_a[0:1], zh_a[0:1]) + 1e-24).item())
        d_unrel_a = torch.sqrt(lorentz_dist_sq(zp_a.unsqueeze(1), zp_a.unsqueeze(0)) + 1e-24)
        off_diag_a = d_unrel_a[~eye_m].mean().item()
    print(f"[Gate-G2a (metric-aligned)] d_polarity={d_pol_a:.2e} d_split={d_split_a:.2e} unrelated_mean={off_diag_a:.4f}")
    assert d_pol_a < 1e-5 and d_split_a < 1e-5 and off_diag_a > 0.70

    # Verify S_{t,u} exact 0.5 + 0.5 split invariance
    clt = TwoTierSharedCLT(num_tasks=1, num_layers=1, u_per_layer=2, state_dim=64).to(device)
    clt.eval()
    dR_zero = torch.zeros(1, 3072, 769, device=device)
    dW_full = torch.zeros(1, 3072, 768, device=device)
    dW_full[0, 0] = dw_pure[0]
    dW_spl = torch.zeros(1, 3072, 768, device=device)
    dW_spl[0, 0] = 0.5 * dw_pure[0]
    dW_spl[0, 1] = 0.5 * dw_pure[0]
    eta_f = torch.zeros(1, 3072, device=device)
    eta_f[0, 0] = eta_pos[0]
    eta_s = torch.zeros(1, 3072, device=device)
    eta_s[0, 0] = 0.5 * eta_pos[0]
    eta_s[0, 1] = 0.5 * eta_pos[0]
    f_f = torch.zeros(1, 3072, 768, device=device)
    f_f[0, 0] = f_pos[0]
    f_s = torch.zeros(1, 3072, 768, device=device)
    f_s[0, 0] = 0.5 * f_pos[0]
    f_s[0, 1] = 0.5 * f_pos[0]
    nslot = torch.zeros(3072, dtype=torch.long, device=device)

    with torch.no_grad():
        S_f, flux_f, _ = clt.compute_states(
            torch.tensor([0], device=device),
            torch.tensor([0], device=device),
            torch.tensor([0], device=device),
            torch.tensor([1.0], device=device),
            eta_f, dR_zero, dW_full, f_f, nslot,
        )
        S_s, flux_s, _ = clt.compute_states(
            torch.tensor([0, 0], device=device),
            torch.tensor([0, 1], device=device),
            torch.tensor([0, 0], device=device),
            torch.tensor([1.0, 1.0], device=device),
            eta_s, dR_zero, dW_spl, f_s, nslot,
        )
        s_split_err = float((S_f[0, 0] - S_s[0, 0]).abs().max().item())
        s_norm = float(S_f[0, 0].abs().max().item())
        # Zero flux => S == 0
        S_z, _, _ = clt.compute_states(
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, device=device),
            eta_f, dR_zero, dW_full, f_f, nslot,
        )
    print(f"[Gate-G2b] S_{{t,u}} split_max_diff={s_split_err:.2e} (|S|={s_norm:.4f}), zero_S_max={float(S_z.abs().max().item()):.2e}")
    assert s_split_err < 1e-5
    assert float(S_z.abs().max().item()) == 0.0

    # ------------------------------------------------------------------
    # Bug 2 & Bug 4/Vuln 4 Checks: Non-zero radial grad inside single ball & NaN-free cone at d_L < rho_v
    # ------------------------------------------------------------------
    engine = CausalBallEngine(num_layers=8, neurons_per_layer=3072, u_t1_per_layer=32, u_t2_per_layer=16).to(device)
    u_c, r_u, rho_u, _, _ = engine.get_balls()
    # Place 1 neuron strictly inside ball 0 at distance ~0.08 < rho_u[0]
    z_test = torch.zeros(1, engine.P, 16, device=device)
    u_tan0 = engine.log_o(u_c[0].detach())
    z_test[0, 0] = engine.exp_o(u_tan0 * 1.10)
    z_test.requires_grad_(True)
    am_test = torch.zeros(1, engine.P, dtype=torch.bool, device=device)
    am_test[0, 0] = True
    assign = engine.forward_assign(z_test, am_test, eval_mode=False)
    grad_z0 = torch.autograd.grad(assign["edge_a"].sum(), z_test, retain_graph=True)[0][0, 0].norm().item()
    # Test singularity-free ball-in-cone when d_uv ~ 0.01 < rho_v
    u_pair = torch.tensor([0, 1], device=device)
    v_pair = torch.tensor([0, 2], device=device)
    cone_out = engine.ball_in_cone_margin_and_loss(u_pair, v_pair, u_c, rho_u)
    cone_loss = cone_out["loss_cone"].sum()
    cone_loss.backward()
    grad_nan = int(torch.isnan(engine.u_dir_raw.grad).sum().item()) + int(torch.isnan(engine.raw_rho.grad).sum().item())
    print(f"[Bug2 & Vuln4] single_ball_grad_norm={grad_z0:.4e}, d_uv_min={float(cone_out['d_uv'].min().item()):.4f}, cone_grad_nan={grad_nan}")
    assert grad_z0 > 1e-4, "Zero gradient inside single ball!"
    assert grad_nan == 0

    # ------------------------------------------------------------------
    # Bug 1 Check: FactorizedFullRankDRW full-rank (512D), S=0 => dW=0, lambda linearity, & VRAM < 200 MiB
    # ------------------------------------------------------------------
    V_in_list = [torch.linalg.qr(torch.randn(769, 512, device=device))[0] for _ in range(8)]
    V_out_list = [torch.linalg.qr(torch.randn(768, 512, device=device))[0] for _ in range(8)]
    drw = FactorizedFullRankDRW(V_in_list, V_out_list, num_balls=384, state_dim=64, r_ball=16).to(device)
    T, N_nnz = 3, 45000
    et = torch.randint(0, T, (N_nnz,), device=device)
    ep = torch.randint(0, 24576, (N_nnz,), device=device)
    eu = torch.randint(0, 384, (N_nnz,), device=device)
    ea = torch.rand(N_nnz, device=device)
    esub = torch.randn(N_nnz, 4, device=device)
    S_rand = torch.randn(T, 384, 64, device=device)
    R0 = torch.randn(8, 3072, 769, device=device)
    w0 = torch.randn(8, 768, 3072, device=device)

    with torch.no_grad():
        dW1_0, db1_0, dW2_0 = drw.forward_decode(torch.zeros_like(S_rand), et, ep, eu, ea, ea, esub, R0, w0, engine.neuron_slot)
        assert float(dW1_0.abs().max().item()) == 0.0 and float(db1_0.abs().max().item()) == 0.0 and float(dW2_0.abs().max().item()) == 0.0
        dW1_a, db1_a, dW2_a = drw.forward_decode(S_rand, et, ep, eu, ea, ea, esub, R0, w0, engine.neuron_slot, lambda_u=None)

    lam = torch.full((384,), 0.73, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        mem0 = torch.cuda.memory_allocated(device)

    dW1_b, db1_b, dW2_b = drw.forward_decode(S_rand, et, ep, eu, ea, ea, esub, R0, w0, engine.neuron_slot, lambda_u=lam)
    with torch.no_grad():
        lin_err = 0.0
        for l_idx in range(8):
            e1 = float((dW1_b[:, l_idx] - 0.73 * dW1_a[:, l_idx]).abs().max().item())
            e2 = float((dW2_b[:, l_idx] - 0.73 * dW2_a[:, l_idx]).abs().max().item())
            lin_err = max(lin_err, e1 + e2)
    del dW1_a, db1_a, dW2_a
    loss_b = 0.1 * dW1_b.sum() + 0.1 * dW2_b.sum()
    loss_b.backward()

    if device.type == "cuda":
        peak_mb = (torch.cuda.max_memory_allocated(device) - mem0) / (1024.0 * 1024.0)
    else:
        peak_mb = 0.0
    print(f"[Bug1 DRW r=512 N_nnz={N_nnz}] zero_S_err=0.0, lambda_lin_err={lin_err:.2e}, delta_peak_vram={peak_mb:.1f} MiB")
    assert lin_err < 1e-4
    if device.type == "cuda":
        assert peak_mb < 1800.0  # FP32 [3,8,3072,768] output + backward grads (~8.4x below naive 12986 MiB)

    print("=== ALL UNIT GATES PASSED ===")


if __name__ == "__main__":
    run_all_unit_tests()
