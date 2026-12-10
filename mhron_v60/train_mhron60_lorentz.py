import argparse
import copy
import importlib.util
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mhron60_common import (
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    lorentz_chi2_quarter,
    lorentz_dist_sq,
    lorentz_exp_o,
    lorentz_radius,
    sha256_file,
)
from phase0_probe_ops import (
    build_disjoint_fp_splits,
    build_or_load_probe_b4_val,
    extract_frozen_block_linear_params,
    load_phase0_experts,
    make_token_pos_enc,
    run_expert_trajectories,
)
from rw_set_lorentz import (
    Entmax15Fn,
    JointRWLorentzNetwork,
    JumpGELUFn,
    LayerSharedRWDict,
    LorentzCrossLayerFlow,
    MultiHeadLorentzProjector,
    StepL0GateFn,
    StructuredLinearTransportFn,
    batched_multihead_lorentz_dist,
    collect_activations_streaming,
    compute_proj_angular_dist,
    native_gelu,
    pairwise_lorentz_dist_sq,
    pairwise_multihead_lorentz_dist_sq,
    pairwise_multihead_squared_lorentzian,
    pairwise_squared_lorentzian,
    smooth_tangent_cap,
)


def classify_level3_usage(
    fire_tk: torch.Tensor,
    c_tk: torch.Tensor,
    min_fire: float = 1e-4,
    eps_c: float = 1e-4,
) -> Dict[str, object]:
    """
    Exact task-dimension-preserving Level-3 usage classification:
      fire_tk: [T, K] per-task firing frequency f_{t,k}
      c_tk:    [T, K] signed task coefficients
    """
    c_abs = c_tk.abs()
    c_max = c_abs.max(dim=0).values.clamp_min(1e-8)
    act_t = (fire_tk > min_fire) & (c_abs > eps_c) & (c_abs > 0.05 * c_max.unsqueeze(0))
    nt = act_t.sum(dim=0)
    opp_atom, same_atom = 0, 0
    for k_i in torch.where(nt >= 2)[0].tolist():
        ts = torch.where(act_t[:, k_i])[0].tolist()
        if any(float(c_tk[a, k_i] * c_tk[b, k_i]) < 0.0 for ii, a in enumerate(ts) for b in ts[ii + 1 :]):
            opp_atom += 1
        else:
            same_atom += 1
    active_used = int((nt >= 1).sum().item())
    sh_3 = int((nt == 3).sum().item())
    sh_2 = int((nt == 2).sum().item())
    sp_1 = int((nt == 1).sum().item())
    return {
        "active_used_atoms": active_used,
        "shared_3_of_3_atoms": sh_3,
        "shared_2_of_3_atoms": sh_2,
        "specialized_1_of_3_atoms": sp_1,
        "shared_same_sign_c_atoms": same_atom,
        "shared_opposite_polarity_c_atoms": opp_atom,
        "shared_ratio": round(float(sh_3 + sh_2) / float(max(1, active_used)), 4),
        "conflict_ratio": round(float(opp_atom) / float(max(1, active_used)), 4),
    }


def build_cross_layer_task_exclusion_mask(dom_t: torch.Tensor, layer_id: torch.Tensor) -> torch.Tensor:
    """Strictly exclude BOTH same dominant task AND same layer candidates for Audit 4."""
    return (dom_t[:, None] == dom_t[None, :]) | (layer_id[:, None] == layer_id[None, :])


def enforce_fvu_gate(stage_name: str, val_res: dict, fvu_target: float, out_dir: str) -> None:
    if float(val_res["max_fvu_all"]) > float(fvu_target):
        os.makedirs(out_dir, exist_ok=True)
        fail_path = os.path.join(out_dir, f"failed_gate_{stage_name.lower()}.json")
        with open(fail_path, "w", encoding="utf-8") as f:
            json.dump({"stage": stage_name, "fvu_target": fvu_target, "val_res": val_res}, f, indent=2)
        raise RuntimeError(
            f"HARD GATE FAILED at {stage_name}: max_fvu_all={val_res['max_fvu_all']:.6f} > target={fvu_target:.6f}. "
            f"Saved diagnostics to {fail_path}."
        )


@torch.no_grad()
def _collect_valid_active_atoms(
    dicts: nn.ModuleList,
    fp_split: dict,
    device: torch.device,
    min_norm: float = 1e-3,
    min_fire: float = 1e-4,
    img_chunk: int = 32,
) -> List[torch.Tensor]:
    L = len(dicts)
    valid_by_l: List[torch.Tensor] = []
    for l in range(L):
        h_l = fp_split["h_ln2_layers"][l]
        N_imgs = int(h_l.shape[1])
        T = int(h_l.shape[0])
        S_tok = int(h_l.shape[2])
        sq_acc = torch.zeros(dicts[l].K, device=device, dtype=torch.float64)
        cnt_acc = torch.zeros(dicts[l].K, device=device, dtype=torch.float64)
        tot_tok = T * N_imgs * S_tok
        for n0 in range(0, N_imgs, img_chunk):
            n1 = min(N_imgs, n0 + img_chunk)
            a_c, _ = dicts[l].encode_activations_for_fp(h_l[:, n0:n1], None)
            sq_acc += (a_c.double() ** 2).sum(dim=-1)
            cnt_acc += (a_c.abs() > 0.0).double().sum(dim=-1)
        norms = torch.sqrt(sq_acc)
        fire = cnt_acc / float(max(tot_tok, 1))
        valid = torch.where((norms > min_norm) & (fire > min_fire))[0]
        if valid.numel() == 0:
            raise RuntimeError(
                f"Layer {l} has 0 valid active atoms on probe pool (max_norm={float(norms.max()):.2e}, max_fire={float(fire.max()):.2e})!"
            )
        valid_by_l.append(valid)
    return valid_by_l


def _test_v50_numerical_equivalence(device: torch.device) -> Optional[Dict[str, float]]:
    """
    P2-1 Self-Containment Numerical Equivalence Check:
    Dynamically load legacy /root/autodl-tmp/mhron_v50/lorentz_ops_v3.py & mhron40_data.py
    (ONLY inside unit tests; zero runtime dependency!) and verify < 1e-6 match.
    """
    v50_lor_path = "/root/autodl-tmp/mhron_v50/lorentz_ops_v3.py"
    v50_dat_path = "/root/autodl-tmp/mhron_v50/mhron40_data.py"
    if not (os.path.exists(v50_lor_path) and os.path.exists(v50_dat_path)):
        return None

    spec_l = importlib.util.spec_from_file_location("_v50_lor", v50_lor_path)
    mod_l = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(mod_l)

    p = torch.cat([torch.zeros(4, 64, device=device), torch.randn(16, 64, device=device) * 0.01, torch.randn(16, 64, device=device) * 1.5], dim=0)
    q = torch.cat([p[:4], torch.randn(16, 64, device=device) * 0.01, torch.randn(16, 64, device=device) * 1.5], dim=0)
    v = torch.cat([torch.zeros(4, 64, device=device), torch.randn(16, 64, device=device) * 0.5], dim=0)

    exp_diff = float((lorentz_exp_o(v) - mod_l.lorentz_exp_o(v)).abs().max().item())
    rad_diff = float((lorentz_radius(p) - mod_l.lorentz_radius(p)).abs().max().item())
    chi_diff = float((lorentz_chi2_quarter(p, q) - mod_l.lorentz_chi2_quarter(p, q)).abs().max().item())
    dsq_diff = float((lorentz_dist_sq(p, q) - mod_l.lorentz_dist_sq(p, q)).abs().max().item())
    max_lor_diff = max(exp_diff, rad_diff, chi_diff, dsq_diff)
    assert max_lor_diff < 1e-6, f"v50 Lorentz numerical mismatch: {max_lor_diff}"

    spec_d = importlib.util.spec_from_file_location("_v50_dat", v50_dat_path)
    mod_d = importlib.util.module_from_spec(spec_d)
    spec_d.loader.exec_module(mod_d)

    class _MiniBlock(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.c_fc = nn.Linear(d, d * 4)
            self.mlp.c_proj = nn.Linear(d * 4, d)
            self.ls_2 = nn.Module()
            self.ls_2.gamma = nn.Parameter(torch.rand(d))

        def forward(self, x):
            return x + self.ls_2.gamma * self.mlp.c_proj(F.gelu(self.mlp.c_fc(x)))

    class _MiniVisual(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.conv1 = nn.Conv2d(3, d, kernel_size=2, stride=2, bias=False)
            self.class_embedding = nn.Parameter(torch.randn(d))
            self.positional_embedding = nn.Parameter(torch.randn(5, d))
            self.patch_dropout = nn.Identity()
            self.ln_pre = nn.LayerNorm(d)
            self.transformer = nn.Module()
            self.transformer.resblocks = nn.ModuleList([_MiniBlock(d) for _ in range(12)])

    vis = _MiniVisual().to(device).eval()
    w60 = FrozenCLIPMLPWrapper(vis, DEFAULT_BLOCKS)
    w50 = mod_d.FrozenCLIPMLPWrapper(vis, DEFAULT_BLOCKS)
    imgs = torch.randn(3, 3, 4, 4, device=device)
    b4_60 = w60.extract_b4(imgs, use_bf16=False)
    b4_50 = w50.extract_b4(imgs, use_bf16=False)
    wrap_b4_diff = float((b4_60 - b4_50).abs().max().item())
    m60 = w60.get_base_mlp_params(device=device)
    m50 = w50.get_base_mlp_params(device=device)
    wrap_param_diff = max(float((m60[k] - m50[k]).abs().max().item()) for k in ("W1", "b1", "W2", "b2", "ls2"))
    assert max(wrap_b4_diff, wrap_param_diff) < 1e-6, f"v50 Wrapper mismatch: b4={wrap_b4_diff}, p={wrap_param_diff}"
    return {"max_lor_diff": max_lor_diff, "max_wrap_diff": max(wrap_b4_diff, wrap_param_diff)}


def run_mandatory_unit_tests(device: torch.device):
    print("=== Running Mandatory Joint RW–Lorentz Unit Tests & Integrity Gates ===")
    torch.manual_seed(0)

    # 1) JumpGELUFn & StepL0GateFn analytical STE check (negative & positive theta)
    for th_val in (-1.5, 0.10):
        u = torch.tensor([[[th_val + 0.01]]], device=device, dtype=torch.float32, requires_grad=True)
        th = torch.tensor([th_val], device=device, dtype=torch.float32, requires_grad=True)
        y = JumpGELUFn.apply(u, th, 0.10)
        y.sum().backward()
        exp_gth = -float(native_gelu(torch.tensor(th_val)).item()) * (1.0 / 0.10)
        assert abs(float(th.grad.item()) - exp_gth) < 1e-4, f"JumpGELU grad_theta mismatch at {th_val}"
    u2 = torch.tensor([[[0.09, 0.11]]], device=device, dtype=torch.float32, requires_grad=True)
    th2 = torch.tensor([0.10, 0.10], device=device, dtype=torch.float32, requires_grad=True)
    StepL0GateFn.apply(u2, th2, 0.10).sum().backward()
    assert u2.grad is None and torch.allclose(th2.grad, torch.tensor([-10.0, -10.0], device=device))

    # 2) Entmax15Fn exact torch.autograd.gradcheck + K=3072 stress test (0 NaN)
    z_gc = torch.randn(4, 12, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(Entmax15Fn.apply, (z_gc,), eps=1e-6, atol=1e-4, rtol=1e-3), "Entmax15Fn gradcheck failed!"
    z_big = torch.cat([torch.randn(128, 3072, device=device) * 4.0 - 15.0, torch.full((128, 1), -1.5, device=device)], dim=-1).requires_grad_(True)
    p_big = Entmax15Fn.apply(z_big)
    (p_big * torch.randn_like(p_big)).sum().backward()
    assert torch.isfinite(p_big).all() and torch.isfinite(z_big.grad).all(), "Entmax15Fn stress NaN!"

    # 3) Squared Lorentzian Distance identity d_L^2 = -2 - 2<p, q>_L + coincidence + v50 equivalence
    p = torch.randn(10, 16, device=device) * 0.6
    q = torch.randn(12, 16, device=device) * 0.6
    p_c = p.clone().requires_grad_(True)
    q_c = torch.cat([p[:4], q[4:]], dim=0).clone().requires_grad_(True)
    d_pw = pairwise_lorentz_dist_sq(p_c, q_c)
    d_ref = lorentz_dist_sq(p_c[:, None, :], q_c[None, :, :])
    assert float((d_pw - d_ref).abs().max().item()) < 5e-5
    d_sq_lor = pairwise_squared_lorentzian(p_c, q_c)
    p0 = torch.sqrt(1.0 + (p_c * p_c).sum(dim=-1, keepdim=True))
    q0 = torch.sqrt(1.0 + (q_c * q_c).sum(dim=-1, keepdim=True))
    lor_ip = -(p0 @ q0.T) + (p_c @ q_c.T)
    d_sq_exact = (-2.0 - 2.0 * lor_ip).clamp_min(0.0)
    sl_diff = float((d_sq_lor - d_sq_exact).abs().max().item())
    assert sl_diff < 1e-5, f"Squared Lorentzian mismatch: {sl_diff}"
    assert float(d_sq_lor.diagonal()[:4].abs().max().item()) < 1e-6, "Squared Lorentzian non-zero at coincidence!"
    d_sq_lor.sum().backward()
    assert torch.isfinite(p_c.grad).all() and torch.isfinite(q_c.grad).all()
    v50_res = _test_v50_numerical_equivalence(device)

    # 4) MultiHeadLorentzProjector parity (d -> -d), tangent soft-cap (<=6.0), pre-cap monitor, orthogonal grads
    v_huge = torch.full((4, 16), 20.0 / math.sqrt(16.0), device=device)
    v_cap = smooth_tangent_cap(v_huge, r_max=6.0)
    assert float(v_cap.norm(dim=-1).max().item()) <= 6.0001 and torch.isfinite(lorentz_exp_o(v_cap)).all()

    net = JointRWLorentzNetwork(layer_indices=(5, 6), K=16, n_tasks=3, d_model=768).to(device)
    net.train()
    net.proj.reset_tangent_monitors()
    with torch.no_grad():
        net.dicts[0].theta.fill_(0.10)
        net.dicts[1].theta.fill_(0.10)
    z0, q0_m, k0_m = net.encode_layer(0)
    assert float((q0_m - z0).abs().max().item()) < 1e-6 and float((k0_m - z0).abs().max().item()) < 1e-6, "Zero-init Q/K mismatch!"
    d0_neg = -F.normalize(net.dicts[0].d_raw.detach(), dim=-1, eps=1e-8)
    z0_neg, q0_neg, k0_neg = net.encode_layer(0, d_override=d0_neg)
    par_diff = float((z0 - z0_neg).abs().max().item())
    assert par_diff < 1e-6 and float((q0_m - q0_neg).abs().max().item()) < 1e-6, f"D -> -D parity failed: {par_diff}"

    # 5) Row-chunked LorentzCrossLayerFlow equivalence + tau_0 == 1.0
    assert abs(float(net.flow.get_tau(0).item()) - 1.0) < 1e-5, "Initial tau != 1.0!"
    fl_t = LorentzCrossLayerFlow(ks=[11, 10], n_heads=4).to(device)
    zs_t = torch.randn(11, 4, 16, device=device, requires_grad=True)
    zd_t = torch.randn(10, 4, 16, device=device, requires_grad=True)
    A_unchunk, pn_unchunk = fl_t.compute_attention(zs_t, zd_t, 0, row_chunk=9999)
    A_chunk, pn_chunk = fl_t.compute_attention(zs_t, zd_t, 0, row_chunk=3)
    attn_fwd_diff = float((A_unchunk - A_chunk).norm().item() / A_unchunk.norm().clamp_min(1e-8).item())
    pn_fwd_diff = float((pn_unchunk - pn_chunk).norm().item() / pn_unchunk.norm().clamp_min(1e-8).item())
    assert attn_fwd_diff < 1e-5 and pn_fwd_diff < 1e-5, f"Chunk fwd mismatch: A={attn_fwd_diff}, pn={pn_fwd_diff}"
    g_u_zs, g_u_zd = torch.autograd.grad((A_unchunk * torch.sin(A_unchunk)).sum(), (zs_t, zd_t), retain_graph=True)
    g_c_zs, g_c_zd = torch.autograd.grad((A_chunk * torch.sin(A_chunk)).sum(), (zs_t, zd_t))
    g_zs_rel = float((g_u_zs - g_c_zs).norm().item() / g_u_zs.norm().clamp_min(1e-8).item())
    g_zd_rel = float((g_u_zd - g_c_zd).norm().item() / g_u_zd.norm().clamp_min(1e-8).item())
    assert g_zs_rel < 1e-5 and g_zd_rel < 1e-5, f"Chunk grad mismatch: zs={g_zs_rel}, zd={g_zd_rel}"

    # 6) Live two-way end-to-end coupling: L_org + L_flow -> proj & flow & ALL live RW params (c.grad=None from L_org/L_flow)
    z0_l, q0_l, k0_l = net.encode_layer(0)
    z1_l, q1_l, k1_l = net.encode_layer(1)
    d_H = torch.sqrt(pairwise_multihead_lorentz_dist_sq(torch.cat([z0_l, z1_l], dim=0), torch.cat([z0_l, z1_l], dim=0)).clamp_min(0.0) + 1e-6)
    l_org = (net.proj.kappa_G * d_H - 0.5).pow(2).mean()
    A_01, _ = net.flow.compute_attention(k0_l, q1_l, 0, row_chunk=4)
    (l_org + (A_01 ** 2).mean()).backward()
    tan_stats = net.proj.get_tangent_monitor_stats()
    assert tan_stats["tangent_norm_max"] > 0.0 and tan_stats["tangent_grad_norm_max"] > 0.0, f"Tangent monitor failed: {tan_stats}"
    for dl in net.dicts:
        for pname in ("e_raw", "log_g", "b_enc", "d_raw", "theta"):
            gp = getattr(dl, pname).grad
            assert gp is not None and float(gp.abs().max().item()) > 0.0, f"Missing live grad on {pname}!"
        assert dl.c.grad is None and dl.beta_dec.grad is None, "c/beta_dec leaked into L_org/L_flow!"

    # Orthogonal grad projection test
    net.dicts[0].project_orthogonal_grads_()
    d_hat0 = F.normalize(net.dicts[0].d_raw.detach(), dim=-1, eps=1e-8)
    e_hat0 = F.normalize(net.dicts[0].e_raw.detach(), dim=-1, eps=1e-8)
    orth_d = float((net.dicts[0].d_raw.grad * d_hat0).sum(dim=-1).abs().max().item())
    orth_e = float((net.dicts[0].e_raw.grad * e_hat0).sum(dim=-1).abs().max().item())
    assert orth_d < 1e-6 and orth_e < 1e-6, f"Orthogonal grad projection failed: d={orth_d}, e={orth_e}"

    # 9) Pure functional z layer-invariance & layer-aware Q/K routing shift + d -> -d parity
    net_inv = JointRWLorentzNetwork(layer_indices=(5, 6), K=12, n_tasks=3, d_model=768).to(device)
    with torch.no_grad():
        net_inv.proj.layer_emb.weight.normal_(0.0, 0.5)
        net_inv.proj.layer_to_q.weight.normal_(0.0, 0.2)
        net_inv.proj.layer_to_q.bias.normal_(0.0, 0.1)
        net_inv.proj.layer_to_k.weight.normal_(0.0, 0.2)
        net_inv.proj.layer_to_k.bias.normal_(0.0, 0.1)
        net_inv.proj.W_Q.normal_(0.0, 0.05)
        net_inv.proj.W_K.normal_(0.0, 0.05)
    z_l5, q_l5, k_l5 = net_inv.proj.encode_atoms(net_inv.dicts[0], 5)
    z_l6, q_l6, k_l6 = net_inv.proj.encode_atoms(net_inv.dicts[0], 6)
    z_inv_diff = float((z_l5 - z_l6).abs().max().item())
    q_sh_diff = float((q_l5 - q_l6).abs().max().item())
    k_sh_diff = float((k_l5 - k_l6).abs().max().item())
    assert z_inv_diff == 0.0, f"Functional z is NOT layer-invariant: {z_inv_diff}"
    assert q_sh_diff > 1e-3 and k_sh_diff > 1e-3, f"Q/K failed to reflect layer shifts: q={q_sh_diff}, k={k_sh_diff}"
    d_neg_inv = -F.normalize(net_inv.dicts[0].d_raw.detach(), dim=-1, eps=1e-8)
    z_n, q_n, k_n = net_inv.proj.encode_atoms(net_inv.dicts[0], 5, d_override=d_neg_inv)
    assert float((z_l5 - z_n).abs().max().item()) < 1e-6
    assert float((q_l5 - q_n).abs().max().item()) < 1e-6 and float((k_l5 - k_n).abs().max().item()) < 1e-6

    # 10) Ranking + Stratified-Stress L_org gradient isolation test
    net_inv.zero_grad(set_to_none=True)
    zq_t, _, _ = net_inv.encode_layer(0, atom_idx=torch.arange(4, device=device))
    zc_t, _, _ = net_inv.encode_layer(1, atom_idx=torch.arange(10, device=device))
    zc_b = zc_t.unsqueeze(0).expand(4, -1, -1, -1)
    kd_t = net_inv.proj.kappa_G * batched_multihead_lorentz_dist(zq_t, zc_b)
    df_t = torch.cat([
        torch.full((4, 4), 0.15, device=device),
        torch.full((4, 2), 0.55, device=device),
        torch.full((4, 4), 0.92, device=device),
    ], dim=-1)
    l_rk_t = (F.softplus(12.0 * (0.20 + kd_t[:, :4].unsqueeze(-1) - kd_t[:, 4:].unsqueeze(1))) / 12.0).mean()
    l_st_t = 0.25 * (
        ((kd_t[:, :2] - df_t[:, :2]) ** 2).mean()
        + ((kd_t[:, 2:4] - df_t[:, 2:4]) ** 2).mean()
        + ((kd_t[:, 4:6] - df_t[:, 4:6]) ** 2).mean()
        + ((kd_t[:, 6:10] - df_t[:, 6:10]) ** 2).mean()
    )
    (l_rk_t + l_st_t).backward()
    for pname in ("e_raw", "d_raw", "log_g", "b_enc", "theta"):
        for dl in net_inv.dicts:
            assert getattr(dl, pname).grad is not None and torch.isfinite(getattr(dl, pname).grad).all()
    for dl in net_inv.dicts:
        assert dl.c.grad is None and dl.beta_dec.grad is None

    # 11) Proximal Group-L21 + L1 shrinkage exact-zero test
    dl_px = LayerSharedRWDict(K=4, n_tasks=3, d_model=16).to(device)
    with torch.no_grad():
        dl_px.c.copy_(torch.tensor([
            [0.001, 0.004, 0.200, -0.500],
            [0.001, -0.001, 0.002, 0.000],
            [0.000, 0.000, 0.000, 0.300],
        ], device=device))
    _apply_proximal_c_(nn.ModuleList([dl_px]), cur_lr_c=1.0, ramp_sp=1.0, lam_l1=0.002, lam_group=0.005)
    assert float(dl_px.c[:, 0].abs().max().item()) == 0.0, "Group+L1 prox failed to zero small group!"
    assert float(dl_px.c[1, 2].item()) == 0.0, "L1 prox failed to zero small single entry!"
    assert float(dl_px.c[0, 3].abs().item()) > 0.48, "Prox over-shrank large group!"

    # 7) L0_raw vs L0_eff separation test
    dl_l0 = LayerSharedRWDict(K=8, n_tasks=3, d_model=16).to(device)
    with torch.no_grad():
        dl_l0.c.zero_()
        dl_l0.c[0, :3] = 1.0
        dl_l0.theta.fill_(-3.0)
    out_l0 = dl_l0(torch.randn(3, 5, 16, device=device))
    assert float(out_l0["l0_raw"][0].sum(dim=-1).mean().item()) > float(out_l0["l0_eff"][0].sum(dim=-1).mean().item())
    assert float(out_l0["l0_eff"][1:].abs().max().item()) == 0.0

    # 8) StructuredLinearTransportFn BF16 + A=0 + Native Base+3-Expert K=64 zero-step identity + gates
    TB, S, Ks, Kd, Fd = 3, 8, 10, 8, 32
    A_ref = torch.rand(Kd, Ks, device=device, requires_grad=True)
    A_fn = A_ref.detach().clone().requires_grad_(True)
    s_src = torch.randn(TB * S, Ks, device=device)
    s_ln1 = torch.randn(TB, S, Ks, device=device)
    aw = torch.softmax(torch.randn(TB, 12, S, S, device=device), dim=-1)
    inv2 = torch.ones(TB * S, 1, device=device) / 4.5
    eh, ds, dah = torch.randn(Kd, Fd, device=device), torch.randn(Ks, Fd, device=device), torch.randn(12, Ks, Fd, device=device)
    y_fn = StructuredLinearTransportFn.apply(A_fn, s_src, s_ln1, aw, inv2, eh, ds, dah)
    y_na = torch.matmul(s_src, (A_ref * torch.matmul(eh, ds.T)).T) / 4.5
    for h in range(12):
        y_na = y_na + torch.matmul(torch.bmm(aw[:, h], s_ln1).reshape(TB * S, Ks), (A_ref * torch.matmul(eh, dah[h].T)).T) / 4.5
    w = torch.randn_like(y_na)
    (y_fn * w).sum().backward()
    (y_na * w).sum().backward()
    g_rel = float((A_fn.grad - A_ref.grad).abs().max().item() / A_ref.grad.abs().max().clamp_min(1e-8).item())
    assert g_rel < 2e-2
    assert float(StructuredLinearTransportFn.apply(torch.zeros_like(A_fn), s_src, s_ln1, aw, inv2, eh, ds, dah).abs().max().item()) == 0.0

    dl_id = LayerSharedRWDict(K=64, n_tasks=3, d_model=64).to(device)
    W1_t = torch.randn(16, 64, device=device) * 0.4
    b1_t = torch.randn(16, device=device) * 0.2
    dW1_t = torch.randn(3, 16, 64, device=device) * 0.02
    db1_t = torch.randn(3, 16, device=device) * 0.01
    W2_t = torch.randn(64, 16, device=device) * 0.2
    dW2_t = torch.randn(3, 64, 16, device=device) * 0.01
    db2_t = torch.randn(3, 64, device=device) * 0.01
    ls2_t = torch.ones(64, device=device)
    h_in = torch.randn(3, 64, 64, device=device) * 3.8 + 0.7
    h_m_id = h_in.mean(dim=(0, 1))
    h_r_id = torch.sqrt(((h_in - h_m_id) ** 2).mean()).clamp_min(1e-6)
    dl_id.init_from_native_experts(W1_t, b1_t, dW1_t, db1_t, W2_t, dW2_t, ls2_t, db2_t * ls2_t.unsqueeze(0), h_m_id, h_rms=h_r_id, init_k=64)
    u0_nat = torch.matmul(h_in, W1_t.T) + b1_t.view(1, 1, -1)
    y0_nat = torch.matmul(native_gelu(u0_nat), W2_t.T)
    ut_nat = torch.einsum("tnd,tfd->tnf", h_in, W1_t.unsqueeze(0) + dW1_t) + (b1_t.unsqueeze(0) + db1_t).unsqueeze(1)
    yt_nat = torch.einsum("tnf,tdf->tnd", native_gelu(ut_nat), W2_t.unsqueeze(0) + dW2_t) + db2_t.unsqueeze(1)
    dF_syn = (yt_nat - y0_nat) * ls2_t.view(1, 1, -1)
    fvu_th3 = float(((dF_syn - dl_id(h_in)["dF_hat"]) ** 2).sum().item() / (dF_syn ** 2).sum().clamp_min(1e-8).item())
    assert fvu_th3 < 1e-2

    try:
        _collect_valid_active_atoms(nn.ModuleList([LayerSharedRWDict(K=8, n_tasks=3, d_model=768).to(device)]), {"h_ln2_layers": [torch.zeros(3, 2, 4, 768)]}, device)
        assert False
    except RuntimeError:
        pass
    try:
        enforce_fvu_gate("UnitGate", {"max_fvu_all": 0.012}, 0.01, "/tmp/mhron60_ut_gate")
        assert False
    except RuntimeError:
        pass
    u_l3 = classify_level3_usage(
        torch.tensor([[0.5, 0.2], [0.0, 0.3], [0.0, 0.0]], device=device),
        torch.tensor([[1.0, 1.0], [1.0, -1.0], [1.0, 0.0]], device=device),
    )
    assert u_l3["specialized_1_of_3_atoms"] == 1 and u_l3["shared_opposite_polarity_c_atoms"] == 1
    m_ex = build_cross_layer_task_exclusion_mask(torch.tensor([0, 0, 1]), torch.tensor([2, 3, 2]))
    assert bool(m_ex[0, 1].item()) and bool(m_ex[0, 2].item()) and not bool(m_ex[1, 2].item())

    v50_str = f"v50_equiv=OK(lor={v50_res['max_lor_diff']:.1e},wrap={v50_res['max_wrap_diff']:.1e})" if v50_res else "v50_equiv=SKIP(no_v50)"
    print(
        f"ALL JOINT UNIT TESTS PASSED (gradcheck OK, 0 NaN, sq_lor_diff={sl_diff:.2e}, parity={par_diff:.2e}, "
        f"tan_max={tan_stats['tangent_norm_max']:.3f}, orth=({orth_e:.1e},{orth_d:.1e}), "
        f"attn_chunk_diff={attn_fwd_diff:.2e}, grad_rel={g_rel:.2e}, zero_fvu_th3={fvu_th3:.4f}, {v50_str})."
    )


@torch.no_grad()
def evaluate_dict_heldout(
    dicts: nn.ModuleList,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    eval_bs: int = 32,
    layer_indices: Optional[Sequence[int]] = None,
) -> dict:
    """Evaluate exact energy-denominator FVU_{t,l}^{val}, L0_raw, L0_eff, active_c_frac, and Level-3 ratios."""
    T = len(TASKS_3)
    l_glob_list = list(range(len(wrapper.block_indices))) if layer_indices is None else [int(x) for x in layer_indices]
    L_sel = len(l_glob_list)
    assert len(dicts) == L_sel
    val_idx = probe["val_idx"]
    hb4_all = probe["hb4"]

    num_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    den_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_raw_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_eff_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_eff_1e2_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    fire_acc = [torch.zeros(T, dicts[loc_l].K, device=device, dtype=torch.float64) for loc_l in range(L_sel)]
    alive_raw = [torch.zeros(dicts[loc_l].K, device=device, dtype=torch.bool) for loc_l in range(L_sel)]
    alive_eff = [torch.zeros(dicts[loc_l].K, device=device, dtype=torch.bool) for loc_l in range(L_sel)]
    tok_cnt = 0

    for s0 in range(0, int(val_idx.numel()), eval_bs):
        s1 = min(int(val_idx.numel()), s0 + eval_bs)
        hb4_b = hb4_all[:, val_idx[s0:s1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        n_tok = int(hb4_b.shape[1]) * 197
        tok_cnt += n_tok
        for loc_l, glob_l in enumerate(l_glob_list):
            h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768)
            dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768)
            out = dicts[loc_l](h_l)
            err = dF_l.double() - out["dF_hat"].double()
            num_tl[:, loc_l] += (err * err).sum(dim=(1, 2))
            den_tl[:, loc_l] += (dF_l.double() ** 2).sum(dim=(1, 2))
            l0_raw_tl[:, loc_l] += out["l0_raw"].double().sum(dim=(1, 2))
            l0_eff_tl[:, loc_l] += out["l0_eff"].double().sum(dim=(1, 2))
            c_1e2 = (dicts[loc_l].c.detach().abs() > 1e-2).double()[:, None, :]
            l0_eff_1e2_tl[:, loc_l] += (out["l0_raw"].double() * c_1e2).sum(dim=(1, 2))
            fire_acc[loc_l] += (out["a"].abs() > 0.0).double().sum(dim=1)
            alive_raw[loc_l] |= (out["l0_raw"] > 0.0).any(dim=(0, 1))
            alive_eff[loc_l] |= (out["l0_eff"] > 0.0).any(dim=(0, 1))

    fvu_tl = (num_tl / den_tl.clamp_min(1e-12)).cpu()
    df_sq_tok_tl = (den_tl / float(max(tok_cnt, 1))).cpu()
    l0_raw_mean_tl = (l0_raw_tl / float(max(tok_cnt, 1))).cpu()
    l0_eff_mean_tl = (l0_eff_tl / float(max(tok_cnt, 1))).cpu()
    l0_eff_1e2_mean_tl = (l0_eff_1e2_tl / float(max(tok_cnt, 1))).cpu()

    per_layer = []
    act_c_fracs = []
    tot_active_used, tot_shared, tot_opp = 0, 0, 0
    for loc_l, glob_l in enumerate(l_glob_list):
        c_act_t = (dicts[loc_l].c.detach().abs() > dicts[loc_l].eps_c).float().mean(dim=-1).cpu()
        c_1e2_t = (dicts[loc_l].c.detach().abs() > 1e-2).float().mean(dim=-1).cpu()
        act_c_fracs.append(float(c_act_t.mean().item()))
        fire_tk = (fire_acc[loc_l] / float(max(tok_cnt, 1))).float()
        l3_l = classify_level3_usage(fire_tk, dicts[loc_l].c.detach(), eps_c=dicts[loc_l].eps_c)
        tot_active_used += int(l3_l["active_used_atoms"])
        tot_shared += int(l3_l["shared_3_of_3_atoms"] + l3_l["shared_2_of_3_atoms"])
        tot_opp += int(l3_l["shared_opposite_polarity_c_atoms"])
        per_layer.append({
            "layer_slot": glob_l,
            "block": f"B{wrapper.block_indices[glob_l]+1}",
            "K": dicts[loc_l].K,
            "alive_raw_frac": round(float(alive_raw[loc_l].float().mean().item()), 4),
            "alive_eff_frac": round(float(alive_eff[loc_l].float().mean().item()), 4),
            "active_c_frac": round(float(c_act_t.mean().item()), 4),
            "active_c_1e2_frac": round(float(c_1e2_t.mean().item()), 4),
            "fvu_by_task": {TASKS_3[t]: round(float(fvu_tl[t, loc_l].item()), 6) for t in range(T)},
            "dF_sq_per_tok_by_task": {TASKS_3[t]: round(float(df_sq_tok_tl[t, loc_l].item()), 6) for t in range(T)},
            "max_fvu": round(float(fvu_tl[:, loc_l].max().item()), 6),
            "mean_l0_raw_by_task": {TASKS_3[t]: round(float(l0_raw_mean_tl[t, loc_l].item()), 2) for t in range(T)},
            "mean_l0_eff_by_task": {TASKS_3[t]: round(float(l0_eff_mean_tl[t, loc_l].item()), 2) for t in range(T)},
            "mean_l0_eff_1e2_by_task": {TASKS_3[t]: round(float(l0_eff_1e2_mean_tl[t, loc_l].item()), 2) for t in range(T)},
            "shared_ratio": l3_l["shared_ratio"],
            "conflict_ratio": l3_l["conflict_ratio"],
        })

    c_all = torch.cat([dl.c.detach().abs().float().reshape(-1) for dl in dicts], dim=0)
    c_mag_stats = {
        "p10": round(float(torch.quantile(c_all, 0.10).item()), 6),
        "p50": round(float(torch.quantile(c_all, 0.50).item()), 6),
        "p90": round(float(torch.quantile(c_all, 0.90).item()), 6),
        "p99": round(float(torch.quantile(c_all, 0.99).item()), 6),
        "frac_gt_1e-4": round(float((c_all > 1e-4).float().mean().item()), 4),
        "frac_gt_1e-2": round(float((c_all > 1e-2).float().mean().item()), 4),
        "frac_gt_5e-2": round(float((c_all > 5e-2).float().mean().item()), 4),
    }

    return {
        "max_fvu_all": float(fvu_tl.max().item()),
        "mean_fvu_all": float(fvu_tl.mean().item()),
        "mean_l0_raw_all": float(l0_raw_mean_tl.mean().item()),
        "mean_l0_eff_all": float(l0_eff_mean_tl.mean().item()),
        "mean_l0_eff_1e2_all": float(l0_eff_1e2_mean_tl.mean().item()),
        "mean_active_c_frac": float(sum(act_c_fracs) / max(1, len(act_c_fracs))),
        "c_magnitude_stats": c_mag_stats,
        "shared_ratio": round(float(tot_shared) / float(max(1, tot_active_used)), 4),
        "conflict_ratio": round(float(tot_opp) / float(max(1, tot_active_used)), 4),
        "per_layer": per_layer,
    }


def _sample_balanced_idx(train_by_task: List[torch.Tensor], n_per_task: int, gen: torch.Generator) -> torch.Tensor:
    return torch.cat([t_arr[torch.randperm(int(t_arr.numel()), generator=gen)[:n_per_task]] for t_arr in train_by_task], dim=0)


@torch.no_grad()
def _compute_empirical_stats_and_delta_energy(
    wrapper: FrozenCLIPMLPWrapper,
    base_mlp: Dict[str, torch.Tensor],
    probe: dict,
    experts: Dict[str, object],
    layer_indices: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = len(TASKS_3)
    L_sel = len(layer_indices)
    train_idx, dom = probe["train_idx"], probe["dom"]
    sel = torch.cat([train_idx[dom[train_idx] == t][:16] for t in range(T)], dim=0)

    sum_dc = torch.zeros(L_sel, T, 768, device=device, dtype=torch.float64)
    sum_h = torch.zeros(L_sel, 768, device=device, dtype=torch.float64)
    sum_h2 = torch.zeros(L_sel, 768, device=device, dtype=torch.float64)
    N_nat = int(base_mlp["W1"].shape[1])
    delta_e = torch.zeros(L_sel, T, N_nat, device=device, dtype=torch.float64)
    cnt = 0

    for s0 in range(0, int(sel.numel()), 12):
        hb4_b = probe["hb4"][:, sel[s0 : s0 + 12]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        n_tok = int(hb4_b.shape[1]) * 197
        cnt += n_tok
        for loc_l, glob_l in enumerate(layer_indices):
            sum_dc[loc_l] += traj["dF_native"][glob_l].double().sum(dim=(1, 2))
            sum_h[loc_l] += traj["h_ln2"][glob_l].double().sum(dim=(0, 1, 2))
            sum_h2[loc_l] += (traj["h_ln2"][glob_l].double() ** 2).sum(dim=(0, 1, 2))

            W1_0, b1_0, W2_0, ls2 = base_mlp["W1"][glob_l], base_mlp["b1"][glob_l], base_mlp["W2"][glob_l], base_mlp["ls2"][glob_l]
            w0 = (W2_0.T * ls2.unsqueeze(0)).float()
            w0_sq = (w0 * w0).sum(dim=-1)
            for t in range(T):
                ht = traj["h_ln2"][glob_l][t].reshape(n_tok, 768).float()
                u0 = F.linear(ht, W1_0, b1_0)
                ut = F.linear(ht, W1_0 + experts["dW1"][t, glob_l], b1_0 + experts["db1"][t, glob_l])
                a0 = native_gelu(u0) * (u0 > -3.0).float()
                at = native_gelu(ut) * (ut > -3.0).float()
                wt = ((W2_0 + experts["dW2"][t, glob_l]).T * ls2.unsqueeze(0)).float()
                wt_sq = (wt * wt).sum(dim=-1)
                wt_w0 = (wt * w0).sum(dim=-1)
                e_b = (
                    (at * at).sum(dim=0).double() * wt_sq.double()
                    + (a0 * a0).sum(dim=0).double() * w0_sq.double()
                    - 2.0 * (at * a0).sum(dim=0).double() * wt_w0.double()
                ).clamp_min(0.0)
                delta_e[loc_l, t] += e_b

    h_means = sum_h / float(T * cnt)
    var_l = (sum_h2 / float(T * cnt) - h_means * h_means).clamp_min(1e-8)
    h_rms = torch.sqrt(var_l.mean(dim=-1)).float()
    return (sum_dc / float(cnt)).float(), h_means.float(), h_rms, delta_e.float()


def _precompute_transport_bases(
    blk_params: List[dict],
    net: JointRWLorentzNetwork,
) -> List[Optional[Dict[str, torch.Tensor]]]:
    bases: List[Optional[Dict[str, torch.Tensor]]] = []
    for loc_l in range(len(net.layer_indices) - 1):
        if not net.is_adjacent_transition(loc_l):
            bases.append(None)
            continue
        glob_src = net.layer_indices[loc_l]
        bp = blk_params[glob_src]
        e_dst = net.dicts[loc_l + 1].effective_read_vectors().detach()
        d_src = F.normalize(net.dicts[loc_l].d_raw.detach(), dim=-1, eps=1e-8)
        e_hat_dst = bp["ln2_w"].unsqueeze(0) * e_dst
        e_hat_dst = e_hat_dst - e_hat_dst.mean(dim=-1, keepdim=True)
        d1_sub = bp["ln1_w"].unsqueeze(0) * d_src
        d1_sub = d1_sub - d1_sub.mean(dim=-1, keepdim=True)
        d_attn_h = torch.einsum("kf,hof->hko", d1_sub, bp["ov_h"]) * bp["ls1_w"].view(1, 1, -1)
        bases.append({
            "e_hat_dst": e_hat_dst.to(torch.bfloat16).contiguous(),
            "d_src": d_src.to(torch.bfloat16).contiguous(),
            "d_attn_h": d_attn_h.to(torch.bfloat16).contiguous(),
        })
    return bases


def _cosine_warmup_lr(step: int, total_steps: int, lr_start: float, lr_end: float, lr_wu: int = 50) -> float:
    wu = min(lr_wu, max(3, total_steps // 10))
    if step <= wu:
        return lr_start * (float(step) / float(wu))
    prog = (step - wu) / float(max(1, total_steps - wu))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _compute_frozen_dfunc_for_sample(
    dicts_ref: nn.ModuleList,
    sel_by_l: List[torch.Tensor],
    fp_split: dict,
    device: torch.device,
    img_chunk: int = 48,
) -> torch.Tensor:
    a_parts, d_parts = [], []
    for l, sel_l in enumerate(sel_by_l):
        a_l, d_l = collect_activations_streaming(fp_split["h_ln2_layers"][l], dicts_ref[l], sel_l, device, img_chunk=img_chunk)
        a_parts.append(a_l)
        d_parts.append(d_l)
    d_func_ref, _, _ = compute_proj_angular_dist(torch.cat(a_parts, dim=0), torch.cat(d_parts, dim=0))
    return d_func_ref


@torch.no_grad()
def _calibrate_kappa_once(
    net: JointRWLorentzNetwork,
    dicts_anchor: nn.ModuleList,
    valid_by_l: List[torch.Tensor],
    fp_split: dict,
    device: torch.device,
    seed: int = 42,
) -> float:
    net.proj.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_per_l = max(32, 192 // max(1, len(net.dicts)))
    sel_by_l, z_parts = [], []
    for l in range(len(net.dicts)):
        v_idx = valid_by_l[l]
        n_pick = min(n_per_l, int(v_idx.numel()))
        perm = torch.randperm(int(v_idx.numel()), generator=gen, device="cpu")[:n_pick]
        sel_l = v_idx[perm.to(v_idx.device)]
        sel_by_l.append(sel_l)
        zl, _, _ = net.encode_layer(l, atom_idx=sel_l)
        z_parts.append(zl)
    z_b = torch.cat(z_parts, dim=0)
    d_func_ref = _compute_frozen_dfunc_for_sample(dicts_anchor, sel_by_l, fp_split, device, img_chunk=48)
    d_H = torch.sqrt(pairwise_multihead_lorentz_dist_sq(z_b, z_b).clamp_min(0.0) + 1e-6)
    off = ~torch.eye(z_b.shape[0], dtype=torch.bool, device=device)
    kappa = float((d_func_ref[off].median() / d_H[off].median().clamp_min(1e-4)).item())
    net.proj.kappa_G.fill_(kappa)
    return kappa


def _calibrate_lambda_l0_step0(
    net: JointRWLorentzNetwork,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    train_by_task: List[torch.Tensor],
    n_micro_per_t: int,
    layer_indices: Sequence[int],
    target_l0_grad_ratio: float,
    gen: torch.Generator,
    device: torch.device,
) -> Dict[str, float]:
    T = len(TASKS_3)
    L_sel = len(layer_indices)
    b_idx = _sample_balanced_idx(train_by_task, n_micro_per_t, gen)
    traj = run_expert_trajectories(wrapper, probe["hb4"][:, b_idx].to(device), experts, return_counterfactual=False)
    n_tok = int(b_idx.numel()) * 197

    l_rec_terms, l_raw_terms, l_eff_terms = [], [], []
    for loc_l, glob_l in enumerate(layer_indices):
        h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768)
        dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768)
        out = net.dicts[loc_l](h_l)
        err = dF_l - out["dF_hat"]
        l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
        l_rec_terms.append(l_rec)
        l_raw_terms.append(out["l0_raw"].sum(dim=-1).mean())
        l_eff_terms.append(out["l0_eff"].sum(dim=-1).mean())

    l_rec_m = sum(l_rec_terms) / float(L_sel)
    l_raw_m = sum(l_raw_terms) / float(L_sel)
    l_eff_m = sum(l_eff_terms) / float(L_sel)

    th_params = [dl.theta for dl in net.dicts]
    rw_all = [p for dl in net.dicts for p in (dl.c, dl.beta_dec, dl.e_raw, dl.log_g, dl.b_enc, dl.d_raw, dl.theta)]
    g_rec_th = torch.autograd.grad(l_rec_m, th_params, retain_graph=True, allow_unused=True)
    g_rec_all = torch.autograd.grad(l_rec_m, rw_all, retain_graph=True, allow_unused=True)
    g_raw_th = torch.autograd.grad(l_raw_m, th_params, retain_graph=True, allow_unused=True)
    g_eff_th = torch.autograd.grad(l_eff_m, th_params, retain_graph=False, allow_unused=True)

    def _gn(grads) -> float:
        return math.sqrt(sum(float((g.detach().double() ** 2).sum().item()) for g in grads if g is not None))

    norm_rec_th = _gn(g_rec_th)
    norm_rec_all = _gn(g_rec_all)
    norm_raw_th = _gn(g_raw_th)
    norm_eff_th = _gn(g_eff_th)

    lam_raw = target_l0_grad_ratio * (norm_rec_th / max(norm_eff_th, 1e-12)) if norm_eff_th > 1e-12 else 1e-6
    lam_cap_term = 0.02 / max(float(l_eff_m.item()), 1.0)
    lam_l0 = float(min(max(lam_raw, 1e-8), min(1e-3, lam_cap_term)))

    return {
        "l_rec_step0": round(float(l_rec_m.item()), 6),
        "l0_raw_step0": round(float(l_raw_m.item()), 2),
        "l0_eff_step0": round(float(l_eff_m.item()), 2),
        "grad_norm_l_rec_all_rw": round(norm_rec_all, 6),
        "grad_norm_l_rec_theta": round(norm_rec_th, 6),
        "grad_norm_l0_raw_theta": round(norm_raw_th, 6),
        "grad_norm_l0_eff_theta": round(norm_eff_th, 6),
        "target_l0_grad_ratio": float(target_l0_grad_ratio),
        "calibrated_lambda_l0": float(lam_l0),
        "calibrated_loss_term_l0": round(float(lam_l0 * float(l_eff_m.item())), 6),
    }


@torch.no_grad()
def _apply_proximal_c_(
    dicts: nn.ModuleList,
    cur_lr_c: float,
    ramp_sp: float,
    lam_l1: float,
    lam_group: float,
) -> None:
    """Exact proximal entrywise L1 + group-L21 soft-thresholding on signed usage c."""
    t_l1 = float(cur_lr_c) * float(ramp_sp) * float(lam_l1)
    t_grp = float(cur_lr_c) * float(ramp_sp) * float(lam_group)
    for dl in dicts:
        if t_l1 > 0.0:
            c_abs = dl.c.data.abs()
            dl.c.data.copy_(torch.sign(dl.c.data) * (c_abs - t_l1).clamp_min(0.0))
        if t_grp > 0.0:
            gn = dl.c.data.norm(dim=0, keepdim=True).clamp_min(1e-12)
            dl.c.data.mul_((1.0 - t_grp / gn).clamp_min(0.0))


@torch.no_grad()
def _project_adamw_unit_sphere_momentum_(opt_vec: torch.optim.Optimizer, dicts: nn.ModuleList) -> None:
    """Keep AdamW first-moment state on e_raw / d_raw tangent to the normalized unit sphere."""
    for dl in dicts:
        for p in (dl.e_raw, dl.d_raw):
            st = opt_vec.state.get(p, None)
            if st is not None and "exp_avg" in st:
                u = F.normalize(p.data, dim=-1, eps=1e-8)
                m1 = st["exp_avg"]
                m1.sub_((m1 * u).sum(dim=-1, keepdim=True) * u)


@torch.no_grad()
def _rw_movement_stats(dicts_live: nn.ModuleList, dicts_init: nn.ModuleList) -> Dict[str, object]:
    e_all, d_all = [], []
    b_num, b_den = 0.0, 0.0
    for dl_l, dl_i in zip(dicts_live, dicts_init):
        ea = F.normalize(dl_l.e_raw.float(), dim=-1)
        eb = F.normalize(dl_i.e_raw.float(), dim=-1)
        da_w = F.normalize(dl_l.d_raw.float(), dim=-1)
        db_w = F.normalize(dl_i.d_raw.float(), dim=-1)
        e_all.append(torch.acos((ea * eb).sum(dim=-1).clamp(-1.0, 1.0)) * (180.0 / math.pi))
        d_all.append(torch.acos((da_w * db_w).sum(dim=-1).clamp(-1.0, 1.0)) * (180.0 / math.pi))
        diff_b = dl_l.beta_dec.float() - dl_i.beta_dec.float()
        b_num += float((diff_b * diff_b).sum().item())
        b_den += float((dl_i.beta_dec.float() ** 2).sum().item())
    e_cat = torch.cat(e_all, dim=0)
    d_cat = torch.cat(d_all, dim=0)
    return {
        "mean_e_angle_deg": round(float(e_cat.mean().item()), 4),
        "p50_e_angle_deg": round(float(torch.quantile(e_cat, 0.50).item()), 4),
        "p90_e_angle_deg": round(float(torch.quantile(e_cat, 0.90).item()), 4),
        "p99_e_angle_deg": round(float(torch.quantile(e_cat, 0.99).item()), 4),
        "mean_d_angle_deg": round(float(d_cat.mean().item()), 4),
        "p50_d_angle_deg": round(float(torch.quantile(d_cat, 0.50).item()), 4),
        "p90_d_angle_deg": round(float(torch.quantile(d_cat, 0.90).item()), 4),
        "p99_d_angle_deg": round(float(torch.quantile(d_cat, 0.99).item()), 4),
        "beta_dec_rel_drift": round(math.sqrt(b_num / max(b_den, 1e-12)), 6),
    }


@torch.no_grad()
def _build_train_fp_neighbor_index(
    net: JointRWLorentzNetwork,
    dicts_ref: nn.ModuleList,
    valid_by_l: List[torch.Tensor],
    train_fp_gpu: dict,
    device: torch.device,
    k_pos: int = 16,
    k_mid: int = 16,
    k_hard: int = 16,
    k_rand: int = 16,
    img_chunk: int = 16,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Build periodic functional neighbor + hard-negative index strictly on train_fp (zero val_a/val_b leakage).
    Stores only compact indices and d_func values (< 15 MB) so full [N_tot, N_tot] Gram matrix is freed immediately.
    """
    t0_idx = time.time()
    was_training = net.proj.training
    net.proj.eval()

    L_sel = len(dicts_ref)
    flat_l_parts, flat_k_parts, d_parts, z_parts = [], [], [], []
    for loc_l in range(L_sel):
        v_idx = valid_by_l[loc_l].to(device)
        flat_l_parts.append(torch.full((int(v_idx.numel()),), loc_l, dtype=torch.long, device=device))
        flat_k_parts.append(v_idx)
        d_parts.append(F.normalize(dicts_ref[loc_l].d_raw[v_idx].float(), dim=-1, eps=1e-8))
        zl, _, _ = net.encode_layer(loc_l, atom_idx=v_idx)
        z_parts.append(zl.detach())

    flat_layer = torch.cat(flat_l_parts, dim=0)
    flat_atom = torch.cat(flat_k_parts, dim=0)
    D_all = torch.cat(d_parts, dim=0)
    z_all = torch.cat(z_parts, dim=0)
    N_tot = int(flat_layer.numel())

    h0 = train_fp_gpu["h_ln2_layers"][0]
    T_p, N_imgs, S_tok = int(h0.shape[0]), int(h0.shape[1]), int(h0.shape[2])
    tot_cols = max(1, T_p * N_imgs * S_tok)
    col_scale = 1.0 / math.sqrt(float(tot_cols))

    # Two-pass strip-tiled construction keeps peak extra VRAM < 7 GB even at L_sel=8 (N_tot=73,728)
    sq_a = torch.zeros(N_tot, device=device, dtype=torch.float32)
    for n0 in range(0, N_imgs, img_chunk):
        n1 = min(N_imgs, n0 + img_chunk)
        a_chunks = []
        for loc_l in range(L_sel):
            v_idx = valid_by_l[loc_l].to(device)
            ac, _ = dicts_ref[loc_l].encode_activations_for_fp(train_fp_gpu["h_ln2_layers"][loc_l][:, n0:n1], v_idx)
            a_chunks.append(ac)
        a_blk = torch.cat(a_chunks, dim=0).float() * col_scale
        sq_a.add_((a_blk * a_blk).sum(dim=-1))
        del a_chunks, a_blk
    norm_a = torch.sqrt(sq_a.clamp_min(1e-12))

    pos_same_idx = torch.empty((N_tot, k_pos), dtype=torch.long, device=device)
    pos_same_d = torch.empty((N_tot, k_pos), dtype=torch.float32, device=device)
    pos_cross_idx = torch.empty((N_tot, k_pos), dtype=torch.long, device=device)
    pos_cross_d = torch.empty((N_tot, k_pos), dtype=torch.float32, device=device)
    mid_idx = torch.empty((N_tot, k_mid), dtype=torch.long, device=device)
    mid_d = torch.empty((N_tot, k_mid), dtype=torch.float32, device=device)
    far_idx = torch.empty((N_tot, k_hard + k_rand), dtype=torch.long, device=device)
    far_d = torch.empty((N_tot, k_hard + k_rand), dtype=torch.float32, device=device)

    max_mid_r = min(N_tot - 2, 2048)
    min_mid_r = min(max_mid_r, 32)
    mid_ranks = torch.round(torch.linspace(0.0, 1.0, k_mid, device=device).pow(2.0) * float(max(0, max_mid_r - min_mid_r)) + float(min_mid_r)).long()
    mid_ranks = mid_ranks.clamp(max=max(0, N_tot - 2))

    gen_r = torch.Generator(device="cpu").manual_seed(seed + 404)
    row_blk = 1024
    strip_size = 4096   # exact multiple of 1024 -> preserves RNG draw sequence, < 1.2 GB strip
    col_chunk = 18432
    col_arange = torch.arange(N_tot, device=device)[None, :]

    for s0 in range(0, N_tot, strip_size):
        s1 = min(N_tot, s0 + strip_size)
        B_s = s1 - s0
        G_strip = torch.zeros(B_s, N_tot, device=device, dtype=torch.float32)
        for n0 in range(0, N_imgs, img_chunk):
            n1 = min(N_imgs, n0 + img_chunk)
            a_chunks = []
            for loc_l in range(L_sel):
                v_idx = valid_by_l[loc_l].to(device)
                ac, _ = dicts_ref[loc_l].encode_activations_for_fp(train_fp_gpu["h_ln2_layers"][loc_l][:, n0:n1], v_idx)
                a_chunks.append(ac)
            a_bf = (torch.cat(a_chunks, dim=0).float() * col_scale).to(torch.bfloat16)
            for c0 in range(0, N_tot, col_chunk):
                c1 = min(N_tot, c0 + col_chunk)
                G_strip[:, c0:c1].add_((a_bf[s0:s1] @ a_bf[c0:c1].T).float())
            del a_chunks, a_bf
        G_strip.div_(norm_a[s0:s1, None] * norm_a[None, :]).clamp_(-1.0, 1.0).abs_()

        for r0 in range(s0, s1, row_blk):
            r1 = min(s1, r0 + row_blk)
            B_r = r1 - r0
            dot_d_blk = (D_all[r0:r1] @ D_all.T).clamp(-1.0, 1.0).abs_()
            g_sub = (G_strip[r0 - s0:r1 - s0] * dot_d_blk).clamp(0.0, 1.0 - 1e-7)
            d_blk = (2.0 / math.pi) * torch.acos(g_sub)
            self_mask = col_arange == torch.arange(r0, r1, device=device)[:, None]
            d_blk.masked_fill_(self_mask, 0.0)
            del dot_d_blk, g_sub

            l_row = flat_layer[r0:r1, None]
            same_layer_mask = (flat_layer[None, :] == l_row) & (~self_mask)

            # 1) Same-layer closest functional neighbors
            d_same = d_blk.masked_fill(~same_layer_mask, 1e9)
            sd_val, sd_i = torch.topk(d_same, k=min(k_pos, N_tot - 1), largest=False, dim=1)
            pos_same_idx[r0:r1] = sd_i
            pos_same_d[r0:r1] = sd_val

            # 2) Cross-layer closest functional neighbors (fallback to next same-layer ranks if L_sel == 1)
            if L_sel > 1:
                cross_layer_mask = flat_layer[None, :] != l_row
                d_cross = d_blk.masked_fill(~cross_layer_mask, 1e9)
                cd_val, cd_i = torch.topk(d_cross, k=k_pos, largest=False, dim=1)
            else:
                cd_val, cd_i = torch.topk(d_same, k=min(2 * k_pos, N_tot - 1), largest=False, dim=1)
                cd_val, cd_i = cd_val[:, -k_pos:], cd_i[:, -k_pos:]
            pos_cross_idx[r0:r1] = cd_i
            pos_cross_d[r0:r1] = cd_val

            # 3) Mid-band stratified ranks spanning [32 .. 2048] across all layers
            d_nonself = d_blk.masked_fill(self_mask, 1e9)
            s_vals, s_inds = torch.sort(d_nonself, dim=1)
            mid_idx[r0:r1] = s_inds[:, mid_ranks]
            mid_d[r0:r1] = s_vals[:, mid_ranks]

            # 4) Hard geometric negatives + random background negatives
            k_excl = min(64, max(1, N_tot - k_hard - k_rand - 2))
            excl_thr = torch.kthvalue(d_nonself, k=k_excl, dim=1, keepdim=True).values
            far_cand_mask = (d_blk >= torch.maximum(excl_thr, torch.full_like(excl_thr, 0.80))) & (~self_mask)
            low_row = far_cand_mask.sum(dim=1) < (k_hard + k_rand)
            if low_row.any():
                far_cand_mask[low_row] = (d_blk[low_row] > excl_thr[low_row]) & (~self_mask[low_row])

            d_H_sq_blk = pairwise_multihead_lorentz_dist_sq(z_all[r0:r1], z_all)
            hard_scores = d_H_sq_blk.masked_fill(~far_cand_mask, 1e9)
            hard_i = torch.topk(hard_scores, k=k_hard, largest=False, dim=1).indices
            hard_d_v = torch.gather(d_blk, 1, hard_i)

            rand_noise = torch.rand((B_r, N_tot), generator=gen_r, dtype=torch.float32).to(device)
            rand_i = torch.topk(rand_noise.masked_fill(~far_cand_mask, -1.0), k=k_rand, largest=True, dim=1).indices
            rand_d_v = torch.gather(d_blk, 1, rand_i)

            far_idx[r0:r1] = torch.cat([hard_i, rand_i], dim=1)
            far_d[r0:r1] = torch.cat([hard_d_v, rand_d_v], dim=1)
            del d_blk, d_same, d_nonself, s_vals, s_inds, d_H_sq_blk, rand_noise
            if L_sel > 1:
                del d_cross
        del G_strip
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del sq_a, norm_a, z_all, D_all
    if was_training:
        net.proj.train()

    layer_offsets = torch.zeros(L_sel, dtype=torch.long, device=device)
    layer_counts = torch.zeros(L_sel, dtype=torch.long, device=device)
    for loc_l in range(L_sel):
        m_l = flat_layer == loc_l
        layer_counts[loc_l] = int(m_l.sum().item())
        if loc_l > 0:
            layer_offsets[loc_l] = layer_offsets[loc_l - 1] + layer_counts[loc_l - 1]

    print(
        f"[NeighborIndex train_fp N={N_tot}] built in {time.time()-t0_idx:.2f}s | "
        f"median d_func: same={float(pos_same_d.median()):.3f}(rho={math.cos(0.5*math.pi*float(pos_same_d.median())):.3f}), "
        f"cross={float(pos_cross_d.median()):.3f}(rho={math.cos(0.5*math.pi*float(pos_cross_d.median())):.3f}), "
        f"mid={float(mid_d.median()):.3f}(rho={math.cos(0.5*math.pi*float(mid_d.median())):.3f}), "
        f"far={float(far_d.median()):.3f}(rho={math.cos(0.5*math.pi*float(far_d.median())):.3f})",
        flush=True,
    )
    return {
        "N_tot": N_tot,
        "L_sel": L_sel,
        "flat_layer": flat_layer,
        "flat_atom": flat_atom,
        "layer_offsets": layer_offsets,
        "layer_counts": layer_counts,
        "pos_same_idx": pos_same_idx,
        "pos_same_d": pos_same_d,
        "pos_cross_idx": pos_cross_idx,
        "pos_cross_d": pos_cross_d,
        "mid_idx": mid_idx,
        "mid_d": mid_d,
        "far_idx": far_idx,
        "far_d": far_d,
        "k_pos": k_pos,
        "k_mid": k_mid,
        "k_hard": k_hard,
        "k_rand": k_rand,
    }


def _snap_vec_and_proj_grads(
    dicts: nn.ModuleList,
    proj: nn.Module,
) -> Tuple[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]], List[Optional[torch.Tensor]], List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]]:
    """Snapshot current gradients (only called on periodic monitor steps)."""
    rw_snaps = []
    for dl in dicts:
        rw_snaps.append(tuple(p.grad.detach().clone() if p.grad is not None else None for p in (dl.e_raw, dl.d_raw, dl.log_g, dl.b_enc, dl.theta)))
    proj_snaps = [p.grad.detach().clone() if p.grad is not None else None for p in proj.parameters()]
    c_snaps = [(dl.c.grad.detach().clone() if dl.c.grad is not None else None, dl.beta_dec.grad.detach().clone() if dl.beta_dec.grad is not None else None) for dl in dicts]
    return rw_snaps, proj_snaps, c_snaps


def _grad_diff_norms(
    dicts: nn.ModuleList,
    proj: nn.Module,
    prev_snap,
) -> Tuple[float, float, float]:
    """Compute tangent-projected L2 grad norm delta on rw_vec and proj, plus c/beta_dec leak check."""
    prev_rw, prev_proj, prev_c = prev_snap
    rw_sq = 0.0
    for dl, pr in zip(dicts, prev_rw):
        for p, g0, is_sph in zip((dl.e_raw, dl.d_raw, dl.log_g, dl.b_enc, dl.theta), pr, (True, True, False, False, False)):
            if p.grad is None:
                continue
            dg = p.grad.detach().float() if g0 is None else (p.grad.detach().float() - g0.float())
            if is_sph:
                u = F.normalize(p.data.float(), dim=-1, eps=1e-8)
                dg = dg - (dg * u).sum(dim=-1, keepdim=True) * u
            rw_sq += float((dg * dg).sum().item())
    proj_sq = 0.0
    for p, g0 in zip(proj.parameters(), prev_proj):
        if p.grad is None:
            continue
        dg = p.grad.detach().float() if g0 is None else (p.grad.detach().float() - g0.float())
        proj_sq += float((dg * dg).sum().item())
    leak_max = 0.0
    for dl, (gc0, gb0) in zip(dicts, prev_c):
        for p, g0 in ((dl.c, gc0), (dl.beta_dec, gb0)):
            if p.grad is not None:
                dg = p.grad.detach() if g0 is None else (p.grad.detach() - g0)
                leak_max = max(leak_max, float(dg.abs().max().item()))
    return math.sqrt(rw_sq), math.sqrt(proj_sq), leak_max


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit_test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--bench_layers", type=str, default="")
    parser.add_argument("--layers", type=str, default="5,6")
    parser.add_argument("--init_k", type=int, default=9216)
    parser.add_argument("--total_steps", type=int, default=1200)
    parser.add_argument("--bench_steps", type=int, default=600)
    parser.add_argument("--fp_per_task", type=int, default=64)
    parser.add_argument("--fvu_target", type=float, default=0.01)
    parser.add_argument("--b_micro", type=int, default=18)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--b_flow", type=int, default=12)
    parser.add_argument("--accum_flow", type=int, default=1)
    parser.add_argument("--target_l0_grad_ratio", type=float, default=0.20)
    parser.add_argument("--lambda_c_l1", type=float, default=5e-4)
    parser.add_argument("--lambda_group", type=float, default=5e-4)
    parser.add_argument("--lambda_org", type=float, default=0.20)
    parser.add_argument("--lambda_rank", type=float, default=1.0)
    parser.add_argument("--lambda_stress", type=float, default=0.5)
    parser.add_argument("--lambda_flow", type=float, default=0.15)
    parser.add_argument("--lr_ed", type=float, default=1e-4)
    parser.add_argument("--lr_gb", type=float, default=1.5e-4)
    parser.add_argument("--lr_c", type=float, default=1.5e-2)
    parser.add_argument("--lr_beta", type=float, default=1e-3)
    parser.add_argument("--lr_th", type=float, default=2e-2)
    parser.add_argument("--rw_opt", type=str, default="decoupled", choices=["decoupled", "adamw", "sgd"])
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--flow_trans_per_step", type=int, default=0)
    parser.add_argument("--no_hard_gate", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v60/results")
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_mandatory_unit_tests(device)
    if args.unit_test:
        return

    is_bench = bool(args.bench_layers.strip())
    layer_str = args.bench_layers if is_bench else args.layers
    layer_indices = [int(x.strip()) for x in layer_str.split(",") if x.strip()]
    L_sel = len(layer_indices)
    assert L_sel >= 1 and all(0 <= x < len(DEFAULT_BLOCKS) for x in layer_indices)

    os.makedirs(args.out_dir, exist_ok=True)
    enc, _heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, DEFAULT_BLOCKS).to(device).eval()
    experts = load_phase0_experts(device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device)
    blk_params = extract_frozen_block_linear_params(wrapper)
    base_mlp = wrapper.get_base_mlp_params(device=device)

    dc_means, h_means, h_rms, delta_e = _compute_empirical_stats_and_delta_energy(
        wrapper, base_mlp, probe, experts, layer_indices, device
    )
    print(f"[Mode] layers={[f'B{DEFAULT_BLOCKS[x]+1}' for x in layer_indices]} init_k={args.init_k} rw_opt={args.rw_opt} bench={is_bench}", flush=True)
    print(f"[Empirical Stats] h_rms = {[round(float(x.item()), 4) for x in h_rms]}", flush=True)

    net = JointRWLorentzNetwork(layer_indices=layer_indices, K=args.init_k, n_tasks=len(TASKS_3)).to(device)
    for loc_l, glob_l in enumerate(layer_indices):
        net.dicts[loc_l].init_from_native_experts(
            base_mlp["W1"][glob_l], base_mlp["b1"][glob_l],
            experts["dW1"][:, glob_l], experts["db1"][:, glob_l],
            base_mlp["W2"][glob_l], experts["dW2"][:, glob_l],
            base_mlp["ls2"][glob_l],
            experts["db2"][:, glob_l] * base_mlp["ls2"][glob_l].unsqueeze(0),
            h_means[loc_l], h_rms=h_rms[loc_l],
            delta_energy_tk=delta_e[loc_l],
            init_k=args.init_k,
        )
    init_dicts_snap = copy.deepcopy(net.dicts).eval()
    for p_i in init_dicts_snap.parameters():
        p_i.requires_grad_(False)

    T = len(TASKS_3)
    train_idx, dom = probe["train_idx"], probe["dom"]
    train_by_task = [train_idx[dom[train_idx] == t] for t in range(T)]
    n_micro_per_t = args.b_micro // T
    assert args.b_micro == n_micro_per_t * T
    n_flow_per_t = args.b_flow // T
    assert args.b_flow == n_flow_per_t * T
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def _print_fvu_table(tag_str: str, val_res: dict):
        print(
            f"[{tag_str}] max_FVU_tl={val_res['max_fvu_all']:.6f} mean_fvu={val_res['mean_fvu_all']:.6f} "
            f"L0_raw={val_res['mean_l0_raw_all']:.1f} L0_eff={val_res['mean_l0_eff_all']:.1f} "
            f"shared={val_res['shared_ratio']:.3f} conflict={val_res['conflict_ratio']:.3f}",
            flush=True,
        )
        for row in val_res["per_layer"]:
            print(
                f"  {row['block']} K={row['K']} alive_raw={row['alive_raw_frac']:.3f} alive_eff={row['alive_eff_frac']:.3f} "
                f"c_act={row['active_c_frac']:.3f} max={row['max_fvu']:.5f} FVU={row['fvu_by_task']} "
                f"L0_raw={row['mean_l0_raw_by_task']} L0_eff={row['mean_l0_eff_by_task']}",
                flush=True,
            )

    s0_val = evaluate_dict_heldout(net.dicts, wrapper, probe, experts, device, layer_indices=layer_indices)
    _print_fvu_table("Step-0 Init Heldout", s0_val)

    l0_cal = _calibrate_lambda_l0_step0(
        net, wrapper, probe, experts, train_by_task, n_micro_per_t, layer_indices,
        args.target_l0_grad_ratio, gen, device,
    )
    lam_l0 = float(l0_cal["calibrated_lambda_l0"])
    print(f"[Step-0 L0 Grad Calibration] {json.dumps(l0_cal)}", flush=True)

    # 4-Group Decoupled Parameter Isolation:
    #   opt_rw_vec: AdamW for RW directions (e_raw, d_raw) and read scalars (log_g, b_enc)
    #   opt_rw_c:   SGD + momentum for signed usage c, isolated beta_dec, and threshold theta + exact proximal L1/L21 on c
    #   opt_geom:   AdamW for MultiHeadLorentzProjector + Flow scalar controls
    rw_c_only_params = [dl.c for dl in net.dicts]
    rw_beta_params = [dl.beta_dec for dl in net.dicts]
    rw_ed_params = [p for dl in net.dicts for p in (dl.e_raw, dl.d_raw)]
    rw_gb_params = [p for dl in net.dicts for p in (dl.log_g, dl.b_enc)]
    rw_vec_params = rw_ed_params + rw_gb_params
    rw_th_params = [dl.theta for dl in net.dicts]
    rw_coeff_params = rw_c_only_params + rw_beta_params + rw_th_params
    proj_params = list(net.proj.parameters())
    flow_scal_params = [net.flow.log_tau, net.flow.head_logits, net.flow.s_null] + list(net.flow.eta_raw)

    lr_ed, lr_gb = float(args.lr_ed), float(args.lr_gb)
    lr_c, lr_beta, lr_th = float(args.lr_c), float(args.lr_beta), float(args.lr_th)

    def _make_optimizers():
        opt_rw_vec = torch.optim.AdamW([
            {"params": rw_ed_params, "lr": lr_ed},
            {"params": rw_gb_params, "lr": lr_gb},
        ], eps=1e-4, weight_decay=0.0)
        opt_rw_c = torch.optim.SGD([
            {"params": rw_c_only_params, "lr": lr_c},
            {"params": rw_beta_params, "lr": lr_beta},
            {"params": rw_th_params, "lr": lr_th},
        ], momentum=0.9, weight_decay=0.0)
        opt_geom = torch.optim.AdamW([
            {"params": proj_params, "lr": 5e-4, "weight_decay": 1e-4},
            {"params": flow_scal_params, "lr": 5e-3, "weight_decay": 0.0},
        ])
        return opt_rw_vec, opt_rw_c, opt_geom

    # -------------------------------------------------------------------------
    # Independent --bench_layers Mode (ALWAYS saves report and returns RC=0)
    # -------------------------------------------------------------------------
    if is_bench:
        b_steps = 30 if args.smoke else args.bench_steps
        opt_rw_vec, opt_rw_c, opt_geom = _make_optimizers()
        ramp_b = min(150, max(1, b_steps // 2))
        t_b = time.time()
        for step in range(1, b_steps + 1):
            cur_lr_ed = _cosine_warmup_lr(step, b_steps, lr_ed, lr_ed * 0.1, lr_wu=30)
            cur_lr_gb = _cosine_warmup_lr(step, b_steps, lr_gb, lr_gb * 0.1, lr_wu=30)
            cur_lr_c = _cosine_warmup_lr(step, b_steps, lr_c, lr_c * 0.1, lr_wu=30)
            cur_lr_beta = _cosine_warmup_lr(step, b_steps, lr_beta, lr_beta * 0.1, lr_wu=30)
            cur_lr_th = _cosine_warmup_lr(step, b_steps, lr_th, lr_th * 0.1, lr_wu=30)
            opt_rw_vec.param_groups[0]["lr"] = cur_lr_ed
            opt_rw_vec.param_groups[1]["lr"] = cur_lr_gb
            opt_rw_c.param_groups[0]["lr"] = cur_lr_c
            opt_rw_c.param_groups[1]["lr"] = cur_lr_beta
            opt_rw_c.param_groups[2]["lr"] = cur_lr_th
            ramp = min(1.0, float(step) / float(ramp_b))
            opt_rw_vec.zero_grad(set_to_none=True)
            opt_rw_c.zero_grad(set_to_none=True)
            opt_geom.zero_grad(set_to_none=True)
            fvu_b, l0r_b, l0e_b = 0.0, 0.0, 0.0
            for _ac in range(args.accum):
                b_idx = _sample_balanced_idx(train_by_task, n_micro_per_t, gen)
                traj = run_expert_trajectories(wrapper, probe["hb4"][:, b_idx].to(device), experts, return_counterfactual=False)
                n_tok = int(b_idx.numel()) * 197
                for loc_l, glob_l in enumerate(layer_indices):
                    h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768)
                    dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768)
                    out = net.dicts[loc_l](h_l)
                    err = dF_l - out["dF_hat"]
                    l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
                    l_l0 = out["l0_eff"].sum(dim=-1).mean()
                    loss_l = (l_rec + ramp * (lam_l0 * l_l0)) / float(args.accum)
                    loss_l.backward()
                    fvu_b += float(l_rec.item()) / float(args.accum * L_sel)
                    l0r_b += float(out["l0_raw"].sum(dim=-1).mean().item()) / float(args.accum * L_sel)
                    l0e_b += float(l_l0.item()) / float(args.accum * L_sel)
            for dl in net.dicts:
                dl.project_orthogonal_grads_()
            nn.utils.clip_grad_norm_(rw_vec_params, 1.0)
            nn.utils.clip_grad_norm_(rw_coeff_params, 1.0)
            opt_rw_vec.step()
            opt_rw_c.step()
            _apply_proximal_c_(net.dicts, cur_lr_c, ramp, args.lambda_c_l1, args.lambda_group)
            for dl in net.dicts:
                dl.project_unit_norms_and_clamp_()
            _project_adamw_unit_sphere_momentum_(opt_rw_vec, net.dicts)
            if step % 100 == 0 or step == b_steps or step == 1:
                print(f"[Bench] step={step}/{b_steps} fvu_b={fvu_b:.5f} L0_raw={l0r_b:.1f} L0_eff={l0e_b:.1f} elapsed={time.time()-t_b:.1f}s", flush=True)
        b_val = evaluate_dict_heldout(net.dicts, wrapper, probe, experts, device, layer_indices=layer_indices)
        _print_fvu_table("Bench Final Heldout", b_val)
        bench_path = os.path.join(args.out_dir, "bench_stage1_report.json")
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump({
                "bench_layers": layer_indices,
                "init_k": args.init_k,
                "rw_opt": args.rw_opt,
                "l0_calibration": l0_cal,
                "step0_val": s0_val,
                "final_val": b_val,
                "gate1_passed": bool(b_val["max_fvu_all"] <= args.fvu_target),
                "elapsed_sec": round(time.time() - t0, 2),
            }, f, indent=2)
        print(f"[Bench Complete] gate1_passed={b_val['max_fvu_all'] <= args.fvu_target} Saved {bench_path} (RC=0)", flush=True)
        return

    # -------------------------------------------------------------------------
    # Single-Loop 3-Phase Coupled Joint RW–Lorentz–Flow Training
    # -------------------------------------------------------------------------
    fp_splits = build_disjoint_fp_splits(wrapper, probe, experts, device, n_per_task=args.fp_per_task, seed=args.seed, layer_indices=layer_indices)
    train_fp = fp_splits["train_fp"]
    train_fp_gpu = {
        "h_ln2_layers": train_fp["h_ln2_layers"].to(device, non_blocking=True),
        "n_images": train_fp["n_images"],
        "n_contexts": train_fp["n_contexts"],
    }
    print(f"[Probe Pools] train_fp={train_fp['n_images']} imgs ({train_fp['n_contexts']} ctx, GPU BF16={train_fp_gpu['h_ln2_layers'].numel()*2/1e6:.1f} MB), val_a={fp_splits['val_a_fp']['n_images']}, val_b={fp_splits['val_b_fp']['n_images']}", flush=True)

    total_steps = 60 if args.smoke else args.total_steps
    p1_end = max(2, int(round(0.30 * total_steps)))       # 0..30%: anchor RW reconstruction & sparsity + begin L_org after 15%
    org_start = max(1, int(round(0.15 * total_steps)))
    p2_end = max(p1_end + 2, int(round(0.50 * total_steps)))  # 30..50%: ramp lambda_flow -> target
    anchor_freeze_step = max(p2_end + 1, int(round(0.70 * total_steps)))
    l0_ramp_end = max(2, int(round(0.20 * total_steps)))

    opt_rw_vec, opt_rw_c, opt_geom = _make_optimizers()
    has_adj_flow = any(net.is_adjacent_transition(loc_l) for loc_l in range(L_sel - 1))
    dicts_anchor = None
    valid_by_l = None
    neighbor_idx = None
    kappa_val = None
    rec_weights = [1.0 for _ in range(L_sel)]
    tan_peak_max = 0.0
    tan_grad_peak_max = 0.0
    p1_val = None
    monitor_history: List[dict] = []
    grad_telemetry_history: List[dict] = []

    pair_near_list, pair_far_list, pair_margin_list = [], [], []
    for ni in range(4):
        for fj in range(4, 10):
            pair_near_list.append(ni)
            pair_far_list.append(fj)
            pair_margin_list.append(0.15 if fj >= 6 else 0.05)
    for ni in range(4, 6):
        for fj in range(6, 10):
            pair_near_list.append(ni)
            pair_far_list.append(fj)
            pair_margin_list.append(0.05)
    rk_idx_near = torch.tensor(pair_near_list, dtype=torch.long, device=device)
    rk_idx_far = torch.tensor(pair_far_list, dtype=torch.long, device=device)
    rk_base_margin = torch.tensor(pair_margin_list, dtype=torch.float32, device=device)

    def _sample_l_org() -> Tuple[torch.Tensor, float, float]:
        B_q = 128
        q_per_l = B_q // L_sel
        q_parts = []
        for loc_l in range(L_sel):
            cnt_l = int(neighbor_idx["layer_counts"][loc_l].item())
            off_l = int(neighbor_idx["layer_offsets"][loc_l].item())
            n_q_l = q_per_l + (1 if loc_l < (B_q - q_per_l * L_sel) else 0)
            perm_l = torch.randint(0, cnt_l, (n_q_l,), generator=gen).to(device)
            q_parts.append(off_l + perm_l)
        q_flat = torch.cat(q_parts, dim=0)

        def _pick(idx_t: torch.Tensor, d_t: torch.Tensor, hi: int, n_pick: int, lo: int = 0):
            sub = torch.randint(lo, hi, (B_q, n_pick), generator=gen).to(device)
            return torch.gather(idx_t[q_flat], 1, sub), torch.gather(d_t[q_flat], 1, sub)

        i_ps, d_ps = _pick(neighbor_idx["pos_same_idx"], neighbor_idx["pos_same_d"], neighbor_idx["k_pos"], 2)
        i_pc, d_pc = _pick(neighbor_idx["pos_cross_idx"], neighbor_idx["pos_cross_d"], neighbor_idx["k_pos"], 2)
        i_md, d_md = _pick(neighbor_idx["mid_idx"], neighbor_idx["mid_d"], neighbor_idx["k_mid"], 2)
        kh = neighbor_idx["k_hard"]
        kr = neighbor_idx["k_rand"]
        i_fh, d_fh = _pick(neighbor_idx["far_idx"], neighbor_idx["far_d"], kh, 2, lo=0)
        i_fr, d_fr = _pick(neighbor_idx["far_idx"], neighbor_idx["far_d"], kh + kr, 2, lo=kh)

        cand_flat = torch.cat([i_ps, i_pc, i_md, i_fh, i_fr], dim=1)       # [B_q, 10]
        d_func_cand = torch.cat([d_ps, d_pc, d_md, d_fh, d_fr], dim=1)     # [B_q, 10]

        all_u = torch.unique(torch.cat([q_flat, cand_flat.reshape(-1)], dim=0), sorted=True)
        q_pos = torch.searchsorted(all_u, q_flat)
        cand_pos = torch.searchsorted(all_u, cand_flat)

        u_layers = neighbor_idx["flat_layer"][all_u]
        u_atoms = neighbor_idx["flat_atom"][all_u]
        z_u = torch.empty((int(all_u.numel()), net.proj.n_heads, net.proj.head_dim), device=device, dtype=torch.float32)
        for loc_l in range(L_sel):
            m_l = u_layers == loc_l
            if m_l.any():
                zl, _, _ = net.encode_layer(loc_l, atom_idx=u_atoms[m_l])
                z_u[m_l] = zl

        z_q = z_u[q_pos]
        z_cand = z_u[cand_pos]
        kd_H = net.proj.kappa_G * batched_multihead_lorentz_dist(z_q, z_cand)

        gap = d_func_cand[:, rk_idx_far] - d_func_cand[:, rk_idx_near]
        valid_rk = gap > 1e-4
        m_rk = rk_base_margin.unsqueeze(0) + 0.25 * gap.clamp(0.0, 0.40)
        rk_terms = F.softplus(12.0 * (m_rk + kd_H[:, rk_idx_near] - kd_H[:, rk_idx_far])) / 12.0
        l_rank = rk_terms[valid_rk].mean() if valid_rk.any() else (rk_terms.mean() * 0.0)

        sq_err = (kd_H - d_func_cand) ** 2
        l_stress = 0.25 * (
            sq_err[:, 0:2].mean()
            + sq_err[:, 2:4].mean()
            + sq_err[:, 4:6].mean()
            + sq_err[:, 6:10].mean()
        )
        l_org_tot = args.lambda_rank * l_rank + args.lambda_stress * l_stress
        return l_org_tot, float(l_rank.item()), float(l_stress.item())

    t_train = time.time()
    for step in range(1, total_steps + 1):
        net.train()
        net.proj.reset_tangent_monitors()
        cur_lr_ed = _cosine_warmup_lr(step, total_steps, lr_ed, lr_ed * 0.1, lr_wu=30)
        cur_lr_gb = _cosine_warmup_lr(step, total_steps, lr_gb, lr_gb * 0.1, lr_wu=30)
        cur_lr_c = _cosine_warmup_lr(step, total_steps, lr_c, lr_c * 0.1, lr_wu=30)
        cur_lr_beta = _cosine_warmup_lr(step, total_steps, lr_beta, lr_beta * 0.1, lr_wu=30)
        cur_lr_th = _cosine_warmup_lr(step, total_steps, lr_th, lr_th * 0.1, lr_wu=30)
        opt_rw_vec.param_groups[0]["lr"] = cur_lr_ed
        opt_rw_vec.param_groups[1]["lr"] = cur_lr_gb
        opt_rw_c.param_groups[0]["lr"] = cur_lr_c
        opt_rw_c.param_groups[1]["lr"] = cur_lr_beta
        opt_rw_c.param_groups[2]["lr"] = cur_lr_th
        opt_geom.param_groups[0]["lr"] = _cosine_warmup_lr(step, total_steps, 5e-4, 5e-5, lr_wu=30)
        opt_geom.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, 5e-3, 5e-4, lr_wu=30)

        opt_rw_vec.zero_grad(set_to_none=True)
        opt_rw_c.zero_grad(set_to_none=True)
        opt_geom.zero_grad(set_to_none=True)

        in_org = step > org_start
        do_flow = has_adj_flow and (step > p1_end)
        ramp_sp = min(1.0, float(step) / float(l0_ramp_end))
        ramp_org = min(1.0, float(step - org_start) / float(max(1, p1_end - org_start))) if in_org else 0.0
        ramp_flow = min(1.0, max(0.15, float(step - p1_end) / float(max(1, p2_end - p1_end)))) if do_flow else 0.0

        # Initialize EMA anchor, calibrate kappa_G once, and build train_fp neighbor index
        if step == org_start + 1:
            dicts_anchor = copy.deepcopy(net.dicts).eval()
            for p_a in dicts_anchor.parameters():
                p_a.requires_grad_(False)
            valid_by_l = _collect_valid_active_atoms(dicts_anchor, train_fp_gpu, device, img_chunk=48)
            kappa_val = _calibrate_kappa_once(net, dicts_anchor, valid_by_l, train_fp_gpu, device, seed=args.seed)
            print(f"[Coupled Org Init step={step}] FIXED kappa_G={kappa_val:.4f} valid/layer={[int(v.numel()) for v in valid_by_l]}", flush=True)
            neighbor_idx = _build_train_fp_neighbor_index(
                net, dicts_anchor, valid_by_l, train_fp_gpu, device, img_chunk=16, seed=args.seed + step
            )
            net.proj.reset_tangent_monitors()

        # Check FVU at end of Phase 1 (30%) and calibrate Flow log_tau / s_null to target initial in_deg ~ 30
        if step == p1_end + 1:
            p1_val = evaluate_dict_heldout(net.dicts, wrapper, probe, experts, device, layer_indices=layer_indices)
            _print_fvu_table(f"Phase-1 End Step {p1_end}", p1_val)
            valid_by_l = _collect_valid_active_atoms(dicts_anchor, train_fp_gpu, device, img_chunk=48)
            neighbor_idx = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            neighbor_idx = _build_train_fp_neighbor_index(
                net, dicts_anchor, valid_by_l, train_fp_gpu, device, img_chunk=16, seed=args.seed + step
            )
            if has_adj_flow:
                with torch.no_grad():
                    net.eval()
                    for loc_l in range(L_sel - 1):
                        if not net.is_adjacent_transition(loc_l):
                            continue
                        _, _, k_s = net.encode_layer(loc_l)
                        _, q_d, _ = net.encode_layer(loc_l + 1)
                        hw = torch.softmax(net.flow.head_logits[loc_l].float(), dim=-1)
                        n_sub = min(512, int(q_d.shape[0]))
                        d_sq_s = pairwise_multihead_squared_lorentzian(q_d[:n_sub], k_s, head_weights=hw)
                        d_rel_s = d_sq_s - d_sq_s.min(dim=-1, keepdim=True).values
                        q25_rel = float(torch.kthvalue(d_rel_s, k=min(25, d_rel_s.shape[1]), dim=1).values.median().item())
                        eta0 = float(F.softplus(net.flow.eta_raw[loc_l][:n_sub].mean()).item())
                        lo, hi = math.log(0.10), math.log(5.0)
                        best_lt, best_sn = 0.0, -min(6.0, max(1.0, q25_rel + 0.5))
                        for _ in range(14):
                            mid = 0.5 * (lo + hi)
                            tau_m = math.exp(mid)
                            sn_m = -min(6.0, max(1.0, q25_rel / tau_m + 0.5))
                            logits_m = torch.cat([-d_rel_s / tau_m, torch.full((n_sub, 1), sn_m, device=device)], dim=-1)
                            pi_m = Entmax15Fn.apply(logits_m)
                            deg_m = float(((pi_m[:, :-1] * eta0) > 1e-4).sum(dim=1).float().mean().item())
                            best_lt, best_sn = mid, sn_m
                            if deg_m > 30.0:
                                hi = mid
                            else:
                                lo = mid
                        tau_f = math.exp(best_lt)
                        pi_f = Entmax15Fn.apply(torch.cat([-d_rel_s / tau_f, torch.full((n_sub, 1), best_sn, device=device)], dim=-1))
                        deg_f = float(((pi_f[:, :-1] * eta0) > 1e-4).sum(dim=1).float().mean().item())
                        if deg_f < 10.0 or deg_f > 80.0:
                            best_sn = -min(6.0, max(1.0, q25_rel / tau_f + 0.25))
                            pi_f = Entmax15Fn.apply(torch.cat([-d_rel_s / tau_f, torch.full((n_sub, 1), best_sn, device=device)], dim=-1))
                            deg_f = float(((pi_f[:, :-1] * eta0) > 1e-4).sum(dim=1).float().mean().item())
                        pn_f = float(pi_f[:, -1].mean().item())
                        net.flow.log_tau.data[loc_l] = float(best_lt)
                        net.flow.s_null.data[loc_l] = float(best_sn)
                        print(f"[Flow Calib step={step} trans={loc_l}] tau={tau_f:.4f} s_null={best_sn:.4f} init_in_deg={deg_f:.1f} init_pi_null={pn_f:.3f}", flush=True)
                    net.train()
                net.proj.reset_tangent_monitors()
        elif step in (p2_end + 1, anchor_freeze_step + 1) and in_org:
            valid_by_l = _collect_valid_active_atoms(dicts_anchor, train_fp_gpu, device, img_chunk=48)
            neighbor_idx = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            neighbor_idx = _build_train_fp_neighbor_index(
                net, dicts_anchor, valid_by_l, train_fp_gpu, device, img_chunk=16, seed=args.seed + step
            )

        fvu_b, l0r_b, l0e_b, org_b, rk_b, st_b, flow_b = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_acc = args.accum_flow if do_flow else args.accum
        n_per_batch_t = n_flow_per_t if do_flow else n_micro_per_t

        bases = _precompute_transport_bases(blk_params, net) if do_flow else None
        in_deg_list: List[float] = []
        shuf_check = (step in (p1_end + 1, p2_end, total_steps)) or (do_flow and step % 200 == 0) or (args.smoke and do_flow and step == total_steps)
        grad_check = (step in (org_start + 1, p1_end + 1, p2_end, anchor_freeze_step, total_steps)) or (step % 100 == 0) or (args.smoke and step in (10, 20, 30, 45, 60))
        shuf_real_val, shuf_perm_val = None, None

        gn_rec_rw, gn_flow_rw, gn_flow_proj, gn_org_rw, gn_org_proj, leak_max = None, None, None, None, None, 0.0
        rec_sq_sum, fl_rw_sq_sum, fl_pr_sq_sum = 0.0, 0.0, 0.0
        empty_snap = ([(None, None, None, None, None) for _ in net.dicts], [None for _ in proj_params], [(None, None) for _ in net.dicts])

        for ac_i in range(n_acc):
            b_idx = _sample_balanced_idx(train_by_task, n_per_batch_t, gen)
            hb4_b = probe["hb4"][:, b_idx].to(device)
            traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=do_flow, return_attn=do_flow)
            n_tok = int(b_idx.numel()) * 197

            if grad_check:
                snap_pre_rec = empty_snap if ac_i == 0 else _snap_vec_and_proj_grads(net.dicts, net.proj)

            a_layers_det = []
            for loc_l, glob_l in enumerate(layer_indices):
                h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768)
                dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768)
                out = net.dicts[loc_l](h_l)
                if do_flow:
                    a_layers_det.append(out["a"].detach().to(torch.bfloat16))
                err = dF_l - out["dF_hat"]
                l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
                l_l0 = out["l0_eff"].sum(dim=-1).mean()
                loss_rw = (rec_weights[loc_l] * l_rec + ramp_sp * (lam_l0 * l_l0)) / float(n_acc)
                loss_rw.backward()
                fvu_b += float(l_rec.item()) / float(n_acc * L_sel)
                l0r_b += float(out["l0_raw"].sum(dim=-1).mean().item()) / float(n_acc * L_sel)
                l0e_b += float(l_l0.item()) / float(n_acc * L_sel)

            if grad_check:
                drw_r, _, _ = _grad_diff_norms(net.dicts, net.proj, snap_pre_rec)
                rec_sq_sum += drw_r * drw_r
                snap_after_rec = _snap_vec_and_proj_grads(net.dicts, net.proj)

            # Live end-to-end flow: L_flow -> A_l -> Q/K -> z -> proj -> (e_raw, log_g, b_enc, d_raw, theta)
            if do_flow:
                all_adj = [loc_l for loc_l in range(L_sel - 1) if net.is_adjacent_transition(loc_l)]
                n_fts = int(getattr(args, "flow_trans_per_step", 0))
                if n_fts <= 0 or n_fts >= len(all_adj) or shuf_check:
                    active_adj = all_adj
                else:
                    start_t = (max(0, step - p1_end - 1) * n_fts) % len(all_adj)
                    active_adj = [all_adj[(start_t + k) % len(all_adj)] for k in range(n_fts)]
                n_adj_act = max(1, len(active_adj))

                for loc_l in active_adj:
                    glob_src = layer_indices[loc_l]
                    with torch.no_grad():
                        e_next = net.dicts[loc_l + 1].effective_read_vectors().detach()
                        s_src = (a_layers_det[loc_l].float() * net.dicts[loc_l].c[:, None, :].detach()).reshape(T * n_tok, net.dicts[loc_l].K).to(torch.bfloat16)
                        out_cf = net.dicts[loc_l + 1](traj["h_cf_next"][glob_src].reshape(T, n_tok, 768))
                        a_cf = out_cf["a"].detach()
                        pre_cf = out_cf["u"].detach()
                        a_real_det = a_layers_det[loc_l + 1].float().detach()
                        th_next_det = net.dicts[loc_l + 1].theta.detach().view(1, 1, -1)
                        m_u = ((a_real_det.abs() > 0.0) | (a_cf.abs() > 0.0)).float()
                        dh_step = (traj["h_ln2"][glob_src + 1] - traj["h_cf_next"][glob_src]).reshape(T, n_tok, 768)
                        dpre_true = torch.matmul(dh_step / net.dicts[loc_l + 1].h_rms.clamp_min(1e-6), e_next.T).detach()
                        den_pre = ((dpre_true * m_u) ** 2).sum(dim=(1, 2)).clamp_min(1e-8)
                        da_true = (a_real_det - a_cf).detach()
                        den_act = (da_true ** 2).sum(dim=(1, 2)).clamp_min(1e-8)

                    _, _, k_src = net.encode_layer(loc_l)
                    _, q_dst, _ = net.encode_layer(loc_l + 1)
                    A_l, _ = net.flow.compute_attention(k_src, q_dst, loc_l, row_chunk=1536)
                    if ac_i == 0:
                        with torch.no_grad():
                            act_dst = a_layers_det[loc_l + 1].abs().amax(dim=(0, 1)) > 0.0
                            if act_dst.any():
                                in_deg_list.append(float((A_l[act_dst] > 1e-4).sum(dim=1).float().mean().item()))

                    b_cur = int(b_idx.numel())
                    s_ln1 = s_src.float().view(T * b_cur, 197, net.dicts[loc_l].K) / traj["std_ln1"][glob_src].reshape(T * b_cur, 197, 1)
                    inv2 = (traj["std_ln2"][glob_src].reshape(T * n_tok, 1) * net.dicts[loc_l + 1].h_rms.clamp_min(1e-6)).reciprocal()
                    aw_3d = traj["attn_w"][glob_src].reshape(T * b_cur, 12, 197, 197)

                    dpre_hat = StructuredLinearTransportFn.apply(
                        A_l, s_src, s_ln1, aw_3d, inv2,
                        bases[loc_l]["e_hat_dst"], bases[loc_l]["d_src"], bases[loc_l]["d_attn_h"],
                    ).view(T, n_tok, -1)
                    l_fl_pre = (((dpre_true - dpre_hat) * m_u) ** 2).sum(dim=(1, 2)).div(den_pre).mean()

                    u_hat = pre_cf + dpre_hat
                    a_hat = JumpGELUFn.apply(u_hat, th_next_det, net.dicts[loc_l + 1].eps_j)
                    da_hat = a_hat - a_cf
                    l_fl_act = (((da_true - da_hat) ** 2).sum(dim=(1, 2)).div(den_act)).mean()

                    l_fl = 0.5 * l_fl_pre + 0.5 * l_fl_act

                    if shuf_check and ac_i == 0:
                        with torch.no_grad():
                            perm_c = torch.randperm(A_l.shape[1], generator=gen).to(device)
                            dpre_sh = StructuredLinearTransportFn.apply(
                                A_l[:, perm_c], s_src, s_ln1, aw_3d, inv2,
                                bases[loc_l]["e_hat_dst"], bases[loc_l]["d_src"], bases[loc_l]["d_attn_h"],
                            ).view(T, n_tok, -1)
                            lp_s = (((dpre_true - dpre_sh) * m_u) ** 2).sum(dim=(1, 2)).div(den_pre).mean()
                            u_sh = pre_cf + dpre_sh
                            a_sh = native_gelu(u_sh) * (u_sh > th_next_det).float()
                            la_s = (((da_true - (a_sh - a_cf)) ** 2).sum(dim=(1, 2)).div(den_act)).mean()
                            r_v = float(l_fl.item()) / float(n_adj_act)
                            s_v = float((0.5 * lp_s + 0.5 * la_s).item()) / float(n_adj_act)
                            shuf_real_val = (shuf_real_val or 0.0) + r_v
                            shuf_perm_val = (shuf_perm_val or 0.0) + s_v

                    (ramp_flow * args.lambda_flow * l_fl / float(n_acc * n_adj_act)).backward()
                    flow_b += float(l_fl.item()) / float(n_acc * n_adj_act)
                    del k_src, q_dst, A_l, s_src, s_ln1, inv2, aw_3d, dpre_hat, l_fl_pre, u_hat, a_hat, da_hat, l_fl_act, l_fl

                if grad_check:
                    drw_f, dpr_f, lk_f = _grad_diff_norms(net.dicts, net.proj, snap_after_rec)
                    fl_rw_sq_sum += drw_f * drw_f
                    fl_pr_sq_sum += dpr_f * dpr_f
                    leak_max = max(leak_max, lk_f)
            del traj, hb4_b, a_layers_det
        del bases

        if grad_check:
            gn_rec_rw = math.sqrt(rec_sq_sum)
            if do_flow:
                gn_flow_rw = math.sqrt(fl_rw_sq_sum)
                gn_flow_proj = math.sqrt(fl_pr_sq_sum)
            snap_before_org = _snap_vec_and_proj_grads(net.dicts, net.proj)

        # (C) Neighbor-Ranking + Stratified-Stress L_org -> proj AND live RW (ZERO grad into c or beta_dec!)
        if in_org:
            l_org, rk_b, st_b = _sample_l_org()
            (ramp_org * args.lambda_org * l_org).backward()
            org_b = float(l_org.item())
            if grad_check:
                gn_org_rw, gn_org_proj, lk_o = _grad_diff_norms(net.dicts, net.proj, snap_before_org)
                leak_max = max(leak_max, lk_o)

        assert math.isfinite(fvu_b) and math.isfinite(org_b) and math.isfinite(flow_b), f"NaN at step {step}"
        if grad_check:
            assert leak_max == 0.0, f"c/beta_dec gradient leak detected: {leak_max}"
            w_org_eff = max(ramp_org * args.lambda_org, 1e-12)
            w_flow_eff = max(ramp_flow * args.lambda_flow, 1e-12)
            grad_telemetry_history.append({
                "step": step,
                "gn_rec_rw_vec": round(gn_rec_rw, 5) if gn_rec_rw is not None else None,
                "gn_org_rw_vec": round(gn_org_rw, 5) if gn_org_rw is not None else None,
                "gn_org_proj": round(gn_org_proj, 5) if gn_org_proj is not None else None,
                "gn_org_proj_unweighted": round(gn_org_proj / w_org_eff, 5) if gn_org_proj is not None else None,
                "gn_flow_rw_vec": round(gn_flow_rw, 5) if gn_flow_rw is not None else None,
                "gn_flow_proj": round(gn_flow_proj, 5) if gn_flow_proj is not None else None,
                "gn_flow_proj_unweighted": round(gn_flow_proj / w_flow_eff, 5) if gn_flow_proj is not None else None,
                "c_beta_leak_max": leak_max,
            })

        for dl in net.dicts:
            dl.project_orthogonal_grads_()
        nn.utils.clip_grad_norm_(rw_vec_params, 1.0)
        nn.utils.clip_grad_norm_(rw_coeff_params, 1.0)
        nn.utils.clip_grad_norm_(proj_params + flow_scal_params, 1.0)
        opt_rw_vec.step()
        opt_rw_c.step()
        opt_geom.step()
        _apply_proximal_c_(net.dicts, cur_lr_c, ramp_sp, args.lambda_c_l1, args.lambda_group)
        for dl in net.dicts:
            dl.project_unit_norms_and_clamp_()
        _project_adamw_unit_sphere_momentum_(opt_rw_vec, net.dicts)
        net.flow.log_tau.data.clamp_(math.log(0.10), math.log(5.0))
        net.flow.s_null.data.clamp_(-8.0, 0.0)

        # EMA anchor during org phase until 70% steps, then FREEZE for consolidation
        if in_org and step <= anchor_freeze_step:
            m = args.ema_decay
            with torch.no_grad():
                for dl_a, dl_live in zip(dicts_anchor, net.dicts):
                    for pa, pl in zip(dl_a.parameters(), dl_live.parameters()):
                        pa.data.mul_(m).add_(pl.data, alpha=1.0 - m)
                    dl_a.project_unit_norms_and_clamp_()

        tan_now = net.proj.get_tangent_monitor_stats()
        tan_peak_max = max(tan_peak_max, tan_now["tangent_norm_max"])
        tan_grad_peak_max = max(tan_grad_peak_max, tan_now["tangent_grad_norm_max"])

        log_every = 15 if args.smoke else 100
        if step % log_every == 0 or step in (1, org_start + 1, p1_end, p1_end + 1, p2_end, anchor_freeze_step, total_steps):
            in_deg_s = f"{sum(in_deg_list)/len(in_deg_list):.1f}" if in_deg_list else "n/a"
            tau_now = [round(float(net.flow.get_tau(l).item()), 3) for l in range(L_sel - 1) if net.is_adjacent_transition(l)]
            anc_s = "N/A" if not in_org else ("EMA" if step <= anchor_freeze_step else "FROZEN")
            gn_s = ""
            if grad_check:
                gn_s = (
                    f" | gn(rec={gn_rec_rw:.3f}, org_p={gn_org_proj or 0:.3f}, org_rw={gn_org_rw or 0:.3f}, "
                    f"fl_p={gn_flow_proj or 0:.3f}, fl_rw={gn_flow_rw or 0:.3f}, lk={leak_max:.0e})"
                )
            print(
                f"[Step {step:4d}/{total_steps}] (anc={anc_s}) fvu_b={fvu_b:.5f} L0_raw={l0r_b:.1f} L0_eff={l0e_b:.1f} "
                f"L_org={org_b:.4f}(rk={rk_b:.4f},st={st_b:.4f}) L_flow={flow_b:.5f} in_deg={in_deg_s} tau={tau_now} "
                f"v_max={tan_now['tangent_norm_max']:.2f} gv_max={tan_now['tangent_grad_norm_max']:.4f}{gn_s} t={time.time()-t_train:.1f}s",
                flush=True,
            )

        # Every 100 steps (and Phase 3 dynamic FVU guardrail + all 4 live monitors)
        check_guard = (not args.smoke and step % 100 == 0 and step >= p1_end) or (args.smoke and step == total_steps - 1)
        if check_guard or shuf_check:
            val_snap = evaluate_dict_heldout(net.dicts, wrapper, probe, experts, device, layer_indices=layer_indices)
            rw_mv_now = _rw_movement_stats(net.dicts, init_dicts_snap)
            if check_guard and step > p2_end:
                for loc_l, row in enumerate(val_snap["per_layer"]):
                    if float(row["max_fvu"]) > 0.0095:
                        rec_weights[loc_l] = min(16.0, rec_weights[loc_l] * 1.5)
                        print(f"  [Dynamic Guardrail] {row['block']} max_fvu={row['max_fvu']:.5f} > 0.0095 -> rec_weight={rec_weights[loc_l]:.2f}", flush=True)
            shuf_s = ""
            if shuf_real_val is not None and shuf_perm_val is not None:
                shuf_s = f" | shuf_A: real={shuf_real_val:.5f} shuf={shuf_perm_val:.5f} deg={shuf_perm_val - shuf_real_val:+.5f}"
            mon_row = {
                "step": step,
                "max_FVU_tl": round(val_snap["max_fvu_all"], 6),
                "mean_FVU": round(val_snap["mean_fvu_all"], 6),
                "L0_raw": round(val_snap["mean_l0_raw_all"], 1),
                "L0_eff": round(val_snap["mean_l0_eff_all"], 1),
                "L0_eff_1e2": round(val_snap["mean_l0_eff_1e2_all"], 1),
                "shared_ratio": val_snap["shared_ratio"],
                "conflict_ratio": val_snap["conflict_ratio"],
                "mean_active_in_degree": round(sum(in_deg_list) / len(in_deg_list), 2) if in_deg_list else None,
                "flow_real": round(shuf_real_val, 6) if shuf_real_val is not None else None,
                "flow_shuffled_A": round(shuf_perm_val, 6) if shuf_perm_val is not None else None,
                "shuffle_A_degradation": round(shuf_perm_val - shuf_real_val, 6) if (shuf_real_val is not None and shuf_perm_val is not None) else None,
                "e_angle_p50_p90": [rw_mv_now["p50_e_angle_deg"], rw_mv_now["p90_e_angle_deg"]],
                "d_angle_p50_p90": [rw_mv_now["p50_d_angle_deg"], rw_mv_now["p90_d_angle_deg"]],
            }
            monitor_history.append(mon_row)
            print(
                f"  [Monitor step={step}] max_FVU_tl={mon_row['max_FVU_tl']:.5f} L0_eff={mon_row['L0_eff']:.1f}(>1e-2:{mon_row['L0_eff_1e2']:.1f}) "
                f"shared={mon_row['shared_ratio']:.3f} conflict={mon_row['conflict_ratio']:.3f} in_deg={mon_row['mean_active_in_degree']} "
                f"ang(e={rw_mv_now['p50_e_angle_deg']}/{rw_mv_now['p90_e_angle_deg']}, d={rw_mv_now['p50_d_angle_deg']}/{rw_mv_now['p90_d_angle_deg']}){shuf_s}",
                flush=True,
            )

    final_val = evaluate_dict_heldout(net.dicts, wrapper, probe, experts, device, layer_indices=layer_indices)
    _print_fvu_table("Joint Final Heldout", final_val)

    with torch.no_grad():
        gen_dr = torch.Generator(device="cpu").manual_seed(args.seed + 7)
        sel_dr = [valid_by_l[l][torch.randperm(int(valid_by_l[l].numel()), generator=gen_dr, device="cpu")[:32].to(device)] for l in range(L_sel)]
        df_anc = _compute_frozen_dfunc_for_sample(dicts_anchor, sel_dr, train_fp_gpu, device, img_chunk=48)
        df_live = _compute_frozen_dfunc_for_sample(net.dicts, sel_dr, train_fp_gpu, device, img_chunk=48)
        dfunc_drift_mae = float((df_anc - df_live).abs().mean().item())
        rw_move = _rw_movement_stats(net.dicts, init_dicts_snap)

    ckpt_path = os.path.join(args.out_dir, "joint_rw_lorentz_smoke.pt" if args.smoke else "joint_rw_lorentz.pt")
    torch.save({
        "version": "mhron_v60_joint_rw_lorentz_e2e_phaseA",
        "layer_indices": list(layer_indices),
        "Ks": [dl.K for dl in net.dicts],
        "dict_state_dicts": [dl.state_dict() for dl in net.dicts],
        "anchor_dict_state_dicts": [dl.state_dict() for dl in dicts_anchor],
        "proj_state_dict": net.proj.state_dict(),
        "flow_state_dict": net.flow.state_dict(),
        "kappa_G": float(net.proj.kappa_G.item()),
        "l0_calibration": l0_cal,
        "step0_val": s0_val,
        "phase1_val": p1_val,
        "final_val": final_val,
        "monitor_history": monitor_history,
        "grad_telemetry_history": grad_telemetry_history,
    }, ckpt_path)

    gate_passed = bool(final_val["max_fvu_all"] <= args.fvu_target)
    summary = {
        "version": "mhron_v60_joint_rw_lorentz_e2e_phaseA",
        "flow_coupling_scope": "differentiable_addressing_A_QK_z_to_RW__detached_transport_bases_refreshed_each_step",
        "git_commit": get_git_commit(os.path.dirname(os.path.abspath(__file__))),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "layer_indices": list(layer_indices),
        "blocks": [f"B{DEFAULT_BLOCKS[x]+1}" for x in layer_indices],
        "args": vars(args),
        "cache_fingerprint": probe["cache_fingerprint"],
        "experts_sha256": experts["experts_sha256"],
        "ckpt_sha256": sha256_file(ckpt_path),
        "smoke": bool(args.smoke),
        "l0_calibration": l0_cal,
        "kappa_G_fixed": round(float(kappa_val), 6),
        "gate_fvu_passed": gate_passed,
        "step0_max_fvu": round(s0_val["max_fvu_all"], 6),
        "phase1_max_fvu": round(p1_val["max_fvu_all"], 6) if p1_val is not None else None,
        "final_max_fvu": round(final_val["max_fvu_all"], 6),
        "final_mean_fvu": round(final_val["mean_fvu_all"], 6),
        "final_mean_l0_raw": round(final_val["mean_l0_raw_all"], 2),
        "final_mean_l0_eff": round(final_val["mean_l0_eff_all"], 2),
        "final_mean_l0_eff_1e2": round(final_val["mean_l0_eff_1e2_all"], 2),
        "final_active_c_frac": round(final_val["mean_active_c_frac"], 4),
        "final_c_magnitude_stats": final_val["c_magnitude_stats"],
        "final_shared_ratio": final_val["shared_ratio"],
        "final_conflict_ratio": final_val["conflict_ratio"],
        "final_rec_weights": [round(w, 3) for w in rec_weights],
        "tangent_norm_peak_max": round(tan_peak_max, 5),
        "tangent_grad_norm_peak_max": round(tan_grad_peak_max, 6),
        "anchor_vs_live_dfunc_mae": round(dfunc_drift_mae, 6),
        "rw_movement_from_init": rw_move,
        "grad_telemetry_history": grad_telemetry_history,
        "monitor_history": monitor_history,
        "final_Ks": [dl.K for dl in net.dicts],
        "ckpt_path": ckpt_path,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(args.out_dir, "train_joint_smoke_report.json" if args.smoke else "train_joint_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[GATE_FVU] {'PASS' if gate_passed else 'FAIL'} (max_FVU_tl={final_val['max_fvu_all']:.6f} vs {args.fvu_target:.4f})", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("cache_fingerprint",)}, indent=2))
    if L_sel == len(DEFAULT_BLOCKS) and not args.no_hard_gate:
        enforce_fvu_gate("JointFull8Layer", final_val, args.fvu_target, args.out_dir)


if __name__ == "__main__":
    main()
