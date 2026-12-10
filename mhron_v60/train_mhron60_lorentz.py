import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

V50_DIR = "/root/autodl-tmp/mhron_v50"
if V50_DIR not in sys.path:
    sys.path.append(V50_DIR)
V60_DIR = "/root/autodl-tmp/mhron_v60"
if V60_DIR not in sys.path:
    sys.path.append(V60_DIR)

from lorentz_ops_v3 import lorentz_dist_sq, lorentz_radius  # noqa: E402
from mhron40_data import (  # noqa: E402
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    load_clip_and_heads,
)
from phase0_probe_ops import (  # noqa: E402
    build_disjoint_fp_splits,
    build_or_load_probe_b4_val,
    extract_frozen_block_linear_params,
    load_phase0_experts,
    make_token_pos_enc,
    run_expert_trajectories,
)
from rw_set_lorentz import (  # noqa: E402
    Entmax15Fn,
    JumpReLUFn,
    LayerSharedRWDict,
    LorentzCrossLayerFlow,
    RWSetEncoder,
    StepL0Fn,
    StructuredLinearTransportFn,
    compute_proj_angular_dist,
    pairwise_lorentz_dist_sq,
)
from sealoff_p2_causal import build_full_dev_hb4  # noqa: E402


def run_mandatory_unit_tests(device: torch.device):
    print("=== Running Mandatory Unit Tests & Gradient Connectivity Verification ===")
    torch.manual_seed(0)

    # 1) JumpReLUFn & StepL0Fn finite-difference / analytical STE check
    u = torch.tensor([[[0.11]]], device=device, dtype=torch.float32, requires_grad=True)
    lt = torch.tensor([math.log(0.10)], device=device, dtype=torch.float32, requires_grad=True)
    y = JumpReLUFn.apply(u, lt, 0.05)
    y.sum().backward()
    assert abs(float(lt.grad.item()) - (-0.20)) < 1e-5
    u2 = torch.tensor([[[0.09, 0.11]]], device=device, dtype=torch.float32, requires_grad=True)
    lt2 = torch.tensor([math.log(0.10), math.log(0.10)], device=device, dtype=torch.float32, requires_grad=True)
    StepL0Fn.apply(u2, lt2, 0.05).sum().backward()
    assert u2.grad is None and torch.allclose(lt2.grad, torch.tensor([-2.0, -2.0], device=device))

    # 2) Entmax15Fn exact torch.autograd.gradcheck + large-scale K=3072 stress test (0 NaN)
    z_gc = torch.randn(4, 12, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(Entmax15Fn.apply, (z_gc,), eps=1e-6, atol=1e-4, rtol=1e-3), "Entmax15Fn gradcheck failed!"
    z_big = torch.cat([torch.randn(128, 3072, device=device) * 4.0 - 15.0, torch.full((128, 1), -1.5, device=device)], dim=-1).requires_grad_(True)
    p_big = Entmax15Fn.apply(z_big)
    (p_big * torch.randn_like(p_big)).sum().backward()
    assert torch.isfinite(p_big).all() and torch.isfinite(z_big.grad).all(), "Entmax15Fn stress NaN!"

    # 3) pairwise_lorentz_dist_sq vs reference & coincidence gradients
    p = torch.randn(10, 64, device=device) * 0.6
    q = torch.randn(12, 64, device=device) * 0.6
    p_c = p.clone().requires_grad_(True)
    q_c = torch.cat([p[:4], q[4:]], dim=0).clone().requires_grad_(True)
    d_pw = pairwise_lorentz_dist_sq(p_c, q_c)
    d_ref = lorentz_dist_sq(p_c[:, None, :], q_c[None, :, :])
    assert float((d_pw - d_ref).abs().max().item()) < 5e-5
    d_pw.sum().backward()
    assert torch.isfinite(p_c.grad).all() and torch.isfinite(q_c.grad).all()

    # 4) RWSetEncoder exact factorized equivalence vs unfactorized reference & D -> -D parity
    set_enc = RWSetEncoder(d_model=64, pos_dim=16, psi_hidden=32, desc_dim=64, geom_dim=16).to(device).eval()
    h_ctx = torch.randn(24, 64, device=device)
    ep_ctx = torch.randn(24, 16, device=device)
    a_at = F.relu(torch.randn(6, 24, device=device))
    d_at = F.normalize(torch.randn(6, 64, device=device), dim=-1)
    z_fac, u_fac = set_enc.encode_layer_atoms(h_ctx, ep_ctx, a_at, d_at, chunk_c=10, use_ckpt=False)
    z_ref, u_ref = set_enc.forward_naive_reference(h_ctx, ep_ctx, a_at, d_at)
    fac_diff = float((z_fac - z_ref).abs().max().item())
    assert fac_diff < 1e-5, f"Factorized SetEncoder mismatch: {fac_diff}"
    z_neg, _ = set_enc.encode_layer_atoms(h_ctx, ep_ctx, a_at, -d_at, chunk_c=10, use_ckpt=False)
    par_diff = float((z_fac - z_neg).abs().max().item())
    assert par_diff < 1e-6, f"D -> -D parity failed: {par_diff}"

    # 5) MANDATORY ONLINE GRADIENT CONNECTIVITY AUDIT:
    #    L_org -> RWSetEncoder -> RW (e_raw, b_enc, log_theta, d_raw), ZERO grad to c & beta_dec, target detached!
    dl = LayerSharedRWDict(K=16, n_tasks=3, d_model=768).to(device)
    se_full = RWSetEncoder(d_model=768, pos_dim=64, psi_hidden=256, desc_dim=512, geom_dim=64).to(device)
    dl.train()
    se_full.train()
    h_probe = torch.randn(3, 2, 197, 768, device=device)
    ep_full = make_token_pos_enc(197, 64, device=device).unsqueeze(0).unsqueeze(0).expand(3, 2, 197, 64).reshape(-1, 64)
    h_flat = h_probe.reshape(-1, 768)
    # Set two atoms near threshold boundary so log_theta gets live bandwidth-kernel STE gradient
    with torch.no_grad():
        dl.log_theta.fill_(math.log(0.10))
        u_test = torch.matmul(h_flat, F.normalize(dl.e_raw, dim=-1).T)
        dl.b_enc.copy_(0.10 - u_test.mean(dim=0))
    idx_sub = torch.arange(16, device=device)
    a_sub, d_sub = dl.encode_activations_for_fp(h_probe, idx_sub)
    z_sub, _ = se_full.encode_layer_atoms(h_flat, ep_full, a_sub, d_sub, chunk_c=591, use_ckpt=True)
    d_func, _, _ = compute_proj_angular_dist(a_sub.detach(), d_sub.detach())
    assert not d_func.requires_grad, "Target d_func MUST be detached!"
    d_H_sq = pairwise_lorentz_dist_sq(z_sub, z_sub)
    off = ~torch.eye(16, dtype=torch.bool, device=device)
    l_org = ((se_full.kappa_G * torch.sqrt(d_H_sq[off].clamp_min(0.0) + 1e-6) - d_func[off]) ** 2).mean()
    l_org.backward()

    assert dl.e_raw.grad is not None and float(dl.e_raw.grad.abs().max().item()) > 0.0, "Missing L_org -> e_raw grad!"
    assert dl.b_enc.grad is not None and float(dl.b_enc.grad.abs().max().item()) > 0.0, "Missing L_org -> b_enc grad!"
    assert dl.d_raw.grad is not None and float(dl.d_raw.grad.abs().max().item()) > 0.0, "Missing L_org -> d_raw grad!"
    assert dl.log_theta.grad is not None and float(dl.log_theta.grad.abs().max().item()) > 0.0, "Missing L_org -> log_theta grad!"
    assert dl.c.grad is None, "FORBIDDEN: L_org must NOT touch signed task coefficients c!"
    assert dl.beta_dec.grad is None, "FORBIDDEN: L_org must NOT touch beta_dec!"

    # 6) StructuredLinearTransportFn backward & anti-bypass A=0
    TB, S, Ks, Kd, Fd = 3, 8, 10, 8, 32
    A_ref = torch.rand(Kd, Ks, device=device, requires_grad=True)
    A_fn = A_ref.detach().clone().requires_grad_(True)
    s_src = torch.randn(TB * S, Ks, device=device)
    s_ln1 = torch.randn(TB, S, Ks, device=device)
    aw = torch.softmax(torch.randn(TB, 12, S, S, device=device), dim=-1)
    inv2 = torch.ones(TB * S, 1, device=device)
    eh, ds, dah = torch.randn(Kd, Fd, device=device), torch.randn(Ks, Fd, device=device), torch.randn(12, Ks, Fd, device=device)
    y_fn = StructuredLinearTransportFn.apply(A_fn, s_src, s_ln1, aw, inv2, eh, ds, dah)
    y_na = torch.matmul(s_src, (A_ref * torch.matmul(eh, ds.T)).T)
    for h in range(12):
        y_na = y_na + torch.matmul(torch.bmm(aw[:, h], s_ln1).reshape(TB * S, Ks), (A_ref * torch.matmul(eh, dah[h].T)).T)
    w = torch.randn_like(y_na)
    (y_fn * w).sum().backward()
    (y_na * w).sum().backward()
    g_rel = float((A_fn.grad - A_ref.grad).abs().max().item() / A_ref.grad.abs().max().clamp_min(1e-8).item())
    assert g_rel < 2e-2, f"Transport BF16 grad rel mismatch too large: {g_rel}"
    y0 = StructuredLinearTransportFn.apply(torch.zeros_like(A_fn), s_src, s_ln1, aw, inv2, eh, ds, dah)
    assert float(y0.abs().max().item()) == 0.0

    # 7) append_residual_atoms quantile calibration (100% alive & sparse, ZERO dead-on-arrival) + h_rms scaling
    dl_q = LayerSharedRWDict(K=4, n_tasks=3, d_model=64).to(device)
    with torch.no_grad():
        dl_q.h_rms.fill_(4.5)
        h_ref_q = torch.randn(512, 64, device=device) * 4.5 + 1.2
        dl_q.append_residual_atoms(h_ref_q[:8], torch.randn(8, 64, device=device), h_ref=h_ref_q, init_c=0.005, target_quantile=0.96)
        out_q = dl_q(h_ref_q.unsqueeze(0).expand(3, -1, -1))
        fire_rates_new = (out_q["l0"][:, :, 4:] > 0).float().mean(dim=(0, 1))
        assert float(fire_rates_new.min().item()) >= 0.01 and float(fire_rates_new.max().item()) <= 0.12, f"Bad appended fire rate: {fire_rates_new}"
    inv2_scaled = inv2 / 4.5
    y_scaled = StructuredLinearTransportFn.apply(A_fn.detach(), s_src, s_ln1, aw, inv2_scaled, eh, ds, dah)
    assert float((y_scaled - (y_fn.detach() / 4.5)).abs().max().item()) < 1e-4, "h_rms transport scaling mismatch!"

    print(f"ALL UNIT TESTS PASSED (gradcheck OK, 0 NaN, set_fac_diff={fac_diff:.2e}, parity={par_diff:.2e}, grad_rel={g_rel:.2e}, alive_append={fire_rates_new.mean().item():.3f}, L_org->RW verified, c.grad=None).")


@torch.no_grad()
def evaluate_dict_heldout(
    dicts: nn.ModuleList,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, torch.Tensor],
    device: torch.device,
    eval_bs: int = 24,
    eval_layers: Optional[Sequence[int]] = None,
) -> dict:
    """Evaluate exact energy-denominator FVU_{t,l}^{val}, alive_frac, and mean L0 over FULL held-out validation tokens."""
    T, L = len(TASKS_3), len(wrapper.block_indices)
    L_eval = list(range(L)) if eval_layers is None else list(eval_layers)
    val_idx = probe["val_idx"]
    hb4_all = probe["hb4"]

    num_tl = torch.zeros(T, L, device=device, dtype=torch.float64)
    den_tl = torch.zeros(T, L, device=device, dtype=torch.float64)
    l0_tl = torch.zeros(T, L, device=device, dtype=torch.float64)
    alive_masks = [torch.zeros(dicts[l].K, device=device, dtype=torch.bool) for l in range(L)]
    tok_cnt = 0

    for s0 in range(0, int(val_idx.numel()), eval_bs):
        s1 = min(int(val_idx.numel()), s0 + eval_bs)
        hb4_b = hb4_all[:, val_idx[s0:s1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        n_tok = int(hb4_b.shape[1]) * 197
        tok_cnt += n_tok
        for l in L_eval:
            h_l = traj["h_ln2"][l].reshape(T, n_tok, 768)
            dF_l = traj["dF_native"][l].reshape(T, n_tok, 768)
            out = dicts[l](h_l)
            err = dF_l.double() - out["dF_hat"].double()
            num_tl[:, l] += (err * err).sum(dim=(1, 2))
            den_tl[:, l] += (dF_l.double() ** 2).sum(dim=(1, 2))
            l0_tl[:, l] += out["l0"].double().sum(dim=(1, 2))
            alive_masks[l] |= (out["l0"] > 0.0).any(dim=(0, 1))

    fvu_tl = (num_tl / den_tl.clamp_min(1e-12)).cpu()
    l0_mean_tl = (l0_tl / float(max(tok_cnt, 1))).cpu()
    per_layer = []
    for l in range(L):
        per_layer.append({
            "block": f"B{wrapper.block_indices[l]+1}",
            "K": dicts[l].K,
            "alive_frac": round(float(alive_masks[l].float().mean().item()), 4) if l in L_eval else None,
            "fvu_by_task": {TASKS_3[t]: round(float(fvu_tl[t, l].item()), 6) for t in range(T)},
            "max_fvu": round(float(fvu_tl[:, l].max().item()), 6),
            "mean_l0_by_task": {TASKS_3[t]: round(float(l0_mean_tl[t, l].item()), 2) for t in range(T)},
        })
    fvu_eval = fvu_tl[:, L_eval]
    l0_eval = l0_mean_tl[:, L_eval]
    return {
        "max_fvu_all": float(fvu_eval.max().item()),
        "mean_fvu_all": float(fvu_eval.mean().item()),
        "mean_l0_all": float(l0_eval.mean().item()),
        "per_layer": per_layer,
    }


def _sample_balanced_idx(train_by_task: List[torch.Tensor], n_per_task: int, gen: torch.Generator) -> torch.Tensor:
    return torch.cat([t_arr[torch.randperm(int(t_arr.numel()), generator=gen)[:n_per_task]] for t_arr in train_by_task], dim=0)


@torch.no_grad()
def _collect_residual_atoms(
    dl: LayerSharedRWDict,
    l: int,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, torch.Tensor],
    task_fvu: List[float],
    n_add: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = len(TASKS_3)
    train_idx = probe["train_idx"]
    dom = probe["dom"]
    weights = torch.tensor([max(0.1, fv - 0.008) for fv in task_fvu], dtype=torch.float32)
    weights = weights / weights.sum()
    sel = torch.cat([train_idx[dom[train_idx] == t][:24] for t in range(T)], dim=0)
    h_cand, r_cand, h_ref_parts = [], [], []
    for s0 in range(0, int(sel.numel()), 12):
        hb4_b = probe["hb4"][:, sel[s0 : s0 + 12]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        h_l = traj["h_ln2"][l].reshape(T, -1, 768)
        dF_l = traj["dF_native"][l].reshape(T, -1, 768)
        h_flat = h_l.reshape(-1, 768)
        h_ref_parts.append(h_flat[:: max(1, int(h_flat.shape[0]) // 768)].detach().cpu())
        res = dF_l - dl(h_l)["dF_hat"]
        for t in range(T):
            nq = max(64, int(round(float(weights[t].item()) * n_add * 4)))
            topk = torch.topk(res[t].norm(dim=-1), k=min(nq, res.shape[1])).indices
            h_cand.append(h_l[t, topk].cpu())
            r_cand.append(res[t, topk].cpu())
    h_all = torch.cat(h_cand, dim=0)
    r_all = torch.cat(r_cand, dim=0)
    h_ref = torch.cat(h_ref_parts, dim=0)[:4096]
    if h_all.shape[0] <= n_add:
        return h_all[:n_add], r_all[:n_add], h_ref
    r_unit = F.normalize(r_all, dim=-1, eps=1e-8)
    chosen = [0]
    min_d = 1.0 - (r_unit @ r_unit[0]).abs()
    for _ in range(1, n_add):
        nxt = int(min_d.argmax().item())
        chosen.append(nxt)
        min_d = torch.minimum(min_d, 1.0 - (r_unit @ r_unit[nxt]).abs())
    idx_t = torch.tensor(chosen, dtype=torch.long)
    return h_all[idx_t], r_all[idx_t], h_ref


@torch.no_grad()
def _collect_valid_active_atoms(
    dicts: nn.ModuleList,
    fp_split: dict,
    device: torch.device,
    min_norm: float = 1e-3,
    min_fire: float = 1e-4,
) -> List[torch.Tensor]:
    """Return per-layer valid active atom indices excluding dead/near-zero atoms on fp_split."""
    L = len(dicts)
    valid_by_l = []
    for l in range(L):
        h_l = fp_split["h_ln2_layers"][l]
        a_atoms, _ = dicts[l].encode_activations_for_fp(h_l, None)
        norms = a_atoms.norm(dim=-1)
        fire = (a_atoms > 0).float().mean(dim=-1)
        valid = torch.where((norms > min_norm) & (fire > min_fire))[0]
        if valid.numel() == 0:
            valid = torch.topk(norms, k=min(32, dicts[l].K)).indices
        valid_by_l.append(valid)
    return valid_by_l


def _sample_cross_layer_valid_atoms(
    dicts: nn.ModuleList,
    valid_by_l: List[torch.Tensor],
    fp_split: dict,
    ep_ctx: torch.Tensor,
    set_enc: RWSetEncoder,
    n_per_layer: int,
    gen: torch.Generator,
    use_ckpt: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample n_per_layer valid active atoms per layer across all 8 layers and encode via live RWSetEncoder."""
    z_parts, a_parts, d_parts = [], [], []
    L = len(dicts)
    for l in range(L):
        v_idx = valid_by_l[l]
        n_pick = min(n_per_layer, int(v_idx.numel()))
        perm = torch.randperm(int(v_idx.numel()), generator=gen, device="cpu")[:n_pick]
        sel_idx = v_idx[perm.to(v_idx.device)]
        h_l = fp_split["h_ln2_layers"][l]
        h_ctx = h_l.reshape(-1, 768)
        a_sub, d_sub = dicts[l].encode_activations_for_fp(h_l, sel_idx)
        z_sub, _ = set_enc.encode_layer_atoms(h_ctx, ep_ctx, a_sub, d_sub, chunk_c=1182, use_ckpt=use_ckpt)
        z_parts.append(z_sub)
        a_parts.append(a_sub)
        d_parts.append(d_sub)
    return torch.cat(z_parts, dim=0), torch.cat(a_parts, dim=0), torch.cat(d_parts, dim=0)


@torch.no_grad()
def _calibrate_kappa_once(
    dicts: nn.ModuleList,
    set_enc: RWSetEncoder,
    valid_by_l: List[torch.Tensor],
    fp_split: dict,
    ep_ctx: torch.Tensor,
    device: torch.device,
    seed: int = 42,
) -> float:
    set_enc.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_b, a_b, d_b = _sample_cross_layer_valid_atoms(dicts, valid_by_l, fp_split, ep_ctx, set_enc, n_per_layer=64, gen=gen, use_ckpt=False)
    d_func, _, _ = compute_proj_angular_dist(a_b, d_b)
    d_H = torch.sqrt(pairwise_lorentz_dist_sq(z_b, z_b).clamp_min(0.0) + 1e-6)
    off = ~torch.eye(z_b.shape[0], dtype=torch.bool, device=device)
    kappa = float((d_func[off].median() / d_H[off].median().clamp_min(1e-4)).item())
    set_enc.kappa_G.fill_(kappa)
    return kappa


@torch.no_grad()
def _compute_empirical_stats(wrapper: FrozenCLIPMLPWrapper, probe: dict, experts: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T, L = len(TASKS_3), len(wrapper.block_indices)
    train_idx, dom = probe["train_idx"], probe["dom"]
    sel = torch.cat([train_idx[dom[train_idx] == t][:16] for t in range(T)], dim=0)
    sum_dc = torch.zeros(T, L, 768, device=device, dtype=torch.float64)
    sum_h = torch.zeros(L, 768, device=device, dtype=torch.float64)
    sum_h2 = torch.zeros(L, 768, device=device, dtype=torch.float64)
    cnt = 0
    for s0 in range(0, int(sel.numel()), 12):
        hb4_b = probe["hb4"][:, sel[s0 : s0 + 12]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        cnt += int(hb4_b.shape[1]) * 197
        for l in range(L):
            sum_dc[:, l] += traj["dF_native"][l].double().sum(dim=(1, 2))
            sum_h[l] += traj["h_ln2"][l].double().sum(dim=(0, 1, 2))
            sum_h2[l] += (traj["h_ln2"][l].double() ** 2).sum(dim=(0, 1, 2))
    h_means = sum_h / float(T * cnt)
    var_l = (sum_h2 / float(T * cnt) - h_means * h_means).clamp_min(1e-8)
    h_rms = torch.sqrt(var_l.mean(dim=-1)).float()
    return (sum_dc / float(cnt)).float(), h_means.float(), h_rms


def _precompute_transport_bases(
    blk_params: List[dict],
    dicts: nn.ModuleList,
) -> List[Dict[str, torch.Tensor]]:
    bases = []
    for l, bp in enumerate(blk_params):
        e_dst = F.normalize(dicts[l + 1].e_raw.detach(), dim=-1, eps=1e-8)
        d_src = F.normalize(dicts[l].d_raw.detach(), dim=-1, eps=1e-8)
        e_hat_dst = bp["ln2_w"].unsqueeze(0) * e_dst
        e_hat_dst = e_hat_dst - e_hat_dst.mean(dim=-1, keepdim=True)
        d1_sub = bp["ln1_w"].unsqueeze(0) * d_src
        d1_sub = d1_sub - d1_sub.mean(dim=-1, keepdim=True)
        d_attn_h = torch.einsum("kf,hof->hko", d1_sub, bp["ov_h"]) * bp["ls1_w"].view(1, 1, -1)
        bases.append({
            "e_hat_dst": e_hat_dst.contiguous(),
            "d_src": d_src.contiguous(),
            "d_attn_h": d_attn_h.contiguous(),
        })
    return bases


def _cosine_lr(step: int, total_steps: int, lr_start: float, lr_end: float) -> float:
    wu = min(100, max(5, total_steps // 10))
    if step <= wu:
        return lr_start * (float(step) / float(wu))
    prog = (step - wu) / float(max(1, total_steps - wu))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit_test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init_k", type=int, default=9216)
    parser.add_argument("--stage1_steps", type=int, default=2500)
    parser.add_argument("--growth_steps", type=int, default=1200)
    parser.add_argument("--delta_k", type=int, default=2048)
    parser.add_argument("--max_k_guard", type=int, default=16384)
    parser.add_argument("--bench_layers", type=str, default="")
    parser.add_argument("--stage2_steps", type=int, default=1000)
    parser.add_argument("--stage3_steps", type=int, default=600)
    parser.add_argument("--fvu_target", type=float, default=0.01)
    parser.add_argument("--max_safety_rounds", type=int, default=12)
    parser.add_argument("--b_micro", type=int, default=18)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--b_flow", type=int, default=12)
    parser.add_argument("--accum_flow", type=int, default=1)
    parser.add_argument("--lambda_l0", type=float, default=5e-5)
    parser.add_argument("--lambda_group", type=float, default=2e-4)
    parser.add_argument("--lambda_org", type=float, default=0.2)
    parser.add_argument("--lambda_flow", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v60/results")
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.unit_test:
        run_mandatory_unit_tests(device)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    enc, _heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, DEFAULT_BLOCKS).to(device).eval()
    experts = load_phase0_experts(device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, device)
    blk_params = extract_frozen_block_linear_params(wrapper)
    base_mlp = wrapper.get_base_mlp_params(device=device)
    dc_means, h_means, h_rms = _compute_empirical_stats(wrapper, probe, experts, device)
    print(f"[Empirical Stats] h_rms = {[round(float(x.item()), 4) for x in h_rms]}", flush=True)

    fp_splits = build_disjoint_fp_splits(wrapper, probe, experts, device, n_per_task=4)
    train_fp = fp_splits["train_fp"]
    ep_base = make_token_pos_enc(197, 64, device=device)
    ep_ctx = ep_base.view(1, 1, 197, 64).expand(len(TASKS_3), train_fp["n_images"], 197, 64).reshape(-1, 64).contiguous()

    T, L = len(TASKS_3), len(DEFAULT_BLOCKS)
    dicts = nn.ModuleList([LayerSharedRWDict(K=args.init_k, n_tasks=T).to(device) for _ in range(L)])
    for l in range(L):
        dicts[l].init_from_native_experts(
            base_mlp["W1"][l], base_mlp["b1"][l],
            experts["dW1"][:, l], experts["db1"][:, l],
            base_mlp["W2"][l], experts["dW2"][:, l],
            base_mlp["ls2"][l], dc_means[:, l], h_means[l], h_rms=h_rms[l], init_k=args.init_k,
        )
    set_enc = RWSetEncoder(d_model=768, pos_dim=64, psi_hidden=256, desc_dim=512, geom_dim=64, r_max=6.0).to(device)
    flow = LorentzCrossLayerFlow(n_transitions=L - 1).to(device)

    train_idx, dom = probe["train_idx"], probe["dom"]
    train_by_task = [train_idx[dom[train_idx] == t] for t in range(T)]
    n_micro_per_t = args.b_micro // T
    assert args.b_micro == n_micro_per_t * T
    n_flow_per_t = args.b_flow // T
    assert args.b_flow == n_flow_per_t * T
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def _reset_adam_atom_slices(opt: torch.optim.Optimizer, dl: LayerSharedRWDict, atom_idx: torch.Tensor):
        if atom_idx.numel() == 0:
            return
        idx_l = atom_idx.to(device)
        for p, axis in ((dl.e_raw, 0), (dl.d_raw, 0), (dl.b_enc, 0), (dl.log_theta, 0), (dl.c, 1)):
            st = opt.state.get(p)
            if not st:
                continue
            for buf_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                buf = st.get(buf_name)
                if buf is not None:
                    if axis == 0:
                        buf[idx_l] = 0.0
                    else:
                        buf[:, idx_l] = 0.0

    def _print_fvu_table(tag_str: str, val_res: dict, layers: Optional[Sequence[int]] = None):
        print(f"[{tag_str}] max_fvu={val_res['max_fvu_all']:.6f} mean_fvu={val_res['mean_fvu_all']:.6f} mean_L0={val_res['mean_l0_all']:.1f}", flush=True)
        show = set(range(len(val_res["per_layer"]))) if layers is None else set(layers)
        for l_i, row in enumerate(val_res["per_layer"]):
            if l_i not in show:
                continue
            al = f"{row['alive_frac']:.3f}" if row["alive_frac"] is not None else "n/a"
            print(f"  {row['block']} K={row['K']} alive={al} max={row['max_fvu']:.5f} FVU={row['fvu_by_task']} L0={row['mean_l0_by_task']}", flush=True)

    # =========================================================================
    # STAGE 1: RW Reconstruction Gate (Adaptive Residual Growth, NO max-K cap)
    # =========================================================================
    def _run_rw_steps(active_layers: Sequence[int], steps: int, lr_s: float, lr_e: float, lam_l0: float, lam_grp: float, ramp_steps: int, reseed_steps: Tuple[int, ...], tag: str):
        L_act = list(active_layers)
        for l in range(L):
            for p in dicts[l].parameters():
                p.requires_grad_(l in L_act)
        params = [p for l in L_act for p in dicts[l].parameters()]
        opt = torch.optim.AdamW(params, lr=lr_s, weight_decay=0.0)
        fire_acc = {l: torch.zeros(dicts[l].K, device=device) for l in L_act}
        res_buf = {}
        h_ref_buf = {}
        reseed_set = set(reseed_steps)
        t_st = time.time()
        for step in range(1, steps + 1):
            lr_now = _cosine_lr(step, steps, lr_s, lr_e)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            ramp = min(1.0, float(step) / float(max(1, ramp_steps))) if ramp_steps > 0 else 1.0
            opt.zero_grad(set_to_none=True)
            fvu_b, l0_b = 0.0, 0.0
            for _ac in range(args.accum):
                b_idx = _sample_balanced_idx(train_by_task, n_micro_per_t, gen)
                traj = run_expert_trajectories(wrapper, probe["hb4"][:, b_idx].to(device), experts, return_counterfactual=False)
                n_tok = int(b_idx.numel()) * 197
                for l in L_act:
                    h_l = traj["h_ln2"][l].reshape(T, n_tok, 768)
                    dF_l = traj["dF_native"][l].reshape(T, n_tok, 768)
                    out = dicts[l](h_l)
                    err = dF_l - out["dF_hat"]
                    l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
                    l_l0 = out["l0"].mean()
                    l_grp = torch.sqrt((dicts[l].c * dicts[l].c).sum(dim=0) + 1e-6).mean()
                    loss_l = (l_rec + ramp * (lam_l0 * l_l0 + lam_grp * l_grp)) / float(args.accum)
                    loss_l.backward()
                    fvu_b += float(l_rec.item()) / float(args.accum * len(L_act))
                    l0_b += float(out["l0"].sum(dim=-1).mean().item()) / float(args.accum * len(L_act))
                    with torch.no_grad():
                        fire_acc[l] += out["l0"].sum(dim=(0, 1))
                        if reseed_set and step <= max(reseed_set) and _ac == args.accum - 1:
                            rf = err.reshape(-1, 768)
                            hf = h_l.reshape(-1, 768)
                            ti = torch.topk(rf.norm(dim=-1), k=min(512, int(rf.shape[0]))).indices
                            res_buf[l] = (hf[ti].detach().cpu(), rf[ti].detach().cpu())
                            h_ref_buf[l] = hf[:: max(1, int(hf.shape[0]) // 2048)][:2048].detach().cpu()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for l in L_act:
                dicts[l].project_unit_norms_and_clamp_()
            if step in reseed_set:
                reseeded = 0
                for l in L_act:
                    dm = fire_acc[l] <= 0.0
                    if dm.any() and l in res_buf:
                        d_idx = dicts[l].reseed_dead_atoms(
                            dm, res_buf[l][0], res_buf[l][1], h_ref=h_ref_buf[l],
                            max_reseed_frac=0.10, init_c=0.005,
                        )
                        _reset_adam_atom_slices(opt, dicts[l], d_idx)
                        reseeded += int(d_idx.numel())
                    fire_acc[l].zero_()
                print(f"[{tag}] step={step}/{steps} fvu_batch={fvu_b:.5f} L0={l0_b:.1f} reseeded={reseeded}", flush=True)
            elif step % 200 == 0 or step == steps or (args.smoke and step in (1, steps)):
                print(f"[{tag}] step={step}/{steps} lr={lr_now:.5f} fvu_batch={fvu_b:.5f} L0={l0_b:.1f} elapsed={time.time()-t_st:.1f}s", flush=True)

    stage1_layers = [int(x.strip()) for x in args.bench_layers.split(",") if x.strip()] if args.bench_layers.strip() else list(range(L))
    s1_steps = 30 if args.smoke else args.stage1_steps
    _run_rw_steps(stage1_layers, s1_steps, 3e-3, 3e-4, args.lambda_l0, args.lambda_group, min(400, s1_steps // 2), (400, 800), "Stage1-R0")
    s1_val = evaluate_dict_heldout(dicts, wrapper, probe, experts, device, eval_layers=stage1_layers)
    growth_history = [{"round": 0, "max_fvu_all": round(s1_val["max_fvu_all"], 6), "Ks": [dl.K for dl in dicts]}]
    _print_fvu_table("Stage1-R0 Heldout", s1_val, layers=stage1_layers)

    if not args.smoke:
        prev_fail = {l: s1_val["per_layer"][l]["max_fvu"] for l in stage1_layers}
        stall = {l: 0 for l in stage1_layers}
        for gr in range(1, args.max_safety_rounds + 1):
            failing = [
                l for l in stage1_layers
                if s1_val["per_layer"][l]["max_fvu"] > args.fvu_target
                and stall[l] < 2
                and dicts[l].K + args.delta_k <= args.max_k_guard
            ]
            if not failing:
                over = [l for l in stage1_layers if s1_val["per_layer"][l]["max_fvu"] > args.fvu_target]
                if over:
                    print(f"[Stage1-Stop] Stopping growth early on layers {over}: stall={ {l: stall[l] for l in over} }, K={ {l: dicts[l].K for l in over} }", flush=True)
                break
            print(f"[Stage1-Grow R{gr}] Growing layers {failing} (+{args.delta_k})", flush=True)
            for l in failing:
                tf = [s1_val["per_layer"][l]["fvu_by_task"][t] for t in TASKS_3]
                hr, rr, h_ref_l = _collect_residual_atoms(dicts[l], l, wrapper, probe, experts, tf, args.delta_k, device)
                dicts[l].append_residual_atoms(hr, rr, h_ref=h_ref_l, init_c=0.005)
            _run_rw_steps(failing, args.growth_steps, 2e-3, 2e-4, 0.5 * args.lambda_l0, 0.4 * args.lambda_group, 0, (400,), f"Stage1-G{gr}")
            s1_val = evaluate_dict_heldout(dicts, wrapper, probe, experts, device, eval_layers=stage1_layers)
            for l in failing:
                nf = s1_val["per_layer"][l]["max_fvu"]
                stall[l] = stall[l] + 1 if prev_fail[l] - nf < 5e-4 else 0
                prev_fail[l] = nf
            growth_history.append({"round": gr, "max_fvu_all": round(s1_val["max_fvu_all"], 6), "Ks": [dl.K for dl in dicts]})
            _print_fvu_table(f"Stage1-G{gr} Heldout", s1_val, layers=stage1_layers)

    if args.bench_layers.strip():
        bench_path = os.path.join(args.out_dir, "bench_stage1_report.json")
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump({"bench_layers": stage1_layers, "growth_history": growth_history, "s1_val": s1_val, "elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)
        print(f"[Bench Complete] Stopping after Stage 1 benchmark as requested. Saved {bench_path}", flush=True)
        return

    # Save Stage 1 checkpoint (dicts NOT frozen going into Stage 2!)
    for l in range(L):
        for p in dicts[l].parameters():
            p.requires_grad_(True)
    s1_ckpt = os.path.join(args.out_dir, "stage1_rw_dict_smoke.pt" if args.smoke else "stage1_rw_dict.pt")
    torch.save({"Ks": [dl.K for dl in dicts], "state_dicts": [dl.state_dict() for dl in dicts], "s1_val": s1_val}, s1_ckpt)

    # =========================================================================
    # STAGE 2: Joint RW + Lorentz-64D Functional Organization (L_org -> RW + SetEnc)
    # =========================================================================
    valid_by_l = _collect_valid_active_atoms(dicts, train_fp, device)
    kappa_val = _calibrate_kappa_once(dicts, set_enc, valid_by_l, train_fp, ep_ctx, device, seed=args.seed)
    print(f"[Stage2 Init] Calibrated & FIXED global kappa_G = {kappa_val:.4f} (valid atoms/layer={[int(v.numel()) for v in valid_by_l]})", flush=True)

    s2_steps = 20 if args.smoke else args.stage2_steps
    dict_params = [p for dl in dicts for p in dl.parameters()]
    opt2 = torch.optim.AdamW([
        {"params": dict_params, "lr": 5e-4, "weight_decay": 0.0},
        {"params": list(set_enc.parameters()), "lr": 2e-3, "weight_decay": 1e-4},
    ])
    set_enc.train()
    t_s2 = time.time()
    for step in range(1, s2_steps + 1):
        lr_d = _cosine_lr(step, s2_steps, 5e-4, 1e-4)
        lr_s = _cosine_lr(step, s2_steps, 2e-3, 1e-4)
        opt2.param_groups[0]["lr"] = lr_d
        opt2.param_groups[1]["lr"] = lr_s
        ramp_o = min(1.0, float(step) / float(max(1, min(150, s2_steps // 2))))
        opt2.zero_grad(set_to_none=True)

        fvu_b, org_b = 0.0, 0.0
        for _ac in range(args.accum):
            b_idx = _sample_balanced_idx(train_by_task, n_micro_per_t, gen)
            traj = run_expert_trajectories(wrapper, probe["hb4"][:, b_idx].to(device), experts, return_counterfactual=False)
            n_tok = int(b_idx.numel()) * 197
            for l in range(L):
                h_l = traj["h_ln2"][l].reshape(T, n_tok, 768)
                dF_l = traj["dF_native"][l].reshape(T, n_tok, 768)
                out = dicts[l](h_l)
                err = dF_l - out["dF_hat"]
                l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
                l_l0 = out["l0"].mean()
                l_grp = torch.sqrt((dicts[l].c * dicts[l].c).sum(dim=0) + 1e-6).mean()
                loss_rw = (l_rec + 0.5 * args.lambda_l0 * l_l0 + 0.5 * args.lambda_group * l_grp) / float(args.accum)
                loss_rw.backward()
                fvu_b += float(l_rec.item()) / float(args.accum * L)

        # Joint L_org over cross-layer, cross-task active atoms on train_fp (gradients into SetEnc AND RW e/b/theta/D, ZERO into c!)
        if step % 100 == 0:
            valid_by_l = _collect_valid_active_atoms(dicts, train_fp, device)
        z_b, a_b, d_b = _sample_cross_layer_valid_atoms(dicts, valid_by_l, train_fp, ep_ctx, set_enc, n_per_layer=32, gen=gen, use_ckpt=True)
        d_func, _, _ = compute_proj_angular_dist(a_b, d_b)
        d_H = torch.sqrt(pairwise_lorentz_dist_sq(z_b, z_b).clamp_min(0.0) + 1e-6)
        off = ~torch.eye(z_b.shape[0], dtype=torch.bool, device=device)
        l_org = ((set_enc.kappa_G * d_H[off] - d_func[off]) ** 2).mean()
        (ramp_o * args.lambda_org * l_org).backward()
        org_b = float(l_org.item())
        assert math.isfinite(fvu_b) and math.isfinite(org_b), f"NaN in Stage 2 step {step}!"

        nn.utils.clip_grad_norm_(dict_params + list(set_enc.parameters()), 1.0)
        opt2.step()
        for dl in dicts:
            dl.project_unit_norms_and_clamp_()

        if step % 200 == 0 or step == s2_steps or (args.smoke and step in (1, s2_steps)):
            print(f"[Stage2-Org] step={step}/{s2_steps} fvu_batch={fvu_b:.5f} L_org={org_b:.5f} elapsed={time.time()-t_s2:.1f}s", flush=True)

    s2_val = evaluate_dict_heldout(dicts, wrapper, probe, experts, device)
    s2_ckpt = os.path.join(args.out_dir, "stage2_lorentz_smoke.pt" if args.smoke else "stage2_lorentz.pt")
    torch.save({
        "Ks": [dl.K for dl in dicts],
        "dict_state_dicts": [dl.state_dict() for dl in dicts],
        "set_enc_state_dict": set_enc.state_dict(),
        "kappa_G": float(set_enc.kappa_G.item()),
        "s2_val": s2_val,
    }, s2_ckpt)
    print(f"[Stage2 Heldout] max_fvu={s2_val['max_fvu_all']:.6f} mean_fvu={s2_val['mean_fvu_all']:.6f}", flush=True)

    # =========================================================================
    # STAGE 3: Joint RW + Lorentz Organization + 197-Token Cross-Layer Flow
    # =========================================================================
    s3_steps = 20 if args.smoke else args.stage3_steps
    opt3 = torch.optim.AdamW([
        {"params": dict_params, "lr": 2e-4, "weight_decay": 0.0},
        {"params": list(set_enc.parameters()), "lr": 1.5e-3, "weight_decay": 1e-4},
        {"params": list(flow.parameters()), "lr": 1.5e-3, "weight_decay": 0.0},
    ])
    flow.train()
    valid_by_l = _collect_valid_active_atoms(dicts, train_fp, device)
    t_s3 = time.time()

    @torch.no_grad()
    def _encode_all_layers_z_detached():
        set_enc.eval()
        z_all, a_all = [], []
        for l in range(L):
            h_l = train_fp["h_ln2_layers"][l]
            h_ctx = h_l.reshape(-1, 768)
            a_l, d_l = dicts[l].encode_activations_for_fp(h_l, None)
            zs = []
            for k0 in range(0, dicts[l].K, 512):
                k1 = min(dicts[l].K, k0 + 512)
                zk, _ = set_enc.encode_layer_atoms(h_ctx, ep_ctx, a_l[k0:k1], d_l[k0:k1], chunk_c=1182, use_ckpt=False)
                zs.append(zk)
            z_all.append(torch.cat(zs, dim=0))
            a_all.append(a_l)
        set_enc.train()
        return z_all, a_all

    bases = _precompute_transport_bases(blk_params, dicts)
    z_cached, a_cached = _encode_all_layers_z_detached()

    # Initialize Stage 3 tau_l to 0.25 * median(d_sq) so Entmax15 starts in active sparse regime (NOT flat 1/K)
    with torch.no_grad():
        for l in range(L - 1):
            z_s = z_cached[l][: min(512, z_cached[l].shape[0])]
            z_d = z_cached[l + 1][: min(512, z_cached[l + 1].shape[0])]
            med_dsq = float(pairwise_lorentz_dist_sq(z_d, z_s).median().item())
            tau_tgt = max(5e-4, 0.25 * med_dsq)
            flow.tau_raw.data[l] = math.log(math.exp(tau_tgt) - 1.0) if tau_tgt < 20.0 else tau_tgt
    print(f"[Stage3 Init] Calibrated initial tau_l = {[round(float(F.softplus(flow.tau_raw[l]).item() + 1e-4), 5) for l in range(L - 1)]}", flush=True)

    for step in range(1, s3_steps + 1):
        opt3.param_groups[0]["lr"] = _cosine_lr(step, s3_steps, 2e-4, 5e-5)
        lr_sf = _cosine_lr(step, s3_steps, 1.5e-3, 1e-4)
        opt3.param_groups[1]["lr"] = lr_sf
        opt3.param_groups[2]["lr"] = lr_sf
        ramp_f = min(1.0, float(step) / float(max(1, min(150, s3_steps // 2))))
        opt3.zero_grad(set_to_none=True)

        fvu_b, org_b, flow_b = 0.0, 0.0, 0.0
        do_flow = (step % 2 == 0) or (step == 1)

        # Refresh bases & cached full-layer embeddings periodically
        if step % 20 == 0:
            bases = _precompute_transport_bases(blk_params, dicts)
            z_cached, a_cached = _encode_all_layers_z_detached()
            if step % 100 == 0:
                valid_by_l = _collect_valid_active_atoms(dicts, train_fp, device)

        # 1) RW Reconstruction + L_org every step (protects FVU <= 0.01 & functional neighborhoods!)
        z_leaves = [z.detach().requires_grad_(True) for z in z_cached] if do_flow else None
        for _ac in range(args.accum_flow):
            b_idx = _sample_balanced_idx(train_by_task, n_flow_per_t, gen)
            hb4_b = probe["hb4"][:, b_idx].to(device)
            traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=do_flow, return_attn=do_flow)
            n_tok = int(b_idx.numel()) * 197

            with torch.set_grad_enabled(True):
                a_layers_det = []
                for l in range(L):
                    h_l = traj["h_ln2"][l].reshape(T, n_tok, 768)
                    dF_l = traj["dF_native"][l].reshape(T, n_tok, 768)
                    out = dicts[l](h_l)
                    a_layers_det.append(out["a"].detach())
                    err = dF_l - out["dF_hat"]
                    l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
                    l_l0 = out["l0"].mean()
                    l_grp = torch.sqrt((dicts[l].c * dicts[l].c).sum(dim=0) + 1e-6).mean()
                    loss_rw = (l_rec + 0.5 * args.lambda_l0 * l_l0 + 0.5 * args.lambda_group * l_grp) / float(args.accum_flow)
                    loss_rw.backward()
                    fvu_b += float(l_rec.item()) / float(args.accum_flow * L)

            # 2) 197x197 Cross-Layer Flow on this micro-batch (detached RW transport -> live flow scalars + accumulated z_leaves.grad)
            if do_flow:
                for l in range(L - 1):
                    with torch.no_grad():
                        e_next = F.normalize(dicts[l + 1].e_raw, dim=-1, eps=1e-8)
                        s_src = (a_layers_det[l] * dicts[l].c[:, None, :].detach()).reshape(T * n_tok, dicts[l].K).to(torch.bfloat16)
                        out_cf = dicts[l + 1](traj["h_cf_next"][l].reshape(T, n_tok, 768))
                        m_u = ((a_layers_det[l + 1] > 0.0) | (out_cf["a"] > 0.0)).float()
                        dh_step = (traj["h_ln2"][l + 1] - traj["h_cf_next"][l]).reshape(T, n_tok, 768)
                        dpre_true = torch.matmul(dh_step / dicts[l + 1].h_rms.clamp_min(1e-6), e_next.T)
                        den_t = ((dpre_true * m_u) ** 2).sum(dim=(1, 2)).clamp_min(1e-8)

                    A_l, _ = flow.compute_attention(z_leaves[l], z_leaves[l + 1], l)
                    b_cur = int(b_idx.numel())
                    s_ln1 = s_src.float().view(T * b_cur, 197, dicts[l].K) / traj["std_ln1"][l].reshape(T * b_cur, 197, 1)
                    inv2 = (traj["std_ln2"][l].reshape(T * n_tok, 1) * dicts[l + 1].h_rms.clamp_min(1e-6)).reciprocal()
                    aw_3d = traj["attn_w"][l].reshape(T * b_cur, 12, 197, 197)
                    dpre_hat = StructuredLinearTransportFn.apply(
                        A_l, s_src, s_ln1, aw_3d, inv2,
                        bases[l]["e_hat_dst"], bases[l]["d_src"], bases[l]["d_attn_h"],
                    ).view(T, n_tok, -1)
                    diff = (dpre_true - dpre_hat) * m_u
                    l_fl = ((diff * diff).sum(dim=(1, 2)) / den_t).mean()
                    (ramp_f * args.lambda_flow * l_fl / float(args.accum_flow * (L - 1))).backward()
                    flow_b += float(l_fl.item()) / float(args.accum_flow * (L - 1))

        # Propagate accumulated flow gradients from z_leaves back into SetEnc ONCE per step
        if do_flow:
            for l in range(L):
                gz = z_leaves[l].grad
                if gz is None:
                    continue
                gnorm = gz.norm(dim=-1)
                nz = torch.where(gnorm > 1e-12)[0]
                if nz.numel() == 0:
                    continue
                sel_k = nz[torch.topk(gnorm[nz], k=min(128, int(nz.numel()))).indices]
                h_l = train_fp["h_ln2_layers"][l]
                h_ctx = h_l.reshape(-1, 768)
                d_sel = F.normalize(dicts[l].d_raw.detach()[sel_k], dim=-1, eps=1e-8)
                z_live, _ = set_enc.encode_layer_atoms(h_ctx, ep_ctx, a_cached[l][sel_k].detach(), d_sel, chunk_c=1182, use_ckpt=True)
                z_live.backward(gz[sel_k])

        z_b, a_b, d_b = _sample_cross_layer_valid_atoms(dicts, valid_by_l, train_fp, ep_ctx, set_enc, n_per_layer=32, gen=gen, use_ckpt=True)
        d_func, _, _ = compute_proj_angular_dist(a_b, d_b)
        d_H = torch.sqrt(pairwise_lorentz_dist_sq(z_b, z_b).clamp_min(0.0) + 1e-6)
        off = ~torch.eye(z_b.shape[0], dtype=torch.bool, device=device)
        l_org = ((set_enc.kappa_G * d_H[off] - d_func[off]) ** 2).mean()
        lam_org_s3 = max(args.lambda_org, 0.5)
        (lam_org_s3 * l_org).backward()
        org_b = float(l_org.item())
        assert math.isfinite(fvu_b) and math.isfinite(org_b) and math.isfinite(flow_b), f"NaN in Stage 3 step {step}"

        nn.utils.clip_grad_norm_(dict_params + list(set_enc.parameters()) + list(flow.parameters()), 1.0)
        opt3.step()
        for dl in dicts:
            dl.project_unit_norms_and_clamp_()

        if step % 200 == 0 or step == s3_steps or (args.smoke and step in (1, s3_steps)):
            print(f"[Stage3-Joint] step={step}/{s3_steps} fvu_batch={fvu_b:.5f} L_org={org_b:.5f} L_flow={flow_b:.5f} elapsed={time.time()-t_s3:.1f}s", flush=True)

    s3_val = evaluate_dict_heldout(dicts, wrapper, probe, experts, device)
    s3_ckpt = os.path.join(args.out_dir, "stage3_lorentz_flow_smoke.pt" if args.smoke else "stage3_lorentz_flow.pt")
    torch.save({
        "Ks": [dl.K for dl in dicts],
        "dict_state_dicts": [dl.state_dict() for dl in dicts],
        "set_enc_state_dict": set_enc.state_dict(),
        "flow_state_dict": flow.state_dict(),
        "kappa_G": float(set_enc.kappa_G.item()),
        "s3_val": s3_val,
    }, s3_ckpt)

    summary = {
        "smoke": bool(args.smoke),
        "kappa_G_fixed": round(float(set_enc.kappa_G.item()), 6),
        "growth_history": growth_history,
        "stage1_max_fvu": round(s1_val["max_fvu_all"], 6),
        "stage2_max_fvu": round(s2_val["max_fvu_all"], 6),
        "stage3_max_fvu": round(s3_val["max_fvu_all"], 6),
        "stage3_mean_fvu": round(s3_val["mean_fvu_all"], 6),
        "stage3_mean_l0": round(s3_val["mean_l0_all"], 2),
        "final_Ks": [dl.K for dl in dicts],
        "stage1_ckpt": s1_ckpt,
        "stage2_ckpt": s2_ckpt,
        "stage3_ckpt": s3_ckpt,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = os.path.join(args.out_dir, "train_lorentz_smoke_report.json" if args.smoke else "train_lorentz_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
