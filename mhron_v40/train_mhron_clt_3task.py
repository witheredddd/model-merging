import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lorentz_ops_v3 import lorentz_shadow_cone_exact
from mhron40_data import (
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    load_clip_and_heads,
    load_val_datasets,
)
from mhron40_model import (
    CausalBallEngine,
    FactorizedFullRankDRW,
    PartialParityProjector,
    TwoTierSharedCLT,
)


def project_all_points(
    projector: PartialParityProjector,
    A_fp: torch.Tensor,
    B_fp_bf16: torch.Tensor,
    chunk_p: int = 4096,
) -> torch.Tensor:
    """Checkpointed chunked FP32 projection of [T, 24576, ...] offline fingerprints."""
    _, P, _ = A_fp.shape
    chunks = []
    use_ckpt = torch.is_grad_enabled() and any(p.requires_grad for p in projector.parameters())

    def _run_chunk(a_c: torch.Tensor, b_c_bf16: torch.Tensor) -> torch.Tensor:
        return projector(a_c, b_c_bf16.float())

    for p0 in range(0, P, chunk_p):
        p1 = min(P, p0 + chunk_p)
        a_c = A_fp[:, p0:p1]
        b_c = B_fp_bf16[:, p0:p1]
        if use_ckpt:
            chunks.append(torch.utils.checkpoint.checkpoint(_run_chunk, a_c, b_c, use_reentrant=False))
        else:
            chunks.append(_run_chunk(a_c, b_c))
    return torch.cat(chunks, dim=1)


def clt_forward_task(
    clt: TwoTierSharedCLT,
    h_layers: Sequence[torch.Tensor],
    M_t: torch.Tensor,
    alpha_t: torch.Tensor,
    gamma_t: torch.Tensor,
    birth_slot: torch.Tensor,
    tier: torch.Tensor,
    lambda_u: Optional[torch.Tensor] = None,
) -> dict:
    """Per-task CLT activation & two-tier Matryoshka decoding for online trajectory h_layers^{(t)}."""
    from mhron40_model import _HardL0CountFn, _JumpReLUFn

    theta = torch.exp(clt.log_theta)
    f_by_birth: List[torch.Tensor] = []
    l0_t1_sum = alpha_t.sum() * 0.0
    l0_t2_sum = alpha_t.sum() * 0.0
    revive_sum = alpha_t.sum() * 0.0
    for l in range(clt.L):
        h_l = h_layers[l]
        u_mask = birth_slot == l
        pre = clt.encode_pre_layer(h_l, u_mask, l)
        th_l = theta[u_mask]
        f_l = _JumpReLUFn.apply(pre, th_l, clt.eps_ste)
        c_l = _HardL0CountFn.apply(pre, th_l, clt.eps_ste)
        tier_l = tier[u_mask]
        rate_l = c_l.mean(dim=(0, 1))
        l0_t1_sum = l0_t1_sum + F.relu(rate_l[tier_l == 1] - 0.20).sum()
        l0_t2_sum = l0_t2_sum + F.relu(rate_l[tier_l == 2] - 0.12).sum()
        low_fire = (rate_l < 0.08).detach().float()
        revive_sum = revive_sum + (low_fire * F.relu(th_l.detach() + 0.05 - pre.mean(dim=(0, 1))).square()).mean()
        f_by_birth.append(f_l)

    persist_out: List[torch.Tensor] = []
    t1_out: List[torch.Tensor] = []
    t2_out: List[torch.Tensor] = []
    for l in range(clt.L):
        h_l = h_layers[l]
        B, K_l, _ = h_l.shape
        f_parts = []
        for b_l in range(l + 1):
            fb = f_by_birth[b_l]
            if l == clt.L - 1 and b_l < clt.L - 1:
                fb = fb[:, 0:1, :]
            f_parts.append(fb)
        f_le_l = torch.cat(f_parts, dim=-1)  # [B, K_l, U_le]
        u_idx = torch.where(birth_slot <= l)[0]
        U_le = int(u_idx.numel())
        lam = lambda_u[u_idx].view(1, 1, U_le) if lambda_u is not None else 1.0
        c_u = f_le_l * M_t[l, u_idx].view(1, 1, U_le) * lam
        g_low = (h_l - clt.h_mean[l]) @ clt.W_gate[l]
        g_in = (
            torch.einsum("bka,uar->bkur", g_low, clt.P_gate[u_idx, l])
            + clt.b_gate[u_idx, l].view(1, 1, U_le, clt.r_u)
        )
        proj_in = torch.einsum("bkd,udr->bkur", h_l, clt.V_ball_in[u_idx, l]) * (1.0 + torch.tanh(g_in))
        g_u = gamma_t[u_idx, l, :]  # [U_le, r_u]
        coef_r = c_u.unsqueeze(-1) * torch.einsum("bkur,ur->bkur", proj_in, g_u)
        a_u = c_u * alpha_t[u_idx, l].view(1, 1, U_le)

        is_pers = birth_slot[u_idx] < l
        is_t1 = (birth_slot[u_idx] == l) & (tier[u_idx] == 1)
        is_t2 = (birth_slot[u_idx] == l) & (tier[u_idx] == 2)

        def _dec(m: torch.Tensor) -> torch.Tensor:
            if not bool(m.any().item()):
                return torch.zeros((B, K_l, 768), dtype=h_l.dtype, device=h_l.device)
            sub_u = u_idx[m]
            y_dc = torch.einsum("bku,ud->bkd", a_u[..., m], clt.d0_bar[sub_u, l])
            y_rk = torch.einsum("bkur,udr->bkd", coef_r[..., m, :], clt.V_ball_out[sub_u, l])
            return y_dc + y_rk

        persist_out.append(_dec(is_pers))
        t1_out.append(_dec(is_t1))
        t2_out.append(_dec(is_t2))

    return {
        "f_by_birth": f_by_birth,
        "l0_t1": l0_t1_sum,
        "l0_t2": l0_t2_sum,
        "revive_loss": revive_sum / float(clt.L),
        "persist_out": persist_out,
        "t1_out": t1_out,
        "t2_out": t2_out,
    }


def compute_sigma_sqrt(Sigma_in: torch.Tensor) -> torch.Tensor:
    """Compute symmetric positive-definite Sigma^{1/2} [L, 769, 769] via eigh."""
    L = Sigma_in.shape[0]
    out = []
    for l in range(L):
        S = 0.5 * (Sigma_in[l].double() + Sigma_in[l].double().t())
        evals, evecs = torch.linalg.eigh(S)
        evals = evals.clamp_min(1e-6).sqrt()
        out.append((evecs @ torch.diag(evals) @ evecs.t()).float())
    return torch.stack(out, dim=0)


def build_focus_train_cycles(
    val_datasets: Dict[str, object], seed: int, max_per_task: int = 4096
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Pre-load bounded train-only image tensors per task to avoid DataLoader bottleneck."""
    cycles = []
    for t_idx, task in enumerate(TASKS_3):
        loader = val_datasets[task].train_loader
        imgs_list = []
        labels_list = []
        n_acc = 0
        for imgs, labels in loader:
            imgs_list.append(imgs)
            labels_list.append(labels)
            n_acc += int(imgs.shape[0])
            if n_acc >= max_per_task:
                break
        imgs_cat = torch.cat(imgs_list, dim=0)[:max_per_task]
        labels_cat = torch.cat(labels_list, dim=0)[:max_per_task]
        cycles.append((imgs_cat, labels_cat))
        print(f"[TrainPool] {task}: {imgs_cat.shape[0]} train-only images cached on CPU")
    return cycles


def sample_focus_batches(
    train_pools: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    bs_focus: int,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Sample 70% target task + 30% other tasks per B_focus^{(t)}."""
    T = len(train_pools)
    n_self = max(1, int(round(0.7 * bs_focus)))
    n_other = bs_focus - n_self
    imgs_out, dom_masks = [], []
    for t in range(T):
        n_t = train_pools[t][0].shape[0]
        idx_s = torch.randint(0, n_t, (n_self,))
        parts = [train_pools[t][0][idx_s]]
        is_self = [torch.ones(n_self, dtype=torch.bool)]
        others = [o for o in range(T) if o != t]
        for k_idx in range(n_other):
            o = others[k_idx % len(others)]
            idx_o = torch.randint(0, train_pools[o][0].shape[0], (1,))
            parts.append(train_pools[o][0][idx_o])
            is_self.append(torch.zeros(1, dtype=torch.bool))
        imgs_out.append(torch.cat(parts, dim=0).to(device))
        dom_masks.append(torch.cat(is_self, dim=0).to(device))
    return imgs_out, dom_masks


def select_focus_tokens(
    wrapper: FrozenCLIPMLPWrapper,
    ln2_t: Sequence[torch.Tensor],
    exp_dW1_t: torch.Tensor,
    exp_db1_t: torch.Tensor,
    exp_dW2_t: torch.Tensor,
    exp_db2_t: torch.Tensor,
    W1_0: torch.Tensor,
    b1_0: torch.Tensor,
    w0_eff: torch.Tensor,
    dw_eff_t: torch.Tensor,
    db2_eff_t: torch.Tensor,
    tau_shared: Optional[torch.Tensor] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Slice [CLS] + top-15 task-t active spatial patches at slots 0..6 and [CLS]-only at slot 7."""
    L = len(wrapper.block_indices)
    B = int(ln2_t[0].shape[0])
    device = ln2_t[0].device
    if tau_shared is None:
        spatial_score = torch.zeros((B, 196), dtype=torch.float32, device=device)
        with torch.no_grad():
            for l in range(L - 1):
                h_sp = ln2_t[l][:, 1:, :].float().reshape(-1, 768)
                gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l]].mlp.gelu
                a0 = gelu_fn(F.linear(h_sp, W1_0[l], b1_0[l]))
                at = gelu_fn(F.linear(h_sp, W1_0[l] + exp_dW1_t[l], b1_0[l] + exp_db1_t[l]))
                y_sp = (at - a0) @ w0_eff[l] + at @ dw_eff_t[l] + db2_eff_t[l]
                spatial_score += (y_sp * y_sp).sum(dim=-1).view(B, 196)
            top15 = torch.topk(spatial_score, k=15, dim=1).indices + 1
            tau_b = torch.cat([torch.zeros((B, 1), dtype=torch.long, device=device), top15], dim=1)
    else:
        tau_b = tau_shared

    h_sel_list: List[torch.Tensor] = []
    f_tgt_list: List[torch.Tensor] = []
    b_idx = torch.arange(B, device=device).unsqueeze(1)
    with torch.no_grad():
        for l in range(L):
            h_full = ln2_t[l].float()
            h_sel = h_full[b_idx, tau_b] if l < L - 1 else h_full[:, 0:1, :]
            y_full = wrapper.local_rw_delta_layer(
                l, h_sel, exp_dW1_t[l], exp_db1_t[l], exp_dW2_t[l], exp_db2_t[l]
            )
            # Target excludes DC db2 bias (which is stored/restored directly) and idle 1% residual accounted separately
            y_dc = db2_eff_t[l].view(1, 1, 768)
            h_sel_list.append(h_sel)
            f_tgt_list.append(y_full - y_dc)
    return h_sel_list, f_tgt_list


def sample_metric_pairs(
    act_mask: torch.Tensor,
    neuron_slot: torch.Tensor,
    n_pairs: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample half cross-layer and half within-layer active neuron pairs to prevent same-layer clumping."""
    idx_t, idx_p = torch.where(act_mask)
    n_act = int(idx_t.numel())
    n_cross = n_pairs // 2
    ia_c = torch.randint(0, n_act, (n_cross,), device=device)
    ib_c = torch.randint(0, n_act, (n_cross,), device=device)
    ta_parts = [idx_t[ia_c]]
    pa_parts = [idx_p[ia_c]]
    tb_parts = [idx_t[ib_c]]
    pb_parts = [idx_p[ib_c]]

    n_within = n_pairs - n_cross
    L = int(neuron_slot.max().item()) + 1
    per_l = max(1, n_within // L)
    act_slot = neuron_slot[idx_p]
    for l in range(L):
        k_l = n_within - sum(int(x.numel()) for x in ta_parts[1:]) if l == L - 1 else per_l
        if k_l <= 0:
            continue
        pool_l = torch.where(act_slot == l)[0]
        if pool_l.numel() == 0:
            ia_f = torch.randint(0, n_act, (k_l,), device=device)
            ib_f = torch.randint(0, n_act, (k_l,), device=device)
        else:
            ia_f = pool_l[torch.randint(0, int(pool_l.numel()), (k_l,), device=device)]
            ib_f = pool_l[torch.randint(0, int(pool_l.numel()), (k_l,), device=device)]
        ta_parts.append(idx_t[ia_f])
        pa_parts.append(idx_p[ia_f])
        tb_parts.append(idx_t[ib_f])
        pb_parts.append(idx_p[ib_f])
    return (
        torch.cat(ta_parts, dim=0),
        torch.cat(pa_parts, dim=0),
        torch.cat(tb_parts, dim=0),
        torch.cat(pb_parts, dim=0),
    )


def warmup_projector_metric(
    projector: PartialParityProjector,
    A_fp: torch.Tensor,
    B_fp_bf16: torch.Tensor,
    act_mask: torch.Tensor,
    neuron_slot: torch.Tensor,
    warmup_steps: int,
    device: torch.device,
) -> float:
    """Metric pre-warmup on cross-layer + within-layer active neuron pairs + Gate-G2 invariance check."""
    opt = torch.optim.AdamW(projector.parameters(), lr=2e-3, weight_decay=1e-4)
    idx_t, idx_p = torch.where(act_mask)
    n_act = int(idx_t.numel())
    final_loss = 0.0
    for step in range(warmup_steps):
        opt.zero_grad()
        ta, pa, tb, pb = sample_metric_pairs(act_mask, neuron_slot, 1024, device)
        Aa, Ba = A_fp[ta, pa], B_fp_bf16[ta, pa].float()
        Ab, Bb = A_fp[tb, pb], B_fp_bf16[tb, pb].float()
        za = projector(Aa, Ba)
        zb = projector(Ab, Bb)
        d_geom = torch.sqrt(projector.dist_sq(za, zb) + 1e-12)
        d_func = PartialParityProjector.func_distance(Aa, Ba, Ab, Bb, alpha_A=0.05, alpha_B=0.6)
        rad_band = (
            F.relu(projector.radius(za) - 1.7).square().mean()
            + F.relu(projector.radius(zb) - 1.7).square().mean()
        )
        loss = F.smooth_l1_loss(d_geom, 0.72 * d_func) + 0.5 * rad_band
        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())

    # Quick Gate-G2 verification on warmed projector
    with torch.no_grad():
        sel = torch.randint(0, n_act, (64,), device=device)
        ts, ps = idx_t[sel], idx_p[sel]
        As, Bs = A_fp[ts, ps], B_fp_bf16[ts, ps].float()
        z_pos = projector(As, Bs)
        z_neg = projector(As, -Bs)
        d_pol = float(torch.sqrt(projector.dist_sq(z_pos, z_neg) + 1e-12).max().item())
        z_shuf = projector(As[torch.arange(63, -1, -1, device=device)], Bs[torch.arange(63, -1, -1, device=device)])
        d_unrel = float(torch.sqrt(projector.dist_sq(z_pos, z_shuf) + 1e-12).mean().item())
    print(f"[Step0 Warmup] steps={warmup_steps} loss={final_loss:.4f} | d_pol={d_pol:.2e} | d_unrel={d_unrel:.3f}")
    assert d_pol < 1e-5, f"Gate-G2 polarity drift after warmup: {d_pol}"
    assert d_unrel > 0.70, f"Gate-G2 unrelated collapse after warmup: {d_unrel}"
    return final_loss


def warmup_ball_coverage(
    projector: PartialParityProjector,
    engine: CausalBallEngine,
    A_fp: torch.Tensor,
    B_fp_bf16: torch.Tensor,
    act_mask: torch.Tensor,
    pull_steps: int,
    device: torch.device,
) -> float:
    """Fast Step-0 orphan pull + metric anchor until >=98% active neurons reside inside causal balls."""
    opt = torch.optim.AdamW(
        [
            {"params": list(projector.parameters()), "lr": 1e-3, "weight_decay": 1e-4},
            {"params": list(engine.parameters()), "lr": 5e-3, "weight_decay": 1e-4},
        ]
    )
    idx_t, idx_p = torch.where(act_mask)
    n_act = int(idx_t.numel())
    zero_act_balls = torch.zeros((engine.U,), dtype=torch.bool, device=device)
    cov_frac = 0.0
    nnz_last = 0
    for st in range(pull_steps):
        opt.zero_grad()
        z_pts = project_all_points(projector, A_fp, B_fp_bf16)
        assign = engine.forward_assign(z_pts, act_mask, eval_mode=False)
        l_pull, _ = engine.compute_orphan_pull_loss(z_pts, assign, zero_act_balls)

        ta, pa, tb, pb = sample_metric_pairs(act_mask, engine.neuron_slot, 512, device)
        d_g = torch.sqrt(projector.dist_sq(z_pts[ta, pa], z_pts[tb, pb]) + 1e-12)
        d_f = PartialParityProjector.func_distance(
            A_fp[ta, pa], B_fp_bf16[ta, pa].float(), A_fp[tb, pb], B_fp_bf16[tb, pb].float(),
            alpha_A=0.05, alpha_B=0.6,
        )
        rad_band = (
            F.relu(projector.radius(z_pts[ta, pa]) - 1.7).square().mean()
            + F.relu(projector.radius(z_pts[tb, pb]) - 1.7).square().mean()
        )
        l_met = F.smooth_l1_loss(d_g, 0.72 * d_f) + 0.5 * rad_band
        loss = 2.0 * l_pull + 1.5 * l_met
        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(engine.parameters(), 2.0)
        opt.step()

        with torch.no_grad():
            cov_frac = 1.0 - float(assign["orphan_mask"][act_mask].float().mean().item())
            nnz_last = int(assign["edge_a"].numel())
        if cov_frac >= 0.985 and st >= 15:
            break

    with torch.no_grad():
        sel = torch.randint(0, n_act, (64,), device=device)
        ts, ps = idx_t[sel], idx_p[sel]
        As, Bs = A_fp[ts, ps], B_fp_bf16[ts, ps].float()
        z_pos = projector(As, Bs)
        z_neg = projector(As, -Bs)
        d_pol = float(torch.sqrt(projector.dist_sq(z_pos, z_neg) + 1e-12).max().item())
        z_shuf = projector(As[torch.arange(63, -1, -1, device=device)], Bs[torch.arange(63, -1, -1, device=device)])
        d_unrel = float(torch.sqrt(projector.dist_sq(z_pos, z_shuf) + 1e-12).mean().item())
    print(f"[Step0 Coverage] steps={st+1} cov_frac={cov_frac:.4f} nnz={nnz_last} | d_pol={d_pol:.2e} | d_unrel={d_unrel:.3f}")
    assert d_pol < 1e-5, f"Gate-G2 polarity drift after coverage align: {d_pol}"
    assert d_unrel > 0.70, f"Gate-G2 unrelated collapse after coverage align: {d_unrel}"
    return cov_frac


@torch.no_grad()
def init_balls_and_clt(
    engine: CausalBallEngine,
    clt: TwoTierSharedCLT,
    z_pts: torch.Tensor,
    act_mask: torch.Tensor,
    eta_flat: torch.Tensor,
    f_bar_out_bf16: torch.Tensor,
) -> None:
    """Energy-weighted k-means++ / farthest-point ball center initialization per layer."""
    for l in range(engine.L):
        slot_p = engine.neuron_slot == l
        m_t, m_p_rel = torch.where(act_mask[:, slot_p])
        if m_t.numel() == 0:
            continue
        m_p = torch.where(slot_p)[0][m_p_rel]
        z_l = z_pts[m_t, m_p]
        w_l = eta_flat[m_t, m_p].clamp_min(1e-8)
        u_l = torch.where(engine.birth_slot == l)[0]

        # Seed #0: max weighted energy neuron; remaining: greedy farthest weighted point in manifold
        chosen_z: List[torch.Tensor] = []
        idx0 = int(torch.argmax(w_l).item())
        chosen_z.append(z_l[idx0])
        min_d2 = engine.dist_sq(z_l, z_l[idx0].unsqueeze(0))

        for k in range(1, int(u_l.numel())):
            score = min_d2 * torch.sqrt(w_l)
            idx_k = int(torch.argmax(score).item())
            z_k = z_l[idx_k]
            chosen_z.append(z_k)
            d2_k = engine.dist_sq(z_l, z_k.unsqueeze(0))
            min_d2 = torch.minimum(min_d2, d2_k)

        for k, u_id_t in enumerate(u_l):
            u_id = int(u_id_t.item())
            z_pick = chosen_z[k]
            tan_pick = engine.log_o(z_pick)
            t_norm = tan_pick.norm().clamp_min(1e-8)
            engine.u_dir_raw.data[u_id] = tan_pick / t_norm
            r_target = t_norm.clamp(min=engine.r_safe + 0.05, max=1.9)
            delta = (r_target - engine.r_safe).clamp_min(1e-3)
            engine.u_rad_raw.data[u_id] = torch.log(torch.expm1(delta))

    engine.raw_rho.data.fill_(0.6)
    # Scale S_{t,u} to O(1) per layer while preserving exact S=0 and split invariance
    T_tasks = eta_flat.shape[0]
    for l in range(engine.L):
        slot_p = engine.neuron_slot == l
        l_flux_mean = (eta_flat[:, slot_p] * act_mask[:, slot_p].float()).sum() / float(T_tasks * engine.U_per_layer)
        clt.flux_scale[l] = l_flux_mean.clamp_min(1e-6)
    # Reasonable initial JumpReLU threshold & bias on centered cosine scale
    clt.b_enc.data.fill_(0.12)
    clt.log_theta.data.fill_(math.log(0.02))
    # Initialize canonical d0_bar from normalized average f_bar_out per layer
    for l in range(engine.L):
        slot_p = engine.neuron_slot == l
        f_l = f_bar_out_bf16[:, slot_p].float()
        f_mean = F.normalize(f_l.mean(dim=(0, 1)), dim=-1)
        u_l = torch.where(engine.birth_slot == l)[0]
        for k, u_id in enumerate(u_l.tolist()):
            noise = torch.randn_like(f_mean) * 0.05
            clt.d0_bar.data[u_id, l] = F.normalize(f_mean + noise, dim=-1) * 0.02


@torch.no_grad()
def run_live_causal_audit(
    wrapper: FrozenCLIPMLPWrapper,
    engine: CausalBallEngine,
    clt: TwoTierSharedCLT,
    drw: FactorizedFullRankDRW,
    z_pts: torch.Tensor,
    assign: dict,
    S: torch.Tensor,
    flux: torch.Tensor,
    eta_flat: torch.Tensor,
    R0_tilde: torch.Tensor,
    w0_raw: torch.Tensor,
    dW1_hat: torch.Tensor,
    db1_hat: torch.Tensor,
    dW2_hat: torch.Tensor,
    res_dW1: torch.Tensor,
    res_db1: torch.Tensor,
    res_dW2: torch.Tensor,
    dc_db2: torch.Tensor,
    hb4_probe: torch.Tensor,
    Q_vjp: torch.Tensor,
    act_dR_flat: Optional[torch.Tensor] = None,
    act_dW_out_flat: Optional[torch.Tensor] = None,
    max_abl_balls: int = 32,
) -> dict:
    """
    Measure online directed causal drop_{u->v}, keep_0(v), max-pooled [CLS] P_{u|v}, and Q_vjp S_func(u,v)
    over real 197-token ViT trajectories.
    """
    T, L = S.shape[0], engine.L
    U = engine.U
    birth = engine.birth_slot
    B = int(hb4_probe.shape[1])  # hb4_probe has shape [197, B, 768]

    # Run base (dW = 0) and clean student (dW_hat + res + dc) on probe batch
    out_0 = wrapper.forward_from_b5(hb4_probe, use_bf16=False, return_ln2=True)
    tok_idx_mid = torch.linspace(0, 196, 16, device=S.device).long()
    f_base_t = []
    f_clean_t = []
    feats_clean_t = []
    ln2_clean_t = []
    for t in range(T):
        dW1_full = dW1_hat[t] + res_dW1[t]
        db1_full = db1_hat[t] + res_db1[t]
        dW2_full = dW2_hat[t] + res_dW2[t]
        out_c = wrapper.forward_from_b5(hb4_probe, dW1_full, db1_full, dW2_full, dc_db2[t], use_bf16=False, return_ln2=True)
        feats_clean_t.append(out_c["feats"] @ Q_vjp)  # [B, 32]
        ln2_clean_t.append(out_c["ln2"])

        # Evaluate JumpReLU firing per ball on base h^0 and clean h^t across all 197 tokens
        fb0 = torch.zeros((U, B, 16), device=S.device)
        fbc = torch.zeros((U, B, 16), device=S.device)
        for u in range(U):
            bl = int(birth[u].item())
            if bl < L - 1:
                h0_u = out_0["ln2"][bl][:, tok_idx_mid].float()
                hc_u = out_c["ln2"][bl][:, tok_idx_mid].float()
            else:
                h0_u = out_0["ln2"][bl][:, 0:1].float()
                hc_u = out_c["ln2"][bl][:, 0:1].float()
            p0 = clt.encode_ball_act(h0_u, u, bl)
            pc = clt.encode_ball_act(hc_u, u, bl)
            if bl == L - 1:
                p0 = p0.expand(B, 16)
                pc = pc.expand(B, 16)
            fb0[u] = p0
            fbc[u] = pc
        f_base_t.append(fb0)
        f_clean_t.append(fbc)

    f0_stack = torch.stack(f_base_t, dim=0)  # [T, U, B, 16]
    fc_stack = torch.stack(f_clean_t, dim=0)  # [T, U, B, 16]
    feats_clean_stack = torch.stack(feats_clean_t, dim=0)  # [T, B, 32]

    act_tu = flux > 1e-4  # [T, U]
    # keep_0(v) on active samples A_v (weighted ONLY over tasks where ball v has flux > 1e-4)
    active_v = fc_stack > 0.0  # [T, U, B, 16]
    task_mask_v = act_tu.t().unsqueeze(-1).unsqueeze(-1)  # [U, T, 1, 1]
    has_task_v = act_tu.any(dim=0)  # [U]
    act_t_for_v = torch.where(has_task_v.view(U, 1, 1, 1), task_mask_v, torch.ones_like(task_mask_v))
    w_act_v = (active_v.permute(1, 0, 2, 3) & act_t_for_v).float()  # [U, T, B, 16]
    fc_perm = fc_stack.permute(1, 0, 2, 3)
    f0_perm = f0_stack.permute(1, 0, 2, 3)
    fc_abs_mean = (fc_perm * w_act_v).sum(dim=(1, 2, 3))
    keep0_num = (torch.minimum(fc_perm, f0_perm) * w_act_v).sum(dim=(1, 2, 3))
    keep_0 = keep0_num / fc_abs_mean.clamp_min(1e-8)
    has_act_v = w_act_v.any(dim=(1, 2, 3))

    # Task-matched full-image ViT attention co-occurrence P_{u|v} matrix [U, U]
    co_sum = torch.zeros((U, U), device=S.device)
    cnt_sum = torch.zeros((U, U), device=S.device)
    for t in range(T):
        a_tb = fc_stack[t] > 0.0  # [U, B, 16]
        a_cls = a_tb.any(dim=-1, keepdim=True).expand_as(a_tb).reshape(U, -1).float()
        a_fl = a_tb.reshape(U, -1).float()
        pair_t = (act_tu[t].unsqueeze(1) & act_tu[t].unsqueeze(0)).float()
        co_sum = co_sum + (a_cls @ a_fl.t()) * pair_t
        cnt_sum = cnt_sum + a_fl.sum(dim=-1).unsqueeze(0) * pair_t
    P_uv = co_sum / cnt_sum.clamp_min(1.0)

    # Balanced per-layer upstream candidate selection (birth < L - 1) with flux > 1e-4
    tot_flux = flux.sum(dim=0)
    per_l = max(2, max_abl_balls // max(1, L - 1))
    cand_parts = []
    for l_u in range(L - 1):
        c_l = torch.where((tot_flux > 1e-4) & (birth == l_u) & has_act_v)[0]
        if c_l.numel() > per_l:
            c_l = c_l[torch.argsort(tot_flux[c_l], descending=True)[:per_l]]
        if c_l.numel() > 0:
            cand_parts.append(c_l)
    cand_u = torch.cat(cand_parts, dim=0) if cand_parts else torch.empty(0, dtype=torch.long, device=S.device)

    drop_mat = torch.zeros((U, U), device=S.device)
    df_u_vecs = torch.zeros((U, T * B * 32), device=S.device)
    has_df = torch.zeros((U,), dtype=torch.bool, device=S.device)

    edge_t = assign["edge_t"]
    edge_p = assign["edge_p"]
    edge_u = assign["edge_u"]
    edge_a = assign["edge_a"]
    edge_sub = assign["edge_subphase"]

    for u_val in cand_u.tolist():
        S_ab = S.clone()
        S_ab[:, u_val] = 0.0
        dW1_ab, db1_ab, dW2_ab = drw.forward_decode(
            S_ab, edge_t, edge_p, edge_u, edge_a, edge_a, edge_sub, R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=edge_a, act_dR_flat=act_dR_flat, act_dW_out_flat=act_dW_out_flat, S_ref=S,
        )
        bu = int(birth[u_val].item())
        df_list = []
        v_mask = birth > bu
        v_indices = torch.where(v_mask & has_act_v & (tot_flux > 1e-4))[0]
        drop_u_num = torch.zeros((v_indices.numel(),), device=S.device)
        drop_u_den = torch.zeros((v_indices.numel(),), device=S.device)

        for t in range(T):
            if not bool(act_tu[t, u_val].item()):
                df_list.append(torch.zeros((B * 32,), device=S.device))
                continue
            out_ab = wrapper.forward_from_b5(
                hb4_probe,
                dW1_ab[t] + res_dW1[t],
                db1_ab[t] + res_db1[t],
                dW2_ab[t] + res_dW2[t],
                dc_db2[t],
                use_bf16=False,
                return_ln2=True,
            )
            df_t = (feats_clean_stack[t] - (out_ab["feats"] @ Q_vjp)).reshape(-1)
            df_list.append(df_t)
            for idx_k, v_val in enumerate(v_indices.tolist()):
                if not bool(act_tu[t, v_val].item()):
                    continue
                bv = int(birth[v_val].item())
                hv_ab = (out_ab["ln2"][bv][:, tok_idx_mid] if bv < L - 1 else out_ab["ln2"][bv][:, 0:1]).float()
                fv_ab = clt.encode_ball_act(hv_ab, v_val, bv)
                if bv == L - 1:
                    fv_ab = fv_ab.expand(B, 16)
                fc_v = fc_stack[t, v_val]
                act_tv = fc_v > 0.0
                if bool(act_tv.any().item()):
                    drop_u_num[idx_k] += (F.relu(fc_v - fv_ab) * act_tv.float()).sum()
                    drop_u_den[idx_k] += (fc_v * act_tv.float()).sum()
        df_u_vecs[u_val] = torch.cat(df_list, dim=0)
        has_df[u_val] = True
        if v_indices.numel() > 0:
            drop_mat[u_val, v_indices] = drop_u_num / drop_u_den.clamp_min(1e-8)

    # Also compute S_func cosine over Q_vjp downstream perturbations
    df_norm = F.normalize(df_u_vecs, dim=-1)
    S_func = (df_norm @ df_norm.t()).abs()

    # Select edges:
    # Strict causal L2 forest (single strongest parent per child) + non-contradictory cone & excl masks
    layer_ok = birth.unsqueeze(1) < birth.unsqueeze(0)
    both_act = (tot_flux > 1e-4).unsqueeze(1) & (tot_flux > 1e-4).unsqueeze(0) & has_act_v.unsqueeze(1) & has_act_v.unsqueeze(0)
    raw_l2_mask = layer_ok & both_act & (drop_mat >= 0.15) & (P_uv >= 0.35)

    l2_mask = torch.zeros_like(raw_l2_mask)
    for v_idx_i in range(U):
        if bool(raw_l2_mask[:, v_idx_i].any().item()):
            cand_p = torch.where(raw_l2_mask[:, v_idx_i])[0]
            best_p = cand_p[torch.argmax(drop_mat[cand_p, v_idx_i])]
            l2_mask[best_p, v_idx_i] = True

    cone_mask = l2_mask.clone()
    for v_idx_i in range(U):
        if not bool(l2_mask[:, v_idx_i].any().item()):
            raw_cone_cand = layer_ok[:, v_idx_i] & both_act[:, v_idx_i] & (drop_mat[:, v_idx_i] >= 0.07) & (P_uv[:, v_idx_i] >= 0.22)
            if bool(raw_cone_cand.any().item()):
                cand_p = torch.where(raw_cone_cand)[0]
                best_p = cand_p[torch.argmax(drop_mat[cand_p, v_idx_i])]
                if not bool(cone_mask[:, best_p].any().item()):
                    cone_mask[best_p, v_idx_i] = True

    u_l2, v_l2 = torch.where(l2_mask)
    u_c0, v_c0 = torch.where(cone_mask)

    # Strict L2 transitive closure (what Gate-G3 checks) vs buffer cone pairs
    reach_l2 = torch.zeros((U, U), dtype=torch.bool, device=S.device)
    if u_l2.numel() > 0:
        reach_l2[u_l2, v_l2] = True
        for _ in range(L):
            reach_l2 = reach_l2 | ((reach_l2.float() @ reach_l2.float()) > 0)
    u_l2_tc, v_l2_tc = torch.where(reach_l2)

    # Transitive closure of cone DAG (L2 + buffer edges)
    reach_c = torch.zeros((U, U), dtype=torch.bool, device=S.device)
    if u_c0.numel() > 0:
        reach_c[u_c0, v_c0] = True
        for _ in range(L):
            reach_c = reach_c | ((reach_c.float() @ reach_c.float()) > 0)
    u_cone, v_cone = torch.where(reach_c)
    u_cone_buf, v_cone_buf = torch.where(reach_c & (~reach_l2))

    l3_mask = layer_ok & both_act & (drop_mat >= 0.08) & (~l2_mask) & ((S_func < 0.40) | raw_l2_mask)
    excl_mask = both_act & (~reach_c) & (~l2_mask) & (P_uv < 0.05) & layer_ok

    u_l3, v_l3 = torch.where(l3_mask)
    u_ex, v_ex = torch.where(excl_mask)
    if u_ex.numel() > 256:
        perm = torch.randperm(u_ex.numel(), device=S.device)[:256]
        u_ex, v_ex = u_ex[perm], v_ex[perm]

    root_mask = (tot_flux > 1e-4) & has_act_v & (keep_0 >= 0.85)
    if v_cone.numel() > 0:
        root_mask = root_mask.clone()
        root_mask[v_cone] = False
    return {
        "u_l2": u_l2,
        "v_l2": v_l2,
        "u_l2_tc": u_l2_tc,
        "v_l2_tc": v_l2_tc,
        "u_cone": u_cone,
        "v_cone": v_cone,
        "u_cone_buf": u_cone_buf,
        "v_cone_buf": v_cone_buf,
        "u_l3": u_l3,
        "v_l3": v_l3,
        "u_ex": u_ex,
        "v_ex": v_ex,
        "root_mask": root_mask,
        "keep_0": keep_0,
        "drop_mat": drop_mat,
        "P_uv": P_uv,
        "S_func": S_func,
        "n_l2": int(u_l2.numel()),
        "n_root": int(root_mask.sum().item()),
        "max_drop": float(drop_mat.max().item()) if drop_mat.numel() > 0 else 0.0,
        "max_keep0": float(keep_0[has_act_v].max().item()) if bool(has_act_v.any().item()) else 0.0,
    }


def stage3_lite_closed_form_weights(
    engine: CausalBallEngine,
    S: torch.Tensor,
    flux: torch.Tensor,
    polarity: torch.Tensor,
    assign: dict,
    eta_flat: torch.Tensor,
    u_l2: torch.Tensor,
    v_l2: torch.Tensor,
    beta_conf: float = 0.5,
    subset_tasks: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Deterministic Stage 3-Lite merge arithmetic usable BOTH in Stage-2 L_compose and final Gate-G5 export.
    Returns (S_weighted_sum [1, U, 64] if collapsed or per-edge weights):
      Actually returns (S_scaled [T_sub, U, 64], edge_a_r [N_sub], edge_a_w [N_sub], slot_disp [P]).
    """
    device = S.device
    T_all, U, _ = S.shape
    if subset_tasks is None:
        t_sel = list(range(T_all))
    else:
        t_sel = list(subset_tasks)
    T_sub = len(t_sel)
    t_tensor = torch.tensor(t_sel, dtype=torch.long, device=device)

    z_pts = assign["z_pts"] if "z_pts" in assign else None
    slot_disp = assign["slot_dispersion"]  # [P]
    g_p = torch.exp(-beta_conf * slot_disp)  # [P]

    flux_sub = flux[t_tensor]  # [T_sub, U]
    pol_sub = polarity[t_tensor]  # [T_sub, U]
    act_tu = flux_sub > 1e-4  # [T_sub, U]
    n_act_u = act_tu.sum(dim=0)  # [U]

    # T1/T2/T4 ball coefficient w_{t,u}
    flux_sum = (flux_sub * act_tu.float()).sum(dim=0).clamp_min(1e-12)  # [U]
    w_tu = torch.where(
        n_act_u.unsqueeze(0) <= 1,
        act_tu.float(),
        (flux_sub * act_tu.float()) / flux_sum.unsqueeze(0),
    )

    # T3 parent net-flux ratio scaling on L2 children
    gamma_par = torch.ones((T_sub, U), device=device)
    if u_l2.numel() > 0:
        for u_par, v_ch in zip(u_l2.tolist(), v_l2.tolist()):
            if int(n_act_u[v_ch].item()) == 1:
                t_ch = int(torch.where(act_tu[:, v_ch])[0][0].item())
                net_par = (w_tu[:, u_par] * pol_sub[:, u_par] * flux_sub[:, u_par]).sum().abs()
                indiv_par = (pol_sub[t_ch, u_par] * flux_sub[t_ch, u_par]).abs().clamp_min(1e-8)
                gamma_par[t_ch, v_ch] = (net_par / indiv_par).clamp(0.25, 1.0)

    S_scaled = (w_tu * gamma_par).unsqueeze(-1) * S[t_tensor]  # [T_sub, U, 64]

    # Filter edges to t_sel and compute write-only sibling compensation c_{t,l,u}
    edge_t = assign["edge_t"]
    edge_p = assign["edge_p"]
    edge_u = assign["edge_u"]
    edge_a = assign["edge_a"]

    # Map original edge_t -> subset index (or -1)
    t_map = torch.full((T_all,), -1, dtype=torch.long, device=device)
    for new_i, old_t in enumerate(t_sel):
        t_map[old_t] = new_i
    sub_mask = t_map[edge_t] >= 0
    et_sub = t_map[edge_t[sub_mask]]
    ep_sub = edge_p[sub_mask]
    eu_sub = edge_u[sub_mask]
    ea_sub = edge_a[sub_mask]
    esub_sub = assign["edge_subphase"][sub_mask]

    # c_{t,l,u} = sum_j a*eta / (sum_j a*g*eta) per (t_sub, layer, u)
    el_sub = engine.neuron_slot[ep_sub]
    eta_e = eta_flat[t_tensor[et_sub], ep_sub]
    g_e = g_p[ep_sub]
    tlu_idx = (et_sub * engine.L + el_sub) * U + eu_sub
    n_tlu = T_sub * engine.L * U
    num_c = torch.zeros((n_tlu,), device=device)
    den_c = torch.zeros((n_tlu,), device=device)
    num_c.index_add_(0, tlu_idx, ea_sub * eta_e)
    den_c.index_add_(0, tlu_idx, ea_sub * g_e * eta_e)
    c_tlu = (num_c / den_c.clamp_min(1e-12)).clamp(1.0, 2.0)
    c_e = torch.where(num_c[tlu_idx] > 1e-12, c_tlu[tlu_idx], torch.ones_like(ea_sub))

    edge_a_r = ea_sub * g_e
    edge_a_w = c_e * ea_sub * g_e
    return S_scaled, et_sub, ep_sub, eu_sub, edge_a_r, edge_a_w, esub_sub, slot_disp, w_tu, gamma_par, ea_sub


def train_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", type=str, default="lorentz", choices=["lorentz", "euclidean"])
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--phase0_dir", type=str, default="/root/autodl-tmp/mhron_v40/phase0")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--stage1_steps", type=int, default=300)
    parser.add_argument("--bs_shared", type=int, default=24)
    parser.add_argument("--bs_focus", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.steps = 30
        args.stage1_steps = 10
        args.bs_shared = 12
        args.bs_focus = 12

    warmup_steps = 15 if args.smoke else 150
    pull_steps = 80 if args.smoke else 150
    causal_every = 10 if args.smoke else 100
    reseed_every = 10 if args.smoke else 100

    torch.manual_seed(args.seed)
    disable_tf32()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== MHRON 4.0 Training ({args.geometry}, steps={args.steps}, save={args.save_dir}) ===")
    cache = torch.load(os.path.join(args.phase0_dir, "offline_cache.pt"), map_location="cpu", weights_only=False)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, tuple(cache["block_indices"])).to(device)
    val_ds = load_val_datasets(enc.val_preprocess, TASKS_3, batch_size=64, num_workers=4)
    train_pools = build_focus_train_cycles(val_ds, args.seed, max_per_task=(256 if args.smoke else 4096))

    # Load base params + 3 pure experts
    base = wrapper.get_base_mlp_params(device=device)
    W1_0, b1_0, W2_0, b2_0, ls2 = base["W1"], base["b1"], base["W2"], base["b2"], base["ls2"]
    R0_tilde = torch.cat([W1_0, b1_0.unsqueeze(-1)], dim=-1)  # [8, 3072, 769]
    w0_raw = W2_0  # [8, 768, 3072]
    w0_eff = W2_0.permute(0, 2, 1) * ls2.unsqueeze(1)  # [8, 3072, 768]

    exp_dW1, exp_db1, exp_dW2, exp_db2 = [], [], [], []
    for task in TASKS_3:
        ckpt = torch.load(
            os.path.join(args.phase0_dir, "experts", f"{task}_mlp_b5_b12.pt"),
            map_location=device,
            weights_only=False,
        )
        d = ckpt["deltas"]
        exp_dW1.append(d["dW1"].float().to(device))
        exp_db1.append(d["db1"].float().to(device))
        exp_dW2.append(d["dW2"].float().to(device))
        exp_db2.append(d["db2"].float().to(device))
    exp_dW1 = torch.stack(exp_dW1, dim=0)
    exp_db1 = torch.stack(exp_db1, dim=0)
    exp_dW2 = torch.stack(exp_dW2, dim=0)
    exp_db2 = torch.stack(exp_db2, dim=0)

    res_dW1 = cache["res_dW1"].float().to(device)
    res_db1 = cache["res_db1"].float().to(device)
    res_dW2 = cache["res_dW2"].float().to(device)
    dc_db2 = cache["dc_db2"].float().to(device)

    act_dW1 = exp_dW1 - res_dW1
    act_db1 = exp_db1 - res_db1
    act_dW2 = exp_dW2 - res_dW2
    dw_eff = exp_dW2.permute(0, 1, 3, 2) * ls2.unsqueeze(0).unsqueeze(2)
    db2_eff = exp_db2 * ls2.unsqueeze(0)

    T, L = len(TASKS_3), len(cache["block_indices"])
    dR_flat = torch.cat([act_dW1, act_db1.unsqueeze(-1)], dim=-1).reshape(T, L * 3072, 769)
    dW_out_flat = act_dW2.permute(0, 1, 3, 2).reshape(T, L * 3072, 768)

    A_fp = cache["A_fp"].float().to(device)
    B_fp_bf16 = cache["B_fp"].to(device)  # keep BF16 on GPU (882 MiB)
    f_bar_out = cache["f_bar_out"].to(device)
    act_mask = cache["act_mask"].to(device)
    A_rms = torch.sqrt((A_fp[act_mask] ** 2).mean(dim=0)).clamp_min(1e-3)
    A_fp = A_fp / A_rms
    eta_flat = cache["eta_flat"].float().to(device)
    E_flat = cache["E_flat"].float().to(device)
    Sigma_in_sqrt = compute_sigma_sqrt(cache["Sigma_in"].to(device))
    Q_vjp = cache["Q_vjp"].float().to(device)
    dom_sh = cache["dom_sh"].to(device)
    H0_mid = [h for h in cache["H0_mid"]]  # CPU BF16
    H0_last = cache["H0_last"]  # CPU BF16
    sh_dom_idx = [torch.where(dom_sh.cpu() == t)[0] for t in range(T)]

    # Target Frobenius norms for normalized losses
    act_dR_t = torch.cat([act_dW1, act_db1.unsqueeze(-1)], dim=-1)
    r_sig_ref = (torch.einsum("tlij,ljk->tlik", act_dR_t, Sigma_in_sqrt) ** 2).sum().detach().clamp_min(1e-6)
    w_ref = (act_dW2 ** 2).sum().detach().clamp_min(1e-6)

    # Instantiate 4 core models
    projector = PartialParityProjector(geometry=args.geometry).to(device)
    engine = CausalBallEngine(geometry=args.geometry).to(device)
    clt = TwoTierSharedCLT(num_tasks=T, num_layers=L, u_per_layer=48, r_u=32, state_dim=64).to(device)
    drw = FactorizedFullRankDRW(cache["V_in_list"], cache["V_out_list"], num_balls=engine.U, num_tasks=T).to(device)

    # Step 0 Smart Init + >=98% Ball Coverage Alignment
    warmup_projector_metric(projector, A_fp, B_fp_bf16, act_mask, engine.neuron_slot, warmup_steps, device)
    with torch.no_grad():
        z_init = project_all_points(projector, A_fp, B_fp_bf16)
    init_balls_and_clt(engine, clt, z_init, act_mask, eta_flat, f_bar_out)
    with torch.no_grad():
        h_means = [H0_mid[l].float().mean(dim=(0, 1)) for l in range(L - 1)] + [H0_last.float().mean(dim=(0, 1))]
        clt.h_mean.copy_(torch.stack(h_means, dim=0).to(device))
    warmup_ball_coverage(projector, engine, A_fp, B_fp_bf16, act_mask, pull_steps, device)
    with torch.no_grad():
        z_post = project_all_points(projector, A_fp, B_fp_bf16)
        as_post = engine.forward_assign(z_post, act_mask, eval_mode=True)
        _, fl_post, _ = clt.compute_states(
            as_post["edge_t"], as_post["edge_p"], as_post["edge_u"], as_post["edge_a"],
            eta_flat, dR_flat, dW_out_flat, f_bar_out, engine.neuron_slot,
        )
        for l in range(L):
            fl_l = fl_post[:, engine.birth_slot == l]
            nz_l = fl_l[fl_l > 1e-4]
            if nz_l.numel() > 0:
                clt.flux_scale[l] = (nz_l.mean() * 1.5).clamp_min(1e-5)

    proj_params = list(projector.parameters())
    eng_params = list(engine.parameters())
    theta_params = [clt.log_theta]
    clt_other_params = [p for n, p in clt.named_parameters() if n != "log_theta"]
    drw_basis_params = list(drw.B_r.parameters()) + list(drw.B_w.parameters())
    drw_net_params = [
        p for n, p in drw.named_parameters() if not (n.startswith("B_r.") or n.startswith("B_w."))
    ]
    opt = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": 8e-4, "weight_decay": 1e-4},
            {"params": eng_params, "lr": 4.0e-3, "weight_decay": 1e-4},
            {"params": theta_params, "lr": 2e-4, "weight_decay": 0.0},
            {"params": clt_other_params, "lr": 5e-3, "weight_decay": 1e-5},
            {"params": drw_basis_params, "lr": 5e-4, "weight_decay": 1e-5},
            {"params": drw_net_params, "lr": 1e-3, "weight_decay": 1e-5},
        ]
    )
    lr_cos_03 = lambda st: 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(st, args.steps) / float(max(1, args.steps))))
    lr_cos_70 = lambda st: 0.70 + 0.30 * 0.5 * (1.0 + math.cos(math.pi * min(st, args.steps) / float(max(1, args.steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=[lr_cos_70, lr_cos_70, lr_cos_03, lr_cos_03, lr_cos_03, lr_cos_03],
    )
    protect_steps = args.stage1_steps

    # Cached causal DAG tensors updated every causal_every steps in Stage 2
    causal_state = {
        "u_cone": torch.empty(0, dtype=torch.long, device=device),
        "v_cone": torch.empty(0, dtype=torch.long, device=device),
        "u_l2": torch.empty(0, dtype=torch.long, device=device),
        "v_l2": torch.empty(0, dtype=torch.long, device=device),
        "u_l2_tc": torch.empty(0, dtype=torch.long, device=device),
        "v_l2_tc": torch.empty(0, dtype=torch.long, device=device),
        "u_cone_buf": torch.empty(0, dtype=torch.long, device=device),
        "v_cone_buf": torch.empty(0, dtype=torch.long, device=device),
        "u_l3": torch.empty(0, dtype=torch.long, device=device),
        "v_l3": torch.empty(0, dtype=torch.long, device=device),
        "u_ex": torch.empty(0, dtype=torch.long, device=device),
        "v_ex": torch.empty(0, dtype=torch.long, device=device),
        "root_mask": torch.zeros(engine.U, dtype=torch.bool, device=device),
        "keep_0": torch.zeros(engine.U, device=device),
        "n_l2": 0,
        "n_root": 0,
        "max_drop": 0.0,
        "max_keep0": 0.0,
    }
    hb4_probe = None

    @torch.no_grad()
    def _run_eval_mode_audit(max_abl: int) -> dict:
        z_ev = project_all_points(projector, A_fp, B_fp_bf16)
        as_ev = engine.forward_assign(z_ev, act_mask, eval_mode=True)
        S_ev, fl_ev, _ = clt.compute_states(
            as_ev["edge_t"], as_ev["edge_p"], as_ev["edge_u"], as_ev["edge_a"],
            eta_flat, dR_flat, dW_out_flat, f_bar_out, engine.neuron_slot,
        )
        dw1_ev, db1_ev, dw2_ev = drw.forward_decode(
            S_ev, as_ev["edge_t"], as_ev["edge_p"], as_ev["edge_u"],
            as_ev["edge_a"], as_ev["edge_a"], as_ev["edge_subphase"],
            R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=as_ev["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S_ev,
        )
        return run_live_causal_audit(
            wrapper, engine, clt, drw, z_ev, as_ev, S_ev, fl_ev,
            eta_flat, R0_tilde, w0_raw, dw1_ev, db1_ev, dw2_ev,
            res_dW1, res_db1, res_dW2, dc_db2, hb4_probe, Q_vjp,
            act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat,
            max_abl_balls=max_abl,
        )

    freeze_enc_step = int(0.65 * args.steps)
    compose_start = int(0.65 * args.steps)
    compose_end = int(0.88 * args.steps)
    eval_audit_steps = (
        {freeze_enc_step, int(0.85 * args.steps)}
        if args.smoke
        else {
            freeze_enc_step,
            int(0.75 * args.steps),
            int(0.88 * args.steps),
            int(0.93 * args.steps),
        }
    )

    idx_act_t, idx_act_p = torch.where(act_mask)
    n_act_all = int(idx_act_t.numel())
    history: List[dict] = []
    t_start = time.time()

    for step in range(args.steps):
        opt.zero_grad()
        in_stage2 = step >= args.stage1_steps
        in_compose = (step >= compose_start) and (step < compose_end)
        in_distill = step >= compose_start

        # 1. Sample B_focus trajectories online (197 tokens full attention)
        imgs_fc_list, _ = sample_focus_batches(train_pools, args.bs_focus, device)
        hb4_list, h_fc_list, f_fc_list, logits_tch_list = [], [], [], []
        with torch.no_grad():
            for t in range(T):
                hb4_t = wrapper.extract_b4(imgs_fc_list[t], use_bf16=True).float()
                out_t = wrapper.forward_from_b5(
                    hb4_t, exp_dW1[t], exp_db1[t], exp_dW2[t], exp_db2[t], use_bf16=True, return_ln2=True
                )
                hb4_list.append(hb4_t)
                logits_tch_list.append(heads[TASKS_3[t]](out_t["feats"]))
                h_sel_t, f_tgt_t = select_focus_tokens(
                    wrapper, out_t["ln2"], exp_dW1[t], exp_db1[t], exp_dW2[t], exp_db2[t],
                    W1_0, b1_0, w0_eff, dw_eff[t], db2_eff[t],
                )
                h_fc_list.append(h_sel_t)
                f_fc_list.append(f_tgt_t)
            if hb4_probe is None:
                # 12 balanced images (4 per task) as fixed causal probe hb4
                hb4_probe = torch.cat([hb4_list[t][:, :4] for t in range(T)], dim=1).detach()

        # 2. Forward Geometry, Causal Ball Assignment & Signed State S_{t,u}
        z_pts = project_all_points(projector, A_fp, B_fp_bf16)
        assign = engine.forward_assign(z_pts, act_mask, eval_mode=False)
        ea_for_state = assign["edge_a"].detach()
        S, flux, polarity = clt.compute_states(
            assign["edge_t"], assign["edge_p"], assign["edge_u"], ea_for_state,
            eta_flat, dR_flat, dW_out_flat, f_bar_out, engine.neuron_slot,
        )
        drw.S_ref.copy_(S.detach())
        active_ball_mask = flux.sum(dim=0) > 1e-4

        # 3. Orphan pull & lightweight functional distance anchor
        l_pull, far_orphan_mask = engine.compute_orphan_pull_loss(z_pts, assign, active_ball_mask)
        ta, pa, tb, pb = sample_metric_pairs(act_mask, engine.neuron_slot, 512, device)
        d_g = torch.sqrt(projector.dist_sq(z_pts[ta, pa], z_pts[tb, pb]) + 1e-12)
        d_f = PartialParityProjector.func_distance(
            A_fp[ta, pa], B_fp_bf16[ta, pa].float(), A_fp[tb, pb], B_fp_bf16[tb, pb].float(),
            alpha_A=0.05, alpha_B=0.6,
        )
        rad_band = (
            F.relu(projector.radius(z_pts[ta, pa]) - 3.0).square().mean()
            + F.relu(projector.radius(z_pts[tb, pb]) - 3.0).square().mean()
        )
        l_metric = F.smooth_l1_loss(d_g, 0.72 * d_f) + 0.5 * rad_band

        # 4. Two-tier online B_focus CLT reconstruction + L_L0 + L_cap-pure
        M_gates = clt.get_hard_concrete_gates(engine.birth_slot, eval_mode=False)
        mods = clt.gamma_mod(S).view(T, engine.U, L, 1 + clt.r_u)
        alphas = mods[..., 0]
        gammas = mods[..., 1:]

        l_recon_fc = z_pts.sum() * 0.0
        l_l0 = z_pts.sum() * 0.0
        l_revive_fc = z_pts.sum() * 0.0
        clt_out_fc_all = []
        for t in range(T):
            out_clt = clt_forward_task(
                clt, h_fc_list[t], M_gates[t], alphas[t], gammas[t], engine.birth_slot, engine.tier
            )
            clt_out_fc_all.append(out_clt)
            l_l0 = l_l0 + (2e-4 * out_clt["l0_t1"] + 4e-4 * out_clt["l0_t2"]) / float(T)
            l_revive_fc = l_revive_fc + out_clt["revive_loss"] / float(T)
            for l in range(L):
                tgt = f_fc_list[t][l]
                tgt_e = (tgt * tgt).mean().detach().clamp_min(1e-4)
                p_o = out_clt["persist_out"][l]
                t1_o = out_clt["t1_out"][l]
                t2_o = out_clt["t2_out"][l]
                full_pred = p_o + t1_o + t2_o
                r_layer = tgt - p_o.detach()
                r_1 = r_layer - t1_o.detach()
                l_full = F.mse_loss(full_pred, tgt) / tgt_e
                l_t1 = F.mse_loss(t1_o, r_layer) / tgt_e
                l_t2 = F.mse_loss(t2_o, r_1) / tgt_e
                l_recon_fc = l_recon_fc + (l_full + 0.25 * l_t1 + 0.25 * l_t2) / float(T * L)
        l0_ramp = min(1.0, float(step) / float(max(1, args.stage1_steps)))
        l_l0 = l0_ramp * (l_l0 + 5e-4 * M_gates.mean())

        # L_cap-pure: sample up to 12 active (t, l, u) balls and supervise pure ball-tuple delta
        l_cap_pure = z_pts.sum() * 0.0
        n_cap = 0
        edge_slot = engine.neuron_slot[assign["edge_p"]]
        for _ in range(12):
            if assign["edge_a"].numel() == 0:
                break
            e_pick = int(torch.randint(0, int(assign["edge_a"].numel()), (1,), device=device).item())
            t_p = int(assign["edge_t"][e_pick].item())
            l_p = int(edge_slot[e_pick].item())
            u_p = int(assign["edge_u"][e_pick].item())
            if float(M_gates[t_p, l_p, u_p].item()) < 0.05:
                continue
            m_tu = (assign["edge_t"] == t_p) & (edge_slot == l_p) & (assign["edge_u"] == u_p)
            idx_i = assign["edge_p"][m_tu] - l_p * 3072
            w_iu = assign["edge_a"][m_tu].detach()
            h_l = h_fc_list[t_p][l_p].reshape(-1, 768)
            gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l_p]].mlp.gelu
            with torch.no_grad():
                a0_sub = gelu_fn(F.linear(h_l, W1_0[l_p, idx_i], b1_0[l_p, idx_i]))
                at_sub = gelu_fn(
                    F.linear(h_l, W1_0[l_p, idx_i] + act_dW1[t_p, l_p, idx_i], b1_0[l_p, idx_i] + act_db1[t_p, l_p, idx_i])
                )
                w0_sub = W2_0[l_p, :, idx_i].t() * ls2[l_p].unsqueeze(0)
                dw_sub = act_dW2[t_p, l_p, :, idx_i].t() * ls2[l_p].unsqueeze(0)
            f_true_u = ((at_sub - a0_sub) * w_iu.unsqueeze(0)) @ w0_sub + (at_sub * w_iu.unsqueeze(0)) @ dw_sub
            f_true_u = f_true_u.view_as(h_fc_list[t_p][l_p])

            bl_u = int(engine.birth_slot[u_p].item())
            rel_u = int((torch.where(engine.birth_slot == bl_u)[0] == u_p).nonzero(as_tuple=True)[0].item())
            f_u_act = clt_out_fc_all[t_p]["f_by_birth"][bl_u][..., rel_u]
            if l_p == L - 1 and bl_u < L - 1:
                f_u_act = f_u_act[:, 0:1]
            f_hat_u = clt.decode_single_ball(
                h_fc_list[t_p][l_p], f_u_act, M_gates, alphas, gammas, l_p, u_p
            )[t_p]
            e_slot_u = (f_true_u.detach() ** 2).mean().clamp_min(1e-4)
            w_slot = (E_flat[t_p, l_p * 3072 + idx_i].sum() / (E_flat[t_p, l_p * 3072 : (l_p + 1) * 3072].sum() + 1e-8)).detach()
            l_cap_pure = l_cap_pure + w_slot * F.mse_loss(f_hat_u, f_true_u) / e_slot_u
            n_cap += 1
        if n_cap > 0:
            l_cap_pure = l_cap_pure / float(n_cap)

        # 5. DRW static decode + L_param (Sigma_in weighted) + L_rand-fold (QuickGELU real MLP)
        dW1_hat, db1_hat, dW2_hat = drw.forward_decode(
            S.detach(), assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"].detach(), assign["edge_a"].detach(), assign["edge_subphase"].detach(),
            R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=assign["edge_a"].detach(), act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S.detach(),
        )
        dR_hat = torch.cat([dW1_hat, db1_hat.unsqueeze(-1)], dim=-1)
        diff_R = dR_hat - act_dR_t
        diff_R_sig = torch.einsum("tlij,ljk->tlik", diff_R, Sigma_in_sqrt)
        l_param = (diff_R_sig ** 2).sum() / r_sig_ref + 0.5 * ((dW2_hat - act_dW2) ** 2).sum() / w_ref

        lam_u = torch.empty((engine.U,), device=device).uniform_(0.0, 1.5)
        rand_layers = torch.randperm(L)[:4].tolist()
        dW1_lam, db1_lam, dW2_lam = drw.forward_decode(
            S.detach(), assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"].detach(), assign["edge_a"].detach(), assign["edge_subphase"].detach(),
            R0_tilde, w0_raw, engine.neuron_slot, lambda_u=lam_u, layers_subset=rand_layers,
            edge_a_base=assign["edge_a"].detach(), act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S.detach(),
        )
        with torch.no_grad():
            tp_all_rf = assign["edge_t"] * (L * 3072) + assign["edge_p"]
            a_sum_rf = torch.zeros((T * L * 3072,), dtype=torch.float32, device=device)
            a_sum_rf.index_add_(0, tp_all_rf, assign["edge_a"].detach())
            a_norm_rf = assign["edge_a"].detach() / a_sum_rf[tp_all_rf].clamp_min(1e-12)
            lam_bar_rf = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
            lam_bar_rf.view(-1).index_add_(0, tp_all_rf, lam_u[assign["edge_u"]] * a_norm_rf)

        l_rand_fold = z_pts.sum() * 0.0
        for t in range(T):
            for l in rand_layers:
                y_real = wrapper.local_rw_delta_layer(
                    l, h_fc_list[t][l], dW1_lam[t, l], db1_lam[t, l], dW2_lam[t, l], torch.zeros(768, device=device)
                )
                with torch.no_grad():
                    h_l = h_fc_list[t][l]
                    gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l]].mlp.gelu
                    a0_rf = gelu_fn(F.linear(h_l, W1_0[l], b1_0[l]))
                    at_rf = gelu_fn(F.linear(h_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                    w_l = lam_bar_rf[t, l].view(1, 1, 3072)
                    y_tup_lin = ((at_rf - a0_rf) * w_l) @ w0_eff[l] + (at_rf * w_l) @ (act_dW2[t, l].t() * ls2[l].unsqueeze(0))
                ref_e = (y_tup_lin ** 2).mean().clamp_min(1e-4)
                l_rand_fold = l_rand_fold + F.mse_loss(y_real, y_tup_lin) / (ref_e * T * len(rand_layers))

        if assign["edge_a"].numel() > 0:
            is_cone_u = torch.zeros((engine.U,), dtype=torch.bool, device=device)
            is_l2_u = torch.zeros((engine.U,), dtype=torch.bool, device=device)
            if in_stage2 and causal_state["u_cone"].numel() > 0:
                is_cone_u[causal_state["u_cone"]] = True
                is_cone_u[causal_state["v_cone"]] = True
            if in_stage2 and causal_state["u_l2_tc"].numel() > 0:
                is_l2_u[causal_state["u_l2_tc"]] = True
                is_l2_u[causal_state["v_l2_tc"]] = True
            eu_e = assign["edge_u"]
            u_cent_live = assign["u_centers"][eu_e]
            u_cent_tgt = torch.where(is_cone_u[eu_e].unsqueeze(-1), u_cent_live.detach(), u_cent_live)
            d2_coh = engine.dist_sq(z_pts[assign["edge_t"], assign["edge_p"]], u_cent_tgt)
            d_edge = torch.sqrt(d2_coh + 1e-12)
            rho_e = assign["rho_u"][eu_e].detach()
            coh_w = torch.where(is_l2_u[eu_e], 4.0, torch.where(is_cone_u[eu_e], 2.0, 1.0)) * assign["edge_a"].detach()
            tgt_frac = torch.where(is_l2_u[eu_e], 0.50, 0.65)
            l_cohesion = (coh_w * F.relu(d_edge - tgt_frac * rho_e).square()).mean()
        else:
            l_cohesion = z_pts.sum() * 0.0

        l_cov_keep = F.relu(0.5 - assign["tilde_a"].sum(dim=-1)[act_mask]).square().mean()

        l_rho_reg = (
            0.5 * F.relu(assign["rho_u"] - 0.28).square().mean()
            + 0.3 * F.relu(assign["tilde_a"].sum(dim=-1) - 1.8).square().mean()
        )
        loss = (
            2.0 * l_recon_fc
            + 1.5 * l_cap_pure
            + 10.0 * l_rand_fold
            + 8.0 * l_param
            + 0.25 * l_metric
            + 3.0 * l_pull
            + 2.5 * l_cohesion
            + 8.0 * l_cov_keep
            + l_rho_reg
            + 1.0 * l_l0
            + (0.5 if step < freeze_enc_step else 0.0) * l_revive_fc
        )

        # 6. Stage 2 additions: B_shared + co-dir + reseed + Live Causal Cone + Distill/Compose
        l_sh_val = 0.0
        sh_fvu_val = 0.0
        l_cone_val = 0.0
        raw_cone_val = 0.0
        cone_viol_val = 0.0
        l_comp_val = 0.0
        if in_stage2:
            n_per_d = max(1, args.bs_shared // T)
            sh_idx = torch.cat([
                sh_dom_idx[t][torch.randint(0, int(sh_dom_idx[t].numel()), (n_per_d,))]
                for t in range(T)
            ], dim=0)
            h_sh_batch = [H0_mid[l][sh_idx].float().to(device) for l in range(L - 1)] + [H0_last[sh_idx].float().to(device)]
            out_sh = clt.forward_activations(h_sh_batch, S, engine.birth_slot, engine.tier, eval_mode=False)

            l_recon_sh = z_pts.sum() * 0.0
            sh_mse_tot = z_pts.sum() * 0.0
            sh_var_tot = z_pts.sum() * 0.0
            for l in range(L):
                h_l = h_sh_batch[l]
                gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l]].mlp.gelu
                a0_sh = gelu_fn(F.linear(h_l, W1_0[l], b1_0[l]))
                for t in range(T):
                    with torch.no_grad():
                        at_sh = gelu_fn(F.linear(h_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                        tgt_sh = (at_sh - a0_sh) @ w0_eff[l] + at_sh @ (act_dW2[t, l].t() * ls2[l].unsqueeze(0))
                    tgt_e = (tgt_sh ** 2).mean().clamp_min(1e-4)
                    p_o = out_sh["persist_out"][l][t]
                    t1_o = out_sh["t1_out"][l][t]
                    t2_o = out_sh["t2_out"][l][t]
                    pred_sh = p_o + t1_o + t2_o
                    sh_mse_tot = sh_mse_tot + ((pred_sh - tgt_sh) ** 2).sum()
                    sh_var_tot = sh_var_tot + (tgt_sh ** 2).sum().detach()
                    r_layer = tgt_sh - p_o.detach()
                    r_1 = r_layer - t1_o.detach()
                    l_recon_sh = l_recon_sh + (
                        F.mse_loss(pred_sh, tgt_sh)
                        + 0.25 * F.mse_loss(t1_o, r_layer)
                        + 0.25 * F.mse_loss(t2_o, r_1)
                    ) / (tgt_e * T * L)
            sh_fvu = sh_mse_tot / sh_var_tot.clamp_min(1e-6)
            sh_fvu_val = float(sh_fvu.item())
            l_recon_sh = l_recon_sh + 4.0 * sh_fvu

            l_sh_total = (
                l_recon_sh
                + l0_ramp * (2e-4 * out_sh["l0_t1"] + 4e-4 * out_sh["l0_t2"])
                + (0.5 if step < freeze_enc_step else 0.0) * out_sh["revive_loss"]
                + 0.02 * out_sh["co_dir_loss"]
            )
            l_sh_val = float(l_sh_total.item())
            sh_ramp = min(1.0, float(step - args.stage1_steps + 1) / float(5 if args.smoke else 50))
            loss = loss + (5.0 * sh_ramp) * l_sh_total

            # Periodic live causal DAG audit (early training uses train assign; locked steps use eval_mode=True)
            if step in eval_audit_steps:
                causal_state = _run_eval_mode_audit(14 if args.smoke else 200)
            elif (step == args.stage1_steps or (step - args.stage1_steps) % causal_every == 0) and step < freeze_enc_step:
                causal_state = run_live_causal_audit(
                    wrapper, engine, clt, drw, z_pts.detach(), assign, S.detach(), flux.detach(),
                    eta_flat, R0_tilde, w0_raw, dW1_hat.detach(), db1_hat.detach(), dW2_hat.detach(),
                    res_dW1, res_db1, res_dW2, dc_db2, hb4_probe, Q_vjp,
                    act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat,
                    max_abl_balls=(14 if args.smoke else 70),
                )

            # Differentiable cone + root + exclusion + dual port dependency losses
            u_centers, r_u, rho_u, z_R, z_W = assign["u_centers"], assign["r_u"], assign["rho_u"], assign["z_R"], assign["z_W"]
            l_cone = z_pts.sum() * 0.0
            cone_ramp = min(1.0, float(step - args.stage1_steps + 1) / float(5 if args.smoke else 100))
            w_cone_l2 = (
                25.0 if step >= int(0.93 * args.steps)
                else (20.0 if step >= freeze_enc_step else (2.0 + 3.0 * cone_ramp))
            )
            if causal_state["u_l2_tc"].numel() > 0:
                c_l2_out = engine.ball_in_cone_margin_and_loss(
                    causal_state["u_l2_tc"], causal_state["v_l2_tc"], u_centers, rho_u, m_r=0.08, m_ang=0.06
                )
                cone_l2_vec = c_l2_out["loss_cone"]
                l_cone = l_cone + w_cone_l2 * (cone_l2_vec.mean() + 1.5 * cone_l2_vec.max())
                with torch.no_grad():
                    c_eval = engine.ball_in_cone_margin_and_loss(
                        causal_state["u_l2_tc"], causal_state["v_l2_tc"], u_centers, rho_u, m_r=0.0, m_ang=0.0
                    )
                    raw_cone_val = float(c_eval["loss_cone"].mean().item())
                    cone_viol_val = float((c_eval["loss_cone"] > 1e-4).float().mean().item())
                # Pull ONLY depth-0 L2 cone root ancestors (in u_l2_tc, NOT in v_l2_tc) inward to <= 0.72 so 2-hop chains fit
                is_child_l2 = torch.zeros((engine.U,), dtype=torch.bool, device=device)
                is_child_l2[causal_state["v_l2_tc"]] = True
                cone_root_mask = torch.zeros((engine.U,), dtype=torch.bool, device=device)
                cone_root_mask[causal_state["u_l2_tc"]] = True
                cone_root_mask = cone_root_mask & (~is_child_l2)
                if bool(cone_root_mask.any().item()):
                    l_cone = l_cone + 3.0 * F.relu(r_u[cone_root_mask] - 0.72).square().mean()
            if step < int(0.85 * args.steps) and causal_state["u_cone_buf"].numel() > 0:
                c_buf_out = engine.ball_in_cone_margin_and_loss(
                    causal_state["u_cone_buf"], causal_state["v_cone_buf"], u_centers, rho_u, m_r=0.06, m_ang=0.04
                )
                l_cone = l_cone + 2.0 * c_buf_out["loss_cone"].mean()
            if causal_state["u_ex"].numel() > 0:
                ex_out = engine.ball_in_cone_margin_and_loss(
                    causal_state["u_ex"], causal_state["v_ex"], u_centers, rho_u
                )
                l_cone = l_cone + 0.2 * ex_out["loss_excl"].mean()
            if bool(causal_state["root_mask"].any().item()):
                rm = causal_state["root_mask"]
                l_cone = l_cone + 0.2 * (F.relu(r_u[rm] - engine.r_root) ** 2).mean()
            if causal_state["u_l3"].numel() > 0:
                d2_port = engine.dist_sq(z_W[causal_state["u_l3"]], z_R[causal_state["v_l3"]])
                l_cone = l_cone + 0.3 * d2_port.mean()

            l_cone_val = float(l_cone.item())
            loss = loss + l_cone

            # End-to-end ViT distill & random-subset co-write composition (l_comp stops at 88% so cone locks cleanly)
            if in_distill:
                n_dist = min(4, args.bs_focus)
                if (not in_compose) or (step % 2 == 0):
                    l_dist = z_pts.sum() * 0.0
                    for t in range(T):
                        feats_st = wrapper.forward_from_b5(
                            hb4_list[t][:, :n_dist],
                            dW1_hat[t] + res_dW1[t],
                            db1_hat[t] + res_db1[t],
                            dW2_hat[t] + res_dW2[t],
                            dc_db2[t],
                            use_bf16=False,
                        )
                        logp_st = F.log_softmax(heads[TASKS_3[t]](feats_st), dim=-1)
                        p_tch = F.softmax(logits_tch_list[t][:n_dist].detach(), dim=-1)
                        l_dist = l_dist + F.kl_div(logp_st, p_tch, reduction="batchmean") / float(T)
                    l_comp_val = float(l_dist.item())
                    loss = loss + 0.25 * l_dist
                else:
                    subsets = [(0, 1), (0, 2), (1, 2), (0, 1, 2)]
                    sub_pick = subsets[step % len(subsets)]
                    assign_w_disp = dict(assign)
                    assign_w_disp["slot_dispersion"] = engine.compute_slot_dispersion(z_pts.detach(), eta_flat, act_mask)
                    S_sc, et_s, ep_s, eu_s, ear_s, eaw_s, esub_s, _, _, _, ea_s = stage3_lite_closed_form_weights(
                        engine, S.detach(), flux.detach(), polarity.detach(), assign_w_disp, eta_flat,
                        causal_state["u_l2"], causal_state["v_l2"], beta_conf=0.5, subset_tasks=sub_pick,
                    )
                    sub_t_tensor = torch.tensor(sub_pick, dtype=torch.long, device=device)
                    dW1_m, db1_m, dW2_m = drw.forward_decode(
                        S_sc, et_s, ep_s, eu_s, ear_s.detach(), eaw_s.detach(), esub_s.detach(),
                        R0_tilde, w0_raw, engine.neuron_slot,
                        edge_a_base=ea_s.detach(), act_dR_flat=dR_flat[sub_t_tensor], act_dW_out_flat=dW_out_flat[sub_t_tensor],
                        S_ref=S[sub_t_tensor].detach(),
                    )
                    dW1_mix = dW1_m.sum(dim=0) + res_dW1[sub_t_tensor].mean(dim=0)
                    db1_mix = db1_m.sum(dim=0) + res_db1[sub_t_tensor].mean(dim=0)
                    dW2_mix = dW2_m.sum(dim=0) + res_dW2[sub_t_tensor].mean(dim=0)
                    db2_mix = dc_db2[sub_t_tensor].mean(dim=0)

                    l_comp = z_pts.sum() * 0.0
                    for t in sub_pick:
                        feats_mix = wrapper.forward_from_b5(
                            hb4_list[t][:, :n_dist], dW1_mix, db1_mix, dW2_mix, db2_mix, use_bf16=False
                        )
                        logp_mix = F.log_softmax(heads[TASKS_3[t]](feats_mix), dim=-1)
                        p_tch = F.softmax(logits_tch_list[t][:n_dist].detach(), dim=-1)
                        l_comp = l_comp + F.kl_div(logp_mix, p_tch, reduction="batchmean") / float(len(sub_pick))

                    l_comp_val = float(l_comp.item())
                    loss = loss + 0.25 * l_comp

        assert not torch.isnan(loss) and not torch.isinf(loss), f"NaN/Inf loss at step {step}"
        loss.backward()
        if step >= freeze_enc_step:
            for p in [clt.w_enc_raw, clt.b_enc, clt.log_theta, clt.gate_logits]:
                if p.grad is not None:
                    p.grad.zero_()
        torch.nn.utils.clip_grad_norm_(proj_params, 1.0)
        torch.nn.utils.clip_grad_norm_(eng_params, 10.0)
        torch.nn.utils.clip_grad_norm_(theta_params + clt_other_params, 5.0)
        torch.nn.utils.clip_grad_norm_(drw_basis_params + drw_net_params, 5.0)
        opt.step()
        clt.log_theta.data.clamp_(math.log(0.005), math.log(0.35))
        sched.step()

        # Dead ball reseed early & up to 50% steps so ball layout settles well before freeze_enc_step
        n_reseed = 0
        if step > 0 and step <= int(0.50 * args.steps) and step % reseed_every == 0:
            dead_mask = flux.detach().sum(dim=0) < 1e-4
            n_reseed = engine.reseed_dead_balls(z_pts.detach(), far_orphan_mask.detach(), eta_flat, dead_mask)

        if step % (5 if args.smoke else 50) == 0 or step == args.steps - 1:
            elapsed = time.time() - t_start
            cov_now = 1.0 - float(assign["orphan_mask"][act_mask].float().mean().item())
            rec = {
                "step": step,
                "loss": float(loss.item()),
                "recon_fc": float(l_recon_fc.item()),
                "cap_pure": float(l_cap_pure.item()),
                "rand_fold": float(l_rand_fold.item()),
                "param": float(l_param.item()),
                "pull": float(l_pull.item()),
                "sh": l_sh_val,
                "sh_fvu": sh_fvu_val,
                "cone": l_cone_val,
                "raw_cone": raw_cone_val,
                "cone_viol": cone_viol_val,
                "comp": l_comp_val,
                "cov": cov_now,
                "active_balls": int(active_ball_mask.sum().item()),
                "n_nnz": int(assign["edge_a"].numel()),
                "n_l2": causal_state["n_l2"],
                "n_root": causal_state["n_root"],
                "max_drop": causal_state["max_drop"],
                "min_rho": float(assign["rho_u"].min().item()),
                "reseeded": n_reseed,
                "vram_gb": (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0,
                "sec": elapsed,
            }
            history.append(rec)
            print(
                f"[step {step:4d}/{args.steps}] loss={rec['loss']:.4f} recon={rec['recon_fc']:.4f} "
                f"sh_fvu={sh_fvu_val:.4f} cap={rec['cap_pure']:.4f} fold={rec['rand_fold']:.4f} param={rec['param']:.4f} "
                f"cone={rec['cone']:.4f} cone_raw={raw_cone_val:.3f}(viol={cone_viol_val:.2f}) "
                f"cov={cov_now:.4f} act={rec['active_balls']}/384 nnz={rec['n_nnz']} "
                f"L2={rec['n_l2']}(drop={rec['max_drop']:.2f}) L4={rec['n_root']} min_rho={rec['min_rho']:.3f} "
                f"vram={rec['vram_gb']:.2f}G ({elapsed:.1f}s)"
            )

    # Final Ledgers consolidation & disk export
    with torch.no_grad():
        z_pts = project_all_points(projector, A_fp, B_fp_bf16)
        assign = engine.forward_assign(z_pts, act_mask, eval_mode=True)
        S, flux, polarity = clt.compute_states(
            assign["edge_t"], assign["edge_p"], assign["edge_u"], assign["edge_a"],
            eta_flat, dR_flat, dW_out_flat, f_bar_out, engine.neuron_slot,
        )
        drw.S_ref.copy_(S)
        slot_disp = engine.compute_slot_dispersion(z_pts, eta_flat, act_mask)
        assign["slot_dispersion"] = slot_disp
        M_eval = clt.get_hard_concrete_gates(engine.birth_slot, eval_mode=True)
        dW1_hat, db1_hat, dW2_hat = drw.forward_decode(
            S, assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"], assign["edge_a"], assign["edge_subphase"],
            R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=assign["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
        )
        final_causal = run_live_causal_audit(
            wrapper, engine, clt, drw, z_pts, assign, S, flux,
            eta_flat, R0_tilde, w0_raw, dW1_hat, db1_hat, dW2_hat,
            res_dW1, res_db1, res_dW2, dc_db2, hb4_probe, Q_vjp,
            act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat,
            max_abl_balls=(14 if args.smoke else 200),
        )
        if final_causal["u_l2_tc"].numel() > 0:
            c_fin = engine.ball_in_cone_margin_and_loss(
                final_causal["u_l2_tc"], final_causal["v_l2_tc"], assign["u_centers"], assign["rho_u"], m_r=0.0, m_ang=0.0
            )
            fin_trans_viol = float((c_fin["loss_cone"] > 1e-4).float().mean().item())
        else:
            fin_trans_viol = 0.0
        print(f"[Final Causal] L2={final_causal['n_l2']} L4={final_causal['n_root']} final_trans_viol={fin_trans_viol:.4f}")

        # Classify balls into T1/T2/T3/T4
        act_tu = flux > 1e-4
        n_act = act_tu.sum(dim=0)
        t_class = torch.zeros((engine.U,), dtype=torch.long, device=device)  # 0=idle, 1=T1, 2=T2, 3=T3_child, 4=T4
        has_l2_child = torch.zeros((engine.U,), dtype=torch.bool, device=device)
        if final_causal["u_l2"].numel() > 0:
            has_l2_child[final_causal["v_l2"]] = True
        for u in range(engine.U):
            na = int(n_act[u].item())
            if na == 0:
                t_class[u] = 0
            elif na == 1:
                t_class[u] = 3 if bool(has_l2_child[u].item()) else 4
            else:
                pols = polarity[act_tu[:, u], u]
                same_sign = bool((pols >= 0).all().item()) or bool((pols <= 0).all().item())
                t_class[u] = 1 if same_sign else 2

        ledgers_payload = {
            "args": vars(args),
            "A_rms": A_rms.cpu(),
            "RegionTable": {
                "centers": assign["u_centers"].cpu(),
                "r_u": assign["r_u"].cpu(),
                "radii": assign["rho_u"].cpu(),
                "birth_layer": engine.birth_slot.cpu(),
                "tier": engine.tier.cpu(),
                "z_R": assign["z_R"].cpu(),
                "z_W": assign["z_W"].cpu(),
                "u_l2": final_causal["u_l2"].cpu(),
                "v_l2": final_causal["v_l2"].cpu(),
                "u_l3": final_causal["u_l3"].cpu(),
                "v_l3": final_causal["v_l3"].cpu(),
                "root_mask": final_causal["root_mask"].cpu(),
                "keep_0": final_causal["keep_0"].cpu(),
                "n_l2": final_causal["n_l2"],
                "n_root": final_causal["n_root"],
                "max_drop": final_causal["max_drop"],
                "max_keep0": final_causal["max_keep0"],
            },
            "AssignmentLedger": {
                "edge_t": assign["edge_t"].cpu(),
                "edge_p": assign["edge_p"].cpu(),
                "edge_u": assign["edge_u"].cpu(),
                "edge_a": assign["edge_a"].cpu(),
                "edge_subphase": assign["edge_subphase"].cpu(),
                "neuron_z": z_pts.cpu(),
                "act_mask": act_mask.cpu(),
                "slot_dispersion": slot_disp.cpu(),
                "res_dW1": res_dW1.cpu(),
                "res_db1": res_db1.cpu(),
                "res_dW2": res_dW2.cpu(),
            },
            "TaskRegionState": {
                "M": M_eval.cpu(),
                "S": S.cpu(),
                "flux_norm": flux.cpu(),
                "polarity": polarity.cpu(),
                "t_class": t_class.cpu(),
            },
            "StaticRWDecoder": {
                "dc_db2": dc_db2.cpu(),
                "drw_state": drw.state_dict(),
                "V_in_list": [v.cpu() for v in cache["V_in_list"]],
                "V_out_list": [v.cpu() for v in cache["V_out_list"]],
            },
            "models": {
                "projector": projector.state_dict(),
                "engine": engine.state_dict(),
                "clt": clt.state_dict(),
                "drw": drw.state_dict(),
            },
        }
        torch.save(ledgers_payload, os.path.join(args.save_dir, "ledgers.pt"))
        with open(os.path.join(args.save_dir, "train_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(f"=== Saved ledgers.pt & train_history.json to {args.save_dir} ===")


if __name__ == "__main__":
    train_main()
