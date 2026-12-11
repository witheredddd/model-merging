"""
MHRON 7.0 End-to-End 8-Layer (B5..B12) Capability-Centric Hyperbolic Crosscoder Trainer (3 tasks: DTD, Cars, MNIST).

Strictly 4-loss unified objective (ZERO flat 9,216/12,288 clustering, ZERO Null bypass, ZERO balls, ZERO 4x16):
    L_total = L_RW-rec + lambda_s * L_sparse + lambda_f * L_fp_2view + lambda_a * L_flow

Key properties:
  - Full 100% lossless native expert supervision across all 8 layers x 3 tasks (all 3,072 neurons).
  - Per-layer LayerCapabilityBank (C_l=64 candidate instances x q_max=32 JumpGELU RW components, frozen db2_native).
  - Task-agnostic shared capability gate g_{l,u}(h_l) and separated input-level vs capability-level sparsity.
  - ONE Single constant-curvature Lorentz space L_1^d (d=32) shared across all 8 layers (zero Layer-ID, zero Task-ID).
  - Exact 768D output inner-product 2-view functional fingerprint + PURE bidirectional cross-view KL.
  - Exact FP32 CLIP transport + unbroken gradient chain L_flow -> B_l -> v -> proj + (E_raw, D_raw) with 0.0 leak into s/tau_cap.
"""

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

_HERE = os.path.dirname(os.path.abspath(__file__))
_V60_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v60")
if os.path.isdir(_V60_DIR) and _V60_DIR not in sys.path:
    sys.path.insert(0, _V60_DIR)

from mhron60_common import (  # noqa: E402
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    sha256_file,
)
from phase0_probe_ops import (  # noqa: E402
    build_disjoint_fp_splits,
    build_or_load_probe_b4_val,
    load_phase0_experts,
    run_expert_trajectories,
)
from rw_set_lorentz import JumpGELUFn, native_gelu  # noqa: E402
from train_mhron60_lorentz import _cosine_warmup_lr, _sample_balanced_idx  # noqa: E402
from capability_lorentz_net import (  # noqa: E402
    CapabilityHyperbolicCrosscoder,
    TwoSidedMagGateFn,
    native_priority_weight_matrix,
    safe_signed_scale,
    single_lorentz_dist,
)
from data_pipeline_v71 import (  # noqa: E402
    ClassBalancedQueueSampler,
    build_dual_view_cpu_h_ln2,
    build_or_load_probe_b4_v71,
    run_expert_trajectories_per_task,
    run_expert_trajectories_selective_flow,
)


def _split_train_fp_two_views(train_fp: dict, device: torch.device) -> Tuple[dict, dict]:
    """Split train_fp [L, T=3, 192, 197, 768] into two strictly disjoint balanced 96-img GPU views."""
    h = train_fp["h_ln2_layers"]
    _, T_p, N_imgs, _, _ = h.shape
    assert N_imgs == 192 and T_p == 3, f"Expected 192 imgs x 3 tasks, got {h.shape}"
    idx_a = torch.cat([torch.arange(t * 64, t * 64 + 32, dtype=torch.long) for t in range(T_p)], dim=0)
    idx_b = torch.cat([torch.arange(t * 64 + 32, (t + 1) * 64, dtype=torch.long) for t in range(T_p)], dim=0)
    set_a, set_b = set(idx_a.tolist()), set(idx_b.tolist())
    assert len(set_a) == 96 and len(set_b) == 96 and set_a.isdisjoint(set_b)
    view_a = {"h_ln2_layers": h[:, :, idx_a].to(device), "layer_indices": train_fp["layer_indices"], "n_images": 96}
    view_b = {"h_ln2_layers": h[:, :, idx_b].to(device), "layer_indices": train_fp["layer_indices"], "n_images": 96}
    return view_a, view_b


@torch.no_grad()
def _extract_cap_transport_params(wrapper: FrozenCLIPMLPWrapper) -> List[Dict[str, torch.Tensor]]:
    """Extract exact frozen Attention + LN1 params per transition B_{l}->B_{l+1}."""
    out: List[Dict[str, torch.Tensor]] = []
    for l in range(len(wrapper.block_indices) - 1):
        blk_idx = wrapper.block_indices[l + 1]
        blk = wrapper.visual.transformer.resblocks[blk_idx]
        attn = blk.attn
        n_heads = int(attn.num_heads)
        d_model = int(attn.embed_dim)
        d_head = d_model // n_heads
        w_v = attn.in_proj_weight[2 * d_model : 3 * d_model, :].detach().float().view(n_heads, d_head, d_model)
        w_o = attn.out_proj.weight.detach().float().view(d_model, n_heads, d_head).permute(1, 0, 2)
        ov_h = torch.bmm(w_o, w_v)  # [H, 768, 768]
        ls1_w = blk.ls_1.gamma.detach().float() if hasattr(blk.ls_1, "gamma") else torch.ones(d_model, device=ov_h.device)
        ln1_w = blk.ln_1.weight.detach().float()
        out.append({"ov_h": ov_h, "ls1_w": ls1_w, "ln1_w": ln1_w})
    return out


@torch.no_grad()
def _compute_pre_ln2_stats_and_native_bias(
    wrapper: FrozenCLIPMLPWrapper,
    base_mlp: Dict[str, torch.Tensor],
    probe: dict,
    experts: Dict[str, object],
    layer_indices: Sequence[int],
    device: torch.device,
    use_v71_calib: bool = True,
) -> Dict[str, object]:
    """Compute pre-LN2 empirical mean/RMS, exact frozen db2_native, dF RMS, and Gate-E ln2_w sign audit."""
    T = len(TASKS_3)
    L_sel = len(layer_indices)
    ln2_w_all, ln2_b_all, db2_nat_all = [], [], []
    ln2_audit = []
    for glob_l in layer_indices:
        blk = wrapper.visual.transformer.resblocks[wrapper.block_indices[glob_l]]
        lw = blk.ln_2.weight.detach().float().to(device)
        ln2_w_all.append(lw)
        ln2_b_all.append(blk.ln_2.bias.detach().float().to(device))
        ls2 = base_mlp["ls2"][glob_l].detach().float().to(device)
        db2_nat_all.append(experts["db2"][:, glob_l].detach().float().to(device) * ls2.unsqueeze(0))
        ln2_audit.append({
            "block": f"B{wrapper.block_indices[glob_l]+1}",
            "min": round(float(lw.min().item()), 6),
            "max": round(float(lw.max().item()), 6),
            "min_abs": round(float(lw.abs().min().item()), 6),
            "n_neg": int((lw < 0.0).sum().item()),
            "n_abs_lt_1e-4": int((lw.abs() < 1e-4).sum().item()),
        })
    ln2_w_t = torch.stack(ln2_w_all, dim=0)    # [L_sel, 768]
    ln2_b_t = torch.stack(ln2_b_all, dim=0)    # [L_sel, 768]
    db2_nat_t = torch.stack(db2_nat_all, dim=0)  # [L_sel, T, 768]

    if use_v71_calib and "init_calib" in probe:
        sel = probe["init_calib"]
    else:
        train_idx, dom = probe["train_idx"], probe["dom"]
        sel = torch.cat([train_idx[dom[train_idx] == t][:16] for t in range(T)], dim=0)

    sum_hb = torch.zeros(L_sel, 768, device=device, dtype=torch.float64)
    sum_hb2 = torch.zeros(L_sel, 768, device=device, dtype=torch.float64)
    sum_df_sq = torch.zeros(L_sel, device=device, dtype=torch.float64)
    cnt = 0

    for s0 in range(0, int(sel.numel()), 16):
        hb4_b = probe["hb4"][:, sel[s0 : s0 + 16]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        n_tok = int(hb4_b.shape[1]) * 197
        cnt += n_tok
        for loc_l, glob_l in enumerate(layer_indices):
            dF_c = traj["dF_native"][glob_l].double() - db2_nat_t[loc_l].double()[:, None, None, :]
            sum_df_sq[loc_l] += (dF_c * dF_c).sum()
            lw_safe = safe_signed_scale(ln2_w_t[loc_l], 1e-6).double()
            h_bar = (traj["h_ln2"][glob_l].double() - ln2_b_t[loc_l].double()) / lw_safe
            sum_hb[loc_l] += h_bar.sum(dim=(0, 1, 2))
            sum_hb2[loc_l] += (h_bar * h_bar).sum(dim=(0, 1, 2))

    h_bar_means = sum_hb / float(T * cnt)
    var_l = (sum_hb2 / float(T * cnt) - h_bar_means * h_bar_means).clamp_min(1e-8)
    h_bar_rms = torch.sqrt(var_l.mean(dim=-1)).float()
    dF_vec_rms = torch.sqrt(sum_df_sq / float(T * cnt)).float()
    return {
        "ln2_w": ln2_w_t,
        "ln2_b": ln2_b_t,
        "h_bar_means": h_bar_means.float(),
        "h_bar_rms": h_bar_rms,
        "db2_native": db2_nat_t,
        "dF_vec_rms": dF_vec_rms,
        "ln2_audit": ln2_audit,
        "n_calib_imgs": int(sel.numel()),
    }


@torch.no_grad()
def _compute_functional_rw_importance(
    wrapper: FrozenCLIPMLPWrapper,
    base_mlp: Dict[str, torch.Tensor],
    probe: dict,
    experts: Dict[str, object],
    layer_indices: Sequence[int],
    device: torch.device,
    eval_bs: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute data-driven functional Read-shift & Write-shift energies AND coherent layer-level R/W ratio on init_calib:
      I_read[loc_l, t, m]  = E_{x in D_t}[(gelu(u_{t,m}) - gelu(u_{0,m}))^2] * ||v_{0,m}||^2
      I_write[loc_l, t, m] = E_{x in D_t}[gelu(u_{t,m})^2] * ||dv_{t,m}||^2
      f_read[loc_l, t]     = clamp(E[||R_t||^2] / (E[||R_t||^2] + E[||W_t||^2]), 0.15, 0.85)
    Returns (I_read, I_write, f_read_lt).
    """
    T = len(TASKS_3)
    L_sel = len(layer_indices)
    n_nat = int(base_mlp["W1"].shape[1])
    sel = probe["init_calib"]
    dom_all = probe["dom"]
    hb4_all = probe["hb4"]

    iread_acc = torch.zeros(L_sel, T, n_nat, device=device, dtype=torch.float64)
    iwrit_acc = torch.zeros(L_sel, T, n_nat, device=device, dtype=torch.float64)
    e_read_coh = torch.zeros(L_sel, T, device=device, dtype=torch.float64)
    e_writ_coh = torch.zeros(L_sel, T, device=device, dtype=torch.float64)
    tok_cnt_t = torch.zeros(T, device=device, dtype=torch.float64)

    w2_norms = []
    w2_mats = []
    for loc_l, glob_l in enumerate(layer_indices):
        ls2_f = base_mlp["ls2"][glob_l].float()
        v0_mat = base_mlp["W2"][glob_l].float().T * ls2_f.view(1, -1)  # [N_nat, 768]
        n0_vec = (v0_mat.double() * v0_mat.double()).sum(dim=-1)
        dvt_list, ndw_list = [], []
        for t in range(T):
            dvt = experts["dW2"][t, glob_l].float().T * ls2_f.view(1, -1)
            dvt_list.append(dvt)
            ndw_list.append((dvt.double() * dvt.double()).sum(dim=-1))
        w2_norms.append((n0_vec, torch.stack(ndw_list, dim=0)))
        w2_mats.append((v0_mat, torch.stack(dvt_list, dim=0)))

    n_sel = int(sel.numel())
    for s0 in range(0, n_sel, eval_bs):
        s1 = min(n_sel, s0 + eval_bs)
        sub_idx = sel[s0:s1]
        dom_b = dom_all[sub_idx].to(device)
        hb4_b = hb4_all[:, sub_idx].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        for t in range(T):
            mt = (dom_b == t)
            if mt.any():
                tok_cnt_t[t] += float(int(mt.sum().item()) * 197)
        for loc_l, glob_l in enumerate(layer_indices):
            h_4d = traj["h_ln2"][glob_l].view(T, s1 - s0, 197, 768).float()
            w1_0, b1_0 = base_mlp["W1"][glob_l].float(), base_mlp["b1"][glob_l].float()
            n0_vec, ndw_mat = w2_norms[loc_l]
            v0_mat, dvt_mats = w2_mats[loc_l]
            for t in range(T):
                mt = (dom_b == t)
                if not mt.any():
                    continue
                ht = h_4d[t, mt].reshape(-1, 768)
                u0 = F.linear(ht, w1_0, b1_0)
                ut = F.linear(ht, w1_0 + experts["dW1"][t, glob_l].float(), b1_0 + experts["db1"][t, glob_l].float())
                act0_f = native_gelu(u0)
                actt_f = native_gelu(ut)
                dact_f = actt_f - act0_f
                iread_acc[loc_l, t] += (dact_f.double() ** 2).sum(dim=0) * n0_vec
                iwrit_acc[loc_l, t] += (actt_f.double() ** 2).sum(dim=0) * ndw_mat[t]
                r_vec = torch.matmul(dact_f, v0_mat)
                w_vec = torch.matmul(actt_f, dvt_mats[t])
                e_read_coh[loc_l, t] += (r_vec.double() ** 2).sum()
                e_writ_coh[loc_l, t] += (w_vec.double() ** 2).sum()
        del hb4_b, traj

    denom = tok_cnt_t.view(1, T, 1).clamp_min(1.0)
    f_read_lt = (e_read_coh / (e_read_coh + e_writ_coh).clamp_min(1e-12)).clamp(0.15, 0.85).float()
    return (iread_acc / denom).float(), (iwrit_acc / denom).float(), f_read_lt


@torch.no_grad()
def _build_capability_dual_view_matrices(
    net: CapabilityHyperbolicCrosscoder,
    view_a_cpu: dict,
    view_b_cpu: dict,
    device: torch.device,
    img_chunk: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact computation-based 2-view capability functional fingerprint across ALL N_cap = sum_l C_l instances
    over FULL 197 tokens:
      - Supports contiguous "NLTSD" layout [N_imgs, L_sel, T, S_tok, d_model] (single contiguous DMA copy/chunk)
        and legacy "LTNSD" layout [L_sel, T, N_imgs, S_tok, d_model].
      - Reuses ONE pre-allocated GPU buffer y_all (~0.62 GB VRAM for img_chunk=4).
    """
    N_cap = net.N_cap
    L_sel = net.num_layers
    C_l = net.c_per_layer
    w_comps = [b.component_importance_weights() for b in net.banks]

    def _view_fn_dist(view_cpu: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        G = torch.zeros((N_cap, N_cap), device=device, dtype=torch.float32)
        h_layers = view_cpu["h_ln2_layers"]
        layout = view_cpu.get("layout", "LTNSD")
        if layout == "NLTSD":
            N_imgs, _, T_v, S_tok, d_model = h_layers.shape
            y_all = torch.empty((N_cap, img_chunk * S_tok * d_model), device=device, dtype=torch.bfloat16)
            for n0 in range(0, N_imgs, img_chunk):
                n1 = min(N_imgs, n0 + img_chunk)
                b_cur = n1 - n0
                cur_cols = b_cur * S_tok * d_model
                h_chunk_gpu = h_layers[n0:n1].to(device, non_blocking=True)  # [b_cur, L_sel, T_v, S_tok, d_model]
                for t_i in range(T_v):
                    for loc_l in range(L_sel):
                        y_l = net.banks[loc_l].compute_functional_output_field(
                            h_chunk_gpu[:, loc_l, t_i], w_comp=w_comps[loc_l]
                        )
                        y_all[loc_l * C_l : (loc_l + 1) * C_l, :cur_cols].copy_(y_l.reshape(C_l, cur_cols))
                        del y_l
                    y_sub = y_all[:, :cur_cols]
                    G.add_((y_sub @ y_sub.T).float())
                del h_chunk_gpu
            del y_all
        else:
            _, T_v, N_imgs, S_tok, d_model = h_layers.shape
            y_all = torch.empty((N_cap, T_v * min(img_chunk, N_imgs) * S_tok * d_model), device=device, dtype=torch.bfloat16)
            for n0 in range(0, N_imgs, img_chunk):
                n1 = min(N_imgs, n0 + img_chunk)
                cur_cols = T_v * (n1 - n0) * S_tok * d_model
                for loc_l in range(L_sel):
                    h_gpu = h_layers[loc_l, :, n0:n1].to(device, non_blocking=True)
                    y_l = net.banks[loc_l].compute_functional_output_field(h_gpu, w_comp=w_comps[loc_l])
                    y_all[loc_l * C_l : (loc_l + 1) * C_l, :cur_cols].copy_(y_l.reshape(C_l, cur_cols))
                    del h_gpu, y_l
                y_sub = y_all[:, :cur_cols]
                G.add_((y_sub @ y_sub.T).float())
            del y_all

        diag = G.diag().clamp_min(0.0)
        denom = torch.sqrt(diag[:, None].clamp_min(1e-12) * diag[None, :].clamp_min(1e-12))
        S = (G.abs() / denom).clamp(0.0, 1.0 - 1e-7)
        d = (2.0 / math.pi) * torch.acos(S)
        d.fill_diagonal_(0.0)
        return d, diag

    d_A, diag_A = _view_fn_dist(view_a_cpu)
    d_B, diag_B = _view_fn_dist(view_b_cpu)
    return d_A, d_B, diag_A, diag_B


@torch.no_grad()
def _calibrate_kappa_cap(
    net: CapabilityHyperbolicCrosscoder,
    d_func_A: torch.Tensor,
    diag_A: torch.Tensor,
) -> float:
    act_all = torch.cat([(b.s.detach().abs() > b.eps_s).any(dim=(0, 2)) for b in net.banks], dim=0)
    act_mask = act_all & (diag_A > 1e-8)
    idx = torch.nonzero(act_mask, as_tuple=False).squeeze(-1)
    if idx.numel() < 4:
        idx = torch.arange(net.N_cap, device=d_func_A.device)
    z_u, _ = net.encode_all_capabilities()
    d_H = single_lorentz_dist(z_u[idx], z_u[idx])
    d_f = d_func_A[idx][:, idx]
    iu = torch.triu_indices(int(idx.numel()), int(idx.numel()), offset=1, device=d_func_A.device)
    med_h = float(d_H[iu[0], iu[1]].median().clamp_min(1e-4).item())
    med_f = float(d_f[iu[0], iu[1]].median().clamp_min(1e-4).item())
    kappa = min(max(med_f / med_h, 0.10), 5.0)
    net.proj.kappa_G.fill_(kappa)
    return kappa


@torch.no_grad()
def _apply_proximal_s_(
    net: CapabilityHyperbolicCrosscoder,
    lr_s: float,
    ramp_sp: float,
    lam_s_l1: float,
    lam_comp_grp: float,
    lam_cap_grp: float,
) -> None:
    """Capability-level & component-level proximal shrinkage on task usage s (separated from input-level L0)."""
    if ramp_sp <= 0.0:
        return
    step_l1 = lr_s * ramp_sp * lam_s_l1
    step_comp = lr_s * ramp_sp * lam_comp_grp
    step_cap = lr_s * ramp_sp * lam_cap_grp

    for bank in net.banks:
        w = bank.s.data  # [T, C_l, q_max]
        if step_l1 > 0.0:
            w.copy_(w.sign() * (w.abs() - step_l1).clamp_min(0.0))
        if step_comp > 0.0:
            gn_j = w.norm(dim=0, keepdim=True).clamp_min(1e-12)
            w.mul_((1.0 - step_comp / gn_j).clamp_min(0.0))
        if step_cap > 0.0:
            gn_u = w.norm(dim=(0, 2), keepdim=True).clamp_min(1e-12)
            w.mul_((1.0 - step_cap / gn_u).clamp_min(0.0))


@torch.no_grad()
def _project_bank_adamw_momentum_(opt: torch.optim.AdamW, net: CapabilityHyperbolicCrosscoder) -> None:
    for bank in net.banks:
        raw_vecs = (bank.E_raw, bank.E_ref_raw, bank.D_raw) if bank.rw_mode == "differential" else (bank.E_raw, bank.D_raw)
        for p in raw_vecs:
            st = opt.state.get(p)
            if st and "exp_avg" in st:
                u = F.normalize(p.data, dim=-1, eps=1e-8)
                m = st["exp_avg"]
                m.sub_((m * u).sum(dim=-1, keepdim=True) * u)


@torch.no_grad()
def _snap_s_tau_grads(net: CapabilityHyperbolicCrosscoder) -> Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
    snap = {}
    for l_i, bank in enumerate(net.banks):
        gs = bank.s.grad.detach().clone() if bank.s.grad is not None else None
        gt = bank.tau_cap.grad.detach().clone() if bank.tau_cap.grad is not None else None
        snap[l_i] = (gs, gt)
    return snap


@torch.no_grad()
def _check_geom_isolation(
    net: CapabilityHyperbolicCrosscoder,
    snap: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
) -> float:
    max_leak = 0.0
    for l_i, bank in enumerate(net.banks):
        gs_old, gt_old = snap[l_i]
        for g_now, g_old in ((bank.s.grad, gs_old), (bank.tau_cap.grad, gt_old)):
            if g_now is not None:
                diff = g_now if g_old is None else (g_now - g_old)
                max_leak = max(max_leak, float(diff.abs().max().item()))
    return max_leak


def _gather_per_task_imgs(x: torch.Tensor, idx_t: torch.Tensor) -> torch.Tensor:
    """Gather per-task image indices idx_t [T, K] from x [T, B_cur, ...] -> [T, K, ...]."""
    return torch.stack([x[t, idx_t[t]] for t in range(x.shape[0])], dim=0)


@torch.no_grad()
def evaluate_capability_heldout(
    net: CapabilityHyperbolicCrosscoder,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    eval_bs: int = 32,
    split_key: str = "val_idx",
) -> dict:
    """
    Evaluate exact held-out FVU_{s,t,l}^{val} 3x3 matrix + pooled & strict in-domain summaries + L0_used/eff/raw:
      - pooled-domain (all T experts x all held-out images)
      - strict task-matched in-domain (diagonal s == t)
      - full 3x3 matrix (expert s, input task t) per layer and macro across layers
    """
    T = len(TASKS_3)
    L_sel = net.num_layers
    C = net.c_per_layer
    val_idx = probe.get(split_key, probe["val_idx"])
    used_split = split_key if split_key in probe else "val_idx"
    dom_all = probe["dom"]
    hb4_all = probe["hb4"]

    cell_num_stl = torch.zeros(T, T, L_sel, device=device, dtype=torch.float64)
    cell_den_stl = torch.zeros(T, T, L_sel, device=device, dtype=torch.float64)
    l0_raw_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_eff_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_used_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    g_sum_lc = torch.zeros(L_sel, C, device=device, dtype=torch.float64)
    co_sum = 0.0
    tok_cnt = 0

    for s0 in range(0, int(val_idx.numel()), eval_bs):
        s1 = min(int(val_idx.numel()), s0 + eval_bs)
        b_sub = s1 - s0
        sub_idx = val_idx[s0:s1]
        dom_b = dom_all[sub_idx].to(device)
        hb4_b = hb4_all[:, sub_idx].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        n_tok = b_sub * 197
        tok_cnt += n_tok
        for loc_l, glob_l in enumerate(net.layer_indices):
            h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768)
            dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768)
            out = net.banks[loc_l].forward_layer(h_l)
            err_b = (dF_l.float() - out["dF_hat"].float()).view(T, b_sub, 197, 768)
            dF_b = dF_l.float().view(T, b_sub, 197, 768)
            for t in range(T):
                mt = (dom_b == t)
                if mt.any():
                    et = err_b[:, mt]
                    dt = dF_b[:, mt]
                    cell_num_stl[:, t, loc_l] += (et * et).sum(dim=(1, 2, 3)).double()
                    cell_den_stl[:, t, loc_l] += (dt * dt).sum(dim=(1, 2, 3)).double()
            l0_raw_tl[:, loc_l] += out["l0_raw"].sum(dim=(-2, -1)).sum(dim=1).double()
            l0_eff_tl[:, loc_l] += out["l0_eff"].sum(dim=(-2, -1)).sum(dim=1).double()
            l0_used_tl[:, loc_l] += out["l0_used_hard"].sum(dim=(-2, -1)).sum(dim=1).double()
            g_sum_lc[loc_l] += out["g_hard"].sum(dim=(0, 1)).double()
            co_sum += float(out["g_hard"].sum(dim=-1).sum().item())
        del hb4_b, traj

    num_tl = cell_num_stl.sum(dim=1)
    den_tl = cell_den_stl.sum(dim=1)
    fvu_tl = (num_tl / den_tl.clamp_min(1e-12)).cpu()
    fvu_3x3_stl = (cell_num_stl / cell_den_stl.clamp_min(1e-12)).cpu()
    diag_idx = torch.arange(T)
    in_dom_fvu_tl = fvu_3x3_stl[diag_idx, diag_idx, :]  # [T, L_sel]
    off_mask = ~torch.eye(T, dtype=torch.bool)
    offdiag_vals = fvu_3x3_stl[off_mask]  # [T*(T-1), L_sel]

    per_layer = []
    in_dom_per_layer = []
    fvu_3x3_per_layer = []
    c_act_tot = 0
    shared_tot = 0
    q_eff_vals = []
    g_act_vals = []

    for loc_l, glob_l in enumerate(net.layer_indices):
        bank = net.banks[loc_l]
        s_abs = bank.s.detach().abs()  # [T, C_l, q_max]
        s_cap_t = (s_abs > 1e-3).any(dim=-1)  # [T, C_l]
        s_comp_act = (s_abs > 1e-3).any(dim=0)  # [C_l, q_max]
        q_eff_u = s_comp_act.sum(dim=-1)
        mean_g_c = g_sum_lc[loc_l] / float(max(1, tok_cnt * T))
        act_mask = s_cap_t.any(dim=0) & (mean_g_c > 1e-4)
        c_act_l = int(act_mask.sum().item())
        sh_l = int(((s_cap_t.sum(dim=0) >= 2) & act_mask).sum().item())
        c_act_tot += c_act_l
        shared_tot += sh_l
        if c_act_l > 0:
            q_eff_vals.extend(q_eff_u[act_mask].cpu().tolist())
            g_act_vals.extend(mean_g_c[act_mask].cpu().tolist())

        blk_name = f"B{wrapper.block_indices[glob_l]+1}"
        per_layer.append({
            "block": blk_name,
            "C_active": c_act_l,
            "C_cap": C,
            "shared_caps": sh_l,
            "fvu_by_task": {TASKS_3[t]: round(float(fvu_tl[t, loc_l].item()), 6) for t in range(T)},
            "max_fvu": round(float(fvu_tl[:, loc_l].max().item()), 6),
        })
        in_dom_per_layer.append({
            "block": blk_name,
            "fvu_by_task": {TASKS_3[t]: round(float(in_dom_fvu_tl[t, loc_l].item()), 6) for t in range(T)},
            "max_fvu": round(float(in_dom_fvu_tl[:, loc_l].max().item()), 6),
        })
        fvu_3x3_per_layer.append({
            "block": blk_name,
            "matrix": {
                TASKS_3[s]: {TASKS_3[t]: round(float(fvu_3x3_stl[s, t, loc_l].item()), 6) for t in range(T)}
                for s in range(T)
            },
        })

    fvu_3x3_mean_across_layers = {
        TASKS_3[s]: {TASKS_3[t]: round(float(fvu_3x3_stl[s, t].mean().item()), 6) for t in range(T)}
        for s in range(T)
    }

    mean_q_eff = float(sum(q_eff_vals) / max(1, len(q_eff_vals)))
    g_frac = float(sum(g_act_vals) / max(1, len(g_act_vals)))
    mean_co = co_sum / float(max(1, tok_cnt * T * L_sel))

    return {
        "split_key": used_split,
        "max_fvu_all": float(fvu_tl.max().item()),
        "mean_fvu_all": float(fvu_tl.mean().item()),
        "in_domain_max_fvu_all": float(in_dom_fvu_tl.max().item()),
        "in_domain_mean_fvu_all": float(in_dom_fvu_tl.mean().item()),
        "offdiag_max_fvu_all": float(offdiag_vals.max().item()),
        "offdiag_mean_fvu_all": float(offdiag_vals.mean().item()),
        "mean_l0_raw_all": float((l0_raw_tl / float(max(1, tok_cnt))).mean().item()),
        "mean_l0_eff_all": float((l0_eff_tl / float(max(1, tok_cnt))).mean().item()),
        "mean_l0_used_all": float((l0_used_tl / float(max(1, tok_cnt))).mean().item()),
        "C_active_total": c_act_tot,
        "N_cap": net.N_cap,
        "C_active_per_layer": [r["C_active"] for r in per_layer],
        "shared_cap_ratio": round(shared_tot / max(1, c_act_tot), 4),
        "mean_q_eff": round(mean_q_eff, 2),
        "g_cap_active_frac": round(g_frac, 4),
        "mean_coactive_caps_per_tok": round(mean_co, 2),
        "per_layer": per_layer,
        "in_domain_per_layer": in_dom_per_layer,
        "fvu_3x3_mean_across_layers": fvu_3x3_mean_across_layers,
        "fvu_3x3_per_layer": fvu_3x3_per_layer,
    }


def _run_terminal_fidelity_step(
    net: CapabilityHyperbolicCrosscoder,
    wrapper: FrozenCLIPMLPWrapper,
    heads: Dict[str, object],
    experts: Dict[str, object],
    hb4_b: torch.Tensor,
    dom_b_cpu: torch.Tensor,
    omega_term: float,
    temp_kl: float,
    beta_kl: float,
    device: torch.device,
) -> Dict[str, float]:
    """
    MHRON 7.3 Unified In-Domain Terminal Functional Fidelity (FP32 B5..B12):
      L_terminal = mean_t [ (1 - cos(z_t, z_hat_t)) + beta * T^2 * D_KL(p_t^T || p_hat_t^T) ]
    Runs sequentially per task t on its own in-domain batch images and accumulates gradients ONLY onto net.banks.
    """
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}
    T = len(TASKS_3)
    T_kl = float(temp_kl)

    cos_vals, kl_vals, tot_vals = [], [], []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for t_idx, task in enumerate(TASKS_3):
            mt = (dom_b_cpu == t_idx).to(device)
            assert mt.any(), f"Terminal step missing in-domain images for {task}"
            hb4_t = hb4_b[:, mt].float()
            b_t = int(hb4_t.shape[1])
            head_t = heads[task]

            with torch.no_grad():
                x_n = hb4_t
                for l, blk_idx in enumerate(blocks):
                    blk = v.transformer.resblocks[blk_idx]
                    mlp = blk.mlp
                    x_n = x_n + blk.ls_1(blk.attention(blk.ln_1(x_n)))
                    h_n = blk.ln_2(x_n)
                    ut = F.linear(h_n, mlp.c_fc.weight.float() + dW1[t_idx, l].float(), mlp.c_fc.bias.float() + db1[t_idx, l].float())
                    yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l].float(), mlp.c_proj.bias.float() + db2[t_idx, l].float())
                    x_n = x_n + blk.ls_2(yt).float()
                xf_n = x_n.permute(1, 0, 2)
                xp_n = xf_n.mean(dim=1) if v.global_average_pool else xf_n[:, 0]
                xf_n = v.ln_post(xp_n)
                if v.proj is not None:
                    xf_n = xf_n @ v.proj.float()
                z_nat = F.normalize(xf_n.float(), dim=-1)
                logits_nat = head_t(xf_n.float())
                p_nat_T = F.softmax(logits_nat / T_kl, dim=-1)

            x_h = hb4_t
            for l, blk_idx in enumerate(blocks):
                blk = v.transformer.resblocks[blk_idx]
                mlp = blk.mlp
                x_h = x_h + blk.ls_1(blk.attention(blk.ln_1(x_h)))
                h_h = blk.ln_2(x_h)
                u0 = F.linear(h_h, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                y_base = blk.ls_2(F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())).float()
                if l in glob_to_loc:
                    loc_l = glob_to_loc[l]
                    dF_hat = net.banks[loc_l].forward_layer_single_task_train(
                        t_idx, h_h.permute(1, 0, 2).reshape(b_t * 197, 768)
                    ).view(b_t, 197, 768).permute(1, 0, 2)
                    x_h = x_h + y_base + dF_hat
                else:
                    ut = F.linear(h_h, mlp.c_fc.weight.float() + dW1[t_idx, l].float(), mlp.c_fc.bias.float() + db1[t_idx, l].float())
                    yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l].float(), mlp.c_proj.bias.float() + db2[t_idx, l].float())
                    x_h = x_h + blk.ls_2(yt).float()

            xf_h = x_h.permute(1, 0, 2)
            xp_h = xf_h.mean(dim=1) if v.global_average_pool else xf_h[:, 0]
            xf_h = v.ln_post(xp_h)
            if v.proj is not None:
                xf_h = xf_h @ v.proj.float()
            z_hat = F.normalize(xf_h.float(), dim=-1)
            logits_hat = head_t(xf_h.float())

            l_cos = (1.0 - F.cosine_similarity(z_nat, z_hat, dim=-1)).mean()
            l_kl = (T_kl ** 2) * F.kl_div(F.log_softmax(logits_hat / T_kl, dim=-1), p_nat_T, reduction="batchmean")
            l_term_t = l_cos + float(beta_kl) * l_kl
            ((float(omega_term) / float(T)) * l_term_t).backward()

            cos_vals.append(float(l_cos.item()))
            kl_vals.append(float(l_kl.item()))
            tot_vals.append(float(l_term_t.item()))
            del x_n, xf_n, xp_n, z_nat, logits_nat, p_nat_T, x_h, xf_h, xp_h, z_hat, logits_hat, l_cos, l_kl, l_term_t

    return {
        "term_total": sum(tot_vals) / float(T),
        "term_cos": sum(cos_vals) / float(T),
        "term_kl": sum(kl_vals) / float(T),
    }


def _collect_diff_param_stats(net: CapabilityHyperbolicCrosscoder) -> Optional[List[dict]]:
    if net.rw_mode != "differential":
        return None
    out = []
    for loc_l, b in enumerate(net.banks):
        lam = b.lam_diff.detach().float()
        tau = b.theta.detach().float()
        out.append({
            "block": f"B{DEFAULT_BLOCKS[net.layer_indices[loc_l]]+1}",
            "lam_mean": round(float(lam.mean().item()), 4),
            "lam_med": round(float(lam.median().item()), 4),
            "lam_frac_eq_0": round(float((lam <= 1e-4).float().mean().item()), 4),
            "lam_frac_gt_05": round(float((lam > 0.5).float().mean().item()), 4),
            "tau_mean": round(float(tau.mean().item()), 4),
            "tau_p90": round(float(torch.quantile(tau.reshape(-1), 0.90).item()), 4),
            "tau_max": round(float(tau.max().item()), 4),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data_mode", type=str, default="v71_d", choices=["v71_d", "v71_e_taskfocus", "v72_expr", "v73_diff", "v70_legacy"])
    parser.add_argument("--n_own_per_t", type=int, default=6)
    parser.add_argument("--n_other_each", type=int, default=1)
    parser.add_argument("--fp_refresh", type=int, default=-1)
    parser.add_argument("--layers", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--c_per_layer", type=int, default=64)
    parser.add_argument("--q_max", type=int, default=32)
    parser.add_argument("--q_max_b9", type=int, default=-1)
    parser.add_argument("--q_max_deep", type=int, default=-1)
    parser.add_argument("--alpha_cross", type=float, default=0.25)
    parser.add_argument("--native_seed_frac", type=float, default=0.50)
    parser.add_argument("--geom_dim", type=int, default=32)
    parser.add_argument("--beta_pop", type=float, default=0.35)
    parser.add_argument("--total_steps", type=int, default=1500)
    parser.add_argument("--b_micro", type=int, default=12)
    parser.add_argument("--b_flow", type=int, default=3)
    parser.add_argument("--flow_trans_per_step", type=int, default=4)
    parser.add_argument("--lambda_s_l1", type=float, default=1.5e-2)
    parser.add_argument("--lambda_comp_grp", type=float, default=6e-2)
    parser.add_argument("--lambda_cap_grp", type=float, default=2.5e-1)
    parser.add_argument("--lambda_g_sparse", type=float, default=0.06)
    parser.add_argument("--lambda_fp", type=float, default=1.0)
    parser.add_argument("--lambda_flow", type=float, default=0.50)
    parser.add_argument("--lambda_term", type=float, default=0.25)
    parser.add_argument("--term_temp", type=float, default=2.0)
    parser.add_argument("--term_beta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v70/results_8layer_v71_d")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disable_tf32()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    layer_indices = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    L_sel = len(layer_indices)
    T = len(TASKS_3)
    is_v73 = (args.data_mode == "v73_diff")
    is_v72 = (args.data_mode == "v72_expr")
    is_v72_or_73 = is_v72 or is_v73
    is_v71_e = (args.data_mode == "v71_e_taskfocus")
    is_v71 = args.data_mode in ("v71_d", "v71_e_taskfocus", "v72_expr", "v73_diff")

    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    for p in wrapper.parameters():
        p.requires_grad_(False)
    for tk in heads:
        for p in heads[tk].parameters():
            p.requires_grad_(False)
    assert sum(p.numel() for p in wrapper.parameters() if p.requires_grad) == 0, "Frozen CLIP wrapper has trainable params!"
    assert sum(p.numel() for tk in heads for p in heads[tk].parameters() if p.requires_grad) == 0, "Frozen heads have trainable params!"
    experts = load_phase0_experts(device=device)
    base_mlp = wrapper.get_base_mlp_params(device=device)
    trans_params = _extract_cap_transport_params(wrapper)
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(layer_indices)}

    sampler: Optional[ClassBalancedQueueSampler] = None
    train_by_task: Optional[List[torch.Tensor]] = None
    if is_v71:
        probe = build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, device=device, seed=args.seed)
        stats = _compute_pre_ln2_stats_and_native_bias(
            wrapper, base_mlp, probe, experts, layer_indices, device, use_v71_calib=True
        )
        view_a_cpu = build_dual_view_cpu_h_ln2(wrapper, probe, experts, "train_fp_a", device, layer_indices, batch_imgs=24)
        view_b_cpu = build_dual_view_cpu_h_ln2(wrapper, probe, experts, "train_fp_b", device, layer_indices, batch_imgs=24)
        sampler = ClassBalancedQueueSampler(probe, split_key="train_rec", seed=args.seed)
        print(
            f"[Gate E ln2_w] neg_layers={[r['n_neg'] for r in stats['ln2_audit']]} "
            f"min_abs={[r['min_abs'] for r in stats['ln2_audit']]} | [Gate D init_calib] n_imgs={stats['n_calib_imgs']}",
            flush=True,
        )
    else:
        probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device=device)
        stats = _compute_pre_ln2_stats_and_native_bias(
            wrapper, base_mlp, probe, experts, layer_indices, device, use_v71_calib=False
        )
        splits = build_disjoint_fp_splits(
            wrapper, probe, experts, device=device, n_per_task=64, batch_imgs=24, seed=args.seed, layer_indices=layer_indices
        )
        view_a_cpu, view_b_cpu = _split_train_fp_two_views(splits["train_fp"], device="cpu")
        train_idx, dom = probe["train_idx"], probe["dom"]
        train_by_task = [train_idx[dom[train_idx] == t] for t in range(T)]

    q_b9 = int(args.q_max_b9) if int(args.q_max_b9) > 0 else (48 if is_v72_or_73 else int(args.q_max))
    q_deep = int(args.q_max_deep) if int(args.q_max_deep) > 0 else (64 if is_v72_or_73 else 48)
    q_max_per_layer = [
        q_deep if g in (5, 6) else (q_b9 if g == 4 else int(args.q_max))
        for g in layer_indices
    ]
    rw_mode = "differential" if is_v73 else "jumpgelu"
    net = CapabilityHyperbolicCrosscoder(
        layer_indices=layer_indices, c_per_layer=args.c_per_layer, q_max_per_layer=q_max_per_layer,
        n_tasks=T, geom_dim=args.geom_dim, beta_pop=args.beta_pop, rw_mode=rw_mode,
    ).to(device)
    seed_stats_list: List[dict] = []
    if is_v73:
        I_read_all, I_write_all, f_read_lt = _compute_functional_rw_importance(
            wrapper, base_mlp, probe, experts, layer_indices, device, eval_bs=24
        )
    else:
        I_read_all, I_write_all, f_read_lt = None, None, None
    for loc_l in range(L_sel):
        glob_l = layer_indices[loc_l]
        if is_v73:
            s_st = net.banks[loc_l].init_diff_functional_seeded_bank(
                ln2_w=stats["ln2_w"][loc_l],
                ln2_b=stats["ln2_b"][loc_l],
                h_bar_mean=stats["h_bar_means"][loc_l],
                h_bar_rms=stats["h_bar_rms"][loc_l],
                db2_native=stats["db2_native"][loc_l],
                dF_rms=float(stats["dF_vec_rms"][loc_l].item()),
                W1_base=base_mlp["W1"][glob_l],
                b1_base=base_mlp["b1"][glob_l],
                W2_base=base_mlp["W2"][glob_l],
                ls2=base_mlp["ls2"][glob_l],
                dW1_tasks=experts["dW1"][:, glob_l],
                db1_tasks=experts["db1"][:, glob_l],
                dW2_tasks=experts["dW2"][:, glob_l],
                I_read_tm=I_read_all[loc_l],
                I_write_tm=I_write_all[loc_l],
                native_seed_frac=args.native_seed_frac,
                seed=args.seed + 1000 * loc_l,
                f_read_t=f_read_lt[loc_l],
            )
            seed_stats_list.append(s_st)
        elif is_v72:
            s_st = net.banks[loc_l].init_native_seeded_bank(
                ln2_w=stats["ln2_w"][loc_l],
                ln2_b=stats["ln2_b"][loc_l],
                h_bar_mean=stats["h_bar_means"][loc_l],
                h_bar_rms=stats["h_bar_rms"][loc_l],
                db2_native=stats["db2_native"][loc_l],
                dF_rms=float(stats["dF_vec_rms"][loc_l].item()),
                W1_base=base_mlp["W1"][glob_l],
                b1_base=base_mlp["b1"][glob_l],
                W2_base=base_mlp["W2"][glob_l],
                ls2=base_mlp["ls2"][glob_l],
                dW1_tasks=experts["dW1"][:, glob_l],
                db1_tasks=experts["db1"][:, glob_l],
                dW2_tasks=experts["dW2"][:, glob_l],
                native_seed_frac=args.native_seed_frac,
                seed=args.seed + 1000 * loc_l,
            )
            seed_stats_list.append(s_st)
        else:
            net.banks[loc_l].init_functional_bank(
                ln2_w=stats["ln2_w"][loc_l],
                ln2_b=stats["ln2_b"][loc_l],
                h_bar_mean=stats["h_bar_means"][loc_l],
                h_bar_rms=stats["h_bar_rms"][loc_l],
                db2_native=stats["db2_native"][loc_l],
                dF_rms=float(stats["dF_vec_rms"][loc_l].item()),
                seed=args.seed + 1000 * loc_l,
            )
    tot_rw_comp = sum(b.M_tot for b in net.banks)
    print(
        f"[Init Per-Layer CapabilityBanks] data_mode={args.data_mode} rw_mode={rw_mode} L={L_sel} C_l={args.c_per_layer} (N_cap={net.N_cap}) "
        f"q_max_per_layer={list(net.q_max_per_layer)} total_rw_components={tot_rw_comp} beta_pop={args.beta_pop} geom=H^{args.geom_dim}",
        flush=True,
    )
    if is_v72_or_73 and seed_stats_list:
        wn_min = min(r["w_norm_min"] for r in seed_stats_list)
        wn_max = max(r["w_norm_max"] for r in seed_stats_list)
        with torch.no_grad():
            chk_idx = probe["init_calib"][:8]
            hb4_chk = probe["hb4"][:, chk_idx].to(device)
            traj_chk = run_expert_trajectories(wrapper, hb4_chk, experts, return_counterfactual=False)
            max_ln2_eq_err = 0.0
            for loc_l, glob_l in enumerate(layer_indices):
                bk = net.banks[loc_l]
                h_real = traj_chk["h_ln2"][glob_l][0].reshape(-1, 768).float()
                gamma = safe_signed_scale(bk.ln2_w.float(), 1e-6)
                mu, r = bk.h_bar_mean.float(), bk.h_bar_rms.float().clamp_min(1e-6)
                for W_raw_c, b_raw_c in (
                    ((base_mlp["W1"][glob_l] + experts["dW1"][0, glob_l]).float()[:32], (base_mlp["b1"][glob_l] + experts["db1"][0, glob_l]).float()[:32]),
                    (base_mlp["W1"][glob_l].float()[:32], base_mlp["b1"][glob_l].float()[:32]),
                ):
                    w_til = r * (W_raw_c * gamma.view(1, -1))
                    b_til = b_raw_c + (W_raw_c * (gamma * mu + bk.ln2_b.float()).view(1, -1)).sum(dim=-1)
                    pre_nat = h_real @ W_raw_c.T + b_raw_c.unsqueeze(0)
                    pre_til = bk.calibrate_h_tilde(h_real) @ w_til.T + b_til.unsqueeze(0)
                    max_ln2_eq_err = max(max_ln2_eq_err, float((pre_til - pre_nat).abs().max().item()))
            del hb4_chk, traj_chk
            assert max_ln2_eq_err < 1e-3, f"Real CLIP pre-LN2 equivalence error too large: {max_ln2_eq_err}"
        seed_extra = ""
        if is_v73:
            rs_per_l = [r["n_read_seeds"] for r in seed_stats_list]
            ws_per_l = [r["n_write_seeds"] for r in seed_stats_list]
            fr_means = [round(float(f_read_lt[loc_l].mean().item()), 3) for loc_l in range(L_sel)]
            seed_extra = f" | coh_fR={fr_means} R_seeds={rs_per_l} W_seeds={ws_per_l}"
        print(
            f"[Gate F Native Seed & LN2 Equiv] seed_frac={args.native_seed_frac:.2f} "
            f"n_seeded_tot={sum(r['n_seeded'] for r in seed_stats_list)}/{tot_rw_comp} "
            f"w_norm=[{wn_min:.3f}, {wn_max:.3f}] max_abs_pre_act_err={max_ln2_eq_err:.2e}{seed_extra}",
            flush=True,
        )

    # Calibrate Step-0 L0 lambda (on init_calib for v71_d/v72_expr/v73_diff so train_rec sampler remains pristine)
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 101)
    n_micro_per_t = max(1, args.b_micro // T)
    n_flow_per_t = max(1, args.b_flow // T)
    alpha_used = float(args.alpha_cross) if is_v72_or_73 else 1.0
    W_st = native_priority_weight_matrix(T, alpha_used, device=device, dtype=torch.float32)

    if is_v71:
        init_idx = probe["init_calib"]
        dom_all = probe["dom"]
        init_by_task = [init_idx[dom_all[init_idx] == t] for t in range(T)]
        idx_cal0 = _sample_balanced_idx(init_by_task, n_micro_per_t, gen)
    else:
        idx_cal0 = _sample_balanced_idx(train_by_task, n_micro_per_t, gen)
    if is_v72_or_73:
        expected_dom0 = torch.arange(T, dtype=torch.long).repeat_interleave(n_micro_per_t)
        assert torch.equal(probe["dom"][idx_cal0], expected_dom0), "Step-0 calibration batch dom order mismatch"
    hb4_0 = probe["hb4"][:, idx_cal0].to(device)
    traj0 = run_expert_trajectories(wrapper, hb4_0, experts, return_counterfactual=False)
    n_tok0 = int(hb4_0.shape[1]) * 197
    l_rec0, l0_eff0 = 0.0, 0.0
    net.zero_grad(set_to_none=True)
    for loc_l, glob_l in enumerate(layer_indices):
        out0 = net.banks[loc_l].forward_layer(traj0["h_ln2"][glob_l].reshape(T, n_tok0, 768))
        dF0 = traj0["dF_native"][glob_l].reshape(T, n_tok0, 768).float()
        err0 = dF0 - out0["dF_hat"].float()
        if is_v72_or_73:
            err0_5 = err0.view(T, T, n_micro_per_t, 197, 768)
            dF0_5 = dF0.view(T, T, n_micro_per_t, 197, 768)
            lr0_st = (err0_5 * err0_5).sum(dim=(2, 3, 4)) / (dF0_5 * dF0_5).sum(dim=(2, 3, 4)).clamp_min(1e-8)
            lr0 = (W_st * lr0_st).sum() / float(T)
        else:
            lr0 = ((err0 * err0).sum(dim=(1, 2)) / (dF0 * dF0).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
        (lr0 / float(L_sel)).backward()
        l_rec0 += float(lr0.item()) / float(L_sel)
    gn_rec0 = float(torch.sqrt(sum(
        b.E_raw.grad.pow(2).sum() + b.D_raw.grad.pow(2).sum()
        + (b.E_ref_raw.grad.pow(2).sum() if (is_v73 and b.E_ref_raw.grad is not None) else 0.0)
        for b in net.banks
    )).item())
    net.zero_grad(set_to_none=True)
    for loc_l, glob_l in enumerate(layer_indices):
        bank0 = net.banks[loc_l]
        out0 = bank0.forward_layer(traj0["h_ln2"][glob_l].reshape(T, n_tok0, 768))
        if is_v72_or_73:
            l0_st0 = out0["l0_used"].view(T, T, n_micro_per_t, 197, bank0.c_l, bank0.q_max).sum(dim=(-2, -1)).mean(dim=(2, 3))
            le0 = (W_st * l0_st0).sum() / float(T)
        else:
            le0 = out0["l0_eff"].sum(dim=(-2, -1)).mean()
        (le0 / float(L_sel)).backward()
        l0_eff0 += float(le0.item()) / float(L_sel)
    gn_th0 = float(torch.sqrt(sum(b.theta.grad.pow(2).sum() for b in net.banks if b.theta.grad is not None)).item())
    lam_l0 = 0.12 * gn_rec0 / max(gn_th0, 1e-8)
    net.zero_grad(set_to_none=True)
    del hb4_0, traj0
    l0_cal_tag = "L0_used" if is_v72_or_73 else "L0_eff"
    print(f"[Step-0 Calib] l_rec={l_rec0:.5f} {l0_cal_tag}={l0_eff0:.1f} gn_rec0={gn_rec0:.3e} gn_th0={gn_th0:.3e} lam_l0={lam_l0:.3e} alpha_cross={alpha_used:.2f}", flush=True)

    # Optimizers (AdamW on RW vectors + AdamW on s/tau/tau_cap + proximal shrinkage after burn-in + AdamW on proj+flow)
    lr_ed, lr_gb, lr_s = 3e-3, 3e-3, 4e-3
    lr_e, lr_d = 4e-4, 1.5e-3
    if is_v73:
        lr_gb, lr_s, lr_th = 1e-3, 2e-3, 1e-3
    else:
        lr_th = 5e-3
    lr_tau = 2e-2
    if is_v73:
        e_params = [p for b in net.banks for p in (b.E_raw, b.E_ref_raw)]
        d_params = [b.D_raw for b in net.banks]
        ed_params = e_params + d_params
        gb_params = [p for b in net.banks for p in (b.log_g, b.log_g_ref, b.b_enc, b.b_ref, b.lam_diff)]
        opt_rw_vec = torch.optim.AdamW([
            {"params": e_params, "lr": lr_e, "weight_decay": 0.0},
            {"params": d_params, "lr": lr_d, "weight_decay": 0.0},
            {"params": gb_params, "lr": lr_gb, "weight_decay": 0.0},
        ], betas=(0.9, 0.99))
    else:
        ed_params = [p for b in net.banks for p in (b.E_raw, b.D_raw)]
        gb_params = [p for b in net.banks for p in (b.log_g, b.b_enc)]
        opt_rw_vec = torch.optim.AdamW([
            {"params": ed_params, "lr": lr_ed, "weight_decay": 0.0},
            {"params": gb_params, "lr": lr_gb, "weight_decay": 0.0},
        ], betas=(0.9, 0.99))
    s_params = [b.s for b in net.banks]
    th_params = [b.theta for b in net.banks]
    tau_params = [b.tau_cap for b in net.banks]
    opt_rw_s = torch.optim.AdamW([
        {"params": s_params, "lr": lr_s, "weight_decay": 0.0},
        {"params": th_params, "lr": lr_th, "weight_decay": 0.0},
        {"params": tau_params, "lr": lr_tau, "weight_decay": 0.0},
    ], betas=(0.9, 0.99))
    flow_other_params = [p for n, p in net.flow.named_parameters() if n != "log_tau"]
    opt_geom = torch.optim.AdamW([
        {"params": list(net.proj.parameters()), "lr": 1e-3, "weight_decay": 1e-4},
        {"params": flow_other_params, "lr": 2e-3, "weight_decay": 0.0},
        {"params": [net.flow.log_tau], "lr": 1e-2, "weight_decay": 0.0},
    ], betas=(0.9, 0.99))

    warmup_steps = (15 if args.smoke else 50) if is_v73 else 30
    total_steps = 40 if args.smoke else int(args.total_steps)
    term_start, term_ramp_end = total_steps + 1, total_steps + 1
    if is_v72_or_73:
        sp_start = 8 if args.smoke else 300
        sp_end = 26 if args.smoke else 900
        org_start = 8 if args.smoke else 300
        fp_end = 20 if args.smoke else 600
        flow_start = 12 if args.smoke else 350
        flow_end = 26 if args.smoke else 900
        p2_end = flow_end
        if is_v73:
            term_start = 26 if args.smoke else 900
            term_ramp_end = 34 if args.smoke else 1100
    else:
        sp_start = 6 if args.smoke else max(100, int(0.10 * total_steps))
        sp_end = 15 if args.smoke else max(max(100, int(0.10 * total_steps)) + 15, int(0.20 * total_steps))
        org_start = 8 if args.smoke else max(100, int(0.10 * total_steps))
        flow_start = 15 if args.smoke else max(org_start + 15, int(0.20 * total_steps))
        fp_end = flow_start
        p2_end = 28 if args.smoke else int(0.45 * total_steps)
        flow_end = p2_end
    if args.fp_refresh > 0:
        fp_refresh = int(args.fp_refresh)
    else:
        fp_refresh = (10 if args.smoke else 50) if is_v71 else (5 if args.smoke else 25)

    rec_weights = [1.0 for _ in range(L_sel)]
    d_func_A, d_func_B, diag_A, diag_B = None, None, None, None
    monitor_history: List[dict] = []
    last_flow_by_task: Optional[Dict[str, float]] = None
    step900_snapshot: Optional[dict] = None
    term_verified = False

    if is_v73:
        exp_tag = f"MHRON 7.3 Differential RW + Functional Seed + Terminal (alpha={alpha_used:.2f}, term={args.lambda_term:.2f})"
        rw_b_desc = str(args.b_micro)
        fl_b_desc = str(args.b_flow)
    elif is_v72:
        exp_tag = f"MHRON 7.2 Expression Enhancement (alpha={alpha_used:.2f}, seed={args.native_seed_frac:.2f}, delayed 300/900)"
        rw_b_desc = str(args.b_micro)
        fl_b_desc = str(args.b_flow)
    elif is_v71_e:
        exp_tag = f"MHRON 7.1 Experiment E (Task-Focused {args.n_own_per_t} own + {T - 1}*{args.n_other_each} shared cross)"
        rw_b_desc = f"{args.n_own_per_t}own+{(T-1)*args.n_other_each}sh"
        fl_b_desc = "2own+1sh"
    elif is_v71:
        exp_tag = "MHRON 7.1 Experiment D"
        rw_b_desc = str(args.b_micro)
        fl_b_desc = str(args.b_flow)
    else:
        exp_tag = "MHRON 7.0 Final Stabilization"
        rw_b_desc = str(args.b_micro)
        fl_b_desc = str(args.b_flow)
    print(
        f"[Mode] {exp_tag} | layers={['B'+str(DEFAULT_BLOCKS[x]+1) for x in layer_indices]} "
        f"C_l={args.c_per_layer} q_l={list(net.q_max_per_layer)} beta_pop={args.beta_pop} geom=H^{args.geom_dim} "
        f"steps={total_steps} fp_refresh={fp_refresh} b_rw={rw_b_desc} b_flow={fl_b_desc}",
        flush=True,
    )

    t_train = time.time()
    for step in range(1, total_steps + 1):
        net.train()
        if is_v73:
            opt_rw_vec.param_groups[0]["lr"] = _cosine_warmup_lr(step, total_steps, lr_e, lr_e * 0.1, warmup_steps)
            opt_rw_vec.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, lr_d, lr_d * 0.1, warmup_steps)
            opt_rw_vec.param_groups[2]["lr"] = _cosine_warmup_lr(step, total_steps, lr_gb, lr_gb * 0.1, warmup_steps)
        else:
            opt_rw_vec.param_groups[0]["lr"] = _cosine_warmup_lr(step, total_steps, lr_ed, lr_ed * 0.1, warmup_steps)
            opt_rw_vec.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, lr_gb, lr_gb * 0.1, warmup_steps)
        cur_lr_s = _cosine_warmup_lr(step, total_steps, lr_s, lr_s * 0.1, warmup_steps)
        opt_rw_s.param_groups[0]["lr"] = cur_lr_s
        opt_rw_s.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, lr_th, lr_th * 0.1, warmup_steps)
        opt_rw_s.param_groups[2]["lr"] = _cosine_warmup_lr(step, total_steps, lr_tau, lr_tau * 0.1, warmup_steps)
        opt_geom.param_groups[0]["lr"] = _cosine_warmup_lr(step, total_steps, 1e-3, 1e-4, warmup_steps)
        opt_geom.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, 2e-3, 2e-4, warmup_steps)
        opt_geom.param_groups[2]["lr"] = _cosine_warmup_lr(step, total_steps, 1e-2, 1e-3, warmup_steps)

        in_fp = step > org_start
        do_flow = (step > flow_start) and (L_sel > 1) and any(net.is_adjacent_transition(l) for l in range(L_sel - 1))

        if in_fp and (step == org_start + 1 or (step - org_start - 1) % fp_refresh == 0 or step == flow_start + 1):
            t_fp = time.time()
            d_func_A, d_func_B, diag_A, diag_B = _build_capability_dual_view_matrices(net, view_a_cpu, view_b_cpu, device, img_chunk=8)
            fp_sec = time.time() - t_fp
            if step == org_start + 1:
                kap = _calibrate_kappa_cap(net, d_func_A, diag_A)
                print(
                    f"[DualView FP Init step={step}] kappa_G={kap:.4f} ({net.N_cap}x{net.N_cap}) "
                    f"view_imgs={view_a_cpu['n_images']}+{view_b_cpu['n_images']} full_197_tok refresh_sec={fp_sec:.2f}s",
                    flush=True,
                )
            if step == flow_start + 1:
                with torch.no_grad():
                    _, v_now = net.encode_all_capabilities()
                    f_st = net.flow.calibrate_tau_(v_now, layer_indices)
                    print(f"[Flow Calib step={step}] {f_st}", flush=True)

        opt_rw_vec.zero_grad(set_to_none=True)
        opt_rw_s.zero_grad(set_to_none=True)
        opt_geom.zero_grad(set_to_none=True)

        ramp_sp = min(1.0, float(max(0, step - sp_start)) / float(max(1, sp_end - sp_start)))
        ramp_fp = min(1.0, float(max(0, step - org_start)) / float(max(1, fp_end - org_start)))
        ramp_flow = min(1.0, float(max(0, step - flow_start)) / float(max(1, flow_end - flow_start)))

        # (1) L_RW-rec + (2) L_sparse + selective Flow per mode
        hb4_b = None
        if is_v71_e:
            idx_per_t, flow_local_t = sampler.sample_step_task_focused(
                n_own=args.n_own_per_t, n_other_each=args.n_other_each
            )
            traj = run_expert_trajectories_per_task(
                wrapper, probe["hb4"], idx_per_t, experts,
                flow_local_indices_per_task=flow_local_t if do_flow else None,
            )
            b_cur = int(idx_per_t.shape[1])
            b_flow_cur = int(flow_local_t.shape[1]) if do_flow else 0
            flow_sel_gpu = flow_local_t.to(device=device, dtype=torch.long) if do_flow else None
        elif is_v71:
            b_idx, flow_local_idx = sampler.sample_step(n_per_task=n_micro_per_t)
            dom_b_cpu = probe["dom"][b_idx]
            hb4_b = probe["hb4"][:, b_idx].to(device)
            traj = run_expert_trajectories_selective_flow(
                wrapper, hb4_b, experts, flow_local_indices=flow_local_idx if do_flow else None
            )
            b_cur = int(b_idx.numel())
            b_flow_cur = int(flow_local_idx.numel()) if do_flow else 0
            flow_sel_gpu = flow_local_idx.to(device=device, dtype=torch.long).unsqueeze(0).expand(T, -1) if do_flow else None
        else:
            n_b_t = n_flow_per_t if do_flow else n_micro_per_t
            b_idx = _sample_balanced_idx(train_by_task, n_b_t, gen)
            dom_b_cpu = probe["dom"][b_idx]
            hb4_b = probe["hb4"][:, b_idx].to(device)
            traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=do_flow, return_attn=do_flow)
            b_cur = int(b_idx.numel())
            b_flow_cur = b_cur if do_flow else 0
            flow_sel_gpu = torch.arange(b_cur, device=device, dtype=torch.long).unsqueeze(0).expand(T, -1) if do_flow else None

        n_tok = b_cur * 197
        n_flow_tok = b_flow_cur * 197

        fvu_b, l0e_b, g_sp_b = 0.0, 0.0, 0.0
        a_layers_det: List[Optional[torch.Tensor]] = [None for _ in range(L_sel)]
        out_flow_det: List[Optional[Dict[str, torch.Tensor]]] = [None for _ in range(L_sel)]

        for loc_l, glob_l in enumerate(layer_indices):
            bank = net.banks[loc_l]
            out = bank.forward_layer(traj["h_ln2"][glob_l].reshape(T, n_tok, 768))
            if do_flow:
                C_now, q_now = bank.c_l, bank.q_max
                a_layers_det[loc_l] = _gather_per_task_imgs(out["a"].detach().view(T, b_cur, 197, C_now, q_now), flow_sel_gpu).reshape(T, n_flow_tok, C_now, q_now)
                out_flow_det[loc_l] = {
                    "g_cap": _gather_per_task_imgs(out["g_cap"].detach().view(T, b_cur, 197, C_now), flow_sel_gpu).reshape(T, n_flow_tok, C_now),
                    "ca": _gather_per_task_imgs(out["ca"].detach().view(T, b_cur, 197, C_now, q_now), flow_sel_gpu).reshape(T, n_flow_tok, C_now, q_now),
                    "D_hat": out["D_hat"].detach(),
                }
            dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768).float()
            err = dF_l - out["dF_hat"].float()
            if is_v72_or_73:
                err_5d = err.view(T, T, n_micro_per_t, 197, 768)
                dF_5d = dF_l.view(T, T, n_micro_per_t, 197, 768)
                l_rec_st = (err_5d * err_5d).sum(dim=(2, 3, 4)) / (dF_5d * dF_5d).sum(dim=(2, 3, 4)).clamp_min(1e-8)
                l_rec = (W_st * l_rec_st).sum() / float(T)
                l0_st = out["l0_used"].view(T, T, n_micro_per_t, 197, bank.c_l, bank.q_max).sum(dim=(-2, -1)).mean(dim=(2, 3))
                l_l0 = (W_st * l0_st).sum() / float(T)
            else:
                l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
                l_l0 = out["l0_eff"].sum(dim=(-2, -1)).mean()

            # Input-level mass-weighted capability gate sparsity across occupied capabilities
            cap_mass = bank.s.detach().abs().sum(dim=(0, 2))
            w_u = cap_mass / cap_mass.sum().clamp_min(1e-8)
            l_gsp = (out["g_cap"].mean(dim=(0, 1)) * w_u).sum()

            loss_rw = rec_weights[loc_l] * l_rec + ramp_sp * (lam_l0 * l_l0 + args.lambda_g_sparse * l_gsp)
            (loss_rw / float(L_sel)).backward()
            fvu_b += float(l_rec.item()) / float(L_sel)
            l0e_b += float(l_l0.item()) / float(L_sel)
            g_sp_b += float((out["g_hard"].mean(dim=(0, 1)) * w_u).sum().item()) / float(L_sel)

        snap_before_geom = _snap_s_tau_grads(net)

        # (3) L_fp_2view on ONE single constant-curvature H^d: PURE bidirectional View A <-> View B cross-view KL ONLY
        fp_b = 0.0
        if in_fp and d_func_A is not None:
            act_s = torch.cat([(b.s.detach().abs() > b.eps_s).any(dim=(0, 2)) for b in net.banks], dim=0)
            act_caps = act_s & (diag_A > 1e-8) & (diag_B > 1e-8)
            idx_a = torch.nonzero(act_caps, as_tuple=False).squeeze(-1)
            if idx_a.numel() >= 8:
                z_u, _ = net.encode_all_capabilities()
                z_a = z_u[idx_a]
                d_H = net.proj.kappa_G * single_lorentz_dist(z_a, z_a)
                d_fA = d_func_A[idx_a][:, idx_a]
                d_fB = d_func_B[idx_a][:, idx_a]

                Na = int(idx_a.numel())
                eye_a = torch.eye(Na, device=device, dtype=torch.bool)
                tau_fp = float((d_fA[~eye_a].pow(2).std()).clamp(0.01, 0.08).item()) * 0.5

                log_H = F.log_softmax((-(d_H * d_H) / tau_fp).masked_fill(eye_a, -1e9), dim=-1)
                p_B = torch.softmax((-(d_fB * d_fB) / tau_fp).masked_fill(eye_a, -1e9), dim=-1)
                p_A = torch.softmax((-(d_fA * d_fA) / tau_fp).masked_fill(eye_a, -1e9), dim=-1)
                l_kl = 0.5 * (
                    (p_B * (p_B.clamp_min(1e-8).log() - log_H)).masked_fill(eye_a, 0.0).sum(dim=-1).mean()
                    + (p_A * (p_A.clamp_min(1e-8).log() - log_H)).masked_fill(eye_a, 0.0).sum(dim=-1).mean()
                )
                (ramp_fp * args.lambda_fp * l_kl).backward()
                fp_b = float(l_kl.item())

        # (4) L_flow: Single-H^d Cross-Layer Attention B_l + Exact FP32 CLIP Transport (NO s_birth)
        flow_b, cap_indeg_list, n_eff_list = 0.0, [], []
        shuf_real_val, shuf_perm_val = None, None
        shuf_check = (step in (flow_start + 1, p2_end, total_steps)) or (do_flow and step % 200 == 0)

        if do_flow:
            all_adj = [loc_l for loc_l in range(L_sel - 1) if net.is_adjacent_transition(loc_l)]
            n_fts = int(args.flow_trans_per_step)
            if n_fts <= 0 or n_fts >= len(all_adj) or shuf_check:
                active_adj = all_adj
            else:
                st = ((step - flow_start - 1) * n_fts) % len(all_adj)
                active_adj = [all_adj[(st + k) % len(all_adj)] for k in range(n_fts)]
            n_act_t = max(1, len(active_adj))
            flow_task_num = torch.zeros(T, device=device, dtype=torch.float64)
            flow_task_den = torch.zeros(T, device=device, dtype=torch.float64)

            for loc_l in active_adj:
                glob_src = layer_indices[loc_l]
                tp = trans_params[glob_src]
                bank_src = net.banks[loc_l]
                bank_dst = net.banks[loc_l + 1]
                q_src = bank_src.q_max
                q_dst = bank_dst.q_max

                with torch.no_grad():
                    of_s = out_flow_det[loc_l]
                    w_src = (of_s["g_cap"].unsqueeze(-1) * of_s["ca"]).view(T * b_flow_cur, 197, net.c_per_layer, q_src)
                    Y_src = torch.einsum("bncq,cqd->bncd", w_src.float(), of_s["D_hat"].float())
                    T_Y = net.flow.transport_capability_outputs(
                        Y_src,
                        traj["attn_w"][glob_src].reshape(T * b_flow_cur, 12, 197, 197),
                        traj["std_ln1"][glob_src].reshape(T * b_flow_cur, 197, 1),
                        traj["std_ln2"][glob_src].reshape(T * b_flow_cur, 197, 1),
                        float(bank_dst.h_bar_rms.item()),
                        tp["ln1_w"], tp["ov_h"], tp["ls1_w"],
                    )
                    del w_src, Y_src

                    E_eff_dst = bank_dst.effective_read_vectors().detach()
                    E_hat_dst = E_eff_dst - E_eff_dst.mean(dim=-1, keepdim=True)
                    h_cf_tilde = bank_dst.calibrate_h_tilde(traj["h_cf_next"][glob_src].reshape(T * n_flow_tok, 768))
                    pre_cf = (torch.matmul(h_cf_tilde, E_eff_dst.view(bank_dst.M_tot, 768).T) + bank_dst.b_enc.detach().view(1, -1)).view(T * n_flow_tok, net.c_per_layer, q_dst)
                    th_dst = bank_dst.theta.detach().view(1, net.c_per_layer, q_dst)
                    is_diff_dst = (bank_dst.rw_mode == "differential")
                    if is_diff_dst:
                        E_ref_eff_dst = bank_dst.effective_ref_read_vectors().detach()
                        E_ref_hat_dst = E_ref_eff_dst - E_ref_eff_dst.mean(dim=-1, keepdim=True)
                        pre_ref_cf = (torch.matmul(h_cf_tilde, E_ref_eff_dst.view(bank_dst.M_tot, 768).T) + bank_dst.b_ref.detach().view(1, -1)).view(T * n_flow_tok, net.c_per_layer, q_dst)
                        lam_dst = bank_dst.lam_diff.detach().float().clamp(0.0, 1.5).view(1, net.c_per_layer, q_dst)
                        delta_cf = native_gelu(pre_cf) - lam_dst * native_gelu(pre_ref_cf)
                        a_cf = delta_cf * (delta_cf.abs() > th_dst).float()
                    else:
                        E_ref_hat_dst, pre_ref_cf, lam_dst = None, None, None
                        a_cf = native_gelu(pre_cf) * (pre_cf > th_dst).float()
                    a_real_det = a_layers_det[loc_l + 1].float().reshape(T * n_flow_tok, net.c_per_layer, q_dst)

                    s_act_dst = (bank_dst.s.detach().abs() > bank_dst.eps_s).any(dim=0)  # [C_l, q_dst]
                    m_u = s_act_dst.unsqueeze(0).float() * ((a_real_det.abs() > 0.0) | (a_cf.abs() > 0.0)).float()
                    h_next_flow = _gather_per_task_imgs(traj["h_ln2"][glob_src + 1], flow_sel_gpu)
                    dh_step = (h_next_flow - traj["h_cf_next"][glob_src]).reshape(T * n_flow_tok, 768).float()
                    dh_tilde = dh_step / (safe_signed_scale(bank_dst.ln2_w, 1e-6) * bank_dst.h_bar_rms.clamp_min(1e-6))
                    dpre_true = torch.matmul(dh_tilde, E_eff_dst.view(bank_dst.M_tot, 768).T).view(T * n_flow_tok, net.c_per_layer, q_dst)
                    if is_diff_dst:
                        du_ref_true = torch.matmul(dh_tilde, E_ref_eff_dst.view(bank_dst.M_tot, 768).T).view(T * n_flow_tok, net.c_per_layer, q_dst)
                        den_pre_mat = (dpre_true ** 2 + (lam_dst ** 2) * (du_ref_true ** 2)) * m_u
                        den_pre = den_pre_mat.sum().clamp_min(1e-8)
                    else:
                        du_ref_true = None
                        den_pre = ((dpre_true * m_u) ** 2).sum().clamp_min(1e-8)
                    da_true = (a_real_det - a_cf) * s_act_dst.unsqueeze(0).float()
                    den_act = (da_true ** 2).sum().clamp_min(1e-8)

                # Unbroken gradient chain: L_flow -> B_l -> v_src, v_dst -> proj + (E_raw, [E_ref_raw], D_raw, ...)
                _, v_live = net.encode_all_capabilities()
                B_l, _ = net.flow.compute_attention(
                    v_live[net.layer_slice(loc_l)], v_live[net.layer_slice(loc_l + 1)], loc_l, update_ema=True
                )

                with torch.no_grad():
                    act_src = (bank_src.s.detach().abs() > bank_src.eps_s).any(dim=(0, 2))
                    act_dst = s_act_dst.any(dim=-1)
                    if act_dst.any() and act_src.any():
                        B_sub = B_l[act_dst][:, act_src]
                        cap_indeg_list.append(float((B_sub > 1e-3).sum(dim=1).float().mean().item()))
                        col_s = B_sub.sum(dim=0).clamp_min(0.0)
                        if col_s.sum() > 1e-8:
                            p_col = col_s / col_s.sum()
                            n_eff_list.append(float(torch.exp(-(p_col * p_col.clamp_min(1e-12).log()).sum()).item()))

                if is_diff_dst:
                    du_hat, du_ref_hat = net.flow.apply_routed_dual_read_transport(B_l, T_Y, E_hat_dst, E_ref_hat_dst)
                    delta_hat = native_gelu(pre_cf + du_hat) - lam_dst * native_gelu(pre_ref_cf + du_ref_hat)
                    a_hat = TwoSidedMagGateFn.apply(
                        delta_hat.reshape(T * n_flow_tok, bank_dst.M_tot),
                        th_dst.view(bank_dst.M_tot),
                        bank_dst.eps_tau,
                    ).view(T * n_flow_tok, net.c_per_layer, q_dst)
                    err_p_mat = ((dpre_true - du_hat) ** 2 + (lam_dst ** 2) * ((du_ref_true - du_ref_hat) ** 2)) * m_u
                else:
                    dpre_hat = net.flow.apply_routed_read_transport(B_l, T_Y, E_hat_dst)
                    u_hat_flat = (pre_cf + dpre_hat).reshape(T * n_flow_tok, bank_dst.M_tot)
                    a_hat = JumpGELUFn.apply(u_hat_flat, bank_dst.theta.detach().view(bank_dst.M_tot), bank_dst.eps_j).view(T * n_flow_tok, net.c_per_layer, q_dst)
                    err_p_mat = ((dpre_true - dpre_hat) * m_u) ** 2
                    den_pre_mat = (dpre_true * m_u) ** 2

                da_pred = (a_hat - a_cf) * s_act_dst.unsqueeze(0).float()
                if is_v72_or_73:
                    err_p5d = err_p_mat.view(T, T, -1, net.c_per_layer, q_dst)
                    den_p5d = den_pre_mat.view(T, T, -1, net.c_per_layer, q_dst)
                    l_pre_st = err_p5d.sum(dim=(2, 3, 4)) / den_p5d.sum(dim=(2, 3, 4)).clamp_min(1e-8)
                    err_a5d = (da_true - da_pred).view(T, T, -1, net.c_per_layer, q_dst)
                    den_a5d = da_true.view(T, T, -1, net.c_per_layer, q_dst)
                    l_act_st = (err_a5d ** 2).sum(dim=(2, 3, 4)) / (den_a5d ** 2).sum(dim=(2, 3, 4)).clamp_min(1e-8)
                    l_pre = (W_st * l_pre_st).sum() / float(T)
                    l_act = (W_st * l_act_st).sum() / float(T)
                    l_fl = 0.5 * l_pre + 0.5 * l_act
                else:
                    l_pre = err_p_mat.sum() / den_pre
                    l_act = ((da_true - da_pred) ** 2).sum() / den_act
                    l_fl = 0.5 * l_pre + 0.5 * l_act

                with torch.no_grad():
                    da_err_t = ((da_true - da_pred.detach()).view(T, n_flow_tok, net.c_per_layer, q_dst) ** 2).sum(dim=(1, 2, 3)).double()
                    da_den_t = (da_true.view(T, n_flow_tok, net.c_per_layer, q_dst) ** 2).sum(dim=(1, 2, 3)).double()
                    flow_task_num += da_err_t
                    flow_task_den += da_den_t

                if shuf_check:
                    with torch.no_grad():
                        act_src_idx = torch.nonzero(act_src, as_tuple=False).squeeze(-1)
                        perm_c = torch.arange(B_l.shape[1], device=device)
                        if act_src_idx.numel() > 1:
                            perm_c[act_src_idx] = act_src_idx[torch.randperm(int(act_src_idx.numel()), generator=gen).to(device)]
                        if is_diff_dst:
                            du_sh, du_ref_sh = net.flow.apply_routed_dual_read_transport(B_l[:, perm_c], T_Y, E_hat_dst, E_ref_hat_dst)
                            delta_sh = native_gelu(pre_cf + du_sh) - lam_dst * native_gelu(pre_ref_cf + du_ref_sh)
                            a_sh = delta_sh * (delta_sh.abs() > th_dst).float()
                            ep_sh_mat = ((dpre_true - du_sh) ** 2 + (lam_dst ** 2) * ((du_ref_true - du_ref_sh) ** 2)) * m_u
                        else:
                            dpre_sh = net.flow.apply_routed_read_transport(B_l[:, perm_c], T_Y, E_hat_dst)
                            u_sh = pre_cf + dpre_sh
                            a_sh = native_gelu(u_sh) * (u_sh > th_dst).float()
                            ep_sh_mat = ((dpre_true - dpre_sh) * m_u) ** 2
                        da_sh = (a_sh - a_cf) * s_act_dst.unsqueeze(0).float()
                        if is_v72_or_73:
                            ep_sh5 = ep_sh_mat.view(T, T, -1, net.c_per_layer, q_dst)
                            lp_s_st = ep_sh5.sum(dim=(2, 3, 4)) / den_p5d.sum(dim=(2, 3, 4)).clamp_min(1e-8)
                            ea_sh5 = (da_true - da_sh).view(T, T, -1, net.c_per_layer, q_dst)
                            la_s_st = (ea_sh5 ** 2).sum(dim=(2, 3, 4)) / (den_a5d ** 2).sum(dim=(2, 3, 4)).clamp_min(1e-8)
                            l_fl_sh = (W_st * (0.5 * lp_s_st + 0.5 * la_s_st)).sum() / float(T)
                        else:
                            lp_s = ep_sh_mat.sum() / den_pre
                            la_s = ((da_true - da_sh) ** 2).sum() / den_act
                            l_fl_sh = 0.5 * lp_s + 0.5 * la_s
                        shuf_real_val = (shuf_real_val or 0.0) + float(l_fl.item()) / float(n_act_t)
                        shuf_perm_val = (shuf_perm_val or 0.0) + float(l_fl_sh.item()) / float(n_act_t)

                (ramp_flow * args.lambda_flow * l_fl / float(n_act_t)).backward()
                flow_b += float(l_fl.item()) / float(n_act_t)
                del T_Y, B_l, l_pre, a_hat, da_pred, l_act, l_fl

            last_flow_by_task = {
                TASKS_3[t]: round(float((flow_task_num[t] / flow_task_den[t].clamp_min(1e-12)).item()), 6)
                for t in range(T)
            }

        del traj, a_layers_det, out_flow_det

        lk_g = _check_geom_isolation(net, snap_before_geom)
        assert lk_g == 0.0, f"Gradient leak into s/tau_cap: {lk_g}"

        # (5) MHRON 7.3 Unified In-Domain Terminal Functional Fidelity (strictly outside lk_g isolation window)
        term_b, term_cos_b, term_kl_b = 0.0, 0.0, 0.0
        if is_v73 and step > term_start:
            omega_term = float(args.lambda_term) * min(
                1.0, float(step - term_start) / float(max(1, term_ramp_end - term_start))
            )
            pf_snap = None
            if not term_verified:
                pf_snap = {
                    n: (p.grad.detach().clone() if p.grad is not None else None)
                    for n, p in list(net.proj.named_parameters()) + list(net.flow.named_parameters())
                }
            t_stats = _run_terminal_fidelity_step(
                net=net, wrapper=wrapper, heads=heads, experts=experts,
                hb4_b=hb4_b, dom_b_cpu=dom_b_cpu,
                omega_term=omega_term, temp_kl=args.term_temp, beta_kl=args.term_beta, device=device,
            )
            term_b = t_stats["term_total"]
            term_cos_b = t_stats["term_cos"]
            term_kl_b = t_stats["term_kl"]
            if not term_verified:
                assert all(p.grad is None for p in wrapper.parameters()), "L_terminal leaked into frozen CLIP wrapper!"
                assert all(p.grad is None for tk in heads for p in heads[tk].parameters()), "L_terminal leaked into frozen head!"
                for n, p in list(net.proj.named_parameters()) + list(net.flow.named_parameters()):
                    g_old = pf_snap[n]
                    if p.grad is not None:
                        diff_pf = p.grad if g_old is None else (p.grad - g_old)
                        assert float(diff_pf.abs().max().item()) == 0.0, f"L_terminal leaked into proj/flow param {n}"
                term_verified = True
                print(f"[Terminal Verify step={step}] omega={omega_term:.3f} term={term_b:.4f} (cos={term_cos_b:.4f}, kl={term_kl_b:.4f}) | wrapper/heads/proj/flow leak=0.0", flush=True)
        del hb4_b

        assert math.isfinite(fvu_b) and math.isfinite(fp_b) and math.isfinite(flow_b) and math.isfinite(term_b), f"NaN at step {step}"

        if is_v73 and step <= sp_start:
            for b in net.banks:
                assert float(b.theta.abs().max().item()) == 0.0 and float(b.tau_cap.abs().max().item()) == 0.0, "Non-zero threshold during burn-in!"
                b.theta.grad = None
                b.tau_cap.grad = None

        net.project_orthogonal_grads_()
        nn.utils.clip_grad_norm_(ed_params + gb_params, 1.0)
        nn.utils.clip_grad_norm_(s_params + th_params + tau_params, 1.0)
        nn.utils.clip_grad_norm_(list(net.proj.parameters()) + list(net.flow.parameters()), 1.0)

        opt_rw_vec.step()
        opt_rw_s.step()
        opt_geom.step()
        _apply_proximal_s_(
            net, cur_lr_s, ramp_sp, args.lambda_s_l1, args.lambda_comp_grp, args.lambda_cap_grp
        )
        net.project_unit_norms_and_clamp_()
        _project_bank_adamw_momentum_(opt_rw_vec, net)

        log_every = 10 if args.smoke else 100
        if step % log_every == 0 or step in (1, sp_start + 1, org_start + 1, flow_start + 1, term_start, term_start + 1, total_steps):
            ind_s = f"{sum(cap_indeg_list)/len(cap_indeg_list):.2f}" if cap_indeg_list else "n/a"
            neff_s = f"{sum(n_eff_list)/len(n_eff_list):.1f}" if n_eff_list else "n/a"
            term_s = f" L_term={term_b:.4f}({term_cos_b:.4f}/{term_kl_b:.4f})" if (is_v73 and step > term_start) else ""
            print(
                f"[Step {step:4d}/{total_steps}] fvu_b={fvu_b:.5f} L0_eff={l0e_b:.1f} L_fp={fp_b:.4f} L_flow={flow_b:.5f}{term_s} "
                f"g_sp={g_sp_b:.3f} cap_deg={ind_s} N_eff={neff_s} lk={lk_g:.0e} t={time.time()-t_train:.1f}s",
                flush=True,
            )

        check_guard = (
            (not args.smoke and step % 100 == 0 and (step >= flow_start or (is_v72_or_73 and step >= 200)))
            or (args.smoke and step == total_steps)
            or shuf_check
        )
        if check_guard or (step % log_every == 0 and step >= flow_start):
            val_snap = evaluate_capability_heldout(net, wrapper, probe, experts, device, split_key="val_idx")
            if not args.smoke and step >= 200 and step % 100 == 0:
                rw_rows = val_snap["in_domain_per_layer"] if (is_v72_or_73 or is_v71_e) else val_snap["per_layer"]
                for loc_l, row in enumerate(rw_rows):
                    if float(row["max_fvu"]) > 0.05:
                        rec_weights[loc_l] = min(8.0, rec_weights[loc_l] * 1.3)
            shuf_s = ""
            if shuf_real_val is not None and shuf_perm_val is not None:
                shuf_s = f" | shuf_B: real={shuf_real_val:.5f} shuf={shuf_perm_val:.5f} deg={shuf_perm_val - shuf_real_val:+.5f}"
            mon_row = {
                "step": step,
                "max_FVU_tl": round(val_snap["max_fvu_all"], 6),
                "mean_FVU": round(val_snap["mean_fvu_all"], 6),
                "in_dom_max_FVU": round(val_snap["in_domain_max_fvu_all"], 6),
                "in_dom_mean_FVU": round(val_snap["in_domain_mean_fvu_all"], 6),
                "offdiag_mean_FVU": round(val_snap["offdiag_mean_fvu_all"], 6),
                "L0_eff": round(val_snap["mean_l0_eff_all"], 1),
                "L0_used": round(val_snap["mean_l0_used_all"], 1),
                "C_active_total": val_snap["C_active_total"],
                "C_active_per_layer": val_snap["C_active_per_layer"],
                "shared_cap_ratio": val_snap["shared_cap_ratio"],
                "mean_q_eff": val_snap["mean_q_eff"],
                "g_cap_active_frac": val_snap["g_cap_active_frac"],
                "coactive_caps": val_snap["mean_coactive_caps_per_tok"],
                "shuf_B_deg": round(shuf_perm_val - shuf_real_val, 6) if (shuf_real_val is not None and shuf_perm_val is not None) else None,
                "flow_fvu_by_task": last_flow_by_task,
                "term_total": round(term_b, 5) if (is_v73 and step > term_start) else None,
            }
            monitor_history.append(mon_row)
            flow_t_s = f" | flow_t={last_flow_by_task}" if last_flow_by_task is not None else ""
            print(
                f"  [Monitor step={step}] pooled={mon_row['mean_FVU']:.5f}/{mon_row['max_FVU_tl']:.5f} "
                f"in_dom={mon_row['in_dom_mean_FVU']:.5f}/{mon_row['in_dom_max_FVU']:.5f} off={mon_row['offdiag_mean_FVU']:.5f} "
                f"L0_u/e={mon_row['L0_used']:.1f}/{mon_row['L0_eff']:.1f} C_act={mon_row['C_active_total']}/{net.N_cap} {mon_row['C_active_per_layer']} "
                f"q_eff={mon_row['mean_q_eff']} g_act={mon_row['g_cap_active_frac']:.3f} coact={mon_row['coactive_caps']:.1f} "
                f"sh={mon_row['shared_cap_ratio']:.3f}{shuf_s}{flow_t_s}",
                flush=True,
            )

        if is_v73 and (not args.smoke) and step == term_start:
            val_900 = evaluate_capability_heldout(net, wrapper, probe, experts, device, split_key="val_b_fp")
            ckpt900_path = os.path.join(args.out_dir, "capability_crosscoder_step900.pt")
            torch.save({
                "version": "mhron_v73_differential_rw_pre_terminal_step900",
                "rw_mode": net.rw_mode,
                "data_mode": args.data_mode,
                "fp_refresh": fp_refresh,
                "alpha_cross": alpha_used,
                "native_seed_frac": float(args.native_seed_frac),
                "layer_indices": list(layer_indices),
                "c_per_layer": int(args.c_per_layer),
                "q_max_per_layer": list(net.q_max_per_layer),
                "q_max": int(net.q_max),
                "geom_dim": int(args.geom_dim),
                "beta_pop": float(args.beta_pop),
                "banks_state_dict": net.banks.state_dict(),
                "proj_state_dict": net.proj.state_dict(),
                "flow_state_dict": net.flow.state_dict(),
                "final_val": val_900,
            }, ckpt900_path)
            step900_snapshot = {
                "step": int(step),
                "ckpt": ckpt900_path,
                "val_b_fp": val_900,
                "diff_param_stats": _collect_diff_param_stats(net),
            }
            print(
                f"[Step-900 Pre-Terminal Snapshot] saved {ckpt900_path} | val_b_fp in_dom={val_900['in_domain_mean_fvu_all']:.5f}/{val_900['in_domain_max_fvu_all']:.5f} "
                f"L0_used={val_900['mean_l0_used_all']:.1f} C_act={val_900['C_active_total']}/{net.N_cap}",
                flush=True,
            )

    final_val_split = "val_b_fp" if (is_v72_or_73 and "val_b_fp" in probe) else "val_idx"
    final_val = evaluate_capability_heldout(net, wrapper, probe, experts, device, split_key=final_val_split)
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 3) if torch.cuda.is_available() else 0.0
    sampler_summary = sampler.summary() if sampler is not None else None
    diff_param_stats = _collect_diff_param_stats(net)
    ckpt_name = "capability_crosscoder_smoke.pt" if args.smoke else "capability_crosscoder.pt"
    ckpt_path = os.path.join(args.out_dir, ckpt_name)
    ckpt_ver = (
        "mhron_v73_differential_rw_terminal"
        if is_v73
        else (
            "mhron_v72_expression_enhancement"
            if is_v72
            else ("mhron_v71_experiment_e" if is_v71_e else ("mhron_v71_experiment_d" if is_v71 else "mhron_v70_final_stabilization"))
        )
    )
    exp_label = (
        f"MHRON_7.3_Differential_RW_Terminal_alpha{str(alpha_used).replace('.', '')}"
        if is_v73
        else (
            f"MHRON_7.2_Expression_Enhancement_alpha{str(alpha_used).replace('.', '')}"
            if is_v72
            else (
                "MHRON_7.1_Experiment_E_taskfocus_75own_25cross"
                if is_v71_e
                else ("MHRON_7.1_Experiment_D_data_coverage_and_fp_refresh_50" if is_v71 else "MHRON_7.0_Final_Stabilization")
            )
        )
    )
    sched_note = (
        f"Differential RW (rw_mode={net.rw_mode}), functional R+W init, two-sided mag gate, burn-in 0-{sp_start}, "
        f"org/flow {org_start}-{flow_end}, terminal {term_start}-{total_steps} (omega={args.lambda_term}, T={args.term_temp}, beta={args.term_beta})."
        if is_v73
        else (
            f"q_l={list(net.q_max_per_layer)}, native_seed={args.native_seed_frac}, L0_used, delayed 0-300/300-900/900-1500, alpha_cross={alpha_used}, fp_refresh={fp_refresh}."
            if is_v72
            else (
                f"Task-focused batching ({args.n_own_per_t} own + {T-1}*{args.n_other_each} shared cross-task = 75/25 RW; 2 own + 1 shared Flow) + fp_refresh={fp_refresh}."
                if is_v71_e
                else ("Changed data coverage (4:4:4 RW, 1:1:1 Flow, 392/task/view 2-view, 196/task init_calib) AND fp_refresh=50 (vs 25 in 7.0)." if is_v71 else "")
            )
        )
    )
    torch.save({
        "version": ckpt_ver,
        "rw_mode": net.rw_mode,
        "data_mode": args.data_mode,
        "fp_refresh": fp_refresh,
        "alpha_cross": alpha_used,
        "native_seed_frac": float(args.native_seed_frac) if is_v72_or_73 else 0.0,
        "layer_indices": list(layer_indices),
        "c_per_layer": int(args.c_per_layer),
        "q_max_per_layer": list(net.q_max_per_layer),
        "q_max": int(net.q_max),
        "geom_dim": int(args.geom_dim),
        "beta_pop": float(args.beta_pop),
        "banks_state_dict": net.banks.state_dict(),
        "proj_state_dict": net.proj.state_dict(),
        "flow_state_dict": net.flow.state_dict(),
        "final_val": final_val,
    }, ckpt_path)

    summary = {
        "experiment_label": exp_label,
        "rw_mode": net.rw_mode,
        "schedule_note": sched_note,
        "ckpt": ckpt_path,
        "ckpt_sha256": sha256_file(ckpt_path),
        "git_commit": get_git_commit(),
        "args": vars(args),
        "fp_refresh_used": fp_refresh,
        "ln2_weight_audit": stats["ln2_audit"],
        "n_init_calib_imgs": stats["n_calib_imgs"],
        "split_verification": probe.get("verification"),
        "sampler_coverage": sampler_summary,
        "last_flow_fvu_by_task": last_flow_by_task,
        "seed_stats": seed_stats_list if is_v73 else None,
        "diff_param_stats": diff_param_stats,
        "step900_pre_terminal_snapshot": step900_snapshot,
        "peak_vram_gb": peak_vram_gb,
        "final_val": final_val,
        "monitor_history": monitor_history,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_name = "train_capability_smoke_report.json" if args.smoke else "train_capability_report.json"
    with open(os.path.join(args.out_dir, rep_name), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[DONE] Saved {ckpt_path} | final max_FVU={final_val['max_fvu_all']:.5f} "
        f"C_act={final_val['C_active_total']}/{net.N_cap} q_eff={final_val['mean_q_eff']} elapsed={summary['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
