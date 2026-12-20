"""Stage 2A + 2B Front-End: Native 768D (Residual + Attention-OV) computational graph
extraction & 64-dim directed graph structural role features.

Strictly task-ID-free, absolute-layer-ID-free, validation-image-free, and inductively
isolated from held-out primitives (held-out atoms never enter lift marginals, multi-hop
transition anchors, GraphSAGE neighbor averages, or role feature z-score statistics).
"""
from __future__ import annotations
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import time
import numpy as np
import torch
from torch.nn import functional as F
from ..common.model_io import load_frozen_base_bundle, load_hf_task_splits
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision, quick_gelu_exact
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .data import bind_nodes, encoder_layers, load_or_build
from .model import specific_connection_target


GRAPH_FORMAT = 'native_rw_twera_attn_graph_v1'
DENSE_GRAPH_FORMAT = 'native_rw_twera_attn_dense_graph_v2'
CALIBRATION_BETAS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.25)
LIFT_SWEEP_THRESHOLDS = (1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
SUPERPOSITION_DENSITIES = (0.01, 0.05, 0.10)

ROLE_FEATURE_NAMES = (
    # Block 1: Activation & 197-token spatial role (12)
    'log1p_act_rms', 'act_mean_over_rms', 'neg_lobe_frac', 'pos_gate_frac',
    'gate_rms', 'gate_std', 'cls_vs_total_rms_ratio', 'patch_spatial_entropy',
    'image_selectivity_ipr', 'log1p_write_norm', 'log1p_read_norm', 'attn_routing_ratio',
    # Block 2: In-edge role (10)
    'has_upstream', 'log1p_in_degree', 'in_entropy', 'in_ipr_norm',
    'in_lift_mean', 'in_lift_max_log', 'in_lift_p90_log', 'in_twera_log_sum',
    'in_excitatory_mass_frac', 'in_consistency_abs_mean',
    # Block 3: Out-edge role (10)
    'has_downstream', 'log1p_out_degree', 'out_entropy', 'out_ipr_norm',
    'out_lift_mean', 'out_lift_max_log', 'out_lift_p90_log', 'out_twera_log_sum',
    'out_excitatory_mass_frac', 'out_consistency_abs_mean',
    # Block 4: Weight polarity & Directed GraphWave ECF wavelets (10)
    'out_net_polarity', 'in_net_polarity', 'out_coact_amp_log', 'in_coact_amp_log',
    'gw_cos_w0.5', 'gw_sin_w0.5', 'gw_cos_w1.5', 'gw_sin_w1.5', 'gw_cos_w3.0', 'gw_sin_w3.0',
    # Block 5: Multi-hop directed diffusion & inductive GraphSAGE (22)
    'has_hop2_out', 'hop2_out_entropy', 'hop2_out_ipr_norm', 'hop2_out_net_polarity',
    'has_hop3_out', 'hop3_out_entropy', 'hop3_out_ipr_norm',
    'has_hop2_in', 'hop2_in_entropy', 'hop2_in_ipr_norm',
    'co_child_peer_energy', 'co_parent_peer_energy',
    'sage_in_cls_ratio', 'sage_in_patch_entropy', 'sage_in_img_ipr', 'sage_in_neg_lobe', 'sage_in_in_entropy',
    'sage_out_cls_ratio', 'sage_out_patch_entropy', 'sage_out_img_ipr', 'sage_out_neg_lobe', 'sage_out_out_entropy',
)
assert len(ROLE_FEATURE_NAMES) == 64


def quick_gelu_deriv(z):
    """Exact derivative of OpenAI CLIP QuickGELU(z) = z * sigmoid(1.702 * z)."""
    s = torch.sigmoid(1.702 * z)
    return s + 1.702 * z * s * (1.0 - s)


def ln_jacobian_apply(dx, x_pre, ln_mod):
    """Exact float32 Jacobian of LayerNorm(x_pre; eps, weight) applied to dx [..., D]."""
    D = x_pre.shape[-1]
    xm = x_pre - x_pre.mean(dim=-1, keepdim=True)
    inv_std = (xm.square().mean(dim=-1, keepdim=True) + float(ln_mod.eps)).rsqrt()
    yhat = xm * inv_std / math.sqrt(D)
    dxc = dx - dx.mean(dim=-1, keepdim=True)
    proj = dxc - (dxc * yhat).sum(dim=-1, keepdim=True) * yhat
    return (proj * inv_std) * ln_mod.weight.detach().to(device=dx.device, dtype=dx.dtype)


@torch.no_grad()
def exact_attn_probs(post_ln1, sa):
    """Recover exact [B, H, T, T] frozen attention probabilities from q_proj/k_proj."""
    B, T, _ = post_ln1.shape
    H, dh = sa.num_heads, sa.head_dim
    q = sa.q_proj(post_ln1).reshape(B, T, H, dh).permute(0, 2, 1, 3)
    k = sa.k_proj(post_ln1).reshape(B, T, H, dh).permute(0, 2, 1, 3)
    return (torch.matmul(q, k.transpose(-1, -2)) * (dh ** -0.5)).softmax(dim=-1)


def attn_ov_apply(dh_ln1, attn_probs, self_attn_mod):
    """Apply frozen multi-head Self-Attention OV routing to dh_ln1 [..., T, D]."""
    H, dh = self_attn_mod.num_heads, self_attn_mod.head_dim
    Wv = self_attn_mod.v_proj.weight.detach().to(device=dh_ln1.device, dtype=dh_ln1.dtype)
    Wo = self_attn_mod.out_proj.weight.detach().to(device=dh_ln1.device, dtype=dh_ln1.dtype)
    lead = dh_ln1.shape[:-2]
    T, D = dh_ln1.shape[-2], dh_ln1.shape[-1]
    v = F.linear(dh_ln1, Wv).reshape(*lead, T, H, dh)
    if dh_ln1.ndim == 3:
        # [B, T, H, dh] -> [B, H, T, dh], attn_probs [H, T, S] or [B, H, T, S]
        v = v.permute(0, 2, 1, 3)
        ap = attn_probs[None] if attn_probs.ndim == 3 else attn_probs
        routed = torch.matmul(ap, v).permute(0, 2, 1, 3).reshape(*lead, T, D)
    elif dh_ln1.ndim == 4:
        # [M, K, T, H, dh] -> [M, K, H, T, dh], attn_probs [M, H, T, S]
        v = v.permute(0, 1, 3, 2, 4)
        ap = attn_probs[:, None] if attn_probs.ndim == 4 else attn_probs
        routed = torch.matmul(ap, v).permute(0, 1, 3, 2, 4).reshape(*lead, T, D)
    else:
        raise ValueError(f'Unexpected dh_ln1 ndim={dh_ln1.ndim}')
    return F.linear(routed, Wo)


@torch.no_grad()
def capture_reference_block_states(cfg, dictionary, bundle, active, device, cached_reference=None):
    """Capture exact pre/post-LN1 and pre/post-LN2 on the exact training reference images."""
    c = cfg.stage2
    rng = np.random.default_rng(c.seed)
    tasks = list(dictionary.registered_tasks)
    nr, remainder = divmod(c.ref_images_total, len(tasks))
    refs = {}
    for pos, task in enumerate(tasks):
        ds_task, _, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        ids = rng.permutation(len(ds_task)).tolist()
        nv = min(max(c.val_unseen_trajectories * 3, 16), len(ids) // 3)
        nt = min(max(c.train_trajectories * 3, 32), len(ids) - nv)
        vi, ti = ids[:nv], ids[nv:nv + nt]
        if set(vi) & set(ti):
            raise RuntimeError('Train/val reference image pool overlap detected')
        ri = ti[:min(len(ti), nr + int(pos < remainder))]
        if set(vi) & set(ri):
            raise RuntimeError('Reference image leaked from validation split')
        if ri:
            refs[task] = torch.stack([ds_task[i][0].float() for i in ri])
    if not refs:
        raise RuntimeError('Empty reference images for graph extraction')

    cap = {ell: {'pre_ln1': [], 'post_ln1': [], 'pre_ln2': [], 'post_ln2': []} for ell in active}
    for task, pixels in refs.items():
        with bind_nodes(bundle.base_vision, dictionary, task=task) as model:
            elayers = encoder_layers(model)
            for chunk in pixels.split(8):
                handles = []
                buf = {ell: {} for ell in active}
                for ell in active:
                    def mk1(i):
                        return lambda _m, a, o: buf[i].update({
                            'pre_ln1': a[0].detach().float().cpu(),
                            'post_ln1': o.detach().float().cpu(),
                        })
                    def mk2(i):
                        return lambda _m, a, o: buf[i].update({
                            'pre_ln2': a[0].detach().float().cpu(),
                            'post_ln2': o.detach().float().cpu(),
                        })
                    handles.append(elayers[ell].layer_norm1.register_forward_hook(mk1(ell)))
                    handles.append(elayers[ell].layer_norm2.register_forward_hook(mk2(ell)))
                try:
                    model(pixel_values=chunk.to(device=device, dtype=torch.float32))
                finally:
                    for h in handles:
                        h.remove()
                for ell in active:
                    for k in cap[ell]:
                        cap[ell][k].append(buf[ell][k])
    for ell in active:
        for k in cap[ell]:
            cap[ell][k] = torch.cat(cap[ell][k], dim=0)

    max_ref_diff = None
    if cached_reference is not None:
        max_ref_diff = max(
            float((cap[ell]['post_ln2'] - cached_reference[ell].float().cpu()).abs().max())
            for ell in active if ell in cached_reference
        )
        if max_ref_diff > 1e-4:
            raise RuntimeError(f'Captured post_ln2 drifted from cached reference: max_diff={max_ref_diff:.3e}')
    return cap, max_ref_diff


@torch.no_grad()
def build_layer_state(dictionary, block_states, vision_layers, ell, device):
    layer = dictionary.layers[ell]
    enabled_ids = torch.nonzero(layer.mask_matrix.any(dim=0), as_tuple=True)[0].to(device=device)
    r = layer.r.detach().to(device=device, dtype=torch.float32).index_select(0, enabled_ids)
    b = layer.b1.detach().to(device=device, dtype=torch.float32).index_select(0, enabled_ids)
    w = layer.w.detach().to(device=device, dtype=torch.float32).index_select(0, enabled_ids)
    bs = block_states[ell]
    post_ln1 = bs['post_ln1'].to(device=device, dtype=torch.float32)
    post_ln2 = bs['post_ln2'].to(device=device, dtype=torch.float32)
    pre_ln1 = bs['pre_ln1'].to(device=device, dtype=torch.float32)
    pre_ln2 = bs['pre_ln2'].to(device=device, dtype=torch.float32)
    sa = vision_layers[ell].self_attn
    z = F.linear(post_ln2, r, b)  # [M, T, N_enabled]
    a = quick_gelu_exact(z)
    g = quick_gelu_deriv(z)
    ap = exact_attn_probs(post_ln1, sa).detach()
    return {
        'layer': ell,
        'dict_ids': enabled_ids,
        'r': r, 'b': b, 'w': w,
        'r_mag': r.norm(dim=-1),
        'w_mag': w.norm(dim=-1),
        'z': z, 'a': a, 'g': g,
        'pre_ln1': pre_ln1,
        'pre_ln2': pre_ln2,
        'attn_probs': ap,
        'ln1': vision_layers[ell].layer_norm1,
        'ln2': vision_layers[ell].layer_norm2,
        'self_attn': sa,
    }


@torch.no_grad()
def compute_base_node_features(st):
    """Compute the 11 activation/spatial/norm descriptors (12th is attn_routing_ratio)."""
    a, z, g = st['a'], st['z'], st['g']  # [M, T, N]
    M_img, T_tok, _ = a.shape
    a2 = a.square()
    act_rms = a2.mean(dim=(0, 1)).clamp_min(1e-24).sqrt()
    act_mean = a.mean(dim=(0, 1))
    neg_lobe_frac = (a < -0.01).float().mean(dim=(0, 1))
    pos_gate_frac = (z > 0.0).float().mean(dim=(0, 1))
    gate_rms = g.square().mean(dim=(0, 1)).clamp_min(1e-24).sqrt()
    gate_std = g.std(dim=(0, 1), unbiased=False)

    cls_rms = a2[:, 0, :].mean(dim=0).clamp_min(1e-24).sqrt()
    cls_ratio = (cls_rms / (act_rms + 1e-8)).clamp(0.0, 20.0)

    if T_tok > 1:
        patch_e = a2[:, 1:, :].mean(dim=0)  # [T-1, N]
        p_sp = patch_e / patch_e.sum(dim=0, keepdim=True).clamp_min(1e-24)
        patch_ent = -(p_sp * p_sp.clamp_min(1e-24).log()).sum(dim=0) / math.log(T_tok - 1)
    else:
        patch_ent = torch.ones_like(act_rms)

    img_rms = a2.mean(dim=1).clamp_min(1e-24).sqrt()  # [M, N]
    img_ipr = img_rms.sum(dim=0).square() / (float(M_img) * img_rms.square().sum(dim=0).clamp_min(1e-24))

    return {
        'log1p_act_rms': act_rms.log1p().cpu().float(),
        'act_mean_over_rms': (act_mean / (act_rms + 1e-8)).clamp(-5.0, 5.0).cpu().float(),
        'neg_lobe_frac': neg_lobe_frac.cpu().float(),
        'pos_gate_frac': pos_gate_frac.cpu().float(),
        'gate_rms': gate_rms.cpu().float(),
        'gate_std': gate_std.cpu().float(),
        'cls_vs_total_rms_ratio': cls_ratio.cpu().float(),
        'patch_spatial_entropy': patch_ent.clamp(0.0, 1.0).cpu().float(),
        'image_selectivity_ipr': img_ipr.clamp(0.0, 1.0).cpu().float(),
        'log1p_write_norm': st['w_mag'].log1p().cpu().float(),
        'log1p_read_norm': st['r_mag'].log1p().cpu().float(),
    }


@torch.no_grad()
def compute_layer_pair_full_attribution(st_u, st_v, chunk_u=256):
    """Exact float32 Residual + 12-head Attention-OV attribution for all enabled (u -> v) pairs."""
    wu, rv = st_u['w'], st_v['r']
    au, gv = st_u['a'], st_v['g']
    M_img, T_tok, Nu = au.shape
    Nv = rv.shape[0]
    device = wu.device
    rv_t = rv.T.contiguous()

    # Static LN2 virtual weight A = w_tilde_u @ r_v^T
    ln2_w = st_v['ln2'].weight.detach().to(device=device, dtype=torch.float32)
    wt = (wu - wu.mean(dim=-1, keepdim=True)) * ln2_w[None, :]
    vw_ln2 = wt @ rv_t

    rms_tot = torch.zeros(Nu, Nv, device=device, dtype=torch.float32)
    signed_effect = torch.zeros(Nu, Nv, device=device, dtype=torch.float32)
    signed_cons = torch.zeros(Nu, Nv, device=device, dtype=torch.float32)
    attn_routing_ratio = torch.zeros(Nu, device=device, dtype=torch.float32)

    pre1, pre2, ap = st_v['pre_ln1'], st_v['pre_ln2'], st_v['attn_probs']
    ln1, ln2, sa = st_v['ln1'], st_v['ln2'], st_v['self_attn']
    denom_g = gv.square().mean(dim=1).clamp_min(1e-24).sqrt().mean(dim=0)

    for s0 in range(0, Nu, chunk_u):
        s1 = min(Nu, s0 + chunk_u)
        B = s1 - s0
        wu_c = wu[s0:s1]
        acc_r = torch.zeros(B, Nv, device=device, dtype=torch.float32)
        acc_s = torch.zeros(B, Nv, device=device, dtype=torch.float32)
        acc_ms = torch.zeros(B, Nv, device=device, dtype=torch.float32)
        acc_res_norm = torch.zeros(B, device=device, dtype=torch.float32)
        acc_attn_norm = torch.zeros(B, device=device, dtype=torch.float32)

        for m in range(M_img):
            dx_res = au[m, :, s0:s1].T[:, :, None] * wu_c[:, None, :]  # [B, T, D]
            dh2_res = ln_jacobian_apply(dx_res, pre2[m][None], ln2)
            dh1 = ln_jacobian_apply(dx_res, pre1[m][None], ln1)
            dx_attn = attn_ov_apply(dh1, ap[m], sa)
            dh2_attn = ln_jacobian_apply(dx_attn, pre2[m][None], ln2)

            acc_res_norm += dh2_res.square().mean(dim=(1, 2)).clamp_min(1e-24).sqrt()
            acc_attn_norm += dh2_attn.square().mean(dim=(1, 2)).clamp_min(1e-24).sqrt()

            dh2_tot = dh2_res + dh2_attn
            dz = torch.matmul(dh2_tot.reshape(B * T_tok, -1), rv_t).reshape(B, T_tok, Nv)
            da = dz * gv[m][None, :, :]
            ms = da.square().mean(dim=1)
            acc_r += ms.clamp_min(1e-24).sqrt()
            acc_s += da.mean(dim=1)
            acc_ms += ms

        rms_tot[s0:s1] = acc_r / float(M_img)
        s_mean = acc_s / float(M_img)
        ms_mean = acc_ms / float(M_img)
        signed_effect[s0:s1] = s_mean
        signed_cons[s0:s1] = (s_mean / (ms_mean.clamp_min(1e-24).sqrt() + 1e-12)).clamp(-1.0, 1.0)
        attn_routing_ratio[s0:s1] = acc_attn_norm / (acc_res_norm + acc_attn_norm + 1e-12)

    era_tot = rms_tot * st_v['w_mag'][None, :]
    twera_tot = rms_tot / (denom_g[None, :] + 1e-8)
    return {
        'vw_ln2': vw_ln2,
        'era_tot': era_tot,
        'twera_tot': twera_tot,
        'signed_effect': signed_effect,
        'signed_consistency': signed_cons,
        'attn_routing_ratio': attn_routing_ratio,
    }


@torch.no_grad()
def compute_enabled_global_lift(mat_sub, heldout_u_mask, heldout_v_mask, return_p_bar=False):
    """Global specificity lift Lambda_uv = p_uv / p_bar_v on enabled submatrix (zero heldout leakage)."""
    device = mat_sub.device
    ho_u = heldout_u_mask.to(device=device, dtype=torch.bool)
    ho_v = heldout_v_mask.to(device=device, dtype=torch.bool)
    vis_u = ~ho_u
    vis_v = ~ho_v
    if not bool(vis_u.any()) or not bool(vis_v.any()):
        raise ValueError('Need nonempty train-visible enabled source and target sets for lift')
    M_f = mat_sub.double().abs()
    row_sum = M_f[:, vis_v].sum(dim=1, keepdim=True).clamp_min(1e-20)
    p_all = M_f / row_sum
    p_bar = p_all[vis_u].mean(dim=0, keepdim=True).clamp_min(1e-20)
    lift = (p_all / p_bar).to(torch.float32)
    if return_p_bar:
        return lift, p_bar.squeeze(0).to(torch.float32)
    return lift


@torch.no_grad()
def pack_csr_layer_pair(source_dict_ids, target_dict_ids, lift_sub, twera_sub, signed_cons_sub, vw_ln2_sub, min_lift=1.5):
    """Pack variable-degree directed edges with lift >= min_lift into overflow-safe CSR."""
    n_u, n_v = int(lift_sub.shape[0]), int(lift_sub.shape[1])
    if source_dict_ids.numel() != n_u or target_dict_ids.numel() != n_v:
        raise ValueError('Dictionary ID length mismatch while packing CSR')
    mask = (lift_sub >= float(min_lift)).cpu()
    counts = mask.sum(dim=1, dtype=torch.int64)
    row_ptr = torch.zeros(n_u + 1, dtype=torch.int32)
    row_ptr[1:] = counts.cumsum(dim=0).to(torch.int32)

    rows, cols = torch.nonzero(mask, as_tuple=True)
    col_dtype = torch.int16 if n_v < 32767 else torch.int32
    lift_vals = lift_sub.cpu()[rows, cols].float().clamp_min(1e-12)
    tw_vals = twera_sub.cpu()[rows, cols].float().clamp_min(1e-12)
    sc_vals = signed_cons_sub.cpu()[rows, cols].float().clamp(-1.0, 1.0)
    vw_vals = vw_ln2_sub.cpu()[rows, cols].float().clamp(-60000.0, 60000.0)
    return {
        'source_dict_ids': source_dict_ids.cpu().to(torch.int32),
        'target_dict_ids': target_dict_ids.cpu().to(torch.int32),
        'row_ptr': row_ptr,
        'col_idx': cols.to(col_dtype),
        'log_lift': lift_vals.log().clamp(-60000.0, 60000.0).to(torch.float16),
        'log_twera': tw_vals.log().clamp(-60000.0, 60000.0).to(torch.float16),
        'signed_consistency': sc_vals.to(torch.float16),
        'vw_ln2': vw_vals.to(torch.float16),
        'min_lift_saved': float(min_lift),
        'nnz': int(cols.numel()),
        'num_sources': n_u,
        'num_targets': n_v,
    }


@torch.no_grad()
def filter_csr_layer_pair(csr, min_lift):
    """Losslessly tighten a saved CSR layer pair to any min_lift >= min_lift_saved."""
    min_lift = float(min_lift)
    if min_lift < float(csr['min_lift_saved']) - 1e-6:
        raise ValueError(f"Cannot relax CSR below saved min_lift={csr['min_lift_saved']}")
    log_thr = math.log(max(min_lift, 1e-12))
    keep = csr['log_lift'].float() >= log_thr
    row_ptr = csr['row_ptr'].to(torch.int64)
    n_u = int(csr['num_sources'])
    row_ids = torch.repeat_interleave(torch.arange(n_u, dtype=torch.int64), row_ptr[1:] - row_ptr[:-1])
    kept_rows = row_ids[keep]
    new_counts = torch.bincount(kept_rows, minlength=n_u)
    new_row_ptr = torch.zeros(n_u + 1, dtype=torch.int32)
    new_row_ptr[1:] = new_counts.cumsum(dim=0).to(torch.int32)
    new_cols = csr['col_idx'][keep]
    return {
        'source_dict_ids': csr['source_dict_ids'],
        'target_dict_ids': csr['target_dict_ids'],
        'row_ptr': new_row_ptr,
        'col_idx': new_cols,
        'log_lift': csr['log_lift'][keep],
        'log_twera': csr['log_twera'][keep],
        'signed_consistency': csr['signed_consistency'][keep],
        'vw_ln2': csr['vw_ln2'][keep],
        'min_lift_saved': min_lift,
        'nnz': int(new_cols.numel()),
        'num_sources': n_u,
        'num_targets': int(csr['num_targets']),
    }


def _row_entropy_and_ipr(P):
    """Normalized Shannon entropy and normalized inverse participation ratio of rows of P."""
    N_col = max(P.shape[1], 1)
    row_sum = P.sum(dim=1)
    active = row_sum > 1e-12
    ent = torch.zeros(P.shape[0], dtype=torch.float32, device=P.device)
    ipr = torch.zeros(P.shape[0], dtype=torch.float32, device=P.device)
    if N_col > 1 and bool(active.any()):
        Pa = P[active]
        ent[active] = -(Pa * Pa.clamp_min(1e-24).log()).sum(dim=1) / math.log(N_col)
        ipr[active] = (1.0 / Pa.square().sum(dim=1).clamp_min(1e-24)) / float(N_col)
    elif bool(active.any()):
        ipr[active] = 1.0
    return ent.clamp(0.0, 1.0), ipr.clamp(0.0, 1.0), active.float()


def _safe_masked_p90_max(vals, mask):
    """Compute per-row max and 90th-percentile log(vals) over masked active edges."""
    n_rows = vals.shape[0]
    mx = torch.zeros(n_rows, dtype=torch.float32, device=vals.device)
    p90 = torch.zeros(n_rows, dtype=torch.float32, device=vals.device)
    for r in range(n_rows):
        sel = vals[r][mask[r]]
        if sel.numel() == 0:
            continue
        ls = sel.clamp_min(1.0).log()
        mx[r] = ls.max()
        if ls.numel() == 1:
            p90[r] = ls[0]
        else:
            p90[r] = torch.quantile(ls.float(), 0.9)
    return mx, p90


@torch.no_grad()
def _edge_block_stats(W_mask, lift_mat, twera_mat, sc_mat, has_flag, device):
    """10-dim edge block + net polarity + coact amp for one direction (rows=nodes, cols=neighbors)."""
    n_u, n_v = lift_mat.shape
    mask = W_mask.to(device=device, dtype=torch.bool)
    lf = lift_mat.to(device=device, dtype=torch.float32)
    tw = twera_mat.to(device=device, dtype=torch.float32)
    sc = sc_mat.to(device=device, dtype=torch.float32)
    w_ex = (lf - 1.0).clamp_min(0.0) * mask.float()
    w_sum = w_ex.sum(dim=1)
    P = w_ex / w_sum[:, None].clamp_min(1e-12)
    ent, ipr, _ = _row_entropy_and_ipr(P)
    deg = mask.sum(dim=1).float()
    lift_mean = (lf * mask.float()).sum(dim=1) / deg.clamp_min(1.0)
    lift_max_log, lift_p90_log = _safe_masked_p90_max(lf, mask)
    tw_log_sum = (tw * mask.float()).sum(dim=1).clamp_min(0.0).log1p()
    excit_frac = (P * (sc > 0).float()).sum(dim=1)
    cons_abs = (P * sc.abs()).sum(dim=1)
    net_pol = (P * sc).sum(dim=1)
    coact_amp = (P * (tw.clamp_min(0.0).log1p())).sum(dim=1)
    block = torch.stack([
        torch.full((n_u,), float(has_flag), device=device, dtype=torch.float32),
        deg.log1p(),
        ent,
        ipr,
        lift_mean,
        lift_max_log,
        lift_p90_log,
        tw_log_sum,
        excit_frac,
        cons_abs,
    ], dim=-1)
    return block, net_pol, coact_amp, P


@torch.no_grad()
def extract_directed_structural_role_features(
    active_layers, base_node_feats, pair_data, heldout_masks,
    role_lift_thr=2.0, min_lift_fallback=1.5, device=None,
):
    """Compute 64-dim inductive, coordinate-free directed structural role features.

    `pair_data` maps `(ell, ell+1)` -> dict with enabled CPU/GPU tensors:
      `lift`, `twera`, `signed_consistency`, `attn_routing_ratio`.
    All transition matrices `P_out`, `P_in` route strictly onto `~heldout_mask` anchor
    nodes, and z-score mean/std are fit strictly on `~heldout_mask` nodes across all layers.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    P_out = {}
    P_in = {}
    out_blocks = {}
    in_blocks = {}
    out_pol = {}
    in_pol = {}
    out_amp = {}
    in_amp = {}
    gw_blocks = {}
    peer_out = {}
    peer_in = {}
    attn_ratio_node = {}

    for ell in active_layers:
        n_ell = int(base_node_feats[ell]['log1p_act_rms'].numel())
        attn_ratio_node[ell] = torch.zeros(n_ell, dtype=torch.float32)

    for idx in range(len(active_layers) - 1):
        u_ell, v_ell = active_layers[idx], active_layers[idx + 1]
        if (u_ell, v_ell) not in pair_data:
            continue
        pd = pair_data[(u_ell, v_ell)]
        lf = pd['lift'].to(device=device, dtype=torch.float32)
        tw = pd['twera'].to(device=device, dtype=torch.float32)
        sc = pd['signed_consistency'].to(device=device, dtype=torch.float32)
        ho_u = heldout_masks[u_ell].to(device=device, dtype=torch.bool)
        ho_v = heldout_masks[v_ell].to(device=device, dtype=torch.bool)
        attn_ratio_node[u_ell] = pd['attn_routing_ratio'].detach().cpu().float()

        # Select adaptive threshold if role_lift_thr yields almost no edges (e.g. tiny synthetic test)
        thr = float(role_lift_thr)
        mask_base = lf >= thr
        if int(mask_base.sum().item()) < 2:
            thr = float(min_lift_fallback)
            mask_base = lf >= thr
        if int(mask_base.sum().item()) < 2:
            mask_base = lf > 1.0

        # Anchor-masked transitions (strictly NO heldout nodes as neighbors!)
        mask_out = mask_base & (~ho_v)[None, :]
        mask_in = mask_base.T & (~ho_u)[None, :]

        ob, opol, oamp, po = _edge_block_stats(mask_out, lf, tw, sc, 1.0, device)
        ib, ipol, iamp, pi = _edge_block_stats(mask_in, lf.T, tw.T, sc.T, 1.0, device)
        out_blocks[u_ell] = ob.cpu()
        in_blocks[v_ell] = ib.cpu()
        out_pol[u_ell] = opol.cpu()
        in_pol[v_ell] = ipol.cpu()
        out_amp[u_ell] = oamp.cpu()
        in_amp[v_ell] = iamp.cpu()

        # Directed GraphWave ECF over outgoing anchor distribution P_out: s_uv = c_uv * log(lift_uv)
        s_uv = sc * lf.clamp_min(1.0).log()
        gw_cols = []
        for omega in (0.5, 1.5, 3.0):
            phase = omega * s_uv
            gw_cols.append((po * phase.cos()).sum(dim=1))
            gw_cols.append((po * phase.sin()).sum(dim=1))
        gw_blocks[u_ell] = torch.stack(gw_cols, dim=-1).cpu()

        # Same-layer peer sibling coupling energies (excluding self-diagonal)
        S_out = po @ po.T
        S_out.fill_diagonal_(0.0)
        peer_out[u_ell] = S_out.square().sum(dim=1).clamp_min(0.0).sqrt().cpu()
        S_in = pi @ pi.T
        S_in.fill_diagonal_(0.0)
        peer_in[v_ell] = S_in.square().sum(dim=1).clamp_min(0.0).sqrt().cpu()

        P_out[(u_ell, v_ell)] = po.cpu()
        P_in[(v_ell, u_ell)] = pi.cpu()

    # Build core 5-dim descriptors for GraphSAGE 1-hop summaries
    core_in_src = {}
    core_out_tgt = {}
    for ell in active_layers:
        bn = base_node_feats[ell]
        n_ell = int(bn['log1p_act_rms'].numel())
        in_ent = in_blocks[ell][:, 2] if ell in in_blocks else torch.zeros(n_ell)
        out_ent = out_blocks[ell][:, 2] if ell in out_blocks else torch.zeros(n_ell)
        core_in_src[ell] = torch.stack([
            bn['cls_vs_total_rms_ratio'], bn['patch_spatial_entropy'],
            bn['image_selectivity_ipr'], bn['neg_lobe_frac'], in_ent,
        ], dim=-1)
        core_out_tgt[ell] = torch.stack([
            bn['cls_vs_total_rms_ratio'], bn['patch_spatial_entropy'],
            bn['image_selectivity_ipr'], bn['neg_lobe_frac'], out_ent,
        ], dim=-1)

    raw_features = {}
    for ell in active_layers:
        bn = base_node_feats[ell]
        n_ell = int(bn['log1p_act_rms'].numel())
        b1 = torch.stack([
            bn['log1p_act_rms'], bn['act_mean_over_rms'], bn['neg_lobe_frac'], bn['pos_gate_frac'],
            bn['gate_rms'], bn['gate_std'], bn['cls_vs_total_rms_ratio'], bn['patch_spatial_entropy'],
            bn['image_selectivity_ipr'], bn['log1p_write_norm'], bn['log1p_read_norm'], attn_ratio_node[ell],
        ], dim=-1)  # [N, 12]
        b2 = in_blocks.get(ell, torch.zeros(n_ell, 10))
        b3 = out_blocks.get(ell, torch.zeros(n_ell, 10))
        b4 = torch.cat([
            out_pol.get(ell, torch.zeros(n_ell)).unsqueeze(-1),
            in_pol.get(ell, torch.zeros(n_ell)).unsqueeze(-1),
            out_amp.get(ell, torch.zeros(n_ell)).unsqueeze(-1),
            in_amp.get(ell, torch.zeros(n_ell)).unsqueeze(-1),
            gw_blocks.get(ell, torch.zeros(n_ell, 6)),
        ], dim=-1)  # [N, 10]

        # Multi-hop downstream cones (2-hop & 3-hop)
        h2o = torch.zeros(n_ell, 4)
        h3o = torch.zeros(n_ell, 3)
        if (ell, ell + 1) in P_out and (ell + 1, ell + 2) in P_out:
            p1 = P_out[(ell, ell + 1)].to(device)
            p2 = P_out[(ell + 1, ell + 2)].to(device)
            P2o = p1 @ p2
            e2, i2, a2 = _row_entropy_and_ipr(P2o)
            pol2 = P2o @ out_pol.get(ell + 2, torch.zeros(P2o.shape[1])).to(device)
            h2o = torch.stack([a2, e2, i2, pol2], dim=-1).cpu()
            if (ell + 2, ell + 3) in P_out:
                p3 = P_out[(ell + 2, ell + 3)].to(device)
                P3o = P2o @ p3
                e3, i3, a3 = _row_entropy_and_ipr(P3o)
                h3o = torch.stack([a3, e3, i3], dim=-1).cpu()

        # Multi-hop upstream cone (2-hop)
        h2i = torch.zeros(n_ell, 3)
        if (ell, ell - 1) in P_in and (ell - 1, ell - 2) in P_in:
            q1 = P_in[(ell, ell - 1)].to(device)
            q2 = P_in[(ell - 1, ell - 2)].to(device)
            P2i = q1 @ q2
            ei2, ii2, ai2 = _row_entropy_and_ipr(P2i)
            h2i = torch.stack([ai2, ei2, ii2], dim=-1).cpu()

        peers = torch.stack([
            peer_out.get(ell, torch.zeros(n_ell)),
            peer_in.get(ell, torch.zeros(n_ell)),
        ], dim=-1)  # [N, 2]

        # Inductive GraphSAGE 1-hop summaries
        sage_in = torch.zeros(n_ell, 5)
        if (ell, ell - 1) in P_in:
            sage_in = (P_in[(ell, ell - 1)].to(device) @ core_in_src[ell - 1].to(device)).cpu()
        sage_out = torch.zeros(n_ell, 5)
        if (ell, ell + 1) in P_out:
            sage_out = (P_out[(ell, ell + 1)].to(device) @ core_out_tgt[ell + 1].to(device)).cpu()

        feat = torch.cat([b1, b2, b3, b4, h2o, h3o, h2i, peers, sage_in, sage_out], dim=-1).float()
        if feat.shape[-1] != 64:
            raise RuntimeError(f'Expected 64 role features, got {feat.shape[-1]}')
        raw_features[ell] = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    # Fit z-score mean/std STRICTLY on non-heldout enabled nodes across all active layers!
    vis_chunks = [raw_features[ell][~heldout_masks[ell].cpu()] for ell in active_layers]
    X_vis = torch.cat(vis_chunks, dim=0).double()
    mu = X_vis.mean(dim=0)
    sd = X_vis.std(dim=0, unbiased=False).clamp_min(1e-6)
    z_features = {
        ell: ((raw_features[ell].double() - mu[None, :]) / sd[None, :]).clamp(-8.0, 8.0).float()
        for ell in active_layers
    }
    stats = {
        'mean': mu.float(),
        'std': sd.float(),
        'fitted_non_heldout_atoms': int(X_vis.shape[0]),
        'role_lift_threshold': float(role_lift_thr),
    }
    return raw_features, z_features, stats


def _degree_quantiles(deg_tensor):
    q = torch.quantile(deg_tensor.float(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=deg_tensor.device))
    return {'min': float(q[0]), 'p10': float(q[1]), 'median': float(q[2]), 'p90': float(q[3]), 'max': float(q[4])}


def _subset_rc_log(mat):
    m = mat.double().abs().clamp_min(1e-24)
    p = m / m.sum(dim=1, keepdim=True).clamp_min(1e-30)
    T = p / p.sum(dim=0, keepdim=True).clamp_min(1e-30)
    return T.clamp_min(1e-30).log()


def _calibrate_and_eval_methods(train_items, val_items, gap2_items, method_names, global_col_methods=()):
    betas = torch.tensor(CALIBRATION_BETAS, dtype=torch.float64)
    results = {}
    for vn in method_names:
        is_global = vn in global_col_methods

        def _logit(mat):
            return mat.double().abs().clamp_min(1e-24).log() if is_global else _subset_rc_log(mat)

        kl_b = torch.zeros(len(betas), dtype=torch.float64)
        ns = 0
        for it in train_items:
            if vn not in it['mats'] or not it['tgt_a']['usable']:
                continue
            tgt = it['tgt_a']
            K = tgt['K']
            lg = _logit(it['mats'][vn])[tgt['valid_rows']][:, tgt['valid_cols']]
            Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
            lq = (betas[:, None, None] * lg[None]).log_softmax(dim=1)
            ent = torch.xlogy(Tp, Tp).sum(dim=0)
            ce = -(Tp[None] * lq).sum(dim=1)
            kl_b += (wc[None] * (ent[None] + ce)).sum(dim=-1) * K
            ns += K
        bi = int((kl_b / max(ns, 1)).argmin().item())
        beta = float(betas[bi].item())

        def _eval_split(items, tkey):
            kl_s = istb_s = dcos_s = t1_s = cap1_s = 0.0
            ho_kl = ho_istb = 0.0
            n_s = ho_n = 0
            for it in items:
                if vn not in it['mats']:
                    continue
                tgt = it.get(tkey)
                if tgt is None or not tgt['usable']:
                    continue
                K = tgt['K']
                vr, vc = tgt['valid_rows'], tgt['valid_cols']
                lg = (beta * _logit(it['mats'][vn]))[vr][:, vc]
                Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
                lq = lg.log_softmax(dim=0)
                q = lq.exp()
                kl_s += float((wc * (torch.xlogy(Tp, Tp) - Tp * lq).sum(dim=0)).sum()) * K
                istb_s += float(tgt['i_stable']) * K
                dcos_s += float((wc * F.cosine_similarity(Tp - 1.0 / K, q - 1.0 / K, dim=0, eps=1e-12)).sum()) * K
                pt1 = q.argmax(dim=0)
                t1_s += float((wc * (Tp.argmax(dim=0) == pt1).double()).sum()) * K
                cap1_s += float((wc * Tp.gather(0, pt1[None, :]).squeeze(0)).sum()) * K
                n_s += K
                h = it.get('heldout')
                if h is not None and bool(h[vr].any()):
                    hv = h[vr]
                    mu_pos = tgt['mu'][:, vc]
                    lT = torch.where(Tp > 0, Tp.log(), torch.zeros_like(Tp))
                    lKT = torch.where(Tp > 0, (K * Tp).log(), torch.zeros_like(Tp))
                    ho_kl += float((mu_pos * (lT - lq)).sum(-1)[hv].sum())
                    ho_istb += float((mu_pos * lKT).sum(-1)[hv].sum())
                    ho_n += int(hv.sum().item())
            if n_s == 0:
                return {}
            istb_m = istb_s / n_s
            rep = {
                'stable_kl': kl_s / n_s,
                'i_stable': istb_m,
                'R_stable': 1.0 - (kl_s / n_s) / istb_m if istb_m > 1e-12 else None,
                'source_top1_acc': t1_s / n_s,
                'stable_direction_cosine': dcos_s / n_s,
                'captured_source_mass@1': cap1_s / n_s,
            }
            if ho_n > 0 and (ho_istb / ho_n) > 1e-12:
                rep['heldout_in_full_R_stable'] = 1.0 - (ho_kl / ho_n) / (ho_istb / ho_n)
            return rep

        entry = {
            'train_calibrated_beta': beta,
            'score_mode': 'global_col_log' if is_global else 'subset_row_then_col_log',
            'gap1_set_a_m4': _eval_split(val_items, 'tgt_a'),
            'gap1_rep_set_b_m4': _eval_split(val_items, 'tgt_b'),
            'gap1_pooled_m8': _eval_split(val_items, 'tgt_m8'),
        }
        g2_rep = _eval_split(gap2_items, 'tgt_m8')
        if g2_rep:
            entry['gap2_pooled_m8'] = g2_rep
        results[vn] = entry
    return results


@torch.no_grad()
def _eval_record_subset_ablation(st_u, st_v, rec):
    """Compute baseline/ablation submatrices [K, N] for one eval record on GPU."""
    device = st_u['w'].device
    su_dict = rec['source_ids'].to(device)
    tv_dict = rec['target_ids'].to(device)
    # Map global dict_ids -> enabled local indices
    su = torch.searchsorted(st_u['dict_ids'], su_dict)
    tv = torch.searchsorted(st_v['dict_ids'], tv_dict)
    wu = st_u['w'][su]
    rv = st_v['r'][tv]
    wvm = st_v['w_mag'][tv]
    au = st_u['a'][:, :, su]  # [M, T, K]
    gv = st_v['g'][:, :, tv]  # [M, T, N]
    av = st_v['a'][:, :, tv]

    ln2_w = st_v['ln2'].weight.detach().to(device=device, dtype=torch.float32)
    wt = (wu - wu.mean(-1, keepdim=True)) * ln2_w[None, :]
    vw_raw = (wu @ rv.T).abs()
    vw_ln2 = (wt @ rv.T).abs()
    au_f = au.reshape(-1, len(su)).clamp_min(0.0)
    av_f = av.reshape(-1, len(tv)).clamp_min(0.0)
    NT = float(au_f.shape[0])
    twera_relu = vw_ln2 * (((au_f.T @ av_f) / NT) / (av_f.mean(0)[None, :] + 1e-8))

    dx_res = au.permute(0, 2, 1)[:, :, :, None] * wu[None, :, None, :]
    dh2_res = ln_jacobian_apply(dx_res, st_v['pre_ln2'][:, None, :, :], st_v['ln2'])
    dh1 = ln_jacobian_apply(dx_res, st_v['pre_ln1'][:, None, :, :], st_v['ln1'])
    dx_attn = attn_ov_apply(dh1, st_v['attn_probs'], st_v['self_attn'])
    dh2_attn = ln_jacobian_apply(dx_attn, st_v['pre_ln2'][:, None, :, :], st_v['ln2'])
    dh2_tot = dh2_res + dh2_attn

    denom_g = gv.square().mean(dim=1).clamp_min(1e-24).sqrt().mean(dim=0)

    def _era_tw(dh2):
        da = torch.matmul(dh2, rv.T) * gv[:, None, :, :]
        rms = da.square().mean(dim=2).clamp_min(1e-24).sqrt().mean(dim=0)
        return (rms * wvm[None, :]).cpu().float(), (rms / (denom_g[None, :] + 1e-8)).cpu().float()

    res_era, res_tw = _era_tw(dh2_res)
    attn_era, _ = _era_tw(dh2_attn)
    tot_era, tot_tw = _era_tw(dh2_tot)
    return {
        'VW_raw': vw_raw.cpu().float(),
        'VW_LN2': vw_ln2.cpu().float(),
        'TWERA_ReLU_naive': twera_relu.cpu().float(),
        'Res_only_ERA': res_era,
        'Res_only_TWERA': res_tw,
        'Attn_only_ERA': attn_era,
        'Res+Attn_ERA': tot_era,
        'Res+Attn_TWERA': tot_tw,
    }


def _save_diagnostic_figure(report, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=140)
        fig.suptitle(f"Stage 2A/2B-Front: Native Res+Attn TWERA Graph & Roles — {out_path.stem}", fontsize=13)

        # Panel 1: Counterfactual faithfulness (M=8 R_stable & Top-1)
        ax = axes[0, 0]
        cf = report['counterfactual_audit']
        order = [k for k in ('VW_raw', 'VW_LN2', 'TWERA_ReLU_naive', 'Res_only_ERA',
                             'Attn_only_ERA', 'Res+Attn_ERA', 'Res+Attn_TWERA',
                             'Lift_Res+Attn_TWERA') if k in cf]
        x = np.arange(len(order))
        r_vals = [cf[k]['gap1_pooled_m8'].get('R_stable', 0.0) for k in order]
        t_vals = [cf[k]['gap1_pooled_m8'].get('source_top1_acc', 0.0) * 100.0 for k in order]
        ax.bar(x - 0.19, r_vals, width=0.38, color='tab:blue', label='R_stable (M=8)')
        ax.axhline(0.0, color='gray', linestyle=':', linewidth=0.9)
        ax.axhline(0.85, color='gray', linestyle='--', linewidth=0.9, alpha=0.6, label='Replicate ceiling (~0.85)')
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=28, ha='right', fontsize=7.2)
        ax.set_ylabel('R_stable', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax.set_title('Counterfactual Faithfulness (gap_1 M=8, train-cal β)')
        ax.grid(True, axis='y', alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(x + 0.19, t_vals, marker='o', color='tab:orange', linewidth=1.8, label='Top-1 Acc (%)')
        ax2.set_ylabel('Top-1 Acc (%)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='lower right', fontsize=7.5)

        # Panel 2: Lift threshold sweep (sparsity vs retained R_stable & Top-1)
        ax = axes[0, 1]
        sw = report['lift_threshold_sweep']
        thrs = [s['min_lift'] for s in sw]
        dens = [s['density_pct'] for s in sw]
        sw_r = [s['gap1_pooled_m8']['R_stable'] for s in sw]
        sw_t = [s['gap1_pooled_m8']['source_top1_acc'] * 100.0 for s in sw]
        ax.plot(dens, sw_r, marker='o', color='tab:blue', label='R_stable (M=8)')
        for d, r, th in zip(dens, sw_r, thrs):
            ax.annotate(f'Λ≥{th:g}', (d, r), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=7)
        ax.set_xlabel('Edge Density (% of enabled pairs)')
        ax.set_ylabel('R_stable (M=8)', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax.set_title('Variable-Degree Lift Pruning vs Retained Fidelity')
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(dens, sw_t, marker='s', linestyle='--', color='tab:green', label='Top-1 Acc (%)')
        ax2.set_ylabel('Top-1 Acc (%)', color='tab:green')
        ax2.tick_params(axis='y', labelcolor='tab:green')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='lower right', fontsize=7.5)

        # Panel 3: Per-layer variable out-degree quantiles at Lambda >= 2.0
        ax = axes[1, 0]
        sw2 = next((s for s in sw if abs(s['min_lift'] - 2.0) < 1e-6), sw[0])
        pl = sw2['per_layer_out_degree']
        lnames = sorted(pl.keys(), key=lambda s: int(s.split('->')[0][1:]))
        lx = np.arange(len(lnames))
        ax.fill_between(lx, [pl[k]['p10'] for k in lnames], [pl[k]['p90'] for k in lnames],
                        alpha=0.25, color='tab:purple', label='p10–p90 out-degree')
        ax.plot(lx, [pl[k]['median'] for k in lnames], marker='o', color='tab:purple', label='median')
        ax.plot(lx, [pl[k]['max'] for k in lnames], marker='^', linestyle='--', color='tab:red', alpha=0.8, label='max')
        ax.set_xticks(lx)
        ax.set_xticklabels(lnames, rotation=30, ha='right', fontsize=7.5)
        ax.set_ylabel('Out-degree (targets per source)')
        ax.set_title(f"Adaptive Out-Degree per Layer Pair (Λ ≥ {sw2['min_lift']:g})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # Panel 4: Post-hoc spurious cross-task incompatible edge rate
        ax = axes[1, 1]
        sp = report['superposition_audit']['by_density']
        d_keys = sorted(sp.keys(), key=lambda s: float(s.rstrip('%')))
        dx = np.arange(len(d_keys))
        rand_rate = [sp[dk]['random_baseline_pct'] for dk in d_keys]
        w = 0.18
        for i, (mk, lbl) in enumerate([
            ('VW_LN2', '|VW_LN2|'),
            ('Res_only_TWERA', 'Res_only_TWERA'),
            ('Res+Attn_TWERA', 'Res+Attn_TWERA'),
            ('Lift_Res+Attn_TWERA', 'Lift_Res+Attn'),
        ]):
            vals = [sp[dk]['methods'][mk]['incompatible_pct'] for dk in d_keys]
            ax.bar(dx + (i - 1.5) * w, vals, width=w, label=lbl)
        ax.plot(dx, rand_rate, marker='x', linestyle=':', color='black', linewidth=1.3, label='Random pair rate')
        ax.set_xticks(dx)
        ax.set_xticklabels([f'Top {dk}' for dk in d_keys])
        ax.set_ylabel('Cross-task incompatible edge rate (%)')
        ax.set_title('Post-Hoc Spurious Superposition Audit (lower is better)')
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend(fontsize=7.2)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[graph plot] warning: {exc}', flush=True)


@torch.no_grad()
def extract_and_audit_native_graph(
    cfg, *, target_nodes=128, eval_target_nodes=256,
    contexts_per_group=4, eval_replicate_contexts=4,
    train_gaps=(1,), extra_eval_gaps=(2,),
    min_lift=1.5, role_lift_thr=2.0, chunk_u=256,
    save_dense=False, run_tag='twera_attn_v1',
):
    if min_lift <= 0 or role_lift_thr <= 0 or not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag):
        raise ValueError('Positive thresholds and safe run_tag required')
    t0 = time.time()
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    if tuple(dictionary.registered_tasks) != tuple(cfg.stage1.task_order):
        raise ValueError('Stage 1 dictionary does not match --task-order')
    dictionary.requires_grad_(False).eval()
    bundle = load_frozen_base_bundle(cfg, tasks=dictionary.registered_tasks, device=device)
    bundle.base_vision.requires_grad_(False).eval()
    v_layers = encoder_layers(bundle.base_vision)

    ds = load_or_build(
        cfg, dictionary, bundle, device, target_nodes, eval_target_nodes,
        contexts_per_group=contexts_per_group,
        eval_replicate_contexts=eval_replicate_contexts,
        train_gaps=train_gaps, extra_eval_gaps=extra_eval_gaps,
    )
    active = list(ds['active_layers'])
    train_recs, val_recs = ds['train'], ds['val']
    gap2_recs = ds.get('extra_val', {}).get('gap_2', [])
    heldout_map = {int(k): v for k, v in ds['isolation']['heldout_ids'].items()}

    block_states, max_ref_diff = capture_reference_block_states(
        cfg, dictionary, bundle, active, device, cached_reference=ds.get('reference')
    )
    print(f'[graph] captured exact ref block states in {time.time() - t0:.2f}s (max post_ln2 diff={max_ref_diff:.2e})', flush=True)

    # Prep eval record structures
    def _prep_recs(recs, has_rep=False):
        out = []
        for r in recs:
            ea = r['edge_strength'].float().cpu()
            tb = specific_connection_target(r['replicate_edge_strength'].float().cpu()) if (has_rep and 'replicate_edge_strength' in r) else None
            tm8 = specific_connection_target(torch.cat([ea, r['replicate_edge_strength'].float().cpu()], dim=0)) if (has_rep and 'replicate_edge_strength' in r) else None
            out.append({
                'rec': r, 'ell': r['source_layer'], 'obs': r['target_layer'],
                'tgt_a': specific_connection_target(ea), 'tgt_b': tb, 'tgt_m8': tm8,
                'heldout': r['source_heldout'].cpu(), 'mats': {},
            })
        return out

    tr_items = _prep_recs(train_recs, has_rep=False)
    va_items = _prep_recs(val_recs, has_rep=True)
    g2_items = _prep_recs(gap2_recs, has_rep=True)

    by_pair_tr, by_pair_va = defaultdict(list), defaultdict(list)
    by_g2_out, by_g2_in = defaultdict(list), defaultdict(list)
    for it in tr_items:
        by_pair_tr[(it['ell'], it['obs'])].append(it)
    for it in va_items:
        by_pair_va[(it['ell'], it['obs'])].append(it)
    for it in g2_items:
        by_g2_out[it['ell']].append(it)
        by_g2_in[it['obs']].append(it)

    base_node_feats = {}
    node_dict_ids = {}
    heldout_masks = {}
    csr_edges = {}
    dense_edges = {}
    pair_data_for_roles = {}
    polarity_per_layer = {}
    superpos_by_density = {f'{int(d * 100)}%': {'pairs': [], 'rand': []} for d in SUPERPOSITION_DENSITIES}
    sweep_stats = {thr: {'nnz': 0, 'total_pairs': 0, 'per_layer_out': {}, 'per_layer_in': {}} for thr in LIFT_SWEEP_THRESHOLDS}
    sweep_mats_tr = {thr: [] for thr in LIFT_SWEEP_THRESHOLDS}
    sweep_mats_va = {thr: [] for thr in LIFT_SWEEP_THRESHOLDS}
    val_out_profile_nn = {'coc_mu': 0.0, 'coc_r_mu': 0.0, 'coc_sp': 0.0, 'coc_r_sp': 0.0, 'n': 0}
    g2_hop_G1, g2_hop_G2, g2_mid_n = {}, {}, {}

    tasks = list(dictionary.registered_tasks)
    two_task = len(tasks) >= 2

    st_prev = None
    for idx_a, ell in enumerate(active):
        t_l = time.time()
        st_cur = build_layer_state(dictionary, block_states, v_layers, ell, device)
        base_node_feats[ell] = compute_base_node_features(st_cur)
        ids_cpu = st_cur['dict_ids'].cpu()
        node_dict_ids[ell] = ids_cpu
        ho_set = {int(i) for i in heldout_map.get(ell, ())}
        heldout_masks[ell] = torch.tensor([int(i) in ho_set for i in ids_cpu.tolist()], dtype=torch.bool)

        if st_prev is None or ell != active[idx_a - 1] + 1:
            st_prev = st_cur
            continue

        prev_ell = st_prev['layer']
        pair_key = f'B{prev_ell + 1}->B{ell + 1}'
        att = compute_layer_pair_full_attribution(st_prev, st_cur, chunk_u=chunk_u)
        lift_sub, target_p_bar = compute_enabled_global_lift(
            att['twera_tot'], heldout_masks[prev_ell], heldout_masks[ell], return_p_bar=True
        )

        # Pack CSR artifact (and optionally 100% unpruned dense float16 matrices for Stage 2B)
        csr_edges[pair_key] = pack_csr_layer_pair(
            node_dict_ids[prev_ell], node_dict_ids[ell],
            lift_sub, att['twera_tot'], att['signed_consistency'], att['vw_ln2'],
            min_lift=min_lift,
        )
        if save_dense:
            dense_edges[pair_key] = {
                'source_dict_ids': node_dict_ids[prev_ell].cpu().to(torch.int32),
                'target_dict_ids': node_dict_ids[ell].cpu().to(torch.int32),
                'log_lift': lift_sub.clamp_min(1e-12).log().clamp(-60000.0, 60000.0).to(torch.float16).cpu(),
                'log_twera': att['twera_tot'].clamp_min(1e-12).log().clamp(-60000.0, 60000.0).to(torch.float16).cpu(),
                'signed_consistency': att['signed_consistency'].clamp(-1.0, 1.0).to(torch.float16).cpu(),
                'vw_ln2': att['vw_ln2'].clamp(-60000.0, 60000.0).to(torch.float16).cpu(),
                'target_p_bar': target_p_bar.detach().cpu().float(),
            }

        # Save lightweight CPU tensors for Stage 2B directed role feature extraction
        pair_data_for_roles[(prev_ell, ell)] = {
            'lift': lift_sub.detach().cpu(),
            'twera': att['twera_tot'].detach().cpu(),
            'signed_consistency': att['signed_consistency'].detach().cpu(),
            'attn_routing_ratio': att['attn_routing_ratio'].detach().cpu(),
        }

        # Counterfactual & lift-sweep submatrices on train/val records for this layer pair
        id_u = st_prev['dict_ids']
        id_v = st_cur['dict_ids']
        for it in by_pair_tr[(prev_ell, ell)] + by_pair_va[(prev_ell, ell)]:
            sub_m = _eval_record_subset_ablation(st_prev, st_cur, it['rec'])
            su = torch.searchsorted(id_u, it['rec']['source_ids'].to(device))
            tv = torch.searchsorted(id_v, it['rec']['target_ids'].to(device))
            sub_m['Lift_Res+Attn_TWERA'] = lift_sub[su][:, tv].detach().cpu().float()
            it['mats'].update(sub_m)
            is_val = it in by_pair_va[(prev_ell, ell)]
            lm = sub_m['Lift_Res+Attn_TWERA'].double()
            for thr in LIFT_SWEEP_THRESHOLDS:
                pruned = torch.where(lm >= thr, lm, torch.full_like(lm, 0.5 * thr))
                (sweep_mats_va[thr] if is_val else sweep_mats_tr[thr]).append((it, pruned))

            # Outgoing co-child profile neighbor ratio on val set (strictly non-heldout targets!)
            if is_val and it['tgt_a']['usable']:
                tgt = it['tgt_a']
                vr = tgt['valid_rows']
                K = tgt['K']
                vis_v = ~heldout_masks[ell].to(device)
                p_row = lift_sub[su[vr]][:, vis_v].double()
                p_n = F.normalize(p_row, p=2, dim=-1, eps=1e-12)
                cos = p_n @ p_n.T
                d_coc = 1.0 - cos
                d_coc.fill_diagonal_(torch.inf)
                nn_idx = d_coc.argmin(-1).cpu()
                mu = tgt['mu']
                Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
                ak = torch.arange(K)
                fraw = (mu[:, None] - mu[None, :]).square().mean(-1)
                val_out_profile_nn['coc_mu'] += float(fraw[ak, nn_idx].sum())
                val_out_profile_nn['coc_r_mu'] += float(fraw.sum() / (K - 1))
                fsp = ((Tp[:, None, :] - Tp[None, :, :]).square() * wc[None, None, :]).sum(-1)
                val_out_profile_nn['coc_sp'] += float(fsp[ak, nn_idx].sum())
                val_out_profile_nn['coc_r_sp'] += float(fsp.sum() / (K - 1))
                val_out_profile_nn['n'] += K

        # Gap_2 2-hop composition buffers
        for it in by_g2_out[prev_ell]:
            if it['obs'] == ell + 1:
                su = torch.searchsorted(id_u, it['rec']['source_ids'].to(device))
                g2_hop_G1[id(it)] = att['twera_tot'][su].detach().cpu().float()
                g2_mid_n[id(it)] = int(id_v.numel())
        for it in by_g2_in[ell]:
            if it['ell'] == prev_ell - 1:
                tv = torch.searchsorted(id_v, it['rec']['target_ids'].to(device))
                g2_hop_G2[id(it)] = att['twera_tot'][:, tv].detach().cpu().float()

        # Variable-degree Lift threshold statistics
        n_pairs = int(lift_sub.numel())
        for thr in LIFT_SWEEP_THRESHOLDS:
            mask = lift_sub >= thr
            s = sweep_stats[thr]
            s['nnz'] += int(mask.sum().item())
            s['total_pairs'] += n_pairs
            s['per_layer_out'][pair_key] = _degree_quantiles(mask.sum(dim=1))
            s['per_layer_in'][pair_key] = _degree_quantiles(mask.sum(dim=0))

        # QuickGELU polarity audit on strong edges (Lambda >= 2.0)
        strong = lift_sub >= 2.0
        if bool(strong.any()):
            sf = att['signed_effect'][strong] > 0
            ss = att['vw_ln2'][strong] > 0
            ca = att['signed_consistency'][strong].abs()
            polarity_per_layer[pair_key] = {
                'strong_edges': int(strong.sum().item()),
                'excitatory_frac': float(sf.float().mean().item()),
                'functional_vs_static_sign_flip_frac': float((sf != ss).float().mean().item()),
                'signed_consistency_abs_mean': float(ca.mean().item()),
                'signed_consistency_abs_median': float(ca.median().item()),
                'attn_routing_ratio_mean': float(att['attn_routing_ratio'].mean().item()),
            }

        # Post-hoc spurious cross-task superposition audit (ONLY uses Stage 1 mask_matrix AFTER extraction)
        if two_task:
            mu_mat = dictionary.layers[prev_ell].mask_matrix[:, id_u].to(device)
            mv_mat = dictionary.layers[ell].mask_matrix[:, id_v].to(device)
            u_t0, u_t1 = mu_mat[0] & (~mu_mat[1]), mu_mat[1] & (~mu_mat[0])
            v_t0, v_t1 = mv_mat[0] & (~mv_mat[1]), mv_mat[1] & (~mv_mat[0])
            incompat = ((u_t0[:, None] & v_t1[None, :]) | (u_t1[:, None] & v_t0[None, :])).reshape(-1)
            rand_rate = float(incompat.float().mean().item()) * 100.0
            # Also compute Res_only_TWERA cheaply via 3-matmul? Wait: use exact Res_only_TWERA on 1024-sample or full pair?
            # Actually 3-matmul dynamic-LN2 Res_only is only 0.2s per layer pair!
            ln_w_o = st_cur['ln2'].weight.detach().to(device=device, dtype=torch.float32)
            ln_b_o = st_cur['ln2'].bias.detach().to(device=device, dtype=torch.float32)
            yh = ((block_states[ell]['post_ln2'].to(device) - ln_b_o[None, None, :]) / ln_w_o.clamp_min(1e-6)[None, None, :]) / math.sqrt(st_cur['D'] if 'D' in st_cur else st_cur['r'].shape[1])
            wt_r = (st_prev['w'] - st_prev['w'].mean(-1, keepdim=True)) * ln_w_o[None, :]
            rg_r = st_cur['r'] * ln_w_o[None, :]
            A_r = att['vw_ln2']
            A2_r = A_r.square()
            bt = torch.einsum('mtd,cd->mtc', yh, wt_r)
            ct = torch.einsum('mtd,cd->mtc', yh, rg_r)
            p2 = st_prev['a'].square().permute(0, 2, 1)
            bp = bt.permute(0, 2, 1)
            q2 = st_cur['g'].square()
            acc_res = torch.zeros_like(A_r)
            M_i, T_i = st_prev['a'].shape[0], st_prev['a'].shape[1]
            for m in range(M_i):
                p0 = p2[m]; p1 = p0 * bp[m]; p2b = p1 * bp[m]
                qg0 = q2[m]; cg = ct[m]; qg1 = qg0 * cg; qg2 = qg1 * cg
                mg = (A2_r * (p0 @ qg0) - 2.0 * A_r * (p1 @ qg1) + (p2b @ qg2)) / float(T_i)
                acc_res += mg.clamp_min(1e-24).sqrt()
            res_tw_full = (acc_res / float(M_i)) / (q2.mean(dim=1).clamp_min(1e-24).sqrt().mean(dim=0)[None, :] + 1e-8)

            sp_methods = {
                'VW_LN2': att['vw_ln2'].abs(),
                'Res_only_TWERA': res_tw_full,
                'Res+Attn_TWERA': att['twera_tot'],
                'Lift_Res+Attn_TWERA': lift_sub,
            }
            flat_total = incompat.numel()
            for dens in SUPERPOSITION_DENSITIES:
                dk = f'{int(dens * 100)}%'
                k_top = max(1, int(round(dens * flat_total)))
                row_res = {}
                for mn, mat in sp_methods.items():
                    vals = mat.reshape(-1)
                    thr_val = torch.kthvalue(vals, flat_total - k_top + 1).values
                    row_res[mn] = float(incompat[vals >= thr_val].float().mean().item()) * 100.0
                superpos_by_density[dk]['pairs'].append(row_res)
                superpos_by_density[dk]['rand'].append(rand_rate)
            del res_tw_full, yh, wt_r, rg_r, bt, ct, p2, bp, q2, acc_res

        print(f'[graph] {pair_key} ({int(id_u.numel())}x{int(id_v.numel())}) '
              f'nnz={csr_edges[pair_key]["nnz"]} ({100.0*csr_edges[pair_key]["nnz"]/max(n_pairs,1):.1f}%) '
              f'attn_ratio={float(att["attn_routing_ratio"].mean()):.3f} in {time.time() - t_l:.2f}s', flush=True)

        del att, lift_sub
        st_prev = st_cur

    # Gap_2 2-hop + direct comparison
    for it in g2_items:
        ell, obs = it['ell'], it['obs']
        if obs - ell != 2:
            continue
        if id(it) in g2_hop_G1 and id(it) in g2_hop_G2:
            it['mats']['TWERA_2hop_abs'] = (g2_hop_G1[id(it)] @ g2_hop_G2[id(it)]) / float(max(g2_mid_n[id(it)], 1))
        st_u = build_layer_state(dictionary, block_states, v_layers, ell, device)
        st_v = build_layer_state(dictionary, block_states, v_layers, obs, device)
        it['mats'].update(_eval_record_subset_ablation(st_u, st_v, it['rec']))
        del st_u, st_v

    # Extract 64-dim inductive directed structural role features across all active layers!
    t_r = time.time()
    raw_roles, z_roles, role_stats = extract_directed_structural_role_features(
        active, base_node_feats, pair_data_for_roles, heldout_masks,
        role_lift_thr=role_lift_thr, min_lift_fallback=min_lift, device=device,
    )
    print(f'[graph] extracted 64D directed structural role features in {time.time() - t_r:.2f}s', flush=True)

    # Audit 1: Counterfactual faithfulness
    method_names = (
        'VW_raw', 'VW_LN2', 'TWERA_ReLU_naive', 'Res_only_ERA', 'Res_only_TWERA',
        'Attn_only_ERA', 'Res+Attn_ERA', 'Res+Attn_TWERA', 'Lift_Res+Attn_TWERA',
        'TWERA_2hop_abs',
    )
    cf_audit = _calibrate_and_eval_methods(
        tr_items, va_items, g2_items, method_names, global_col_methods=('Lift_Res+Attn_TWERA',)
    )

    # Audit 2: Lift threshold sweep
    sweep_summary = []
    betas_t = torch.tensor(CALIBRATION_BETAS, dtype=torch.float64)
    for thr in LIFT_SWEEP_THRESHOLDS:
        kl_b = torch.zeros(len(betas_t), dtype=torch.float64)
        ns = 0
        for it, mat in sweep_mats_tr[thr]:
            tgt = it['tgt_a']
            if not tgt['usable']:
                continue
            K = tgt['K']
            lg = mat.clamp_min(1e-24).log()[tgt['valid_rows']][:, tgt['valid_cols']]
            Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
            lq = (betas_t[:, None, None] * lg[None]).log_softmax(dim=1)
            kl_b += (wc[None] * (torch.xlogy(Tp, Tp).sum(0)[None] - (Tp[None] * lq).sum(1))).sum(-1) * K
            ns += K
        beta = float(betas_t[int((kl_b / max(ns, 1)).argmin().item())].item())
        kl_s = istb_s = dcos_s = t1_s = 0.0
        ns_v = 0
        for it, mat in sweep_mats_va[thr]:
            tgt = it['tgt_m8']
            if tgt is None or not tgt['usable']:
                continue
            K = tgt['K']
            lg = (beta * mat.clamp_min(1e-24).log())[tgt['valid_rows']][:, tgt['valid_cols']]
            Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
            lq = lg.log_softmax(dim=0)
            q = lq.exp()
            kl_s += float((wc * (torch.xlogy(Tp, Tp) - Tp * lq).sum(0)).sum()) * K
            istb_s += float(tgt['i_stable']) * K
            dcos_s += float((wc * F.cosine_similarity(Tp - 1.0 / K, q - 1.0 / K, dim=0, eps=1e-12)).sum()) * K
            t1_s += float((wc * (Tp.argmax(0) == q.argmax(0)).double()).sum()) * K
            ns_v += K
        st = sweep_stats[thr]
        sweep_summary.append({
            'min_lift': thr, 'nnz': st['nnz'], 'total_pairs': st['total_pairs'],
            'density_pct': 100.0 * st['nnz'] / max(st['total_pairs'], 1),
            'train_calibrated_beta': beta,
            'gap1_pooled_m8': {
                'stable_kl': kl_s / max(ns_v, 1),
                'R_stable': 1.0 - (kl_s / max(ns_v, 1)) / max(istb_s / max(ns_v, 1), 1e-12),
                'source_top1_acc': t1_s / max(ns_v, 1),
                'stable_direction_cosine': dcos_s / max(ns_v, 1),
            },
            'per_layer_out_degree': st['per_layer_out'],
            'per_layer_in_degree': st['per_layer_in'],
        })

    # Audit 3: Spurious superposition summary
    sp_density_summary = {}
    for dk, bucket in superpos_by_density.items():
        if not bucket['pairs']:
            continue
        rand_m = sum(bucket['rand']) / len(bucket['rand'])
        sp_density_summary[dk] = {
            'random_baseline_pct': rand_m,
            'methods': {
                mn: {
                    'incompatible_pct': sum(p[mn] for p in bucket['pairs']) / len(bucket['pairs']),
                    'over_random_ratio': (sum(p[mn] for p in bucket['pairs']) / len(bucket['pairs'])) / max(rand_m, 1e-12),
                } for mn in bucket['pairs'][0].keys()
            },
        }

    # Audit 4: Structural role & functional neighbor audit
    role_mu = role_r_mu = role_sp = role_r_sp = 0.0
    role_n = 0
    for it in va_items:
        tgt = it['tgt_a']
        if not tgt['usable']:
            continue
        ell = it['ell']
        vr = tgt['valid_rows']
        K = tgt['K']
        su = torch.searchsorted(node_dict_ids[ell], it['rec']['source_ids'])[vr]
        rz = F.normalize(z_roles[ell][su].double(), p=2, dim=-1, eps=1e-12)
        d_rz = 1.0 - (rz @ rz.T)
        d_rz.fill_diagonal_(torch.inf)
        nn_idx = d_rz.argmin(-1)
        mu = tgt['mu']
        Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
        ak = torch.arange(K)
        fraw = (mu[:, None] - mu[None, :]).square().mean(-1)
        role_mu += float(fraw[ak, nn_idx].sum())
        role_r_mu += float(fraw.sum() / (K - 1))
        fsp = ((Tp[:, None, :] - Tp[None, :, :]).square() * wc[None, None, :]).sum(-1)
        role_sp += float(fsp[ak, nn_idx].sum())
        role_r_sp += float(fsp.sum() / (K - 1))
        role_n += K

    # Effective participation rank of z_roles across all enabled atoms
    X_all_z = torch.cat([z_roles[ell] for ell in active], dim=0).double()
    sv = torch.linalg.svdvals(X_all_z - X_all_z.mean(dim=0, keepdim=True))
    sv2 = sv.square()
    role_eff_rank = float(sv2.sum().square() / sv2.square().sum().clamp_min(1e-24))

    # Cross-task functional role analogy check (read-only post-hoc)
    cross_task_role = {}
    if two_task:
        rz_top_cos, rz_rnd_cos, rw_w_top, rw_w_rnd, rw_r_top, rw_r_rnd = [], [], [], [], [], []
        for ell in active:
            ids = node_dict_ids[ell]
            mm = dictionary.layers[ell].mask_matrix[:, ids.to(device)].cpu()
            t0_idx = torch.nonzero(mm[0] & (~mm[1]), as_tuple=True)[0]
            t1_idx = torch.nonzero(mm[1] & (~mm[0]), as_tuple=True)[0]
            if len(t0_idx) < 2 or len(t1_idx) < 2:
                continue
            if len(t0_idx) > 1000:
                t0_idx = t0_idx[:1000]
            z0 = F.normalize(z_roles[ell][t0_idx], p=2, dim=-1, eps=1e-12)
            z1 = F.normalize(z_roles[ell][t1_idx], p=2, dim=-1, eps=1e-12)
            sim = z0 @ z1.T
            nn1 = sim.argmax(dim=-1)
            rz_top_cos.append(float(sim[torch.arange(len(t0_idx)), nn1].mean()))
            rz_rnd_cos.append(float(sim.mean()))
            w0 = F.normalize(dictionary.layers[ell].w[ids[t0_idx].to(device)].float().cpu(), p=2, dim=-1, eps=1e-12)
            w1 = F.normalize(dictionary.layers[ell].w[ids[t1_idx].to(device)].float().cpu(), p=2, dim=-1, eps=1e-12)
            r0 = F.normalize(dictionary.layers[ell].r[ids[t0_idx].to(device)].float().cpu(), p=2, dim=-1, eps=1e-12)
            r1 = F.normalize(dictionary.layers[ell].r[ids[t1_idx].to(device)].float().cpu(), p=2, dim=-1, eps=1e-12)
            rw_w_top.append(float((w0 * w1[nn1]).sum(-1).abs().mean()))
            rw_w_rnd.append(float((w0 @ w1.T).abs().mean()))
            rw_r_top.append(float((r0 * r1[nn1]).sum(-1).abs().mean()))
            rw_r_rnd.append(float((r0 @ r1.T).abs().mean()))
        if rz_top_cos:
            cross_task_role = {
                'layers_audited': len(rz_top_cos),
                'role_z_top1_cosine_mean': sum(rz_top_cos) / len(rz_top_cos),
                'role_z_random_cosine_mean': sum(rz_rnd_cos) / len(rz_rnd_cos),
                'native_768d_abs_w_cos_on_role_peers': sum(rw_w_top) / len(rw_w_top),
                'native_768d_abs_w_cos_random': sum(rw_w_rnd) / len(rw_w_rnd),
                'native_768d_abs_r_cos_on_role_peers': sum(rw_r_top) / len(rw_r_top),
                'native_768d_abs_r_cos_random': sum(rw_r_rnd) / len(rw_r_rnd),
            }

    role_audit = {
        'role_dim': 64,
        'role_feature_names': list(ROLE_FEATURE_NAMES),
        'role_eff_rank': role_eff_rank,
        'role_z_fitted_non_heldout_atoms': role_stats['fitted_non_heldout_atoms'],
        'val_same_group_neighbors': {
            'n': role_n,
            'co_child_p_out_mu_nn_over_rand': val_out_profile_nn['coc_mu'] / max(val_out_profile_nn['coc_r_mu'], 1e-12),
            'co_child_p_out_Tstar_nn_over_rand': val_out_profile_nn['coc_sp'] / max(val_out_profile_nn['coc_r_sp'], 1e-12),
            'role_z_64d_mu_nn_over_rand': role_mu / max(role_r_mu, 1e-12),
            'role_z_64d_Tstar_nn_over_rand': role_sp / max(role_r_sp, 1e-12),
        },
        'cross_task_functional_analogy': cross_task_role,
    }

    pol_summary = {
        'per_layer': polarity_per_layer,
        'mean_excitatory_frac': sum(v['excitatory_frac'] for v in polarity_per_layer.values()) / max(len(polarity_per_layer), 1),
        'mean_functional_vs_static_sign_flip_frac': sum(v['functional_vs_static_sign_flip_frac'] for v in polarity_per_layer.values()) / max(len(polarity_per_layer), 1),
        'mean_signed_consistency_abs': sum(v['signed_consistency_abs_mean'] for v in polarity_per_layer.values()) / max(len(polarity_per_layer), 1),
        'mean_attn_routing_ratio': sum(v['attn_routing_ratio_mean'] for v in polarity_per_layer.values()) / max(len(polarity_per_layer), 1),
    }

    nodes_payload = {
        ell: {
            'dict_ids': node_dict_ids[ell].to(torch.int32),
            'heldout_mask': heldout_masks[ell].to(torch.bool),
            'role_features': raw_roles[ell],
            'role_features_z': z_roles[ell],
        } for ell in active
    }

    tasks_slug = '_'.join(dictionary.registered_tasks)
    layers_slug = '_'.join(f'B{i + 1}' for i in active)
    stem = f'stage2_native_graph_{tasks_slug}_{layers_slug}_{run_tag}'
    graph_path = cfg.checkpoints_path / f'{stem}.pt'
    report_path = cfg.reports_path / f'{stem}.json'
    fig_path = cfg.reports_path / f'stage2_native_graph_{run_tag}_diagnostics.png'

    total_atoms = sum(int(node_dict_ids[ell].numel()) for ell in active)
    total_edges = sum(int(c['nnz']) for c in csr_edges.values())
    total_possible = sum(int(c['num_sources']) * int(c['num_targets']) for c in csr_edges.values())

    graph_fmt = DENSE_GRAPH_FORMAT if save_dense else GRAPH_FORMAT
    payload = {
        'format': graph_fmt,
        'tasks': list(dictionary.registered_tasks),
        'active_layers': active,
        'min_lift_saved': float(min_lift),
        'role_lift_threshold': float(role_lift_thr),
        'role_feature_names': list(ROLE_FEATURE_NAMES),
        'role_norm_stats': {'mean': role_stats['mean'], 'std': role_stats['std']},
        'reference_images': int(cfg.stage2.ref_images_total),
        'total_atoms': total_atoms,
        'total_edges': total_edges,
        'total_possible_pairs': total_possible,
        'density_pct': 100.0 * total_edges / max(total_possible, 1),
        'dictionary_checkpoint': str(ckpt),
        'cache_path': ds['cache_path'],
        'split_isolation': ds['isolation'],
        'nodes': nodes_payload,
        'edges_csr': csr_edges,
        'edge_fields': ['log_lift', 'log_twera', 'signed_consistency', 'vw_ln2'],
    }
    if save_dense:
        payload['edges_dense'] = dense_edges
    atomic_torch_save(graph_path, payload)
    graph_size_mb = Path(graph_path).stat().st_size / (1024.0 * 1024.0)

    report = {
        'format': graph_fmt,
        'save_dense': bool(save_dense),
        'elapsed_sec': round(time.time() - t0, 2),
        'reference_post_ln2_max_diff': max_ref_diff,
        'graph_artifact': str(graph_path),
        'graph_size_mb': round(graph_size_mb, 2),
        'cache': ds['cache_path'],
        'min_lift_saved': float(min_lift),
        'role_lift_threshold': float(role_lift_thr),
        'total_atoms': total_atoms,
        'total_edges_saved': total_edges,
        'total_possible_pairs': total_possible,
        'saved_density_pct': 100.0 * total_edges / max(total_possible, 1),
        'split_isolation': {k: v for k, v in ds['isolation'].items() if k != 'heldout_ids'},
        'counterfactual_audit': cf_audit,
        'lift_threshold_sweep': sweep_summary,
        'superposition_audit': {
            'note': 'Post-hoc read-only check using Stage 1 mask_matrix AFTER task-blind extraction',
            'by_density': sp_density_summary,
        },
        'polarity_audit': pol_summary,
        'role_feature_audit': role_audit,
        'diagnostics_png': str(fig_path),
        'ec_status': 'not_run',
    }
    _save_diagnostic_figure(report, fig_path)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'graph_artifact': str(graph_path),
        'graph_size_mb': round(graph_size_mb, 2),
        'diagnostics_png': str(fig_path),
        'elapsed_sec': report['elapsed_sec'],
        'reference_post_ln2_max_diff': max_ref_diff,
        'total_atoms': total_atoms,
        'total_edges_saved': total_edges,
        'saved_density_pct': round(report['saved_density_pct'], 3),
        'counterfactual_m8_summary': {
            k: {
                'beta': v['train_calibrated_beta'],
                'R_stable': v['gap1_pooled_m8'].get('R_stable'),
                'top1': v['gap1_pooled_m8'].get('source_top1_acc'),
                'dcos': v['gap1_pooled_m8'].get('stable_direction_cosine'),
                'ho_R': v['gap1_pooled_m8'].get('heldout_in_full_R_stable'),
            } for k, v in cf_audit.items() if v.get('gap1_pooled_m8')
        },
        'role_feature_audit_summary': {
            k: v for k, v in role_audit.items() if k != 'role_feature_names'
        },
        'polarity_summary': {k: v for k, v in pol_summary.items() if k != 'per_layer'},
        'ec_status': 'not_run',
    }
