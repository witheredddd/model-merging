"""
MHRON 8.0 Stage II: Unified Training & 5-Part Generative Space Diagnostics.

Supports:
  - Single-block bring-up (`--tasks Cars --blocks 10`)
  - Multi-task / Multi-block joint learning (`--tasks DTD Cars MNIST --blocks 9 10 11` or `5..12`)

Loss (Strictly 2-term Objective, ZERO artificial continuous path/cone/cluster losses):
  L_II = L_fidelity + lam_org * L_organization
  L_fidelity = L_RW + alpha1 * L_param + alpha2 * L_native_func + alpha3 * L_terminal + beta_kl * L_KL
  L_organization = L_similarity + gamma_flow * L_flow
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRATCH_ROOT = os.path.dirname(_HERE)
_V60_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v60")
_V70_DIR = os.path.join(_SCRATCH_ROOT, "mhron_v70")
for _d in (_HERE, _V60_DIR, _V70_DIR):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

from mhron60_common import (  # noqa: E402
    DEFAULT_BLOCKS,
    FrozenCLIPMLPWrapper,
    TASKS_3,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    load_phase0_experts,
    lorentz_dist_sq,
    lorentz_radius,
)
from rw_set_lorentz import pairwise_lorentz_dist_sq  # noqa: E402
from phase0_probe_ops import _attn_forward_with_weights, _ln_std, extract_frozen_block_linear_params  # noqa: E402
from data_pipeline_v71 import ClassBalancedQueueSampler, build_or_load_probe_b4_v71  # noqa: E402
from train_stage1_transcoder import (  # noqa: E402
    _quantiles_summary,
    build_dev_fp32_cache,
    build_eval_cache_fp32,
    compute_target_diff_fp32,
    forward_to_block_ln2_fp32,
    sha256_file,
)
from stage2_hyperbolic_ops import (  # noqa: E402
    LorentzWrappedNormal,
    lorentz_geodesic_interp,
    lorentz_tangent_perturb,
)
from stage2_generative_space import (  # noqa: E402
    GeodesicFunctionalDecoder,
    NativeBlockParameterDecoder,
    Stage2GenerativeModel,
    sample_stratified_indices,
)


def _spearman_corr_np(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / max(denom, 1e-12))


def discover_stage1_checkpoints(
    stage1_lib_dir: str,
    tasks: Sequence[str],
    blocks: Sequence[int],
    extra_ckpts: Sequence[str] = (),
) -> List[Dict[str, object]]:
    found: Dict[Tuple[str, int], str] = {}
    for t in tasks:
        for b in blocks:
            cand = os.path.join(stage1_lib_dir, f"{t}_B{b}", f"stage1_primitives_{t}_B{b}.pt")
            if os.path.exists(cand):
                found[(t, int(b))] = cand
    for ep in extra_ckpts:
        if ep and os.path.exists(ep):
            d = torch.load(ep, map_location="cpu", weights_only=False)
            t = str(d["task"])
            b = int(str(d["block"]).lstrip("B"))
            if t in tasks and b in blocks:
                found[(t, b)] = ep

    items: List[Dict[str, object]] = []
    for t in tasks:
        for b in blocks:
            key = (t, int(b))
            if key not in found:
                continue
            ckpt = torch.load(found[key], map_location="cpu", weights_only=False)
            theta = ckpt["canonical_theta"].detach().float().contiguous()
            K = int(theta.shape[0])
            items.append({
                "key": f"{t}_B{b}",
                "task": t,
                "task_idx": TASKS_3.index(t),
                "block": int(b),
                "glob_l": int(b) - 5,
                "ckpt_path": found[key],
                "k": K,
                "theta": theta,
                "c_bias": ckpt["c_bias"].detach().float(),
                "ln2_w": ckpt["ln2_w"].detach().float(),
                "ln2_b": ckpt["ln2_b"].detach().float(),
                "I_global": ckpt.get("I_global_val_b_own", torch.ones(K) / max(1, K)).detach().float(),
                "I_max_img": ckpt.get("I_max_img_val_b_own", torch.ones(K) / max(1, K)).detach().float(),
                "act_rate": ckpt.get("act_rate_val_b_own", torch.full((K,), 0.2)).detach().float(),
                "m1_gate_passed": bool(ckpt.get("m1_gate_passed", False)),
            })
    return items


@torch.no_grad()
def build_view_q_caches(
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    modules: List[dict],
    split_key: str,
    imgs_per_task: int,
    tok_stride: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build balanced canonical q_l caches [M_mods, N_img, N_tok_sub, 768] on GPU (or CPU bf16)
    over common probe split (train_fp_a or train_fp_b) for signed cross-task/cross-layer similarity.
    """
    idx_all = probe[split_key]
    dom_all = probe["dom"]
    hb4_all = probe["hb4"]
    sel_parts = []
    for t_i in range(len(TASKS_3)):
        sub = idx_all[dom_all[idx_all] == t_i][:imgs_per_task]
        sel_parts.append(sub)
    sel_idx = torch.cat(sel_parts, dim=0)
    hb4_b = hb4_all[:, sel_idx].to(device)  # [197, N_img, 768]

    tok_idx = torch.arange(0, 197, tok_stride, device=device, dtype=torch.long)
    q_list = []
    for m in modules:
        hl = forward_to_block_ln2_fp32(wrapper, hb4_b, experts, m["task_idx"], m["glob_l"])  # [N_img, 197, 768]
        lw = m["ln2_w"].to(device)
        lb = m["ln2_b"].to(device)
        lw_safe = torch.where(lw >= 0.0, lw.clamp_min(1e-6), lw.clamp_max(-1e-6))
        q_sub = ((hl[:, tok_idx, :] - lb) / lw_safe).reshape(-1, 768)
        q_list.append(q_sub.to(torch.bfloat16).cpu())
    return torch.stack(q_list, dim=0), sel_idx  # [M_mods, N_tok_tot, 768] bf16


@torch.no_grad()
def sample_single_task_clip_tokens(
    sampler: ClassBalancedQueueSampler,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    mod: dict,
    device: torch.device,
    n_imgs: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample n_imgs own-task images through expert blocks up to mod['glob_l']:
      Returns (hb4_b [197, B, 768], x_mid [197, B, 768], h_ln2 [B, 197, 768], dF_true [B, 197, 768]).
    """
    t_idx, g_l = mod["task_idx"], mod["glob_l"]
    g_idx = torch.tensor([sampler._pop_one(t_idx) for _ in range(n_imgs)], dtype=torch.long)
    hb4_b = probe["hb4"][:, g_idx].to(device)
    v = wrapper.visual
    blocks = wrapper.block_indices
    with torch.amp.autocast(device_type=device.type, enabled=False):
        x = hb4_b.float()
        for l in range(g_l):
            blk = v.transformer.resblocks[blocks[l]]
            mlp = blk.mlp
            x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
            h_l = blk.ln_2(x)
            w1 = mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float()
            b1 = mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float()
            w2 = mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float()
            b2 = mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float()
            x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
        blk_t = v.transformer.resblocks[blocks[g_l]]
        x_mid = x + blk_t.ls_1(blk_t.attention(blk_t.ln_1(x)))
        h_ln2 = blk_t.ln_2(x_mid).permute(1, 0, 2).contiguous().float()
        dF_true = compute_target_diff_fp32(wrapper, h_ln2, experts, t_idx, g_l)
        return hb4_b, x_mid, h_ln2, dF_true


def forward_clip_terminal_from_xmid(
    wrapper: FrozenCLIPMLPWrapper,
    head_t: nn.Module,
    experts: Dict[str, object],
    x_mid: torch.Tensor,
    h_ln2: torch.Tensor,
    dF_hat: torch.Tensor,
    base_mlp: Dict[str, torch.Tensor],
    t_idx: int,
    g_l: int,
) -> torch.Tensor:
    """
    Differentiably insert reconstructed MLP delta dF_hat [B, 197, 768] at block g_l
    and run frozen CLIP blocks (g_l+1 .. 11) + frozen classification head to produce logits.
    """
    v = wrapper.visual
    blocks = wrapper.block_indices
    with torch.amp.autocast(device_type=x_mid.device.type, enabled=False):
        blk_t = v.transformer.resblocks[blocks[g_l]]
        mlp_t = blk_t.mlp
        u0 = F.linear(h_ln2.float(), base_mlp["W1"][g_l].float(), base_mlp["b1"][g_l].float())
        y0_ls = blk_t.ls_2(F.linear(mlp_t.gelu(u0), base_mlp["W2"][g_l].float(), base_mlp["b2"][g_l].float())).float()
        y_tot = (y0_ls + dF_hat.float()).permute(1, 0, 2)  # [197, B, 768]
        x = x_mid.float() + y_tot
        for l in range(g_l + 1, len(blocks)):
            blk = v.transformer.resblocks[blocks[l]]
            mlp = blk.mlp
            x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
            h_l = blk.ln_2(x)
            w1 = mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float()
            b1 = mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float()
            w2 = mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float()
            b2 = mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float()
            x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
        xf = x.permute(1, 0, 2)
        xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
        xf = v.ln_post(xf)
        if v.proj is not None:
            xf = xf @ v.proj.float()
        return head_t(xf)


@torch.no_grad()
def extract_flow_step_data(
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    tp_next: Dict[str, torch.Tensor],
    hb4_b: torch.Tensor,
    m_src: dict,
    m_dst: dict,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Extract exact attention weights, LN stds, and canonical q_src / q_dst_base for Flow step."""
    t_idx = m_src["task_idx"]
    g_src = m_src["glob_l"]
    g_dst = m_dst["glob_l"]
    assert g_dst == g_src + 1 and t_idx == m_dst["task_idx"]

    v = wrapper.visual
    blocks = wrapper.block_indices
    with torch.amp.autocast(device_type=device.type, enabled=False):
        x = hb4_b.float()
        for l in range(g_src):
            blk = v.transformer.resblocks[blocks[l]]
            mlp = blk.mlp
            x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
            h_l = blk.ln_2(x)
            w1 = mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float()
            b1 = mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float()
            w2 = mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float()
            b2 = mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float()
            x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()

        # At src block
        blk_s = v.transformer.resblocks[blocks[g_src]]
        mlp_s = blk_s.mlp
        x_mid_s = x + blk_s.ls_1(blk_s.attention(blk_s.ln_1(x)))
        h_src = blk_s.ln_2(x_mid_s)
        u0_s = F.linear(h_src, mlp_s.c_fc.weight.float(), mlp_s.c_fc.bias.float())
        y0_s = blk_s.ls_2(F.linear(mlp_s.gelu(u0_s), mlp_s.c_proj.weight.float(), mlp_s.c_proj.bias.float())).float()
        # Base forward into dst block gives true base attn weights & std_ln1/std_ln2
        x_base_post_src = x_mid_s + y0_s

        blk_d = v.transformer.resblocks[blocks[g_dst]]
        q_ln1_d = blk_d.ln_1(x_base_post_src)
        std_ln1_d = _ln_std(x_base_post_src, blk_d.ln_1.eps).permute(1, 0, 2).contiguous()  # [B, 197, 1]
        _, attn_w_d = _attn_forward_with_weights(blk_d, q_ln1_d)                             # [B, H, 197, 197]
        att_out_d = blk_d.ls_1(blk_d.attn(q_ln1_d, q_ln1_d, q_ln1_d, need_weights=False)[0])
        x_mid_d = x_base_post_src + att_out_d
        std_ln2_d = _ln_std(x_mid_d, blk_d.ln_2.eps).permute(1, 0, 2).contiguous()           # [B, 197, 1]
        h_dst_base = blk_d.ln_2(x_mid_d)

        def _to_q(h_lnd: torch.Tensor, lw: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
            lw_d = lw.to(device)
            lb_d = lb.to(device)
            lw_safe = torch.where(lw_d >= 0.0, lw_d.clamp_min(1e-6), lw_d.clamp_max(-1e-6))
            return ((h_lnd.permute(1, 0, 2) - lb_d) / lw_safe).contiguous().float()

        return {
            "q_src": _to_q(h_src, m_src["ln2_w"], m_src["ln2_b"]),
            "q_dst_base": _to_q(h_dst_base, m_dst["ln2_w"], m_dst["ln2_b"]),
            "attn_w_dst": attn_w_d.float(),
            "std_ln1_dst": std_ln1_d.float(),
            "std_ln2_dst": std_ln2_d.float(),
            "tp": tp_next,
        }


def _to_q_l(h_ln2: torch.Tensor, ln2_w: torch.Tensor, ln2_b: torch.Tensor) -> torch.Tensor:
    lw = ln2_w.to(h_ln2.device).float()
    lb = ln2_b.to(h_ln2.device).float()
    lw_safe = torch.where(lw >= 0.0, lw.clamp_min(1e-6), lw.clamp_max(-1e-6))
    return (h_ln2.float() - lb) / lw_safe


def compute_dual_view_similarity_loss(
    model: Stage2GenerativeModel,
    modules: List[dict],
    q_va: torch.Tensor,
    q_vb: torch.Tensor,
    n_per_mod: int,
    tau_fn: float = 0.15,
    tau_hyp: float = 1.0,
    seed_gen: Optional[torch.Generator] = None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Sample stratified primitives across ALL loaded (task, block) modules, encode to stable mu_s,
    and align Hyperbolic neighbor distribution with SIGNED View A / View B functional similarity.
    """
    thetas_list, y_a_list, y_b_list, mod_ids, task_ids = [], [], [], [], []
    for m_i, mod in enumerate(modules):
        idx = sample_stratified_indices(mod["act_rate"], mod["I_global"], mod["I_max_img"], n_per_mod, seed_gen=seed_gen)
        th_sub = mod["theta"][idx].to(device)
        thetas_list.append(th_sub)
        mod_ids.extend([m_i] * int(idx.numel()))
        task_ids.extend([mod["task_idx"]] * int(idx.numel()))
        with torch.no_grad():
            qa = q_va[m_i].to(device=device, dtype=torch.float32)  # [N_tok, 768]
            qb = q_vb[m_i].to(device=device, dtype=torch.float32)
            ya = GeodesicFunctionalDecoder.execute_per_primitive_outputs(qa, th_sub, differentiable=False)  # [N_tok, n, 768]
            yb = GeodesicFunctionalDecoder.execute_per_primitive_outputs(qb, th_sub, differentiable=False)
            y_a_list.append(ya.reshape(qa.shape[0] * 768, -1).T)  # [n, N_tok*768]
            y_b_list.append(yb.reshape(qb.shape[0] * 768, -1).T)

    th_all = torch.cat(thetas_list, dim=0)  # [M, 2308]
    M = int(th_all.shape[0])
    enc = model.encode(th_all)
    mu_s = enc["mu_s"]  # stable manifold position

    with torch.no_grad():
        YA = F.normalize(torch.cat(y_a_list, dim=0), dim=-1, eps=1e-8)  # [M, N_tok*768]
        YB = F.normalize(torch.cat(y_b_list, dim=0), dim=-1, eps=1e-8)
        CA = torch.matmul(YA, YA.T)  # SIGNED cosine [-1, 1]
        CB = torch.matmul(YB, YB.T)
        eye_mask = torch.eye(M, dtype=torch.bool, device=device)
        CA = CA.masked_fill(eye_mask, -1e9)
        CB = CB.masked_fill(eye_mask, -1e9)
        PA = F.softmax(CA / float(tau_fn), dim=-1)
        PB = F.softmax(CB / float(tau_fn), dim=-1)

    d_sq = pairwise_lorentz_dist_sq(mu_s, mu_s).masked_fill(eye_mask, 1e9)
    log_PH = F.log_softmax(-d_sq / float(tau_hyp), dim=-1)
    kl_a = F.kl_div(log_PH, PA, reduction="batchmean")
    kl_b = F.kl_div(log_PH, PB, reduction="batchmean")
    loss = 0.5 * (kl_a + kl_b)
    return loss, {
        "sim_kl": round(float(loss.detach().item()), 6),
        "r_med": round(float(lorentz_radius(mu_s.detach()).median().item()), 4),
    }


@torch.no_grad()
def eval_native_param_clip_dev(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    base_mlp: Dict[str, torch.Tensor],
    dev_cache: dict,
    dW1_hat: torch.Tensor,
    db1_hat: torch.Tensor,
    dW2_hat: torch.Tensor,
    db2_hat: torch.Tensor,
    device: torch.device,
    bs: int = 32,
) -> Dict[str, object]:
    """Strict FP32 end-to-end Real CLIP Dev evaluation of reconstructed native MLP delta weights."""
    task = dev_cache["task"]
    t_idx = int(dev_cache["target_task_idx"])
    g_l = int(dev_cache["target_glob_l"])
    v = wrapper.visual
    blocks = wrapper.block_indices
    head_t = heads[task]
    blk_t = v.transformer.resblocks[blocks[g_l]]

    w1_tot = base_mlp["W1"][g_l].float().to(device) + dW1_hat.float().to(device)
    b1_tot = base_mlp["b1"][g_l].float().to(device) + db1_hat.float().to(device)
    w2_tot = base_mlp["W2"][g_l].float().to(device) + dW2_hat.float().to(device)
    b2_tot = base_mlp["b2"][g_l].float().to(device) + db2_hat.float().to(device)

    n_img = int(dev_cache["n_images"])
    lg_rec_list = []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for s0 in range(0, n_img, bs):
            s1 = min(n_img, s0 + bs)
            xm = dev_cache["x_mid"][s0:s1].permute(1, 0, 2).to(device).float()
            hl = dev_cache["h_ln2"][s0:s1].permute(1, 0, 2).to(device).float()
            ut = F.linear(hl, w1_tot, b1_tot)
            yt = F.linear(blk_t.mlp.gelu(ut), w2_tot, b2_tot)
            x = xm + blk_t.ls_2(yt).float()
            for l in range(g_l + 1, len(blocks)):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x)
                w1 = mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float()
                b1 = mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float()
                w2 = mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float()
                b2 = mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float()
                x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
            xf = x.permute(1, 0, 2)
            xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
            xf = v.ln_post(xf)
            if v.proj is not None:
                xf = xf @ v.proj.float()
            lg_rec_list.append(head_t(xf).cpu())

    lg_rec = torch.cat(lg_rec_list, dim=0)
    lg_nat = dev_cache["logits_native"]
    lbl = dev_cache["labels"]
    acc_rec = 100.0 * float((lg_rec.argmax(dim=-1) == lbl).float().mean().item())
    agree = 100.0 * float((lg_rec.argmax(dim=-1) == lg_nat.argmax(dim=-1)).float().mean().item())
    p_nat = F.softmax(lg_nat.float(), dim=-1)
    kl = float(F.kl_div(F.log_softmax(lg_rec.float(), dim=-1), p_nat, reduction="batchmean").item())
    return {
        "native_acc_pp": dev_cache["native_acc_pp"],
        "param_rec_acc_pp": round(acc_rec, 3),
        "delta_pp": round(acc_rec - dev_cache["native_acc_pp"], 4),
        "agree_pct": round(agree, 3),
        "kl": round(kl, 6),
    }


@torch.no_grad()
def eval_func_theta_clip_dev(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    dev_cache: dict,
    theta_eval: torch.Tensor,
    c_bias: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    device: torch.device,
    bs: int = 32,
) -> Dict[str, object]:
    """Strict FP32 end-to-end Real CLIP Dev evaluation of decoded canonical theta_hat."""
    task = dev_cache["task"]
    t_idx = int(dev_cache["target_task_idx"])
    g_l = int(dev_cache["target_glob_l"])
    v = wrapper.visual
    blocks = wrapper.block_indices
    head_t = heads[task]
    theta_dev = theta_eval.to(device).float()
    cb_dev = c_bias.to(device).float()

    n_img = int(dev_cache["n_images"])
    lg_list = []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for s0 in range(0, n_img, bs):
            s1 = min(n_img, s0 + bs)
            xm = dev_cache["x_mid"][s0:s1].permute(1, 0, 2).to(device).float()
            hl = dev_cache["h_ln2"][s0:s1].to(device).float()  # [b, 197, 768]
            yb = dev_cache["y_base"][s0:s1].permute(1, 0, 2).to(device).float()
            ql = _to_q_l(hl, ln2_w, ln2_b)
            df_hat, _ = GeodesicFunctionalDecoder.execute_decoded_theta(ql, theta_dev, c_bias=cb_dev, differentiable=False)
            x = xm + yb + df_hat.permute(1, 0, 2)
            for l in range(g_l + 1, len(blocks)):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x)
                w1 = mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float()
                b1 = mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float()
                w2 = mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float()
                b2 = mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float()
                x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
            xf = x.permute(1, 0, 2)
            xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
            xf = v.ln_post(xf)
            if v.proj is not None:
                xf = xf @ v.proj.float()
            lg_list.append(head_t(xf).cpu())

    lg_tc = torch.cat(lg_list, dim=0)
    lg_nat = dev_cache["logits_native"]
    lbl = dev_cache["labels"]
    acc = 100.0 * float((lg_tc.argmax(dim=-1) == lbl).float().mean().item())
    agree = 100.0 * float((lg_tc.argmax(dim=-1) == lg_nat.argmax(dim=-1)).float().mean().item())
    p_nat = F.softmax(lg_nat.float(), dim=-1)
    kl = float(F.kl_div(F.log_softmax(lg_tc.float(), dim=-1), p_nat, reduction="batchmean").item())
    return {"acc_pp": round(acc, 3), "delta_pp": round(acc - dev_cache["native_acc_pp"], 4), "agree_pct": round(agree, 3), "kl": round(kl, 6)}


@torch.no_grad()
def run_stage2_diagnostics(
    model: Stage2GenerativeModel,
    modules: List[dict],
    val_caches: Dict[str, dict],
    dev_caches: Dict[str, dict],
    q_vb_sim: torch.Tensor,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    base_mlp: Dict[str, torch.Tensor],
    probe: dict,
    tp_all: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, object]:
    """
    5 Core Stage II Generative Hyperbolic Space Diagnostics:
      1. Anchor fidelity (Stage I vs Stage II Func Dec vs Stage II Native Param Dec + Real CLIP Dev).
      2. Local tangent perturbation across radii: BOTH core functional retention AND parameter/weight variation.
      3. Geodesic interpolation across same-task and cross-task pairs.
      4. Held-out unseen 50% subsets & cross-task 50/50 mixed configs native MLP writeback FVU.
      5. Emergent organization audit: r(mu) spread, View B Spearman & AUROC, opposite-sign candidates,
         and (if multi-block) radial hierarchy along Flow edges + cross-task sharing.
    """
    model.eval()
    D = model.d_model

    # 1. Anchor Fidelity per loaded (task, block)
    anchor_results: List[dict] = []
    mu_list, sub_idx_list, mod_idx_list, task_idx_list, blk_list = [], [], [], [], []
    for m_i, mod in enumerate(modules):
        th_true = mod["theta"].to(device)
        enc = model.encode(th_true)
        mu_s = enc["mu_s"]
        th_hat = model.decode_functional(mu_s)

        t_i, g_l = mod["task_idx"], mod["glob_l"]
        w1_0, b1_0, w2_0, ls2 = base_mlp["W1"][g_l], base_mlp["b1"][g_l], base_mlp["W2"][g_l], base_mlp["ls2"][g_l]
        dw1_h, db1_h, dw2_h, db2_h = model.decode_native_params(th_hat, w1_0, b1_0, w2_0, ls2, q_chunk=256)
        true_tuple = (
            experts["dW1"][t_i, g_l].float(),
            experts["db1"][t_i, g_l].float(),
            experts["dW2"][t_i, g_l].float(),
            experts["db2"][t_i, g_l].float(),
        )
        lwln_val, lwln_bd = NativeBlockParameterDecoder.compute_lwln_param_loss((dw1_h, db1_h, dw2_h, db2_h), true_tuple)

        # val_b_fp functional FVU
        h_vb = val_caches[mod["key"]]["in_domain_own"]["h"][:64].to(device)
        df_vb = val_caches[mod["key"]]["in_domain_own"]["dF"][:64].to(device)
        q_vb = _to_q_l(h_vb, mod["ln2_w"], mod["ln2_b"])
        cb = mod["c_bias"].to(device)
        df_s1, _ = GeodesicFunctionalDecoder.execute_decoded_theta(q_vb, th_true, c_bias=cb, differentiable=False)
        df_s2_fn, _ = GeodesicFunctionalDecoder.execute_decoded_theta(q_vb, th_hat, c_bias=cb, differentiable=False)
        df_s2_nat = NativeBlockParameterDecoder.apply_native_mlp_delta(h_vb, w1_0, b1_0, w2_0, ls2, dw1_h, db1_h, dw2_h, db2_h)

        en = (df_vb ** 2).mean().clamp_min(1e-8)
        fvu_s1 = float(((df_vb - df_s1) ** 2).mean() / en)
        fvu_s2_fn = float(((df_vb - df_s2_fn) ** 2).mean() / en)
        fvu_s2_nat = float(((df_vb - df_s2_nat) ** 2).mean() / en)
        fvu_fn_vs_nat = float(((df_s1 - df_s2_nat) ** 2).mean() / (df_s1 ** 2).mean().clamp_min(1e-8))

        clip_s1 = eval_func_theta_clip_dev(wrapper, heads, experts, dev_caches[mod["key"]], th_true, cb, mod["ln2_w"], mod["ln2_b"], device)
        clip_s2_fn = eval_func_theta_clip_dev(wrapper, heads, experts, dev_caches[mod["key"]], th_hat, cb, mod["ln2_w"], mod["ln2_b"], device)
        clip_s2_nat = eval_native_param_clip_dev(wrapper, heads, experts, base_mlp, dev_caches[mod["key"]], dw1_h, db1_h, dw2_h, db2_h, device)

        anchor_results.append({
            "key": mod["key"],
            "k": mod["k"],
            "lwln_param_loss": round(float(lwln_val.item()), 6),
            "lwln_breakdown": lwln_bd,
            "val_b_fvu_stage1": round(fvu_s1, 6),
            "val_b_fvu_stage2_func_dec": round(fvu_s2_fn, 6),
            "val_b_fvu_stage2_param_dec": round(fvu_s2_nat, 6),
            "val_b_fvu_param_vs_stage1": round(fvu_fn_vs_nat, 6),
            "real_clip_stage1": clip_s1,
            "real_clip_stage2_func_dec": clip_s2_fn,
            "real_clip_stage2_param_dec": clip_s2_nat,
        })

        # Keep stratified 64 per module for geometry diagnostics (reuse exact idx_sub in View-B audit!)
        idx_sub = sample_stratified_indices(mod["act_rate"], mod["I_global"], mod["I_max_img"], min(64, mod["k"]))
        mu_list.append(mu_s[idx_sub])
        sub_idx_list.append(idx_sub)
        mod_idx_list.extend([m_i] * int(idx_sub.numel()))
        task_idx_list.extend([t_i] * int(idx_sub.numel()))
        blk_list.extend([mod["block"]] * int(idx_sub.numel()))

    # 2. Local Tangent Perturbation Diagnostic (Core Functional Retention + Parameter Sensitivity)
    mod0 = modules[0]
    m0_g = mod0["glob_l"]
    idx_p = sample_stratified_indices(mod0["act_rate"], mod0["I_global"], mod0["I_max_img"], min(128, mod0["k"]))
    th_p = mod0["theta"][idx_p].to(device)
    mu_p = model.encode(th_p)["mu_s"]
    th_base_dec = model.decode_functional(mu_p)
    q_diag = _to_q_l(val_caches[mod0["key"]]["in_domain_own"]["h"][:24].to(device), mod0["ln2_w"], mod0["ln2_b"])[:, ::4, :].reshape(-1, 768)
    y_base_p = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_diag, th_base_dec, differentiable=False)
    dw1_b, db1_b, dw2_b, db2_b = model.decode_native_params(
        th_base_dec, base_mlp["W1"][m0_g], base_mlp["b1"][m0_g], base_mlp["W2"][m0_g], base_mlp["ls2"][m0_g], q_chunk=256
    )
    gen_diag = torch.Generator(device=device).manual_seed(2026)
    pert_dirs = torch.randn(mu_p.shape, generator=gen_diag, device=device)

    pert_results = []
    for rad in (0.05, 0.15, 0.30, 0.60, 1.00):
        z_pert = lorentz_tangent_perturb(mu_p, pert_dirs, step_norm=rad)
        th_pert = model.decode_functional(z_pert)
        y_pert = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_diag, th_pert, differentiable=False)
        fn_fvu = float(((y_pert - y_base_p) ** 2).mean() / (y_base_p ** 2).mean().clamp_min(1e-8))
        fn_cos = float(F.cosine_similarity(y_base_p.permute(1, 0, 2).reshape(idx_p.numel(), -1), y_pert.permute(1, 0, 2).reshape(idx_p.numel(), -1), dim=-1).mean().item())
        theta_rel_chg = float((th_pert - th_base_dec).norm() / th_base_dec.norm().clamp_min(1e-8))

        dw1_pt, db1_pt, dw2_pt, db2_pt = model.decode_native_params(
            th_pert, base_mlp["W1"][m0_g], base_mlp["b1"][m0_g], base_mlp["W2"][m0_g], base_mlp["ls2"][m0_g], q_chunk=256
        )
        dw_rel = float((dw1_pt - dw1_b).norm() / dw1_b.norm().clamp_min(1e-8))
        pert_results.append({
            "step_norm": float(rad),
            "func_rel_fvu_vs_center": round(fn_fvu, 6),
            "func_cos_vs_center": round(fn_cos, 6),
            "theta_hat_rel_change": round(theta_rel_chg, 6),
            "native_dW1_rel_change": round(dw_rel, 6),
        })

    # 3. Geodesic Interpolation Diagnostic (same-task & cross-task pairs)
    mu_sub_all = torch.cat(mu_list, dim=0)
    n_sub = int(mu_sub_all.shape[0])
    alphas = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], device=device)
    geodesic_results: Dict[str, List[dict]] = {}
    for pair_kind in ("same_task", "cross_task"):
        pairs_a, pairs_b = [], []
        for p_i in range(n_sub):
            for p_j in range(p_i + 1, n_sub):
                same_t = (task_idx_list[p_i] == task_idx_list[p_j])
                if (pair_kind == "same_task" and same_t) or (pair_kind == "cross_task" and not same_t):
                    pairs_a.append(p_i)
                    pairs_b.append(p_j)
                    if len(pairs_a) >= 24:
                        break
            if len(pairs_a) >= 24:
                break
        if not pairs_a:
            continue
        ia = torch.tensor(pairs_a, device=device, dtype=torch.long)
        ib = torch.tensor(pairs_b, device=device, dtype=torch.long)
        path = lorentz_geodesic_interp(mu_sub_all[ia], mu_sub_all[ib], alphas)  # [5, P, d]
        rows = []
        y0 = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_diag, model.decode_functional(path[0]), differentiable=False)
        y1 = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_diag, model.decode_functional(path[-1]), differentiable=False)
        end_rms = 0.5 * (float(y0.pow(2).mean().sqrt().item()) + float(y1.pow(2).mean().sqrt().item()))
        for s_i, al_v in enumerate(alphas.tolist()):
            th_m = model.decode_functional(path[s_i])
            ym = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_diag, th_m, differentiable=False)
            ym_rms = float(ym.pow(2).mean().sqrt().item())
            act_r = float((ym.abs().sum(dim=-1) > 1e-6).float().mean().item())
            y_lin = (1.0 - al_v) * y0 + al_v * y1
            lin_fvu = float(((ym - y_lin) ** 2).mean() / (y_lin ** 2).mean().clamp_min(1e-8))
            rows.append({
                "alpha": round(float(al_v), 2),
                "act_rate": round(act_r, 4),
                "rms_ratio_to_endpoints": round(ym_rms / max(end_rms, 1e-8), 4),
                "rel_fvu_vs_endpoint_blend": round(lin_fvu, 5),
            })
        geodesic_results[pair_kind] = rows

    # 4. Held-out Unseen 50% Subset & Cross-Task Mixture Native Writeback
    unseen_writeback: List[dict] = []
    # 4a. 50% subset on mod0
    perm0 = torch.randperm(mod0["k"], generator=torch.Generator().manual_seed(999))[: mod0["k"] // 2]
    th_sub_true = mod0["theta"][perm0].to(device)
    th_sub_hat = model.decode_functional(model.encode(th_sub_true)["mu_s"])
    h_sub = val_caches[mod0["key"]]["in_domain_own"]["h"][:32].to(device)
    q_sub = _to_q_l(h_sub, mod0["ln2_w"], mod0["ln2_b"])
    df_sub_tgt, _ = GeodesicFunctionalDecoder.execute_decoded_theta(q_sub, th_sub_true, c_bias=None, differentiable=False)
    dw1_s, db1_s, dw2_s, db2_s = model.decode_native_params(
        th_sub_hat, base_mlp["W1"][m0_g], base_mlp["b1"][m0_g], base_mlp["W2"][m0_g], base_mlp["ls2"][m0_g], q_chunk=256
    )
    df_sub_nat = NativeBlockParameterDecoder.apply_native_mlp_delta(
        h_sub, base_mlp["W1"][m0_g], base_mlp["b1"][m0_g], base_mlp["W2"][m0_g], base_mlp["ls2"][m0_g], dw1_s, db1_s, dw2_s, db2_s
    )
    unseen_writeback.append({
        "config": f"50pct_subset_{mod0['key']}",
        "k_config": int(th_sub_true.shape[0]),
        "native_writeback_fvu_vs_stage1_subset": round(float(((df_sub_nat - df_sub_tgt) ** 2).mean() / (df_sub_tgt ** 2).mean().clamp_min(1e-8)), 6),
    })

    # 4b. Cross-task mixture if >=2 tasks present at same block
    by_blk: Dict[int, List[dict]] = {}
    for m in modules:
        by_blk.setdefault(m["block"], []).append(m)
    for blk_num, mlist in sorted(by_blk.items()):
        if len(mlist) >= 2:
            ma, mb = mlist[0], mlist[1]
            ia = torch.randperm(ma["k"], generator=torch.Generator().manual_seed(777 + blk_num))[: min(512, ma["k"] // 3)]
            ib = torch.randperm(mb["k"], generator=torch.Generator().manual_seed(888 + blk_num))[: min(512, mb["k"] // 3)]
            th_mix_true = torch.cat([ma["theta"][ia], mb["theta"][ib]], dim=0).to(device)
            th_mix_hat = model.decode_functional(model.encode(th_mix_true)["mu_s"])
            gl = ma["glob_l"]
            h_mix = val_caches[ma["key"]]["in_domain_own"]["h"][:32].to(device)
            q_mix = _to_q_l(h_mix, ma["ln2_w"], ma["ln2_b"])
            df_mix_tgt, _ = GeodesicFunctionalDecoder.execute_decoded_theta(q_mix, th_mix_true, c_bias=None, differentiable=False)
            dw1_x, db1_x, dw2_x, db2_x = model.decode_native_params(
                th_mix_hat, base_mlp["W1"][gl], base_mlp["b1"][gl], base_mlp["W2"][gl], base_mlp["ls2"][gl], q_chunk=256
            )
            df_mix_nat = NativeBlockParameterDecoder.apply_native_mlp_delta(
                h_mix, base_mlp["W1"][gl], base_mlp["b1"][gl], base_mlp["W2"][gl], base_mlp["ls2"][gl], dw1_x, db1_x, dw2_x, db2_x
            )
            unseen_writeback.append({
                "config": f"cross_mix_{ma['task']}+{mb['task']}_B{blk_num}",
                "k_config": int(th_mix_true.shape[0]),
                "native_writeback_fvu_vs_stage1_mix": round(float(((df_mix_nat - df_mix_tgt) ** 2).mean() / (df_mix_tgt ** 2).mean().clamp_min(1e-8)), 6),
            })
            break

    # 5. Emergent Geometric Organization Audit (using View B held-out functional fields on EXACT same sub_idx_list)
    yb_vecs = []
    for m_i, mod in enumerate(modules):
        idx_s = sub_idx_list[m_i]
        th_s = mod["theta"][idx_s].to(device)
        qb = q_vb_sim[m_i].to(device=device, dtype=torch.float32)
        yb = GeodesicFunctionalDecoder.execute_per_primitive_outputs(qb, th_s, differentiable=False)
        yb_vecs.append(yb.reshape(qb.shape[0] * 768, -1).T)
    YB_all = F.normalize(torch.cat(yb_vecs, dim=0), dim=-1, eps=1e-8)
    CB_pw = torch.matmul(YB_all, YB_all.T)
    n_tot_g = int(mu_sub_all.shape[0])
    tri = torch.triu(torch.ones((n_tot_g, n_tot_g), dtype=torch.bool, device=device), diagonal=1)
    d_pw = lorentz_dist_sq(mu_sub_all[:, None, :], mu_sub_all[None, :, :]).clamp_min(0.0).sqrt()

    cb_vals = CB_pw[tri].cpu().numpy()
    dh_vals = d_pw[tri].cpu().numpy()
    spearman_signed = _spearman_corr_np(cb_vals, -dh_vals)
    # AUROC for top-10% positive functional neighbors predicted by -d_H
    pos_thresh = float(np.percentile(cb_vals, 90))
    pos_mask = cb_vals >= pos_thresh
    neg_mask = ~pos_mask
    if pos_mask.any() and neg_mask.any():
        ranks = np.argsort(np.argsort(-dh_vals)).astype(np.float64) + 1.0
        n_pos, n_neg = float(pos_mask.sum()), float(neg_mask.sum())
        auroc_top10 = float((ranks[pos_mask].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))
    else:
        auroc_top10 = 0.5

    opp_mask = cb_vals <= -0.45
    opp_info = {
        "count": int(opp_mask.sum()),
        "median_dH": round(float(np.median(dh_vals[opp_mask])), 4) if opp_mask.any() else None,
        "all_pairs_median_dH": round(float(np.median(dh_vals)), 4),
    }

    r_all_np = lorentz_radius(mu_sub_all).cpu().numpy()
    r_by_block = {}
    blk_arr = np.array(blk_list)
    for b_u in sorted(set(blk_list)):
        r_by_block[f"B{b_u}"] = _quantiles_summary(r_all_np[blk_arr == b_u])

    # Cross-task nearest-neighbor fraction
    cross_nn_frac = None
    if len(set(task_idx_list)) >= 2:
        d_masked = d_pw.clone()
        d_masked.fill_diagonal_(1e9)
        nn_idx = d_masked.argmin(dim=-1).cpu().tolist()
        cross_nn_frac = round(sum(1 for i_u, j_u in enumerate(nn_idx) if task_idx_list[i_u] != task_idx_list[j_u]) / max(1, n_tot_g), 4)

    # Multi-block emergent Flow check (if adjacent layers exist)
    flow_diag: List[dict] = []
    mod_map = {(m["task"], m["block"]): m for m in modules}
    if len(by_blk) >= 2:
        tp_by_dst = {DEFAULT_BLOCKS[l + 1] + 1: tp_all[l] for l in range(len(tp_all))}
        val_b_idx = probe["val_b_fp"]
        dom_all = probe["dom"]
        for m_src in modules:
            nxt_key = (m_src["task"], m_src["block"] + 1)
            if nxt_key not in mod_map:
                continue
            m_dst = mod_map[nxt_key]
            g_sel = val_b_idx[dom_all[val_b_idx] == m_src["task_idx"]][:2]
            hb4_f = probe["hb4"][:, g_sel].to(device)
            fdata = extract_flow_step_data(wrapper, probe, experts, tp_by_dst[m_dst["block"]], hb4_f, m_src, m_dst, device)
            isrc = sample_stratified_indices(m_src["act_rate"], m_src["I_global"], m_src["I_max_img"], min(128, m_src["k"]))
            idst = sample_stratified_indices(m_dst["act_rate"], m_dst["I_global"], m_dst["I_max_img"], min(128, m_dst["k"]))
            esrc = model.encode(m_src["theta"][isrc].to(device))
            edst = model.encode(m_dst["theta"][idst].to(device))
            fl_loss, fl_st = model.flow.compute_subset_flow_loss(
                v_src=esrc["v_mu"],
                v_dst=edst["v_mu"],
                q_src=fdata["q_src"],
                theta_src=m_src["theta"][isrc].to(device),
                q_dst_base=fdata["q_dst_base"],
                theta_dst=m_dst["theta"][idst].to(device),
                attn_w_dst=fdata["attn_w_dst"],
                std_ln1_dst=fdata["std_ln1_dst"],
                std_ln2_dst=fdata["std_ln2_dst"],
                ln1_w_dst=fdata["tp"]["ln1_w"],
                ov_h_dst=fdata["tp"]["ov_h"],
                ls1_w_dst=fdata["tp"]["ls1_w"],
            )
            _, pi_c = model.flow.compute_attention(esrc["v_mu"], edst["v_mu"])
            r_s = lorentz_radius(esrc["mu_s"])
            r_d = lorentz_radius(edst["mu_s"])
            rows_e, cols_e = torch.nonzero(pi_c > 0.05, as_tuple=True)
            frac_out = float((r_d[rows_e] > r_s[cols_e]).float().mean().item()) if rows_e.numel() > 0 else 0.0
            flow_diag.append({
                "edge": f"{m_src['task']}_B{m_src['block']}->B{m_dst['block']}",
                **fl_st,
                "n_edges_gt005": int(rows_e.numel()),
                "frac_r_child_gt_r_parent": round(frac_out, 4),
            })

    return {
        "anchor_fidelity": anchor_results,
        "local_perturbation": pert_results,
        "geodesic_interpolation": geodesic_results,
        "unseen_config_writeback": unseen_writeback,
        "emergent_organization": {
            "r_mu_all_quantiles": _quantiles_summary(r_all_np),
            "r_mu_by_block": r_by_block,
            "view_b_signed_spearman": round(spearman_signed, 5),
            "view_b_top10_auroc": round(auroc_top10, 5),
            "opposite_sign_candidates_cos_le_m045": opp_info,
            "cross_task_nn_frac": cross_nn_frac,
            "flow_diagnostics": flow_diag,
        },
    }


def make_stage2_figure(report: dict, out_png: str) -> None:
    plt.rcParams.update({"font.size": 9.5, "figure.dpi": 150})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    fig.suptitle(
        f"MHRON 8.0 Stage II — Generative Hyperbolic Space ({len(report['modules'])} Modules)",
        fontsize=12.5, fontweight="bold",
    )

    # Panel A: Training Fidelity & Organization Curves
    ax = axes[0, 0]
    hist = report["train_history"]
    steps = [h["step"] for h in hist]
    ax.plot(steps, [h["l_rw"] for h in hist], "-o", ms=3, lw=1.8, color="#1b9e77", label="L_RW")
    ax.plot(steps, [h["l_param"] for h in hist], "-s", ms=3, lw=1.8, color="#d95f02", label="L_param (LWLN)")
    ax.plot(steps, [h["l_nat_func"] for h in hist], "-^", ms=3, lw=1.8, color="#7570b3", label="L_native_func")
    ax2 = ax.twinx()
    ax2.plot(steps, [h["r_med"] for h in hist], "--", lw=1.5, color="#e7298a", label="median r(mu)")
    ax2.set_ylabel("median r(mu)", color="#e7298a")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Fidelity Losses")
    ax.set_title("A. Stage II Joint Training Trajectory")
    ax.grid(True, alpha=0.28)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    # Panel B: Anchor Comparison across Modules (FVU & CLIP Acc)
    ax = axes[0, 1]
    anc = report["diagnostics"]["anchor_fidelity"]
    keys = [a["key"] for a in anc]
    x = np.arange(len(keys))
    w = 0.26
    ax.bar(x - w, [a["val_b_fvu_stage1"] for a in anc], width=w, color="#66c2a5", label="Stage I Freeze")
    ax.bar(x, [a["val_b_fvu_stage2_func_dec"] for a in anc], width=w, color="#fc8d62", label="Stage II Func Dec")
    ax.bar(x + w, [a["val_b_fvu_stage2_param_dec"] for a in anc], width=w, color="#8da0cb", label="Stage II Param Dec")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("val_b In-Domain FVU")
    ax.set_title("B. Strictly Chained Reconstruction vs Stage I")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8)

    # Panel C: Local Tangent Perturbation (Functional Retention vs Weight Sensitivity)
    ax = axes[1, 0]
    pert = report["diagnostics"]["local_perturbation"]
    rads = [p["step_norm"] for p in pert]
    ax.plot(rads, [p["func_cos_vs_center"] for p in pert], "-o", lw=2.0, color="#1b9e77", label="Core Func Cos Similarity")
    ax.plot(rads, [p["theta_hat_rel_change"] for p in pert], "-s", lw=1.8, color="#d95f02", label="Decoded theta_hat Rel Change")
    ax.plot(rads, [p["native_dW1_rel_change"] for p in pert], "-^", lw=1.8, color="#7570b3", label="Native dW1 Rel Change")
    ax.set_xlabel("Tangent Perturbation Radius ||v||_L")
    ax.set_ylabel("Similarity / Relative Change")
    ax.set_title("C. Local Generative Sensitivity vs Core Retention")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8)

    # Panel D: Geodesic Interpolation Behavior
    ax = axes[1, 1]
    gmap = report["diagnostics"]["geodesic_interpolation"]
    colors = {"same_task": "#1b9e77", "cross_task": "#e7298a"}
    for kind, rows in gmap.items():
        als = [r["alpha"] for r in rows]
        ax.plot(als, [r["rms_ratio_to_endpoints"] for r in rows], "-o", lw=2.0, color=colors.get(kind, "#386cb0"), label=f"{kind}: RMS ratio")
        ax.plot(als, [r["act_rate"] for r in rows], "--s", lw=1.6, color=colors.get(kind, "#386cb0"), alpha=0.75, label=f"{kind}: Act rate")
    ax.set_xlabel("Geodesic Interpolation Fraction alpha")
    ax.set_ylabel("Ratio / Activation Rate")
    org = report["diagnostics"]["emergent_organization"]
    ax.set_title(f"D. Geodesic Interp & View-B Spearman={org['view_b_signed_spearman']:.3f}")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage1_lib_dir", type=str, default="/root/autodl-tmp/mhron_v80/stage1_lib")
    p.add_argument("--extra_ckpt", type=str, nargs="*", default=["/root/autodl-tmp/mhron_v80/results_m1_v11_cars_b10/stage1_primitives_Cars_B10.pt"])
    p.add_argument("--tasks", type=str, nargs="+", default=["Cars"])
    p.add_argument("--blocks", type=int, nargs="+", default=[10])
    p.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v80/results_stage2_cars_b10")
    p.add_argument("--probe_cache", type=str, default="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    p.add_argument("--geom_dim", type=int, default=32)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--d_tok", type=int, default=256)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--alpha_param", type=float, default=0.5)
    p.add_argument("--alpha_nat_func", type=float, default=1.0)
    p.add_argument("--alpha_term", type=float, default=0.25)
    p.add_argument("--beta_kl", type=float, default=1e-4)
    p.add_argument("--lam_org", type=float, default=0.5)
    p.add_argument("--gamma_flow", type=float, default=0.5)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.steps = 20
        args.log_every = 10

    disable_tf32()
    torch.manual_seed(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    modules = discover_stage1_checkpoints(args.stage1_lib_dir, args.tasks, args.blocks, extra_ckpts=args.extra_ckpt)
    if not modules:
        raise RuntimeError(f"No Stage I checkpoints found under {args.stage1_lib_dir} for tasks={args.tasks}, blocks={args.blocks}")
    mod_desc = [f"{m['key']}(K={m['k']})" for m in modules]
    print(f"[Stage II] Loaded {len(modules)} Stage I modules: {mod_desc}", flush=True)

    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    val_preprocess = enc.val_preprocess
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    wrapper.eval()
    base_mlp = wrapper.get_base_mlp_params(device=device)
    experts = load_phase0_experts(device=device)
    tp_all = extract_frozen_block_linear_params(wrapper)
    probe = build_or_load_probe_b4_v71(wrapper, val_preprocess, experts, device, cache_path=args.probe_cache)
    sampler = ClassBalancedQueueSampler(probe, split_key="train_rec", seed=args.seed)

    # Caches
    q_va_sim, _ = build_view_q_caches(wrapper, probe, experts, modules, "train_fp_a", imgs_per_task=4 if args.smoke else 16, tok_stride=16 if args.smoke else 8, device=device)
    q_vb_sim, _ = build_view_q_caches(wrapper, probe, experts, modules, "train_fp_b", imgs_per_task=4 if args.smoke else 16, tok_stride=16 if args.smoke else 8, device=device)
    val_caches: Dict[str, dict] = {}
    dev_caches: Dict[str, dict] = {}
    for mod in modules:
        val_caches[mod["key"]] = build_eval_cache_fp32(wrapper, probe, experts, "val_b_fp", mod["task_idx"], mod["glob_l"], device)
        dev_caches[mod["key"]] = build_dev_fp32_cache(
            wrapper, heads, val_preprocess, experts, mod["task_idx"], mod["glob_l"], device,
            bs=32, max_imgs=(32 if args.smoke else None),
        )
    print(f"[Stage II Caches] Built val_b & strict FP32 dev caches for {len(modules)} modules in {time.time()-t0:.1f}s", flush=True)

    # Init Stage II Model
    model = Stage2GenerativeModel(d_model=768, geom_dim=args.geom_dim, hidden_dim=args.hidden_dim, d_tok=args.d_tok).to(device)
    all_thetas = torch.cat([m["theta"] for m in modules], dim=0)
    std_stats = model.standardizer.fit_(all_thetas)
    print(f"[Standardizer] {std_stats}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)

    # Adjacent transitions available for Flow
    mod_map = {(m["task"], m["block"]): m for m in modules}
    flow_pairs = [(m, mod_map[(m["task"], m["block"] + 1)]) for m in modules if (m["task"], m["block"] + 1) in mod_map]
    tp_by_dst = {DEFAULT_BLOCKS[l + 1] + 1: tp_all[l] for l in range(len(tp_all))}
    by_blk: Dict[int, List[dict]] = {}
    for m in modules:
        by_blk.setdefault(m["block"], []).append(m)
    mix_blks = [b for b, lst in by_blk.items() if len(lst) >= 2]

    rng = torch.Generator(device="cpu").manual_seed(int(args.seed) + 88)
    n_sim_per_mod = max(16, min(64, 192 // len(modules)))

    train_history: List[dict] = []
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            # ------------------------------------------------------------------
            # 1. Sample Type 1: Single Real Primitives (L_RW + L_KL)
            # ------------------------------------------------------------------
            mod_s1 = modules[(step - 1) % len(modules)]
            idx_s1 = sample_stratified_indices(mod_s1["act_rate"], mod_s1["I_global"], mod_s1["I_max_img"], min(192, mod_s1["k"]), seed_gen=rng)
            th_s1 = mod_s1["theta"][idx_s1].to(device)
            enc_s1 = model.encode(th_s1)
            z_s1, _, v_s1 = LorentzWrappedNormal.rsample(enc_s1["mu_s"], enc_s1["std"])
            th_s1_hat = model.decode_functional(z_s1)
            l_rw_param = model.standardizer.group_lwln_loss(th_s1_hat, th_s1)

            _, _, h_s1, _ = sample_single_task_clip_tokens(sampler, wrapper, probe, experts, mod_s1, device, n_imgs=2)
            q_s1 = _to_q_l(h_s1[:, ::8, :], mod_s1["ln2_w"], mod_s1["ln2_b"]).reshape(-1, 768)
            with torch.no_grad():
                y_s1_true = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_s1, th_s1, differentiable=False)
            y_s1_hat = GeodesicFunctionalDecoder.execute_per_primitive_outputs(q_s1, th_s1_hat, differentiable=True)
            l_rw_exec = ((y_s1_hat - y_s1_true) ** 2).mean() / (y_s1_true ** 2).mean().clamp_min(1e-6)
            l_rw = 0.5 * l_rw_param + 0.5 * l_rw_exec
            l_kl = LorentzWrappedNormal.kl_mc(enc_s1["mu_s"], enc_s1["std"], z_s1, v_spatial=v_s1, prior_std=1.5).mean()

            # ------------------------------------------------------------------
            # 2. Sample Type 4a: Full Expert Anchor (Chained Func -> Native Param + Terminal CLIP)
            # ------------------------------------------------------------------
            mod_anc = modules[(step * 3) % len(modules)]
            t_anc, gl_anc = mod_anc["task_idx"], mod_anc["glob_l"]
            th_anc = mod_anc["theta"].to(device)
            enc_anc = model.encode(th_anc)
            z_anc, _, _ = LorentzWrappedNormal.rsample(enc_anc["mu_s"], enc_anc["std"])
            th_anc_hat = model.decode_functional(z_anc)

            w1_0, b1_0, w2_0, ls2 = base_mlp["W1"][gl_anc], base_mlp["b1"][gl_anc], base_mlp["W2"][gl_anc], base_mlp["ls2"][gl_anc]
            dw1_h, db1_h, dw2_h, db2_h = model.decode_native_params(th_anc_hat, w1_0, b1_0, w2_0, ls2, q_chunk=256)
            true_p = (
                experts["dW1"][t_anc, gl_anc].float(),
                experts["db1"][t_anc, gl_anc].float(),
                experts["dW2"][t_anc, gl_anc].float(),
                experts["db2"][t_anc, gl_anc].float(),
            )
            l_param, _ = NativeBlockParameterDecoder.compute_lwln_param_loss((dw1_h, db1_h, dw2_h, db2_h), true_p)

            _, x_mid_anc, h_anc, dF_anc_true = sample_single_task_clip_tokens(sampler, wrapper, probe, experts, mod_anc, device, n_imgs=3)
            dF_anc_hat = NativeBlockParameterDecoder.apply_native_mlp_delta(h_anc, w1_0, b1_0, w2_0, ls2, dw1_h, db1_h, dw2_h, db2_h)
            l_nat_anc = ((dF_anc_hat - dF_anc_true) ** 2).mean() / (dF_anc_true ** 2).mean().clamp_min(1e-6)

            with torch.no_grad():
                lg_nat = forward_clip_terminal_from_xmid(wrapper, heads[mod_anc["task"]], experts, x_mid_anc, h_anc, dF_anc_true, base_mlp, t_anc, gl_anc)
                p_nat = F.softmax(lg_nat, dim=-1)
            lg_rec = forward_clip_terminal_from_xmid(wrapper, heads[mod_anc["task"]], experts, x_mid_anc, h_anc, dF_anc_hat, base_mlp, t_anc, gl_anc)
            l_term = F.kl_div(F.log_softmax(lg_rec, dim=-1), p_nat, reduction="batchmean")

            # ------------------------------------------------------------------
            # 3. Sample Type 4b: Random Subsets / Cross-Task Mixtures (Func Supervision ONLY, NO Fake Weights)
            # ------------------------------------------------------------------
            if mix_blks and (step % 2 == 0):
                mb = mix_blks[(step // 2) % len(mix_blks)]
                mlist = by_blk[mb]
                i_a = (step // 2) % len(mlist)
                i_b = (i_a + 1) % len(mlist)
                ma, mb_m = mlist[i_a], mlist[i_b]
                k_a = max(32, int(ma["k"] * (0.25 + 0.25 * float(torch.rand(1, generator=rng).item()))))
                k_b = max(32, int(mb_m["k"] * (0.25 + 0.25 * float(torch.rand(1, generator=rng).item()))))
                ia = torch.randperm(ma["k"], generator=rng)[:k_a]
                ib = torch.randperm(mb_m["k"], generator=rng)[:k_b]
                th_sub = torch.cat([ma["theta"][ia], mb_m["theta"][ib]], dim=0).to(device)
                mod_ctx = ma
            else:
                frac_s = 0.25 + 0.55 * float(torch.rand(1, generator=rng).item())
                k_sub = max(32, int(mod_anc["k"] * frac_s))
                isub = torch.randperm(mod_anc["k"], generator=rng)[:k_sub]
                th_sub = mod_anc["theta"][isub].to(device)
                mod_ctx = mod_anc

            enc_sub = model.encode(th_sub)
            z_sub, _, _ = LorentzWrappedNormal.rsample(enc_sub["mu_s"], enc_sub["std"])
            th_sub_hat = model.decode_functional(z_sub)
            gl_sub = mod_ctx["glob_l"]
            dw1_s, db1_s, dw2_s, db2_s = model.decode_native_params(
                th_sub_hat, base_mlp["W1"][gl_sub], base_mlp["b1"][gl_sub], base_mlp["W2"][gl_sub], base_mlp["ls2"][gl_sub], q_chunk=256
            )
            _, _, h_sub_tok, _ = sample_single_task_clip_tokens(sampler, wrapper, probe, experts, mod_ctx, device, n_imgs=2)
            q_sub_tok = _to_q_l(h_sub_tok, mod_ctx["ln2_w"], mod_ctx["ln2_b"])
            with torch.no_grad():
                dF_sub_tgt, _ = GeodesicFunctionalDecoder.execute_decoded_theta(q_sub_tok, th_sub, c_bias=None, differentiable=False)
            dF_sub_nat = NativeBlockParameterDecoder.apply_native_mlp_delta(
                h_sub_tok, base_mlp["W1"][gl_sub], base_mlp["b1"][gl_sub], base_mlp["W2"][gl_sub], base_mlp["ls2"][gl_sub], dw1_s, db1_s, dw2_s, db2_s
            )
            l_nat_sub = ((dF_sub_nat - dF_sub_tgt) ** 2).mean() / (dF_sub_tgt ** 2).mean().clamp_min(1e-6)
            l_nat_func = 0.65 * l_nat_anc + 0.35 * l_nat_sub

            # ------------------------------------------------------------------
            # 4. Sample Type 2: Functional Similarity Organization (Stable mu_s)
            # ------------------------------------------------------------------
            l_sim, sim_st = compute_dual_view_similarity_loss(
                model, modules, q_va_sim, q_vb_sim, n_per_mod=n_sim_per_mod, seed_gen=rng, device=device
            )

            # ------------------------------------------------------------------
            # 5. Sample Type 3: Variable-Length Subset Hyperbolic Flow (when adjacent blocks exist)
            # ------------------------------------------------------------------
            if flow_pairs:
                m_src, m_dst = flow_pairs[step % len(flow_pairs)]
                isrc = sample_stratified_indices(m_src["act_rate"], m_src["I_global"], m_src["I_max_img"], min(128, m_src["k"]), seed_gen=rng)
                idst = sample_stratified_indices(m_dst["act_rate"], m_dst["I_global"], m_dst["I_max_img"], min(128, m_dst["k"]), seed_gen=rng)
                th_f_src = m_src["theta"][isrc].to(device)
                th_f_dst = m_dst["theta"][idst].to(device)
                v_f_src = model.encode(th_f_src)["v_mu"]
                v_f_dst = model.encode(th_f_dst)["v_mu"]
                g_f = torch.tensor([sampler._pop_one(m_src["task_idx"]) for _ in range(2)], dtype=torch.long)
                hb4_f = probe["hb4"][:, g_f].to(device)
                fdata = extract_flow_step_data(wrapper, probe, experts, tp_by_dst[m_dst["block"]], hb4_f, m_src, m_dst, device)
                l_flow, fl_st = model.flow.compute_subset_flow_loss(
                    v_src=v_f_src,
                    v_dst=v_f_dst,
                    q_src=fdata["q_src"],
                    theta_src=th_f_src,
                    q_dst_base=fdata["q_dst_base"],
                    theta_dst=th_f_dst,
                    attn_w_dst=fdata["attn_w_dst"],
                    std_ln1_dst=fdata["std_ln1_dst"],
                    std_ln2_dst=fdata["std_ln2_dst"],
                    ln1_w_dst=fdata["tp"]["ln1_w"],
                    ov_h_dst=fdata["tp"]["ov_h"],
                    ls1_w_dst=fdata["tp"]["ls1_w"],
                )
            else:
                l_flow = torch.zeros((), device=device, dtype=torch.float32)
                fl_st = {"act_fvu": 0.0}

            l_fidelity = (
                l_rw
                + float(args.alpha_param) * l_param
                + float(args.alpha_nat_func) * l_nat_func
                + float(args.alpha_term) * l_term
                + float(args.beta_kl) * l_kl
            )
            l_organization = l_sim + (float(args.gamma_flow) * l_flow if flow_pairs else 0.0)
            loss = l_fidelity + float(args.lam_org) * l_organization

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step={step}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % max(1, args.log_every) == 0 or step == args.steps:
            rec = {
                "step": int(step),
                "loss": round(float(loss.item()), 5),
                "l_rw": round(float(l_rw.item()), 5),
                "l_param": round(float(l_param.item()), 5),
                "l_nat_func": round(float(l_nat_func.item()), 5),
                "l_nat_anc": round(float(l_nat_anc.item()), 5),
                "l_nat_sub": round(float(l_nat_sub.item()), 5),
                "l_term": round(float(l_term.item()), 5),
                "l_kl": round(float(l_kl.item()), 4),
                "l_sim": round(float(l_sim.item()), 5),
                "l_flow": round(float(l_flow.item()), 5),
                "r_med": sim_st["r_med"],
                "t": round(time.time() - t0, 1),
            }
            train_history.append(rec)
            print(
                f"  [S2 step={step:4d}/{args.steps}] tot={rec['loss']:.4f} | rw={rec['l_rw']:.4f} "
                f"prm={rec['l_param']:.4f} nfn={rec['l_nat_func']:.4f}(sub={rec['l_nat_sub']:.4f}) "
                f"trm={rec['l_term']:.4f} kl={rec['l_kl']:.1f} | sim={rec['l_sim']:.4f} flow={rec['l_flow']:.4f} "
                f"r_med={rec['r_med']:.3f} t={rec['t']}s",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Full 5-Part Generative Space Diagnostics & Save
    # ------------------------------------------------------------------
    diag = run_stage2_diagnostics(
        model, modules, val_caches, dev_caches, q_vb_sim, wrapper, heads, experts, base_mlp, probe, tp_all, device
    )
    ckpt_path = os.path.join(args.out_dir, "stage2_generative_space.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "modules_meta": [{"key": m["key"], "task": m["task"], "block": m["block"], "k": m["k"]} for m in modules],
        "args": vars(args),
    }, ckpt_path)
    report = {
        "milestone": "MHRON_8.0_Stage2_Generative_Space",
        "git_commit": get_git_commit(_HERE),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3) if torch.cuda.is_available() else 0.0,
        "ckpt": ckpt_path,
        "ckpt_sha256": sha256_file(ckpt_path),
        "args": vars(args),
        "modules": [{"key": m["key"], "k": m["k"], "m1_gate_passed": m["m1_gate_passed"]} for m in modules],
        "n_flow_pairs": len(flow_pairs),
        "standardizer": std_stats,
        "train_history": train_history,
        "diagnostics": diag,
    }
    json_path = os.path.join(args.out_dir, "stage2_space_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    png_path = os.path.join(args.out_dir, "stage2_space_overview.png")
    make_stage2_figure(report, png_path)
    print(f"[DONE Stage II] Saved {json_path} & {png_path} | elapsed={report['elapsed_sec']}s", flush=True)
    for anc in diag["anchor_fidelity"]:
        print(
            f"  [Anchor {anc['key']}] S1_FVU={anc['val_b_fvu_stage1']:.4f} | "
            f"S2_Func_FVU={anc['val_b_fvu_stage2_func_dec']:.4f} (CLIP {anc['real_clip_stage2_func_dec']['acc_pp']:.2f}%) | "
            f"S2_Param_FVU={anc['val_b_fvu_stage2_param_dec']:.4f} LWLN={anc['lwln_param_loss']:.4f} "
            f"(CLIP {anc['real_clip_stage2_param_dec']['param_rec_acc_pp']:.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
