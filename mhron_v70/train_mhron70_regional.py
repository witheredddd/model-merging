"""
MHRON 7.0 End-to-End 8-Layer (B5..B12) Joint Regional Trainer (3 tasks: DTD, Cars, MNIST).

Strictly 4-loss unified objective:
    L_total = L_RW-rec + lambda_s * L_sparse + lambda_f * L_fingerprint_2view + lambda_a * L_flow_region

Key guarantees:
  - Strict two-view disjoint public probe pools (View A: 96 imgs, View B: 96 imgs, 32/task each)
    for bidirectional cross-view KL + margin functional fingerprint alignment.
  - Open-set learnable hyperbolic capability regions C_pool=256 (empty unused slots naturally; zero fixed q_c).
  - Region-level cross-layer hyperbolic attention B_l [C, C] with birth slot & exact factored CLIP transport.
  - Strict gradient isolation: c and beta_dec receive ZERO gradient from L_fingerprint or L_flow_region.
"""

import argparse
import copy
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
    extract_frozen_block_linear_params,
    load_phase0_experts,
    run_expert_trajectories,
)
from rw_set_lorentz import (  # noqa: E402
    JumpGELUFn,
    batched_multihead_lorentz_dist,
    native_gelu,
    pairwise_multihead_lorentz_dist_sq,
)
from train_mhron60_lorentz import (  # noqa: E402
    _apply_proximal_c_,
    _calibrate_kappa_once,
    _collect_valid_active_atoms,
    _compute_empirical_stats_and_delta_energy,
    _cosine_warmup_lr,
    _grad_diff_norms,
    _precompute_transport_bases,
    _project_adamw_unit_sphere_momentum_,
    _rw_movement_stats,
    _sample_balanced_idx,
    _snap_vec_and_proj_grads,
)
from regional_lorentz_net import FactoredRegionalTransportFn, RegionalHyperbolicRWNetwork  # noqa: E402


def _split_train_fp_two_views(train_fp: dict, device: torch.device) -> Tuple[dict, dict]:
    """Split train_fp [L, T=3, 192, 197, 768] into two strictly disjoint balanced 96-img GPU views."""
    h = train_fp["h_ln2_layers"]
    L_sel, T_p, N_imgs, S_tok, D = h.shape
    assert N_imgs == 192 and T_p == 3, f"Expected 192 imgs x 3 tasks, got {h.shape}"
    idx_a = torch.cat([torch.arange(t * 64, t * 64 + 32, dtype=torch.long) for t in range(T_p)], dim=0)
    idx_b = torch.cat([torch.arange(t * 64 + 32, (t + 1) * 64, dtype=torch.long) for t in range(T_p)], dim=0)
    set_a, set_b = set(idx_a.tolist()), set(idx_b.tolist())
    assert len(set_a) == 96 and len(set_b) == 96 and set_a.isdisjoint(set_b)
    view_a = {"h_ln2_layers": h[:, :, idx_a].to(device), "layer_indices": train_fp["layer_indices"], "n_images": 96}
    view_b = {"h_ln2_layers": h[:, :, idx_b].to(device), "layer_indices": train_fp["layer_indices"], "n_images": 96}
    return view_a, view_b


@torch.no_grad()
def _build_dual_view_neighbor_index(
    net: RegionalHyperbolicRWNetwork,
    dicts_ref: nn.ModuleList,
    valid_by_l: List[torch.Tensor],
    view_a_gpu: dict,
    view_b_gpu: dict,
    device: torch.device,
    k_pos: int = 8,
    k_mid: int = 8,
    k_hard: int = 8,
    k_rand: int = 8,
    img_chunk: int = 16,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Strip-tiled two-view functional neighbor index:
      - View A mines candidates `cand_A` (`pos_same, pos_cross, mid, hard, rand`) and cross-evaluates `d_B_on_candA`.
      - View B mines candidates `cand_B` and cross-evaluates `d_A_on_candB`.
      - Uses activation cosine * write-direction cosine * (0.5 + 0.5*read_cosine_abs) bounded in [0, 1].
    Keeps peak extra VRAM < 4.5 GB even at N_tot = 73,728 (8 layers x 9,216).
    """
    t0 = time.time()
    was_training = net.proj.training
    net.proj.eval()
    L_sel = len(dicts_ref)

    flat_l_parts, flat_k_parts, d_parts, e_parts, z_parts = [], [], [], [], []
    for loc_l in range(L_sel):
        v_idx = valid_by_l[loc_l].to(device)
        flat_l_parts.append(torch.full((int(v_idx.numel()),), loc_l, dtype=torch.long, device=device))
        flat_k_parts.append(v_idx)
        d_parts.append(F.normalize(dicts_ref[loc_l].d_raw[v_idx].float(), dim=-1, eps=1e-8))
        e_parts.append(F.normalize(dicts_ref[loc_l].e_raw[v_idx].float(), dim=-1, eps=1e-8))
        zl, _, _ = net.encode_features(loc_l, atom_idx=v_idx)
        z_parts.append(zl.detach())

    flat_layer = torch.cat(flat_l_parts, dim=0)
    flat_atom = torch.cat(flat_k_parts, dim=0)
    D_all = torch.cat(d_parts, dim=0)
    E_all = torch.cat(e_parts, dim=0)
    z_all = torch.cat(z_parts, dim=0)
    N_tot = int(flat_layer.numel())

    def _pass1_norm(view_gpu: dict) -> torch.Tensor:
        h0 = view_gpu["h_ln2_layers"][0]
        T_p, N_imgs, S_tok = int(h0.shape[0]), int(h0.shape[1]), int(h0.shape[2])
        col_scale = 1.0 / math.sqrt(float(max(1, T_p * N_imgs * S_tok)))
        sq = torch.zeros(N_tot, device=device, dtype=torch.float32)
        for n0 in range(0, N_imgs, img_chunk):
            n1 = min(N_imgs, n0 + img_chunk)
            ac_list = []
            for loc_l in range(L_sel):
                v_idx = valid_by_l[loc_l].to(device)
                ac, _ = dicts_ref[loc_l].encode_activations_for_fp(view_gpu["h_ln2_layers"][loc_l][:, n0:n1], v_idx)
                ac_list.append(ac)
            ab = torch.cat(ac_list, dim=0).float() * col_scale
            sq.add_((ab * ab).sum(dim=-1))
            del ac_list, ab
        return torch.sqrt(sq.clamp_min(1e-12))

    norm_A = _pass1_norm(view_a_gpu)
    norm_B = _pass1_norm(view_b_gpu)

    M_cand = 2 * k_pos + k_mid + k_hard + k_rand
    cand_A = torch.empty((N_tot, M_cand), dtype=torch.long, device=device)
    d_A_on_A = torch.empty((N_tot, M_cand), dtype=torch.float32, device=device)
    d_B_on_A = torch.empty((N_tot, M_cand), dtype=torch.float32, device=device)

    cand_B = torch.empty((N_tot, M_cand), dtype=torch.long, device=device)
    d_B_on_B = torch.empty((N_tot, M_cand), dtype=torch.float32, device=device)
    d_A_on_B = torch.empty((N_tot, M_cand), dtype=torch.float32, device=device)

    max_mid_r = min(N_tot - 2, 2048)
    min_mid_r = min(max_mid_r, 32)
    mid_ranks = torch.round(torch.linspace(0.0, 1.0, k_mid, device=device).pow(2.0) * float(max(0, max_mid_r - min_mid_r)) + float(min_mid_r)).long()
    mid_ranks = mid_ranks.clamp(max=max(0, N_tot - 2))

    gen_r = torch.Generator(device="cpu").manual_seed(seed + 404)
    row_blk = 1024
    strip_size = 4096
    col_chunk = 18432
    col_arange = torch.arange(N_tot, device=device)[None, :]

    def _compute_view_strip(view_gpu: dict, norm_v: torch.Tensor, s0: int, s1: int) -> torch.Tensor:
        h0 = view_gpu["h_ln2_layers"][0]
        T_p, N_imgs, S_tok = int(h0.shape[0]), int(h0.shape[1]), int(h0.shape[2])
        col_scale = 1.0 / math.sqrt(float(max(1, T_p * N_imgs * S_tok)))
        G_s = torch.zeros(s1 - s0, N_tot, device=device, dtype=torch.float32)
        for n0 in range(0, N_imgs, img_chunk):
            n1 = min(N_imgs, n0 + img_chunk)
            ac_list = []
            for loc_l in range(L_sel):
                v_idx = valid_by_l[loc_l].to(device)
                ac, _ = dicts_ref[loc_l].encode_activations_for_fp(view_gpu["h_ln2_layers"][loc_l][:, n0:n1], v_idx)
                ac_list.append(ac)
            ab = (torch.cat(ac_list, dim=0).float() * col_scale).to(torch.bfloat16)
            for c0 in range(0, N_tot, col_chunk):
                c1 = min(N_tot, c0 + col_chunk)
                G_s[:, c0:c1].add_((ab[s0:s1] @ ab[c0:c1].T).float())
            del ac_list, ab
        G_s.div_(norm_v[s0:s1, None] * norm_v[None, :]).clamp_(-1.0, 1.0).abs_()
        return G_s

    def _mine_from_d_blk(d_blk: torch.Tensor, r0: int, r1: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B_r = r1 - r0
        self_mask = col_arange == torch.arange(r0, r1, device=device)[:, None]
        l_row = flat_layer[r0:r1, None]
        same_mask = (flat_layer[None, :] == l_row) & (~self_mask)

        sd_v, sd_i = torch.topk(d_blk.masked_fill(~same_mask, 1e9), k=min(k_pos, N_tot - 1), largest=False, dim=1)
        if L_sel > 1:
            cross_mask = flat_layer[None, :] != l_row
            cd_v, cd_i = torch.topk(d_blk.masked_fill(~cross_mask, 1e9), k=k_pos, largest=False, dim=1)
        else:
            cd_v, cd_i = torch.topk(d_blk.masked_fill(~same_mask, 1e9), k=min(2 * k_pos, N_tot - 1), largest=False, dim=1)
            cd_v, cd_i = cd_v[:, -k_pos:], cd_i[:, -k_pos:]

        d_nonself = d_blk.masked_fill(self_mask, 1e9)
        s_vals, s_inds = torch.sort(d_nonself, dim=1)
        md_i, md_v = s_inds[:, mid_ranks], s_vals[:, mid_ranks]

        k_excl = min(32, max(1, N_tot - k_hard - k_rand - 2))
        excl_thr = torch.kthvalue(d_nonself, k=k_excl, dim=1, keepdim=True).values
        far_cand = (d_blk >= torch.maximum(excl_thr, torch.full_like(excl_thr, 0.80))) & (~self_mask)
        low_row = far_cand.sum(dim=1) < (k_hard + k_rand)
        if low_row.any():
            far_cand[low_row] = (d_blk[low_row] > excl_thr[low_row]) & (~self_mask[low_row])

        d_H_sq = pairwise_multihead_lorentz_dist_sq(z_all[r0:r1], z_all)
        hard_i = torch.topk(d_H_sq.masked_fill(~far_cand, 1e9), k=k_hard, largest=False, dim=1).indices
        hard_v = torch.gather(d_blk, 1, hard_i)
        rand_n = torch.rand((B_r, N_tot), generator=gen_r, dtype=torch.float32).to(device)
        rand_i = torch.topk(rand_n.masked_fill(~far_cand, -1.0), k=k_rand, largest=True, dim=1).indices
        rand_v = torch.gather(d_blk, 1, rand_i)

        c_idx = torch.cat([sd_i, cd_i, md_i, hard_i, rand_i], dim=1)
        c_dv = torch.cat([sd_v, cd_v, md_v, hard_v, rand_v], dim=1)
        return c_idx, c_dv

    for s0 in range(0, N_tot, strip_size):
        s1 = min(N_tot, s0 + strip_size)
        GA = _compute_view_strip(view_a_gpu, norm_A, s0, s1)
        GB = _compute_view_strip(view_b_gpu, norm_B, s0, s1)
        for r0 in range(s0, s1, row_blk):
            r1 = min(s1, r0 + row_blk)
            dot_d = (D_all[r0:r1] @ D_all.T).clamp(-1.0, 1.0).abs_()
            dot_e = (E_all[r0:r1] @ E_all.T).clamp(-1.0, 1.0).abs_()
            rw_sim = 0.5 * dot_d + 0.5 * dot_e

            d_blk_A = (2.0 / math.pi) * torch.acos((GA[r0 - s0 : r1 - s0] * rw_sim).clamp(0.0, 1.0 - 1e-7))
            d_blk_B = (2.0 / math.pi) * torch.acos((GB[r0 - s0 : r1 - s0] * rw_sim).clamp(0.0, 1.0 - 1e-7))
            self_m = col_arange == torch.arange(r0, r1, device=device)[:, None]
            d_blk_A.masked_fill_(self_m, 0.0)
            d_blk_B.masked_fill_(self_m, 0.0)

            ci_A, dv_AA = _mine_from_d_blk(d_blk_A, r0, r1)
            ci_B, dv_BB = _mine_from_d_blk(d_blk_B, r0, r1)
            cand_A[r0:r1], d_A_on_A[r0:r1] = ci_A, dv_AA
            d_B_on_A[r0:r1] = torch.gather(d_blk_B, 1, ci_A)
            cand_B[r0:r1], d_B_on_B[r0:r1] = ci_B, dv_BB
            d_A_on_B[r0:r1] = torch.gather(d_blk_A, 1, ci_B)
            del dot_d, dot_e, rw_sim, d_blk_A, d_blk_B

        del GA, GB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del norm_A, norm_B, D_all, E_all, z_all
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
        f"[DualViewIndex N={N_tot}] built in {time.time()-t0:.2f}s | "
        f"med d_func(A/B_on_A): pos={float(d_A_on_A[:, :k_pos].median()):.3f}/{float(d_B_on_A[:, :k_pos].median()):.3f}, "
        f"far={float(d_A_on_A[:, -k_rand:].median()):.3f}",
        flush=True,
    )
    return {
        "N_tot": N_tot,
        "L_sel": L_sel,
        "k_pos": k_pos,
        "flat_layer": flat_layer,
        "flat_atom": flat_atom,
        "layer_offsets": layer_offsets,
        "layer_counts": layer_counts,
        "cand_A": cand_A,
        "d_A_on_A": d_A_on_A,
        "d_B_on_A": d_B_on_A,
        "cand_B": cand_B,
        "d_B_on_B": d_B_on_B,
        "d_A_on_B": d_A_on_B,
    }


@torch.no_grad()
def evaluate_regional_heldout(
    net: RegionalHyperbolicRWNetwork,
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    use_regions: bool,
    eval_bs: int = 32,
) -> dict:
    """Evaluate exact held-out FVU_{t,l}^{val}, region statistics (C_active, A_null, g_reg, q_c), and Level-3 usage."""
    T = len(TASKS_3)
    L_sel = len(net.dicts)
    val_idx = probe["val_idx"]
    hb4_all = probe["hb4"]

    num_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    den_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_raw_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    l0_eff_tl = torch.zeros(T, L_sel, device=device, dtype=torch.float64)
    g_sum_c = torch.zeros(net.C_pool, device=device, dtype=torch.float64)
    tok_cnt = 0

    mu = net.regions.get_centers() if use_regions else None
    A_pairs = []
    null_means = []
    q_c_acc = torch.zeros(net.C_pool, device=device, dtype=torch.float64)
    for loc_l in range(L_sel):
        if use_regions:
            _, A_l, An_l = net.route_layer(loc_l, mu=mu)
            A_pairs.append((A_l, An_l))
            null_means.append(float(An_l.mean().item()))
            q_c_acc += (A_l > 1e-4).double().sum(dim=0)
        else:
            A_pairs.append(None)

    for s0 in range(0, int(val_idx.numel()), eval_bs):
        s1 = min(int(val_idx.numel()), s0 + eval_bs)
        hb4_b = hb4_all[:, val_idx[s0:s1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=False)
        n_tok = int(hb4_b.shape[1]) * 197
        tok_cnt += n_tok
        for loc_l, glob_l in enumerate(net.layer_indices):
            h_l = traj["h_ln2"][glob_l].reshape(T, n_tok, 768)
            dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768)
            out = net.forward_layer_regional(loc_l, h_l, use_regions=use_regions, mu=mu, A_pair=A_pairs[loc_l])
            err = dF_l.float() - out["dF_hat"].float()
            num_tl[:, loc_l] += (err * err).sum(dim=(1, 2)).double()
            den_tl[:, loc_l] += (dF_l.float() * dF_l.float()).sum(dim=(1, 2)).double()
            l0_raw_tl[:, loc_l] += out["l0_raw"].sum(dim=-1).sum(dim=1).double()
            l0_eff_tl[:, loc_l] += out["l0_eff"].sum(dim=-1).sum(dim=1).double()
            if use_regions:
                g_sum_c += out["g_hard"].sum(dim=(0, 1)).double()
        del hb4_b, traj

    fvu_tl = (num_tl / den_tl.clamp_min(1e-12)).cpu()
    per_layer = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        per_layer.append({
            "block": f"B{wrapper.block_indices[glob_l]+1}",
            "fvu_by_task": {TASKS_3[t]: round(float(fvu_tl[t, loc_l].item()), 6) for t in range(T)},
            "max_fvu": round(float(fvu_tl[:, loc_l].max().item()), 6),
        })

    if use_regions:
        mean_g_c = g_sum_c / float(max(1, tok_cnt * T * L_sel))
        act_mask = (q_c_acc >= 1.0) & (mean_g_c > 1e-4)
        c_active = int(act_mask.sum().item())
        mean_q_c = float((q_c_acc[act_mask] / float(L_sel)).mean().item()) if c_active > 0 else 0.0
        g_frac = float(mean_g_c[act_mask].mean().item()) if c_active > 0 else 0.0
        null_m = sum(null_means) / float(len(null_means))
    else:
        c_active, mean_q_c, g_frac, null_m = 0, 0.0, 0.0, 0.0

    c_stack = torch.stack([dl.c.detach().abs() > 1e-2 for dl in net.dicts], dim=0)  # [L, T, K]
    t_cnt = c_stack.sum(dim=1)  # [L, K]
    used = (t_cnt >= 1).sum().item()
    shared = (t_cnt >= 2).sum().item()

    return {
        "max_fvu_all": float(fvu_tl.max().item()),
        "mean_fvu_all": float(fvu_tl.mean().item()),
        "mean_l0_raw_all": float((l0_raw_tl / float(max(1, tok_cnt))).mean().item()),
        "mean_l0_eff_all": float((l0_eff_tl / float(max(1, tok_cnt))).mean().item()),
        "shared_ratio": round(shared / max(1, used), 4),
        "C_active": c_active,
        "mean_q_c_per_layer": round(mean_q_c, 2),
        "g_reg_active_frac": round(g_frac, 4),
        "A_null_mean": round(null_m, 4),
        "per_layer": per_layer,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--layers", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--init_k", type=int, default=9216)
    parser.add_argument("--c_pool", type=int, default=256)
    parser.add_argument("--total_steps", type=int, default=1000)
    parser.add_argument("--b_micro", type=int, default=18)
    parser.add_argument("--b_flow", type=int, default=4)
    parser.add_argument("--flow_trans_per_step", type=int, default=4)
    parser.add_argument("--lambda_c_l1", type=float, default=5e-4)
    parser.add_argument("--lambda_group", type=float, default=5e-4)
    parser.add_argument("--lambda_g_sparse", type=float, default=0.01)
    parser.add_argument("--lambda_null_reg", type=float, default=0.05)
    parser.add_argument("--lambda_fp", type=float, default=0.25)
    parser.add_argument("--lambda_reg_cons", type=float, default=0.08)
    parser.add_argument("--lambda_flow", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v70/results_8layer_regional")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disable_tf32()

    layer_indices = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    L_sel = len(layer_indices)
    T = len(TASKS_3)

    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    experts = load_phase0_experts(device=device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device=device)
    base_mlp = wrapper.get_base_mlp_params(device=device)
    blk_params = extract_frozen_block_linear_params(wrapper)
    dc_means, h_means, h_rms, delta_e = _compute_empirical_stats_and_delta_energy(
        wrapper, base_mlp, probe, experts, layer_indices, device
    )

    splits = build_disjoint_fp_splits(
        wrapper, probe, experts, device=device, n_per_task=64, batch_imgs=24, seed=args.seed, layer_indices=layer_indices
    )
    view_a_gpu, view_b_gpu = _split_train_fp_two_views(splits["train_fp"], device=device)
    train_idx, dom = probe["train_idx"], probe["dom"]
    train_by_task = [train_idx[dom[train_idx] == t] for t in range(T)]

    net = RegionalHyperbolicRWNetwork(layer_indices=layer_indices, K=args.init_k, C_pool=args.c_pool, n_tasks=T).to(device)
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
    init_dicts_snap = [copy.deepcopy(dl).eval() for dl in net.dicts]
    dicts_anchor = copy.deepcopy(net.dicts).eval()
    for p in dicts_anchor.parameters():
        p.requires_grad_(False)

    # Calibrate Level-1 L0 lambda cleanly at Step 0
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 101)
    n_micro_per_t = max(1, args.b_micro // T)
    n_flow_per_t = max(1, args.b_flow // T)

    hb4_0 = probe["hb4"][:, _sample_balanced_idx(train_by_task, n_micro_per_t, gen)].to(device)
    traj0 = run_expert_trajectories(wrapper, hb4_0, experts, return_counterfactual=False)
    n_tok0 = int(hb4_0.shape[1]) * 197
    l_rec0, l0_eff0 = 0.0, 0.0
    net.zero_grad(set_to_none=True)
    for loc_l, glob_l in enumerate(layer_indices):
        out0 = net.dicts[loc_l](traj0["h_ln2"][glob_l].reshape(T, n_tok0, 768))
        dF0 = traj0["dF_native"][glob_l].reshape(T, n_tok0, 768).float()
        err0 = dF0 - out0["dF_hat"].float()
        lr0 = ((err0 * err0).sum(dim=(1, 2)) / (dF0 * dF0).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
        (lr0 / float(L_sel)).backward()
        l_rec0 += float(lr0.item()) / float(L_sel)
    gn_rec0 = math.sqrt(sum(float(dl.e_raw.grad.pow(2).sum() + dl.d_raw.grad.pow(2).sum()) for dl in net.dicts if dl.e_raw.grad is not None))
    net.zero_grad(set_to_none=True)
    for loc_l, glob_l in enumerate(layer_indices):
        out0 = net.dicts[loc_l](traj0["h_ln2"][glob_l].reshape(T, n_tok0, 768))
        le0 = out0["l0_eff"].sum(dim=-1).mean()
        (le0 / float(L_sel)).backward()
        l0_eff0 += float(le0.item()) / float(L_sel)
    gn_th0 = math.sqrt(sum(float(dl.theta.grad.pow(2).sum()) for dl in net.dicts if dl.theta.grad is not None))
    lam_l0 = 0.2 * gn_rec0 / max(gn_th0, 1e-8)
    net.zero_grad(set_to_none=True)
    del hb4_0, traj0
    print(f"[Step-0 Calib] l_rec={l_rec0:.5f} L0_eff={l0_eff0:.1f} lam_l0={lam_l0:.3e}", flush=True)

    # Optimizers: decoupled AdamW for RW vec/c, AdamW for proj + regions + flow
    lr_ed, lr_gb, lr_c, lr_beta, lr_th = 1e-4, 1.5e-4, 1.5e-2, 1e-3, 2e-2
    opt_rw_vec = torch.optim.AdamW([
        {"params": [p for dl in net.dicts for p in (dl.e_raw, dl.d_raw)], "lr": lr_ed, "weight_decay": 0.0},
        {"params": [p for dl in net.dicts for p in (dl.log_g, dl.b_enc)], "lr": lr_gb, "weight_decay": 0.0},
    ], betas=(0.9, 0.99))
    opt_rw_c = torch.optim.SGD([
        {"params": [dl.c for dl in net.dicts], "lr": lr_c, "momentum": 0.0},
        {"params": [dl.beta_dec for dl in net.dicts], "lr": lr_beta, "momentum": 0.0},
        {"params": [dl.theta for dl in net.dicts], "lr": lr_th, "momentum": 0.0},
    ])
    reg_params = list(net.regions.parameters())
    flow_params = list(net.flow.parameters())
    reg_flow_params = reg_params + flow_params
    opt_geom = torch.optim.AdamW([
        {"params": list(net.proj.parameters()), "lr": 5e-4, "weight_decay": 1e-4},
        {"params": reg_params, "lr": 2e-3, "weight_decay": 0.0},
        {"params": flow_params, "lr": 2e-3, "weight_decay": 0.0},
    ], betas=(0.9, 0.99))

    total_steps = 60 if args.smoke else int(args.total_steps)
    org_start = 4 if args.smoke else max(2, int(0.08 * total_steps))
    p1_end = 24 if args.smoke else max(org_start + 40, int(0.20 * total_steps))
    p2_end = 42 if args.smoke else int(0.45 * total_steps)
    anchor_freeze_step = 48 if args.smoke else int(0.70 * total_steps)

    rec_weights = [1.0 for _ in range(L_sel)]
    valid_by_l = None
    dv_idx = None
    kappa_val = 1.0
    monitor_history: List[dict] = []

    print(f"[Mode] MHRON 7.0 Regional | layers={['B'+str(DEFAULT_BLOCKS[x]+1) for x in layer_indices]} K={args.init_k} C_pool={args.c_pool} steps={total_steps}", flush=True)

    t_train = time.time()
    for step in range(1, total_steps + 1):
        net.train()
        opt_rw_vec.param_groups[0]["lr"] = _cosine_warmup_lr(step, total_steps, lr_ed, lr_ed * 0.1, 30)
        opt_rw_vec.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, lr_gb, lr_gb * 0.1, 30)
        cur_lr_c = _cosine_warmup_lr(step, total_steps, lr_c, lr_c * 0.1, 30)
        opt_rw_c.param_groups[0]["lr"] = cur_lr_c
        opt_rw_c.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, lr_beta, lr_beta * 0.1, 30)
        opt_rw_c.param_groups[2]["lr"] = _cosine_warmup_lr(step, total_steps, lr_th, lr_th * 0.1, 30)
        in_fp = step > org_start
        use_reg = step > p1_end
        do_flow = use_reg and (L_sel > 1) and any(net.is_adjacent_transition(l) for l in range(L_sel - 1))

        opt_geom.param_groups[0]["lr"] = (
            _cosine_warmup_lr(step, total_steps, 1e-4, 2e-5, 30)
            if use_reg
            else _cosine_warmup_lr(step, total_steps, 5e-4, 5e-5, 30)
        )
        opt_geom.param_groups[1]["lr"] = _cosine_warmup_lr(step, total_steps, 2e-3, 2e-4, 30)
        opt_geom.param_groups[2]["lr"] = _cosine_warmup_lr(step, total_steps, 2e-3, 2e-4, 30)

        if step == org_start + 1:
            valid_by_l = _collect_valid_active_atoms(dicts_anchor, view_a_gpu, device, img_chunk=48)
            kappa_val = _calibrate_kappa_once(net, dicts_anchor, valid_by_l, view_a_gpu, device, seed=args.seed)
            dv_idx = _build_dual_view_neighbor_index(net, dicts_anchor, valid_by_l, view_a_gpu, view_b_gpu, device, seed=args.seed + step)
            print(f"[DualView FP Init step={step}] kappa_G={kappa_val:.4f}", flush=True)
        elif step == p1_end + 1:
            valid_by_l = _collect_valid_active_atoms(dicts_anchor, view_a_gpu, device, img_chunk=48)
            dv_idx = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            dv_idx = _build_dual_view_neighbor_index(net, dicts_anchor, valid_by_l, view_a_gpu, view_b_gpu, device, seed=args.seed + step)
            with torch.no_grad():
                net.eval()
                z_list = [net.encode_features(l, atom_idx=valid_by_l[l].to(device))[0] for l in range(L_sel)]
                s_stats = net.regions.seed_regions_from_z_(
                    z_list, layer_indices, kappa_G=float(net.proj.kappa_G.item()), seed=args.seed
                )
                f_stats = net.flow.calibrate_tau_and_birth_(net.regions.mu_tan, layer_indices)
                for p in reg_flow_params:
                    opt_geom.state.pop(p, None)
                net.train()
            print(f"[Region Seed & Flow Calib step={step}] {s_stats} | flow={f_stats}", flush=True)
        elif (not args.smoke) and step in (p2_end + 1, anchor_freeze_step + 1) and in_fp:
            valid_by_l = _collect_valid_active_atoms(dicts_anchor, view_a_gpu, device, img_chunk=48)
            dv_idx = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            dv_idx = _build_dual_view_neighbor_index(net, dicts_anchor, valid_by_l, view_a_gpu, view_b_gpu, device, seed=args.seed + step)

        opt_rw_vec.zero_grad(set_to_none=True)
        opt_rw_c.zero_grad(set_to_none=True)
        opt_geom.zero_grad(set_to_none=True)

        ramp_sp = min(1.0, float(step) / float(max(1, p1_end)))
        ramp_fp = min(1.0, float(max(0, step - org_start)) / float(max(1, p1_end - org_start)))
        ramp_flow = min(1.0, float(max(0, step - p1_end)) / float(max(1, p2_end - p1_end)))

        # Batch forward: (1) L_RW-rec + (2) L_sparse
        n_b_t = n_flow_per_t if do_flow else n_micro_per_t
        b_idx = _sample_balanced_idx(train_by_task, n_b_t, gen)
        hb4_b = probe["hb4"][:, b_idx].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=do_flow, return_attn=do_flow)
        n_tok = int(b_idx.numel()) * 197

        fvu_b, l0e_b, sp_reg_b, null_reg_b = 0.0, 0.0, 0.0, 0.0
        a_layers_det: List[Optional[torch.Tensor]] = [None for _ in range(L_sel)]

        # Precompute region centers + feature routing once for this step
        z_live_list: List[torch.Tensor] = []
        if use_reg:
            mu_live = net.regions.get_centers()
            A_list, Anull_list = [], []
            for loc_l in range(L_sel):
                z_l, A_l, An_l = net.route_layer(loc_l, mu=mu_live)
                z_live_list.append(z_l.detach())
                A_list.append(A_l)
                Anull_list.append(An_l)
        else:
            mu_live = None
            A_list, Anull_list = [None] * L_sel, [None] * L_sel

        for loc_l, glob_l in enumerate(layer_indices):
            out = net.forward_layer_regional(
                loc_l, traj["h_ln2"][glob_l].reshape(T, n_tok, 768),
                use_regions=use_reg, mu=mu_live,
                A_pair=(A_list[loc_l], Anull_list[loc_l]) if use_reg else None,
            )
            a_layers_det[loc_l] = out["a"].detach()
            dF_l = traj["dF_native"][glob_l].reshape(T, n_tok, 768).float()
            err = dF_l - out["dF_hat"].float()
            l_rec = ((err * err).sum(dim=(1, 2)) / (dF_l * dF_l).sum(dim=(1, 2)).clamp_min(1e-8)).mean()
            l_l0 = out["l0_eff"].sum(dim=-1).mean()
            loss_rw = rec_weights[loc_l] * l_rec + ramp_sp * (lam_l0 * l_l0)
            if use_reg:
                w_c = A_list[loc_l].detach().sum(dim=0)
                w_c = w_c / w_c.sum().clamp_min(1.0)
                l_gsp = (out["g_reg"].mean(dim=(0, 1)) * w_c).sum()
                l_nr = Anull_list[loc_l].mean()
                loss_rw = loss_rw + ramp_flow * args.lambda_g_sparse * l_gsp + ramp_sp * args.lambda_null_reg * l_nr
                sp_reg_b += float((out["g_hard"].mean(dim=(0, 1)) * w_c).sum().item()) / float(L_sel)
                null_reg_b += float(l_nr.item()) / float(L_sel)
            # Keep mu_live / A_list alive until L_flow and L_fp finish, or accumulate gradients cleanly
            (loss_rw / float(L_sel)).backward(retain_graph=(use_reg and loc_l < L_sel - 1))
            fvu_b += float(l_rec.item()) / float(L_sel)
            l0e_b += float(l_l0.item()) / float(L_sel)

        # Zero any stray leak into dicts_anchor; c/beta only get L_RW-rec + L_sparse!
        snap_before_geom = _snap_vec_and_proj_grads(net.dicts, net.proj)

        # (3) L_fingerprint_2view (bidirectional View A <-> View B cross-view KL + ranking + region consistency)
        fp_b = 0.0
        if in_fp and dv_idx is not None:
            B_q = 128
            q_per_l = B_q // L_sel
            q_parts = []
            for loc_l in range(L_sel):
                cnt_l = int(dv_idx["layer_counts"][loc_l].item())
                off_l = int(dv_idx["layer_offsets"][loc_l].item())
                n_ql = q_per_l + (1 if loc_l < (B_q - q_per_l * L_sel) else 0)
                q_parts.append(off_l + torch.randint(0, cnt_l, (n_ql,), generator=gen).to(device))
            q_flat = torch.cat(q_parts, dim=0)

            c_A = dv_idx["cand_A"][q_flat]
            d_AA = dv_idx["d_A_on_A"][q_flat]
            d_BA = dv_idx["d_B_on_A"][q_flat]
            c_B = dv_idx["cand_B"][q_flat]
            d_BB = dv_idx["d_B_on_B"][q_flat]
            d_AB = dv_idx["d_A_on_B"][q_flat]

            all_u = torch.unique(torch.cat([q_flat, c_A.reshape(-1), c_B.reshape(-1)], dim=0), sorted=True)
            qp = torch.searchsorted(all_u, q_flat)
            cpA = torch.searchsorted(all_u, c_A)
            cpB = torch.searchsorted(all_u, c_B)

            ul = dv_idx["flat_layer"][all_u]
            ua = dv_idx["flat_atom"][all_u]
            z_u = torch.empty((int(all_u.numel()), net.n_heads, net.head_dim), device=device, dtype=torch.float32)
            for loc_l in range(L_sel):
                ml = ul == loc_l
                if ml.any():
                    z_u[ml] = net.encode_features(loc_l, atom_idx=ua[ml])[0]

            tau_fp = 0.20
            kdA = net.proj.kappa_G * batched_multihead_lorentz_dist(z_u[qp], z_u[cpA])
            kdB = net.proj.kappa_G * batched_multihead_lorentz_dist(z_u[qp], z_u[cpB])

            # Bidirectional Cross-View KL: View-B func targets on View-A candidates & View-A targets on View-B cands
            p_B_tgt = torch.softmax(-(d_BA ** 2) / tau_fp, dim=-1)
            p_A_tgt = torch.softmax(-(d_AB ** 2) / tau_fp, dim=-1)
            lp_HA = F.log_softmax(-(kdA ** 2) / tau_fp, dim=-1)
            lp_HB = F.log_softmax(-(kdB ** 2) / tau_fp, dim=-1)
            l_kl = 0.5 * (
                (p_B_tgt * (p_B_tgt.clamp_min(1e-8).log() - lp_HA)).sum(dim=-1).mean()
                + (p_A_tgt * (p_A_tgt.clamp_min(1e-8).log() - lp_HB)).sum(dim=-1).mean()
            )
            # Mild cross-view margin ranking between top positive (col 0) and far negatives (cols -8:)
            l_rk = F.softplus(10.0 * (0.15 + kdA[:, 0:2].mean(dim=1, keepdim=True) - kdA[:, -8:])).mean() / 10.0
            l_fp_tot = l_kl + 0.5 * l_rk

            # Region-level cross-view functional consistency + pure Fréchet cohesion + separation barrier
            if use_reg:
                mu_co = net.regions.get_centers()
                kg_val = float(net.proj.kappa_G.item())
                q_reg = net.regions.route_features(z_u[qp], 0, kappa_G=kg_val, mu=mu_co)[0]
                p_reg = net.regions.route_features(z_u[cpA[:, 0]], 0, kappa_G=kg_val, mu=mu_co)[0]
                # Pure Fréchet barycenter pull on mu_co ONLY (detaches both z_u and q_reg!)
                d_qp_mu = kg_val * torch.sqrt(pairwise_multihead_lorentz_dist_sq(z_u[qp].detach(), mu_co).clamp_min(0.0) + 1e-6)
                l_cohesion = (q_reg.detach() * (d_qp_mu * d_qp_mu)).sum() / q_reg.detach().sum().clamp_min(1.0)
                # Soft scale-invariant inter-center separation barrier (zero when centers >= 0.60 * median distance apart)
                d_cc = torch.sqrt(pairwise_multihead_lorentz_dist_sq(mu_co, mu_co).clamp_min(0.0) + 1e-6)
                eye_c = torch.eye(mu_co.shape[0], device=device, dtype=torch.bool)
                d_cc_med = d_cc.masked_fill(eye_c, 0.0).median().detach().clamp_min(1e-4)
                l_sep = F.relu(0.60 - d_cc / d_cc_med).masked_fill(eye_c, 0.0).pow(2).sum() / max(1.0, float(mu_co.shape[0] * 4))
                l_fp_tot = l_fp_tot + 0.25 * l_cohesion + 0.50 * l_sep
                w_pair = ((d_AA[:, 0] < 0.85) & (d_BA[:, 0] < 0.85)).float()
                if w_pair.any():
                    js_cons = ((1.0 - (torch.sqrt(q_reg.clamp_min(1e-8) * p_reg.clamp_min(1e-8))).sum(dim=-1)) * w_pair).sum() / w_pair.sum().clamp_min(1.0)
                    l_fp_tot = l_fp_tot + args.lambda_reg_cons * js_cons

            (ramp_fp * args.lambda_fp * l_fp_tot).backward()
            fp_b = float(l_fp_tot.item())

        # (4) L_flow_region: Region-to-Region Cross-Layer Hyperbolic Attention + Factored CLIP Transport
        flow_b, reg_indeg_list, pi_birth_list = 0.0, [], []
        shuf_real_val, shuf_perm_val = None, None
        shuf_check = (step in (p1_end + 1, p2_end, total_steps)) or (do_flow and step % 200 == 0)

        if do_flow:
            bases = _precompute_transport_bases(blk_params, net)
            all_adj = [loc_l for loc_l in range(L_sel - 1) if net.is_adjacent_transition(loc_l)]
            n_fts = int(args.flow_trans_per_step)
            if n_fts <= 0 or n_fts >= len(all_adj) or shuf_check:
                active_adj = all_adj
            else:
                st = ((step - p1_end - 1) * n_fts) % len(all_adj)
                active_adj = [all_adj[(st + k) % len(all_adj)] for k in range(n_fts)]
            n_act_t = max(1, len(active_adj))

            for loc_l in active_adj:
                glob_src = layer_indices[loc_l]
                glob_dst = layer_indices[loc_l + 1]
                with torch.no_grad():
                    e_next = net.dicts[loc_l + 1].effective_read_vectors().detach()
                    s_src = (a_layers_det[loc_l].float() * net.dicts[loc_l].c[:, None, :].detach()).reshape(T * n_tok, net.K).to(torch.bfloat16)
                    out_cf = net.dicts[loc_l + 1](traj["h_cf_next"][glob_src].reshape(T, n_tok, 768))
                    a_cf, pre_cf = out_cf["a"].detach(), out_cf["u"].detach()
                    a_real_det = a_layers_det[loc_l + 1].float().detach()
                    th_next_det = net.dicts[loc_l + 1].theta.detach().view(1, 1, -1)
                    m_u = ((a_real_det.abs() > 0.0) | (a_cf.abs() > 0.0)).float()
                    dh_step = (traj["h_ln2"][glob_src + 1] - traj["h_cf_next"][glob_src]).reshape(T, n_tok, 768)
                    dpre_true = torch.matmul(dh_step / net.dicts[loc_l + 1].h_rms.clamp_min(1e-6), e_next.T).detach()
                    den_pre = ((dpre_true * m_u) ** 2).sum(dim=(1, 2)).clamp_min(1e-8)
                    da_true = (a_real_det - a_cf).detach()
                    den_act = (da_true ** 2).sum(dim=(1, 2)).clamp_min(1e-8)

                with torch.no_grad():
                    mu_f = net.regions.get_centers()
                    _, A_src, _ = net.route_layer(loc_l, mu=mu_f)
                    _, A_dst, _ = net.route_layer(loc_l + 1, mu=mu_f)
                B_l, pi_birth, _ = net.flow.compute_attention(net.regions.mu_tan, loc_l, glob_src, glob_dst)

                with torch.no_grad():
                    act_reg_dst = A_dst.sum(dim=0) > 1e-2
                    if act_reg_dst.any():
                        reg_indeg_list.append(float((B_l[act_reg_dst] > 1e-3).sum(dim=1).float().mean().item()))
                        pi_birth_list.append(float(pi_birth[act_reg_dst].mean().item()))

                b_cur = int(b_idx.numel())
                s_ln1 = s_src.float().view(T * b_cur, 197, net.K) / traj["std_ln1"][glob_src].reshape(T * b_cur, 197, 1)
                inv2 = (traj["std_ln2"][glob_src].reshape(T * n_tok, 1) * net.dicts[loc_l + 1].h_rms.clamp_min(1e-6)).reciprocal()
                aw_3d = traj["attn_w"][glob_src].reshape(T * b_cur, 12, 197, 197)

                M_eff = torch.matmul(A_dst.detach(), B_l)
                dpre_hat = FactoredRegionalTransportFn.apply(
                    M_eff, A_src.detach(), s_src, s_ln1, aw_3d, inv2,
                    bases[loc_l]["e_hat_dst"], bases[loc_l]["d_src"], bases[loc_l]["d_attn_h"],
                ).view(T, n_tok, -1)
                l_pre = (((dpre_true - dpre_hat) * m_u) ** 2).sum(dim=(1, 2)).div(den_pre).mean()
                u_hat = pre_cf + dpre_hat
                a_hat = JumpGELUFn.apply(u_hat, th_next_det, net.dicts[loc_l + 1].eps_j)
                l_act = (((da_true - (a_hat - a_cf)) ** 2).sum(dim=(1, 2)).div(den_act)).mean()
                l_fl = 0.5 * l_pre + 0.5 * l_act

                if shuf_check:
                    with torch.no_grad():
                        act_src_idx = torch.nonzero(A_src.sum(dim=0) > 1e-2, as_tuple=False).squeeze(-1)
                        perm_c = torch.arange(B_l.shape[1], device=device)
                        if act_src_idx.numel() > 1:
                            perm_c[act_src_idx] = act_src_idx[torch.randperm(int(act_src_idx.numel()), generator=gen).to(device)]
                        dpre_sh = FactoredRegionalTransportFn.apply(
                            torch.matmul(A_dst, B_l[:, perm_c]), A_src, s_src, s_ln1, aw_3d, inv2,
                            bases[loc_l]["e_hat_dst"], bases[loc_l]["d_src"], bases[loc_l]["d_attn_h"],
                        ).view(T, n_tok, -1)
                        lp_s = (((dpre_true - dpre_sh) * m_u) ** 2).sum(dim=(1, 2)).div(den_pre).mean()
                        u_sh = pre_cf + dpre_sh
                        la_s = (((da_true - (native_gelu(u_sh) * (u_sh > th_next_det).float() - a_cf)) ** 2).sum(dim=(1, 2)).div(den_act)).mean()
                        shuf_real_val = (shuf_real_val or 0.0) + float(l_fl.item()) / float(n_act_t)
                        shuf_perm_val = (shuf_perm_val or 0.0) + float((0.5 * lp_s + 0.5 * la_s).item()) / float(n_act_t)

                (ramp_flow * args.lambda_flow * l_fl / float(n_act_t)).backward()
                flow_b += float(l_fl.item()) / float(n_act_t)
                del mu_f, A_src, A_dst, B_l, pi_birth, M_eff, s_src, s_ln1, inv2, aw_3d, dpre_hat, l_pre, u_hat, a_hat, l_act, l_fl
            del bases

        del traj, hb4_b, a_layers_det, A_list, Anull_list, mu_live

        # Verify zero c / beta_dec leak from L_fp & L_flow_region
        _, _, lk_g = _grad_diff_norms(net.dicts, net.proj, snap_before_geom)
        assert lk_g == 0.0, f"Gradient leak into c/beta_dec: {lk_g}"
        assert math.isfinite(fvu_b) and math.isfinite(fp_b) and math.isfinite(flow_b), f"NaN at step {step}"

        for dl in net.dicts:
            dl.project_orthogonal_grads_()
        nn.utils.clip_grad_norm_([p for dl in net.dicts for p in (dl.e_raw, dl.d_raw, dl.log_g, dl.b_enc)], 1.0)
        nn.utils.clip_grad_norm_([p for dl in net.dicts for p in (dl.c, dl.beta_dec, dl.theta)], 1.0)
        nn.utils.clip_grad_norm_(list(net.proj.parameters()) + reg_flow_params, 1.0)

        opt_rw_vec.step()
        opt_rw_c.step()
        opt_geom.step()
        _apply_proximal_c_(net.dicts, cur_lr_c, ramp_sp, args.lambda_c_l1, args.lambda_group)
        for dl in net.dicts:
            dl.project_unit_norms_and_clamp_()
        _project_adamw_unit_sphere_momentum_(opt_rw_vec, net.dicts)
        net.regions.project_centers_()
        if use_reg and z_live_list:
            ema_a = 0.10 if step <= p2_end else 0.03
            net.regions.ema_track_centers_(z_live_list, ema_alpha=ema_a, n_per_layer=512, allow_birth=(step <= p2_end))
        del z_live_list
        net.regions.log_tau_reg.data.clamp_(math.log(0.03), math.log(0.30))
        net.regions.rho_raw.data.clamp_(-4.0, 4.0)
        net.regions.theta_reg.data.clamp_(0.0, 0.50)
        net.flow.log_tau.data.clamp_(math.log(0.05), math.log(5.0))
        net.flow.s_birth.data.clamp_(-6.0, 4.0)

        if in_fp and step <= anchor_freeze_step:
            with torch.no_grad():
                for dl_a, dl_live in zip(dicts_anchor, net.dicts):
                    for pa, pl in zip(dl_a.parameters(), dl_live.parameters()):
                        pa.data.mul_(0.99).add_(pl.data, alpha=0.01)
                    dl_a.project_unit_norms_and_clamp_()

        log_every = 15 if args.smoke else 100
        if step % log_every == 0 or step in (1, org_start + 1, p1_end + 1, total_steps):
            ind_s = f"{sum(reg_indeg_list)/len(reg_indeg_list):.2f}" if reg_indeg_list else "n/a"
            pb_s = f"{sum(pi_birth_list)/len(pi_birth_list):.3f}" if pi_birth_list else "n/a"
            print(
                f"[Step {step:4d}/{total_steps}] fvu_b={fvu_b:.5f} L0_eff={l0e_b:.1f} L_fp={fp_b:.4f} L_flow={flow_b:.5f} "
                f"g_sp={sp_reg_b:.3f} null={null_reg_b:.3f} reg_deg={ind_s} birth={pb_s} lk={lk_g:.0e} t={time.time()-t_train:.1f}s",
                flush=True,
            )

        check_guard = (not args.smoke and step % 100 == 0 and step >= p2_end) or (args.smoke and step == total_steps) or shuf_check
        if check_guard or (step % log_every == 0 and step >= p1_end):
            val_snap = evaluate_regional_heldout(net, wrapper, probe, experts, device, use_regions=use_reg)
            if not args.smoke and step > p2_end and step % 100 == 0:
                for loc_l, row in enumerate(val_snap["per_layer"]):
                    if float(row["max_fvu"]) > 0.0095:
                        rec_weights[loc_l] = min(16.0, rec_weights[loc_l] * 1.5)
            shuf_s = ""
            if shuf_real_val is not None and shuf_perm_val is not None:
                shuf_s = f" | shuf_B: real={shuf_real_val:.5f} shuf={shuf_perm_val:.5f} deg={shuf_perm_val - shuf_real_val:+.5f}"
            mon_row = {
                "step": step,
                "max_FVU_tl": round(val_snap["max_fvu_all"], 6),
                "mean_FVU": round(val_snap["mean_fvu_all"], 6),
                "L0_eff": round(val_snap["mean_l0_eff_all"], 1),
                "shared_ratio": val_snap["shared_ratio"],
                "C_active": val_snap["C_active"],
                "mean_q_c": val_snap["mean_q_c_per_layer"],
                "g_reg_active_frac": val_snap["g_reg_active_frac"],
                "A_null_mean": val_snap["A_null_mean"],
                "reg_in_deg": round(sum(reg_indeg_list) / len(reg_indeg_list), 2) if reg_indeg_list else None,
                "pi_birth_mean": round(sum(pi_birth_list) / len(pi_birth_list), 4) if pi_birth_list else None,
                "shuf_B_deg": round(shuf_perm_val - shuf_real_val, 6) if (shuf_real_val is not None and shuf_perm_val is not None) else None,
            }
            monitor_history.append(mon_row)
            print(
                f"  [Monitor step={step}] max_FVU={mon_row['max_FVU_tl']:.5f} mean_FVU={mon_row['mean_FVU']:.5f} "
                f"C_act={mon_row['C_active']} q_c={mon_row['mean_q_c']} g_act={mon_row['g_reg_active_frac']:.3f} "
                f"null={mon_row['A_null_mean']:.3f}{shuf_s}",
                flush=True,
            )

    final_val = evaluate_regional_heldout(net, wrapper, probe, experts, device, use_regions=True)
    rw_move = _rw_movement_stats(net.dicts, init_dicts_snap)
    ckpt_name = "regional_rw_lorentz_smoke.pt" if args.smoke else "regional_rw_lorentz.pt"
    ckpt_path = os.path.join(args.out_dir, ckpt_name)
    torch.save({
        "version": "mhron_v70_regional_lorentz_8layer",
        "layer_indices": list(layer_indices),
        "K": int(args.init_k),
        "C_pool": int(args.c_pool),
        "dict_state_dicts": [dl.state_dict() for dl in net.dicts],
        "anchor_dict_state_dicts": [dl.state_dict() for dl in dicts_anchor],
        "proj_state_dict": net.proj.state_dict(),
        "regions_state_dict": net.regions.state_dict(),
        "flow_state_dict": net.flow.state_dict(),
        "final_val": final_val,
    }, ckpt_path)

    summary = {
        "version": "mhron_v70_regional_lorentz_8layer",
        "git_commit": get_git_commit(),
        "blocks": [f"B{DEFAULT_BLOCKS[x]+1}" for x in layer_indices],
        "args": vars(args),
        "ckpt_sha256": sha256_file(ckpt_path),
        "final_val": final_val,
        "rw_movement_from_init": rw_move,
        "monitor_history": monitor_history,
        "ckpt_path": ckpt_path,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_name = "train_regional_smoke_report.json" if args.smoke else "train_regional_report.json"
    with open(os.path.join(args.out_dir, rep_name), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved {ckpt_path} | final max_FVU={final_val['max_fvu_all']:.5f} C_active={final_val['C_active']} A_null={final_val['A_null_mean']:.3f} elapsed={summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
