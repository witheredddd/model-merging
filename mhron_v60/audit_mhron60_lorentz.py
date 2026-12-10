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

from lorentz_ops_v3 import lorentz_radius  # noqa: E402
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
    LayerSharedRWDict,
    LorentzCrossLayerFlow,
    RWSetEncoder,
    StructuredLinearTransportFn,
    compute_proj_angular_dist,
    pairwise_lorentz_dist_sq,
)
from sealoff_p2_causal import build_full_dev_hb4  # noqa: E402
from train_mhron60_lorentz import (  # noqa: E402
    _collect_valid_active_atoms,
    _precompute_transport_bases,
    evaluate_dict_heldout,
)


def _average_ranks(v: torch.Tensor) -> torch.Tensor:
    xf = v.double().view(-1)
    n = int(xf.numel())
    vs, order = torch.sort(xf, stable=True)
    ranks_sorted = torch.arange(n, dtype=torch.float64, device=xf.device)
    # Average ranks across exact tie runs (matching scipy.stats.spearmanr)
    diff = torch.ones(n, dtype=torch.bool, device=xf.device)
    if n > 1:
        diff[1:] = vs[1:] != vs[:-1]
    grp_starts = torch.where(diff)[0]
    grp_ends = torch.cat([grp_starts[1:], torch.tensor([n], device=xf.device)])
    for s, e in zip(grp_starts.tolist(), grp_ends.tolist()):
        if e - s > 1:
            ranks_sorted[s:e] = 0.5 * float(s + e - 1)
    out = torch.empty_like(ranks_sorted)
    out[order] = ranks_sorted
    return out


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    xf = x.double().view(-1) - x.double().mean()
    yf = y.double().view(-1) - y.double().mean()
    return float((xf * yf).sum() / (xf.norm() * yf.norm()).clamp_min(1e-12))


@torch.no_grad()
def _load_stage_models(ckpt_path: str, device: torch.device, load_flow: bool = False):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    Ks = ckpt["Ks"]
    T = len(TASKS_3)
    dicts = nn.ModuleList()
    for l, k_l in enumerate(Ks):
        dl = LayerSharedRWDict(K=int(k_l), n_tasks=T).to(device)
        dl.load_state_dict(ckpt["dict_state_dicts"][l])
        dl.eval()
        dicts.append(dl)
    set_enc = RWSetEncoder(d_model=768, pos_dim=64, psi_hidden=256, desc_dim=512, geom_dim=64, r_max=6.0).to(device)
    set_enc.load_state_dict(ckpt["set_enc_state_dict"])
    set_enc.eval()
    flow = None
    if load_flow and "flow_state_dict" in ckpt:
        flow = LorentzCrossLayerFlow(n_transitions=len(Ks) - 1).to(device)
        flow.load_state_dict(ckpt["flow_state_dict"])
        flow.eval()
    return dicts, set_enc, flow


@torch.no_grad()
def run_audit1_rw_and_replacement(
    dicts: nn.ModuleList,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    probe: dict,
    experts: Dict[str, torch.Tensor],
    val_preprocess,
    device: torch.device,
    bs: int = 64,
) -> dict:
    """Audit 1: Full 24-cell heldout FVU <= 0.01 + Real CLIP Dev single-layer & consecutive B5->B12 replacement."""
    val_res = evaluate_dict_heldout(dicts, wrapper, probe, experts, device)
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    v = wrapper.visual
    blocks = wrapper.block_indices
    L = len(blocks)
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]

    def _eval_mode(replace_layers: Sequence[int]) -> Dict[str, float]:
        rep_set = set(replace_layers)
        accs = {}
        for t_idx, task in enumerate(TASKS_3):
            s0, s1 = dev_pack["slices"][t_idx]
            hb4_t = dev_pack["hb4_all"][:, s0:s1]
            lbl_t = dev_pack["lbl_list"][t_idx]
            head_t = dev_pack["heads"][t_idx]
            N = int(lbl_t.numel())
            corr = 0
            for p0 in range(0, N, bs):
                p1 = min(N, p0 + bs)
                x = hb4_t[:, p0:p1].to(device, dtype=torch.bfloat16)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    for l, blk_idx in enumerate(blocks):
                        blk = v.transformer.resblocks[blk_idx]
                        mlp = blk.mlp
                        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                        h_l = blk.ln_2(x)
                        if l in rep_set:
                            y_base = blk.ls_2(mlp(h_l))
                            B_now = h_l.shape[1]
                            ht = h_l.permute(1, 0, 2).reshape(B_now * 197, 768)
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                dl = dicts[l]
                                e = F.normalize(dl.e_raw, dim=-1, eps=1e-8)
                                d = F.normalize(dl.d_raw, dim=-1, eps=1e-8)
                                u = torch.matmul(ht.float() - dl.h_mean, e.T) + dl.b_enc.unsqueeze(0)
                                a = u * (u > torch.exp(dl.log_theta)).float()
                                dF_hat = torch.matmul(a * dl.c[t_idx].unsqueeze(0), d) + dl.beta_dec[t_idx].unsqueeze(0)
                                dF_lnd = dF_hat.view(B_now, 197, 768).permute(1, 0, 2)
                                x = (x.float() + y_base.float() + dF_lnd).to(torch.bfloat16)
                        else:
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                h32 = h_l.float()
                                ut = F.linear(h32, mlp.c_fc.weight.float() + dW1[t_idx, l], mlp.c_fc.bias.float() + db1[t_idx, l])
                                yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t_idx, l], mlp.c_proj.bias.float() + db2[t_idx, l])
                                x = (x.float() + blk.ls_2(yt).float()).to(torch.bfloat16)
                    xf = x.permute(1, 0, 2)
                    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                    xf = v.ln_post(xf)
                    if v.proj is not None:
                        xf = xf @ v.proj
                lg = head_t(xf.float())
                corr += int((lg.argmax(dim=-1) == lbl_t[p0:p1]).sum().item())
            accs[task] = 100.0 * corr / float(N)
        accs["macro"] = sum(accs.values()) / float(len(TASKS_3))
        return accs

    acc_native = _eval_mode([])
    acc_consec = _eval_mode(list(range(L)))
    single_drops = []
    per_single = {}
    for l in range(L):
        a_l = _eval_mode([l])
        drop_l = a_l["macro"] - acc_native["macro"]
        single_drops.append(drop_l)
        per_single[f"B{blocks[l]+1}"] = round(drop_l, 4)

    return {
        "gate1_passed": bool(val_res["max_fvu_all"] <= 0.01),
        "max_fvu_all": round(val_res["max_fvu_all"], 6),
        "mean_fvu_all": round(val_res["mean_fvu_all"], 6),
        "mean_l0_all": round(val_res["mean_l0_all"], 2),
        "per_layer_fvu": val_res["per_layer"],
        "real_clip_dev_n_per_task": dev_pack["n_per_task"],
        "native_acc_pp": {k: round(v, 3) for k, v in acc_native.items()},
        "consecutive_b5_b12_acc_pp": {k: round(v, 3) for k, v in acc_consec.items()},
        "consecutive_delta_macro_pp": round(acc_consec["macro"] - acc_native["macro"], 4),
        "single_layer_mean_delta_macro_pp": round(sum(single_drops) / len(single_drops), 4),
        "single_layer_delta_pp": per_single,
    }


@torch.no_grad()
def _encode_probe_sample(
    dicts: nn.ModuleList,
    set_enc: RWSetEncoder,
    fp_split: dict,
    ep_ctx: torch.Tensor,
    valid_by_l: List[torch.Tensor],
    n_per_layer: int,
    device: torch.device,
    seed: int = 123,
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    L = len(dicts)
    z_l, u_l, a_l, d_l, layer_ids, atom_ids = [], [], [], [], [], []
    for l in range(L):
        v_idx = valid_by_l[l]
        n_pick = min(n_per_layer, int(v_idx.numel()))
        perm = torch.randperm(int(v_idx.numel()), generator=gen, device="cpu")[:n_pick]
        sel = v_idx[perm.to(v_idx.device)]
        h_l = fp_split["h_ln2_layers"][l]
        a_sub, d_sub = dicts[l].encode_activations_for_fp(h_l, sel)
        z_sub, u_sub = set_enc.encode_layer_atoms(h_l.reshape(-1, 768), ep_ctx, a_sub, d_sub, chunk_c=1182, use_ckpt=False)
        z_l.append(z_sub)
        u_l.append(u_sub)
        a_l.append(a_sub)
        d_l.append(d_sub)
        layer_ids.append(torch.full((n_pick,), l, dtype=torch.long, device=device))
        atom_ids.append(sel)
    return {
        "z": torch.cat(z_l, dim=0),
        "u_512": torch.cat(u_l, dim=0),
        "a": torch.cat(a_l, dim=0),
        "d": torch.cat(d_l, dim=0),
        "layer_id": torch.cat(layer_ids, dim=0),
        "atom_id": torch.cat(atom_ids, dim=0),
    }


@torch.no_grad()
def run_audit2_geometry(
    dicts: nn.ModuleList,
    set_enc: RWSetEncoder,
    fp_splits: dict,
    ep_ctx: torch.Tensor,
    device: torch.device,
    n_per_layer: int = 96,
    seed: int = 123,
) -> dict:
    """
    Audit 2: Disjoint held-out distance preservation (Spearman/Pearson/Stress vs random baseline),
    Top-10 neighbor Recall/NDCG, val_A <-> val_B stability Jaccard, D -> -D invariance,
    and Level-3 signed task usage & relative polarity summary.
    """
    val_a = fp_splits["val_a_fp"]
    val_b = fp_splits["val_b_fp"]
    valid_a = _collect_valid_active_atoms(dicts, val_a, device)
    pack_a = _encode_probe_sample(dicts, set_enc, val_a, ep_ctx, valid_a, n_per_layer, device, seed=seed)

    # Encode exact SAME atom indices on disjoint val_b_fp for cross-split stability
    z_b_list = []
    for l in range(len(dicts)):
        sel_l = pack_a["atom_id"][pack_a["layer_id"] == l]
        h_l = val_b["h_ln2_layers"][l]
        a_sub, d_sub = dicts[l].encode_activations_for_fp(h_l, sel_l)
        z_sub, _ = set_enc.encode_layer_atoms(h_l.reshape(-1, 768), ep_ctx, a_sub, d_sub, chunk_c=1182, use_ckpt=False)
        z_b_list.append(z_sub)
    z_b = torch.cat(z_b_list, dim=0)

    # Exact D -> -D parity check on unseen val_a
    z_neg_parts = []
    for l in range(len(dicts)):
        sel_l = pack_a["atom_id"][pack_a["layer_id"] == l]
        h_l = val_a["h_ln2_layers"][l]
        a_sub, d_sub = dicts[l].encode_activations_for_fp(h_l, sel_l)
        zn, _ = set_enc.encode_layer_atoms(h_l.reshape(-1, 768), ep_ctx, a_sub, -d_sub, chunk_c=1182, use_ckpt=False)
        z_neg_parts.append(zn)
    parity_diff = float((pack_a["z"] - torch.cat(z_neg_parts, dim=0)).abs().max().item())

    z_a = pack_a["z"]
    N = int(z_a.shape[0])
    d_func, rho_func, s_w = compute_proj_angular_dist(pack_a["a"], pack_a["d"])
    d_H = torch.sqrt(pairwise_lorentz_dist_sq(z_a, z_a).clamp_min(0.0) + 1e-6)
    d_H_b = torch.sqrt(pairwise_lorentz_dist_sq(z_b, z_b).clamp_min(0.0) + 1e-6)

    # Random coordinate baseline matching Lorentz scale
    gen_r = torch.Generator(device="cpu").manual_seed(seed + 1)
    perm_rand = torch.randperm(N, generator=gen_r).to(device)
    z_rand = z_a[perm_rand]
    d_H_rand = torch.sqrt(pairwise_lorentz_dist_sq(z_rand, z_rand).clamp_min(0.0) + 1e-6)

    off = ~torch.eye(N, dtype=torch.bool, device=device)
    # Pairwise distance correlations & Stress on upper-triangle pairs
    tri = torch.triu(torch.ones(N, N, dtype=torch.bool, device=device), diagonal=1)
    df_tri = d_func[tri]
    dh_tri = set_enc.kappa_G * d_H[tri]
    dr_tri = set_enc.kappa_G * d_H_rand[tri]

    sp_all = _spearman_corr(dh_tri, df_tri)
    pe_all = _pearson_corr(dh_tri, df_tri)
    stress_mse = float(((dh_tri - df_tri) ** 2).mean().item())
    sp_rand = _spearman_corr(dr_tri, df_tri)
    stress_rand = float(((dr_tri - df_tri) ** 2).mean().item())

    # Query-wise Spearman + Top-10 Recall@10, NDCG@10 & Cross-split Stability Jaccard
    d_H_masked = d_H.clone()
    d_H_masked.fill_diagonal_(1e9)
    d_H_b_masked = d_H_b.clone()
    d_H_b_masked.fill_diagonal_(1e9)
    rho_masked = rho_func.clone()
    rho_masked.fill_diagonal_(-1.0)

    q_sp_model, q_sp_rand = [], []
    rec10_all, ndcg10_all, jac10_stab = [], [], []
    rec10_cross_l, ndcg10_cross_l = [], []
    same_l_mask = pack_a["layer_id"][:, None] == pack_a["layer_id"][None, :]
    discounts = 1.0 / torch.log2(torch.arange(2, 12, device=device, dtype=torch.float32))

    nn_a_idx = torch.topk(d_H_masked, k=10, largest=False, dim=-1).indices
    nn_b_idx = torch.topk(d_H_b_masked, k=10, largest=False, dim=-1).indices
    gt10_all = torch.topk(rho_masked, k=10, largest=True, dim=-1).indices

    # Cross-layer candidate mask
    d_H_cl = d_H.masked_fill(same_l_mask, 1e9)
    rho_cl = rho_func.masked_fill(same_l_mask, -1.0)
    nn_cl_idx = torch.topk(d_H_cl, k=10, largest=False, dim=-1).indices
    gt_cl_idx = torch.topk(rho_cl, k=10, largest=True, dim=-1).indices

    for i in range(N):
        mask_i = off[i]
        q_sp_model.append(_spearman_corr(-d_H[i, mask_i], rho_func[i, mask_i]))
        q_sp_rand.append(_spearman_corr(-d_H_rand[i, mask_i], rho_func[i, mask_i]))

        gt_set = set(gt10_all[i].tolist())
        pr_list = nn_a_idx[i].tolist()
        rec10_all.append(len(gt_set.intersection(pr_list)) / 10.0)
        rel = rho_func[i, nn_a_idx[i]]
        dcg = float((rel * discounts).sum().item())
        idcg = float((rho_func[i, gt10_all[i]] * discounts).sum().clamp_min(1e-8).item())
        ndcg10_all.append(dcg / idcg)

        pb_set = set(nn_b_idx[i].tolist())
        pa_set = set(pr_list)
        jac10_stab.append(len(pa_set & pb_set) / float(len(pa_set | pb_set)))

        gt_cl_s = set(gt_cl_idx[i].tolist())
        pr_cl_l = nn_cl_idx[i].tolist()
        rec10_cross_l.append(len(gt_cl_s.intersection(pr_cl_l)) / 10.0)
        dcg_cl = float((rho_func[i, nn_cl_idx[i]] * discounts).sum().item())
        idcg_cl = float((rho_func[i, gt_cl_idx[i]] * discounts).sum().clamp_min(1e-8).item())
        ndcg10_cross_l.append(dcg_cl / idcg_cl)

    # 5,000x Bootstrap CI for query Spearman delta (model - random)
    diff_sp = torch.tensor([a - b for a, b in zip(q_sp_model, q_sp_rand)], dtype=torch.float64)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 777)
    bi = torch.randint(0, N, (5000, N), generator=gen_b)
    bmeans = diff_sp[bi].mean(dim=1)
    ci_l = float(torch.quantile(bmeans, 0.025).item())
    ci_h = float(torch.quantile(bmeans, 0.975).item())

    # Level-3 Signed Task Usage Summary across all valid active atoms (shared 3/3, 2/3, 1/3, opposite-polarity calling)
    T = len(TASKS_3)
    sh3, sh2, sp1, opp_atom, same_atom = 0, 0, 0, 0, 0
    for l, dl in enumerate(dicts):
        h_l = val_a["h_ln2_layers"][l]
        a_l, _ = dl.encode_activations_for_fp(h_l, None)
        fire = (a_l > 0).float().mean(dim=-1)
        c_abs = dl.c.detach().abs()
        c_max = c_abs.max(dim=0).values.clamp_min(1e-8)
        act_t = (fire.unsqueeze(0) > 1e-4) & (c_abs > 0.1 * c_max.unsqueeze(0))
        nt = act_t.sum(dim=0)
        sh3 += int((nt == 3).sum().item())
        sh2 += int((nt == 2).sum().item())
        sp1 += int((nt == 1).sum().item())
        c_s = dl.c.detach()
        for k_i in torch.where(nt >= 2)[0].tolist():
            ts = torch.where(act_t[:, k_i])[0].tolist()
            has_opp = any(float(c_s[a, k_i] * c_s[b, k_i]) < 0.0 for ii, a in enumerate(ts) for b in ts[ii + 1 :])
            if has_opp:
                opp_atom += 1
            else:
                same_atom += 1

    # Relative calling polarity s^{(t,t')}_{ij} inside close cross-layer Lorentz top-5 neighbors
    n_close_same_pol, n_close_opp_pol = 0, 0
    for i in range(N):
        li = int(pack_a["layer_id"][i].item())
        ki = int(pack_a["atom_id"][i].item())
        ci = dicts[li].c.detach()[:, ki]
        ti = int(ci.abs().argmax().item())
        pi_i = 1.0 if float(ci[ti].item()) >= 0.0 else -1.0
        for j in nn_cl_idx[i, :5].tolist():
            lj = int(pack_a["layer_id"][j].item())
            kj = int(pack_a["atom_id"][j].item())
            cj = dicts[lj].c.detach()[:, kj]
            tj = int(cj.abs().argmax().item())
            pi_j = 1.0 if float(cj[tj].item()) >= 0.0 else -1.0
            s_rel = float(s_w[i, j].item()) * pi_i * pi_j
            if s_rel >= 0.0:
                n_close_same_pol += 1
            else:
                n_close_opp_pol += 1

    return {
        "n_eval_atoms": N,
        "d_flip_parity_max_diff": parity_diff,
        "global_pairwise_spearman": round(sp_all, 5),
        "global_pairwise_pearson": round(pe_all, 5),
        "global_stress_mse": round(stress_mse, 5),
        "random_coord_spearman": round(sp_rand, 5),
        "random_coord_stress_mse": round(stress_rand, 5),
        "query_mean_spearman": round(float(sum(q_sp_model) / N), 5),
        "query_rand_spearman": round(float(sum(q_sp_rand) / N), 5),
        "query_spearman_diff_boot95_ci": [round(ci_l, 5), round(ci_h, 5)],
        "recall_at_10_all": round(float(sum(rec10_all) / N), 5),
        "ndcg_at_10_all": round(float(sum(ndcg10_all) / N), 5),
        "recall_at_10_cross_layer": round(float(sum(rec10_cross_l) / N), 5),
        "ndcg_at_10_cross_layer": round(float(sum(ndcg10_cross_l) / N), 5),
        "valA_valB_top10_jaccard_stability": round(float(sum(jac10_stab) / N), 5),
        "level3_signed_usage": {
            "shared_3_of_3_atoms": sh3,
            "shared_2_of_3_atoms": sh2,
            "specialized_1_of_3_atoms": sp1,
            "shared_same_sign_c_atoms": same_atom,
            "shared_opposite_polarity_c_atoms": opp_atom,
            "close_cross_layer_same_rel_polarity_pairs": n_close_same_pol,
            "close_cross_layer_opp_rel_polarity_pairs": n_close_opp_pol,
        },
        "_pack_a": pack_a,
    }


@torch.no_grad()
def run_audit3_flow_and_intervention(
    dicts: nn.ModuleList,
    set_enc: RWSetEncoder,
    flow: LorentzCrossLayerFlow,
    fp_splits: dict,
    ep_ctx: torch.Tensor,
    wrapper: FrozenCLIPMLPWrapper,
    blk_params: List[dict],
    probe: dict,
    experts: Dict[str, torch.Tensor],
    device: torch.device,
    eval_bs: int = 12,
    n_int_per_task: int = 8,
    seed: int = 42,
) -> dict:
    """
    Audit 3: Full 197-token heldout cross-layer flow prediction (FVU_pre, FVU_act vs Zero & Shuffled-A),
    persistence/splitting/merging/birth topology stats, free Lorentz radius profile,
    and real independent-image atom-level local functional intervention verification.
    """
    T = len(TASKS_3)
    L = len(dicts)
    n_trans = L - 1
    blocks = wrapper.block_indices
    bases = _precompute_transport_bases(blk_params, dicts)
    val_a = fp_splits["val_a_fp"]

    # Encode full dictionary coordinates using unseen val_A (test generalization cleanly!)
    z_layers, d_layers = [], []
    for l in range(L):
        h_l = val_a["h_ln2_layers"][l]
        h_ctx = h_l.reshape(-1, 768)
        a_l, d_l = dicts[l].encode_activations_for_fp(h_l, None)
        zs = []
        for k0 in range(0, dicts[l].K, 512):
            k1 = min(dicts[l].K, k0 + 512)
            zk, _ = set_enc.encode_layer_atoms(h_ctx, ep_ctx, a_l[k0:k1], d_l[k0:k1], chunk_c=1182, use_ckpt=False)
            zs.append(zk)
        z_layers.append(torch.cat(zs, dim=0))
        d_layers.append(d_l)

    A_layers, pi_null_layers, A_shuf = [], [], []
    gen_shuf = torch.Generator(device="cpu").manual_seed(seed + 99)
    for l in range(n_trans):
        A_l, pn_l = flow.compute_attention(z_layers[l], z_layers[l + 1], l)
        A_layers.append(A_l)
        pi_null_layers.append(pn_l)
        perm = torch.randperm(A_l.shape[1], generator=gen_shuf).to(device)
        A_shuf.append(A_l[:, perm])

    val_idx = probe["val_idx"]
    num_pre = torch.zeros(n_trans, T, device=device, dtype=torch.float64)
    num_pre_s = torch.zeros(n_trans, T, device=device, dtype=torch.float64)
    den_pre = torch.zeros(n_trans, T, device=device, dtype=torch.float64)
    num_act = torch.zeros(n_trans, T, device=device, dtype=torch.float64)
    num_act_s = torch.zeros(n_trans, T, device=device, dtype=torch.float64)
    den_act = torch.zeros(n_trans, T, device=device, dtype=torch.float64)
    mean_c_act = [torch.zeros(dicts[l].K, device=device, dtype=torch.float64) for l in range(L)]
    mean_da_step = [torch.zeros(dicts[l + 1].K, device=device, dtype=torch.float64) for l in range(n_trans)]
    tok_tot = 0
    zero_max = 0.0

    def _run_trans(A_mat, l_idx, s_src, std1, std2, aw, T_n, bc_n):
        K_s = dicts[l_idx].K
        s_ln1 = s_src.float().view(T_n * bc_n, 197, K_s) / std1.reshape(T_n * bc_n, 197, 1)
        inv2 = (std2.reshape(T_n * bc_n * 197, 1) * dicts[l_idx + 1].h_rms.clamp_min(1e-6)).reciprocal()
        aw_3d = aw.reshape(T_n * bc_n, 12, 197, 197)
        return StructuredLinearTransportFn.apply(
            A_mat, s_src, s_ln1, aw_3d, inv2,
            bases[l_idx]["e_hat_dst"], bases[l_idx]["d_src"], bases[l_idx]["d_attn_h"],
        ).view(T_n, bc_n * 197, -1)

    for s0 in range(0, int(val_idx.numel()), eval_bs):
        s1 = min(int(val_idx.numel()), s0 + eval_bs)
        bc = s1 - s0
        n_tok = bc * 197
        tok_tot += T * n_tok
        hb4_b = probe["hb4"][:, val_idx[s0:s1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        a_real_l = [dicts[l](traj["h_ln2"][l].reshape(T, n_tok, 768))["a"] for l in range(L)]
        for l in range(L):
            mean_c_act[l] += (a_real_l[l] * dicts[l].c[:, None, :]).abs().sum(dim=(0, 1)).double()

        for l in range(n_trans):
            s_src = (a_real_l[l] * dicts[l].c[:, None, :]).reshape(T * n_tok, dicts[l].K).to(torch.bfloat16)
            out_cf = dicts[l + 1](traj["h_cf_next"][l].reshape(T, n_tok, 768))
            a_cf, pre_cf = out_cf["a"], out_cf["u"]
            a_real = a_real_l[l + 1]
            m_u = ((a_real > 0.0) | (a_cf > 0.0)).float()
            e_next = F.normalize(dicts[l + 1].e_raw, dim=-1, eps=1e-8)
            dh_step = (traj["h_ln2"][l + 1] - traj["h_cf_next"][l]).reshape(T, n_tok, 768)
            dpre_true = torch.matmul(dh_step / dicts[l + 1].h_rms.clamp_min(1e-6), e_next.T)
            da_true = a_real - a_cf
            mean_da_step[l] += da_true.abs().sum(dim=(0, 1)).double()

            dpre_hat = _run_trans(A_layers[l], l, s_src, traj["std_ln1"][l], traj["std_ln2"][l], traj["attn_w"][l], T, bc)
            dpre_shuf = _run_trans(A_shuf[l], l, s_src, traj["std_ln1"][l], traj["std_ln2"][l], traj["attn_w"][l], T, bc)
            if s0 == 0 and l == 0:
                zero_max = float(_run_trans(torch.zeros_like(A_layers[l]), l, s_src, traj["std_ln1"][l], traj["std_ln2"][l], traj["attn_w"][l], T, bc).abs().max().item())

            num_pre[l] += (((dpre_true - dpre_hat) * m_u) ** 2).sum(dim=(1, 2)).double()
            num_pre_s[l] += (((dpre_true - dpre_shuf) * m_u) ** 2).sum(dim=(1, 2)).double()
            den_pre[l] += ((dpre_true * m_u) ** 2).sum(dim=(1, 2)).double()

            th_next = torch.exp(dicts[l + 1].log_theta).view(1, 1, -1)
            a_hat = (pre_cf + dpre_hat) * ((pre_cf + dpre_hat) > th_next).float()
            a_sh_next = (pre_cf + dpre_shuf) * ((pre_cf + dpre_shuf) > th_next).float()
            num_act[l] += ((da_true - (a_hat - a_cf)) ** 2).sum(dim=(1, 2)).double()
            num_act_s[l] += ((da_true - (a_sh_next - a_cf)) ** 2).sum(dim=(1, 2)).double()
            den_act[l] += (da_true ** 2).sum(dim=(1, 2)).double()

    assert zero_max == 0.0

    # Real independent-image intermediate intervention check
    dom = probe["dom"]
    int_sel = torch.cat([val_idx[dom[val_idx] == t][:n_int_per_task] for t in range(T)], dim=0)
    hb4_int = probe["hb4"][:, int_sel].to(device)
    traj_int = run_expert_trajectories(wrapper, hb4_int, experts, return_counterfactual=True, return_attn=False)
    n_tok_int = int(int_sel.numel()) * 197
    a_int_l = [dicts[l](traj_int["h_ln2"][l].reshape(T, n_tok_int, 768))["a"] for l in range(L)]

    gen_int = torch.Generator(device="cpu").manual_seed(seed + 555)
    pooled_diffs = []
    per_transition = []
    v = wrapper.visual

    for l in range(n_trans):
        A_l = A_layers[l]
        pn_l = pi_null_layers[l]
        in_deg = (A_l > 1e-4).sum(dim=1).float()
        out_deg = (A_l > 1e-4).sum(dim=0).float()

        # Strong edge persistence (|cos(D_src, D_dst)| along max incoming edge)
        top_src_i = A_l.argmax(dim=1)
        has_parent = A_l.max(dim=1).values > 1e-4
        persist_cos = (d_layers[l + 1][has_parent] * d_layers[l][top_src_i[has_parent]]).sum(dim=-1).abs()
        persist_mean = float(persist_cos.mean().item()) if persist_cos.numel() > 0 else 0.0

        score_dst = (mean_da_step[l] / float(max(tok_tot, 1))) * (1.0 - pn_l).clamp_min(0.0).double()
        top_dst = torch.topk(score_dst, k=min(24, int(score_dst.numel()))).indices.tolist()
        src_en = mean_c_act[l] / float(max(tok_tot, 1))
        act_src_pool = torch.where(src_en > 1e-4)[0]
        s_src_int = a_int_l[l] * dicts[l].c[:, None, :]
        x_post_l = traj_int["x_post"][l]
        a_real_next = a_int_l[l + 1]
        blk_next = v.transformer.resblocks[blocks[l + 1]]
        e_dst = F.normalize(dicts[l + 1].e_raw, dim=-1, eps=1e-8)
        b_dst, th_dst = dicts[l + 1].b_enc, torch.exp(dicts[l + 1].log_theta)
        d_src = d_layers[l]

        dt_list, dr_list = [], []
        for j in top_dst:
            nz_k = torch.where(A_l[j] > 1e-4)[0]
            if nz_k.numel() == 0:
                continue
            m_pick = min(8, int(nz_k.numel()))
            s_top = nz_k[torch.topk((A_l[j, nz_k].double() * src_en[nz_k]), k=m_pick).indices]
            df_top = torch.matmul(s_src_int[:, :, s_top], d_src[s_top])
            e_top = float(df_top.pow(2).mean().sqrt().item())
            if e_top < 1e-7:
                continue

            mask_non = torch.ones(dicts[l].K, dtype=torch.bool, device=device)
            mask_non[s_top] = False
            cand_r = act_src_pool[mask_non[act_src_pool]]
            if cand_r.numel() < m_pick:
                cand_r = torch.where(mask_non)[0]
            s_rand = cand_r[torch.randperm(int(cand_r.numel()), generator=gen_int)[:m_pick].to(device)]
            df_rand = torch.matmul(s_src_int[:, :, s_rand], d_src[s_rand])
            e_rand = float(df_rand.pow(2).mean().sqrt().item())
            if e_rand < 1e-8:
                continue
            df_rand = df_rand * (e_top / e_rand)

            def _abl_drop(df_delta: torch.Tensor) -> float:
                df_lnd = df_delta.view(T, int(int_sel.numel()), 197, 768).permute(0, 2, 1, 3)
                drops = []
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    for t in range(T):
                        xa = (x_post_l[t].float() - df_lnd[t]).to(torch.bfloat16)
                        xa_mid = xa + blk_next.ls_1(blk_next.attention(blk_next.ln_1(xa)))
                        ha = blk_next.ln_2(xa_mid).permute(1, 0, 2).reshape(n_tok_int, 768).float()
                        uj = torch.matmul((ha - dicts[l + 1].h_mean) / dicts[l + 1].h_rms.clamp_min(1e-6), e_dst[j]) + b_dst[j]
                        aj = uj * (uj > th_dst[j]).float()
                        drops.append((a_real_next[t, :, j] - aj).abs().mean())
                return float(torch.stack(drops).mean().item())

            dt, dr = _abl_drop(df_top), _abl_drop(df_rand)
            dt_list.append(dt)
            dr_list.append(dr)
            pooled_diffs.append(dt - dr)

        print(f"  [Audit3] transition {blocks[l]+1}->{blocks[l+1]+1} intervention done (n={len(dt_list)})", flush=True)
        mean_dt = sum(dt_list) / max(1, len(dt_list))
        mean_dr = sum(dr_list) / max(1, len(dr_list))
        per_transition.append({
            "transition": f"B{blocks[l]+1}->B{blocks[l+1]+1}",
            "fvu_pre": round(float((num_pre[l].sum() / den_pre[l].sum().clamp_min(1e-12)).item()), 6),
            "fvu_pre_shuffled": round(float((num_pre_s[l].sum() / den_pre[l].sum().clamp_min(1e-12)).item()), 6),
            "fvu_act": round(float((num_act[l].sum() / den_act[l].sum().clamp_min(1e-12)).item()), 6),
            "fvu_act_shuffled": round(float((num_act_s[l].sum() / den_act[l].sum().clamp_min(1e-12)).item()), 6),
            "persistence_strong_parent_frac": round(float(has_parent.float().mean().item()), 4),
            "persistence_abs_cos_D": round(persist_mean, 4),
            "splitting_out_deg_gt1_frac": round(float((out_deg > 1.0).float().mean().item()), 4),
            "merging_in_deg_gt1_frac": round(float((in_deg > 1.0).float().mean().item()), 4),
            "birth_pi_null_mean": round(float(pn_l.mean().item()), 4),
            "birth_pi_null_gt05_frac": round(float((pn_l > 0.5).float().mean().item()), 4),
            "atom_intervention_n": len(dt_list),
            "atom_drop_top": round(mean_dt, 6),
            "atom_drop_rand_matched": round(mean_dr, 6),
            "atom_top_over_rand_ratio": round(mean_dt / max(mean_dr, 1e-8), 3),
            "atom_top_gt_rand_frac": round(sum(1 for a, b in zip(dt_list, dr_list) if a > b) / float(max(1, len(dt_list))), 4),
        })

    diff_t = torch.tensor(pooled_diffs, dtype=torch.float64)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 888)
    n_p = int(diff_t.numel())
    if n_p > 0:
        bi = torch.randint(0, n_p, (5000, n_p), generator=gen_b)
        bmeans = diff_t[bi].mean(dim=1)
        ci_l = float(torch.quantile(bmeans, 0.025).item())
        ci_h = float(torch.quantile(bmeans, 0.975).item())
        p_le0 = float((bmeans <= 0.0).double().mean().item())
        mean_diff = float(diff_t.mean().item())
    else:
        ci_l, ci_h, p_le0, mean_diff = 0.0, 0.0, 1.0, 0.0

    radius_profile = []
    for l in range(L):
        rl = lorentz_radius(z_layers[l])
        radius_profile.append({
            "block": f"B{blocks[l]+1}",
            "K": dicts[l].K,
            "r_min": round(float(rl.min().item()), 4),
            "r_median": round(float(rl.median().item()), 4),
            "r_p90": round(float(torch.quantile(rl, 0.90).item()), 4),
            "r_max": round(float(rl.max().item()), 4),
        })

    return {
        "zero_A_anti_bypass_max": zero_max,
        "overall_fvu_pre": round(float((num_pre.sum() / den_pre.sum().clamp_min(1e-12)).item()), 6),
        "overall_fvu_pre_shuffled": round(float((num_pre_s.sum() / den_pre.sum().clamp_min(1e-12)).item()), 6),
        "overall_fvu_act": round(float((num_act.sum() / den_act.sum().clamp_min(1e-12)).item()), 6),
        "overall_fvu_act_shuffled": round(float((num_act_s.sum() / den_act.sum().clamp_min(1e-12)).item()), 6),
        "atom_level_intervention_summary": {
            "n_pooled_atoms": n_p,
            "mean_diff_top_minus_rand": round(mean_diff, 6),
            "boot5000_ci95_low": round(ci_l, 6),
            "boot5000_ci95_high": round(ci_h, 6),
            "p_one_sided_le_0": round(p_le0, 6),
            "causal_label": "intervention_verified_causal_contribution" if ci_l > 0.0 else "cross_layer_functional_association_only",
        },
        "per_transition": per_transition,
        "radius_profile": radius_profile,
    }


@torch.no_grad()
def run_audit4_cross_recon_and_signed(
    dicts: nn.ModuleList,
    pack_a: dict,
    device: torch.device,
    seed: int = 42,
) -> dict:
    """
    Audit 4 (Independent Evaluation Only, NOT in training loss):
      Reconstruct held-out activation response A_i from ridge linear combinations of
      top-10 geometric neighbors from OTHER layers/dominant-tasks vs 10 random active atoms.
    """
    z_a = pack_a["z"]
    a_mat = pack_a["a"].float()  # [N, M]
    l_id = pack_a["layer_id"]
    k_id = pack_a["atom_id"]
    N = int(z_a.shape[0])

    # Dominant task per atom (purely for reporting cross-task neighbor reconstruction)
    dom_t = torch.zeros(N, dtype=torch.long, device=device)
    for i in range(N):
        li, ki = int(l_id[i].item()), int(k_id[i].item())
        dom_t[i] = int(dicts[li].c[:, ki].abs().argmax().item())

    d_H = pairwise_lorentz_dist_sq(z_a, z_a)
    diff_t_mask = (dom_t[:, None] == dom_t[None, :])
    d_H_other_t = d_H.masked_fill(diff_t_mask, 1e9)
    nn_other_t = torch.topk(d_H_other_t, k=10, largest=False, dim=-1).indices

    gen = torch.Generator(device="cpu").manual_seed(seed + 314)
    r2_nn, r2_rand = [], []
    reg = 1e-2 * torch.eye(10, device=device)
    for i in range(N):
        y = a_mat[i]
        y_en = float((y * y).sum().clamp_min(1e-8).item())

        X_nn = a_mat[nn_other_t[i]].T  # [M, 10]
        w_nn = torch.linalg.solve(X_nn.T @ X_nn + reg, X_nn.T @ y)
        res_nn = float(((y - X_nn @ w_nn) ** 2).sum().item())
        r2_nn.append(1.0 - res_nn / y_en)

        cand_ot = torch.where(dom_t != dom_t[i])[0]
        r_idx = cand_ot[torch.randperm(int(cand_ot.numel()), generator=gen)[:10].to(device)]
        X_r = a_mat[r_idx].T
        w_r = torch.linalg.solve(X_r.T @ X_r + reg, X_r.T @ y)
        res_r = float(((y - X_r @ w_r) ** 2).sum().item())
        r2_rand.append(1.0 - res_r / y_en)

    diff = torch.tensor([a - b for a, b in zip(r2_nn, r2_rand)], dtype=torch.float64)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 315)
    bi = torch.randint(0, N, (5000, N), generator=gen_b)
    bmeans = diff[bi].mean(dim=1)
    return {
        "cross_task_neighbor_r2_mean": round(float(sum(r2_nn) / N), 5),
        "random_other_task_r2_mean": round(float(sum(r2_rand) / N), 5),
        "r2_gain": round(float(diff.mean().item()), 5),
        "r2_gain_boot95_ci": [
            round(float(torch.quantile(bmeans, 0.025).item()), 5),
            round(float(torch.quantile(bmeans, 0.975).item()), 5),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2_ckpt", type=str, default="/root/autodl-tmp/mhron_v60/results/stage2_lorentz.pt")
    parser.add_argument("--stage3_ckpt", type=str, default="/root/autodl-tmp/mhron_v60/results/stage3_lorentz_flow.pt")
    parser.add_argument("--out_json", type=str, default="/root/autodl-tmp/mhron_v60/results/mhron60_lorentz_audit_report.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, DEFAULT_BLOCKS).to(device).eval()
    experts = load_phase0_experts(device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, device)
    blk_params = extract_frozen_block_linear_params(wrapper)
    fp_splits = build_disjoint_fp_splits(wrapper, probe, experts, device, n_per_task=4)
    ep_base = make_token_pos_enc(197, 64, device=device)
    n_fp_imgs = fp_splits["val_a_fp"]["n_images"]
    ep_ctx = ep_base.view(1, 1, 197, 64).expand(len(TASKS_3), n_fp_imgs, 197, 64).reshape(-1, 64).contiguous()

    # Load Stage 2 checkpoint for geometry check before Stage 3 flow
    print("[Audit] Running Audit 2 on Stage 2...", flush=True)
    dicts_s2, se_s2, _ = _load_stage_models(args.stage2_ckpt, device, load_flow=False)
    aud2_s2 = run_audit2_geometry(dicts_s2, se_s2, fp_splits, ep_ctx, device, n_per_layer=96, seed=args.seed)
    aud2_s2.pop("_pack_a", None)
    del dicts_s2, se_s2

    # Load Stage 3 checkpoint for full Audit 1..4
    dicts_s3, se_s3, flow_s3 = _load_stage_models(args.stage3_ckpt, device, load_flow=True)
    print("[Audit] Running Audit 1 (FVU + Real CLIP Replacement)...", flush=True)
    aud1 = run_audit1_rw_and_replacement(dicts_s3, wrapper, heads, probe, experts, enc.val_preprocess, device)
    print("[Audit] Running Audit 2 on Stage 3...", flush=True)
    aud2_s3 = run_audit2_geometry(dicts_s3, se_s3, fp_splits, ep_ctx, device, n_per_layer=96, seed=args.seed)
    pack_a_s3 = aud2_s3.pop("_pack_a")
    print("[Audit] Running Audit 3 (Cross-Layer Flow + Real Intervention)...", flush=True)
    aud3 = run_audit3_flow_and_intervention(dicts_s3, se_s3, flow_s3, fp_splits, ep_ctx, wrapper, blk_params, probe, experts, device, seed=args.seed)
    print("[Audit] Running Audit 4 (Cross-Reconstruction)...", flush=True)
    aud4 = run_audit4_cross_recon_and_signed(dicts_s3, pack_a_s3, device, seed=args.seed)

    report = {
        "audit1_rw_and_real_clip": aud1,
        "audit2_stage2_geometry": aud2_s2,
        "audit2_stage3_geometry": aud2_s3,
        "audit3_flow_and_intervention": aud3,
        "audit4_cross_recon": aud4,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({
        "audit1_gate": {"gate1_passed": aud1["gate1_passed"], "max_fvu_all": aud1["max_fvu_all"], "consec_delta_pp": aud1["consecutive_delta_macro_pp"]},
        "audit2_s2": {k: v for k, v in aud2_s2.items() if k != "level3_signed_usage"},
        "audit2_s3": {k: v for k, v in aud2_s3.items() if k != "level3_signed_usage"},
        "audit3_flow": {k: v for k, v in aud3.items() if k not in ("per_transition", "radius_profile")},
        "audit4_cross_recon": aud4,
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
