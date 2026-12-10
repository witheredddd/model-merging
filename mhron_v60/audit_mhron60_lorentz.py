import argparse
import json
import os
import time
from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from mhron60_common import (
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    build_full_dev_hb4,
    disable_tf32,
    get_git_commit,
    load_clip_and_heads,
    lorentz_radius,
    sha256_file,
)
from phase0_probe_ops import (
    build_disjoint_fp_splits,
    build_or_load_probe_b4_val,
    extract_frozen_block_linear_params,
    load_phase0_experts,
    run_expert_trajectories,
)
from rw_set_lorentz import (
    JointRWLorentzNetwork,
    LayerSharedRWDict,
    StructuredLinearTransportFn,
    collect_activations_streaming,
    compute_proj_angular_dist,
    native_gelu,
    pairwise_multihead_lorentz_dist_sq,
)
from train_mhron60_lorentz import (
    _collect_valid_active_atoms,
    _precompute_transport_bases,
    build_cross_layer_task_exclusion_mask,
    classify_level3_usage,
    evaluate_dict_heldout,
)


def _average_ranks(v: torch.Tensor) -> torch.Tensor:
    xf = v.double().view(-1)
    n = int(xf.numel())
    vs, order = torch.sort(xf, stable=True)
    ranks_sorted = torch.arange(n, dtype=torch.float64, device=xf.device)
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
def _load_joint_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    layer_indices = list(ckpt["layer_indices"])
    Ks = list(ckpt["Ks"])
    net = JointRWLorentzNetwork(layer_indices=layer_indices, K=int(Ks[0]), n_tasks=len(TASKS_3)).to(device)
    for loc_l in range(len(layer_indices)):
        net.dicts[loc_l].load_state_dict(ckpt["dict_state_dicts"][loc_l])
    net.proj.load_state_dict(ckpt["proj_state_dict"])
    net.flow.load_state_dict(ckpt["flow_state_dict"])
    net.eval()

    dicts_anchor = None
    if "anchor_dict_state_dicts" in ckpt:
        dicts_anchor = nn.ModuleList()
        for loc_l, k_l in enumerate(Ks):
            da = LayerSharedRWDict(K=int(k_l), n_tasks=len(TASKS_3)).to(device)
            da.load_state_dict(ckpt["anchor_dict_state_dicts"][loc_l])
            da.eval()
            dicts_anchor.append(da)
    return net, dicts_anchor, ckpt


@torch.no_grad()
def run_audit1_rw_and_replacement(
    net: JointRWLorentzNetwork,
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    probe: dict,
    experts: Dict[str, object],
    val_preprocess,
    device: torch.device,
    bs: int = 64,
) -> dict:
    """Audit 1: Full heldout FVU/L0_raw/L0_eff + Real CLIP Dev single-layer & consecutive modeled replacement."""
    val_res = evaluate_dict_heldout(net.dicts, wrapper, probe, experts, device, layer_indices=net.layer_indices)
    dev_pack = build_full_dev_hb4(wrapper, heads, val_preprocess, device)
    v = wrapper.visual
    blocks = wrapper.block_indices
    L_clip = len(blocks)
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    glob_to_loc = {glob_l: loc_l for loc_l, glob_l in enumerate(net.layer_indices)}

    def _eval_mode(replace_glob_layers: Sequence[int]) -> Dict[str, float]:
        rep_set = set(replace_glob_layers)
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
                                dl = net.dicts[glob_to_loc[l]]
                                e_eff = dl.effective_read_vectors()
                                d = F.normalize(dl.d_raw, dim=-1, eps=1e-8)
                                h_f = (ht.float() - dl.h_mean) / dl.h_rms.clamp_min(1e-6)
                                u = torch.matmul(h_f, e_eff.T) + dl.b_enc.unsqueeze(0)
                                a = native_gelu(u) * (u > dl.theta).float()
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
    acc_consec = _eval_mode(list(net.layer_indices))
    single_drops = []
    per_single = {}
    for glob_l in net.layer_indices:
        a_l = _eval_mode([glob_l])
        drop_l = a_l["macro"] - acc_native["macro"]
        single_drops.append(drop_l)
        per_single[f"B{blocks[glob_l]+1}"] = round(drop_l, 4)

    base_mlp = wrapper.get_base_mlp_params(device=device)
    beta_audit_per_layer = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        dl = net.dicts[loc_l]
        b_live = dl.beta_dec.detach().float()
        b_nat = (db2[:, glob_l].to(device) * base_mlp["ls2"][glob_l].unsqueeze(0)).float()
        rel_drift = float((b_live - b_nat).norm().item() / b_nat.norm().clamp_min(1e-8).item())
        df_row = val_res["per_layer"][loc_l]["dF_sq_per_tok_by_task"]
        b_en_over_df = sum(
            float((b_live[t] ** 2).sum().item()) / max(float(df_row[TASKS_3[t]]), 1e-12)
            for t in range(len(TASKS_3))
        ) / float(len(TASKS_3))
        beta_audit_per_layer.append({
            "block": f"B{blocks[glob_l]+1}",
            "rel_drift_from_native_db2": round(rel_drift, 6),
            "beta_energy_over_dF_native": round(b_en_over_df, 6),
        })

    return {
        "gate1_passed": bool(val_res["max_fvu_all"] <= 0.01),
        "modeled_blocks": [f"B{blocks[x]+1}" for x in net.layer_indices],
        "max_fvu_all": round(val_res["max_fvu_all"], 6),
        "mean_fvu_all": round(val_res["mean_fvu_all"], 6),
        "mean_l0_raw_all": round(val_res["mean_l0_raw_all"], 2),
        "mean_l0_eff_all": round(val_res["mean_l0_eff_all"], 2),
        "mean_l0_eff_1e2_all": round(val_res["mean_l0_eff_1e2_all"], 2),
        "mean_active_c_frac": round(val_res["mean_active_c_frac"], 4),
        "c_magnitude_stats": val_res["c_magnitude_stats"],
        "beta_dec_audit": {
            "mean_rel_drift_from_native_db2": round(sum(x["rel_drift_from_native_db2"] for x in beta_audit_per_layer) / max(1, len(beta_audit_per_layer)), 6),
            "mean_beta_energy_over_dF_native": round(sum(x["beta_energy_over_dF_native"] for x in beta_audit_per_layer) / max(1, len(beta_audit_per_layer)), 6),
            "per_layer": beta_audit_per_layer,
        },
        "shared_ratio": val_res["shared_ratio"],
        "conflict_ratio": val_res["conflict_ratio"],
        "per_layer_fvu": val_res["per_layer"],
        "real_clip_dev_n_per_task": dev_pack["n_per_task"],
        "native_acc_pp": {k: round(v, 3) for k, v in acc_native.items()},
        "consecutive_modeled_acc_pp": {k: round(v, 3) for k, v in acc_consec.items()},
        "consecutive_delta_macro_pp": round(acc_consec["macro"] - acc_native["macro"], 4),
        "single_layer_mean_delta_macro_pp": round(sum(single_drops) / len(single_drops), 4),
        "single_layer_delta_pp": per_single,
    }


@torch.no_grad()
def _compute_per_task_fire_streaming(
    dicts: nn.ModuleList,
    fp_split: dict,
    device: torch.device,
    img_chunk: int = 32,
) -> List[torch.Tensor]:
    L = len(dicts)
    T = len(TASKS_3)
    out_fire: List[torch.Tensor] = []
    for l in range(L):
        h_l = fp_split["h_ln2_layers"][l]
        N_imgs = int(h_l.shape[1])
        S_tok = int(h_l.shape[2])
        tot_t = N_imgs * S_tok
        cnt_tk = torch.zeros(T, dicts[l].K, device=device, dtype=torch.float64)
        for n0 in range(0, N_imgs, img_chunk):
            n1 = min(N_imgs, n0 + img_chunk)
            bc = n1 - n0
            a_c, _ = dicts[l].encode_activations_for_fp(h_l[:, n0:n1], None)
            a_tk = a_c.view(dicts[l].K, T, bc * S_tok)
            cnt_tk += (a_tk.abs() > 0.0).double().sum(dim=-1).T
        out_fire.append((cnt_tk / float(max(tot_t, 1))).float())
    return out_fire


@torch.no_grad()
def run_audit2_geometry(
    net: JointRWLorentzNetwork,
    dicts_anchor: nn.ModuleList,
    fp_splits: dict,
    device: torch.device,
    n_per_layer: int = 192,
    seed: int = 123,
) -> dict:
    """
    Audit 2: Multi-head Lorentz-64D unified coordinate quality on disjoint 192-image val_a / val_b:
      - Spearman / Pearson / Stress vs random coord baseline
      - Top-10 Recall/NDCG on val_a and cross-layer Recall@10/NDCG@10
      - GT Top-10 functional consistency between val_a and val_b + Pred Top-10 Recall on val_b
      - Exact D -> -D parity + pre-cap tangent norm & head radius profile
      - Anchor vs live d_func drift MAE + per-task Level-3 signed usage (shared_ratio & conflict_ratio)
    """
    val_a = fp_splits["val_a_fp"]
    val_b = fp_splits["val_b_fp"]
    assert set(val_a["idx"].tolist()).isdisjoint(set(val_b["idx"].tolist()))
    L_sel = len(net.dicts)
    net.proj.reset_tangent_monitors()

    valid_a = _collect_valid_active_atoms(net.dicts, val_a, device, img_chunk=32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_l, z_neg_l, a_a_l, a_b_l, d_l, layer_ids, atom_ids = [], [], [], [], [], [], []
    for loc_l in range(L_sel):
        v_idx = valid_a[loc_l]
        n_pick = min(n_per_layer, int(v_idx.numel()))
        perm = torch.randperm(int(v_idx.numel()), generator=gen, device="cpu")[:n_pick]
        sel = v_idx[perm.to(v_idx.device)]

        zl, _, _ = net.encode_layer(loc_l, atom_idx=sel)
        d_sub = F.normalize(net.dicts[loc_l].d_raw[sel], dim=-1, eps=1e-8)
        zn, _, _ = net.encode_layer(loc_l, atom_idx=sel, d_override=-d_sub)
        aa, _ = collect_activations_streaming(val_a["h_ln2_layers"][loc_l], net.dicts[loc_l], sel, device, img_chunk=32)
        ab, _ = collect_activations_streaming(val_b["h_ln2_layers"][loc_l], net.dicts[loc_l], sel, device, img_chunk=32)

        z_l.append(zl)
        z_neg_l.append(zn)
        a_a_l.append(aa.cpu())
        a_b_l.append(ab.cpu())
        d_l.append(d_sub)
        layer_ids.append(torch.full((n_pick,), loc_l, dtype=torch.long, device=device))
        atom_ids.append(sel)

    z_a = torch.cat(z_l, dim=0)
    z_neg = torch.cat(z_neg_l, dim=0)
    a_a_cpu = torch.cat(a_a_l, dim=0)
    a_b_cpu = torch.cat(a_b_l, dim=0)
    d_all = torch.cat(d_l, dim=0)
    l_id = torch.cat(layer_ids, dim=0)
    k_id = torch.cat(atom_ids, dim=0)
    N = int(z_a.shape[0])
    parity_diff = float((z_a - z_neg).abs().max().item())
    tan_stats = net.proj.get_tangent_monitor_stats()

    d_func_a, rho_a, s_w = compute_proj_angular_dist(a_a_cpu.to(device), d_all)
    d_func_b, rho_b, _ = compute_proj_angular_dist(a_b_cpu.to(device), d_all)

    if dicts_anchor is not None:
        a_anc_parts, d_anc_parts = [], []
        for loc_l in range(L_sel):
            sel_l = k_id[l_id == loc_l]
            ar, dr = collect_activations_streaming(val_a["h_ln2_layers"][loc_l], dicts_anchor[loc_l], sel_l, device, img_chunk=32)
            a_anc_parts.append(ar)
            d_anc_parts.append(dr)
        d_func_anc_va, _, _ = compute_proj_angular_dist(torch.cat(a_anc_parts, dim=0), torch.cat(d_anc_parts, dim=0))
        anchor_vs_live_mae = float((d_func_anc_va - d_func_a).abs().mean().item())
        del a_anc_parts, d_anc_parts, d_func_anc_va
    else:
        anchor_vs_live_mae = None

    d_H = torch.sqrt(pairwise_multihead_lorentz_dist_sq(z_a, z_a).clamp_min(0.0) + 1e-6)
    gen_r = torch.Generator(device="cpu").manual_seed(seed + 1)
    z_rand = z_a[torch.randperm(N, generator=gen_r).to(device)]
    d_H_rand = torch.sqrt(pairwise_multihead_lorentz_dist_sq(z_rand, z_rand).clamp_min(0.0) + 1e-6)

    off = ~torch.eye(N, dtype=torch.bool, device=device)
    tri = torch.triu(torch.ones(N, N, dtype=torch.bool, device=device), diagonal=1)
    df_tri = d_func_a[tri]
    dh_tri = net.proj.kappa_G * d_H[tri]
    dr_tri = net.proj.kappa_G * d_H_rand[tri]

    sp_all = _spearman_corr(dh_tri, df_tri)
    pe_all = _pearson_corr(dh_tri, df_tri)
    stress_mse = float(((dh_tri - df_tri) ** 2).mean().item())
    sp_rand = _spearman_corr(dr_tri, df_tri)
    stress_rand = float(((dr_tri - df_tri) ** 2).mean().item())
    sp_val_b = _spearman_corr(dh_tri, d_func_b[tri])

    d_H_masked = d_H.clone(); d_H_masked.fill_diagonal_(1e9)
    rho_a_m = rho_a.clone(); rho_a_m.fill_diagonal_(-1.0)
    rho_b_m = rho_b.clone(); rho_b_m.fill_diagonal_(-1.0)

    nn_pred = torch.topk(d_H_masked, k=10, largest=False, dim=-1).indices
    gt_a = torch.topk(rho_a_m, k=10, largest=True, dim=-1).indices
    gt_b = torch.topk(rho_b_m, k=10, largest=True, dim=-1).indices

    same_l_mask = l_id[:, None] == l_id[None, :]
    d_H_cl = d_H.masked_fill(same_l_mask, 1e9)
    rho_a_cl = rho_a.masked_fill(same_l_mask, -1.0)
    nn_cl = torch.topk(d_H_cl, k=10, largest=False, dim=-1).indices
    gt_cl = torch.topk(rho_a_cl, k=10, largest=True, dim=-1).indices
    discounts = 1.0 / torch.log2(torch.arange(2, 12, device=device, dtype=torch.float32))

    q_sp_model, q_sp_rand = [], []
    rec10_a, ndcg10_a, rec10_b, gt_ab_jac = [], [], [], []
    rec10_cl, ndcg10_cl = [], []

    for i in range(N):
        mask_i = off[i]
        q_sp_model.append(_spearman_corr(-d_H[i, mask_i], rho_a[i, mask_i]))
        q_sp_rand.append(_spearman_corr(-d_H_rand[i, mask_i], rho_a[i, mask_i]))

        pr_s = set(nn_pred[i].tolist())
        ga_s = set(gt_a[i].tolist())
        gb_s = set(gt_b[i].tolist())
        rec10_a.append(len(ga_s & pr_s) / 10.0)
        rec10_b.append(len(gb_s & pr_s) / 10.0)
        gt_ab_jac.append(len(ga_s & gb_s) / float(len(ga_s | gb_s)))

        dcg = float((rho_a[i, nn_pred[i]] * discounts).sum().item())
        idcg = float((rho_a[i, gt_a[i]] * discounts).sum().clamp_min(1e-8).item())
        ndcg10_a.append(dcg / idcg)

        if L_sel > 1:
            rec10_cl.append(len(set(gt_cl[i].tolist()) & set(nn_cl[i].tolist())) / 10.0)
            dcg_cl = float((rho_a[i, nn_cl[i]] * discounts).sum().item())
            idcg_cl = float((rho_a[i, gt_cl[i]] * discounts).sum().clamp_min(1e-8).item())
            ndcg10_cl.append(dcg_cl / idcg_cl)

    diff_sp = torch.tensor([a - b for a, b in zip(q_sp_model, q_sp_rand)], dtype=torch.float64)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 777)
    bi = torch.randint(0, N, (5000, N), generator=gen_b)
    bmeans = diff_sp[bi].mean(dim=1)
    ci_l = float(torch.quantile(bmeans, 0.025).item())
    ci_h = float(torch.quantile(bmeans, 0.975).item())

    fire_tk_layers = _compute_per_task_fire_streaming(net.dicts, val_a, device, img_chunk=32)
    tot_act, sh3, sh2, sp1, same_c, opp_c = 0, 0, 0, 0, 0, 0
    for loc_l, dl in enumerate(net.dicts):
        st = classify_level3_usage(fire_tk_layers[loc_l], dl.c.detach(), eps_c=dl.eps_c)
        tot_act += int(st["active_used_atoms"])
        sh3 += int(st["shared_3_of_3_atoms"])
        sh2 += int(st["shared_2_of_3_atoms"])
        sp1 += int(st["specialized_1_of_3_atoms"])
        same_c += int(st["shared_same_sign_c_atoms"])
        opp_c += int(st["shared_opposite_polarity_c_atoms"])

    n_close_same_pol, n_close_opp_pol = 0, 0
    if L_sel > 1:
        for i in range(N):
            li, ki = int(l_id[i].item()), int(k_id[i].item())
            ci = net.dicts[li].c.detach()[:, ki]
            ti = int(ci.abs().argmax().item())
            pi_i = 1.0 if float(ci[ti].item()) >= 0.0 else -1.0
            for j in nn_cl[i, :5].tolist():
                lj, kj = int(l_id[j].item()), int(k_id[j].item())
                cj = net.dicts[lj].c.detach()[:, kj]
                tj = int(cj.abs().argmax().item())
                pi_j = 1.0 if float(cj[tj].item()) >= 0.0 else -1.0
                if float(s_w[i, j].item()) * pi_i * pi_j >= 0.0:
                    n_close_same_pol += 1
                else:
                    n_close_opp_pol += 1

    rl_heads = lorentz_radius(z_a)  # [N, H]
    slot0 = int(net.layer_indices[0])
    slot1 = int(net.layer_indices[-1])
    z_s0, q_s0, k_s0 = net.proj.encode_atoms(net.dicts[0], slot0)
    z_s1, q_s1, k_s1 = net.proj.encode_atoms(net.dicts[0], slot1)
    z_layer_inv_diff = float((z_s0 - z_s1).abs().max().item())
    q_layer_sh_mean = float((q_s0 - q_s1).abs().mean().item())
    k_layer_sh_mean = float((k_s0 - k_s1).abs().mean().item())
    assert z_layer_inv_diff == 0.0, f"Functional z layer-invariance violated: {z_layer_inv_diff}"

    return {
        "n_eval_atoms": N,
        "probe_images_val_a": val_a["n_images"],
        "probe_images_val_b": val_b["n_images"],
        "d_flip_parity_max_diff": parity_diff,
        "z_layer_invariance_max_diff": z_layer_inv_diff,
        "qk_layer_shift_mean": {"q": round(q_layer_sh_mean, 6), "k": round(k_layer_sh_mean, 6)},
        "tangent_monitor_val_a": tan_stats,
        "anchor_vs_live_dfunc_val_a_mae": round(anchor_vs_live_mae, 6) if anchor_vs_live_mae is not None else None,
        "head_radius_sample_val_a": {
            "min": round(float(rl_heads.min().item()), 4),
            "median": round(float(rl_heads.median().item()), 4),
            "p90": round(float(torch.quantile(rl_heads.reshape(-1), 0.90).item()), 4),
            "max": round(float(rl_heads.max().item()), 4),
        },
        "global_pairwise_spearman_val_a": round(sp_all, 5),
        "global_pairwise_spearman_val_b": round(sp_val_b, 5),
        "global_pairwise_pearson_val_a": round(pe_all, 5),
        "global_stress_mse": round(stress_mse, 5),
        "random_coord_spearman": round(sp_rand, 5),
        "random_coord_stress_mse": round(stress_rand, 5),
        "query_mean_spearman": round(float(sum(q_sp_model) / N), 5),
        "query_rand_spearman": round(float(sum(q_sp_rand) / N), 5),
        "query_spearman_diff_boot95_ci": [round(ci_l, 5), round(ci_h, 5)],
        "recall_at_10_val_a": round(float(sum(rec10_a) / N), 5),
        "recall_at_10_val_b": round(float(sum(rec10_b) / N), 5),
        "ndcg_at_10_val_a": round(float(sum(ndcg10_a) / N), 5),
        "gt_valA_vs_valB_top10_jaccard": round(float(sum(gt_ab_jac) / N), 5),
        "recall_at_10_cross_layer": round(float(sum(rec10_cl) / N), 5) if L_sel > 1 else None,
        "ndcg_at_10_cross_layer": round(float(sum(ndcg10_cl) / N), 5) if L_sel > 1 else None,
        "level3_signed_usage": {
            "active_used_atoms": tot_act,
            "shared_3_of_3_atoms": sh3,
            "shared_2_of_3_atoms": sh2,
            "specialized_1_of_3_atoms": sp1,
            "shared_same_sign_c_atoms": same_c,
            "shared_opposite_polarity_c_atoms": opp_c,
            "shared_ratio": round(float(sh3 + sh2) / float(max(1, tot_act)), 4),
            "conflict_ratio": round(float(opp_c) / float(max(1, tot_act)), 4),
            "close_cross_layer_same_rel_polarity_pairs": n_close_same_pol,
            "close_cross_layer_opp_rel_polarity_pairs": n_close_opp_pol,
        },
        "_pack_a": {"z": z_a, "a_cpu": a_a_cpu, "layer_id": l_id, "atom_id": k_id},
        "_a_b_cpu": a_b_cpu,
    }


@torch.no_grad()
def run_audit3_flow_and_intervention(
    net: JointRWLorentzNetwork,
    fp_splits: dict,
    wrapper: FrozenCLIPMLPWrapper,
    blk_params: List[dict],
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    eval_bs: int = 12,
    n_int_per_task: int = 16,
    seed: int = 42,
) -> dict:
    """
    Audit 3: Full 197-token heldout cross-layer flow prediction (FVU_pre, FVU_act vs Zero & Shuffled-A),
    mean_active_in_degree, radius profile, and leak-free 48-image cluster bootstrap interventions.
    """
    T = len(TASKS_3)
    L_sel = len(net.dicts)
    adj_locs = [loc_l for loc_l in range(L_sel - 1) if net.is_adjacent_transition(loc_l)]
    if not adj_locs:
        return {"skipped": "no_adjacent_layer_pairs"}

    blocks = wrapper.block_indices
    bases = _precompute_transport_bases(blk_params, net)
    sel_idx = fp_splits["audit3_sel_idx"]
    int_idx_full = fp_splits["audit3_int_idx"]
    assert set(sel_idx.tolist()).isdisjoint(set(int_idx_full.tolist()))

    z_layers, q_layers, k_layers, d_layers = [], [], [], []
    for loc_l in range(L_sel):
        zl, ql, kl = net.encode_layer(loc_l)
        z_layers.append(zl)
        q_layers.append(ql)
        k_layers.append(kl)
        d_layers.append(F.normalize(net.dicts[loc_l].d_raw, dim=-1, eps=1e-8))

    A_map, pn_map, A_shuf_map = {}, {}, {}
    gen_shuf = torch.Generator(device="cpu").manual_seed(seed + 99)
    for loc_l in adj_locs:
        A_l, pn_l = net.flow.compute_attention(k_layers[loc_l], q_layers[loc_l + 1], loc_l, row_chunk=1536)
        A_map[loc_l] = A_l
        pn_map[loc_l] = pn_l
        perm = torch.randperm(A_l.shape[1], generator=gen_shuf).to(device)
        A_shuf_map[loc_l] = A_l[:, perm]

    n_adj = len(adj_locs)
    num_pre = torch.zeros(n_adj, T, device=device, dtype=torch.float64)
    num_pre_s = torch.zeros(n_adj, T, device=device, dtype=torch.float64)
    den_pre = torch.zeros(n_adj, T, device=device, dtype=torch.float64)
    num_act = torch.zeros(n_adj, T, device=device, dtype=torch.float64)
    num_act_s = torch.zeros(n_adj, T, device=device, dtype=torch.float64)
    den_act = torch.zeros(n_adj, T, device=device, dtype=torch.float64)
    mean_c_act = [torch.zeros(net.dicts[loc_l].K, device=device, dtype=torch.float64) for loc_l in range(L_sel)]
    mean_da_step = {loc_l: torch.zeros(net.dicts[loc_l + 1].K, device=device, dtype=torch.float64) for loc_l in adj_locs}
    act_dst_mask = {loc_l: torch.zeros(net.dicts[loc_l + 1].K, device=device, dtype=torch.bool) for loc_l in adj_locs}
    tok_tot = 0
    zero_max = 0.0

    def _run_trans(A_mat, loc_idx, s_src, std1, std2, aw, T_n, bc_n):
        K_s = net.dicts[loc_idx].K
        s_ln1 = s_src.float().view(T_n * bc_n, 197, K_s) / std1.reshape(T_n * bc_n, 197, 1)
        inv2 = (std2.reshape(T_n * bc_n * 197, 1) * net.dicts[loc_idx + 1].h_rms.clamp_min(1e-6)).reciprocal()
        aw_3d = aw.reshape(T_n * bc_n, 12, 197, 197)
        return StructuredLinearTransportFn.apply(
            A_mat, s_src, s_ln1, aw_3d, inv2,
            bases[loc_idx]["e_hat_dst"], bases[loc_idx]["d_src"], bases[loc_idx]["d_attn_h"],
        ).view(T_n, bc_n * 197, -1)

    for s0 in range(0, int(sel_idx.numel()), eval_bs):
        s1 = min(int(sel_idx.numel()), s0 + eval_bs)
        bc = s1 - s0
        n_tok = bc * 197
        tok_tot += T * n_tok
        hb4_b = probe["hb4"][:, sel_idx[s0:s1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_b, experts, return_counterfactual=True, return_attn=True)
        a_real_l = [net.dicts[loc_l](traj["h_ln2"][net.layer_indices[loc_l]].reshape(T, n_tok, 768))["a"] for loc_l in range(L_sel)]
        for loc_l in range(L_sel):
            mean_c_act[loc_l] += (a_real_l[loc_l] * net.dicts[loc_l].c[:, None, :]).abs().sum(dim=(0, 1)).double()

        for ai, loc_l in enumerate(adj_locs):
            glob_src = net.layer_indices[loc_l]
            s_src = (a_real_l[loc_l] * net.dicts[loc_l].c[:, None, :]).reshape(T * n_tok, net.dicts[loc_l].K).to(torch.bfloat16)
            out_cf = net.dicts[loc_l + 1](traj["h_cf_next"][glob_src].reshape(T, n_tok, 768))
            a_cf, pre_cf = out_cf["a"], out_cf["u"]
            a_real = a_real_l[loc_l + 1]
            act_dst_mask[loc_l] |= (a_real.abs() > 0.0).any(dim=(0, 1))
            m_u = ((a_real.abs() > 0.0) | (a_cf.abs() > 0.0)).float()
            e_next = net.dicts[loc_l + 1].effective_read_vectors().detach()
            dh_step = (traj["h_ln2"][glob_src + 1] - traj["h_cf_next"][glob_src]).reshape(T, n_tok, 768)
            dpre_true = torch.matmul(dh_step / net.dicts[loc_l + 1].h_rms.clamp_min(1e-6), e_next.T)
            da_true = a_real - a_cf
            mean_da_step[loc_l] += da_true.abs().sum(dim=(0, 1)).double()

            dpre_hat = _run_trans(A_map[loc_l], loc_l, s_src, traj["std_ln1"][glob_src], traj["std_ln2"][glob_src], traj["attn_w"][glob_src], T, bc)
            dpre_shuf = _run_trans(A_shuf_map[loc_l], loc_l, s_src, traj["std_ln1"][glob_src], traj["std_ln2"][glob_src], traj["attn_w"][glob_src], T, bc)
            if s0 == 0 and ai == 0:
                zero_max = float(_run_trans(torch.zeros_like(A_map[loc_l]), loc_l, s_src, traj["std_ln1"][glob_src], traj["std_ln2"][glob_src], traj["attn_w"][glob_src], T, bc).abs().max().item())

            num_pre[ai] += (((dpre_true - dpre_hat) * m_u) ** 2).sum(dim=(1, 2)).double()
            num_pre_s[ai] += (((dpre_true - dpre_shuf) * m_u) ** 2).sum(dim=(1, 2)).double()
            den_pre[ai] += ((dpre_true * m_u) ** 2).sum(dim=(1, 2)).double()

            th_next = net.dicts[loc_l + 1].theta.view(1, 1, -1)
            a_hat = native_gelu(pre_cf + dpre_hat) * ((pre_cf + dpre_hat) > th_next).float()
            a_sh_next = native_gelu(pre_cf + dpre_shuf) * ((pre_cf + dpre_shuf) > th_next).float()
            num_act[ai] += ((da_true - (a_hat - a_cf)) ** 2).sum(dim=(1, 2)).double()
            num_act_s[ai] += ((da_true - (a_sh_next - a_cf)) ** 2).sum(dim=(1, 2)).double()
            den_act[ai] += (da_true ** 2).sum(dim=(1, 2)).double()

    assert zero_max == 0.0

    dom = probe["dom"]
    int_sel_by_t = [int_idx_full[dom[int_idx_full] == t][:n_int_per_task] for t in range(T)]
    int_sel = torch.cat(int_sel_by_t, dim=0)
    assert set(int_sel.tolist()).isdisjoint(set(sel_idx.tolist()))
    n_int_imgs = int(int_sel.numel())
    n_tok_int = n_int_imgs * 197
    hb4_int = probe["hb4"][:, int_sel].to(device)
    traj_int = run_expert_trajectories(wrapper, hb4_int, experts, return_counterfactual=True, return_attn=False)
    a_int_l = [net.dicts[loc_l](traj_int["h_ln2"][net.layer_indices[loc_l]].reshape(T, n_tok_int, 768))["a"] for loc_l in range(L_sel)]

    gen_int = torch.Generator(device="cpu").manual_seed(seed + 555)
    img_diff_sum = torch.zeros(n_int_imgs, dtype=torch.float64)
    img_diff_cnt = torch.zeros(n_int_imgs, dtype=torch.float64)
    per_transition = []
    v = wrapper.visual

    for ai, loc_l in enumerate(adj_locs):
        glob_src = net.layer_indices[loc_l]
        A_l = A_map[loc_l]
        pn_l = pn_map[loc_l]
        in_deg = (A_l > 1e-4).sum(dim=1).float()
        out_deg = (A_l > 1e-4).sum(dim=0).float()
        act_mask_dst = act_dst_mask[loc_l]
        mean_act_in_deg = float(in_deg[act_mask_dst].mean().item()) if act_mask_dst.any() else float(in_deg.mean().item())

        top_src_i = A_l.argmax(dim=1)
        has_parent = A_l.max(dim=1).values > 1e-4
        persist_cos = (d_layers[loc_l + 1][has_parent] * d_layers[loc_l][top_src_i[has_parent]]).sum(dim=-1).abs()
        persist_mean = float(persist_cos.mean().item()) if persist_cos.numel() > 0 else 0.0

        score_dst = (mean_da_step[loc_l] / float(max(tok_tot, 1))) * (1.0 - pn_l).clamp_min(0.0).double()
        top_dst = torch.topk(score_dst, k=min(24, int(score_dst.numel()))).indices.tolist()
        src_en = mean_c_act[loc_l] / float(max(tok_tot, 1))
        act_src_pool = torch.where(src_en > 1e-4)[0]
        s_src_int = a_int_l[loc_l] * net.dicts[loc_l].c[:, None, :]
        x_post_l = traj_int["x_post"][glob_src]
        a_real_next = a_int_l[loc_l + 1]
        blk_next = v.transformer.resblocks[blocks[glob_src + 1]]
        e_dst = net.dicts[loc_l + 1].effective_read_vectors().detach()
        b_dst, th_dst = net.dicts[loc_l + 1].b_enc, net.dicts[loc_l + 1].theta
        d_src = d_layers[loc_l]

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

            mask_non = torch.ones(net.dicts[loc_l].K, dtype=torch.bool, device=device)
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

            def _abl_drop_per_img(df_delta: torch.Tensor) -> torch.Tensor:
                df_lnd = df_delta.view(T, n_int_imgs, 197, 768).permute(0, 2, 1, 3)
                drops_tn = []
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    for t in range(T):
                        xa = (x_post_l[t].float() - df_lnd[t]).to(torch.bfloat16)
                        xa_mid = xa + blk_next.ls_1(blk_next.attention(blk_next.ln_1(xa)))
                        ha = blk_next.ln_2(xa_mid).permute(1, 0, 2).reshape(n_int_imgs, 197, 768).float()
                        uj = torch.matmul((ha - net.dicts[loc_l + 1].h_mean) / net.dicts[loc_l + 1].h_rms.clamp_min(1e-6), e_dst[j]) + b_dst[j]
                        aj = native_gelu(uj) * (uj > th_dst[j]).float()
                        real_j = a_real_next[t, :, j].view(n_int_imgs, 197)
                        drops_tn.append((real_j - aj).abs().mean(dim=-1))
                return torch.stack(drops_tn, dim=0).mean(dim=0).cpu().double()

            dt_img = _abl_drop_per_img(df_top)
            dr_img = _abl_drop_per_img(df_rand)
            img_diff_sum += (dt_img - dr_img)
            img_diff_cnt += 1.0
            dt_list.append(float(dt_img.mean().item()))
            dr_list.append(float(dr_img.mean().item()))

        print(f"  [Audit3] transition B{blocks[glob_src]+1}->B{blocks[glob_src+1]+1} independent intervention done (targets={len(dt_list)}, imgs={n_int_imgs})", flush=True)
        mean_dt = sum(dt_list) / max(1, len(dt_list))
        mean_dr = sum(dr_list) / max(1, len(dr_list))
        per_transition.append({
            "transition": f"B{blocks[glob_src]+1}->B{blocks[glob_src+1]+1}",
            "tau": round(float(net.flow.get_tau(loc_l).item()), 4),
            "mean_active_in_degree": round(mean_act_in_deg, 2),
            "fvu_pre": round(float((num_pre[ai].sum() / den_pre[ai].sum().clamp_min(1e-12)).item()), 6),
            "fvu_pre_shuffled": round(float((num_pre_s[ai].sum() / den_pre[ai].sum().clamp_min(1e-12)).item()), 6),
            "fvu_act": round(float((num_act[ai].sum() / den_act[ai].sum().clamp_min(1e-12)).item()), 6),
            "fvu_act_shuffled": round(float((num_act_s[ai].sum() / den_act[ai].sum().clamp_min(1e-12)).item()), 6),
            "persistence_strong_parent_frac": round(float(has_parent.float().mean().item()), 4),
            "persistence_abs_cos_D": round(persist_mean, 4),
            "splitting_out_deg_gt1_frac": round(float((out_deg > 1.0).float().mean().item()), 4),
            "merging_in_deg_gt1_frac": round(float((in_deg > 1.0).float().mean().item()), 4),
            "birth_pi_null_mean": round(float(pn_l.mean().item()), 4),
            "birth_pi_null_gt05_frac": round(float((pn_l > 0.5).float().mean().item()), 4),
            "atom_intervention_n_targets": len(dt_list),
            "atom_drop_top": round(mean_dt, 6),
            "atom_drop_rand_matched": round(mean_dr, 6),
            "atom_top_over_rand_ratio": round(mean_dt / max(mean_dr, 1e-8), 3),
            "atom_top_gt_rand_target_frac": round(sum(1 for a, b in zip(dt_list, dr_list) if a > b) / float(max(1, len(dt_list))), 4),
        })

    if float(img_diff_cnt.min().item()) > 0.0:
        img_diffs = img_diff_sum / img_diff_cnt
        gen_b = torch.Generator(device="cpu").manual_seed(seed + 888)
        n_per_t = n_int_per_task
        boot_parts = []
        for t in range(T):
            s_t = t * n_per_t
            e_t = (t + 1) * n_per_t
            bi_t = torch.randint(s_t, e_t, (5000, n_per_t), generator=gen_b)
            boot_parts.append(img_diffs[bi_t].mean(dim=1))
        bmeans = torch.stack(boot_parts, dim=0).mean(dim=0)
        ci_l = float(torch.quantile(bmeans, 0.025).item())
        ci_h = float(torch.quantile(bmeans, 0.975).item())
        p_le0 = float((bmeans <= 0.0).double().mean().item())
        mean_diff = float(img_diffs.mean().item())
        frac_pos_imgs = float((img_diffs > 0.0).double().mean().item())
    else:
        ci_l, ci_h, p_le0, mean_diff, frac_pos_imgs = 0.0, 0.0, 1.0, 0.0, 0.0

    radius_profile = []
    for loc_l, glob_l in enumerate(net.layer_indices):
        rl = lorentz_radius(z_layers[loc_l])
        radius_profile.append({
            "block": f"B{blocks[glob_l]+1}",
            "K": net.dicts[loc_l].K,
            "r_min": round(float(rl.min().item()), 4),
            "r_median": round(float(rl.median().item()), 4),
            "r_p90": round(float(torch.quantile(rl.reshape(-1), 0.90).item()), 4),
            "r_max": round(float(rl.max().item()), 4),
        })

    fvu_pre_ov = float((num_pre.sum() / den_pre.sum().clamp_min(1e-12)).item())
    fvu_pre_sh_ov = float((num_pre_s.sum() / den_pre.sum().clamp_min(1e-12)).item())
    fvu_act_ov = float((num_act.sum() / den_act.sum().clamp_min(1e-12)).item())
    fvu_act_sh_ov = float((num_act_s.sum() / den_act.sum().clamp_min(1e-12)).item())

    return {
        "zero_A_anti_bypass_max": zero_max,
        "sel_pool_n_images": int(sel_idx.numel()),
        "int_pool_n_images": n_int_imgs,
        "overall_fvu_pre": round(fvu_pre_ov, 6),
        "overall_fvu_pre_shuffled": round(fvu_pre_sh_ov, 6),
        "overall_fvu_act": round(fvu_act_ov, 6),
        "overall_fvu_act_shuffled": round(fvu_act_sh_ov, 6),
        "shuffle_A_degradation_act": round(fvu_act_sh_ov - fvu_act_ov, 6),
        "mean_active_in_degree": round(sum(r["mean_active_in_degree"] for r in per_transition) / len(per_transition), 2),
        "independent_image_cluster_intervention": {
            "n_independent_images": n_int_imgs,
            "frac_images_top_gt_rand": round(frac_pos_imgs, 4),
            "mean_image_diff_top_minus_rand": round(mean_diff, 6),
            "stratified_cluster_boot5000_ci95_low": round(ci_l, 6),
            "stratified_cluster_boot5000_ci95_high": round(ci_h, 6),
            "p_one_sided_le_0": round(p_le0, 6),
            "conclusion_label": (
                "independent_image_local_functional_intervention_supported"
                if ci_l > 0.0
                else "functional_association_only"
            ),
        },
        "per_transition": per_transition,
        "radius_profile": radius_profile,
    }


@torch.no_grad()
def run_audit4_cross_recon_heldout(
    dicts: nn.ModuleList,
    pack_a: dict,
    a_b_cpu: torch.Tensor,
    device: torch.device,
    seed: int = 42,
) -> dict:
    """
    Strictly Held-Out Cross-Layer & Cross-Task Cross-Reconstruction:
      1) Excludes BOTH same dominant task AND same layer.
      2) Fits on val_a_fp; evaluates held-out R^2 strictly on disjoint val_b_fp!
    """
    z_a = pack_a["z"]
    a_train = pack_a["a_cpu"].float().to(device)
    a_eval = a_b_cpu.float().to(device)
    l_id = pack_a["layer_id"]
    k_id = pack_a["atom_id"]
    if int(l_id.unique().numel()) < 2:
        return {"skipped": "need_at_least_2_layers"}
    N = int(z_a.shape[0])

    dom_t = torch.zeros(N, dtype=torch.long, device=device)
    for i in range(N):
        li, ki = int(l_id[i].item()), int(k_id[i].item())
        dom_t[i] = int(dicts[li].c[:, ki].abs().argmax().item())

    d_H = pairwise_multihead_lorentz_dist_sq(z_a, z_a)
    excl_mask = build_cross_layer_task_exclusion_mask(dom_t, l_id)
    d_H_cand = d_H.masked_fill(excl_mask, 1e9)
    nn_cand = torch.topk(d_H_cand, k=10, largest=False, dim=-1).indices

    valid_i = []
    for i in range(N):
        cand_ot = torch.where(~excl_mask[i])[0]
        if cand_ot.numel() < 10:
            continue
        for j in nn_cand[i].tolist():
            assert int(dom_t[j].item()) != int(dom_t[i].item())
            assert int(l_id[j].item()) != int(l_id[i].item())
        valid_i.append(i)

    if len(valid_i) < 10:
        return {"skipped": "too_few_cross_task_layer_candidates"}

    gen = torch.Generator(device="cpu").manual_seed(seed + 314)
    r2_nn, r2_rand = [], []
    reg = 1e-2 * torch.eye(10, device=device)
    for i in valid_i:
        y_tr = a_train[i]
        y_ev = a_eval[i]
        y_ev_en = float((y_ev * y_ev).sum().clamp_min(1e-8).item())

        X_tr_nn = a_train[nn_cand[i]].T
        w_nn = torch.linalg.solve(X_tr_nn.T @ X_tr_nn + reg, X_tr_nn.T @ y_tr)
        X_ev_nn = a_eval[nn_cand[i]].T
        r2_nn.append(1.0 - float(((y_ev - X_ev_nn @ w_nn) ** 2).sum().item()) / y_ev_en)

        cand_ot = torch.where(~excl_mask[i])[0]
        r_idx = cand_ot[torch.randperm(int(cand_ot.numel()), generator=gen)[:10].to(device)]
        X_tr_r = a_train[r_idx].T
        w_r = torch.linalg.solve(X_tr_r.T @ X_tr_r + reg, X_tr_r.T @ y_tr)
        X_ev_r = a_eval[r_idx].T
        r2_rand.append(1.0 - float(((y_ev - X_ev_r @ w_r) ** 2).sum().item()) / y_ev_en)

    N_v = len(valid_i)
    diff = torch.tensor([a - b for a, b in zip(r2_nn, r2_rand)], dtype=torch.float64)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 315)
    bi = torch.randint(0, N_v, (5000, N_v), generator=gen_b)
    bmeans = diff[bi].mean(dim=1)
    return {
        "n_valid_queries": N_v,
        "fit_pool_images": int(a_train.shape[1] // (len(TASKS_3) * 197)),
        "eval_pool_images": int(a_eval.shape[1] // (len(TASKS_3) * 197)),
        "strict_cross_layer_and_task": True,
        "heldout_cross_layer_task_nn_r2_mean": round(float(sum(r2_nn) / N_v), 5),
        "heldout_random_cross_r2_mean": round(float(sum(r2_rand) / N_v), 5),
        "r2_gain": round(float(diff.mean().item()), 5),
        "r2_gain_boot95_ci": [
            round(float(torch.quantile(bmeans, 0.025).item()), 5),
            round(float(torch.quantile(bmeans, 0.975).item()), 5),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/root/autodl-tmp/mhron_v60/results/joint_rw_lorentz.pt")
    parser.add_argument("--out_json", type=str, default="/root/autodl-tmp/mhron_v60/results/mhron60_joint_audit_report.json")
    parser.add_argument("--fp_per_task", type=int, default=64)
    parser.add_argument("--n_int_per_task", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net, dicts_anchor, _ckpt = _load_joint_ckpt(args.ckpt, device)
    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, DEFAULT_BLOCKS).to(device).eval()
    experts = load_phase0_experts(device)
    probe = build_or_load_probe_b4_val(wrapper, enc.val_preprocess, experts, device)
    blk_params = extract_frozen_block_linear_params(wrapper)
    fp_splits = build_disjoint_fp_splits(
        wrapper, probe, experts, device,
        n_per_task=args.fp_per_task, seed=args.seed, layer_indices=net.layer_indices,
    )

    print(f"[Audit] Running Audit 1 (Modeled={[f'B{DEFAULT_BLOCKS[x]+1}' for x in net.layer_indices]} FVU + Real CLIP Dev Replacement)...", flush=True)
    aud1 = run_audit1_rw_and_replacement(net, wrapper, heads, probe, experts, enc.val_preprocess, device)

    n_geom_per_l = max(96, 384 // max(1, len(net.layer_indices)))
    print(f"[Audit] Running Audit 2 (192-img val_A / val_B Multi-Head Lorentz Geometry, n_per_l={n_geom_per_l})...", flush=True)
    aud2 = run_audit2_geometry(net, dicts_anchor, fp_splits, device, n_per_layer=n_geom_per_l, seed=args.seed)
    pack_a = aud2.pop("_pack_a")
    a_b_cpu = aud2.pop("_a_b_cpu")

    print("[Audit] Running Audit 3 (197-tok Cross-Layer Flow + Independent Image-Cluster Intervention)...", flush=True)
    aud3 = run_audit3_flow_and_intervention(
        net, fp_splits, wrapper, blk_params, probe, experts, device,
        n_int_per_task=args.n_int_per_task, seed=args.seed,
    )

    print("[Audit] Running Audit 4 (Held-out val_A->val_B Cross-Layer Cross-Task Cross-Recon)...", flush=True)
    aud4 = run_audit4_cross_recon_heldout(net.dicts, pack_a, a_b_cpu, device, seed=args.seed)

    report = {
        "version": "mhron_v60_joint_rw_lorentz_e2e_phaseA",
        "flow_coupling_scope": "differentiable_addressing_A_QK_z_to_RW__detached_transport_bases_refreshed_each_step",
        "git_commit": get_git_commit(os.path.dirname(os.path.abspath(__file__))),
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "layer_indices": list(net.layer_indices),
        "cache_fingerprint": probe["cache_fingerprint"],
        "experts_sha256": experts["experts_sha256"],
        "ckpt_sha256": sha256_file(args.ckpt),
        "audit1_rw_and_real_clip": aud1,
        "audit2_joint_geometry": aud2,
        "audit3_flow_and_intervention": aud3,
        "audit4_cross_recon": aud4,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({
        "audit1_gate": {
            "gate1_passed": aud1["gate1_passed"],
            "max_fvu_all": aud1["max_fvu_all"],
            "l0_raw": aud1["mean_l0_raw_all"],
            "l0_eff": aud1["mean_l0_eff_all"],
            "l0_eff_1e2": aud1["mean_l0_eff_1e2_all"],
            "c_magnitude_stats": aud1["c_magnitude_stats"],
            "beta_dec_audit": aud1["beta_dec_audit"],
            "consec_delta_pp": aud1["consecutive_delta_macro_pp"],
        },
        "audit2_joint": {k: v for k, v in aud2.items() if k != "level3_signed_usage"},
        "audit2_level3": aud2["level3_signed_usage"],
        "audit3_flow": {k: v for k, v in aud3.items() if k not in ("per_transition", "radius_profile")},
        "audit4_cross_recon": aud4,
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
