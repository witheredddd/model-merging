import argparse
import itertools
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mhron40_data import (
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    evaluate_task,
    load_clip_and_heads,
    load_val_datasets,
)
from mhron40_model import (
    CausalBallEngine,
    FactorizedFullRankDRW,
    PartialParityProjector,
    TwoTierSharedCLT,
)
from train_mhron_clt_3task import (
    clt_forward_task,
    project_all_points,
    stage3_lite_closed_form_weights,
)


def _summarize_scores(per_task: Dict[str, Dict[str, float]], exp_accs: Optional[Dict[str, float]] = None) -> dict:
    accs = [per_task[t]["acc"] for t in TASKS_3]
    out = {
        "per_task": per_task,
        "avg_acc": sum(accs) / float(len(accs)),
        "min_acc": min(accs),
    }
    if exp_accs is not None:
        norm_accs = [100.0 * per_task[t]["acc"] / max(exp_accs[t], 1e-6) for t in TASKS_3]
        out["avg_norm_acc"] = sum(norm_accs) / float(len(norm_accs))
        out["min_norm_acc"] = min(norm_accs)
    return out


class _SliceLoader:
    def __init__(self, batches):
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)


def ties_merge_deltas(
    exp_dW1: torch.Tensor,
    exp_db1: torch.Tensor,
    exp_dW2: torch.Tensor,
    exp_db2: torch.Tensor,
    top_k_frac: float = 0.20,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standard TIES-Merging over [T, ...] task vectors: Trim top-k, Elect sign, Disjoint mean."""
    def _ties_tensor(tv: torch.Tensor) -> torch.Tensor:
        T = tv.shape[0]
        flat = tv.reshape(T, -1)
        k = max(1, int(round(top_k_frac * flat.shape[1])))
        trimmed = torch.zeros_like(flat)
        for t in range(T):
            vals = flat[t].abs()
            thresh = torch.topk(vals, k, sorted=False).values.min()
            mask = vals >= thresh
            trimmed[t] = flat[t] * mask.float()
        mass = trimmed.sum(dim=0)
        elected = torch.where(mass >= 0, 1.0, -1.0)
        keep = (trimmed * elected.unsqueeze(0)) > 0
        cnt = keep.sum(dim=0).clamp_min(1.0)
        merged = scale * (trimmed * keep.float()).sum(dim=0) / cnt
        return merged.view(tv.shape[1:])

    return (
        _ties_tensor(exp_dW1),
        _ties_tensor(exp_db1),
        _ties_tensor(exp_dW2),
        _ties_tensor(exp_db2),
    )


@torch.no_grad()
def verify_export_agreement(
    wrapper: FrozenCLIPMLPWrapper,
    heads: Dict[str, object],
    eval_loaders: Dict[str, object],
    dW1_m: torch.Tensor,
    db1_m: torch.Tensor,
    dW2_m: torch.Tensor,
    db2_m: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float]:
    """Compare split-branch FP32 vs W0 + dW_merge explicitly summed FP32 across all eval images."""
    total_n = 0
    total_agree = 0
    max_logit_diff = 0.0
    for task in TASKS_3:
        head = heads[task]
        for imgs, _ in eval_loaders[task]:
            imgs = imgs.to(device)
            f_split = wrapper(imgs, dW1_m, db1_m, dW2_m, db2_m, use_bf16=False)
            f_merged = wrapper.forward_merged_fp32(imgs, dW1_m, db1_m, dW2_m, db2_m)
            l_split = head(f_split)
            l_merged = head(f_merged)
            max_logit_diff = max(max_logit_diff, float((l_split - l_merged).abs().max().item()))
            p_split = l_split.argmax(dim=-1)
            p_merged = l_merged.argmax(dim=-1)
            total_agree += int((p_split == p_merged).sum().item())
            total_n += int(imgs.shape[0])
    return float(total_agree) / float(max(1, total_n)), max_logit_diff


def eval_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--phase0_dir", type=str, default="/root/autodl-tmp/mhron_v40/phase0")
    parser.add_argument("--beta_conf", type=float, default=0.5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip_g5", action="store_true")
    args = parser.parse_args()

    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ledgers = torch.load(os.path.join(args.run_dir, "ledgers.pt"), map_location="cpu", weights_only=False)
    cache = torch.load(os.path.join(args.phase0_dir, "offline_cache.pt"), map_location="cpu", weights_only=False)
    geom = ledgers["args"]["geometry"]

    enc, heads = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, tuple(cache["block_indices"])).to(device)
    val_ds = load_val_datasets(enc.val_preprocess, TASKS_3, batch_size=64, num_workers=4)
    eval_loaders = {}
    for task in TASKS_3:
        if args.smoke:
            eval_loaders[task] = _SliceLoader(list(itertools.islice(val_ds[task].test_loader, 2)))
        else:
            eval_loaders[task] = val_ds[task].test_loader

    base = wrapper.get_base_mlp_params(device=device)
    W1_0, b1_0, W2_0, b2_0, ls2 = base["W1"], base["b1"], base["W2"], base["b2"], base["ls2"]
    R0_tilde = torch.cat([W1_0, b1_0.unsqueeze(-1)], dim=-1)
    w0_raw = W2_0
    w0_eff = W2_0.permute(0, 2, 1) * ls2.unsqueeze(1)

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
    dw_eff = exp_dW2.permute(0, 1, 3, 2) * ls2.unsqueeze(0).unsqueeze(2)

    T, L = len(TASKS_3), len(cache["block_indices"])
    res_dW1 = cache["res_dW1"].float().to(device)
    res_db1 = cache["res_db1"].float().to(device)
    res_dW2 = cache["res_dW2"].float().to(device)
    dc_db2 = cache["dc_db2"].float().to(device)
    act_dW1 = exp_dW1 - res_dW1
    act_db1 = exp_db1 - res_db1
    act_dW2 = exp_dW2 - res_dW2
    dR_flat = torch.cat([act_dW1, act_db1.unsqueeze(-1)], dim=-1).reshape(T, L * 3072, 769)
    dW_out_flat = act_dW2.permute(0, 1, 3, 2).reshape(T, L * 3072, 768)

    A_fp = cache["A_fp"].float().to(device)
    B_fp_bf16 = cache["B_fp"].to(device)
    f_bar_out = cache["f_bar_out"].to(device)
    act_mask = cache["act_mask"].to(device)
    A_rms = (
        ledgers["A_rms"].to(device)
        if "A_rms" in ledgers
        else torch.sqrt((A_fp[act_mask] ** 2).mean(dim=0)).clamp_min(1e-3)
    )
    A_fp = A_fp / A_rms
    eta_flat = cache["eta_flat"].float().to(device)

    r_u_ckpt = int(ledgers["models"]["clt"]["V_ball_in"].shape[-1])
    projector = PartialParityProjector(geometry=geom).to(device)
    engine = CausalBallEngine(geometry=geom).to(device)
    clt = TwoTierSharedCLT(num_tasks=T, num_layers=L, u_per_layer=48, r_u=r_u_ckpt, state_dim=64).to(device)
    drw = FactorizedFullRankDRW(cache["V_in_list"], cache["V_out_list"], num_balls=engine.U).to(device)
    projector.load_state_dict(ledgers["models"]["projector"])
    engine.load_state_dict(ledgers["models"]["engine"])
    clt.load_state_dict(ledgers["models"]["clt"])
    drw.load_state_dict(ledgers["models"]["drw"])
    for m in (projector, engine, clt, drw):
        m.eval()

    with torch.no_grad():
        z_pts = project_all_points(projector, A_fp, B_fp_bf16)
        assign = engine.forward_assign(z_pts, act_mask, eval_mode=True)
        assign["slot_dispersion"] = engine.compute_slot_dispersion(z_pts, eta_flat, act_mask)
        S, flux, polarity = clt.compute_states(
            assign["edge_t"], assign["edge_p"], assign["edge_u"], assign["edge_a"],
            eta_flat, dR_flat, dW_out_flat, f_bar_out, engine.neuron_slot,
        )
        M_eval = clt.get_hard_concrete_gates(engine.birth_slot, eval_mode=True)
        mods = clt.gamma_mod(S).view(T, engine.U, L, 1 + clt.r_u)
        alphas, gammas = mods[..., 0], mods[..., 1:]

        # === GATE G1: Layer Activation FVU (3-domain balanced + DTD256 log), S=0, Random Scaling, Single-Task Writeback ===
        n_sh_eval = 48 if args.smoke else 256
        dom_sh_cpu = cache["dom_sh"]
        per_dom_ev = max(1, (n_sh_eval + T - 1) // T)
        bal_sh_idx = torch.cat([torch.where(dom_sh_cpu == t)[0][:per_dom_ev] for t in range(T)])[:n_sh_eval]
        h_sh = [cache["H0_mid"][l][bal_sh_idx].float().to(device) for l in range(L - 1)] + [
            cache["H0_last"][bal_sh_idx].float().to(device)
        ]
        out_sh = clt.forward_activations(h_sh, S, engine.birth_slot, engine.tier, eval_mode=True)
        mse_sum, var_sum = 0.0, 0.0
        per_layer_fvu_and_enc = []
        for l in range(L):
            h_l = h_sh[l]
            fb_l = out_sh["f_by_birth"][l]
            fire_rate_l = float((fb_l > 0).float().mean().item())
            dead_enc_l = int(((fb_l > 0).sum(dim=(0, 1)) == 0).sum().item())
            gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l]].mlp.gelu
            a0 = gelu_fn(F.linear(h_l, W1_0[l], b1_0[l]))
            ms_l, vs_l = 0.0, 0.0
            task_fvu_l = {}
            for t in range(T):
                at = gelu_fn(F.linear(h_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                tgt = (at - a0) @ w0_eff[l] + at @ (act_dW2[t, l].t() * ls2[l].unsqueeze(0))
                pred = out_sh["persist_out"][l][t] + out_sh["t1_out"][l][t] + out_sh["t2_out"][l][t]
                ms_t = float(((pred - tgt) ** 2).sum().item())
                vs_t = float((tgt ** 2).sum().item())
                ms_l += ms_t
                vs_l += vs_t
                task_fvu_l[TASKS_3[t]] = ms_t / max(vs_t, 1e-12)
            mse_sum += ms_l
            var_sum += vs_l
            per_layer_fvu_and_enc.append({
                "layer": f"B{l + 5}",
                "fvu": ms_l / max(vs_l, 1e-12),
                "per_task_fvu": task_fvu_l,
                "fire_rate": fire_rate_l,
                "dead_enc": dead_enc_l,
                "total_enc": int(fb_l.shape[-1]),
            })
        fvu_shared = mse_sum / max(var_sum, 1e-12)

        h_sh_dtd = [cache["H0_mid"][l][:n_sh_eval].float().to(device) for l in range(L - 1)] + [
            cache["H0_last"][:n_sh_eval].float().to(device)
        ]
        out_sh_dtd = clt.forward_activations(h_sh_dtd, S, engine.birth_slot, engine.tier, eval_mode=True)
        ms_d, vs_d = 0.0, 0.0
        for l in range(L):
            h_l = h_sh_dtd[l]
            gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l]].mlp.gelu
            a0 = gelu_fn(F.linear(h_l, W1_0[l], b1_0[l]))
            for t in range(T):
                at = gelu_fn(F.linear(h_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                tgt = (at - a0) @ w0_eff[l] + at @ (act_dW2[t, l].t() * ls2[l].unsqueeze(0))
                pred = out_sh_dtd["persist_out"][l][t] + out_sh_dtd["t1_out"][l][t] + out_sh_dtd["t2_out"][l][t]
                ms_d += float(((pred - tgt) ** 2).sum().item())
                vs_d += float((tgt ** 2).sum().item())
        fvu_shared_dtd256 = ms_d / max(vs_d, 1e-12)

        z_dW1, z_db1, z_dW2 = drw.forward_decode(
            torch.zeros_like(S), assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"], assign["edge_a"], assign["edge_subphase"], R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=assign["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
        )
        zero_s_err = max(float(z_dW1.abs().max().item()), float(z_db1.abs().max().item()), float(z_dW2.abs().max().item()))

        # Random scaling QuickGELU writeback check (5 seeds): real MLP vs exact ball-tuple linear sum AND vs CLT
        n_fold_eval = 24 if args.smoke else 96
        per_dom_f = max(1, (n_fold_eval + T - 1) // T)
        bal_fold_idx = torch.cat([torch.where(dom_sh_cpu == t)[0][:per_dom_f] for t in range(T)])[:n_fold_eval]
        h_fold = [cache["H0_mid"][l][bal_fold_idx].float().to(device) for l in range(L - 1)] + [
            cache["H0_last"][bal_fold_idx].float().to(device)
        ]
        # Precompute normalized per-neuron attribution a_norm = a / sum_u a for exact ball-tuple linear sum
        tp_idx_all = assign["edge_t"] * (L * 3072) + assign["edge_p"]
        a_sum_all = torch.zeros((T * L * 3072,), dtype=torch.float32, device=device)
        a_sum_all.index_add_(0, tp_idx_all, assign["edge_a"])
        a_norm_edge = assign["edge_a"] / a_sum_all[tp_idx_all].clamp_min(1e-12)
        edge_slot_ev = engine.neuron_slot[assign["edge_p"]]

        rand_tuple_errs, rand_clt_errs = [], []
        gen_fold = torch.Generator(device=device).manual_seed(1234)
        for _ in range(5):
            lam = torch.empty((engine.U,), device=device).uniform_(0.0, 1.5, generator=gen_fold)
            dW1_l, db1_l, dW2_l = drw.forward_decode(
                S, assign["edge_t"], assign["edge_p"], assign["edge_u"],
                assign["edge_a"], assign["edge_a"], assign["edge_subphase"], R0_tilde, w0_raw, engine.neuron_slot,
                lambda_u=lam, edge_a_base=assign["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
            )
            num_tup, den_tup = 0.0, 0.0
            num_r, den_r = 0.0, 0.0
            # Effective per-neuron lambda_bar = sum_u lam[u] * a_norm_edge
            lam_bar = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
            lam_bar.view(-1).index_add_(0, tp_idx_all, lam[assign["edge_u"]] * a_norm_edge)

            for t in range(T):
                out_c = clt_forward_task(
                    clt, h_fold, M_eval[t], alphas[t], gammas[t], engine.birth_slot, engine.tier, lambda_u=lam
                )
                for l in range(L):
                    y_real = wrapper.local_rw_delta_layer(
                        l, h_fold[l], dW1_l[t, l], db1_l[t, l], dW2_l[t, l], torch.zeros(768, device=device)
                    )
                    # Exact linear combination sum_u lam_u * F_{t,l,u}^{tuple}(h)
                    h_l = h_fold[l]
                    gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[l]].mlp.gelu
                    a0 = gelu_fn(F.linear(h_l, W1_0[l], b1_0[l]))
                    at = gelu_fn(F.linear(h_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                    w_l = lam_bar[t, l].view(1, 1, 3072)
                    y_tup_lin = ((at - a0) * w_l) @ w0_eff[l] + (at * w_l) @ (act_dW2[t, l].t() * ls2[l].unsqueeze(0))
                    num_tup += float(((y_real - y_tup_lin) ** 2).sum().item())
                    den_tup += float((y_tup_lin ** 2).sum().item())

                    y_clt = out_c["persist_out"][l] + out_c["t1_out"][l] + out_c["t2_out"][l]
                    num_r += float(((y_real - y_clt) ** 2).sum().item())
                    den_r += float((y_clt ** 2).sum().item())
            rand_tuple_errs.append((num_tup / max(den_tup, 1e-12)) ** 0.5)
            rand_clt_errs.append((num_r / max(den_r, 1e-12)) ** 0.5)
        rand_fold_rel_err = max(rand_tuple_errs)
        rand_fold_clt_err = max(rand_clt_errs)

        dW1_hat, db1_hat, dW2_hat = drw.forward_decode(
            S, assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"], assign["edge_a"], assign["edge_subphase"], R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=assign["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
        )

    # Single-task Expert & Write-back Val Accuracy (FP32, TF32 off)
    expert_res, writeback_res, zeroshot_res = {}, {}, {}
    for t_idx, task in enumerate(TASKS_3):
        if not args.skip_g5:
            zeroshot_res[task] = evaluate_task(wrapper, heads[task], eval_loaders[task], device, use_bf16=False)
        expert_res[task] = evaluate_task(
            wrapper, heads[task], eval_loaders[task], device,
            exp_dW1[t_idx], exp_db1[t_idx], exp_dW2[t_idx], exp_db2[t_idx], use_bf16=False,
        )
        writeback_res[task] = evaluate_task(
            wrapper, heads[task], eval_loaders[task], device,
            dW1_hat[t_idx] + res_dW1[t_idx],
            db1_hat[t_idx] + res_db1[t_idx],
            dW2_hat[t_idx] + res_dW2[t_idx],
            dc_db2[t_idx],
            use_bf16=False,
        )
    exp_accs = {t: expert_res[t]["acc"] for t in TASKS_3}
    wb_drop_pp = {t: expert_res[t]["acc"] - writeback_res[t]["acc"] for t in TASKS_3}

    gate_g1 = {
        "fvu_shared": fvu_shared,
        "fvu_shared_dtd256": fvu_shared_dtd256,
        "zero_s_err": zero_s_err,
        "rand_fold_rel_err_max5": rand_fold_rel_err,
        "rand_fold_clt_rel_err_max5": rand_fold_clt_err,
        "writeback_drop_pp": wb_drop_pp,
        "max_writeback_drop_pp": max(wb_drop_pp.values()),
        "pass": (
            fvu_shared <= 0.05
            and zero_s_err == 0.0
            and rand_fold_rel_err <= 0.03
            and max(wb_drop_pp.values()) < 1.0
        ),
    }
    print(f"[Gate-G1] FVU={fvu_shared:.4f}(dtd={fvu_shared_dtd256:.4f}) S=0_err={zero_s_err:.1e} RandFold={rand_fold_rel_err:.4f} (CLT={rand_fold_clt_err:.4f}) max_drop={max(wb_drop_pp.values()):.2f}pp -> PASS={gate_g1['pass']}")

    # === GATE G3: Live L2, L4, Shadow Cone Transitivity, No NaN/Collapse ===
    with torch.no_grad():
        rt = ledgers["RegionTable"]
        u_l2 = rt["u_l2"].to(device)
        v_l2 = rt["v_l2"].to(device)
        U = engine.U
        reach = torch.zeros((U, U), dtype=torch.bool, device=device)
        if u_l2.numel() > 0:
            reach[u_l2, v_l2] = True
            for _ in range(L):
                reach = reach | ((reach.float() @ reach.float()) > 0)
        u_tc, v_tc = torch.where(reach)
        if u_tc.numel() > 0:
            c_tc = engine.ball_in_cone_margin_and_loss(
                u_tc, v_tc, assign["u_centers"], assign["rho_u"], m_r=0.0, m_ang=0.0
            )
            viol_mask = c_tc["loss_cone"] > 1e-4
            trans_viol_rate = float(viol_mask.float().mean().item())
        else:
            trans_viol_rate = 0.0

        nan_cnt = int(
            torch.isnan(assign["u_centers"]).sum().item()
            + torch.isnan(assign["rho_u"]).sum().item()
            + torch.isnan(S).sum().item()
            + torch.isnan(assign["slot_dispersion"]).sum().item()
        )
        min_rho = float(assign["rho_u"].min().item())
    gate_g3 = {
        "n_l2": int(rt["n_l2"]),
        "n_root_l4": int(rt["n_root"]),
        "max_drop": float(rt["max_drop"]),
        "max_keep0": float(rt["max_keep0"]),
        "n_transitive_pairs": int(u_tc.numel()),
        "cone_transitivity_violation_rate": trans_viol_rate,
        "min_rho": min_rho,
        "nan_inf_count": nan_cnt,
        "pass": (
            int(rt["n_l2"]) > 0
            and int(rt["n_root"]) > 0
            and trans_viol_rate == 0.0
            and min_rho >= 0.08
            and nan_cnt == 0
        ),
    }
    print(f"[Gate-G3] L2={gate_g3['n_l2']} (max_drop={gate_g3['max_drop']:.2f}) L4={gate_g3['n_root_l4']} (max_keep0={gate_g3['max_keep0']:.2f}) trans_viol={trans_viol_rate:.4f} min_rho={min_rho:.3f} -> PASS={gate_g3['pass']}")

    # === GATE G4: DTD+Cars 2/3 Shared T1 Ball Physical Intervention + DTD vs MNIST T2 Audit ===
    act_tu = flux > 1e-4
    same_pol_01 = (polarity[0] * polarity[1]) > 0
    meds = torch.stack([
        flux[t][act_tu[t]].median() if bool(act_tu[t].any().item()) else flux[t].median()
        for t in range(T)
    ]).view(T, 1).clamp_min(1e-8)
    rel_flux = flux / meds
    sh_01_mask = (
        act_tu[0]
        & act_tu[1]
        & (rel_flux[0] >= 0.25)
        & (rel_flux[1] >= 0.25)
        & same_pol_01
        & (rel_flux[2] < 0.40 * 0.5 * (rel_flux[0] + rel_flux[1]))
    )
    if not bool(sh_01_mask.any().item()):
        sh_01_mask = act_tu[0] & act_tu[1] & same_pol_01 & ((~act_tu[2]) | (rel_flux[2] < 0.55 * 0.5 * (rel_flux[0] + rel_flux[1])))
    if not bool(sh_01_mask.any().item()):
        sh_01_mask = act_tu[0] & act_tu[1] & same_pol_01
    shared_01_idx = torch.where(sh_01_mask)[0]

    S_g4 = S.clone()
    S_g4[:, shared_01_idx] = 0.0
    with torch.no_grad():
        dW1_clean, db1_clean, dW2_clean = drw.forward_decode(
            S, assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"], assign["edge_a"], assign["edge_subphase"], R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=assign["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
        )
        dW1_g4, db1_g4, dW2_g4 = drw.forward_decode(
            S_g4, assign["edge_t"], assign["edge_p"], assign["edge_u"],
            assign["edge_a"], assign["edge_a"], assign["edge_subphase"], R0_tilde, w0_raw, engine.neuron_slot,
            edge_a_base=assign["edge_a"], act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
        )
    g4_abl_res = {}
    for t_idx, task in enumerate(TASKS_3):
        c_dW1 = dW1_clean[t_idx] + res_dW1[t_idx]
        c_db1 = db1_clean[t_idx] + res_db1[t_idx]
        c_dW2 = dW2_clean[t_idx] + res_dW2[t_idx]
        a_dW1 = dW1_g4[t_idx] + res_dW1[t_idx]
        a_db1 = db1_g4[t_idx] + res_db1[t_idx]
        a_dW2 = dW2_g4[t_idx] + res_dW2[t_idx]
        res_t = evaluate_task(
            wrapper, heads[task], eval_loaders[task], device,
            a_dW1, a_db1, a_dW2, dc_db2[t_idx], use_bf16=False,
        )
        kl_sum = 0.0
        diff_sq_sum = 0.0
        clean_sq_sum = 0.0
        total_n = 0
        head = heads[task]
        with torch.no_grad():
            for imgs, _ in eval_loaders[task]:
                imgs = imgs.to(device)
                feats_clean = wrapper(imgs, c_dW1, c_db1, c_dW2, dc_db2[t_idx], use_bf16=False)
                feats_abl = wrapper(imgs, a_dW1, a_db1, a_dW2, dc_db2[t_idx], use_bf16=False)
                logits_clean = head(feats_clean)
                logits_abl = head(feats_abl)
                kl_sum += float(
                    F.kl_div(
                        F.log_softmax(logits_abl, dim=-1),
                        F.softmax(logits_clean, dim=-1),
                        reduction="sum",
                    ).item()
                )
                diff_sq_sum += float((feats_abl - feats_clean).pow(2).sum().item())
                clean_sq_sum += float(feats_clean.pow(2).sum().item())
                total_n += int(imgs.shape[0])
        kl_val = kl_sum / float(max(1, total_n))
        drift_val = (diff_sq_sum ** 0.5) / max(clean_sq_sum ** 0.5, 1e-12)
        g4_abl_res[task] = {
            "acc": res_t["acc"],
            "ce": res_t["ce"],
            "delta_acc_pp": res_t["acc"] - writeback_res[task]["acc"],
            "delta_ce": res_t["ce"] - writeback_res[task]["ce"],
            "kl_to_clean": kl_val,
            "feat_rel_drift": drift_val,
        }
    t2_dtd_mnist = int((act_tu[0] & act_tu[2] & ((polarity[0] * polarity[2]) < 0)).sum().item())
    t1_dtd_mnist = int((act_tu[0] & act_tu[2] & ((polarity[0] * polarity[2]) > 0)).sum().item())
    gate_g4 = {
        "n_shared_dtd_cars_ablated": int(shared_01_idx.numel()),
        "ablation_effects": g4_abl_res,
        "t2_conflict_dtd_mnist": t2_dtd_mnist,
        "t1_compat_dtd_mnist": t1_dtd_mnist,
        "pass": (
            int(shared_01_idx.numel()) > 0
            and t2_dtd_mnist > 0
            and g4_abl_res["DTD"]["feat_rel_drift"] >= 0.10
            and g4_abl_res["Cars"]["feat_rel_drift"] >= 0.10
            and g4_abl_res["MNIST"]["feat_rel_drift"] < 0.50 * min(g4_abl_res["DTD"]["feat_rel_drift"], g4_abl_res["Cars"]["feat_rel_drift"])
            and g4_abl_res["DTD"]["kl_to_clean"] >= 0.01
            and g4_abl_res["Cars"]["kl_to_clean"] >= 0.01
            and g4_abl_res["MNIST"]["kl_to_clean"] < 0.25 * min(g4_abl_res["DTD"]["kl_to_clean"], g4_abl_res["Cars"]["kl_to_clean"])
        ),
    }
    print(
        f"[Gate-G4] ablated={gate_g4['n_shared_dtd_cars_ablated']} | "
        f"KL(DTD)={g4_abl_res['DTD']['kl_to_clean']:.4f} KL(Cars)={g4_abl_res['Cars']['kl_to_clean']:.4f} "
        f"KL(MNIST)={g4_abl_res['MNIST']['kl_to_clean']:.4f} | "
        f"dCE(DTD)={g4_abl_res['DTD']['delta_ce']:+.3f} dCE(Cars)={g4_abl_res['Cars']['delta_ce']:+.3f} "
        f"dCE(MNIST)={g4_abl_res['MNIST']['delta_ce']:+.3f} | T2(DTD,MNIST)={t2_dtd_mnist}"
    )

    # === 4-Ledger Structure Audit (Regions, Evolution Graph, Task Sharing, Microscopic Slots) ===
    with torch.no_grad():
        act_u_all = flux.sum(dim=0) > 1e-4
        birth_b = engine.birth_slot
        tier_b = engine.tier
        r_u_now = torch.sqrt(
            (assign["u_centers"] ** 2).sum(dim=-1) if geom != "lorentz"
            else torch.acosh(torch.sqrt(1.0 + (assign["u_centers"] ** 2).sum(dim=-1)).clamp_min(1.0)) ** 2
        )
        # Exact geodesic radius to origin matches CausalBallEngine.get_balls()
        _, r_u_exact, rho_u_exact, _, _ = engine.get_balls()

        alive_per_layer = {f"B{l + 5}": int((act_u_all & (birth_b == l)).sum().item()) for l in range(L)}
        alive_t1_per_layer = {f"B{l + 5}": int((act_u_all & (birth_b == l) & (tier_b == 1)).sum().item()) for l in range(L)}
        alive_t2_per_layer = {f"B{l + 5}": int((act_u_all & (birth_b == l) & (tier_b == 2)).sum().item()) for l in range(L)}
        cov_frac_eval = 1.0 - float(assign["orphan_mask"][act_mask].float().mean().item())

        # Part 2: L1 persistence + L2 cone edges + L3 ports + L4 roots
        pers_spans: List[int] = []
        pers_by_birth = {f"B{l + 5}": 0 for l in range(L - 1)}
        for u_i in torch.where(act_u_all & (birth_b < L - 1))[0].tolist():
            l0_i = int(birth_b[u_i].item())
            m_later = M_eval[:, l0_i + 1 :, u_i].max(dim=0).values >= 0.25
            if bool(m_later.any().item()):
                later_rel = torch.where(m_later)[0]
                span = int(later_rel[-1].item()) + 1
                pers_spans.append(span)
                pers_by_birth[f"B{l0_i + 5}"] += 1

        l2_edges_detail = []
        if u_l2.numel() > 0:
            c_l2 = engine.ball_in_cone_margin_and_loss(
                u_l2, v_l2, assign["u_centers"], rho_u_exact, m_r=0.0, m_ang=0.0
            )
            for k_e in range(int(u_l2.numel())):
                u_e, v_e = int(u_l2[k_e].item()), int(v_l2[k_e].item())
                l2_edges_detail.append({
                    "u": u_e,
                    "v": v_e,
                    "birth_u": f"B{int(birth_b[u_e].item()) + 5}",
                    "birth_v": f"B{int(birth_b[v_e].item()) + 5}",
                    "r_u": float(r_u_exact[u_e].item()),
                    "r_v": float(r_u_exact[v_e].item()),
                    "rho_u": float(rho_u_exact[u_e].item()),
                    "rho_v": float(rho_u_exact[v_e].item()),
                    "d_uv": float(c_l2["d_uv"][k_e].item()),
                    "xi": float(c_l2["xi"][k_e].item()),
                    "alpha_ball": float(c_l2["alpha_ball"][k_e].item()),
                    "omega": float(c_l2["omega"][k_e].item()),
                    "loss_cone": float(c_l2["loss_cone"][k_e].item()),
                })

        u_l3_t = rt["u_l3"]
        v_l3_t = rt["v_l3"]
        l3_pair_cnts: Dict[str, int] = {}
        for u3, v3 in zip(u_l3_t.tolist(), v_l3_t.tolist()):
            k3 = f"B{int(birth_b[u3].item()) + 5}->B{int(birth_b[v3].item()) + 5}"
            l3_pair_cnts[k3] = l3_pair_cnts.get(k3, 0) + 1
        top_l3_pairs = sorted(l3_pair_cnts.items(), key=lambda kv: -kv[1])[:10]

        root_m = rt["root_mask"].to(device)
        root_per_layer = {f"B{l + 5}": int((root_m & (birth_b == l)).sum().item()) for l in range(L)}

        # Part 3: Lateral sharing & polarity differentiation
        def _lateral_breakdown(m_tu: torch.Tensor) -> dict:
            m0, m1, m2 = m_tu[0] & act_u_all, m_tu[1] & act_u_all, m_tu[2] & act_u_all
            def _split_pol(mask_u: torch.Tensor, tasks_sub: Sequence[int]) -> dict:
                idxs = torch.where(mask_u)[0].tolist()
                n_tot = len(idxs)
                n_t1, n_t2 = 0, 0
                for u_k in idxs:
                    p_sub = polarity[list(tasks_sub), u_k]
                    if bool((p_sub >= 0).all().item()) or bool((p_sub <= 0).all().item()):
                        n_t1 += 1
                    else:
                        n_t2 += 1
                return {"total": n_tot, "T1_compat": n_t1, "T2_conflict": n_t2}

            return {
                "all_3_tasks": _split_pol(m0 & m1 & m2, [0, 1, 2]),
                "only_2_tasks": {
                    "DTD_Cars": _split_pol(m0 & m1 & (~m2), [0, 1]),
                    "DTD_MNIST": _split_pol(m0 & (~m1) & m2, [0, 2]),
                    "Cars_MNIST": _split_pol((~m0) & m1 & m2, [1, 2]),
                },
                "only_1_task": {
                    "DTD_only": int((m0 & (~m1) & (~m2)).sum().item()),
                    "Cars_only": int(((~m0) & m1 & (~m2)).sum().item()),
                    "MNIST_only": int(((~m0) & (~m1) & m2).sum().item()),
                },
                "pairwise_inclusive": {
                    "DTD_Cars": _split_pol(m0 & m1, [0, 1]),
                    "DTD_MNIST": _split_pol(m0 & m2, [0, 2]),
                    "Cars_MNIST": _split_pol(m1 & m2, [1, 2]),
                },
            }

        sig_tu = act_tu & (rel_flux >= 0.20)
        lateral_summary = {
            "flux_gt_1e4": _lateral_breakdown(act_tu),
            "rel_flux_ge_020": _lateral_breakdown(sig_tu),
        }

        # Part 4: Microscopic neuron cross-ID clustering & physical slot dispersion
        et_all = assign["edge_t"]
        ep_all = assign["edge_p"]
        eu_all = assign["edge_u"]
        ea_all = assign["edge_a"]

        def _inspect_ball_list(cand_idx: torch.Tensor) -> List[dict]:
            out_b = []
            for u_b in cand_idx.tolist():
                task_neurons = {}
                id_sets = []
                for t_i, t_name in enumerate(TASKS_3):
                    m_tu = (et_all == t_i) & (eu_all == u_b)
                    ps = ep_all[m_tu]
                    id_sets.append(set(ps.tolist()))
                    if ps.numel() > 0:
                        ws = ea_all[m_tu] * eta_flat[t_i, ps]
                        ord_idx = torch.argsort(ws, descending=True)[:5]
                        top5 = [
                            {
                                "layer": f"B{int(ps[j].item() // 3072) + 5}",
                                "phys_id": int(ps[j].item()),
                                "local_id": int(ps[j].item() % 3072),
                                "a": float(ea_all[m_tu][j].item()),
                                "eta": float(eta_flat[t_i, ps[j]].item()),
                            }
                            for j in ord_idx.tolist()
                        ]
                    else:
                        top5 = []
                    task_neurons[t_name] = {"n_neurons": int(ps.numel()), "top5": top5}

                def _jacc(sa: set, sb: set) -> float:
                    un = len(sa | sb)
                    return float(len(sa & sb)) / float(un) if un > 0 else 0.0

                out_b.append({
                    "u": int(u_b),
                    "birth_layer": f"B{int(birth_b[u_b].item()) + 5}",
                    "r_u": float(r_u_exact[u_b].item()),
                    "rho_u": float(rho_u_exact[u_b].item()),
                    "flux": [float(flux[t_i, u_b].item()) for t_i in range(T)],
                    "polarity": [float(polarity[t_i, u_b].item()) for t_i in range(T)],
                    "tasks": task_neurons,
                    "phys_id_jaccard": {
                        "DTD_Cars": _jacc(id_sets[0], id_sets[1]),
                        "DTD_MNIST": _jacc(id_sets[0], id_sets[2]),
                        "Cars_MNIST": _jacc(id_sets[1], id_sets[2]),
                    },
                })
            return out_b

        cand_01 = torch.where(sh_01_mask)[0]
        if cand_01.numel() > 0:
            cand_01 = cand_01[torch.argsort((flux[0, cand_01] + flux[1, cand_01]), descending=True)[:5]]
        cand_strict_01 = torch.where(
            act_tu[0] & act_tu[1] & (rel_flux[0] >= 0.20) & (rel_flux[1] >= 0.20) & (rel_flux[2] < 0.20)
        )[0]
        if cand_strict_01.numel() > 0:
            cand_strict_01 = cand_strict_01[
                torch.argsort((flux[0, cand_strict_01] + flux[1, cand_strict_01]), descending=True)[:5]
            ]
        cand_3 = torch.where(act_tu[0] & act_tu[1] & act_tu[2])[0]
        if cand_3.numel() > 0:
            cand_3 = cand_3[torch.argsort(flux[:, cand_3].sum(dim=0), descending=True)[:3]]

        sdisp = assign["slot_dispersion"]
        any_act_slot = act_mask.any(dim=0)
        multi_task_slot = act_mask.sum(dim=0) >= 2

        def _disp_stats(m_slot: torch.Tensor) -> dict:
            vals = sdisp[m_slot]
            if vals.numel() == 0:
                return {"count": 0}
            qs = torch.quantile(vals, torch.tensor([0.50, 0.75, 0.90, 0.95, 0.99], device=vals.device))
            return {
                "count": int(vals.numel()),
                "min": float(vals.min().item()),
                "p50": float(qs[0].item()),
                "p75": float(qs[1].item()),
                "p90": float(qs[2].item()),
                "p95": float(qs[3].item()),
                "p99": float(qs[4].item()),
                "max": float(vals.max().item()),
                "mean": float(vals.mean().item()),
                "frac_gt_010": float((vals > 0.10).float().mean().item()),
                "frac_gt_030": float((vals > 0.30).float().mean().item()),
            }

        per_layer_disp_multi = {}
        for l in range(L):
            m_lm = multi_task_slot[l * 3072 : (l + 1) * 3072]
            v_lm = sdisp[l * 3072 : (l + 1) * 3072][m_lm]
            per_layer_disp_multi[f"B{l + 5}"] = float(v_lm.mean().item()) if v_lm.numel() > 0 else 0.0

        structure_audit = {
            "part1_survival_and_losslessness": {
                "n_alive_balls": int(act_u_all.sum().item()),
                "total_balls": int(engine.U),
                "alive_per_layer": alive_per_layer,
                "alive_t1_per_layer": alive_t1_per_layer,
                "alive_t2_per_layer": alive_t2_per_layer,
                "coverage_frac": cov_frac_eval,
                "n_nnz_edges": int(assign["edge_a"].numel()),
                "fvu_shared": fvu_shared,
                "per_layer_fvu_and_enc": per_layer_fvu_and_enc,
                "zero_s_err": zero_s_err,
                "rand_fold_rel_err_max5": rand_fold_rel_err,
                "expert_acc": exp_accs,
                "writeback_acc": {t: writeback_res[t]["acc"] for t in TASKS_3},
                "writeback_drop_pp": wb_drop_pp,
            },
            "part2_longitudinal_evolution": {
                "birth_per_layer": alive_per_layer,
                "L1_persistence": {
                    "n_persisting_balls": len(pers_spans),
                    "per_birth_layer_persisting": pers_by_birth,
                    "mean_span": (sum(pers_spans) / float(len(pers_spans))) if pers_spans else 0.0,
                    "max_span": max(pers_spans) if pers_spans else 0,
                },
                "L2_cone_edges": l2_edges_detail,
                "n_l2": int(rt["n_l2"]),
                "n_transitive_pairs": int(u_tc.numel()),
                "cone_transitivity_violation_rate": trans_viol_rate,
                "min_rho": min_rho,
                "L3_port_edges": {"n_l3": int(u_l3_t.numel()), "top_layer_pairs": top_l3_pairs},
                "L4_independent_roots": {
                    "n_root_l4": int(rt["n_root"]),
                    "root_per_layer": root_per_layer,
                    "max_keep0": float(rt["max_keep0"]),
                },
            },
            "part3_lateral_sharing": lateral_summary,
            "part4_microscopic_clustering": {
                "sample_dtd_cars_2of3_balls": _inspect_ball_list(cand_01),
                "sample_strict_dtd_cars_2of3_balls": _inspect_ball_list(cand_strict_01),
                "sample_all_3of3_balls": _inspect_ball_list(cand_3),
                "slot_dispersion": {
                    "all_active_slots": _disp_stats(any_act_slot),
                    "multi_task_slots_ge2": _disp_stats(multi_task_slot),
                    "per_layer_mean_multi": per_layer_disp_multi,
                },
            },
        }
        print(f"[Struct-1] alive={structure_audit['part1_survival_and_losslessness']['n_alive_balls']}/384 cov={cov_frac_eval:.4f} per_layer={list(alive_per_layer.values())}")
        print(f"[Struct-2] L1_pers={len(pers_spans)} L2={int(rt['n_l2'])}(trans_viol={trans_viol_rate:.4f}) L3={int(u_l3_t.numel())} L4={int(rt['n_root'])}")
        ls_sig = lateral_summary["rel_flux_ge_020"]
        print(f"[Struct-3 sig>=0.2] 3/3={ls_sig['all_3_tasks']} | 2/3(D+C={ls_sig['only_2_tasks']['DTD_Cars']}, D+M={ls_sig['only_2_tasks']['DTD_MNIST']}, C+M={ls_sig['only_2_tasks']['Cars_MNIST']}) | 1/3={ls_sig['only_1_task']}")
        sd_mt = structure_audit["part4_microscopic_clustering"]["slot_dispersion"]["multi_task_slots_ge2"]
        print(f"[Struct-4] multi_task_slots={sd_mt.get('count',0)} disp_p50={sd_mt.get('p50',0.0):.4f} disp_p95={sd_mt.get('p95',0.0):.4f} frac>0.10={sd_mt.get('frac_gt_010',0.0):.3f}")

    if args.skip_g5:
        report = {
            "geometry": geom,
            "run_dir": args.run_dir,
            "gate_g1": gate_g1,
            "gate_g3": gate_g3,
            "gate_g4": gate_g4,
            "gate_g5": {"skipped": True},
            "structure_audit": structure_audit,
        }
        out_path = os.path.join(args.run_dir, "structure_g1_g4_report.json")
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"=== Saved {out_path} (skip_g5=True) ===")
        return

    # === GATE G5: Stage 3-Lite Deterministic Export vs Baselines ===
    baselines = {
        "zero_shot": _summarize_scores(zeroshot_res, exp_accs),
        "single_task_experts": _summarize_scores(expert_res, exp_accs),
        "single_task_writeback": _summarize_scores(writeback_res, exp_accs),
    }

    for name, s_fac in [("task_arith_1_over_3", 1.0 / 3.0), ("task_arith_0.5", 0.5)]:
        m_w1 = s_fac * exp_dW1.sum(dim=0)
        m_b1 = s_fac * exp_db1.sum(dim=0)
        m_w2 = s_fac * exp_dW2.sum(dim=0)
        m_b2 = s_fac * exp_db2.sum(dim=0)
        per_t = {t: evaluate_task(wrapper, heads[t], eval_loaders[t], device, m_w1, m_b1, m_w2, m_b2, use_bf16=False) for t in TASKS_3}
        baselines[name] = _summarize_scores(per_t, exp_accs)

    for name, s_fac in [("ties_top20_s1.0", 1.0), ("ties_top20_s0.5", 0.5)]:
        m_w1, m_b1, m_w2, m_b2 = ties_merge_deltas(exp_dW1, exp_db1, exp_dW2, exp_db2, top_k_frac=0.20, scale=s_fac)
        per_t = {t: evaluate_task(wrapper, heads[t], eval_loaders[t], device, m_w1, m_b1, m_w2, m_b2, use_bf16=False) for t in TASKS_3}
        baselines[name] = _summarize_scores(per_t, exp_accs)

    stage3_variants = {}
    for beta_tag, b_val in [("stage3_lite_beta0.5", args.beta_conf), ("stage3_lite_beta0.0", 0.0)]:
        with torch.no_grad():
            S_sc, et_s, ep_s, eu_s, ear_s, eaw_s, esub_s, _, _, _, ea_s = stage3_lite_closed_form_weights(
                engine, S, flux, polarity, assign, eta_flat, u_l2, v_l2, beta_conf=b_val, subset_tasks=None
            )
            dW1_m, db1_m, dW2_m = drw.forward_decode(
                S_sc, et_s, ep_s, eu_s, ear_s, eaw_s, esub_s, R0_tilde, w0_raw, engine.neuron_slot,
                edge_a_base=ea_s, act_dR_flat=dR_flat, act_dW_out_flat=dW_out_flat, S_ref=S,
            )
            m_w1 = dW1_m.sum(dim=0) + res_dW1.mean(dim=0)
            m_b1 = db1_m.sum(dim=0) + res_db1.mean(dim=0)
            m_w2 = dW2_m.sum(dim=0) + res_dW2.mean(dim=0)
            m_b2 = dc_db2.mean(dim=0)

        agree_rate, max_ldiff = verify_export_agreement(wrapper, heads, eval_loaders, m_w1, m_b1, m_w2, m_b2, device)
        per_t = {t: evaluate_task(wrapper, heads[t], eval_loaders[t], device, m_w1, m_b1, m_w2, m_b2, use_bf16=False) for t in TASKS_3}
        summ = _summarize_scores(per_t, exp_accs)
        summ["export_pred_agreement"] = agree_rate
        summ["export_max_logit_diff"] = max_ldiff
        stage3_variants[beta_tag] = summ
        print(
            f"[Gate-G5 {beta_tag}] avg={summ['avg_acc']:.2f}% min={summ['min_acc']:.2f}% "
            f"agree={agree_rate:.6f} max_ldiff={max_ldiff:.2e}"
        )

    best_base_avg = max(baselines[k]["avg_acc"] for k in ("task_arith_1_over_3", "task_arith_0.5", "ties_top20_s1.0", "ties_top20_s0.5"))
    prim = stage3_variants["stage3_lite_beta0.5"]
    gate_g5 = {
        "primary_avg_acc": prim["avg_acc"],
        "primary_min_acc": prim["min_acc"],
        "export_pred_agreement": prim["export_pred_agreement"],
        "best_baseline_avg_acc": best_base_avg,
        "pass": (prim["export_pred_agreement"] == 1.0 and prim["avg_acc"] > best_base_avg),
    }

    report = {
        "geometry": geom,
        "run_dir": args.run_dir,
        "gate_g1": gate_g1,
        "gate_g3": gate_g3,
        "gate_g4": gate_g4,
        "gate_g5": gate_g5,
        "structure_audit": structure_audit,
        "baselines": baselines,
        "stage3_variants": stage3_variants,
    }
    out_path = os.path.join(args.run_dir, "eval_stage3_lite_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"=== Saved {out_path} ===")


if __name__ == "__main__":
    eval_main()
