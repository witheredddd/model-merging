import argparse
import gc
import math
import os
import tempfile
import time
from typing import Dict, List, Sequence, Tuple
import torch
import torch.nn.functional as F

from data_and_heads import load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from diag_helpers_v32 import (
    _spearman_torch,
    atomic_save_json,
    compute_dag_and_hasse,
    disable_tf32,
    evaluate_multi_deltas_shared,
    radial_tercile_breakdown,
    support_redundancy_stats,
)
from lorentz_ops_v3 import lorentz_shadow_cone_exact, euc_shadow_cone_exact
from mhron32_net import MHRON32Net
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_kr_l2_features
from vit_wrapper import FrozenCLIPViTWithDelta


def _rel_dw_diff(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]) -> float:
    num = float(((a[0] - b[0]).float() ** 2).sum().item() + ((a[1] - b[1]).float() ** 2).sum().item())
    den = float((b[0].float() ** 2).sum().item() + (b[1].float() ** 2).sum().item())
    return math.sqrt(num) / (math.sqrt(den) + 1e-12)


@torch.no_grad()
def _compute_signed_port_usage(net: MHRON32Net, phi_R: torch.Tensor, tasks: Sequence[str]) -> Dict[str, torch.Tensor]:
    """
    Compute actual signed & magnitude task calling profiles on all R ports [T, L, M, C].
    signed_u_{t,i} = sum_q w_q * phi_{R,i}(z_q) * a_{t,ch(i)}(z_q)
    abs_u_{t,i}    = sum_q w_q * phi_{R,i}(z_q) * |a_{t,ch(i)}(z_q)|
    """
    T = len(tasks)
    A = torch.stack([net.compute_task_field(tid) for tid in range(T)], dim=0)  # [T, Q, C]
    signed_u = torch.einsum("lmcq,q,tqc->tlmc", phi_R, net.quad_w, A)
    abs_u = torch.einsum("lmcq,q,tqc->tlmc", phi_R, net.quad_w, A.abs())
    return {"signed_u": signed_u, "abs_u": abs_u, "A": A}


@torch.no_grad()
def _geometric_vs_functional_alignment(
    net: MHRON32Net, pR: torch.Tensor, signed_u: torch.Tensor, abs_u: torch.Tensor, r0_cone: float
) -> dict:
    """
    A2/A3 independent check (without conflating cone containment with functional dependency):
    Compare task-usage correlation & shared-breadth ratio across exact Shadow Cone parent->child pairs
    vs randomly paired non-cone ports on 1,024 sampled ch0 Read ports.
    """
    L, M, C = net.L, net.M, net.M_ch
    N = L * M
    idx0 = torch.randperm(N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(pR.device)
    p_sub = pR.view(N, C, net.d)[idx0, 0, :].double()
    r_sub = net._radius(p_sub)
    su = signed_u.view(signed_u.shape[0], N, C)[:, idx0, 0]  # [T, 1024]
    au = abs_u.view(abs_u.shape[0], N, C)[:, idx0, 0]       # [T, 1024]

    cone_fn = lorentz_shadow_cone_exact if net.geometry == "lorentz" else euc_shadow_cone_exact
    Adj = cone_fn(p_sub.unsqueeze(1), p_sub.unsqueeze(0), r0=r0_cone, eps_u=0.0) > 0
    Adj.fill_diagonal_(False)

    # Effective task breadth of port i: (sum_t |u|)^2 / sum_t u^2 (in [1, T])
    au_tot = au.sum(dim=0).clamp_min(1e-12)
    au_sq = (au * au).sum(dim=0).clamp_min(1e-24)
    breadth = (au_tot * au_tot) / au_sq

    # Normalized signed task profile per port
    su_norm = F.normalize(su.t(), p=2, dim=-1, eps=1e-12)  # [1024, T]
    task_sim = su_norm @ su_norm.t()                       # [1024, 1024]

    src_c, dst_c = torch.where(Adj)
    eye = torch.eye(1024, dtype=torch.bool, device=pR.device)
    non_cone = (~Adj) & (~eye)
    src_nc, dst_nc = torch.where(non_cone)
    if src_nc.numel() > 50000:
        perm = torch.randperm(src_nc.numel(), generator=torch.Generator(device="cpu").manual_seed(7))[:50000].to(pR.device)
        src_nc, dst_nc = src_nc[perm], dst_nc[perm]

    return {
        "n_cone_pairs": int(src_c.numel()),
        "cone_parent_breadth_mean": float(breadth[src_c].mean().item()) if src_c.numel() > 0 else 0.0,
        "cone_child_breadth_mean": float(breadth[dst_c].mean().item()) if src_c.numel() > 0 else 0.0,
        "cone_parent_minus_child_breadth": float((breadth[src_c] - breadth[dst_c]).mean().item()) if src_c.numel() > 0 else 0.0,
        "frac_cone_parent_broader_than_child": float((breadth[src_c] > breadth[dst_c]).float().mean().item()) if src_c.numel() > 0 else 0.0,
        "cone_pair_signed_task_cos_mean": float(task_sim[src_c, dst_c].mean().item()) if src_c.numel() > 0 else 0.0,
        "non_cone_pair_signed_task_cos_mean": float(task_sim[src_nc, dst_nc].mean().item()) if src_nc.numel() > 0 else 0.0,
        "spearman_r_vs_task_breadth": _spearman_torch(r_sub.float(), breadth),
    }


@torch.no_grad()
def _init_to_trained_dag_diff(
    net: MHRON32Net, init_sd: dict, trained_sd: dict, tasks: Sequence[str], device: torch.device
) -> dict:
    """
    A1: Same-port, same-criterion, same-measure comparison from Step 0 to Step 1500.
    """
    net.load_state_dict(init_sd)
    net.eval()
    net.set_eval_quadrature(256)
    _, pR0, pW0 = net.encode_ports()
    geo0 = net.build_support_context(pR0, pW0)
    use0 = _compute_signed_port_usage(net, geo0["phi_R"], tasks)

    rR0 = net._radius(pR0).reshape(-1)
    idx0 = torch.randperm(net.N, generator=torch.Generator(device="cpu").manual_seed(0))[:1024].to(device)
    p_sub0 = pR0.view(net.N, net.M_ch, net.d)[idx0, 0, :]
    r_sub0 = net._radius(p_sub0).reshape(-1)
    dag0 = compute_dag_and_hasse(p_sub0, r_sub0, net.geometry, net.r0_cone)

    net.load_state_dict(trained_sd)
    net.eval()
    net.set_eval_quadrature(256)
    _, pR1, pW1 = net.encode_ports()
    geo1 = net.build_support_context(pR1, pW1)
    use1 = _compute_signed_port_usage(net, geo1["phi_R"], tasks)

    rR1 = net._radius(pR1).reshape(-1)
    p_sub1 = pR1.view(net.N, net.M_ch, net.d)[idx0, 0, :]
    r_sub1 = net._radius(p_sub1).reshape(-1)
    dag1 = compute_dag_and_hasse(p_sub1, r_sub1, net.geometry, net.r0_cone)

    adj0 = dag0["Adj"]
    adj1 = dag1["Adj"]
    h0 = dag0["Hasse"]
    h1 = dag1["Hasse"]
    added = int((adj1 & (~adj0)).sum().item())
    removed = int((adj0 & (~adj1)).sum().item())
    retained = int((adj0 & adj1).sum().item())
    h_added = int((h1 & (~h0)).sum().item())
    h_removed = int((h0 & (~h1)).sum().item())
    h_retained = int((h0 & h1).sum().item())

    dr = rR1 - rR0
    qs0 = torch.quantile(rR0, torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=device))
    terc = {}
    for k, mk in (("init_inner", rR0 <= qs0[0]), ("init_mid", (rR0 > qs0[0]) & (rR0 <= qs0[1])), ("init_outer", rR0 > qs0[1])):
        du = use1["abs_u"].sum(dim=0).reshape(-1)[mk] - use0["abs_u"].sum(dim=0).reshape(-1)[mk]
        terc[k] = {
            "r0_mean": float(rR0[mk].mean().item()),
            "r1_mean": float(rR1[mk].mean().item()),
            "delta_r_mean": float(dr[mk].mean().item()),
            "delta_abs_call_mean": float(du.mean().item()),
        }

    return {
        "n_edges_step0": dag0["n_edges"],
        "n_edges_trained": dag1["n_edges"],
        "edges_added": added,
        "edges_removed": removed,
        "edges_retained": retained,
        "added_frac_of_trained": added / max(dag1["n_edges"], 1),
        "removed_frac_of_init": removed / max(dag0["n_edges"], 1),
        "n_hasse_step0": dag0["n_hasse"],
        "n_hasse_trained": dag1["n_hasse"],
        "hasse_added": h_added,
        "hasse_removed": h_removed,
        "hasse_retained": h_retained,
        "max_depth_step0": dag0["max_depth"],
        "max_depth_trained": dag1["max_depth"],
        "radial_band_migration": terc,
    }


@torch.no_grad()
def _export_equiv_fp32(wrapper, heads, val_dict, d1_cpu: torch.Tensor, d2_cpu: torch.Tensor, tasks: Sequence[str], device, max_batches: int = 8) -> dict:
    disable_tf32()
    d1, d2 = d1_cpu.to(device), d2_cpu.to(device)
    per_task = {}
    for t in tasks:
        max_abs_feat = 0.0
        max_abs_logit = 0.0
        agree_n = 0
        tot_n = 0
        for b_idx, (imgs, _) in enumerate(val_dict[t].test_loader):
            if b_idx >= max_batches:
                break
            imgs = imgs.to(device)
            f_split = wrapper(imgs, d1, d2, use_bf16=False)
            f_merged = wrapper.forward_merged_fp32(imgs, d1, d2)
            l_split = heads[t](f_split)
            l_merged = heads[t](f_merged)
            max_abs_feat = max(max_abs_feat, float((f_split - f_merged).abs().max().item()))
            max_abs_logit = max(max_abs_logit, float((l_split - l_merged).abs().max().item()))
            agree_n += int((l_split.argmax(dim=-1) == l_merged.argmax(dim=-1)).sum().item())
            tot_n += int(imgs.shape[0])
        per_task[t] = {"max_abs_feat_diff": max_abs_feat, "max_abs_logit_diff": max_abs_logit, "pred_agree": agree_n / max(tot_n, 1), "n": tot_n}
    del d1, d2
    return {
        "export_fp32_max_feat_diff": max(v["max_abs_feat_diff"] for v in per_task.values()),
        "export_fp32_max_logit_diff": max(v["max_abs_logit_diff"] for v in per_task.values()),
        "export_pred_agreement": min(v["pred_agree"] for v in per_task.values()),
        "per_task": per_task,
    }


@torch.no_grad()
def evaluate_model_diag(
    tag: str,
    enc,
    wrapper,
    heads,
    val_dict,
    calib,
    native_feats,
    device: torch.device,
) -> dict:
    disable_tf32()
    step0_p = f"checkpoints/{tag}_step0000.pt"
    last_p = f"checkpoints/{tag}_last.pt"
    best_p = f"checkpoints/{tag}_best.pt"
    last_ckpt = torch.load(last_p, map_location=device, weights_only=False)
    step0_ckpt = torch.load(step0_p, map_location=device, weights_only=False)
    best_ckpt = torch.load(best_p, map_location=device, weights_only=False)

    margs = last_ckpt["args"]
    tasks = [t.strip() for t in margs["tasks"].split(",") if t.strip()]
    torch.manual_seed(int(margs["seed"]))
    net = MHRON32Net(
        enc.model.visual,
        calib,
        num_tasks=len(tasks),
        geom_dim=int(margs["geom_dim"]),
        num_quad=int(margs["num_quad"]),
        geometry=margs["geometry"],
        geom_v31=1,
        field_v31=1,
        field_mode=margs["field_mode"],
        mu_min=float(margs["mu_min"]),
        n_ctrl=int(margs["n_ctrl"]),
        n_shared_basis=int(margs["n_shared_basis"]),
        r0_cone=float(margs["r0_cone"]),
        rho_max_v31=float(margs["rho_max_v31"]),
        cone_tau_mode=str(margs.get("cone_tau_mode", "abs")),
        dir_init_mode=str(margs["dir_init_mode"]),
        native_feats=native_feats,
        use_checkpoint=False,
    )

    # A1: Init -> Trained DAG/radius diff at step 1500
    dag_diff = _init_to_trained_dag_diff(net, step0_ckpt["state_dict"], last_ckpt["state_dict"], tasks, device)

    # Load last (step 1500) for Q256 vs Q512 + calling + port/pathway ablations
    net.load_state_dict(last_ckpt["state_dict"])
    net.eval()

    # F3: True disk reload check on trained weights
    net.set_eval_quadrature(256)
    d1_orig, d2_orig, _ = net.forward_task_deltas(0)
    l_orig = heads[tasks[0]](wrapper(val_dict[tasks[0]].train_dataset[0][0].unsqueeze(0).to(device), d1_orig, d2_orig, use_bf16=False))
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tfp:
        tmp_path = tfp.name
    try:
        torch.save({"state_dict": net.state_dict()}, tmp_path)
        net_rel = MHRON32Net(
            enc.model.visual, calib, num_tasks=len(tasks), geom_dim=int(margs["geom_dim"]),
            num_quad=int(margs["num_quad"]), geometry=margs["geometry"], field_mode=margs["field_mode"],
            mu_min=float(margs["mu_min"]), n_ctrl=int(margs["n_ctrl"]), n_shared_basis=int(margs["n_shared_basis"]),
            r0_cone=float(margs["r0_cone"]), rho_max_v31=float(margs["rho_max_v31"]),
            cone_tau_mode=str(margs.get("cone_tau_mode", "abs")), dir_init_mode=str(margs["dir_init_mode"]),
            native_feats=native_feats, use_checkpoint=False,
        )
        net_rel.load_state_dict(torch.load(tmp_path, map_location=device, weights_only=False)["state_dict"])
        net_rel.eval()
        net_rel.set_eval_quadrature(256)
        d1_r, d2_r, _ = net_rel.forward_task_deltas(0)
        l_r = heads[tasks[0]](wrapper(val_dict[tasks[0]].train_dataset[0][0].unsqueeze(0).to(device), d1_r, d2_r, use_bf16=False))
        f3_check = {
            "dW_max_diff": max(float((d1_r - d1_orig).abs().max().item()), float((d2_r - d2_orig).abs().max().item())),
            "logit_max_diff": float((l_r - l_orig).abs().max().item()),
        }
        del net_rel
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Collect deltas across Q256 & Q512, 4 pathways, and task-conditioned port sets S
    deltas_by_task: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {t: {} for t in tasks}

    def _pack_for_q(Q: int, include_ablations: bool):
        net.set_eval_quadrature(Q)
        f_c, pR_c, pW_c = net.encode_ports()
        geo_c = net.build_support_context(pR_c, pW_c)
        a_t = [net.compute_task_field(tid) for tid in range(len(tasks))]
        sing = []
        for tid, tn in enumerate(tasks):
            d1, d2, _ = net.forward_from_calling_field_with_ctx(a_t[tid], f_c, pR_c, pW_c, geo_c)
            deltas_by_task[tn][f"Q{Q}::full::single"] = (d1.cpu(), d2.cpu())
            sing.append((d1, d2))
        du1, du2, _ = net.forward_from_calling_field_with_ctx(sum(a_t), f_c, pR_c, pW_c, geo_c)
        lin1, lin2 = sum(x[0] for x in sing).cpu(), sum(x[1] for x in sing).cpu()
        for tn in tasks:
            deltas_by_task[tn][f"Q{Q}::full::union"] = (du1.cpu(), du2.cpu())
            deltas_by_task[tn][f"Q{Q}::linear::union"] = (lin1, lin2)

        if not include_ablations:
            return None

        # Layer 2 geometry & calling diagnostics at Q=256
        s3_diag = net.get_calling_field_diagnostics(tasks)
        geom_stats = net.collect_v31_geom_stats(active_tasks=tasks)
        geom_stats["support_redundancy"] = support_redundancy_stats(net, pR_c, seed=101)
        geom_stats["radial_terciles"] = radial_tercile_breakdown(net, pR_c, geo_c, tasks)

        usage = _compute_signed_port_usage(net, geo_c["phi_R"], tasks)
        geom_vs_func = _geometric_vs_functional_alignment(net, pR_c, usage["signed_u"], usage["abs_u"], net.r0_cone)

        # Cross-task signed calling field correlation [T, Q, C]
        a0_f = usage["A"][0].reshape(-1)
        a1_f = usage["A"][1].reshape(-1)
        signed_field_cos = float(F.cosine_similarity(a0_f.unsqueeze(0), a1_f.unsqueeze(0)).item())
        abs_field_cos = float(F.cosine_similarity(a0_f.abs().unsqueeze(0), a1_f.abs().unsqueeze(0)).item())

        coeff_summary = None
        if net.field_mode == "shared":
            c_mat = net.field_coeff.detach().cpu()  # [2, 4, 16]
            c0 = c_mat[0].reshape(-1)
            c1 = c_mat[1].reshape(-1)
            # Per-basis norms across channels
            b_norms = c_mat.norm(dim=1)  # [2, 16]
            coeff_summary = {
                "coeff_cos_DTD_vs_EuroSAT": float(F.cosine_similarity(c0.unsqueeze(0), c1.unsqueeze(0)).item()),
                "per_basis_l2_DTD": [round(float(x), 4) for x in b_norms[0].tolist()],
                "per_basis_l2_EuroSAT": [round(float(x), 4) for x in b_norms[1].tolist()],
            }

        # C1-C3: Separate 4-pathway ablations (single + union)
        for p_attr, p_name in (("use_local", "NoLocal"), ("use_res_native", "NoRes"), ("use_ov", "NoOV"), ("use_qk", "NoQK")):
            setattr(net, p_attr, False)
            try:
                for tid, tn in enumerate(tasks):
                    dp1, dp2, _ = net.forward_from_calling_field_with_ctx(a_t[tid], f_c, pR_c, pW_c, geo_c)
                    deltas_by_task[tn][f"Q{Q}::{p_name}::single"] = (dp1.cpu(), dp2.cpu())
                dpu1, dpu2, _ = net.forward_from_calling_field_with_ctx(sum(a_t), f_c, pR_c, pW_c, geo_c)
                for tn in tasks:
                    deltas_by_task[tn][f"Q{Q}::{p_name}::union"] = (dpu1.cpu(), dpu2.cpu())
            finally:
                setattr(net, p_attr, True)

        # Criterion E: Task-Conditioned Port Ablation Delta L_t(S)
        # Rank all L*M*C ports by signed & magnitude task calling profiles
        au = usage["abs_u"]     # [2, L, M, C]
        su = usage["signed_u"]  # [2, L, M, C]
        n_ports = net.L * net.M * net.M_ch
        k_top = max(1, int(0.15 * n_ports))  # Top 15% ports in each functional category

        au0 = au[0].reshape(-1)
        au1 = au[1].reshape(-1)
        au0_n = au0 / (au0.mean() + 1e-12)
        au1_n = au1 / (au1.mean() + 1e-12)
        shared_score = torch.minimum(au0_n, au1_n)
        dtd_dom_score = au0_n - au1_n
        eur_dom_score = au1_n - au0_n
        su_prod = (su[0] * su[1]).reshape(-1)  # most negative = strongest opposite-sign conflict

        port_sets = {
            "portabl_shared_top15": torch.topk(shared_score, k=k_top, largest=True).indices,
            "portabl_dtd_dom15": torch.topk(dtd_dom_score, k=k_top, largest=True).indices,
            "portabl_eur_dom15": torch.topk(eur_dom_score, k=k_top, largest=True).indices,
            "portabl_conflict15": torch.topk(-su_prod, k=k_top, largest=True).indices,
        }
        port_set_stats = {}
        for s_name, idx_s in port_sets.items():
            keep_flat = torch.ones(n_ports, device=device, dtype=torch.float32)
            keep_flat[idx_s] = 0.0
            keep_mask = keep_flat.view(net.L, net.M, net.M_ch, 1)
            for tid, tn in enumerate(tasks):
                ds1, ds2, _ = net.forward_with_port_mask(a_t[tid], f_c, pR_c, pW_c, geo_c, keep_mask)
                deltas_by_task[tn][f"Q{Q}::{s_name}::single"] = (ds1.cpu(), ds2.cpu())
            port_set_stats[s_name] = {
                "n_ablated_ports": int(idx_s.numel()),
                "frac_ports": float(idx_s.numel() / n_ports),
                "mean_abs_u_t0": float(au0[idx_s].mean().item()),
                "mean_abs_u_t1": float(au1[idx_s].mean().item()),
                "mean_signed_prod": float(su_prod[idx_s].mean().item()),
            }

        return {
            "geom_stats": geom_stats,
            "calling_s3_diag": s3_diag,
            "geom_vs_func_alignment": geom_vs_func,
            "signed_field_cos": signed_field_cos,
            "abs_field_cos": abs_field_cos,
            "coeff_summary": coeff_summary,
            "port_set_stats": port_set_stats,
        }

    q256_meta = _pack_for_q(256, include_ablations=True)
    _pack_for_q(512, include_ablations=False)

    rel_256_512 = {
        tn: _rel_dw_diff(deltas_by_task[tn]["Q256::full::single"], deltas_by_task[tn]["Q512::full::single"])
        for tn in tasks
    }
    rel_256_512["union"] = _rel_dw_diff(deltas_by_task[tasks[0]]["Q256::full::union"], deltas_by_task[tasks[0]]["Q512::full::union"])

    export_equiv = _export_equiv_fp32(wrapper, heads, val_dict, *deltas_by_task[tasks[0]]["Q256::full::union"], tasks=tasks, device=device)

    eval_out = {}
    for tn in tasks:
        eval_out[tn] = evaluate_multi_deltas_shared(wrapper, heads[tn], val_dict[tn].test_loader, device, deltas_by_task[tn])

    def _agg(k: str) -> dict:
        per = {tn: eval_out[tn][k] for tn in tasks}
        return {
            "mean_acc": sum(per[t]["acc"] for t in tasks) / len(tasks),
            "mean_ce": sum(per[t]["ce"] for t in tasks) / len(tasks),
            "per_task": per,
        }

    # Format task-conditioned port ablation Delta L_t(S) = CE(abl) - CE(full)
    full_s = _agg("Q256::full::single")
    port_abl_summary = {}
    for s_name in ("portabl_shared_top15", "portabl_dtd_dom15", "portabl_eur_dom15", "portabl_conflict15"):
        res_s = _agg(f"Q256::{s_name}::single")
        port_abl_summary[s_name] = {
            "stats": q256_meta["port_set_stats"][s_name],
            "delta_ce": {t: res_s["per_task"][t]["ce"] - full_s["per_task"][t]["ce"] for t in tasks},
            "delta_acc": {t: res_s["per_task"][t]["acc"] - full_s["per_task"][t]["acc"] for t in tasks},
            "mean_delta_ce": res_s["mean_ce"] - full_s["mean_ce"],
            "mean_delta_acc": res_s["mean_acc"] - full_s["mean_acc"],
        }

    # Format 4-pathway ablations
    pathway_abl = {}
    full_u = _agg("Q256::full::union")
    for p_name in ("NoLocal", "NoRes", "NoOV", "NoQK"):
        ps = _agg(f"Q256::{p_name}::single")
        pu = _agg(f"Q256::{p_name}::union")
        pathway_abl[p_name] = {
            "single_delta_acc": {t: ps["per_task"][t]["acc"] - full_s["per_task"][t]["acc"] for t in tasks},
            "single_delta_ce": {t: ps["per_task"][t]["ce"] - full_s["per_task"][t]["ce"] for t in tasks},
            "single_mean_delta_acc": ps["mean_acc"] - full_s["mean_acc"],
            "union_delta_acc": {t: pu["per_task"][t]["acc"] - full_u["per_task"][t]["acc"] for t in tasks},
            "union_mean_delta_acc": pu["mean_acc"] - full_u["mean_acc"],
        }

    del net
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "tag": tag,
        "tasks": tasks,
        "best_step": int(best_ckpt.get("step", -1)),
        "last_step": int(last_ckpt.get("step", -1)),
        "F3_disk_reload": f3_check,
        "export_equiv_fp32": export_equiv,
        "integral_rel_dW_256_vs_512": rel_256_512,
        "layer1_capability_val_fp32": {
            "Q256_single": full_s,
            "Q256_pair_union": full_u,
            "Q256_linear_union": _agg("Q256::linear::union"),
            "Q512_single": _agg("Q512::full::single"),
            "Q512_pair_union": _agg("Q512::full::union"),
        },
        "layer2_geometry_and_calling": {
            "init_to_trained_diff": dag_diff,
            **q256_meta,
        },
        "layer3_functional_organization": {
            "pathway_ablation": pathway_abl,
            "task_conditioned_port_ablation": port_abl_summary,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="e1_2task_lor_indep,e3_2task_lor_shared16")
    parser.add_argument("--out", type=str, default="results/diag_e1_vs_e3_2task.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tf32_flags = disable_tf32()
    device = torch.device("cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    native_feats = build_or_load_native_kr_l2_features(enc.model.visual, calib)

    tags = [m.strip() for m in args.models.split(",") if m.strip()]
    results = {}
    for tag in tags:
        results[tag] = evaluate_model_diag(tag, enc, wrapper, heads, val_dict, calib, native_feats, device)
        l1 = results[tag]["layer1_capability_val_fp32"]
        print(
            f"[DIAG {tag}] Q256 Single={l1['Q256_single']['mean_acc']:.2f}% Union={l1['Q256_pair_union']['mean_acc']:.2f}% "
            f"(Lin={l1['Q256_linear_union']['mean_acc']:.2f}%) | Q512 Single={l1['Q512_single']['mean_acc']:.2f}% Union={l1['Q512_pair_union']['mean_acc']:.2f}%",
            flush=True,
        )

    payload = {
        "tf32_flags": tf32_flags,
        "test_split_touched": False,
        "elapsed_sec": time.perf_counter() - t0,
        "models": results,
    }
    atomic_save_json(payload, args.out)
    print(f"[DONE] Saved {args.out} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
