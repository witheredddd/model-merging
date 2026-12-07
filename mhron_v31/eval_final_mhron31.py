import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from audit_pretrain_v31b import build_matched_kl_operator_benchmark, eval_matched_kl_alignment
from data_and_heads import (
    TASKS_4,
    load_4task_datasets,
    load_4task_test_datasets,
    load_clip_and_heads,
    sample_train_calibration_batch,
)
from hierarchy_metrics_mhron3 import _spearman_torch, _tercile_means
from lorentz_ops_v3 import wendland_c2_from_dist_sq
from mhron31_net import MHRON31Net, _compute_pr
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import (
    build_or_load_native_co_features,
    build_or_load_native_kr_features,
    build_or_load_native_kr_l2_features,
    build_or_load_native_port_features,
)
from p0_spatial_diag_v31 import _compute_hport_and_dag
from screen_geom_v31 import _support_redundancy_stats
from train_mhron31 import _atomic_save_json, _radial_tercile_breakdown
from vit_wrapper import FrozenCLIPViTWithDelta


MODELS_31 = ("j31_full_lor", "j31_full_euc", "j31_geo_lor")
MODELS_30 = ("j4_lor_full", "j4_euc_full")
MHRON3_DIR = "/root/autodl-tmp/mhron_v3"


def _load_mhron3_net_cls():
    if MHRON3_DIR not in sys.path:
        sys.path.append(MHRON3_DIR)
    spec = importlib.util.spec_from_file_location("mhron3_net_ref", os.path.join(MHRON3_DIR, "mhron3_net.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MHRON3Net


@torch.no_grad()
def evaluate_multi_deltas_shared(
    wrapper,
    head,
    loader,
    device: torch.device,
    delta_dict: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    chunk_size: int = 48,
    use_bf16: bool = False,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate many (dW1, dW2) pairs over a single dataset pass per chunk with identical per-batch b4 features.
    """
    wrapper.eval()
    keys = list(delta_dict.keys())
    if not keys:
        return {}

    totals = {k: {"correct": 0, "loss": 0.0, "n": 0} for k in keys}
    for i0 in range(0, len(keys), chunk_size):
        chunk_keys = keys[i0 : i0 + chunk_size]
        gpu_pairs = {
            k: (delta_dict[k][0].to(device), delta_dict[k][1].to(device))
            for k in chunk_keys
        }
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            hb4 = wrapper.extract_b4(imgs, use_bf16=use_bf16)
            n_b = int(labels.numel())
            for k, (d1, d2) in gpu_pairs.items():
                feats = wrapper.forward_from_b5(hb4, d1, d2, use_bf16=use_bf16)
                logits = head(feats)
                loss = F.cross_entropy(logits.float(), labels, reduction="sum")
                preds = logits.argmax(dim=-1)
                totals[k]["correct"] += int((preds == labels).sum().item())
                totals[k]["loss"] += float(loss.item())
                totals[k]["n"] += n_b
        del gpu_pairs
        torch.cuda.empty_cache()

    return {
        k: {
            "acc": 100.0 * v["correct"] / max(v["n"], 1),
            "ce": v["loss"] / max(v["n"], 1),
            "n": v["n"],
        }
        for k, v in totals.items()
    }


def _rel_dw_diff(a: Tuple[torch.Tensor, torch.Tensor], b: Tuple[torch.Tensor, torch.Tensor]) -> float:
    num = float(((a[0] - b[0]).float() ** 2).sum().item() + ((a[1] - b[1]).float() ** 2).sum().item())
    den = float((b[0].float() ** 2).sum().item() + (b[1].float() ** 2).sum().item())
    return math.sqrt(num) / (math.sqrt(den) + 1e-12)


@torch.no_grad()
def _compute_drift_and_tercile_evolution(
    net: MHRON31Net,
    init_state: dict,
    trained_state: dict,
    base_num_quad: int,
    device: torch.device,
) -> dict:
    """Compare Step 0 vs Step 1500 port geometry across all 196,608 R/W ports."""
    net.set_eval_quadrature(base_num_quad)
    net.load_state_dict(init_state)
    net.eval()
    net.set_eval_quadrature(256)
    _, pR0, pW0 = net.encode_ports()
    rR0 = net._radius(pR0).reshape(-1)
    rW0 = net._radius(pW0).reshape(-1)
    uR0 = F.normalize(net._log_o(pR0).reshape(-1, net.d), p=2, dim=-1, eps=1e-12)
    uW0 = F.normalize(net._log_o(pW0).reshape(-1, net.d), p=2, dim=-1, eps=1e-12)
    rhoR0 = net._port_aux["rhoR"].reshape(-1).clone()
    rhoW0 = net._port_aux["rhoW"].reshape(-1).clone()
    gR0 = net._port_aux["gR"].reshape(-1).clone()
    gW0 = net._port_aux["gW"].reshape(-1).clone()

    net.set_eval_quadrature(base_num_quad)
    net.load_state_dict(trained_state)
    net.eval()
    net.set_eval_quadrature(256)
    _, pR1, pW1 = net.encode_ports()
    rR1 = net._radius(pR1).reshape(-1)
    rW1 = net._radius(pW1).reshape(-1)
    uR1 = F.normalize(net._log_o(pR1).reshape(-1, net.d), p=2, dim=-1, eps=1e-12)
    uW1 = F.normalize(net._log_o(pW1).reshape(-1, net.d), p=2, dim=-1, eps=1e-12)
    rhoR1 = net._port_aux["rhoR"].reshape(-1).clone()
    rhoW1 = net._port_aux["rhoW"].reshape(-1).clone()
    gR1 = net._port_aux["gR"].reshape(-1).clone()
    gW1 = net._port_aux["gW"].reshape(-1).clone()

    def _qstats(t: torch.Tensor) -> dict:
        fl = t.detach().float().reshape(-1)
        qv = torch.quantile(fl, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.90, 0.95], device=fl.device)).tolist()
        return {
            "p05": qv[0], "p25": qv[1], "p50": qv[2], "p75": qv[3], "p90": qv[4], "p95": qv[5],
            "mean": float(fl.mean().item()), "std": float(fl.std().item()),
        }

    def _role_drift(r0, r1, u0, u1, rho0, rho1, g0, g1) -> dict:
        dr = r1 - r0
        abs_dr = dr.abs()
        cos_u = (u0 * u1).sum(dim=-1).clamp(-1.0, 1.0)
        dtheta_deg = torch.acos(cos_u) * (180.0 / math.pi)
        drho = rho1 - rho0
        dg = g1 - g0

        qs0 = torch.quantile(r0, torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=device))
        masks0 = {
            "init_inner": r0 <= qs0[0],
            "init_mid": (r0 > qs0[0]) & (r0 <= qs0[1]),
            "init_outer": r0 > qs0[1],
        }
        by_init_tercile = {}
        for k, mk in masks0.items():
            by_init_tercile[k] = {
                "r0_mean": float(r0[mk].mean().item()),
                "r1_mean": float(r1[mk].mean().item()),
                "delta_r_mean": float(dr[mk].mean().item()),
                "abs_delta_r_mean": float(abs_dr[mk].mean().item()),
                "dtheta_deg_mean": float(dtheta_deg[mk].mean().item()),
                "delta_rho_mean": float(drho[mk].mean().item()),
                "delta_g_mean": float(dg[mk].mean().item()),
                "g0_mean": float(g0[mk].mean().item()),
                "g1_mean": float(g1[mk].mean().item()),
            }
        return {
            "delta_r": _qstats(dr),
            "abs_delta_r": _qstats(abs_dr),
            "dtheta_deg": _qstats(dtheta_deg),
            "delta_rho": _qstats(drho),
            "delta_g": _qstats(dg),
            "by_init_tercile": by_init_tercile,
        }

    return {
        "read_ports": _role_drift(rR0, rR1, uR0, uR1, rhoR0, rhoR1, gR0, gR1),
        "write_ports": _role_drift(rW0, rW1, uW0, uW1, rhoW0, rhoW1, gW0, gW1),
    }


@torch.no_grad()
def _collect_geom_snapshot(net: MHRON31Net, Q_eval: int, bench_kl: dict = None) -> dict:
    net.eval()
    net.set_eval_quadrature(Q_eval)
    _, pR, pW = net.encode_ports()
    geo = net.build_support_context(pR, pW)
    stats = net.collect_v31_geom_stats(active_tasks=TASKS_4)
    stats["support_redundancy"] = _support_redundancy_stats(net, pR, seed=101)
    stats["radial_terciles"] = _radial_tercile_breakdown(net, pR, geo, TASKS_4)
    port_s, dag_all = _compute_hport_and_dag(net, pR, geo["phi_R"], r0_cone=net.r0_cone, n_dag=1024, seed=0)
    stats["port_sharedness"] = port_s
    stats["cone_dag_all_ports"] = dag_all
    stats["cone_dag_cross_neuron_ch0"] = port_s["cone_dag_cross_neuron_ch0"]
    if bench_kl is not None:
        stats["matched_kl_auroc"] = eval_matched_kl_alignment(net, pR, pW, bench_kl)
    return stats


@torch.no_grad()
def _build_delta_pack_for_Q(
    net: MHRON31Net,
    Q_eval: int,
    mode: str,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], float]:
    """
    mode:
      - 'full_only': only full::single + full::union + linear::union (Q128 / best_ckpt)
      - 'q256_all': full + core/mechanism/outer-ring ablations
      - 'q512_core': full + mean_only + drop_H + g0
    """
    net.eval()
    net.set_eval_quadrature(Q_eval)
    f_ctx, pR_ctx, pW_ctx = net.encode_ports()
    aux_orig = {k: v.clone() for k, v in net._port_aux.items()}
    a_tasks = [net.compute_task_field(tid) for tid in range(4)]
    qw = net.quad_w.view(-1, 1)
    abar_tasks = [(qw * a).sum(dim=0, keepdim=True).expand_as(a) for a in a_tasks]
    atil_tasks = [a - ab for a, ab in zip(a_tasks, abar_tasks)]

    deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _to_cpu(d1: torch.Tensor, d2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return d1.detach().float().cpu(), d2.detach().float().cpu()

    def _add(prefix: str, field_list, pR_c, pW_c, geo_c, with_union: bool = True):
        a_sum = None
        sing = []
        for tid, tname in enumerate(TASKS_4):
            a_t = field_list[tid]
            if with_union:
                a_sum = a_t.clone() if a_sum is None else (a_sum + a_t)
            d1, d2, _ = net.forward_from_calling_field_with_ctx(a_t, f_ctx, pR_c, pW_c, geo_c)
            deltas[f"{prefix}::single::{tname}"] = _to_cpu(d1, d2)
            sing.append((d1, d2))
        if with_union:
            d1_u, d2_u, _ = net.forward_from_calling_field_with_ctx(a_sum, f_ctx, pR_c, pW_c, geo_c)
            deltas[f"{prefix}::union"] = _to_cpu(d1_u, d2_u)
        return sing

    try:
        geo_mix = net.build_support_context(pR_ctx, pW_ctx)
        sing_full = _add("full", a_tasks, pR_ctx, pW_ctx, geo_mix, with_union=True)
        deltas["linear::union"] = _to_cpu(sum(x[0] for x in sing_full), sum(x[1] for x in sing_full))

        if mode in ("q256_all", "q512_core"):
            _add("mean_only", abar_tasks, pR_ctx, pW_ctx, geo_mix, with_union=True)
            for smode in ("drop_H", "g0"):
                net.support_mode = smode
                geo_sm = net.build_support_context(pR_ctx, pW_ctx)
                _add(smode, a_tasks, pR_ctx, pW_ctx, geo_sm, with_union=True)
            net.support_mode = "mix"

        if mode == "q256_all":
            _add("spatial_only", atil_tasks, pR_ctx, pW_ctx, geo_mix, with_union=False)
            for smode in ("drop_L", "g1"):
                net.support_mode = smode
                geo_sm = net.build_support_context(pR_ctx, pW_ctx)
                _add(smode, a_tasks, pR_ctx, pW_ctx, geo_sm, with_union=False)
            net.support_mode = "mix"

            # dir_rand (preserve exact geodesic radius, randomize direction with fixed seed=0)
            gen_cpu = torch.Generator(device="cpu").manual_seed(0)
            vR = net._log_o(pR_ctx)
            rR_v = vR.norm(dim=-1, keepdim=True)
            uR = F.normalize(torch.randn(vR.shape, generator=gen_cpu).to(device=vR.device, dtype=vR.dtype), p=2, dim=-1)
            pR_rand = net._exp_o(uR * rR_v)
            vW = net._log_o(pW_ctx)
            rW_v = vW.norm(dim=-1, keepdim=True)
            uW = F.normalize(torch.randn(vW.shape, generator=gen_cpu).to(device=vW.device, dtype=vW.dtype), p=2, dim=-1)
            pW_rand = net._exp_o(uW * rW_v)
            geo_dr = net.build_support_context(pR_rand, pW_rand)
            _add("dir_rand", a_tasks, pR_rand, pW_rand, geo_dr, with_union=False)

            # Outer / Inner radial tercile targeted ablations
            net.support_mode = "drop_H"
            geo_loc = net.build_support_context(pR_ctx, pW_ctx)
            net.support_mode = "drop_L"
            geo_con = net.build_support_context(pR_ctx, pW_ctx)
            net.support_mode = "mix"

            rR = net._radius(pR_ctx).view(net.L, net.M, net.M_ch, 1)
            rW = net._radius(pW_ctx).view(net.L, net.M, net.M_ch, 1)
            qR = torch.quantile(rR.reshape(-1), torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=rR.device))
            qW = torch.quantile(rW.reshape(-1), torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=rW.device))
            mR_out, mW_out = rR > qR[1], rW > qW[1]
            mR_in, mW_in = rR <= qR[0], rW <= qW[0]

            tercile_specs = {
                "outer_no_cone": (
                    torch.where(mR_out, geo_loc["phi_R"], geo_mix["phi_R"]),
                    torch.where(mW_out, geo_loc["phi_W"], geo_mix["phi_W"]),
                ),
                "outer_no_local": (
                    torch.where(mR_out, geo_con["phi_R"], geo_mix["phi_R"]),
                    torch.where(mW_out, geo_con["phi_W"], geo_mix["phi_W"]),
                ),
                "outer_zero_phi": (
                    torch.where(mR_out, torch.zeros_like(geo_mix["phi_R"]), geo_mix["phi_R"]),
                    torch.where(mW_out, torch.zeros_like(geo_mix["phi_W"]), geo_mix["phi_W"]),
                ),
                "inner_zero_phi": (
                    torch.where(mR_in, torch.zeros_like(geo_mix["phi_R"]), geo_mix["phi_R"]),
                    torch.where(mW_in, torch.zeros_like(geo_mix["phi_W"]), geo_mix["phi_W"]),
                ),
            }
            for tname_ab, (phiR_mod, phiW_mod) in tercile_specs.items():
                geo_mod = dict(geo_mix)
                geo_mod["phi_R"] = phiR_mod
                geo_mod["phi_W"] = phiW_mod
                _add(tname_ab, a_tasks, pR_ctx, pW_ctx, geo_mod, with_union=False)

        geo_chk = net.build_support_context(pR_ctx, pW_ctx)
        d1_chk, d2_chk, _ = net.forward_from_calling_field_with_ctx(a_tasks[0], f_ctx, pR_ctx, pW_ctx, geo_chk)
        restore_diff = max(
            float((d1_chk - sing_full[0][0]).abs().max().item()),
            float((d2_chk - sing_full[0][1]).abs().max().item()),
        )
    finally:
        net.support_mode = "mix"
        net._port_aux = aux_orig

    return deltas, restore_diff


@torch.no_grad()
def _export_equiv_8batches(
    wrapper,
    heads,
    test_dict,
    d1_cpu: torch.Tensor,
    d2_cpu: torch.Tensor,
    device: torch.device,
    max_batches: int = 8,
) -> dict:
    """Strict FP32 (TF32 disabled) static export W0 + dW equivalence across 8 batches/task (512 imgs/task)."""
    d1, d2 = d1_cpu.to(device), d2_cpu.to(device)
    entry_flags = {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    per_task = {}
    try:
        for t in TASKS_4:
            max_abs_feat = 0.0
            max_abs_logit = 0.0
            sum_diff_sq = 0.0
            sum_ref_sq = 0.0
            agree_n = 0
            tot_n = 0
            for b_idx, (imgs, _) in enumerate(test_dict[t].test_loader):
                if b_idx >= max_batches:
                    break
                imgs = imgs.to(device)
                f_split = wrapper(imgs, d1, d2, use_bf16=False)
                f_merged = wrapper.forward_merged_fp32(imgs, d1, d2)
                l_split = heads[t](f_split)
                l_merged = heads[t](f_merged)
                fdiff = (f_split - f_merged).float()
                ldiff = (l_split - l_merged).float()
                max_abs_feat = max(max_abs_feat, float(fdiff.abs().max().item()))
                max_abs_logit = max(max_abs_logit, float(ldiff.abs().max().item()))
                sum_diff_sq += float((fdiff ** 2).sum().item())
                sum_ref_sq += float((f_merged.float() ** 2).sum().item())
                agree_n += int((l_split.argmax(dim=-1) == l_merged.argmax(dim=-1)).sum().item())
                tot_n += int(imgs.shape[0])
            per_task[t] = {
                "max_abs_feat_diff": max_abs_feat,
                "max_abs_logit_diff": max_abs_logit,
                "rel_l2_feat_diff": math.sqrt(sum_diff_sq) / (math.sqrt(sum_ref_sq) + 1e-12),
                "pred_agree": agree_n / max(tot_n, 1),
                "n_images": tot_n,
            }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        del d1, d2
    return {
        "export_fp32_max_feat_diff": max(v["max_abs_feat_diff"] for v in per_task.values()),
        "export_fp32_max_logit_diff": max(v["max_abs_logit_diff"] for v in per_task.values()),
        "export_fp32_rel_l2_diff": max(v["rel_l2_feat_diff"] for v in per_task.values()),
        "export_pred_agreement": min(v["pred_agree"] for v in per_task.values()),
        "n_batches_per_task": max_batches,
        "export_equiv_per_task": per_task,
        "export_tf32_flags_at_entry": entry_flags,
    }


def _collect_v31_model_package(
    tag: str,
    enc,
    wrapper,
    heads,
    test_dict,
    calib,
    bench_kl: dict,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    print(f"[Extract31] Loading and extracting geometry/deltas for {tag}...", flush=True)
    last_ckpt_path = f"checkpoints/{tag}_last.pt"
    best_ckpt_path = f"checkpoints/{tag}_best.pt"
    step0_ckpt_path = f"checkpoints/{tag}_step0000.pt"
    last_ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
    margs = last_ckpt["args"]
    base_num_quad = int(margs["num_quad"])

    dir_init_mode = str(margs.get("dir_init_mode", "native_kr_l2_bal"))
    if dir_init_mode.startswith("native_kr_l2"):
        native_feats = build_or_load_native_kr_l2_features(enc.model.visual, calib)
    elif dir_init_mode.startswith("native_kr"):
        native_feats = build_or_load_native_kr_features(enc.model.visual, calib)
    elif dir_init_mode.startswith("native_co"):
        native_feats = build_or_load_native_co_features(enc.model.visual, calib)
    elif dir_init_mode.startswith("native_"):
        native_feats = build_or_load_native_port_features(enc.model.visual, calib)
    else:
        native_feats = None

    seed = int(margs["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = MHRON31Net(
        enc.model.visual,
        calib,
        num_tasks=4,
        geom_dim=int(margs["geom_dim"]),
        num_quad=base_num_quad,
        geometry=margs["geometry"],
        geom_v31=int(margs["geom_v31"]),
        field_v31=int(margs["field_v31"]),
        r0_cone=float(margs["r0_cone"]),
        mu_min=float(margs["mu_min"]),
        rho_max_v31=float(margs["rho_max_v31"]),
        cone_tau_mode=str(margs.get("cone_tau_mode", "abs")),
        dir_init_mode=dir_init_mode,
        native_feats=native_feats,
        use_cone=bool(margs["use_cone"]),
        use_res_native=bool(margs["use_res_native"]),
        use_ov=bool(margs["use_ov"]),
        use_qk=bool(margs["use_qk"]),
        use_local=bool(margs["use_local"]),
        use_checkpoint=False,
    )

    if os.path.exists(step0_ckpt_path):
        step0_ckpt = torch.load(step0_ckpt_path, map_location=device, weights_only=False)
        init_state = step0_ckpt["state_dict"]
    else:
        init_state = {k: v.clone() for k, v in net.state_dict().items()}

    # Step 0 snapshot (Q=256)
    net.set_eval_quadrature(base_num_quad)
    net.load_state_dict(init_state)
    step0_geom_q256 = _collect_geom_snapshot(net, 256, bench_kl=bench_kl)

    # Step 1500 drift & snapshots at Q=256 and Q=512
    trained_state = last_ckpt["state_dict"]
    drift_stats = _compute_drift_and_tercile_evolution(net, init_state, trained_state, base_num_quad, device)
    net.set_eval_quadrature(base_num_quad)
    net.load_state_dict(trained_state)
    step1500_geom_q256 = _collect_geom_snapshot(net, 256, bench_kl=bench_kl)
    step1500_geom_q512 = _collect_geom_snapshot(net, 512, bench_kl=None)

    # Integral convergence Q=128 vs Q=256 vs Q=512
    d128, restore_128 = _build_delta_pack_for_Q(net, 128, mode="full_only")
    d256, restore_256 = _build_delta_pack_for_Q(net, 256, mode="q256_all")
    d512, restore_512 = _build_delta_pack_for_Q(net, 512, mode="q512_core")

    rel_256_vs_512 = {t: _rel_dw_diff(d256[f"full::single::{t}"], d512[f"full::single::{t}"]) for t in TASKS_4}
    rel_256_vs_512["single_mean"] = sum(rel_256_vs_512[t] for t in TASKS_4) / 4.0
    rel_256_vs_512["union"] = _rel_dw_diff(d256["full::union"], d512["full::union"])

    rel_128_vs_512 = {t: _rel_dw_diff(d128[f"full::single::{t}"], d512[f"full::single::{t}"]) for t in TASKS_4}
    rel_128_vs_512["single_mean"] = sum(rel_128_vs_512[t] for t in TASKS_4) / 4.0
    rel_128_vs_512["union"] = _rel_dw_diff(d128["full::union"], d512["full::union"])
    del d128

    # Static FP32 export equivalence (8 batches/task) using Q=256 full::union
    export_equiv = _export_equiv_8batches(wrapper, heads, test_dict, d256["full::union"][0], d256["full::union"][1], device, max_batches=8)

    # Check _best.pt (bug-fixed quadrature reset before load_state_dict)
    best_step = int(last_ckpt["step"])
    best_deltas = {}
    if os.path.exists(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        best_step = int(best_ckpt["step"])
        if best_step != int(last_ckpt["step"]):
            net.set_eval_quadrature(base_num_quad)
            net.load_state_dict(best_ckpt["state_dict"])
            b256, _ = _build_delta_pack_for_Q(net, 256, mode="full_only")
            b512, _ = _build_delta_pack_for_Q(net, 512, mode="full_only")
            best_deltas = {"Q256": b256, "Q512": b512}

    del net
    torch.cuda.empty_cache()
    gc.collect()
    print(
        f"[Extract31 {tag}] Done in {time.perf_counter()-t0:.1f}s | best_step={best_step} | "
        f"rel_dW_256_512={rel_256_vs_512['single_mean']:.4f} | export_agree={export_equiv['export_pred_agreement']:.4f}",
        flush=True,
    )
    return {
        "tag": tag,
        "ckpt_used": last_ckpt_path,
        "ckpt_step": int(last_ckpt["step"]),
        "best_step": best_step,
        "args": margs,
        "restore_max_dW_diff": {"Q128": restore_128, "Q256": restore_256, "Q512": restore_512},
        "integral_convergence": {
            "rel_dW_256_vs_512": rel_256_vs_512,
            "rel_dW_128_vs_512": rel_128_vs_512,
        },
        "step0_geom_Q256": step0_geom_q256,
        "step1500_geom_Q256": step1500_geom_q256,
        "step1500_geom_Q512": step1500_geom_q512,
        "step0_to_step1500_drift": drift_stats,
        "export_equiv_fp32": export_equiv,
        "deltas_Q256": d256,
        "deltas_Q512": d512,
        "best_deltas": best_deltas,
        "extract_elapsed_s": time.perf_counter() - t0,
    }


@torch.no_grad()
def _collect_mhron30_package(MHRON3NetCls, enc, calib, device: torch.device) -> dict:
    out = {}
    for tag in MODELS_30:
        ckpt_p = os.path.join(MHRON3_DIR, "checkpoints", f"{tag}_last.pt")
        if not os.path.exists(ckpt_p):
            print(f"[Warn] Missing MHRON 3.0 checkpoint: {ckpt_p}", flush=True)
            continue
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        margs = ckpt["args"]
        net = MHRON3NetCls(
            enc.model.visual,
            calib,
            num_tasks=4,
            num_quad=int(margs["num_quad"]),
            geometry=margs["geometry"],
            use_cone=bool(margs["use_cone"]),
            use_res_native=bool(margs["use_res_native"]),
            use_ov=bool(margs["use_ov"]),
            use_qk=bool(margs["use_qk"]),
            use_local=bool(margs["use_local"]),
            use_checkpoint=False,
        )
        net.load_state_dict(ckpt["state_dict"])
        net.eval()

        f_ctx, pR_ctx, pW_ctx = net.encode_ports()
        geo_ctx = net.build_support_context(pR_ctx, pW_ctx)

        deltas = {}
        sing = []
        for tid, tname in enumerate(TASKS_4):
            al = [1.0 if k == tid else 0.0 for k in range(4)]
            d1, d2, _ = net.forward_ec_deltas_with_ctx(al, f_ctx, pR_ctx, pW_ctx, geo_ctx)
            deltas[f"full::single::{tname}"] = (d1.detach().float().cpu(), d2.detach().float().cpu())
            sing.append((d1, d2))
        d1_u, d2_u, _ = net.forward_ec_deltas_with_ctx([1.0, 1.0, 1.0, 1.0], f_ctx, pR_ctx, pW_ctx, geo_ctx)
        deltas["full::union"] = (d1_u.detach().float().cpu(), d2_u.detach().float().cpu())
        deltas["linear::union"] = (sum(x[0] for x in sing).detach().float().cpu(), sum(x[1] for x in sing).detach().float().cpu())

        # Read-port radial terciles on MHRON 3.0
        L, M, C = net.L, net.M, net.M_ch
        Q = net.quad_z.shape[0]
        rR = net._radius(pR_ctx).view(L, M, C)
        pR_b = pR_ctx.view(L, M, C, net.d)
        z_exp = net.quad_z.view(1, 1, Q, net.d)
        qw = net.quad_w.view(1, 1, Q)
        rho, _, _, _, _ = net._scales()
        rhoR_b = rho[0].view(1, 1, C, 1).expand(L, M, -1, -1)
        pr_list, mL_list = [], []
        for l_idx in range(L):
            L_l = wendland_c2_from_dist_sq(net._dist_sq(pR_b[l_idx].unsqueeze(2), z_exp), rhoR_b[l_idx])
            pr_list.append(_compute_pr(L_l, qw))
            mL_list.append((L_l * qw).sum(dim=-1))
        r_flat = rR.reshape(-1)
        pr_flat = torch.stack(pr_list, dim=0).reshape(-1)
        mL_flat = torch.stack(mL_list, dim=0).reshape(-1)

        A = torch.stack([net.compute_task_field(tid) for tid in range(4)], dim=0)
        absA = A.abs()
        u = torch.einsum("lmcq,q,tqc->tlmc", geo_ctx["phi_R"], net.quad_w, absA)
        u_tot = u.sum(dim=0).reshape(-1)
        u_sum_total = float(u_tot.sum().item()) + 1e-12
        p_port = u / (u.sum(dim=0, keepdim=True) + 1e-12)
        H_port = (-(p_port * torch.log(p_port + 1e-12)).sum(dim=0) / math.log(4.0)).reshape(-1)
        active = u_tot > 1e-8

        qs = torch.quantile(r_flat, torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=device))
        masks = {"inner": r_flat <= qs[0], "mid": (r_flat > qs[0]) & (r_flat <= qs[1]), "outer": r_flat > qs[1]}
        terc = {}
        for k, mk in masks.items():
            mk_act = mk & active
            terc[k] = {
                "r_mean": float(r_flat[mk].mean().item()),
                "local_PR_p50": float(pr_flat[mk].median().item()),
                "mL_mean": float(mL_flat[mk].mean().item()),
                "port_call_mean": float(u_tot[mk].mean().item()),
                "port_call_share": float(u_tot[mk].sum().item()) / u_sum_total,
                "active_frac": float(mk_act.float().mean().item() / max(float(mk.float().mean().item()), 1e-12)),
                "Hport_active_mean": float(H_port[mk_act].mean().item()) if mk_act.any() else 0.0,
            }

        out[tag] = {
            "ckpt": ckpt_p,
            "step": int(ckpt["step"]),
            "num_quad": int(margs["num_quad"]),
            "deltas": deltas,
            "radial_terciles": {
                "spearman_r_PR": _spearman_torch(r_flat, pr_flat),
                "spearman_r_port_call": _spearman_torch(r_flat, u_tot),
                "spearman_Hport_rR_active": _spearman_torch(H_port[active], r_flat[active]),
                "Hport_terciles_inner_to_outer": _tercile_means(H_port[active], r_flat[active]),
                "terciles": terc,
            },
        }
        del net
        torch.cuda.empty_cache()
        print(f"[REF30 {tag}] Loaded step={ckpt['step']} Q={margs['num_quad']} PR_med={pr_flat.median().item():.4f}", flush=True)
    return out


def _assemble_split_dict(raw_by_task: Dict[str, dict], key_prefix: str, single_prefixes: List[str], union_prefixes: List[str]) -> dict:
    out = {"variants": {}, "union_linear": None}
    for p in single_prefixes:
        sing = {t: raw_by_task[t][f"{key_prefix}::{p}::single::{t}"]["acc"] for t in TASKS_4}
        sing["mean"] = sum(sing[t] for t in TASKS_4) / 4.0
        entry = {"single": sing}
        if p in union_prefixes:
            uni = {t: raw_by_task[t][f"{key_prefix}::{p}::union"]["acc"] for t in TASKS_4}
            uni["mean"] = sum(uni[t] for t in TASKS_4) / 4.0
            entry["union"] = uni
        out["variants"][p] = entry
    lin_k = f"{key_prefix}::linear::union"
    if lin_k in raw_by_task[TASKS_4[0]]:
        ulin = {t: raw_by_task[t][lin_k]["acc"] for t in TASKS_4}
        ulin["mean"] = sum(ulin[t] for t in TASKS_4) / 4.0
        out["union_linear"] = ulin
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/final_eval_mhron31.json")
    parser.add_argument("--models", type=str, default=",".join(MODELS_31))
    parser.add_argument("--chunk_size", type=int, default=48)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    device = torch.device("cuda")
    t_start = time.perf_counter()

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    test_dict = load_4task_test_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual,
        calib_imgs,
        calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16,
        rank_ov=16,
        rank_qk=16,
    )
    bench_kl = build_matched_kl_operator_benchmark(enc.model.visual, calib, device, n_per_kl=4096, seed=2026)

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    pkgs31 = {}
    for tag in selected:
        pkgs31[tag] = _collect_v31_model_package(tag, enc, wrapper, heads, test_dict, calib, bench_kl, device)

    MHRON3NetCls = _load_mhron3_net_cls()
    pkgs30 = _collect_mhron30_package(MHRON3NetCls, enc, calib, device)

    zs_delta = (torch.zeros((8, 3072, 768)), torch.zeros((8, 768, 3072)))

    # Build flat per-task delta dictionaries for shared single-pass / two-pass evaluation
    val_deltas_by_task: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {t: {} for t in TASKS_4}
    test_deltas_by_task: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {t: {} for t in TASKS_4}

    q256_val_sing = [
        "full", "mean_only", "drop_H", "g0",
        "spatial_only", "drop_L", "g1", "dir_rand",
        "outer_no_cone", "outer_no_local", "outer_zero_phi", "inner_zero_phi",
    ]
    q256_val_uni = ["full", "mean_only", "drop_H", "g0"]
    q512_val_prefixes = ["full", "mean_only", "drop_H", "g0"]

    q256_test_sing = ["full", "mean_only", "drop_H", "g0"]
    q256_test_uni = ["full"]
    q512_test_sing = ["full", "mean_only", "drop_H"]
    q512_test_uni = ["full"]

    for t in TASKS_4:
        val_deltas_by_task[t]["zeroshot::single"] = zs_delta
        test_deltas_by_task[t]["zeroshot::single"] = zs_delta

        for tag, pkg in pkgs31.items():
            # Q=256 Val
            d256 = pkg["deltas_Q256"]
            val_deltas_by_task[t][f"{tag}::Q256::linear::union"] = d256["linear::union"]
            for p in q256_val_sing:
                val_deltas_by_task[t][f"{tag}::Q256::{p}::single::{t}"] = d256[f"{p}::single::{t}"]
            for p in q256_val_uni:
                val_deltas_by_task[t][f"{tag}::Q256::{p}::union"] = d256[f"{p}::union"]

            # Q=512 Val
            d512 = pkg["deltas_Q512"]
            val_deltas_by_task[t][f"{tag}::Q512::linear::union"] = d512["linear::union"]
            for p in q512_val_prefixes:
                val_deltas_by_task[t][f"{tag}::Q512::{p}::single::{t}"] = d512[f"{p}::single::{t}"]
                val_deltas_by_task[t][f"{tag}::Q512::{p}::union"] = d512[f"{p}::union"]

            # Q=256 Test
            test_deltas_by_task[t][f"{tag}::Q256::linear::union"] = d256["linear::union"]
            for p in q256_test_sing:
                test_deltas_by_task[t][f"{tag}::Q256::{p}::single::{t}"] = d256[f"{p}::single::{t}"]
            for p in q256_test_uni:
                test_deltas_by_task[t][f"{tag}::Q256::{p}::union"] = d256[f"{p}::union"]

            # Q=512 Test
            test_deltas_by_task[t][f"{tag}::Q512::linear::union"] = d512["linear::union"]
            for p in q512_test_sing:
                test_deltas_by_task[t][f"{tag}::Q512::{p}::single::{t}"] = d512[f"{p}::single::{t}"]
            for p in q512_test_uni:
                test_deltas_by_task[t][f"{tag}::Q512::{p}::union"] = d512[f"{p}::union"]

            # best_ckpt when best_step != ckpt_step
            if pkg["best_deltas"]:
                for qb in ("Q256", "Q512"):
                    db = pkg["best_deltas"][qb]
                    val_deltas_by_task[t][f"{tag}::best_{qb}::full::single::{t}"] = db[f"full::single::{t}"]
                    val_deltas_by_task[t][f"{tag}::best_{qb}::full::union"] = db["full::union"]
                    val_deltas_by_task[t][f"{tag}::best_{qb}::linear::union"] = db["linear::union"]
                    test_deltas_by_task[t][f"{tag}::best_{qb}::full::single::{t}"] = db[f"full::single::{t}"]
                    test_deltas_by_task[t][f"{tag}::best_{qb}::full::union"] = db["full::union"]
                    test_deltas_by_task[t][f"{tag}::best_{qb}::linear::union"] = db["linear::union"]

        for tag30, pkg30 in pkgs30.items():
            d30 = pkg30["deltas"]
            for d_map in (val_deltas_by_task, test_deltas_by_task):
                d_map[t][f"ref30::{tag30}::full::single::{t}"] = d30[f"full::single::{t}"]
                d_map[t][f"ref30::{tag30}::full::union"] = d30["full::union"]
                d_map[t][f"ref30::{tag30}::linear::union"] = d30["linear::union"]

    print(
        f"[SharedEval] Val keys/task={len(val_deltas_by_task[TASKS_4[0]])}, "
        f"Test keys/task={len(test_deltas_by_task[TASKS_4[0]])}, chunk_size={args.chunk_size}",
        flush=True,
    )

    val_raw, test_raw = {}, {}
    for t in TASKS_4:
        tv0 = time.perf_counter()
        val_raw[t] = evaluate_multi_deltas_shared(
            wrapper, heads[t], val_dict[t].test_loader, device, val_deltas_by_task[t], chunk_size=args.chunk_size, use_bf16=False
        )
        print(f"[SharedEval Val {t} done] keys={len(val_deltas_by_task[t])} elapsed={time.perf_counter()-tv0:.1f}s", flush=True)

    for t in TASKS_4:
        tt0 = time.perf_counter()
        test_raw[t] = evaluate_multi_deltas_shared(
            wrapper, heads[t], test_dict[t].test_loader, device, test_deltas_by_task[t], chunk_size=args.chunk_size, use_bf16=False
        )
        print(f"[SharedEval Test {t} done] keys={len(test_deltas_by_task[t])} elapsed={time.perf_counter()-tt0:.1f}s", flush=True)

    results_31 = {}
    for tag, pkg in pkgs31.items():
        val_q256 = _assemble_split_dict(val_raw, f"{tag}::Q256", q256_val_sing, q256_val_uni)
        test_q256 = _assemble_split_dict(test_raw, f"{tag}::Q256", q256_test_sing, q256_test_uni)
        val_q512 = _assemble_split_dict(val_raw, f"{tag}::Q512", q512_val_prefixes, q512_val_prefixes)
        test_q512 = _assemble_split_dict(test_raw, f"{tag}::Q512", q512_test_sing, q512_test_uni)

        if pkg["best_deltas"]:
            best_summary = {
                "best_step": pkg["best_step"],
                "val_Q256": _assemble_split_dict(val_raw, f"{tag}::best_Q256", ["full"], ["full"]),
                "test_Q256": _assemble_split_dict(test_raw, f"{tag}::best_Q256", ["full"], ["full"]),
                "val_Q512": _assemble_split_dict(val_raw, f"{tag}::best_Q512", ["full"], ["full"]),
                "test_Q512": _assemble_split_dict(test_raw, f"{tag}::best_Q512", ["full"], ["full"]),
            }
        else:
            best_summary = {
                "best_step": pkg["best_step"],
                "val_Q256": {"variants": {"full": val_q256["variants"]["full"]}, "union_linear": val_q256["union_linear"]},
                "test_Q256": {"variants": {"full": test_q256["variants"]["full"]}, "union_linear": test_q256["union_linear"]},
                "val_Q512": {"variants": {"full": val_q512["variants"]["full"]}, "union_linear": val_q512["union_linear"]},
                "test_Q512": {"variants": {"full": test_q512["variants"]["full"]}, "union_linear": test_q512["union_linear"]},
            }

        model_out = {
            "tag": tag,
            "ckpt_used": pkg["ckpt_used"],
            "ckpt_step": pkg["ckpt_step"],
            "args": pkg["args"],
            "restore_max_dW_diff": pkg["restore_max_dW_diff"],
            "integral_convergence": pkg["integral_convergence"],
            "Q256": {"val": val_q256, "test": test_q256},
            "Q512": {"val": val_q512, "test": test_q512},
            "best_ckpt_summary": best_summary,
            "step0_geom_Q256": pkg["step0_geom_Q256"],
            "step1500_geom_Q256": pkg["step1500_geom_Q256"],
            "step1500_geom_Q512": pkg["step1500_geom_Q512"],
            "step0_to_step1500_drift": pkg["step0_to_step1500_drift"],
            "export_equiv_fp32": pkg["export_equiv_fp32"],
            "extract_elapsed_s": pkg["extract_elapsed_s"],
        }
        _atomic_save_json(model_out, f"results/{tag}_final_eval.json")
        results_31[tag] = model_out
        print(
            f"[FINAL31 {tag}] Q256 Val/Test Single=({val_q256['variants']['full']['single']['mean']:.2f}/{test_q256['variants']['full']['single']['mean']:.2f}) "
            f"Union=({val_q256['variants']['full']['union']['mean']:.2f}/{test_q256['variants']['full']['union']['mean']:.2f}) | "
            f"Q512 Single=({val_q512['variants']['full']['single']['mean']:.2f}/{test_q512['variants']['full']['single']['mean']:.2f}) "
            f"Union=({val_q512['variants']['full']['union']['mean']:.2f}/{test_q512['variants']['full']['union']['mean']:.2f}) "
            f"rel_dW_256_512={pkg['integral_convergence']['rel_dW_256_vs_512']['single_mean']:.4f} | "
            f"drop_H(V256/T256)=({val_q256['variants']['drop_H']['single']['mean']:.2f}/{test_q256['variants']['drop_H']['single']['mean']:.2f}) "
            f"mean_only(V256/T256)=({val_q256['variants']['mean_only']['single']['mean']:.2f}/{test_q256['variants']['mean_only']['single']['mean']:.2f}) "
            f"out_no_cone(V256)={val_q256['variants']['outer_no_cone']['single']['mean']:.2f} "
            f"agree={pkg['export_equiv_fp32']['export_pred_agreement']:.4f}",
            flush=True,
        )

    ref_30 = {}
    for tag30, pkg30 in pkgs30.items():
        v30 = _assemble_split_dict(val_raw, f"ref30::{tag30}", ["full"], ["full"])
        t30 = _assemble_split_dict(test_raw, f"ref30::{tag30}", ["full"], ["full"])
        ref_30[tag30] = {
            "ckpt": pkg30["ckpt"],
            "step": pkg30["step"],
            "num_quad": pkg30["num_quad"],
            "val": v30,
            "test": t30,
            "radial_terciles": pkg30["radial_terciles"],
        }
        print(
            f"[REF30 {tag30}] Val/Test Single=({v30['variants']['full']['single']['mean']:.2f}/{t30['variants']['full']['single']['mean']:.2f}) "
            f"Union=({v30['variants']['full']['union']['mean']:.2f}/{t30['variants']['full']['union']['mean']:.2f})",
            flush=True,
        )

    zs = {}
    for split_name, raw_map in (("val", val_raw), ("test", test_raw)):
        zs[split_name] = {t: raw_map[t]["zeroshot::single"]["acc"] for t in TASKS_4}
        zs[split_name]["mean"] = sum(zs[split_name][t] for t in TASKS_4) / 4.0

    payload = {
        "zeroshot_fp32": zs,
        "mhron31": results_31,
        "mhron30_reference": ref_30,
        "total_eval_elapsed_s": time.perf_counter() - t_start,
    }
    _atomic_save_json(payload, args.out)
    with open("logs/formal_v31.done", "w", encoding="utf-8") as fp:
        fp.write("FORMAL_RC=0\n")
    print(f"EVAL_FINAL_MHRON31_DONE -> {args.out} in {payload['total_eval_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
