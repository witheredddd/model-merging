import argparse
import json
import math
import os
import time
from typing import Dict, List
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, evaluate_task, load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from lorentz_ops_v3 import wendland_c2_from_dist_sq
from mhron31_net import MHRON31Net, _compute_pr
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import (
    _extract_rw_and_circuit_tilde,
    build_or_load_native_kr_features,
    build_or_load_native_kr_l2_features,
    build_or_load_native_port_features,
)
from screen_geom_v31 import _auroc, _cone_dag_stats, _spearman_torch, _support_redundancy_stats
from test_stageA_mhron31 import _gate_c_metrics_for_net, _shared_geo_grads
from vit_wrapper import FrozenCLIPViTWithDelta


@torch.no_grad()
def build_matched_kl_operator_benchmark(
    clip_visual,
    calib,
    device: torch.device,
    n_per_kl: int = 4096,
    seed: int = 2026,
) -> dict:
    """
    Build within-(k, l) matched benchmark across all 28 causal layer pairs (0 <= k < l < L)
    scoring both raw magnitude (rw, res, ov, qk, combined_energy) and row-normalized
    directional alignment (res_cos, ov_cos, qk_cos, comb_cos).
    """
    L, M = calib.L, calib.M
    r_ov = min(8, int(calib.rank_ov))
    r_qk = min(8, int(calib.rank_qk))

    Z_R_rw, Z_W_rw, _, _, _, _, _, _, _, _ = _extract_rw_and_circuit_tilde(clip_visual, calib, tuple(range(4, 12)))
    Z_R_rw = Z_R_rw.to(device)
    Z_W_rw = Z_W_rw.to(device)
    U_res = calib.U_res.to(device).float()
    V_res = calib.V_res.to(device).float()
    U_ov = calib.U_ov[:, :, :, :r_ov].to(device).float()
    V_ov = calib.V_ov[:, :, :, :r_ov].to(device).float()
    U_qk = calib.U_qk[:, :, :, :r_qk].to(device).float()
    V_qk = calib.V_qk[:, :, :, :r_qk].to(device).float()

    def _safe_norm(t: torch.Tensor) -> torch.Tensor:
        nrm = torch.linalg.norm(t, dim=-1, keepdim=True)
        return torch.where(nrm > 1e-12, t / nrm.clamp_min(1e-12), torch.zeros_like(t))

    U_res_u, V_res_u = _safe_norm(U_res), _safe_norm(V_res)
    U_ov_u, V_ov_u = _safe_norm(U_ov), _safe_norm(V_ov)
    U_qk_u, V_qk_u = _safe_norm(U_qk), _safe_norm(V_qk)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    kl_records = []
    for l in range(1, L):
        for k in range(l):
            src_m = torch.randint(0, M, (n_per_kl,), generator=gen).to(device)
            dst_m = torch.randint(0, M, (n_per_kl,), generator=gen).to(device)
            src_g = k * M + src_m
            dst_g = l * M + dst_m

            s_rw = (Z_R_rw[dst_g] * Z_W_rw[src_g]).sum(dim=-1).abs()
            s_res = (U_res[l, k, dst_m] * V_res[l, k, src_m]).sum(dim=-1).abs()
            s_res_c = (U_res_u[l, k, dst_m] * V_res_u[l, k, src_m]).sum(dim=-1).abs()
            s_ov = torch.zeros(n_per_kl, device=device)
            s_qk = torch.zeros(n_per_kl, device=device)
            s_ov_c = torch.zeros(n_per_kl, device=device)
            s_qk_c = torch.zeros(n_per_kl, device=device)
            n_m = float(l - k)
            for m_blk in range(k + 1, l + 1):
                s_ov = s_ov + (U_ov[m_blk, :, dst_g] * V_ov[m_blk, :, src_g]).sum(dim=-1).abs().sum(dim=0)
                s_qk = s_qk + (U_qk[m_blk, :, dst_g] * V_qk[m_blk, :, src_g]).sum(dim=-1).abs().sum(dim=0)
                s_ov_c = s_ov_c + (U_ov_u[m_blk, :, dst_g] * V_ov_u[m_blk, :, src_g]).sum(dim=-1).abs().mean(dim=0)
                s_qk_c = s_qk_c + (U_qk_u[m_blk, :, dst_g] * V_qk_u[m_blk, :, src_g]).sum(dim=-1).abs().mean(dim=0)
            s_ov_c = s_ov_c / n_m
            s_qk_c = s_qk_c / n_m

            def _z2(x: torch.Tensor) -> torch.Tensor:
                x2 = x * x
                return x2 / x2.mean().clamp_min(1e-12)

            s_comb = _z2(s_rw) + _z2(s_res) + _z2(s_ov) + _z2(s_qk)
            s_comb_c = _z2(s_rw) + _z2(s_res_c) + _z2(s_ov_c) + _z2(s_qk_c)
            kl_records.append(
                {
                    "k": k,
                    "l": l,
                    "src_g": src_g.cpu(),
                    "dst_g": dst_g.cpu(),
                    "rw": s_rw.cpu(),
                    "res": s_res.cpu(),
                    "ov": s_ov.cpu(),
                    "qk": s_qk.cpu(),
                    "combined_energy": s_comb.cpu(),
                    "res_cos": s_res_c.cpu(),
                    "ov_cos": s_ov_c.cpu(),
                    "qk_cos": s_qk_c.cpu(),
                    "comb_cos": s_comb_c.cpu(),
                }
            )
    return {"kl_records": kl_records}


@torch.no_grad()
def eval_matched_kl_alignment(net: MHRON31Net, pR: torch.Tensor, pW: torch.Tensor, bench_kl: dict) -> dict:
    dev = pR.device
    dirR = F.normalize(net._log_o(pR), p=2, dim=-1, eps=1e-12)
    dirW = F.normalize(net._log_o(pW), p=2, dim=-1, eps=1e-12)
    geo = net.build_support_context(pR, pW)
    phiR = geo["phi_R"].view(net.N, net.M_ch, net.num_quad)
    phiW = geo["phi_W"].view(net.N, net.M_ch, net.num_quad)
    qw = net.quad_w.view(1, 1, net.num_quad)

    ops = ("rw", "res", "ov", "qk", "combined_energy", "res_cos", "ov_cos", "qk_cos", "comb_cos")
    acc = {op: {"dir_auroc": [], "dir_sp": [], "sup_auroc": [], "sup_sp": []} for op in ops if op in bench_kl["kl_records"][0]}

    for rec in bench_kl["kl_records"]:
        src_g = rec["src_g"].to(dev)
        dst_g = rec["dst_g"].to(dev)
        cos_v = (dirR[dst_g] * dirW[src_g]).sum(dim=-1).mean(dim=-1)
        sup_v = (phiR[dst_g] * phiW[src_g] * qw).sum(dim=-1).mean(dim=-1)

        n = int(cos_v.numel())
        n_top = max(1, n // 20)  # Top 5% vs Bottom 95% within exact same (k, l)
        for op in acc:
            sc = rec[op].to(dev)
            if float(sc.std().item()) < 1e-12:
                continue
            order = torch.argsort(sc, descending=True)
            pos_idx = order[:n_top]
            neg_idx = order[n_top:]
            acc[op]["dir_auroc"].append(_auroc(cos_v[pos_idx], cos_v[neg_idx]))
            acc[op]["dir_sp"].append(_spearman_torch(sc, cos_v))
            acc[op]["sup_auroc"].append(_auroc(sup_v[pos_idx], sup_v[neg_idx]))
            acc[op]["sup_sp"].append(_spearman_torch(sc, sup_v))

    summary = {}
    for op, vals in acc.items():
        summary[op] = {k: (sum(v) / max(len(v), 1)) for k, v in vals.items()}
    return summary


@torch.no_grad()
def _collect_distinguishability_and_cov(net: MHRON31Net) -> dict:
    _, pR, pW = net.encode_ports()
    rR = net._radius(pR).reshape(-1)
    dirR = F.normalize(net._log_o(pR).reshape(-1, net.d), p=2, dim=-1, eps=1e-12)
    sig_u = (dirR.t() @ dirR).double() / float(dirR.shape[0])
    tr1 = float(torch.trace(sig_u).item())
    tr2 = float((sig_u * sig_u).sum().item())
    d_eff = (tr1 * tr1) / max(tr2, 1e-24)

    q_metrics = {}
    for Q in (128, 256, 512):
        net.set_eval_quadrature(Q)
        st = net.collect_v31_geom_stats(active_tasks=TASKS_4)
        q_metrics[f"Q{Q}"] = {
            "local_PR_p50": st["local_PR"]["p50"],
            "exact_cone_cov_mean": st["exact_cone_cov"]["mean"],
            "frac_ports_hit_ge1": st["frac_ports_hit_ge1"],
            "C_hier_R_mean": st["C_hier_R"]["mean"],
            "R_inside_abs_hit_p50": st["R_inside"]["hit_ge1_p50"],
            "frac_no_effective_support": st["frac_no_effective_support"],
            "V_t": {t: st["calling_field"][t]["V_t"] for t in TASKS_4},
        }
    net.set_eval_quadrature(128)
    sup_red = _support_redundancy_stats(net, pR, seed=101)
    pR_ch0 = pR.view(net.N, net.M_ch, net.d)[:, 0, :]
    rR_ch0 = net._radius(pR_ch0).reshape(-1)
    dag0 = _cone_dag_stats(pR_ch0, rR_ch0, net.geometry, net.r0_cone, seed=0)
    return {
        "c0_port": float(net.c0_port.item()),
        "D_eff_ratio": d_eff / float(net.d),
        "by_Q": q_metrics,
        "support_redundancy": sup_red,
        "cone_dag_cross_neuron_ch0": dag0,
    }


def _audit_rho_and_grads(
    enc_visual,
    wrapper,
    heads,
    batches,
    calib,
    native_feats,
    device: torch.device,
    mode: str,
    geometry: str,
    rho_max_v31: float,
) -> dict:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    net = MHRON31Net(
        enc_visual, calib, num_tasks=4, geom_dim=2, num_quad=128, geometry=geometry,
        geom_v31=1, field_v31=1, r0_cone=0.5, mu_min=0.1,
        rho_max_v31=rho_max_v31, dir_init_mode=mode, native_feats=native_feats, use_checkpoint=True,
    )
    net.eval()
    with torch.no_grad():
        _, pR, _ = net.encode_ports()
        st = net.collect_v31_geom_stats(active_tasks=TASKS_4)
        rho_fl = net._port_aux["rhoR"].reshape(-1)
        sig_val = (rho_fl - net.rho_min_v31) / max(net.rho_max_v31 - net.rho_min_v31, 1e-6)
        pR_b = pR.view(net.L, net.M, net.M_ch, net.d)
        z_exp = net.quad_z.view(1, 1, 128, net.d)
        qw = net.quad_w.view(1, 1, 128)
        mL_mean = float(
            torch.stack(
                [(wendland_c2_from_dist_sq(net._dist_sq(pR_b[l].unsqueeze(2), z_exp), net._port_aux["rhoR"].view(net.L, net.M, net.M_ch, 1)[l]) * qw).sum(dim=-1)
                 for l in range(net.L)],
                dim=0,
            ).mean().item()
        )
        sup_red = _support_redundancy_stats(net, pR, seed=101)

    grads = _shared_geo_grads(net, wrapper, heads, batches, device, use_bf16=False)
    gw = grads["anchor_head.2.weight"].view(net.M_ch, net.d + 3, -1).float()
    gb = grads["anchor_head.2.bias"].view(net.M_ch, net.d + 3).float()

    def _gstat(t: torch.Tensor) -> dict:
        return {"rms": float(torch.sqrt((t * t).mean()).item()), "max": float(t.abs().max().item())}

    grad_summary = {
        "anchor_u_w": _gstat(gw[:, : net.d]),
        "anchor_b_w": _gstat(gw[:, net.d]),
        "anchor_c_w": _gstat(gw[:, net.d + 1]),
        "anchor_g_w": _gstat(gw[:, net.d + 2]),
        "anchor_u_b": _gstat(gb[:, : net.d]),
        "anchor_b_b": _gstat(gb[:, net.d]),
        "anchor_c_b": _gstat(gb[:, net.d + 1]),
        "anchor_g_b": _gstat(gb[:, net.d + 2]),
        "native_dir_proj": _gstat(grads["native_dir_proj.weight"].float()) if "native_dir_proj.weight" in grads and grads["native_dir_proj.weight"] is not None else None,
    }
    res = {
        "c0_port": float(net.c0_port.item()),
        "sigma_at_c0_port": float(torch.sigmoid(net.c0_port).item()),
        "rho_R": st["rho_R"],
        "frac_rho_gt_95pct_max": float((rho_fl > 0.95 * rho_max_v31).float().mean().item()),
        "frac_sigma_gt_098": float((sig_val > 0.98).float().mean().item()),
        "local_PR": st["local_PR"],
        "mL_mean": mL_mean,
        "Lhat_R_erank_PR": sup_red["Lhat_R"]["erank_PR"],
        "grad_summary": grad_summary,
    }
    del net, grads
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def _eval_ckpt_stability(ckpt_path: str, step_state: bool, enc, wrapper, heads, calib, val_dict, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    margs = ckpt["args"]
    mode = str(margs["dir_init_mode"])
    native_feats = build_or_load_native_kr_features(enc.model.visual, calib) if mode.startswith("native_kr") else build_or_load_native_port_features(enc.model.visual, calib)
    torch.manual_seed(int(margs["seed"]))
    torch.cuda.manual_seed_all(int(margs["seed"]))
    net = MHRON31Net(
        enc.model.visual, calib, num_tasks=4, geom_dim=int(margs["geom_dim"]),
        num_quad=int(margs["num_quad"]), geometry=margs["geometry"],
        geom_v31=int(margs["geom_v31"]), field_v31=int(margs["field_v31"]),
        r0_cone=float(margs["r0_cone"]), mu_min=float(margs["mu_min"]),
        rho_max_v31=float(margs["rho_max_v31"]), dir_init_mode=mode,
        native_feats=native_feats, use_checkpoint=False,
    )
    if step_state:
        net.load_state_dict(ckpt["state_dict"])
    net.eval()

    deltas, val_accs = {}, {}
    for Q in (128, 256, 512):
        net.set_eval_quadrature(Q)
        dws, accs = [], {}
        for tid, tname in enumerate(TASKS_4):
            d1, d2, _ = net.forward_task_deltas(tid)
            dws.append(torch.cat([d1.reshape(-1), d2.reshape(-1)], dim=0))
            accs[tname] = evaluate_task(wrapper, heads[tname], val_dict[tname].test_loader, device, d1, d2, use_bf16=True)["acc"]
        deltas[Q] = torch.stack(dws, dim=0)
        val_accs[f"Q{Q}"] = sum(accs.values()) / 4.0

    ref = deltas[512]
    ref_n = torch.linalg.norm(ref, dim=-1).clamp_min(1e-12)
    out = {
        "rel_dW_128_vs_512": float((torch.linalg.norm(deltas[128] - ref, dim=-1) / ref_n).mean().item()),
        "rel_dW_256_vs_512": float((torch.linalg.norm(deltas[256] - ref, dim=-1) / ref_n).mean().item()),
        "val_mean_acc_by_Q": val_accs,
        "val_acc_diff_128_minus_512": val_accs["Q128"] - val_accs["Q512"],
        "val_acc_diff_256_minus_512": val_accs["Q256"] - val_accs["Q512"],
    }
    del net
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pre", "post_smoke", "kr_l2"], required=True)
    parser.add_argument("--out", type=str, default="results/pretrain_audit_v31b.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )

    if args.phase == "pre":
        feats_kr = build_or_load_native_kr_features(enc.model.visual, calib)
        feats_orig = build_or_load_native_port_features(enc.model.visual, calib)
        bench_kl = build_matched_kl_operator_benchmark(enc.model.visual, calib, device=device)
        print(f"[AuditPre] S_causal positive evals={feats_kr['n_pos_evals']} bench ready in {time.perf_counter()-t0:.1f}s", flush=True)

        q1 = {}
        for mode in ("random", "native_pca", "native_kr_pca", "native_kr_bal"):
            feats = feats_kr if mode.startswith("native_kr") else (feats_orig if mode == "native_pca" else None)
            for geom in ("lorentz", "euclidean"):
                key = f"{mode}_d2_rho3.20_{geom}"
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                net = MHRON31Net(
                    enc.model.visual, calib, num_tasks=4, geom_dim=2, num_quad=128, geometry=geom,
                    geom_v31=1, field_v31=1, r0_cone=0.5, mu_min=0.1,
                    rho_max_v31=3.20, dir_init_mode=mode, native_feats=feats, use_checkpoint=False,
                )
                net.eval()
                with torch.no_grad():
                    _, pR, pW = net.encode_ports()
                    kl_al = eval_matched_kl_alignment(net, pR, pW, bench_kl)
                dist_cov = _collect_distinguishability_and_cov(net)
                q1[key] = {"matched_kl_alignment": kl_al, **dist_cov}
                del net
                torch.cuda.empty_cache()

                comb = kl_al["combined_energy"]
                print(
                    f"[Q1 {key:32s}] rw={kl_al['rw']['dir_auroc']:.3f} res={kl_al['res']['dir_auroc']:.3f} "
                    f"ov={kl_al['ov']['dir_auroc']:.3f} qk={kl_al['qk']['dir_auroc']:.3f} | "
                    f"comb_dir_au={comb['dir_auroc']:.3f}(sp={comb['dir_sp']:+.3f}) comb_sup_au={comb['sup_auroc']:.3f}(sp={comb['sup_sp']:+.3f}) | "
                    f"Deff/d={dist_cov['D_eff_ratio']:.3f} L_er={dist_cov['support_redundancy']['Lhat_R']['erank_PR']:.1f} "
                    f"P_cos={dist_cov['support_redundancy']['phi_R']['pair_cos_mean']:.3f} hit1={dist_cov['by_Q']['Q128']['frac_ports_hit_ge1']:.4f}",
                    flush=True,
                )

        # Pick best native_kr mode
        best_kr, best_sc = "native_kr_bal", -1.0
        for m in ("native_kr_bal", "native_kr_pca"):
            rl = q1[f"{m}_d2_rho3.20_lorentz"]
            re = q1[f"{m}_d2_rho3.20_euclidean"]
            valid = (rl["D_eff_ratio"] >= 0.70) and (re["D_eff_ratio"] >= 0.70)
            sc = 0.5 * (
                (rl["matched_kl_alignment"]["combined_energy"]["dir_auroc"] + rl["matched_kl_alignment"]["combined_energy"]["sup_auroc"])
                + (re["matched_kl_alignment"]["combined_energy"]["dir_auroc"] + re["matched_kl_alignment"]["combined_energy"]["sup_auroc"])
            )
            print(f"[SelectKR {m}] valid={valid} score={sc:.4f}", flush=True)
            if valid and sc > best_sc:
                best_sc, best_kr = sc, m

        # Q2: Saturation & Grad Audit at rho_max = 3.20 vs 4.00
        batches = []
        for t in TASKS_4:
            im, lb = next(iter(val_dict[t].train_loader))
            batches.append((im.to(device), lb.to(device)))
        q2 = {}
        for rho_m in (3.20, 4.00):
            for geom in ("lorentz", "euclidean"):
                k2 = f"{best_kr}_d2_rho{rho_m:.2f}_{geom}"
                q2[k2] = _audit_rho_and_grads(enc.model.visual, wrapper, heads, batches, calib, feats_kr, device, best_kr, geom, rho_m)
                gs = q2[k2]["grad_summary"]
                print(
                    f"[Q2 {k2:30s}] c0={q2[k2]['c0_port']:+.2f} sig(c0)={q2[k2]['sigma_at_c0_port']:.4f} "
                    f"rho[p05,p50,p95]=[{q2[k2]['rho_R']['p05']:.2f},{q2[k2]['rho_R']['p50']:.2f},{q2[k2]['rho_R']['p95']:.2f}] "
                    f"sat98={q2[k2]['frac_sigma_gt_098']:.3f} PR={q2[k2]['local_PR']['p50']:.4f} L_er={q2[k2]['Lhat_R_erank_PR']:.1f} | "
                    f"grad_rms(u={gs['anchor_u_w']['rms']:.2e}, b={gs['anchor_b_w']['rms']:.2e}, c={gs['anchor_c_w']['rms']:.2e}, g={gs['anchor_g_w']['rms']:.2e})",
                    flush=True,
                )

        os.makedirs("results", exist_ok=True)
        with open("results/selected_kr_mode.txt", "w", encoding="utf-8") as fp:
            fp.write(best_kr + "\n")
        payload = {"selected_kr_mode": best_kr, "n_pos_evals_S_causal": feats_kr["n_pos_evals"], "q1_matched_kl_and_dist": q1, "q2_rho_saturation_and_grads": q2}
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"AUDIT_PRE_DONE selected_kr={best_kr} in {time.perf_counter()-t0:.1f}s", flush=True)

    elif args.phase == "kr_l2":
        feats_kr = build_or_load_native_kr_features(enc.model.visual, calib)
        feats_kr_l2 = build_or_load_native_kr_l2_features(enc.model.visual, calib)
        bench_kl = build_matched_kl_operator_benchmark(enc.model.visual, calib, device=device)
        print(f"[AuditKRL2] S_causal(kr_l2) pos_evals={feats_kr_l2['n_pos_evals']} bench ready in {time.perf_counter()-t0:.1f}s", flush=True)

        kl_results = {}
        for mode in ("native_kr_bal", "native_kr_l2_pca", "native_kr_l2_bal"):
            feats = feats_kr_l2 if mode.startswith("native_kr_l2") else feats_kr
            for geom in ("lorentz", "euclidean"):
                key = f"{mode}_d2_rho4.00_{geom}"
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                net = MHRON31Net(
                    enc.model.visual, calib, num_tasks=4, geom_dim=2, num_quad=256, geometry=geom,
                    geom_v31=1, field_v31=1, r0_cone=0.5, mu_min=0.1,
                    rho_max_v31=4.00, dir_init_mode=mode, native_feats=feats, use_checkpoint=False,
                )
                net.eval()
                with torch.no_grad():
                    _, pR, pW = net.encode_ports()
                    kl_al = eval_matched_kl_alignment(net, pR, pW, bench_kl)
                dist_cov = _collect_distinguishability_and_cov(net)
                kl_results[key] = {"matched_kl_alignment": kl_al, **dist_cov}
                del net
                torch.cuda.empty_cache()

                comb_r = kl_al["combined_energy"]
                comb_c = kl_al["comb_cos"]
                print(
                    f"[KRL2 {key:34s}] rw={kl_al['rw']['dir_auroc']:.3f} | "
                    f"cos(res={kl_al['res_cos']['dir_auroc']:.3f},ov={kl_al['ov_cos']['dir_auroc']:.3f},qk={kl_al['qk_cos']['dir_auroc']:.3f},comb={comb_c['dir_auroc']:.3f}/sup={comb_c['sup_auroc']:.3f}) | "
                    f"raw(comb={comb_r['dir_auroc']:.3f}/sup={comb_r['sup_auroc']:.3f}) | "
                    f"Deff/d={dist_cov['D_eff_ratio']:.3f} L_er={dist_cov['support_redundancy']['Lhat_R']['erank_PR']:.1f} P_cos={dist_cov['support_redundancy']['phi_R']['pair_cos_mean']:.3f}",
                    flush=True,
                )

        gc_rho4 = {}
        with torch.no_grad():
            for mode in ("native_kr_bal", "native_kr_l2_bal"):
                feats = feats_kr_l2 if mode.startswith("native_kr_l2") else feats_kr
                gc_rho4[mode] = {}
                for cname, geom, gv31, fv31 in [("3.1_geo_lor", "lorentz", 1, 0), ("3.1_full_lor", "lorentz", 1, 1), ("3.1_full_euc", "euclidean", 1, 1)]:
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    net = MHRON31Net(
                        enc.model.visual, calib, num_tasks=4, geom_dim=2, num_quad=256, geometry=geom,
                        geom_v31=gv31, field_v31=fv31, r0_cone=0.5, mu_min=0.1,
                        rho_max_v31=4.00, dir_init_mode=mode, native_feats=feats, use_checkpoint=False,
                    )
                    m256 = _gate_c_metrics_for_net(net, 256)
                    cond_rad = (m256["min_geodesic_radius_all"] > 0.5) and (m256["rad_R"]["p05"] < 1.0) and (m256["rad_R"]["p95"] > 3.0)
                    cond_pr = 0.10 <= m256["local_PR"]["p50"] <= 0.25
                    cond_cone = (m256["exact_cone_cov"]["mean"] >= 0.02) and (m256["frac_ports_hit_ge1"] >= 0.50)
                    gc_rho4[mode][cname] = {
                        "passed": bool(cond_rad and cond_pr and cond_cone),
                        "checks": {"rad_spread": cond_rad, "local_PR": cond_pr, "cone_cov_and_hit": cond_cone},
                        "c0_port": float(net.c0_port.item()),
                        "sigma_at_c0_port": float(torch.sigmoid(net.c0_port).item()),
                        "Q256": m256,
                    }
                    print(
                        f"[Gc256 rho=4.00 {mode:14s} {cname:12s}] PR={m256['local_PR']['p50']:.4f} ccov={m256['exact_cone_cov']['mean']:.4f} "
                        f"hit={m256['frac_ports_hit_ge1']:.4f} sat98={m256['rho_saturation']['frac_sigma_gt_098']:.3f} "
                        f"R_in={m256['R_inside_abs']['p50']:.3f} Chier={m256['C_hier_R']['mean']:.4f} -> {'PASS' if (cond_rad and cond_pr and cond_cone) else 'FAIL'}",
                        flush=True,
                    )
                    del net
                    torch.cuda.empty_cache()

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump({"n_pos_evals_kr_l2": feats_kr_l2["n_pos_evals"], "kr_l2_audit": kl_results, "gc_q256_rho4": gc_rho4}, fp, indent=2)
        print(f"AUDIT_KRL2_DONE in {time.perf_counter()-t0:.1f}s", flush=True)

    else:
        with open(args.out, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        q3 = {}
        for tag in ("smoke_kr_q128", "smoke_kr_q256"):
            ckpt_p = f"checkpoints/{tag}_last.pt"
            q3[f"{tag}_step0"] = _eval_ckpt_stability(ckpt_p, False, enc, wrapper, heads, calib, val_dict, device)
            q3[f"{tag}_step50"] = _eval_ckpt_stability(ckpt_p, True, enc, wrapper, heads, calib, val_dict, device)
            print(
                f"[Q3 {tag}] step0 dW(128/256 vs 512)=({q3[f'{tag}_step0']['rel_dW_128_vs_512']:.3f}/{q3[f'{tag}_step0']['rel_dW_256_vs_512']:.3f}) | "
                f"step50 dW(128/256 vs 512)=({q3[f'{tag}_step50']['rel_dW_128_vs_512']:.3f}/{q3[f'{tag}_step50']['rel_dW_256_vs_512']:.3f}) "
                f"acc(128/256/512)=({q3[f'{tag}_step50']['val_mean_acc_by_Q']['Q128']:.2f}/{q3[f'{tag}_step50']['val_mean_acc_by_Q']['Q256']:.2f}/{q3[f'{tag}_step50']['val_mean_acc_by_Q']['Q512']:.2f})",
                flush=True,
            )
        payload["q3_integral_stability"] = q3
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"AUDIT_POST_DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
