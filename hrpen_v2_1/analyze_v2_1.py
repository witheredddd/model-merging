import argparse
import json
import math
import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hlof_net import HyperbolicLocalOperatorField
from lorentz_ops import lorentz_log_o, lorentz_radius
from vit_wrapper import FrozenCLIPViTWithDelta


def load_hlof(ckpt_path: str, clip_visual, device: torch.device) -> HyperbolicLocalOperatorField:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    num_tasks = 1 if args["mode"] == "single_svhn" else len(TASKS_4)
    hlof = HyperbolicLocalOperatorField(
        clip_visual,
        num_tasks=num_tasks,
        num_points=int(args.get("num_points", 4)),
        geometry=args["geometry"],
        use_native_stream=bool(args.get("use_native_stream", 1)),
        use_spatial_contrast=bool(args.get("use_spatial_contrast", 1)),
        nat_init_scale=float(args.get("nat_init_scale", 10.0)),
        perturb_std=float(args.get("perturb_std", 0.06)),
        use_checkpoint=False,
    ).to(device)
    hlof.load_state_dict(ckpt["hlof_state"])
    hlof.eval()
    return hlof


def make_12block_deltas(dW1: torch.Tensor, dW2: torch.Tensor, device: torch.device):
    out1 = torch.zeros((12, 3072, 768), dtype=torch.float32, device=device)
    out2 = torch.zeros((12, 768, 3072), dtype=torch.float32, device=device)
    out1[4:12] = dW1.float().to(device)
    out2[4:12] = dW2.float().to(device)
    return out1, out2


@torch.no_grad()
def svhn_causal_restoration(wrapper12, svhn_head, val_loader, dW1_8, dW2_8, device) -> Dict:
    dW1_12, dW2_12 = make_12block_deltas(dW1_8, dW2_8, device)
    full = evaluate_task(wrapper12, svhn_head, val_loader, device, dW1_12, dW2_12, use_bf16=False)

    def _eval_keep(keep_blocks: List[int]) -> Dict:
        m1 = torch.zeros_like(dW1_12)
        m2 = torch.zeros_like(dW2_12)
        for b in keep_blocks:
            m1[b] = dW1_12[b]
            m2[b] = dW2_12[b]
        ev = evaluate_task(wrapper12, svhn_head, val_loader, device, m1, m2, use_bf16=False)
        ev["delta_acc"] = round(ev["acc"] - full["acc"], 4)
        ev["delta_ce"] = round(ev["ce"] - full["ce"], 4)
        return ev

    segs = {
        "restore_B5_B8_keep_B9_B12": _eval_keep([8, 9, 10, 11]),
        "restore_B9_B12_keep_B5_B8": _eval_keep([4, 5, 6, 7]),
    }
    singles = {f"B{b+1}": _eval_keep([x for x in range(4, 12) if x != b]) for b in range(4, 12)}
    return {"full": full, "segments": segs, "single_block_restore": singles}


@torch.no_grad()
def extract_svhn_features(visual, dW1_8, dW2_8, loader: DataLoader, device) -> Dict:
    dW1_12, dW2_12 = make_12block_deltas(dW1_8, dW2_8, device)
    n_tot = len(loader.dataset)
    cls_buf = torch.empty((n_tot, 12, 768), dtype=torch.float16)
    patch_buf = torch.empty((n_tot, 12, 768), dtype=torch.float16)
    final_buf = torch.empty((n_tot, 512), dtype=torch.float16)
    labels_buf = torch.empty((n_tot,), dtype=torch.long)

    offset = 0
    for imgs, labels in loader:
        bs = imgs.shape[0]
        x = visual.conv1(imgs.to(device, non_blocking=True).float())
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.float() + torch.zeros(bs, 1, x.shape[-1], dtype=torch.float32, device=device)
        x = torch.cat([cls_tok, x], dim=1) + visual.positional_embedding.float()
        x = visual.ln_pre(visual.patch_dropout(x)).permute(1, 0, 2)

        for idx, block in enumerate(visual.transformer.resblocks):
            x = x + block.ls_1(block.attention(block.ln_1(x)))
            mlp = block.mlp
            x_ln2 = block.ln_2(x)
            u = F.linear(x_ln2, mlp.c_fc.weight.float() + dW1_12[idx], mlp.c_fc.bias.float())
            y = F.linear(mlp.gelu(u), mlp.c_proj.weight.float() + dW2_12[idx], mlp.c_proj.bias.float())
            x = x + block.ls_2(y)
            cls_buf[offset : offset + bs, idx] = x[0].half().cpu()
            patch_buf[offset : offset + bs, idx] = x[1:].mean(dim=0).half().cpu()

        x_out = x.permute(1, 0, 2)
        pooled = x_out.mean(dim=1) if visual.global_average_pool else x_out[:, 0]
        pooled = visual.ln_post(pooled)
        if visual.proj is not None:
            pooled = pooled @ visual.proj.float()
        final_buf[offset : offset + bs] = pooled.half().cpu()
        labels_buf[offset : offset + bs] = labels.long()
        offset += bs
    return {"cls": cls_buf, "patch": patch_buf, "final_512": final_buf, "labels": labels_buf}


def train_probe(x_tr, y_tr, x_va, y_va, device):
    with torch.enable_grad():
        torch.manual_seed(42)
        xt = x_tr.to(device).float()
        xv = x_va.to(device).float()
        yt, yv = y_tr.to(device), y_va.to(device)
        mean = xt.mean(dim=0, keepdim=True)
        std = xt.std(dim=0, keepdim=True).clamp_min(1e-5)
        xt_n, xv_n = (xt - mean) / std, (xv - mean) / std
        clf = nn.Linear(xt_n.shape[1], 10).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(clf(xt_n), yt)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        vl = clf(xv_n)
        return {
            "acc": round(float((vl.argmax(dim=-1) == yv).float().mean().item() * 100.0), 4),
            "ce": round(float(F.cross_entropy(vl, yv).item()), 4),
        }


def run_svhn_probe_spectrum(visual, dW1_8, dW2_8, probe_tr_loader, probe_va_loader, device):
    tr = extract_svhn_features(visual, dW1_8, dW2_8, probe_tr_loader, device)
    va = extract_svhn_features(visual, dW1_8, dW2_8, probe_va_loader, device)
    cls_res = {f"B{i+1}": train_probe(tr["cls"][:, i], tr["labels"], va["cls"][:, i], va["labels"], device) for i in range(12)}
    pat_res = {f"B{i+1}": train_probe(tr["patch"][:, i], tr["labels"], va["patch"][:, i], va["labels"], device) for i in range(12)}
    fin_res = train_probe(tr["final_512"], tr["labels"], va["final_512"], va["labels"], device)
    return {"cls": cls_res, "mean_patch": pat_res, "final_512": fin_res}


def pearson_r(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return round(num / max(den, 1e-12), 4)


def effective_coverage(w: torch.Tensor) -> float:
    """Compute C_eff(z) = ((sum_j w_j)^2 / sum_j w_j^2) / N for non-negative w [N]."""
    w = w.float().clamp_min(0.0)
    s1 = float(w.sum().item())
    s2 = float((w * w).sum().item())
    if s2 <= 1e-16 or w.numel() == 0:
        return 0.0
    n_eff = (s1 * s1) / s2
    return round(n_eff / float(w.numel()), 4)


def _log_o(hlof: HyperbolicLocalOperatorField, x: torch.Tensor) -> torch.Tensor:
    return lorentz_log_o(x) if hlof.geometry == "lorentz" else x


def _radius(hlof: HyperbolicLocalOperatorField, x: torch.Tensor) -> torch.Tensor:
    return lorentz_radius(x) if hlof.geometry == "lorentz" else torch.linalg.norm(x, dim=-1)


def gromov_delta_stats(dist_mat: torch.Tensor) -> Dict:
    """Compute 4-point Gromov delta-hyperbolicity statistics over symmetric distance matrix [n, n]."""
    D = dist_mat.float()
    n = int(D.shape[0])
    if n < 4:
        return {"n": n, "diam": 0.0, "delta_max": 0.0, "delta_rel_max": 0.0, "delta_rel_p95": 0.0, "delta_rel_mean": 0.0}
    diam = float(D.max().item())
    if diam <= 1e-8:
        return {"n": n, "diam": 0.0, "delta_max": 0.0, "delta_rel_max": 0.0, "delta_rel_p95": 0.0, "delta_rel_mean": 0.0}

    mask = ~torch.eye(n, dtype=torch.bool, device=D.device)
    all_viols = []
    for w in range(n):
        G = 0.5 * (D[w].unsqueeze(1) + D[w].unsqueeze(0) - D)
        mm = torch.minimum(G.unsqueeze(2), G.unsqueeze(0)).amax(dim=1)
        viol = (mm - G).clamp_min(0.0)
        viol.fill_diagonal_(0.0)
        all_viols.append(viol[mask])
    flat_viol = torch.cat(all_viols, dim=0)
    delta_max = float(flat_viol.max().item())
    delta_mean = float(flat_viol.mean().item())
    delta_p95 = float(torch.quantile(flat_viol, 0.95).item())
    return {
        "n": n,
        "diam": round(diam, 4),
        "delta_max": round(delta_max, 4),
        "delta_rel_max": round(2.0 * delta_max / diam, 4),
        "delta_rel_p95": round(2.0 * delta_p95 / diam, 4),
        "delta_rel_mean": round(2.0 * delta_mean / diam, 4),
    }


def run_stage1_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device):
    svhn_ds = datasets_dict["SVHN"]
    svhn_head = heads["SVHN"]
    out = {}
    for name in ["s1_svhn_v21_lor", "s1_svhn_v21_euc", "s1_svhn_v21_lor_1pt", "s1_svhn_v21_lor_nocontrast"]:
        ckpt_p = f"checkpoints/{name}_final.pt"
        if not os.path.exists(ckpt_p):
            continue
        print(f"\n=== Analyzing Stage 1: {name} ===")
        hlof = load_hlof(ckpt_p, wrapper.visual, device)
        run_json = json.load(open(f"results/{name}.json", encoding="utf-8"))

        depth = {}
        for s in [1, 2, 3]:
            d1, d2 = hlof.forward_task_deltas_at_step(0, s)
            ev = evaluate_task(wrapper, svhn_head, svhn_ds.test_loader, device, d1, d2, use_bf16=False)
            depth[f"S={s}"] = ev
            print(f"  [Depth S={s}] Acc={ev['acc']:.2f}%, CE={ev['ce']:.4f}")

        with torch.no_grad():
            d1_full, d2_full, _ = hlof.forward_task_deltas(0, apply_perturb=False)
            z_stack = hlof._exp_o(hlof.task_v[0].float())
            alpha_vec = hlof.task_alphas(0)
        causal = svhn_causal_restoration(wrapper12, svhn_head, svhn_ds.test_loader, d1_full, d2_full, device)
        probes = run_svhn_probe_spectrum(wrapper.visual, d1_full, d2_full, probe_tr_loader, probe_va_loader, device)
        print(f"  [Probes] B6_Patch={probes['mean_patch']['B6']['acc']:.2f}%, B7_CLS={probes['cls']['B7']['acc']:.2f}%, fin512={probes['final_512']['acc']:.2f}%")
        print(f"  [Causal] B5_B8={causal['segments']['restore_B5_B8_keep_B9_B12']['delta_acc']:.2f}pp, B5={causal['single_block_restore']['B5']['delta_acc']:.2f}pp")

        diag = hlof.collect_field_diagnostics(0)
        flow = hlof.measure_cross_layer_flow(z_stack, alpha_vec, step_idx=0)
        out[name] = {
            "final_fp32_eval": run_json["final_fp32_eval"],
            "best_mean_acc": run_json["best_mean_acc"],
            "elapsed_sec": run_json["elapsed_sec"],
            "peak_vram_gb": run_json["peak_vram_gb"],
            "depth_ablation": depth,
            "causal_restoration": causal,
            "svhn_probes": probes,
            "final_diag": diag,
            "cross_layer_flow_s0": flow,
            "diag_history": run_json["diag_history"],
        }
    with open("results/stage1_v21_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/stage1_v21_analysis.json")


def run_stage2_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device):
    with torch.no_grad():
        zero_shot_eval = {
            task: evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, None, None, use_bf16=False)
            for task in TASKS_4
        }
        ref_list = []
        for task in TASKS_4:
            imgs, _ = next(iter(datasets_dict[task].train_loader))
            ref_list.append(imgs[:32])
        ref_images = torch.cat(ref_list, dim=0).to(device)
        ref_base_psi = F.normalize(wrapper(ref_images, None, None, use_bf16=False), p=2, dim=-1)

    def _named_mat(mat):
        return {TASKS_4[i]: {TASKS_4[j]: round(float(mat[i][j]), 4) for j in range(4)} for i in range(4)}

    models = ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_1pt", "joint4_v21_lor_nocontrast"]
    out = {}
    for name in models:
        ckpt_p = f"checkpoints/{name}_final.pt"
        if not os.path.exists(ckpt_p):
            continue
        print(f"\n=== Analyzing Stage 2: {name} ===")
        hlof = load_hlof(ckpt_p, wrapper.visual, device)
        run_json = json.load(open(f"results/{name}.json", encoding="utf-8"))
        P = hlof.num_points

        # 1. Step-depth ablation S=1..3
        depth = {}
        for s in [1, 2, 3]:
            depth[f"S={s}"] = {}
            for t_idx, task in enumerate(TASKS_4):
                d1, d2 = hlof.forward_task_deltas_at_step(t_idx, s)
                depth[f"S={s}"][task] = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1, d2, use_bf16=False)
            m = sum(depth[f"S={s}"][t]["acc"] for t in TASKS_4) / 4.0
            print(f"  [Depth S={s}] mean={m:.2f}% | " + " ".join(f"{t}:{depth[f'S={s}'][t]['acc']:.2f}%" for t in TASKS_4))

        # 2. Per-task geometry, C_eff, intra-task k/c response similarity, flows, and alignment
        task_diags = {}
        cross_flows = {}
        eff_cov = {}
        intra_response_sim = {}
        rf_R_vecs, rf_W_vecs, rf_act_masks = [], [], []
        cR_vecs, cW_vecs, hS_vecs, dw_vecs, psi_vecs = [], [], [], [], []
        single_d1, single_d2 = [], []
        all_pt_k_flat, all_pt_c_flat = [], []
        all_pt_k_layer, all_pt_c_layer = [], []
        all_pt_ceff_k, all_pt_ceff_c = [], []

        with torch.no_grad():
            f, aR, aW = hlof.encode_neurons()
            xi_R0, xi_W0 = hlof._step_directions(f, torch.zeros_like(f))

            for t_idx, task in enumerate(TASKS_4):
                task_diags[task] = hlof.collect_field_diagnostics(t_idx)
                z_stack = hlof._exp_o(hlof.task_v[t_idx].float())
                alpha_vec = hlof.task_alphas(t_idx)
                cross_flows[task] = hlof.measure_cross_layer_flow(z_stack, alpha_vec, step_idx=0)

                r_R_t = torch.zeros((hlof.N, hlof.M_ch), device=device)
                r_W_t = torch.zeros((hlof.N, hlof.M_ch), device=device)
                c_R_t = torch.zeros((hlof.N, hlof.M_ch), device=device)
                c_W_t = torch.zeros((hlof.N, hlof.M_ch), device=device)

                pt_ceff_k_R, pt_ceff_k_W, pt_ceff_k_joint, pt_ceff_abs_c = [], [], [], []
                pt_k_flat, pt_c_flat = [], []
                for p_idx in range(z_stack.shape[0]):
                    k_R, k_W, c_R, c_W = hlof.compute_point_field(aR, aW, xi_R0, xi_W0, z_stack[p_idx])
                    r_R_t += alpha_vec[p_idx] * k_R
                    r_W_t += alpha_vec[p_idx] * k_W
                    c_R_t += alpha_vec[p_idx] * c_R
                    c_W_t += alpha_vec[p_idx] * c_W

                    wR_n = k_R.mean(dim=-1)
                    wW_n = k_W.mean(dim=-1)
                    wJ_n = 0.5 * (wR_n + wW_n)
                    abs_c_n = 0.5 * (c_R.abs().mean(dim=-1) + c_W.abs().mean(dim=-1))
                    ceff_kj = effective_coverage(wJ_n)
                    ceff_ac = effective_coverage(abs_c_n)
                    pt_ceff_k_R.append(effective_coverage(wR_n))
                    pt_ceff_k_W.append(effective_coverage(wW_n))
                    pt_ceff_k_joint.append(ceff_kj)
                    pt_ceff_abs_c.append(ceff_ac)
                    all_pt_ceff_k.append(ceff_kj)
                    all_pt_ceff_c.append(ceff_ac)

                    k_layer_mass = wJ_n.view(hlof.L, hlof.M).sum(dim=-1)
                    c_layer_mass = abs_c_n.view(hlof.L, hlof.M).sum(dim=-1)
                    all_pt_k_layer.append([round(float(x), 4) for x in (k_layer_mass / k_layer_mass.sum().clamp_min(1e-8)).tolist()])
                    all_pt_c_layer.append([round(float(x), 4) for x in (c_layer_mass / c_layer_mass.sum().clamp_min(1e-8)).tolist()])

                    k_unit = F.normalize(torch.cat([k_R.reshape(-1), k_W.reshape(-1)]), p=2, dim=0)
                    c_unit = F.normalize(torch.cat([c_R.reshape(-1), c_W.reshape(-1)]), p=2, dim=0)
                    pt_k_flat.append(k_unit)
                    pt_c_flat.append(c_unit)
                    all_pt_k_flat.append(k_unit)
                    all_pt_c_flat.append(c_unit)

                eff_cov[task] = {
                    "pt_Ceff_k_R": pt_ceff_k_R,
                    "pt_Ceff_k_W": pt_ceff_k_W,
                    "pt_Ceff_k_joint": pt_ceff_k_joint,
                    "pt_Ceff_abs_c": pt_ceff_abs_c,
                    "task_Ceff_k_joint": effective_coverage(0.5 * (r_R_t.mean(dim=-1) + r_W_t.mean(dim=-1))),
                    "task_Ceff_abs_c": effective_coverage(0.5 * (c_R_t.abs().mean(dim=-1) + c_W_t.abs().mean(dim=-1))),
                }
                if P > 1:
                    k_mat = torch.stack(pt_k_flat, dim=0)
                    c_mat = torch.stack(pt_c_flat, dim=0)
                    kk = (k_mat @ k_mat.t()).tolist()
                    cc = (c_mat @ c_mat.t()).tolist()
                    k_pairs = [round(float(kk[i][j]), 4) for i in range(P) for j in range(i + 1, P)]
                    c_pairs = [round(float(cc[i][j]), 4) for i in range(P) for j in range(i + 1, P)]
                    intra_response_sim[task] = {
                        "intra_k_cos": k_pairs,
                        "intra_k_cos_mean": round(sum(k_pairs) / len(k_pairs), 4),
                        "intra_c_cos": c_pairs,
                        "intra_c_cos_mean": round(sum(c_pairs) / len(c_pairs), 4),
                    }

                rf_R_vecs.append(r_R_t.reshape(-1).cpu())
                rf_W_vecs.append(r_W_t.reshape(-1).cpu())
                rf_act_masks.append(((r_R_t > 0).any(dim=-1) | (r_W_t > 0).any(dim=-1)).cpu())
                cR_vecs.append(F.normalize(c_R_t.reshape(-1), p=2, dim=0).cpu())
                cW_vecs.append(F.normalize(c_W_t.reshape(-1), p=2, dim=0).cpu())

                h = torch.zeros_like(f)
                for _ in range(hlof.S):
                    h, _ = hlof._evolve_one_step(f, h, aR, aW, z_stack, alpha_vec)
                hS_vecs.append(F.normalize(h.reshape(-1), p=2, dim=0).cpu())

                dw1, dw2 = hlof.decode_deltas(f, h)
                single_d1.append(dw1)
                single_d2.append(dw2)
                dw_vecs.append(F.normalize(torch.cat([dw1.reshape(-1), dw2.reshape(-1)], dim=0).float(), p=2, dim=0).cpu())

                feats_t = wrapper(ref_images, dw1, dw2, use_bf16=False)
                psi_t = F.normalize(feats_t, p=2, dim=-1) - ref_base_psi
                psi_vecs.append(F.normalize(psi_t.reshape(-1), p=2, dim=0).cpu())

            def _cos_mat(vecs):
                m = torch.stack(vecs, dim=0)
                return (m @ m.t()).tolist()

            rf_jacc_mat = [[0.0] * 4 for _ in range(4)]
            rf_wiou_mat = [[0.0] * 4 for _ in range(4)]
            rf_wcos_mat = [[0.0] * 4 for _ in range(4)]
            flow_cos_mat = [[0.0] * 4 for _ in range(4)]
            for i in range(4):
                ri = torch.cat([rf_R_vecs[i], rf_W_vecs[i]])
                fi = torch.tensor(cross_flows[TASKS_4[i]]["flow_R_frac"]).reshape(-1)
                for j in range(4):
                    inter = float((rf_act_masks[i] & rf_act_masks[j]).sum().item())
                    uni = float((rf_act_masks[i] | rf_act_masks[j]).sum().clamp_min(1).item())
                    rf_jacc_mat[i][j] = inter / uni
                    rj = torch.cat([rf_R_vecs[j], rf_W_vecs[j]])
                    rf_wiou_mat[i][j] = float(torch.minimum(ri, rj).sum().item() / torch.maximum(ri, rj).sum().clamp_min(1e-8).item())
                    rf_wcos_mat[i][j] = float(F.cosine_similarity(ri.unsqueeze(0), rj.unsqueeze(0)).item())
                    fj = torch.tensor(cross_flows[TASKS_4[j]]["flow_R_frac"]).reshape(-1)
                    flow_cos_mat[i][j] = float(F.cosine_similarity(fi.unsqueeze(0), fj.unsqueeze(0)).item())

            cR_cos = _cos_mat(cR_vecs)
            cW_cos = _cos_mat(cW_vecs)
            hS_cos = _cos_mat(hS_vecs)
            dw_cos = _cos_mat(dw_vecs)
            psi_cos = _cos_mat(psi_vecs)

        print("  [C_eff]", {t: (eff_cov[t]["task_Ceff_k_joint"], eff_cov[t]["task_Ceff_abs_c"]) for t in TASKS_4})
        if intra_response_sim:
            print("  [Intra sim k/c]", {t: (intra_response_sim[t]["intra_k_cos_mean"], intra_response_sim[t]["intra_c_cos_mean"]) for t in TASKS_4})
        print(f"  [Align MNIST-SVHN] wIOU={rf_wiou_mat[1][2]:.4f}, cR={cR_cos[1][2]:.4f}, hS={hS_cos[1][2]:.4f}, dW={dw_cos[1][2]:.4f}, Psi={psi_cos[1][2]:.4f}")
        print(f"  [Align DTD-SVHN  ] wIOU={rf_wiou_mat[0][2]:.4f}, cR={cR_cos[0][2]:.4f}, hS={hS_cos[0][2]:.4f}, dW={dw_cos[0][2]:.4f}, Psi={psi_cos[0][2]:.4f}")

        # 3. Zero-shot 2-task EC composition across ALL 6 task pairs
        ec_2pt_all = {}
        wious, wcos_list, nonadds = [], [], []
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for i, j in pairs:
            tA, tB = TASKS_4[i], TASKS_4[j]
            pkey = f"{tA}+{tB}"
            with torch.no_grad():
                v_cat = [p for p in hlof.task_v[i]] + [p for p in hlof.task_v[j]]
                a_cat = [a for a in hlof.task_alphas(i)] + [a for a in hlof.task_alphas(j)]
                dw1_c, dw2_c, _ = hlof.forward_capability_field(v_cat, a_cat)
                rel_na = float(
                    (torch.linalg.norm(dw1_c - (single_d1[i] + single_d1[j])) + torch.linalg.norm(dw2_c - (single_d2[i] + single_d2[j])))
                    / (torch.linalg.norm(single_d1[i] + single_d1[j]) + torch.linalg.norm(single_d2[i] + single_d2[j]) + 1e-8)
                )
            evA = evaluate_task(wrapper, heads[tA], datasets_dict[tA].test_loader, device, dw1_c, dw2_c, use_bf16=False)
            evB = evaluate_task(wrapper, heads[tB], datasets_dict[tB].test_loader, device, dw1_c, dw2_c, use_bf16=False)
            evA["delta_vs_single"] = round(evA["acc"] - run_json["final_fp32_eval"][tA]["acc"], 2)
            evB["delta_vs_single"] = round(evB["acc"] - run_json["final_fp32_eval"][tB]["acc"], 2)
            ec_2pt_all[pkey] = {
                "rf_jaccard": round(rf_jacc_mat[i][j], 4),
                "rf_weighted_iou": round(rf_wiou_mat[i][j], 4),
                "rf_weighted_cos": round(rf_wcos_mat[i][j], 4),
                "rel_nonadditivity": round(rel_na, 4),
                tA: evA,
                tB: evB,
                "mean_2task_acc": round(0.5 * (evA["acc"] + evB["acc"]), 2),
            }
            wious.append(rf_wiou_mat[i][j])
            wcos_list.append(rf_wcos_mat[i][j])
            nonadds.append(rel_na)
            print(f"  [EC 2pt {pkey:13s}] wIOU={rf_wiou_mat[i][j]:.3f}, na={rel_na:.3f} | {tA}={evA['acc']:.2f}%({evA['delta_vs_single']:+.2f}), {tB}={evB['acc']:.2f}%({evB['delta_vs_single']:+.2f})")

        rf_nonadd_corr = {
            "pearson_wIOU_vs_nonadd": pearson_r(wious, nonadds),
            "pearson_wCos_vs_nonadd": pearson_r(wcos_list, nonadds),
        }

        # 4. 4-Task Joint EC Configuration (raw union alpha_scale=1.0 & normalized alpha_scale=0.5)
        ec_4pt = {}
        for scale_tag, ascale in [("scale1.0", 1.0), ("scale0.5", 0.5)]:
            with torch.no_grad():
                v_4, a_4 = [], []
                for idx_t in range(4):
                    v_4.extend([p for p in hlof.task_v[idx_t]])
                    a_4.extend([ascale * a for a in hlof.task_alphas(idx_t)])
                dw1_4, dw2_4, _ = hlof.forward_capability_field(v_4, a_4)
                sum1 = ascale * sum(single_d1)
                sum2 = ascale * sum(single_d2)
                na4 = float(
                    (torch.linalg.norm(dw1_4 - sum1) + torch.linalg.norm(dw2_4 - sum2))
                    / (torch.linalg.norm(sum1) + torch.linalg.norm(sum2) + 1e-8)
                )
            ev_4 = {task: evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, dw1_4, dw2_4, use_bf16=False) for task in TASKS_4}
            m4 = sum(ev_4[t]["acc"] for t in TASKS_4) / 4.0
            ec_4pt[scale_tag] = {"mean_4task_acc": round(m4, 2), "rel_nonadditivity": round(na4, 4), "tasks": ev_4}
            print(f"  [EC 4pt {scale_tag}] mean={m4:.2f}%, na={na4:.4f} | " + " ".join(f"{t}:{ev_4[t]['acc']:.2f}%" for t in TASKS_4))

        # 5. Functional Response Matrix M_{t,p}: Within-task LOO & Joint 4-task LOO
        within_loo = {}
        if P > 1:
            for t_idx, task in enumerate(TASKS_4):
                full_ev = run_json["final_fp32_eval"][task]
                pts_res = []
                for p_drop in range(P):
                    with torch.no_grad():
                        v_keep = [hlof.task_v[t_idx][k] for k in range(P) if k != p_drop]
                        a_keep = [hlof.task_alphas(t_idx)[k] for k in range(P) if k != p_drop]
                        d1_l, d2_l, _ = hlof.forward_capability_field(v_keep, a_keep)
                    ev_l = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1_l, d2_l, use_bf16=False)
                    pts_res.append({
                        "point": p_drop,
                        "acc": round(ev_l["acc"], 2),
                        "ce": round(ev_l["ce"], 4),
                        "delta_ce": round(ev_l["ce"] - full_ev["ce"], 4),
                        "delta_acc": round(ev_l["acc"] - full_ev["acc"], 2),
                    })
                within_loo[task] = pts_res
            print("  [Within LOO dAcc]", {t: [x["delta_acc"] for x in within_loo[t]] for t in TASKS_4})

        # Joint 4-task cross-task LOO (starting from S_joint at scale=0.5)
        joint_base = ec_4pt["scale0.5"]["tasks"]
        joint_v_flat = [(idx_t, p_i, hlof.task_v[idx_t][p_i], 0.5 * hlof.task_alphas(idx_t)[p_i]) for idx_t in range(4) for p_i in range(P)]
        joint_cross_loo = {task: [] for task in TASKS_4}
        for rm_idx, (src_t, src_p, _, _) in enumerate(joint_v_flat):
            with torch.no_grad():
                v_sub = [item[2] for idx_v, item in enumerate(joint_v_flat) if idx_v != rm_idx]
                a_sub = [item[3] for idx_v, item in enumerate(joint_v_flat) if idx_v != rm_idx]
                d1_s, d2_s, _ = hlof.forward_capability_field(v_sub, a_sub)
            for t_idx, task in enumerate(TASKS_4):
                ev_s = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1_s, d2_s, use_bf16=False)
                joint_cross_loo[task].append({
                    "removed": f"{TASKS_4[src_t]}_p{src_p}",
                    "delta_ce": round(ev_s["ce"] - joint_base[task]["ce"], 4),
                    "delta_acc": round(ev_s["acc"] - joint_base[task]["acc"], 2),
                })

        # 6. Cross-task point substitution & Local Geodesic Perturbation Stability + SVHN Probes (main pair)
        point_substitution = geodesic_perturbation = svhn_causal = svhn_probes = None
        if name in ("joint4_v21_lor", "joint4_v21_euc"):
            point_substitution = {}
            for target_idx, target_task in [(2, "SVHN"), (0, "DTD")]:
                base_ev = run_json["final_fp32_eval"][target_task]
                sub_list = []
                for donor_idx, donor_task in enumerate(TASKS_4):
                    with torch.no_grad():
                        v_sub = [hlof.task_v[donor_idx][0]] + [hlof.task_v[target_idx][k] for k in range(1, P)]
                        a_sub = [hlof.task_alphas(target_idx)[k] for k in range(P)]
                        d1_sub, d2_sub, _ = hlof.forward_capability_field(v_sub, a_sub)
                    ev_sub = evaluate_task(wrapper, heads[target_task], datasets_dict[target_task].test_loader, device, d1_sub, d2_sub, use_bf16=False)
                    sub_list.append({
                        "donor": f"{donor_task}_p0",
                        "acc": round(ev_sub["acc"], 2),
                        "ce": round(ev_sub["ce"], 4),
                        "delta_ce": round(ev_sub["ce"] - base_ev["ce"], 4),
                        "delta_acc": round(ev_sub["acc"] - base_ev["acc"], 2),
                    })
                point_substitution[target_task] = sub_list

            geodesic_perturbation = {}
            for sigma in [0.05, 0.10, 0.20]:
                d_accs, d_ces = [], []
                per_task_delta = {t: [] for t in TASKS_4}
                for seed_i in range(3):
                    gen_g = torch.Generator(device=device).manual_seed(1000 + seed_i)
                    for t_idx, task in enumerate(TASKS_4):
                        with torch.no_grad():
                            z_t = hlof._exp_o(hlof.task_v[t_idx].float())
                            eps = torch.randn(z_t.shape, generator=gen_g, device=device, dtype=torch.float32)
                            eps = F.normalize(eps, p=2, dim=-1) * float(sigma)
                            z_p = hlof._exp_from_o_tangent(z_t, eps)
                            a_t = hlof.task_alphas(t_idx)
                            d1_p, d2_p, _ = hlof._forward_from_z(z_p, a_t)
                        ev_p = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1_p, d2_p, use_bf16=False)
                        da = ev_p["acc"] - run_json["final_fp32_eval"][task]["acc"]
                        dc = ev_p["ce"] - run_json["final_fp32_eval"][task]["ce"]
                        d_accs.append(da)
                        d_ces.append(dc)
                        per_task_delta[task].append(da)
                geodesic_perturbation[f"sigma_{sigma:.2f}"] = {
                    "mean_delta_acc": round(sum(d_accs) / len(d_accs), 3),
                    "mean_delta_ce": round(sum(d_ces) / len(d_ces), 4),
                    "per_task_mean_delta_acc": {t: round(sum(per_task_delta[t]) / 3.0, 2) for t in TASKS_4},
                }
            print("  [Perturb dAcc]", {k: v["mean_delta_acc"] for k, v in geodesic_perturbation.items()})

            svhn_causal = svhn_causal_restoration(wrapper12, heads["SVHN"], datasets_dict["SVHN"].test_loader, single_d1[2], single_d2[2], device)
            svhn_probes = run_svhn_probe_spectrum(wrapper.visual, single_d1[2], single_d2[2], probe_tr_loader, probe_va_loader, device)
            print(f"  [SVHN Probes] B6_Patch={svhn_probes['mean_patch']['B6']['acc']:.2f}%, B7_CLS={svhn_probes['cls']['B7']['acc']:.2f}%")

        # 7. Unified-space geometric stratification, anchor layer hierarchy, 4x16 single-point attribution, Gromov delta
        K_pts = 4 * P
        labels_k = [f"{TASKS_4[idx_t]}_p{p_i}" for idx_t in range(4) for p_i in range(P)]
        with torch.no_grad():
            v_all = torch.cat([hlof.task_v[idx_t].float() for idx_t in range(4)], dim=0)
            z_all = hlof._exp_o(v_all)
            alphas_all = torch.cat([hlof.task_alphas(idx_t) for idx_t in range(4)], dim=0)
            r_all = _radius(hlof, z_all)
            D_pts = torch.sqrt(hlof._dist_sq(z_all.unsqueeze(1), z_all.unsqueeze(0)).clamp_min(0.0))
            v_unit = F.normalize(v_all, p=2, dim=-1)
            ang_cos_mat = v_unit @ v_unit.t()
            k_all_mat = torch.stack(all_pt_k_flat, dim=0)
            c_all_mat = torch.stack(all_pt_c_flat, dim=0)
            k_cos_mat = k_all_mat @ k_all_mat.t()
            c_cos_mat = c_all_mat @ c_all_mat.t()

            within_dists = [float(D_pts[i, j].item()) for i in range(K_pts) for j in range(i + 1, K_pts) if (i // P) == (j // P)]
            between_dists = [float(D_pts[i, j].item()) for i in range(K_pts) for j in range(i + 1, K_pts) if (i // P) != (j // P)]
            within_mean = round(sum(within_dists) / len(within_dists), 4) if within_dists else None
            between_mean = round(sum(between_dists) / len(between_dists), 4) if between_dists else None
            bw_ratio = round(between_mean / max(within_mean, 1e-8), 4) if (within_mean is not None and between_mean is not None) else None

            pair_geom = {}
            for ti, tj in pairs:
                pkey = f"{TASKS_4[ti]}+{TASKS_4[tj]}"
                d_sub = D_pts[ti * P : (ti + 1) * P, tj * P : (tj + 1) * P]
                a_sub_g = ang_cos_mat[ti * P : (ti + 1) * P, tj * P : (tj + 1) * P]
                c_sub_g = c_cos_mat[ti * P : (ti + 1) * P, tj * P : (tj + 1) * P]
                pair_geom[pkey] = {
                    "min_geod_dist": round(float(d_sub.min().item()), 4),
                    "mean_geod_dist": round(float(d_sub.mean().item()), 4),
                    "mean_ang_cos": round(float(a_sub_g.mean().item()), 4),
                    "mean_c_cos": round(float(c_sub_g.mean().item()), 4),
                }

            # Anchor layer hierarchy across B5..B12
            aR_blk = aR.view(hlof.L, hlof.M, hlof.M_ch, hlof.d)
            aW_blk = aW.view(hlof.L, hlof.M, hlof.M_ch, hlof.d)
            rR_blk = _radius(hlof, aR_blk)
            rW_blk = _radius(hlof, aW_blk)
            q_probs = torch.tensor([0.1, 0.5, 0.9], device=device)

            def _layer_rad_stats(r_blk: torch.Tensor) -> Dict:
                res = {}
                for l_idx in range(hlof.L):
                    rf = r_blk[l_idx].reshape(-1).float()
                    qs = torch.quantile(rf, q_probs)
                    res[f"B{l_idx + 5}"] = {
                        "mean": round(float(rf.mean().item()), 4),
                        "std": round(float(rf.std().item()), 4),
                        "p10": round(float(qs[0].item()), 4),
                        "p50": round(float(qs[1].item()), 4),
                        "p90": round(float(qs[2].item()), 4),
                    }
                return res

            vR_blk = _log_o(hlof, aR_blk)
            vW_blk = _log_o(hlof, aW_blk)
            vR_mean = vR_blk.mean(dim=(1, 2))
            vW_mean = vW_blk.mean(dim=(1, 2))
            cR_man = hlof._exp_o(vR_mean)
            cW_man = hlof._exp_o(vW_mean)
            l_dist_R = torch.sqrt(hlof._dist_sq(cR_man.unsqueeze(1), cR_man.unsqueeze(0)).clamp_min(0.0))
            l_dist_W = torch.sqrt(hlof._dist_sq(cW_man.unsqueeze(1), cW_man.unsqueeze(0)).clamp_min(0.0))
            vRm_u = F.normalize(vR_mean, p=2, dim=-1)
            vWm_u = F.normalize(vW_mean, p=2, dim=-1)
            l_acos_R = vRm_u @ vRm_u.t()
            l_acos_W = vWm_u @ vWm_u.t()

            pt_to_layer_dist = []
            for k_idx in range(K_pts):
                zk = z_all[k_idx].view(1, 1, 1, hlof.d)
                d_r = torch.sqrt(hlof._dist_sq(aR_blk, zk).clamp_min(0.0)).mean(dim=(1, 2))
                d_w = torch.sqrt(hlof._dist_sq(aW_blk, zk).clamp_min(0.0)).mean(dim=(1, 2))
                pt_to_layer_dist.append([round(float(x), 4) for x in (0.5 * (d_r + d_w)).tolist()])

            idx_sub = torch.linspace(0, hlof.M - 1, 32).round().long().to(device)
            v_anc_sub = 0.5 * (vR_blk[:, idx_sub].mean(dim=2) + vW_blk[:, idx_sub].mean(dim=2))
            r_anc_sub = 0.5 * (rR_blk[:, idx_sub].mean(dim=2) + rW_blk[:, idx_sub].mean(dim=2))
            anchor_sample = {
                "block_ids": [5 + l_idx for l_idx in range(hlof.L) for _ in range(32)],
                "v_tangent_mean": [[round(float(x), 4) for x in row] for row in v_anc_sub.reshape(-1, hlof.d).tolist()],
                "radii": [round(float(x), 4) for x in r_anc_sub.reshape(-1).tolist()],
            }

            # Gromov delta-hyperbolicity on capability points and points + 64 anchors
            gd_pts = gromov_delta_stats(D_pts)
            idx_g = torch.linspace(0, hlof.M - 1, 8).round().long().to(device)
            aR_g = aR_blk[:, idx_g, 0, :].reshape(-1, hlof.d)
            comb_pts = torch.cat([z_all, aR_g], dim=0)
            D_comb = torch.sqrt(hlof._dist_sq(comb_pts.unsqueeze(1), comb_pts.unsqueeze(0)).clamp_min(0.0))
            gd_comb = gromov_delta_stats(D_comb)

        # Single-point activation 4 x K capability attribution
        sp_per_point = []
        spec_list, helpful_list, early_list, loo_cross_list = [], [], [], []
        for k_idx in range(K_pts):
            src_t = k_idx // P
            src_p = k_idx % P
            home_task = TASKS_4[src_t]
            with torch.no_grad():
                d1_1, d2_1, _ = hlof.forward_capability_field([v_all[k_idx]], [alphas_all[k_idx]])
            per_task_ev = {}
            ce_gain_sum = 0.0
            n_helpful = 0
            n_harmful = 0
            home_ce_gain = 0.0
            for t_idx, task in enumerate(TASKS_4):
                ev1 = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1_1, d2_1, use_bf16=False)
                d_acc = round(ev1["acc"] - zero_shot_eval[task]["acc"], 2)
                d_ce = round(ev1["ce"] - zero_shot_eval[task]["ce"], 4)
                per_task_ev[task] = {"acc": ev1["acc"], "ce": ev1["ce"], "delta_acc_vs_zs": d_acc, "delta_ce_vs_zs": d_ce}
                gain = max(0.0, zero_shot_eval[task]["ce"] - ev1["ce"])
                ce_gain_sum += gain
                if task == home_task:
                    home_ce_gain = gain
                if d_ce < -0.05:
                    n_helpful += 1
                if d_ce > 0.05:
                    n_harmful += 1
            spec_idx = round(home_ce_gain / max(ce_gain_sum, 1e-6), 4)
            early_frac = round(sum(all_pt_c_layer[k_idx][:4]), 4)
            loo_cross = sum(abs(joint_cross_loo[TASKS_4[to]][k_idx]["delta_acc"]) for to in range(4) if to != src_t) / 3.0
            sp_per_point.append({
                "label": labels_k[k_idx],
                "home_task": home_task,
                "point_idx": src_p,
                "radius": round(float(r_all[k_idx].item()), 4),
                "alpha": round(float(alphas_all[k_idx].item()), 4),
                "Ceff_k_joint": all_pt_ceff_k[k_idx],
                "Ceff_abs_c": all_pt_ceff_c[k_idx],
                "pt_ce_gain_sum": round(ce_gain_sum, 4),
                "pt_helpful_tasks": n_helpful,
                "pt_harmful_tasks": n_harmful,
                "pt_specificity_index": spec_idx,
                "pt_early_layer_frac": early_frac,
                "loo_cross_abs_dacc": round(loo_cross, 3),
                "tasks": per_task_ev,
            })
            spec_list.append(spec_idx)
            helpful_list.append(float(n_helpful))
            early_list.append(early_frac)
            loo_cross_list.append(loo_cross)

        r_vals = [round(float(x), 4) for x in r_all.tolist()]
        rad_corrs = {
            "r_vs_Ceff_k_joint": pearson_r(r_vals, all_pt_ceff_k),
            "r_vs_Ceff_abs_c": pearson_r(r_vals, all_pt_ceff_c),
            "r_vs_specificity": pearson_r(r_vals, spec_list),
            "r_vs_helpful_tasks": pearson_r(r_vals, helpful_list),
            "r_vs_early_layer_frac": pearson_r(r_vals, early_list),
            "r_vs_loo_cross_abs_dacc": pearson_r(r_vals, loo_cross_list),
        }

        pair_summary = {}
        for ti, tj in pairs:
            tA, tB = TASKS_4[ti], TASKS_4[tj]
            pkey = f"{tA}+{tB}"
            da_A = ec_2pt_all[pkey][tA]["delta_vs_single"]
            da_B = ec_2pt_all[pkey][tB]["delta_vs_single"]
            pair_summary[pkey] = {
                **pair_geom[pkey],
                "rf_weighted_iou": round(rf_wiou_mat[ti][tj], 4),
                "rf_weighted_cos": round(rf_wcos_mat[ti][tj], 4),
                "cR_cos": round(cR_cos[ti][tj], 4),
                "dw_cos": round(dw_cos[ti][tj], 4),
                "psi_cos": round(psi_cos[ti][tj], 4),
                "rel_nonadditivity": ec_2pt_all[pkey]["rel_nonadditivity"],
                "tA_delta_acc": da_A,
                "tB_delta_acc": da_B,
                "mean_delta_acc_2task": round(0.5 * (da_A + da_B), 2),
            }

        geom_hierarchy = {
            "unified_point_geometry": {
                "labels": labels_k,
                "radii": r_vals,
                "alphas": [round(float(x), 4) for x in alphas_all.tolist()],
                "geod_dist_mat": [[round(float(x), 4) for x in row] for row in D_pts.tolist()],
                "ang_cos_mat": [[round(float(x), 4) for x in row] for row in ang_cos_mat.tolist()],
                "k_cos_mat": [[round(float(x), 4) for x in row] for row in k_cos_mat.tolist()],
                "c_cos_mat": [[round(float(x), 4) for x in row] for row in c_cos_mat.tolist()],
                "within_task_dist_mean": within_mean,
                "between_task_dist_mean": between_mean,
                "between_over_within_ratio": bw_ratio,
                "task_pair_summary": pair_geom,
                "v_tangent": [[round(float(x), 5) for x in row] for row in v_all.tolist()],
            },
            "anchor_layer_hierarchy": {
                "per_layer_radii_R": _layer_rad_stats(rR_blk),
                "per_layer_radii_W": _layer_rad_stats(rW_blk),
                "layer_centroid_dist_R": [[round(float(x), 4) for x in row] for row in l_dist_R.tolist()],
                "layer_centroid_dist_W": [[round(float(x), 4) for x in row] for row in l_dist_W.tolist()],
                "layer_centroid_ang_cos_R": [[round(float(x), 4) for x in row] for row in l_acos_R.tolist()],
                "layer_centroid_ang_cos_W": [[round(float(x), 4) for x in row] for row in l_acos_W.tolist()],
                "point_layer_k_profile": all_pt_k_layer,
                "point_layer_abs_c_profile": all_pt_c_layer,
                "point_to_layer_dist": pt_to_layer_dist,
                "anchor_sample_for_plot": anchor_sample,
            },
            "single_point_activation": {
                "zero_shot_eval": zero_shot_eval,
                "per_point": sp_per_point,
                "radius_correlations": rad_corrs,
            },
            "gromov_delta": {
                "points_only": gd_pts,
                "points_plus_anchors": gd_comb,
            },
            "pair_summary_all6": pair_summary,
        }
        print(
            f"  [GeomHier] d_between={between_mean}, d_within={within_mean}, "
            f"gromov_pts(rel_max={gd_pts['delta_rel_max']}, rel_p95={gd_pts['delta_rel_p95']}), "
            f"gromov_comb(rel_p95={gd_comb['delta_rel_p95']}), r_vs_spec={rad_corrs['r_vs_specificity']}"
        )

        out[name] = {
            "final_fp32_eval": run_json["final_fp32_eval"],
            "best_mean_acc": run_json["best_mean_acc"],
            "elapsed_sec": run_json["elapsed_sec"],
            "peak_vram_gb": run_json["peak_vram_gb"],
            "depth_ablation": depth,
            "effective_coverage": eff_cov,
            "intra_response_sim": intra_response_sim,
            "rf_jaccard": _named_mat(rf_jacc_mat),
            "rf_weighted_iou": _named_mat(rf_wiou_mat),
            "rf_weighted_cos": _named_mat(rf_wcos_mat),
            "flow_R_cos": _named_mat(flow_cos_mat),
            "cR_cos": _named_mat(cR_cos),
            "cW_cos": _named_mat(cW_cos),
            "hS_cos": _named_mat(hS_cos),
            "dw_cos": _named_mat(dw_cos),
            "func_psi_cos": _named_mat(psi_cos),
            "ec_2pt_all6": ec_2pt_all,
            "rf_overlap_vs_nonadd_corr": rf_nonadd_corr,
            "ec_4pt": ec_4pt,
            "within_task_loo": within_loo,
            "joint_cross_task_loo": joint_cross_loo,
            "point_substitution": point_substitution,
            "geodesic_perturbation": geodesic_perturbation,
            "svhn_causal": svhn_causal,
            "svhn_probes": svhn_probes,
            "geom_hierarchy": geom_hierarchy,
            "final_task_diags": task_diags,
            "cross_layer_flows_s0": cross_flows,
            "diag_history": run_json["diag_history"],
        }

    with open("results/stage2_v21_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/stage2_v21_analysis.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(
        cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device
    )
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    wrapper12 = FrozenCLIPViTWithDelta(enc.model.visual, block_indices=tuple(range(12))).to(device)
    wrapper12.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    svhn_tr_ds = datasets_dict["SVHN"].train_loader.dataset
    svhn_va_ds = datasets_dict["SVHN"].test_loader.dataset
    g = torch.Generator().manual_seed(42)
    tr_idx = torch.randperm(len(svhn_tr_ds), generator=g)[: min(10000, len(svhn_tr_ds))].tolist()
    probe_tr_loader = DataLoader(Subset(svhn_tr_ds, tr_idx), batch_size=128, shuffle=False, num_workers=4)
    probe_va_loader = DataLoader(svhn_va_ds, batch_size=128, shuffle=False, num_workers=4)

    if args.stage == "stage1":
        run_stage1_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device)
    else:
        run_stage2_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device)


if __name__ == "__main__":
    main()
