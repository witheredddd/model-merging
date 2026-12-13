"""Comprehensive strict Stage II audit: cumulative FP32 CLIP, held-out retrieval, groups, and flow."""
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_v80.cross_layer_flow import FLOW_PAIRS
from stage2_v80.data_splits import (
    ARTIFACTS_DIR,
    BLOCKS,
    DEVICE,
    TASKS,
    WIDTH,
    atomic_json,
    get_raw_train_subset_indices,
    load_experts,
    load_v71_probe,
)
from stage2_v80.lorentz_org import (
    DIM,
    ProductLorentzOrganizer,
    auroc_from_pairs,
    canonicalize_rw,
    compute_sign_invariants,
    encode_all,
    verify_invariances,
)
from stage2_v80.relations_and_groups import execute


def bootstrap_ci_mean_diff(diffs: torch.Tensor, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = diffs.float().cpu()
    n = len(x)
    idx = torch.randint(0, n, (n_boot, n), generator=gen)
    means = x[idx].mean(dim=1).sort().values
    return float(means[int(0.025 * n_boot)]), float(means[int(0.975 * n_boot)])


@torch.no_grad()
def eval_cumulative_clip_fp32(
    wrapper,
    heads: dict,
    experts: dict,
    task_idx: int,
    replaced_blocks: Dict[int, tuple],
    loader,
) -> dict:
    """True cumulative end-to-end FP32 CLIP evaluation replacing ALL blocks in replaced_blocks simultaneously."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    task = TASKS[task_idx]
    head_t = heads[task]

    logits_nat, logits_cum, labels_all = [], [], []
    with torch.amp.autocast(device_type=DEVICE.type, enabled=False):
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                imgs, lbls = batch[0].to(DEVICE), batch[1].long().to(DEVICE)
            else:
                imgs, lbls = batch["images"].to(DEVICE), batch["labels"].long().to(DEVICE)
            labels_all.append(lbls.cpu())
            hb4 = wrapper.extract_b4(imgs.float(), use_bf16=False).float()

            def run_stream(use_replaced: bool) -> torch.Tensor:
                x = hb4
                for l in range(len(blocks)):
                    blk = v.transformer.resblocks[blocks[l]]
                    m = blk.mlp
                    x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x_mid)
                    b_num = blocks[l] + 1
                    if use_replaced and b_num in replaced_blocks:
                        th_t, bias_t = replaced_blocks[b_num]
                        h_bt = h_l.permute(1, 0, 2).contiguous()
                        df = execute(h_bt.flatten(0, 1), th_t, bias_t).view_as(h_bt).permute(1, 0, 2)
                        y = blk.ls_2(m(h_l)) + df
                    else:
                        w1 = m.c_fc.weight.float() + experts["dW1"][task_idx, l].float()
                        b1 = m.c_fc.bias.float() + experts["db1"][task_idx, l].float()
                        w2 = m.c_proj.weight.float() + experts["dW2"][task_idx, l].float()
                        b2 = m.c_proj.bias.float() + experts["db2"][task_idx, l].float()
                        y = blk.ls_2(F.linear(m.gelu(F.linear(h_l, w1, b1)), w2, b2))
                    x = x_mid + y.float()
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj.float()
                return head_t(xf).cpu()

            logits_nat.append(run_stream(False))
            logits_cum.append(run_stream(True))

    lnat = torch.cat(logits_nat, dim=0)
    lcum = torch.cat(logits_cum, dim=0)
    lbl = torch.cat(labels_all, dim=0)
    c_nat = (lnat.argmax(dim=-1) == lbl).float()
    c_cum = (lcum.argmax(dim=-1) == lbl).float()
    acc_nat = 100.0 * float(c_nat.mean())
    acc_cum = 100.0 * float(c_cum.mean())
    ci_lo, ci_hi = bootstrap_ci_mean_diff(100.0 * (c_cum - c_nat))
    agree = 100.0 * float((lcum.argmax(dim=-1) == lnat.argmax(dim=-1)).float().mean())
    p_nat = F.softmax(lnat, dim=-1).clamp_min(1e-8)
    kl = float((p_nat * (p_nat.log() - F.log_softmax(lcum, dim=-1))).sum(dim=-1).mean())
    return {
        "n_images": int(lbl.numel()),
        "native_acc_pp": round(acc_nat, 3),
        "cumulative_acc_pp": round(acc_cum, 3),
        "delta_pp": round(acc_cum - acc_nat, 4),
        "delta_pp_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "agreement_pct": round(agree, 3),
        "kl_native_to_cumulative": round(kl, 6),
    }


@torch.no_grad()
def raw_baseline_retrieval(bd: dict, theta: torch.Tensor, cov_mat: torch.Tensor) -> dict:
    bench = bd["aud_bench"]
    valid = bench["valid"].to(DEVICE)
    queries = bench["queries"].to(DEVICE)
    truth = bench["truth"].to(DEVICE)

    rg, w_unit = canonicalize_rw(theta, cov_mat)
    r_unit = F.normalize(rg[:, :768], dim=1)
    r_cov = F.normalize(rg[:, 768:1536], dim=1)
    w_norm = F.normalize(w_unit, dim=1)

    hits_unsig, hits_raw, hits_cov = [], [], []
    for q, tgt in zip(queries.split(128), truth.split(128)):
        wc = w_norm[q] @ w_norm[valid].T
        rr = r_unit[q] @ r_unit[valid].T
        rc = r_cov[q] @ r_cov[valid].T
        for lst, sc in ((hits_unsig, rr * wc.abs()), (hits_raw, rr * wc), (hits_cov, rc * wc.abs())):
            sc.masked_fill_(q[:, None] == valid[None, :], -torch.inf)
            pred = valid[sc.topk(16, dim=1).indices]
            lst.append((pred[:, :, None] == tgt[:, None, :]).any(2).float())

    a_src = bench["anti_src"].to(DEVICE)
    a_pos = bench["anti_pos"].to(DEVICE)
    a_neg = bench["anti_neg"].to(DEVICE)
    su_pos = (r_unit[a_src] * r_unit[a_pos]).sum(1) * (w_norm[a_src] * w_norm[a_pos]).sum(1).abs()
    su_neg = (r_unit[a_src] * r_unit[a_neg]).sum(1) * (w_norm[a_src] * w_norm[a_neg]).sum(1).abs()
    sr_pos = (r_unit[a_src] * r_unit[a_pos]).sum(1) * (w_norm[a_src] * w_norm[a_pos]).sum(1)
    sr_neg = (r_unit[a_src] * r_unit[a_neg]).sum(1) * (w_norm[a_src] * w_norm[a_neg]).sum(1)

    return {
        "signed_rw_recall16": float(torch.cat(hits_raw).mean()),
        "unsigned_rw_recall16": float(torch.cat(hits_unsig).mean()),
        "unsigned_cov_rw_recall16": float(torch.cat(hits_cov).mean()),
        "signed_rw_anticorr_auroc": auroc_from_pairs(sr_pos, sr_neg),
        "unsigned_rw_anticorr_auroc": auroc_from_pairs(su_pos, su_neg),
    }


@torch.no_grad()
def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    manifest = json.loads((ARTIFACTS_DIR / "stage1_manifest.json").read_text())
    m_sha = manifest["manifest_sha256"]
    data_indep = json.loads((ARTIFACTS_DIR / "data_independence.json").read_text())
    stage3_if = (
        json.loads((ARTIFACTS_DIR / "stage3_interface_audit.json").read_text())
        if (ARTIFACTS_DIR / "stage3_interface_audit.json").exists()
        else None
    )

    block_data = {b: torch.load(ARTIFACTS_DIR / f"B{b}_relations_groups.pt", map_location="cpu", weights_only=False) for b in BLOCKS}
    for b, bd in block_data.items():
        assert bd["manifest_sha256"] == m_sha
    theta_gpu = {b: block_data[b]["theta"].to(DEVICE) for b in BLOCKS}

    flow_data = {}
    for src, dst in FLOW_PAIRS:
        for task in TASKS:
            f = torch.load(ARTIFACTS_DIR / f"flow_{src}_{dst}_{task}.pt", map_location="cpu", weights_only=False)
            assert f["manifest_sha256"] == m_sha
            flow_data[(src, dst, task)] = f

    org_ckpt = torch.load(ARTIFACTS_DIR / "lorentz_org.pt", map_location="cpu", weights_only=False)
    assert org_ckpt["manifest_sha256"] == m_sha
    cov_dummy = torch.zeros(len(BLOCKS), 768, 768, device=DEVICE)
    net = ProductLorentzOrganizer(theta_gpu, cov_dummy, dim=DIM).to(DEVICE)
    net.load_state_dict({k: v.to(DEVICE) for k, v in org_ckpt["model"].items()})
    net.eval()

    invariance = verify_invariances(net, theta_gpu[BLOCKS[0]])

    # 1. Held-out Retrieval & Anti-Correlated Audit (audit3_int) + Baselines
    retrieval_audit = {}
    z_cache = {}
    for b_idx, block in enumerate(BLOCKS):
        bd = block_data[block]
        th = theta_gpu[block]
        zr, zw = encode_all(net, th, b_idx)
        z_cache[block] = (zr, zw)
        bench = bd["aud_bench"]
        valid = bench["valid"].to(DEVICE)
        yv = (zr[valid], zw[valid])
        hits = []
        for q, tgt in zip(bench["queries"].to(DEVICE).split(128), bench["truth"].to(DEVICE).split(128)):
            sc = -net.product_dist_sq_matrix((zr[q], zw[q]), yv)
            sc.masked_fill_(q[:, None] == valid[None, :], -torch.inf)
            pred = valid[sc.topk(16, dim=1).indices]
            hits.append((pred[:, :, None] == tgt[:, None, :]).any(2).float())
        r16 = float(torch.cat(hits).mean())
        a_src = bench["anti_src"].to(DEVICE)
        a_pos = bench["anti_pos"].to(DEVICE)
        a_neg = bench["anti_neg"].to(DEVICE)
        s_pos = -net.product_dist_sq((zr[a_src], zw[a_src]), (zr[a_pos], zw[a_pos]))
        s_neg = -net.product_dist_sq((zr[a_src], zw[a_src]), (zr[a_neg], zw[a_neg]))
        anti_auroc = auroc_from_pairs(s_pos, s_neg)
        base_m = raw_baseline_retrieval(bd, th, net.cov_mats[b_idx])
        init_m = org_ckpt["init_val_eval"]["layers"][str(block)]
        retrieval_audit[f"B{block}"] = {
            "product_lorentz_recall16": r16,
            "init_val_recall16": init_m["recall16"],
            **base_m,
            "product_lorentz_anticorr_auroc": anti_auroc,
            "anticorr_pairs": int(len(a_src)),
            "anticorr_thresh": bench["anti_thresh"],
        }
        print(
            f"RETRIEVAL_AUDIT B{block}: ProdL_R16={r16:.4f} "
            f"(unsig_rw={base_m['unsigned_rw_recall16']:.4f}, cov_rw={base_m['unsigned_cov_rw_recall16']:.4f}) "
            f"anti_AUROC={anti_auroc:.4f}",
            flush=True,
        )

    # 2. Cross-layer Flow Audit on held-out audit3_int (unseen probes)
    flow_audit = []
    for p_idx, (src, dst) in enumerate(FLOW_PAIRS):
        zr_s_all, zw_s_all = z_cache[src]
        zr_d_all, zw_d_all = z_cache[dst]
        th_s_all, th_d_all = theta_gpu[src], theta_gpu[dst]
        for t_idx, task in enumerate(TASKS):
            f = flow_data[(src, dst, task)]
            imp = f["test_impact"].to(DEVICE)
            sig = f["test_signed"].to(DEVICE)
            keep = (~f["seen"].to(DEVICE)) & (imp.sum(1) > 0)
            src_idx = t_idx * WIDTH + f["ids"].to(DEVICE)[keep]
            dst_sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
            z_src = (zr_s_all[src_idx], zw_s_all[src_idx])
            z_dst = (zr_d_all[dst_sl], zw_d_all[dst_sl])
            th_src, th_dst = th_s_all[src_idx], th_d_all[dst_sl]
            pop = f["train_impact"][f["seen"]].mean(0).to(DEVICE)
            log_pop = pop.clamp_min(1e-6).log()

            full, geom_only, geom_skip = net.directed_score(z_src, z_dst, th_src, th_dst, log_pop, p_idx)
            goal = imp[keep].topk(16, dim=1).indices

            def per_probe_r16(sc):
                pred = sc.topk(16, dim=1).indices
                return (pred[:, :, None] == goal[:, None, :]).any(2).float().mean(dim=1)

            pp_dir = per_probe_r16(full)
            pp_geom = per_probe_r16(geom_only)
            pp_gskip = per_probe_r16(geom_skip)
            pp_pop = per_probe_r16(pop.expand_as(full))
            diff_ci = bootstrap_ci_mean_diff(pp_dir - pp_pop)

            s_target = sig[keep].gather(1, goal)
            mask_sig = s_target.abs() > 1e-4
            r_i, c_j = torch.where(mask_sig)
            d_idx = goal[r_i, c_j]
            inv_f = compute_sign_invariants(
                (z_src[0][r_i], z_src[1][r_i]),
                (z_dst[0][d_idx], z_dst[1][d_idx]),
                th_src[r_i],
                th_dst[d_idx],
            )
            s_correct = ((net.sign_logit(inv_f) > 0) == (s_target[r_i, c_j] > 0)).float()
            sig_acc = float(s_correct.mean()) if len(s_correct) else 0.5
            sig_ci = bootstrap_ci_mean_diff(s_correct) if len(s_correct) >= 16 else (0.0, 1.0)

            flow_audit.append(
                {
                    "src": src,
                    "dst": dst,
                    "task": task,
                    "n_unseen": int(keep.sum()),
                    "geometry_only_recall16": float(pp_geom.mean()),
                    "geom_plus_skip_recall16": float(pp_gskip.mean()),
                    "directed_recall16": float(pp_dir.mean()),
                    "popularity_recall16": float(pp_pop.mean()),
                    "diff_ci95": [round(diff_ci[0], 4), round(diff_ci[1], 4)],
                    "sign_acc": sig_acc,
                    "sign_ci95": [round(sig_ci[0], 4), round(sig_ci[1], 4)],
                }
            )
            print(
                f"FLOW_AUDIT B{src}->B{dst} {task}: dir={pp_dir.mean():.4f} gskip={pp_gskip.mean():.4f} "
                f"geom={pp_geom.mean():.4f} pop={pp_pop.mean():.4f} sign_acc={sig_acc:.4f}",
                flush=True,
            )

    # 3. Group Audit summary
    group_audit = {f"B{b}": block_data[b]["group_stats"] for b in BLOCKS}

    # 4. True Cumulative End-to-End FP32 CLIP Evaluation on audit3_int AND test_dataset
    val_ds = sup.load_val_datasets(enc.val_preprocess, TASKS, batch_size=32, num_workers=2)
    ds_picks = get_raw_train_subset_indices(enc.val_preprocess, probe)
    frozen_layers = {
        b: {
            t_idx: (theta_gpu[b][t_idx * WIDTH : (t_idx + 1) * WIDTH], block_data[b]["bias"][t_idx].to(DEVICE))
            for t_idx in range(3)
        }
        for b in BLOCKS
    }
    cumulative_clip = {"audit3_int": {}, "test_dataset": {}}
    configs = [("B5", (5,)), ("B5_B6", (5, 6)), ("B5_B6_B7", (5, 6, 7))]
    for split_name in ("audit3_int", "test_dataset"):
        for cfg_name, blk_tuple in configs:
            cumulative_clip[split_name][cfg_name] = {}
            for t_idx, task in enumerate(TASKS):
                ds = (
                    torch.utils.data.Subset(val_ds[task].train_dataset, ds_picks["audit3_int"][t_idx])
                    if split_name == "audit3_int"
                    else val_ds[task].test_dataset
                )
                loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
                repl = {b: frozen_layers[b][t_idx] for b in blk_tuple}
                res = eval_cumulative_clip_fp32(wrapper, heads, experts, t_idx, repl, loader)
                cumulative_clip[split_name][cfg_name][task] = res
                print(
                    f"CUM_CLIP {split_name} {cfg_name} {task}: nat={res['native_acc_pp']} "
                    f"cum={res['cumulative_acc_pp']} delta={res['delta_pp']:+.3f}pp agree={res['agreement_pct']}%",
                    flush=True,
                )

    # 5. Legacy B5 baseline comparison
    legacy_b5 = {}
    rep_dir = _REPO_ROOT / "growth" / "B5" / "repair"
    if (rep_dir / "gate.json").exists():
        legacy_b5["gate"] = json.loads((rep_dir / "gate.json").read_text())
    if (rep_dir / "center_dev.json").exists():
        legacy_b5["center_recall16"] = json.loads((rep_dir / "center_dev.json").read_text()).get("recall16")
    if (rep_dir / "relation_dev.json").exists():
        rd = json.loads((rep_dir / "relation_dev.json").read_text())
        legacy_b5["relation_recall16"] = rd.get("recall16")
        legacy_b5["relation_tasks"] = {
            t: {k: rd["tasks"][t].get(k) for k in ("fvu", "coverage", "clip")}
            for t in TASKS if t in rd.get("tasks", {})
        }

    # 6. Pre-registered Stage II Core Gates
    stage2_violations: List[str] = []
    for b in BLOCKS:
        for task in TASKS:
            e = manifest["blocks"][str(b)][task]
            if not (
                e["fvu"] <= 0.05
                and abs(e["clip_delta_pp"]) <= 0.30
                and e["mean_l0"] <= 500.0
                and e["physical_coord_checks"]["gate_match_rate"] >= 0.99999
                and e["physical_coord_checks"]["max_abs_diff"] < 1e-3
                and e["physical_coord_checks"]["relative_l2_diff"] < 1e-8
            ):
                stage2_violations.append(f"stage1/B{b}/{task}")

    if data_indep.get("v71_verification", {}).get("n_disjoint_pairs_verified") != 21 or not data_indep.get("raw_labels_aligned"):
        stage2_violations.append("data_independence")

    if not invariance["passed"]:
        stage2_violations.append("lorentz_invariance")

    for b in BLOCKS:
        rm = retrieval_audit[f"B{b}"]
        if rm["product_lorentz_recall16"] < 0.25:
            stage2_violations.append(f"retrieval_abs/B{b}")
        if rm["product_lorentz_recall16"] <= max(rm["init_val_recall16"], rm["unsigned_rw_recall16"]):
            stage2_violations.append(f"retrieval_beat_baseline/B{b}")
        if rm["product_lorentz_anticorr_auroc"] < 0.85:
            stage2_violations.append(f"anticorr_auroc/B{b}")

    for b in BLOCKS:
        for task in TASKS:
            gs = group_audit[f"B{b}"][task]
            min_groups = 16 if task == "MNIST" else 32
            if gs["certified_total"] < min_groups:
                stage2_violations.append(f"groups_count/B{b}/{task}")
            if gs["median_aud_erank"] <= 1.05:
                stage2_violations.append(f"groups_erank/B{b}/{task}")
            if gs["median_aud_kl_ratio"] <= 5.0:
                stage2_violations.append(f"groups_kl_vs_random/B{b}/{task}")
            if gs["median_cross_sub_err"] >= gs["median_rand_sub_err"] or gs.get("median_cross_sub_cos", 0.0) <= gs.get("median_rand_sub_cos", 0.0):
                stage2_violations.append(f"groups_cross_sub/B{b}/{task}")

    for row in flow_audit:
        if row["directed_recall16"] <= row["popularity_recall16"]:
            stage2_violations.append(f"flow_recall/B{row['src']}->B{row['dst']}/{row['task']}")
        if row["sign_acc"] <= 0.55:
            stage2_violations.append(f"flow_sign/B{row['src']}->B{row['dst']}/{row['task']}")

    cum_violations = []
    for task in TASKS:
        m = cumulative_clip["test_dataset"]["B5_B6_B7"][task]
        if abs(m["delta_pp"]) > 0.50 or m["agreement_pct"] < 98.5:
            cum_violations.append(f"cumulative_clip_B5_B6_B7/{task}")

    all_stage2_violations = stage2_violations + cum_violations
    final_report = {
        "manifest_sha256": m_sha,
        "manifold": "H^256 x (H^256 / Z2)",
        "stage2_org_passed": len(stage2_violations) == 0,
        "stage2_org_violations": stage2_violations,
        "cumulative_clip_passed": len(cum_violations) == 0,
        "cumulative_clip_violations": cum_violations,
        "stage2_passed": len(all_stage2_violations) == 0,
        "stage2_violations": all_stage2_violations,
        "invariance": invariance,
        "retrieval_audit_heldout": retrieval_audit,
        "flow_audit_heldout": flow_audit,
        "group_audit_heldout": group_audit,
        "cumulative_clip_fp32": cumulative_clip,
        "stage3_exploratory": (
            {
                "blocks": {
                    f"B{b}": {
                        "tasks": {
                            t: {k: stage3_if["blocks"][str(b)]["tasks"][t][k] for k in ("mean_e_edit_gd", "mean_e_edit_oracle", "mean_interference")}
                            for t in TASKS
                        },
                        "multistep_inheritance": stage3_if["blocks"][str(b)]["multistep_inheritance"],
                        "undo_test": stage3_if["blocks"][str(b)]["undo_test"],
                    }
                    for b in BLOCKS
                },
                "calibration_sweep": stage3_if["calibration_sweep"],
            }
            if stage3_if is not None
            else None
        ),
        "legacy_b5_repair_baseline": legacy_b5,
    }
    atomic_json(final_report, ARTIFACTS_DIR / "stage2_final_audit.json")
    print("STAGE2_ORG_PASSED=", final_report["stage2_org_passed"], "ORG_VIOLATIONS=", stage2_violations, flush=True)
    print("CUM_CLIP_PASSED=", final_report["cumulative_clip_passed"], "CUM_VIOLATIONS=", cum_violations, flush=True)


if __name__ == "__main__":
    main()
