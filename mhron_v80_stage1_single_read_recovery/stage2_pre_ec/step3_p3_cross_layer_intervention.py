"""MHRON V8.2 Pre-EC Step 3 (P0-3):
Independent Real CLIP Cross-Layer Causal Intervention Audit across ALL 7 Adjacent Pairs (B5->B6 .. B11->B12).
  1) Builds a leak-free causal coupling graph strictly on train_fp_a for Stage III Joint Mutation proposals.
  2) Audits blind audit3_int across all 7 adjacent block pairs x 3 tasks:
     - Compares real G1 factor interventions do(C_U = 0) vs energy/size-matched random RW primitive subsets
     - Measures BOTH next-layer factor impact I(U->V) AND end-to-end CLIP logit KL & CE change
     - Decomposes causal impact into Functional Continuation vs Functional Differentiation
     - Benchmarks Joint Lorentz-64D vs Joint Euclidean-64D vs Intra-Only Lorentz for causal partner retrieval.
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.g2_space_lorentz_vs_euclid import SharedFactorEncoder, fast_auroc
from stage2_pre_ec import ARTIFACTS_DIR, CACHE_TMP_DIR, PRE_EC_CACHE_DIR, REPORTS_DIR
from stage2_pre_ec.provenance_v82 import (
    check_disk_budget,
    compute_transitive_stage_provenance,
)
from stage2_pre_ec.step2_joint_g2_p4_regions import JointCapabilityRegionModel
from stage2_slim.gate1b_train_space import activate_phys
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)


@torch.no_grad()
def forward_remaining_logits(
    wrapper,
    head_t,
    x_after_src: torch.Tensor,
    experts: dict,
    t_idx: int,
    src_l: int,
) -> torch.Tensor:
    """Propagate residual tensor [197, B, 768] from post-src_l through remaining B5..B12 blocks & fixed task head."""
    v = wrapper.visual
    blocks_idx = wrapper.block_indices
    x = x_after_src
    for l in range(src_l + 1, len(BLOCKS_8)):
        blk = v.transformer.resblocks[blocks_idx[l]]
        mlp = blk.mlp
        xm = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        hl = blk.ln_2(xm)
        ut = F.linear(hl, mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float(), mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float())
        yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float(), mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float())
        x = xm + blk.ls_2(yt).float()
    xf = x.permute(1, 0, 2)
    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
    xf = v.ln_post(xf)
    if v.proj is not None:
        xf = xf @ v.proj.float()
    return head_t(xf)


@torch.no_grad()
def run_adjacent_causal_scan(
    split_name: str,
    wrapper,
    heads: dict,
    experts: dict,
    probe: dict,
    probes: dict,
    phys: dict,
    catalog: List[dict],
    eps0_rms: float,
    n_pick_per_mod: int,
    z_lor: torch.Tensor = None,
    z_euc: torch.Tensor = None,
    z_intra: torch.Tensor = None,
    compute_null_and_logits: bool = True,
) -> dict:
    v = wrapper.visual
    blocks_idx = wrapper.block_indices
    split_meta = probes["splits"][split_name]
    hb4_all = probe["hb4"][:, split_meta["global_indices"]]
    rng = torch.Generator(device="cpu").manual_seed(4040 if compute_null_and_logits else 3030)

    causal_edges_train: Dict[int, List[Tuple[int, float]]] = {}
    pair_reports = {}
    all_real_imp, all_rand_imp = [], []
    all_real_kl, all_rand_kl = [], []
    all_cont_auc_l, all_cont_auc_e, all_cont_auc_i = [], [], []
    all_cont_r16_l, all_cont_r16_e, all_cont_r16_i = [], [], []
    cont_count, diff_count = 0, 0
    cluster_real_means, cluster_rand_means = [], []

    for src_l in range(len(BLOCKS_8) - 1):
        src_b = BLOCKS_8[src_l]
        dst_b = BLOCKS_8[src_l + 1]
        dst_l = src_l + 1
        p_key = f"B{src_b}->B{dst_b}"

        real_imps_p, rand_imps_p = [], []
        real_kls_p, rand_kls_p = [], []
        cont_aucs_l, cont_aucs_e, cont_aucs_i = [], [], []
        cont_r16_l, cont_r16_e, cont_r16_i = [], [], []
        p_cont_cnt, p_diff_cnt = 0, 0

        for t_idx, task in enumerate(TASKS):
            t_mask = split_meta["task_ids"] == t_idx
            hb4_t = hb4_all[:, t_mask].float().to(DEVICE)
            lbl_t = split_meta["labels"][t_mask].long().to(DEVICE)
            head_t = heads[task]

            with torch.amp.autocast(device_type="cuda", enabled=False):
                x = hb4_t
                for l in range(src_l):
                    blk = v.transformer.resblocks[blocks_idx[l]]
                    mlp = blk.mlp
                    xm = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    hl = blk.ln_2(xm)
                    ut = F.linear(hl, mlp.c_fc.weight.float() + experts["dW1"][t_idx, l].float(), mlp.c_fc.bias.float() + experts["db1"][t_idx, l].float())
                    yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + experts["dW2"][t_idx, l].float(), mlp.c_proj.bias.float() + experts["db2"][t_idx, l].float())
                    x = xm + blk.ls_2(yt).float()

                blk_s = v.transformer.resblocks[blocks_idx[src_l]]
                mlp_s = blk_s.mlp
                x_mid_s = x + blk_s.ls_1(blk_s.attention(blk_s.ln_1(x)))
                h_src = blk_s.ln_2(x_mid_s)  # [197, N_t, 768]
                ut_s = F.linear(h_src, mlp_s.c_fc.weight.float() + experts["dW1"][t_idx, src_l].float(), mlp_s.c_fc.bias.float() + experts["db1"][t_idx, src_l].float())
                yt_s = F.linear(mlp_s.gelu(ut_s), mlp_s.c_proj.weight.float() + experts["dW2"][t_idx, src_l].float(), mlp_s.c_proj.bias.float() + experts["db2"][t_idx, src_l].float())
                x_after_src_ref = x_mid_s + blk_s.ls_2(yt_s).float()

                blk_d = v.transformer.resblocks[blocks_idx[dst_l]]
                h_dst_ref = blk_d.ln_2(x_after_src_ref + blk_d.ls_1(blk_d.attention(blk_d.ln_1(x_after_src_ref)))).reshape(-1, 768)

                if compute_null_and_logits:
                    logits_ref = forward_remaining_logits(wrapper, head_t, x_after_src_ref, experts, t_idx, src_l)
                    logp_ref = F.log_softmax(logits_ref, dim=-1)
                    p_ref = logp_ref.exp()
                    ce_ref = float(F.cross_entropy(logits_ref, lbl_t))

            th_src = phys["thetas"][(src_b, t_idx)].to(DEVICE)
            th_dst = phys["thetas"][(dst_b, t_idx)].to(DEVICE)
            a_src = activate_phys(h_src.reshape(-1, 768), th_src)
            w_src = th_src[:, 770:]
            a_dst_ref = activate_phys(h_dst_ref, th_dst)
            w_dst = th_dst[:, 770:]

            prim_e = a_src.norm(dim=0) * w_src.norm(dim=1)
            active_pool = torch.where(prim_e > 1e-7)[0].cpu()

            src_factors = sorted([it for it in catalog if it["block"] == src_b and it["task_idx"] == t_idx], key=lambda x: x["p_bar"], reverse=True)
            dst_factors = [it for it in catalog if it["block"] == dst_b and it["task_idx"] == t_idx]
            dst_fids = torch.tensor([it["fid"] for it in dst_factors], device=DEVICE, dtype=torch.long)

            n_tok_aud = float(len(h_dst_ref))
            eps_tot = (eps0_rms ** 2) * n_tok_aud
            dst_denoms = []
            dst_write_vecs = []
            for vf in dst_factors:
                pids = vf["prim_ids"].to(DEVICE)
                pw = vf["prim_weights"].to(DEVICE) * vf["gamma"]
                cv = (a_dst_ref[:, pids] * pw[None, :]) @ w_dst[pids]
                dst_denoms.append(float(cv.square().sum()) + eps_tot)
                gv = cv.T @ cv
                dst_write_vecs.append((gv / gv.norm().clamp_min(1e-12)).reshape(-1))
            dst_denom_t = torch.tensor(dst_denoms, device=DEVICE, dtype=torch.float32)
            dst_write_mat = torch.stack(dst_write_vecs, dim=0) if dst_write_vecs else torch.empty((0, 768 * 768), device=DEVICE)

            if len(src_factors) <= n_pick_per_mod:
                picks = src_factors
            elif compute_null_and_logits:
                picks = [src_factors[i] for i in np.linspace(0, len(src_factors) - 1, n_pick_per_mod, dtype=int)]
            else:
                picks = src_factors[:n_pick_per_mod]

            mod_real_imps, mod_rand_imps = [], []
            for uf in picks:
                u_pids = uf["prim_ids"].to(DEVICE)
                u_pw = uf["prim_weights"].to(DEVICE) * uf["gamma"]
                cu_src = (a_src[:, u_pids] * u_pw[None, :]) @ w_src[u_pids]
                u_write_norm = (cu_src.T @ cu_src)
                u_wflat = (u_write_norm / u_write_norm.norm().clamp_min(1e-12)).reshape(-1)
                sw_u_all = (dst_write_mat @ u_wflat).clamp(0.0, 1.0).sqrt()

                # Matched random RW subset of same size & energy quantile (only needed for audit null comparison)
                modes_list = [("real", cu_src.reshape_as(h_src))]
                if compute_null_and_logits:
                    mean_e = float(prim_e[u_pids].mean())
                    pool_e = prim_e[active_pool].cpu()
                    med_e = float(pool_e.median())
                    cand_p = active_pool[pool_e >= med_e] if mean_e >= med_e else active_pool[pool_e <= med_e]
                    if len(cand_p) < len(u_pids):
                        cand_p = active_pool
                    r_pids = cand_p[torch.randperm(len(cand_p), generator=rng)[: len(u_pids)]].to(DEVICE)
                    r_scale = float(cu_src.norm()) / max(float((a_src[:, r_pids] @ w_src[r_pids]).norm()), 1e-8)
                    modes_list.append(("rand", ((a_src[:, r_pids] @ w_src[r_pids]) * r_scale).reshape_as(h_src)))

                for mname, delta_x in modes_list:
                    x_ab = x_after_src_ref - delta_x
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        h_dst_ab = blk_d.ln_2(x_ab + blk_d.ls_1(blk_d.attention(blk_d.ln_1(x_ab)))).reshape(-1, 768)
                    a_dst_ab = activate_phys(h_dst_ab, th_dst)
                    da_dst = a_dst_ref - a_dst_ab

                    imp_vec = torch.empty(len(dst_factors), device=DEVICE)
                    for j_v, vf in enumerate(dst_factors):
                        vp = vf["prim_ids"].to(DEVICE)
                        vpw = vf["prim_weights"].to(DEVICE) * vf["gamma"]
                        dy = (da_dst[:, vp] * vpw[None, :]) @ w_dst[vp]
                        imp_vec[j_v] = float(dy.square().sum()) / float(dst_denom_t[j_v])

                    max_imp = float(imp_vec.max()) if len(imp_vec) > 0 else 0.0
                    kl_val = 0.0
                    if compute_null_and_logits:
                        with torch.amp.autocast(device_type="cuda", enabled=False):
                            lg_ab = forward_remaining_logits(wrapper, head_t, x_ab, experts, t_idx, src_l)
                        kl_val = float((p_ref * (logp_ref - F.log_softmax(lg_ab, dim=-1))).sum(dim=-1).mean())

                    if mname == "rand":
                        rand_imps_p.append(max_imp)
                        all_rand_imp.append(max_imp)
                        mod_rand_imps.append(max_imp)
                        rand_kls_p.append(kl_val)
                        all_rand_kl.append(kl_val)
                    else:
                        real_imps_p.append(max_imp)
                        all_real_imp.append(max_imp)
                        mod_real_imps.append(max_imp)
                        if compute_null_and_logits:
                            real_kls_p.append(kl_val)
                            all_real_kl.append(kl_val)

                        # Store leak-free training graph top-3 downstream partners
                        top_k_idx = torch.topk(imp_vec, min(3, len(imp_vec))).indices.tolist()
                        causal_edges_train[uf["fid"]] = [(dst_factors[jj]["fid"], float(imp_vec[jj])) for jj in top_k_idx]

                        # Audit Continuation vs Differentiation & Lorentz/Euclidean/Intra retrieval on responsive anchors
                        resp_m = imp_vec >= 0.02
                        if compute_null_and_logits and int(resp_m.sum()) >= 2:
                            sw_q75 = float(torch.quantile(sw_u_all, 0.75))
                            sw_q50 = float(torch.quantile(sw_u_all, 0.50))
                            cont_m = resp_m & (sw_u_all >= sw_q75)
                            diff_m = resp_m & (sw_u_all < sw_q50)
                            p_cont_cnt += int(cont_m.sum())
                            p_diff_cnt += int(diff_m.sum())
                            cont_count += int(cont_m.sum())
                            diff_count += int(diff_m.sum())

                            if cont_m.any() and (~cont_m).any() and z_lor is not None:
                                u_fid = uf["fid"]
                                for z_mat, a_list, r_list in (
                                    (z_lor, cont_aucs_l, cont_r16_l),
                                    (z_euc, cont_aucs_e, cont_r16_e),
                                    (z_intra, cont_aucs_i, cont_r16_i),
                                ):
                                    if z_mat is None:
                                        continue
                                    if z_mat.shape[-1] == 65:
                                        ip = (z_mat[u_fid : u_fid + 1] * z_mat[dst_fids]).clone()
                                        neg_c = (-ip[:, :1].sum(dim=-1) + ip[:, 1:].sum(dim=-1)).neg().clamp_min(1.0)
                                        dists = torch.acosh(neg_c).cpu().numpy()
                                    else:
                                        dists = (z_mat[u_fid : u_fid + 1] - z_mat[dst_fids]).norm(dim=-1).cpu().numpy()
                                    cm_np = cont_m.cpu().numpy()
                                    a_list.append(fast_auroc(-dists[cm_np], -dists[~cm_np]))
                                    r16 = np.argsort(dists)[:16]
                                    r_list.append(len(set(np.where(cm_np)[0].tolist()) & set(r16.tolist())) / min(16.0, float(cm_np.sum())))

            if compute_null_and_logits and mod_real_imps:
                cluster_real_means.append(float(np.mean(mod_real_imps)))
                cluster_rand_means.append(float(np.mean(mod_rand_imps)))

        all_cont_auc_l.extend(cont_aucs_l); all_cont_auc_e.extend(cont_aucs_e); all_cont_auc_i.extend(cont_aucs_i)
        all_cont_r16_l.extend(cont_r16_l); all_cont_r16_e.extend(cont_r16_e); all_cont_r16_i.extend(cont_r16_i)

        if compute_null_and_logits:
            pair_reports[p_key] = {
                "n_interventions": len(real_imps_p),
                "real_max_imp_mean": round(float(np.mean(real_imps_p)), 4),
                "matched_rand_max_imp_mean": round(float(np.mean(rand_imps_p)), 4),
                "imp_specificity_ratio": round(float(np.mean(real_imps_p)) / max(float(np.mean(rand_imps_p)), 1e-8), 3),
                "real_logit_kl_mean": round(float(np.mean(real_kls_p)), 5),
                "rand_logit_kl_mean": round(float(np.mean(rand_kls_p)), 5),
                "continuation_pair_count": p_cont_cnt,
                "differentiation_pair_count": p_diff_cnt,
                "lorentz_continuation_auroc": round(float(np.mean(cont_aucs_l)), 4) if cont_aucs_l else None,
                "euclidean_continuation_auroc": round(float(np.mean(cont_aucs_e)), 4) if cont_aucs_e else None,
                "intra_only_continuation_auroc": round(float(np.mean(cont_aucs_i)), 4) if cont_aucs_i else None,
            }
            print(
                f"  [P3 {p_key}] imp real={pair_reports[p_key]['real_max_imp_mean']:.3f} vs rand={pair_reports[p_key]['matched_rand_max_imp_mean']:.3f} "
                f"({pair_reports[p_key]['imp_specificity_ratio']:.2f}x) | cont/diff={p_cont_cnt}/{p_diff_cnt} | "
                f"AUC L={pair_reports[p_key]['lorentz_continuation_auroc']} E={pair_reports[p_key]['euclidean_continuation_auroc']} I={pair_reports[p_key]['intra_only_continuation_auroc']}",
                flush=True,
            )

    if not compute_null_and_logits:
        return {"causal_edges_train": causal_edges_train}

    # 21 task-pair cluster bootstrap for real vs matched random specificity excess
    rng_b = np.random.default_rng(2026)
    cr, cn = np.array(cluster_real_means), np.array(cluster_rand_means)
    diff_c = cr - cn
    boot_exc = [float(diff_c[rng_b.integers(0, len(diff_c), size=len(diff_c))].mean()) for _ in range(2000)]
    stat_w, p_w = stats.wilcoxon(cr, cn, alternative="greater")

    return {
        "n_total_real_interventions": len(all_real_imp),
        "overall_summary": {
            "real_max_imp_mean": round(float(np.mean(all_real_imp)), 4),
            "matched_rand_max_imp_mean": round(float(np.mean(all_rand_imp)), 4),
            "imp_specificity_ratio": round(float(np.mean(all_real_imp)) / max(float(np.mean(all_rand_imp)), 1e-8), 3),
            "cluster_21mod_imp_excess_95ci": [round(float(np.quantile(boot_exc, 0.025)), 4), round(float(np.quantile(boot_exc, 0.975)), 4)],
            "cluster_21mod_wilcoxon_p": float(p_w),
            "real_logit_kl_mean": round(float(np.mean(all_real_kl)), 5),
            "matched_rand_logit_kl_mean": round(float(np.mean(all_rand_kl)), 5),
            "total_continuation_pairs": cont_count,
            "total_differentiation_pairs": diff_count,
            "lorentz_continuation_per_anchor_auroc": round(float(np.mean(all_cont_auc_l)), 4) if all_cont_auc_l else None,
            "euclidean_continuation_per_anchor_auroc": round(float(np.mean(all_cont_auc_e)), 4) if all_cont_auc_e else None,
            "intra_only_continuation_per_anchor_auroc": round(float(np.mean(all_cont_auc_i)), 4) if all_cont_auc_i else None,
            "lorentz_continuation_recall16": round(float(np.mean(all_cont_r16_l)), 4) if all_cont_r16_l else None,
            "euclidean_continuation_recall16": round(float(np.mean(all_cont_r16_e)), 4) if all_cont_r16_e else None,
            "intra_only_continuation_recall16": round(float(np.mean(all_cont_r16_i)), 4) if all_cont_r16_i else None,
        },
        "per_adjacent_pair": pair_reports,
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step2_rep = json.loads((REPORTS_DIR / "step2_joint_g2_p4_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    probes = torch.load(CACHE_TMP_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(CACHE_TMP_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(PRE_EC_CACHE_DIR / "micro_basis_and_grams_v82.pt", map_location="cpu", weights_only=False)
    joint_ckpt = torch.load(ARTIFACTS_DIR / "joint_g2_p4_models_v82.pt", map_location="cpu", weights_only=False)

    catalog = mb_pack["catalog"]
    eps0_rms = float(mb_pack["eps0_rms"])
    m_l_by_blk = joint_ckpt["m_l_by_block"]

    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    # Encode audit3_int into Joint Lorentz, Joint Euclidean, and Intra-Only Lorentz spaces
    xAud, sAud = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)
    m_lor = JointCapabilityRegionModel("lorentz", m_l_by_blk).to(DEVICE)
    m_lor.load_state_dict(joint_ckpt["lorentz_runs"][0]["state_dict"])
    m_lor.eval()
    m_euc = JointCapabilityRegionModel("euclidean", m_l_by_blk).to(DEVICE)
    m_euc.load_state_dict(joint_ckpt["euclidean_runs"][0]["state_dict"])
    m_euc.eval()
    m_intra = SharedFactorEncoder("lorentz").to(DEVICE)
    m_intra.load_state_dict(joint_ckpt["lorentz_intra_only_enc"])
    m_intra.eval()

    with torch.no_grad():
        z_lor = m_lor.encode_anchor(xAud, sAud)
        z_euc = m_euc.encode_anchor(xAud, sAud)
        z_intra = m_intra.encode(xAud, sAud)

    print("[Step 3] Extracting leak-free train_fp_a causal coupling graph...", flush=True)
    tr_graph = run_adjacent_causal_scan(
        "train_fp_a", wrapper, heads, experts, probe, probes, phys, catalog, eps0_rms,
        n_pick_per_mod=24, compute_null_and_logits=False,
    )
    atomic_save(tr_graph, ARTIFACTS_DIR / "p3_train_causal_graph_v82.pt")

    print("[Step 3] Running blind audit3_int 7-pair cross-layer causal intervention & continuation vs differentiation audit...", flush=True)
    aud_p3 = run_adjacent_causal_scan(
        "audit3_int", wrapper, heads, experts, probe, probes, phys, catalog, eps0_rms,
        n_pick_per_mod=12, z_lor=z_lor, z_euc=z_euc, z_intra=z_intra, compute_null_and_logits=True,
    )

    prov = compute_transitive_stage_provenance(
        "Step3_P3_Cross_Layer_Causal_Intervention_V82",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step2_upstream_H_unified": step2_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"adjacent_pairs": 7, "n_pick_per_mod_audit": 12, "n_pick_per_mod_train_graph": 24},
    )

    report = {
        "blocks_covered": list(BLOCKS_8),
        "adjacent_pairs_covered": [f"B{BLOCKS_8[i]}->B{BLOCKS_8[i+1]}" for i in range(len(BLOCKS_8) - 1)],
        "p3_audit3_int": aud_p3,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(report, REPORTS_DIR / "step3_p3_cross_layer_intervention_report.json")
    print(f"[Step 3] COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
