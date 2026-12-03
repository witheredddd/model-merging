import json
import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_and_heads import TASKS_4, load_clip_and_heads, load_4task_datasets
from hrpen_net import HRPENNetwork
from lorentz_ops import euc_busemann, euc_dist_sq, lorentz_busemann, lorentz_dist_sq


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    denom = torch.sqrt((ac * ac).sum() * (bc * bc).sum()).clamp_min(1e-12)
    return float(((ac * bc).sum() / denom).item())


def spearman_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    # Average ranks not strictly needed for continuous activations/distances; double argsort on GPU is fast & exact for distinct floats
    ra = torch.argsort(torch.argsort(a)).float()
    rb = torch.argsort(torch.argsort(b)).float()
    return pearson_corr(ra, rb)


@torch.no_grad()
def collect_base_states(visual, imgs: torch.Tensor) -> Dict:
    """Run FP32 base CLIP ViT-B/16 and store intermediate pre-block & pre-ln2 hidden states."""
    x = visual.conv1(imgs.float())
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls_tok = visual.class_embedding.float() + torch.zeros(
        x.shape[0], 1, x.shape[-1], dtype=torch.float32, device=imgs.device
    )
    x = torch.cat([cls_tok, x], dim=1)
    x = x + visual.positional_embedding.float()
    x = visual.patch_dropout(x)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)  # [L_tok, B, 768]

    x_att_map = {}
    h_gelu_map = {}
    u_base_map = {}
    for idx, block in enumerate(visual.transformer.resblocks):
        x_att = x + block.ls_1(block.attention(block.ln_1(x)))
        x_ln2 = block.ln_2(x_att)
        u = F.linear(x_ln2, block.mlp.c_fc.weight.float(), block.mlp.c_fc.bias.float())
        h = block.mlp.gelu(u)
        y = F.linear(h, block.mlp.c_proj.weight.float(), block.mlp.c_proj.bias.float())
        x = x_att + block.ls_2(y)
        if idx >= 4:
            x_att_map[idx] = x_att
            u_base_map[idx] = u
            h_gelu_map[idx] = h
    return {"x_att": x_att_map, "u": u_base_map, "h": h_gelu_map}


def jvp_fd_sanity_check(visual, imgs_small: torch.Tensor, base_states: Dict, src_blk: int, src_neuron: int, eps: float = 1e-2) -> float:
    """Compare centered finite difference against exact autograd JVP on 1 source neuron -> B12 Read pre-activations."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    x_att_j = base_states["x_att"][src_blk]
    h_j = base_states["h"][src_blk]  # [L_tok, B, 3072]

    with sdpa_kernel(SDPBackend.MATH):
        _, jvp_u11 = torch.autograd.functional.jvp(
            lambda a: _run_from_neuron(visual, x_att_j, h_j, src_blk, src_neuron, a),
            (torch.tensor(0.0, device=imgs_small.device),),
            (torch.tensor(1.0, device=imgs_small.device),),
        )
    exact_rms = torch.sqrt((jvp_u11 ** 2).mean(dim=(0, 1)))

    with torch.no_grad():
        u_p = _run_from_neuron(visual, x_att_j, h_j, src_blk, src_neuron, torch.tensor(eps, device=imgs_small.device))
        u_m = _run_from_neuron(visual, x_att_j, h_j, src_blk, src_neuron, torch.tensor(-eps, device=imgs_small.device))
        fd_rms = torch.sqrt((((u_p - u_m) / (2.0 * eps)) ** 2).mean(dim=(0, 1)))

    rel_err = float(((fd_rms - exact_rms).abs().max() / exact_rms.max().clamp_min(1e-8)).item())
    return rel_err


def _run_from_neuron(visual, x_att_j, h_j, src_blk: int, src_neuron: int, alpha: torch.Tensor) -> torch.Tensor:
    blk_j = visual.transformer.resblocks[src_blk]
    dh = torch.zeros_like(h_j)
    dh[:, :, src_neuron] = alpha
    y_j = F.linear(h_j + dh, blk_j.mlp.c_proj.weight.float(), blk_j.mlp.c_proj.bias.float())
    x = x_att_j + blk_j.ls_2(y_j)
    for idx in range(src_blk + 1, 12):
        blk = visual.transformer.resblocks[idx]
        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        if idx == 11:
            return F.linear(blk.ln_2(x), blk.mlp.c_fc.weight.float(), blk.mlp.c_fc.bias.float())
        x = x + blk.ls_2(blk.mlp(blk.ln_2(x)))
    raise RuntimeError("Unreachable")


@torch.no_grad()
def measure_coupling_for_batch(
    visual,
    imgs: torch.Tensor,
    sources: List[Tuple[int, int]],
    eps: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      T_full: [84, 8*3072] FP32 on CPU
      T_direct: [84, 8*3072] FP32 on CPU
    """
    base = collect_base_states(visual, imgs)
    B = imgs.shape[0]
    L_tok = base["x_att"][4].shape[0]
    n_src = len(sources)
    T_full = torch.zeros((n_src, 8 * 3072), dtype=torch.float32)
    T_direct = torch.zeros((n_src, 8 * 3072), dtype=torch.float32)

    # Precompute LN2 normalization components for blocks 5..11 (indices 5..11)
    ln_cache = {}
    for l_i in range(5, 12):
        blk_i = visual.transformer.resblocks[l_i]
        x_in = base["x_att"][l_i].reshape(-1, 768)  # [L_tok*B, 768]
        ln = blk_i.ln_2
        mean = x_in.mean(dim=-1, keepdim=True)
        xc = x_in - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + ln.eps)
        x_hat = xc * inv_std
        ln_cache[l_i] = (inv_std, x_hat, ln.weight.float(), blk_i.mlp.c_fc.weight.float())

    for s_idx, (l_j, n_j) in enumerate(sources):
        blk_j = visual.transformer.resblocks[l_j]
        # Build batched [+eps, -eps] states along batch dim
        h_j = base["h"][l_j]  # [L_tok, B, 3072]
        h_both = torch.cat([h_j, h_j], dim=1)  # [L_tok, 2B, 3072]
        h_both[:, :B, n_j] += eps
        h_both[:, B:, n_j] -= eps

        x_att_both = torch.cat([base["x_att"][l_j], base["x_att"][l_j]], dim=1)
        y_both = F.linear(h_both, blk_j.mlp.c_proj.weight.float(), blk_j.mlp.c_proj.bias.float())
        x = x_att_both + blk_j.ls_2(y_both)

        # Propagate through downstream blocks l_i = l_j+1 .. 11
        for l_i in range(l_j + 1, 12):
            blk_i = visual.transformer.resblocks[l_i]
            x = x + blk_i.ls_1(blk_i.attention(blk_i.ln_1(x)))
            x_ln2 = blk_i.ln_2(x)
            u_both = F.linear(x_ln2, blk_i.mlp.c_fc.weight.float(), blk_i.mlp.c_fc.bias.float())
            du = (u_both[:, :B, :] - u_both[:, B:, :]) / (2.0 * eps)  # [L_tok, B, 3072]
            rms_full = torch.sqrt((du * du).mean(dim=(0, 1))).cpu()
            slot_i = l_i - 4
            T_full[s_idx, slot_i * 3072 : (slot_i + 1) * 3072] = rms_full

            # Direct residual + LN2 analytical Jacobian path: v = ls_2(w_j^W)
            w_w = blk_j.mlp.c_proj.weight.float()[:, n_j]
            v = blk_j.ls_2(w_w.unsqueeze(0)).squeeze(0)  # [768]
            inv_std, x_hat, gamma, w_r_mat = ln_cache[l_i]
            v_c = v - v.mean()
            dot_xh = (x_hat * v).mean(dim=-1, keepdim=True)
            j_v = gamma * inv_std * (v_c.unsqueeze(0) - x_hat * dot_xh)  # [L_tok*B, 768]
            du_dir = j_v @ w_r_mat.t()  # [L_tok*B, 3072]
            rms_dir = torch.sqrt((du_dir * du_dir).mean(dim=0)).cpu()
            T_direct[s_idx, slot_i * 3072 : (slot_i + 1) * 3072] = rms_dir

            if l_i < 11:
                h_next = blk_i.mlp.gelu(u_both)
                y_next = F.linear(h_next, blk_i.mlp.c_proj.weight.float(), blk_i.mlp.c_proj.bias.float())
                x = x + blk_i.ls_2(y_next)

    return T_full, T_direct


@torch.no_grad()
def extract_hrpen_predictors(ckpt_path: str, visual, device: torch.device) -> Dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    geom = args["geometry"]
    hrpen = HRPENNetwork(
        visual, num_tasks=len(TASKS_4), geometry=geom, init_scale_s=args.get("init_scale_s", 0.30)
    ).to(device)
    hrpen.load_state_dict(ckpt["hrpen_state"])
    hrpen.eval()

    f, pR0, pW0 = hrpen.encode_initial_state()
    pR, pW = pR0, pW0
    z_t = hrpen.task_conds[TASKS_4.index("SVHN")]
    for _ in range(hrpen.S):
        nbr_R, c0_R, nbr_W, c0_W = hrpen.retrieve_dynamic_neighbors(pR, pW)
        pR, pW = hrpen._evolve_one_step(f, pR, pW, z_t, nbr_R, c0_R, nbr_W, c0_W)

    # Final s=2 neighbor retrieval & xi_R at pR, pW
    nbr_R_final, _, _, _ = hrpen.retrieve_dynamic_neighbors(pR, pW)
    logR, logW = hrpen._log_o(pR), hrpen._log_o(pW)
    h_self = hrpen.self_ref_net(torch.cat([f, logR, logW], dim=-1))
    r_emb = hrpen.role_emb.weight[0].unsqueeze(0).expand(hrpen.N, -1)
    a_R = F.normalize(hrpen.xi_base_head(torch.cat([f, r_emb], dim=-1)), p=2, dim=-1, eps=1e-8)
    z_b = z_t.unsqueeze(0).expand(hrpen.N, -1)
    tR_t = hrpen.xi_task_net(torch.cat([h_self, z_b, r_emb], dim=-1)) - hrpen.xi_task_net(
        torch.cat([h_self, torch.zeros_like(z_b), r_emb], dim=-1)
    )
    xi_R = F.normalize(a_R + tR_t, p=2, dim=-1, eps=1e-8)
    tau_d, tau_B = hrpen._tau_scales()

    return {
        "geometry": geom,
        "pR0": pR0.cpu(),
        "pW0": pW0.cpu(),
        "pRS": pR.cpu(),
        "pWS": pW.cpu(),
        "xi_R": xi_R.cpu(),
        "tau_d0": float(tau_d[0].item()),
        "tau_B0": float(tau_B[0].item()),
        "nbr_R": nbr_R_final.cpu(),
    }


def main():
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)

    enc, _ = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    visual = enc.model.visual.to(device).float()
    visual.eval()
    for p in visual.parameters():
        p.requires_grad_(False)

    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=32, num_workers=2)
    svhn_imgs, _ = next(iter(datasets_dict["SVHN"].test_loader))
    dtd_imgs, _ = next(iter(datasets_dict["DTD"].test_loader))
    svhn_imgs = svhn_imgs[:32].to(device)
    dtd_imgs = dtd_imgs[:32].to(device)
    comb_imgs = torch.cat([svhn_imgs[:16], dtd_imgs[:16]], dim=0)

    # Stratified selection of 84 source Write neurons across B5..B11 (indices 4..10)
    base_comb = collect_base_states(visual, comb_imgs)
    sources: List[Tuple[int, int]] = []
    g_src = torch.Generator().manual_seed(42)
    for l_j in range(4, 11):
        h_j = base_comb["h"][l_j]  # [L_tok, 32, 3072]
        act_rms = torch.sqrt((h_j * h_j).mean(dim=(0, 1)))
        top6 = torch.topk(act_rms, k=6).indices.tolist()
        rem = [i for i in range(3072) if i not in top6]
        perm = torch.randperm(len(rem), generator=g_src)[:6].tolist()
        rand6 = [rem[p] for p in perm]
        for n_j in top6 + rand6:
            sources.append((l_j, n_j))

    # JVP vs FD sanity check
    base_small = collect_base_states(visual, svhn_imgs[:4])
    jvp_rel_err = jvp_fd_sanity_check(visual, svhn_imgs[:4], base_small, sources[0][0], sources[0][1], eps=1e-2)
    print(f"[Exp D] JVP vs FD centered sanity check max_rel_err = {jvp_rel_err:.3e}")

    # Measure T_full & T_direct on SVHN and DTD batches
    T_full_svhn, T_dir_svhn = measure_coupling_for_batch(visual, svhn_imgs, sources)
    T_full_dtd, T_dir_dtd = measure_coupling_for_batch(visual, dtd_imgs, sources)
    T_full_comb = 0.5 * (T_full_svhn + T_full_dtd)
    T_dir_comb = 0.5 * (T_dir_svhn + T_dir_dtd)

    # Compute source indices in [0..24575] and downstream masks
    src_global = torch.tensor([(l_j - 4) * 3072 + n_j for l_j, n_j in sources], dtype=torch.long)  # [84]
    tgt_layers = torch.arange(24576, dtype=torch.long) // 3072 + 4  # 4..11
    src_layers = torch.tensor([l_j for l_j, _ in sources], dtype=torch.long)
    gap_mat = tgt_layers.unsqueeze(0) - src_layers.unsqueeze(1)  # [84, 24576]
    down_mask = gap_mat > 0  # [84, 24576] (~1,032,192 pairs)

    # Static weight predictors
    wR_raw = torch.cat([visual.transformer.resblocks[idx].mlp.c_fc.weight.float().cpu() for idx in range(4, 12)], dim=0)
    wW_raw = torch.cat([visual.transformer.resblocks[idx].mlp.c_proj.weight.float().t().cpu() for idx in range(4, 12)], dim=0)
    wR_unit = F.normalize(wR_raw, p=2, dim=-1, eps=1e-8)
    wW_unit = F.normalize(wW_raw, p=2, dim=-1, eps=1e-8)

    abs_dot = (wW_raw[src_global] @ wR_raw.t()).abs()  # [84, 24576]
    abs_C0 = (wW_unit[src_global] @ wR_unit.t()).abs()  # [84, 24576]

    lor = extract_hrpen_predictors("checkpoints/joint4_hrpen_lor_final.pt", visual, device)
    euc = extract_hrpen_predictors("checkpoints/joint4_hrpen_euc_final.pt", visual, device)

    def _geom_matrices(pred_dict: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        geom = pred_dict["geometry"]
        dist_fn = lorentz_dist_sq if geom == "lorentz" else euc_dist_sq
        buse_fn = lorentz_busemann if geom == "lorentz" else euc_busemann
        pR0, pW0 = pred_dict["pR0"].to(device), pred_dict["pW0"].to(device)
        pRS, pWS = pred_dict["pRS"].to(device), pred_dict["pWS"].to(device)
        xi_R = pred_dict["xi_R"].to(device)

        neg_d0 = torch.empty((len(sources), 24576), dtype=torch.float32)
        neg_dS = torch.empty((len(sources), 24576), dtype=torch.float32)
        kern_S = torch.empty((len(sources), 24576), dtype=torch.float32)
        for s_i, g_j in enumerate(src_global.tolist()):
            pj0 = pW0[g_j].unsqueeze(0).expand(24576, -1)
            pjS = pWS[g_j].unsqueeze(0).expand(24576, -1)
            d2_0 = dist_fn(pR0, pj0)
            d2_S = dist_fn(pRS, pjS)
            neg_d0[s_i] = (-torch.sqrt(d2_0.clamp_min(0.0))).cpu()
            neg_dS[s_i] = (-torch.sqrt(d2_S.clamp_min(0.0))).cpu()
            b_diff = buse_fn(pRS, xi_R) - buse_fn(pjS, xi_R)
            loc_k = torch.exp(-d2_S / (2.0 * (pred_dict["tau_d0"] ** 2)))
            k_val = loc_k * torch.sigmoid(b_diff / pred_dict["tau_B0"])
            kern_S[s_i] = k_val.cpu()
        return neg_d0, neg_dS, kern_S

    lor_neg_d0, lor_neg_dS, lor_kern_S = _geom_matrices(lor)
    euc_neg_d0, euc_neg_dS, euc_kern_S = _geom_matrices(euc)

    predictors = {
        "abs_C0": abs_C0,
        "abs_dot": abs_dot,
        "lor_neg_dist_P0": lor_neg_d0,
        "lor_neg_dist_PS": lor_neg_dS,
        "lor_kernel_PS": lor_kern_S,
        "euc_neg_dist_P0": euc_neg_d0,
        "euc_neg_dist_PS": euc_neg_dS,
        "euc_kernel_PS": euc_kern_S,
    }

    # Global & gap-stratified correlations on GPU for speed
    def _corr_table(target_mat: torch.Tensor, tag: str) -> Dict:
        tgt_g = target_mat.to(device)
        m_g = down_mask.to(device)
        gap_g = gap_mat.to(device)
        res = {"global": {}, "by_gap": {}}
        t_all = tgt_g[m_g]
        for pname, pmat in predictors.items():
            p_g = pmat.to(device)
            p_all = p_g[m_g]
            res["global"][pname] = {
                "spearman": round(spearman_corr(t_all, p_all), 4),
                "pearson": round(pearson_corr(t_all, p_all), 4),
            }
        for dl in range(1, 8):
            mg_dl = gap_g == dl
            t_dl = tgt_g[mg_dl]
            res["by_gap"][f"dl={dl}"] = {}
            for pname, pmat in predictors.items():
                p_dl = pmat.to(device)[mg_dl]
                res["by_gap"][f"dl={dl}"][pname] = {
                    "spearman": round(spearman_corr(t_dl, p_dl), 4),
                    "pearson": round(pearson_corr(t_dl, p_dl), 4),
                }
        print(f"  [Exp D {tag}] Global Spearman:", {k: v["spearman"] for k, v in res["global"].items()})
        print(f"  [Exp D {tag}] dl=1   Spearman:", {k: v["spearman"] for k, v in res["by_gap"]["dl=1"].items()})
        return res

    svhn_vs_dtd_full = round(spearman_corr(T_full_svhn[down_mask].to(device), T_full_dtd[down_mask].to(device)), 4)
    svhn_vs_dtd_dir = round(spearman_corr(T_dir_svhn[down_mask].to(device), T_dir_dtd[down_mask].to(device)), 4)
    full_vs_dir_svhn = round(spearman_corr(T_full_svhn[down_mask].to(device), T_dir_svhn[down_mask].to(device)), 4)
    print(f"[Exp D] Cross-dataset Spearman T_full(SVHN, DTD)={svhn_vs_dtd_full}, T_dir={svhn_vs_dtd_dir}, T_full vs T_dir(SVHN)={full_vs_dir_svhn}")

    corr_results = {
        "T_full_SVHN": _corr_table(T_full_svhn, "T_full_SVHN"),
        "T_full_DTD": _corr_table(T_full_dtd, "T_full_DTD"),
        "T_full_Combined": _corr_table(T_full_comb, "T_full_Combined"),
        "T_direct_LN_SVHN": _corr_table(T_dir_svhn, "T_direct_LN_SVHN"),
    }

    # Retrieved neighbor enrichment audit on downstream measured pairs
    src_lookup = {int(g): idx for idx, g in enumerate(src_global.tolist())}
    bg_svhn_mean = float(T_full_svhn[down_mask].mean().item())
    bg_svhn_q99 = float(torch.quantile(T_full_svhn[down_mask].to(device), 0.99).item())
    bg_dtd_mean = float(T_full_dtd[down_mask].mean().item())

    def _enrichment(nbr_R: torch.Tensor, tag: str) -> Dict:
        out_e = {}
        for slice_name, sl in [("dyn16", slice(0, 16)), ("compat8", slice(16, 24)), ("explore8", slice(24, 32))]:
            vals_s, vals_d = [], []
            for tgt_i in range(24576):
                l_i = tgt_i // 3072 + 4
                for nb in nbr_R[tgt_i, sl].tolist():
                    if nb in src_lookup:
                        s_idx = src_lookup[nb]
                        if l_i > sources[s_idx][0]:
                            vals_s.append(float(T_full_svhn[s_idx, tgt_i].item()))
                            vals_d.append(float(T_full_dtd[s_idx, tgt_i].item()))
            n_hits = len(vals_s)
            if n_hits > 0:
                vs = torch.tensor(vals_s)
                vd = torch.tensor(vals_d)
                m_s = float(vs.mean().item())
                m_d = float(vd.mean().item())
                top1pct_s = float((vs >= bg_svhn_q99).float().mean().item())
            else:
                m_s = m_d = top1pct_s = 0.0
            out_e[slice_name] = {
                "n_downstream_hits": n_hits,
                "svhn_mean": round(m_s, 6),
                "svhn_enrichment_vs_bg": round(m_s / max(bg_svhn_mean, 1e-12), 3),
                "svhn_top1pct_rate": round(top1pct_s, 4),
                "dtd_mean": round(m_d, 6),
                "dtd_enrichment_vs_bg": round(m_d / max(bg_dtd_mean, 1e-12), 3),
            }
        print(f"  [Exp D Enrichment {tag}]", out_e)
        return out_e

    enrichment = {
        "bg_svhn_mean": round(bg_svhn_mean, 6),
        "bg_svhn_p99": round(bg_svhn_q99, 6),
        "bg_dtd_mean": round(bg_dtd_mean, 6),
        "HRPEN_Lorentz": _enrichment(lor["nbr_R"], "HRPEN_Lor"),
        "HRPEN_Euclidean": _enrichment(euc["nbr_R"], "HRPEN_Euc"),
    }

    report = {
        "n_sources": len(sources),
        "n_downstream_pairs": int(down_mask.sum().item()),
        "jvp_vs_fd_max_rel_err": jvp_rel_err,
        "cross_dataset_spearman": {
            "T_full_SVHN_vs_DTD": svhn_vs_dtd_full,
            "T_direct_SVHN_vs_DTD": svhn_vs_dtd_dir,
            "T_full_vs_T_direct_SVHN": full_vs_dir_svhn,
        },
        "correlations": corr_results,
        "neighbor_enrichment": enrichment,
    }
    with open("results/diag_expD_coupling.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved results/diag_expD_coupling.json")


if __name__ == "__main__":
    main()
