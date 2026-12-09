import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from diag_oracle_and_read import load_phase0_bundle, project_chunked
from hyperbolic_router import GlobalHyperbolicRouter, ParitySeparatedEncoder
from mhron40_data import MERGING_FR_ROOT, TASKS_3, disable_tf32, load_val_datasets
from rw_crosscoder import MultiComponentRWCrosscoder, TARGET_BLOCKS
from train_mhron50_stage2 import load_full_expert_deltas


def gram_eigs_stats(G_sym: torch.Tensor) -> Dict[str, float]:
    """Effective ranks from a symmetric PSD Gram matrix [N, N]."""
    lam = torch.linalg.eigvalsh(G_sym.float()).clamp_min(0.0).sort(descending=True).values
    tot = lam.sum().clamp_min(1e-12)
    p = lam / tot
    pr = float(((tot * tot) / (lam * lam).sum().clamp_min(1e-24)).item())
    exp_h = float(torch.exp(-(p * p.clamp_min(1e-20).log()).sum()).item())
    cum = torch.cumsum(p, dim=0)
    r90 = int(torch.where(cum >= 0.90)[0][0].item()) + 1 if bool((cum >= 0.90).any().item()) else int(lam.numel())
    r95 = int(torch.where(cum >= 0.95)[0][0].item()) + 1 if bool((cum >= 0.95).any().item()) else int(lam.numel())
    return {"PR": pr, "expH": exp_h, "r_90": r90, "r_95": r95}


def feat_eigs_stats(X: torch.Tensor, center: bool = False) -> Dict[str, float]:
    Xf = X.float()
    if center:
        Xf = Xf - Xf.mean(dim=0, keepdim=True)
    G = (Xf.t() @ Xf) if Xf.shape[1] <= Xf.shape[0] else (Xf @ Xf.t())
    return gram_eigs_stats(G)


def fast_spearman(x: torch.Tensor, y: torch.Tensor, max_n: int = 200000) -> float:
    xf = x.reshape(-1).float()
    yf = y.reshape(-1).float()
    n = int(xf.numel())
    if n < 3:
        return 0.0
    if n > max_n:
        idx = torch.linspace(0, n - 1, max_n, device=xf.device).long()
        xf = xf[idx]
        yf = yf[idx]
    rx = torch.argsort(torch.argsort(xf)).float()
    ry = torch.argsort(torch.argsort(yf)).float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx * rx).sum() * (ry * ry).sum()).clamp_min(1e-12)
    return float(((rx * ry).sum() / denom).item())


def fast_auroc(scores: torch.Tensor, pos_mask: torch.Tensor, neg_mask: torch.Tensor) -> Optional[float]:
    n_p = int(pos_mask.sum().item())
    n_n = int(neg_mask.sum().item())
    if n_p < 5 or n_n < 5:
        return None
    idx_pn = torch.where(pos_mask | neg_mask)[0]
    g_p = torch.Generator(device="cpu").manual_seed(123)
    perm = torch.randperm(int(idx_pn.numel()), generator=g_p).to(idx_pn.device)
    idx_pn = idx_pn[perm]
    s_pn = scores[idx_pn].float()
    y_pn = pos_mask[idx_pn]
    order = torch.argsort(s_pn)
    ranks = torch.empty_like(s_pn)
    ranks[order] = torch.arange(1, s_pn.numel() + 1, dtype=torch.float32, device=s_pn.device)
    auc = (ranks[y_pn].sum() - 0.5 * n_p * (n_p + 1)) / float(n_p * n_n)
    return float(auc.item())


@torch.no_grad()
def spectral_cluster_affinity(abs_rho: torch.Tensor, k_sub: int, n_iter: int = 25) -> torch.Tensor:
    """Deterministic spectral clustering on affinity matrix |rho_{sub}| [N, N] -> labels [N]."""
    N = abs_rho.shape[0]
    A = abs_rho.clone().float().clamp_min(0.0)
    A.fill_diagonal_(0.0)
    deg = A.sum(dim=-1).clamp_min(1e-6)
    d_inv_sqrt = deg.rsqrt()
    L_sym = A * d_inv_sqrt.unsqueeze(1) * d_inv_sqrt.unsqueeze(0)
    evals, evecs = torch.linalg.eigh(L_sym)
    U = evecs[:, -k_sub:]
    U = U / U.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Deterministic farthest-point k-means++ style init
    centers = [U[0]]
    d2 = ((U - centers[0].unsqueeze(0)) ** 2).sum(dim=-1)
    for _ in range(1, k_sub):
        ik = int(torch.argmax(d2).item())
        centers.append(U[ik])
        d2 = torch.minimum(d2, ((U - U[ik].unsqueeze(0)) ** 2).sum(dim=-1))
    C_k = torch.stack(centers, dim=0)
    labels = torch.zeros(N, dtype=torch.long, device=abs_rho.device)
    for _ in range(n_iter):
        dist2 = ((U.unsqueeze(1) - C_k.unsqueeze(0)) ** 2).sum(dim=-1)
        labels = torch.argmin(dist2, dim=-1)
        for c in range(k_sub):
            mc = labels == c
            if bool(mc.any().item()):
                C_k[c] = U[mc].mean(dim=0)
    return labels


@torch.no_grad()
def subcluster_separability(d_mat: torch.Tensor, labels: torch.Tensor, k_sub: int) -> Dict[str, float]:
    """Vectorized exact 1-NN LOO accuracy & Silhouette on distance matrix [N, N] (zero Python loop)."""
    N = d_mat.shape[0]
    if N < k_sub + 2 or len(torch.unique(labels)) < 2:
        return {"knn1_loo_acc": 0.0, "silhouette": 0.0}
    d_clean = d_mat.float().clone()
    d_clean.fill_diagonal_(0.0)
    d_work = d_clean.clone()
    d_work.fill_diagonal_(1e9)
    nn1 = torch.argmin(d_work, dim=-1)
    acc = float((labels[nn1] == labels).float().mean().item())

    oh = F.one_hot(labels, num_classes=k_sub).float()  # [N, k_sub]
    counts = oh.sum(dim=0)  # [k_sub]
    sum_d = d_clean @ oh    # [N, k_sub]
    row_idx = torch.arange(N, device=d_mat.device)
    same_cnt = (counts[labels] - 1.0).clamp_min(1.0)
    a_vec = sum_d[row_idx, labels] / same_cnt
    mean_other = sum_d / counts.clamp_min(1.0).unsqueeze(0)
    own_or_empty = oh.bool() | (counts.unsqueeze(0) == 0)
    mean_other = torch.where(own_or_empty, torch.full_like(mean_other, 1e9), mean_other)
    b_vec = mean_other.min(dim=-1).values
    valid = (counts[labels] > 1) & (b_vec < 1e8)
    if bool(valid.any().item()):
        sil_vec = (b_vec[valid] - a_vec[valid]) / torch.maximum(a_vec[valid], b_vec[valid]).clamp_min(1e-8)
        sil_val = float(sil_vec.mean().item())
    else:
        sil_val = 0.0
    return {"knn1_loo_acc": acc, "silhouette": sil_val}


@torch.no_grad()
def build_native_layer_samples(bundle: dict, h_val: Sequence[torch.Tensor]) -> List[dict]:
    """
    For each layer l in B5..B12, sample 1200 active neurons deterministically (400/task: top-200 eta + 200 stratified),
    and precompute the EXACT rank-2 native functional Gram G [1200, 1200], signed rho, and d_F.
    """
    T, L = len(TASKS_3), len(TARGET_BLOCKS)
    device = bundle["A_fp"].device
    act_mask = bundle["act_mask"]
    eta_flat = bundle["eta_flat"]
    W1_0, b1_0, w0_eff, dw_eff = bundle["W1_0"], bundle["b1_0"], bundle["w0_eff"], bundle["dw_eff"]
    act_dW1, act_db1, gelu_fns = bundle["act_dW1"], bundle["act_db1"], bundle["gelu_fns"]

    samples: List[dict] = []
    for l in range(L):
        s0, s1 = l * 3072, (l + 1) * 3072
        gen = torch.Generator(device="cpu").manual_seed(42 + l)
        t_list, idx_list = [], []
        for t in range(T):
            act_i = torch.where(act_mask[t, s0:s1])[0]
            eta_l = eta_flat[t, s0:s1][act_i]
            order = torch.argsort(eta_l, descending=True)
            n_top = min(200, int(order.numel()))
            top_i = act_i[order[:n_top]]
            rem = act_i[order[n_top:]]
            if rem.numel() > 200:
                perm = torch.randperm(int(rem.numel()), generator=gen)[:200].to(device)
                unif_i = rem[perm]
            else:
                unif_i = rem
            picked = torch.cat([top_i, unif_i], dim=0)
            t_list.append(torch.full_like(picked, t))
            idx_list.append(picked)

        t_l = torch.cat(t_list, dim=0)
        idx_l = torch.cat(idx_list, dim=0)
        p_global = l * 3072 + idx_l

        hl = h_val[l].reshape(-1, 768)
        a0 = gelu_fns[l](F.linear(hl, W1_0[l][idx_l], b1_0[l][idx_l]))  # [N_tok, M]
        at = gelu_fns[l](F.linear(hl, W1_0[l][idx_l] + act_dW1[t_l, l, idx_l], b1_0[l][idx_l] + act_db1[t_l, l, idx_l]))
        X0 = (at - a0).t().float()  # [M, N_tok]
        X1 = at.t().float()         # [M, N_tok]
        V0 = w0_eff[l][idx_l].float()       # [M, 768]
        V1 = dw_eff[t_l, l, idx_l].float()  # [M, 768]

        X00 = X0 @ X0.t()
        X01 = X0 @ X1.t()
        X11 = X1 @ X1.t()
        V00 = V0 @ V0.t()
        V01 = V0 @ V1.t()
        V11 = V1 @ V1.t()
        G = X00 * V00 + X01 * V01 + X01.t() * V01.t() + X11 * V11
        diag = G.diag().clamp_min(1e-12)
        inv_s = diag.rsqrt()
        rho = (G * inv_s.unsqueeze(1) * inv_s.unsqueeze(0)).clamp(-1.0, 1.0)
        rho.fill_diagonal_(1.0)
        d_F = torch.sqrt((2.0 * (1.0 - rho.abs())).clamp_min(0.0))

        A_s = bundle["A_fp"][t_l, p_global, :128].float()
        B_s = bundle["B_fp_bf16"][t_l, p_global].float()
        B_n = B_s / B_s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        A_n = A_s / A_s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        d_B_inv = torch.sqrt((2.0 * (1.0 - (B_n @ B_n.t()).abs())).clamp_min(0.0))
        d_A = torch.sqrt((2.0 * (1.0 - (A_n @ A_n.t()))).clamp_min(0.0))

        samples.append({
            "layer": l,
            "t": t_l,
            "idx": idx_l,
            "p_global": p_global,
            "G": G,
            "rho": rho,
            "d_F": d_F,
            "A_s": A_s,
            "B_s": B_s,
            "cos_B": B_n @ B_n.t(),
            "cos_A": A_n @ A_n.t(),
            "d_B_inv": d_B_inv,
            "d_A": d_A,
            "native_G_spec": gram_eigs_stats(G),
            "native_rho_spec": gram_eigs_stats(rho),
            "raw_B_spec": gram_eigs_stats(B_s @ B_s.t()),
            "raw_A_spec": feat_eigs_stats(A_s, center=False),
        })
    return samples


def load_ckpt_and_route(ckpt_path: str, bundle: dict, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cargs = ckpt["args"]
    geom = cargs["geometry"]
    T, L = len(TASKS_3), len(TARGET_BLOCKS)

    enc = ParitySeparatedEncoder(
        dim_A=128, dim_B=6144, dim_B_comp=256,
        pol_dim=cargs.get("q_max", 32), geom_dim=16, geometry=geom,
        free_geometry=cargs.get("free_geometry", False),
    ).to(device)
    router = GlobalHyperbolicRouter(
        K_max=cargs.get("K_max", 128), K_init=cargs.get("K_init", 32),
        geom_dim=16, geometry=geom, tau=cargs.get("tau", 0.08),
        rho_max=cargs.get("rho_max", 1.10), freeze_rho=True,
        free_geometry=cargs.get("free_geometry", False),
    ).to(device)
    cc = MultiComponentRWCrosscoder(
        num_tasks=T, num_layers=L,
        K_max=cargs.get("K_max", 128), K_init=cargs.get("K_init", 32),
        q_max=cargs.get("q_max", 32), q_init=cargs.get("q_init", 16),
        geom_dim=16, pol_dim=cargs.get("q_max", 32),
        geometry=geom, read_mode=cargs.get("read_mode", "C_inv_ln2_ortho"),
        write_mode=cargs.get("write_mode", "ortho"),
        ln2_weight=bundle["ln2_w"], ln2_bias=bundle["ln2_b"],
    ).to(device)

    enc.load_state_dict(ckpt["enc_state_dict"])
    if geom == "random_partition":
        router.rand_a_hard = ckpt["router_state_dict"]["rand_a_hard"].to(device)
        router.rand_null = ckpt["router_state_dict"]["rand_null"].to(device)
    router.load_state_dict(ckpt["router_state_dict"])
    cc.load_state_dict(ckpt["crosscoder_state_dict"])
    enc.eval(); router.eval(); cc.eval()

    with torch.no_grad():
        z_ev, p_ev, hs_ev = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        as_ev = router.route(z_ev, hs_ev, bundle["act_mask"], mode="hard", unconstrained_global=False)

    return {
        "tag": cargs.get("tag", os.path.basename(ckpt_path)),
        "geometry": geom,
        "enc": enc,
        "router": router,
        "cc": cc,
        "z_ev": z_ev,
        "p_ev": p_ev,
        "hs_ev": hs_ev,
        "as_ev": as_ev,
    }


@torch.no_grad()
def run_parts_abc_for_model(model: dict, layer_samples: List[dict], device: torch.device) -> Dict[str, object]:
    """Run Parts A (neighborhood consistency + 4-stage ranks), B (z vs p discrimination), and C (sub-structure)."""
    router: GlobalHyperbolicRouter = model["router"]
    z_ev: torch.Tensor = model["z_ev"]
    p_ev: torch.Tensor = model["p_ev"]
    as_ev: dict = model["as_ev"]
    geom: str = model["geometry"]
    L = len(layer_samples)

    knn_metrics_by_layer: List[dict] = []
    partB_by_layer: List[dict] = []
    within_ball_z_d, within_ball_p_d, within_ball_f_d = [], [], []
    within_ball_z_d_b12, within_ball_p_d_b12, within_ball_f_d_b12 = [], [], []
    subcluster_candidates: List[Tuple[int, int, int, dict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    chain_native_G, chain_native_rho, chain_B, chain_A = [], [], [], []
    chain_p, chain_z_unc, chain_z_cen = [], [], []

    for ls in layer_samples:
        l = ls["layer"]
        t_l = ls["t"]
        p_g = ls["p_global"]
        rho = ls["rho"]
        abs_rho = rho.abs()
        d_F = ls["d_F"]
        M = int(t_l.numel())

        z_s = z_ev[t_l, p_g]
        p_s = p_ev[t_l, p_g]
        tan_s = router.log_o(z_s)
        a_s = as_ev["a_hard_reg"][t_l, p_g]  # [M, K_max]
        a_null_s = as_ev["a_hard_null"][t_l, p_g]
        u_assign = torch.where(a_null_s > 0.5, torch.full_like(t_l, -1), torch.argmax(a_s, dim=-1))

        # 4-stage dimensionality chain
        chain_native_G.append(ls["native_G_spec"])
        chain_native_rho.append(ls["native_rho_spec"])
        chain_B.append(ls["raw_B_spec"])
        chain_A.append(ls["raw_A_spec"])
        chain_p.append(feat_eigs_stats(p_s, center=False))
        chain_z_unc.append(feat_eigs_stats(tan_s, center=False))
        chain_z_cen.append(feat_eigs_stats(tan_s, center=True))

        # Distances on sampled M neurons
        if geom in ("lorentz", "euclidean"):
            d_z = torch.sqrt(router.dist_sq(z_s.unsqueeze(1), z_s.unsqueeze(0)).clamp_min(0.0))
        else:
            d_z = torch.sqrt(((tan_s.unsqueeze(1) - tan_s.unsqueeze(0)) ** 2).sum(dim=-1).clamp_min(0.0))

        p_n = p_s / p_s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cos_p = (p_n @ p_n.t()).clamp(-1.0, 1.0)
        d_p_inv = torch.sqrt((2.0 * (1.0 - cos_p.abs())).clamp_min(0.0))

        gen_r = torch.Generator(device="cpu").manual_seed(777 + l)
        d_rand = torch.rand((M, M), generator=gen_r).to(device)
        d_rand = 0.5 * (d_rand + d_rand.t())

        xtask_mask = t_l.unsqueeze(1) != t_l.unsqueeze(0)
        triu_i, triu_j = torch.triu_indices(M, M, offset=1, device=device)

        def _knn_eval(d_mat: torch.Tensor) -> dict:
            dw = d_mat.clone()
            dw.fill_diagonal_(1e9)
            idx_all = torch.topk(dw, k=15, dim=-1, largest=False).indices
            knn_all_cos = float(abs_rho.gather(1, idx_all).mean().item())
            knn_all_df = float(d_F.gather(1, idx_all).mean().item())

            dw_xt = torch.where(xtask_mask, d_mat, torch.full_like(d_mat, 1e9))
            idx_xt = torch.topk(dw_xt, k=10, dim=-1, largest=False).indices
            knn_xt_cos = float(abs_rho.gather(1, idx_xt).mean().item())
            knn_xt_df = float(d_F.gather(1, idx_xt).mean().item())

            sp = fast_spearman(d_mat[triu_i, triu_j], d_F[triu_i, triu_j], max_n=120000)
            return {
                "knn15_abs_cos": knn_all_cos, "knn15_dF": knn_all_df,
                "knn10_xtask_abs_cos": knn_xt_cos, "knn10_xtask_dF": knn_xt_df,
                "spearman_dF": sp,
            }

        reg_valid = (u_assign[triu_i] >= 0) & (u_assign[triu_j] >= 0)
        same_reg = reg_valid & (u_assign[triu_i] == u_assign[triu_j])
        diff_reg = reg_valid & (u_assign[triu_i] != u_assign[triu_j])
        xt_pair = t_l[triu_i] != t_l[triu_j]
        ar_u = abs_rho[triu_i, triu_j]

        knn_metrics_by_layer.append({
            "z_geom": _knn_eval(d_z),
            "p_inv": _knn_eval(d_p_inv),
            "B_raw_inv": _knn_eval(ls["d_B_inv"]),
            "A_raw": _knn_eval(ls["d_A"]),
            "oracle_native": _knn_eval(d_F),
            "random": _knn_eval(d_rand),
            "same_region_abs_cos": float(ar_u[same_reg].mean().item()) if bool(same_reg.any().item()) else 0.0,
            "diff_region_abs_cos": float(ar_u[diff_reg].mean().item()) if bool(diff_reg.any().item()) else 0.0,
            "same_region_xtask_abs_cos": float(ar_u[same_reg & xt_pair].mean().item()) if bool((same_reg & xt_pair).any().item()) else 0.0,
            "diff_region_xtask_abs_cos": float(ar_u[diff_reg & xt_pair].mean().item()) if bool((diff_reg & xt_pair).any().item()) else 0.0,
            "n_same_region_pairs": int(same_reg.sum().item()),
        })

        # Part B: Pairwise AUROC & Polarity separation
        rho_u = rho[triu_i, triu_j]
        pos_sim = ar_u >= 0.50
        neg_dis = ar_u <= 0.10
        co_mem = (a_s @ a_s.t())[triu_i, triu_j]

        pos_aligned = rho_u >= 0.50
        neg_aligned = rho_u <= -0.50
        cos_p_u = cos_p[triu_i, triu_j]
        dz_u = d_z[triu_i, triu_j]

        partB_by_layer.append({
            "auroc_z_geom": fast_auroc(-dz_u, pos_sim, neg_dis),
            "auroc_p_inv": fast_auroc(cos_p_u.abs(), pos_sim, neg_dis),
            "auroc_B_raw_inv": fast_auroc(ls["cos_B"][triu_i, triu_j].abs(), pos_sim, neg_dis),
            "auroc_A_raw": fast_auroc(ls["cos_A"][triu_i, triu_j], pos_sim, neg_dis),
            "auroc_region_comem": fast_auroc(co_mem, pos_sim, neg_dis),
            "n_sim_pairs": int(pos_sim.sum().item()),
            "n_dis_pairs": int(neg_dis.sum().item()),
            "polarity_auroc_cos_p": fast_auroc(cos_p_u, pos_aligned, neg_aligned),
            "n_pos_aligned": int(pos_aligned.sum().item()),
            "n_neg_aligned": int(neg_aligned.sum().item()),
            "mean_d_z_same_sign_aligned": float(dz_u[pos_aligned].mean().item()) if bool(pos_aligned.any().item()) else None,
            "mean_d_z_opp_sign_aligned": float(dz_u[neg_aligned].mean().item()) if bool(neg_aligned.any().item()) else None,
        })

        if bool(same_reg.any().item()):
            if l < 7:
                within_ball_z_d.append(dz_u[same_reg])
                within_ball_p_d.append(d_p_inv[triu_i, triu_j][same_reg])
                within_ball_f_d.append(d_F[triu_i, triu_j][same_reg])
            else:
                within_ball_z_d_b12.append(dz_u[same_reg])
                within_ball_p_d_b12.append(d_p_inv[triu_i, triu_j][same_reg])
                within_ball_f_d_b12.append(d_F[triu_i, triu_j][same_reg])

        # Part C candidates (only active regions with >= 30 sampled neurons)
        if geom in ("lorentz", "euclidean"):
            for u_id in torch.unique(u_assign).tolist():
                if u_id < 0:
                    continue
                mu = torch.where(u_assign == u_id)[0]
                n_u = int(mu.numel())
                if n_u >= 30:
                    subcluster_candidates.append((
                        n_u, l, u_id,
                        gram_eigs_stats(ls["G"][mu][:, mu]),
                        ls["rho"][mu][:, mu],
                        d_z[mu][:, mu],
                        d_p_inv[mu][:, mu],
                        d_F[mu][:, mu],
                    ))

    def _avg_dicts(dlist: List[dict]) -> dict:
        if not dlist:
            return {}
        out = {}
        for k in dlist[0].keys():
            vals = [d[k] for d in dlist if d[k] is not None]
            out[k] = float(sum(vals) / len(vals)) if vals else None
        return out

    def _agg_knn(idx_range: Sequence[int]) -> dict:
        keys = ["z_geom", "p_inv", "B_raw_inv", "A_raw", "oracle_native", "random"]
        out = {k: _avg_dicts([knn_metrics_by_layer[l][k] for l in idx_range]) for k in keys}
        for sk in ["same_region_abs_cos", "diff_region_abs_cos", "same_region_xtask_abs_cos", "diff_region_xtask_abs_cos", "n_same_region_pairs"]:
            out[sk] = float(sum(knn_metrics_by_layer[l][sk] for l in idx_range) / len(idx_range))
        return out

    # Conditioned within-ball Spearman (z vs p against true d_F)
    cond_within = {}
    for label, zl_l, pl_l, fl_l in [
        ("B5_B11", within_ball_z_d, within_ball_p_d, within_ball_f_d),
        ("B12", within_ball_z_d_b12, within_ball_p_d_b12, within_ball_f_d_b12),
    ]:
        if zl_l:
            zc, pc, fc = torch.cat(zl_l), torch.cat(pl_l), torch.cat(fl_l)
            cond_within[label] = {
                "n_same_ball_pairs": int(fc.numel()),
                "spearman_z_vs_dF": fast_spearman(zc, fc, max_n=250000),
                "spearman_p_vs_dF": fast_spearman(pc, fc, max_n=250000),
            }
        else:
            cond_within[label] = {"n_same_ball_pairs": 0, "spearman_z_vs_dF": 0.0, "spearman_p_vs_dF": 0.0}

    # Part C: Top-20 largest (l, u) region instances with >= 30 sampled neurons
    partC_out: Dict[str, object] = {}
    if subcluster_candidates:
        subcluster_candidates.sort(key=lambda x: x[0], reverse=True)
        top20 = subcluster_candidates[:20]
        rows_c = []
        for n_u, l, u_id, g_spec, rho_sub, dz_sub, dp_sub, df_sub in top20:
            ar_sub = rho_sub.abs()
            ti_s, tj_s = torch.triu_indices(n_u, n_u, offset=1, device=device)
            mean_cos = float(ar_sub[ti_s, tj_s].mean().item())
            mean_df = float(df_sub[ti_s, tj_s].mean().item())
            row = {
                "layer": f"B{l+5}", "u": int(u_id), "n_sampled": int(n_u),
                "mean_abs_cos": mean_cos, "mean_dF": mean_df,
                "native_G_PR": g_spec["PR"], "native_G_r95": g_spec["r_95"],
            }
            for k_sub in (2, 4):
                lbls = spectral_cluster_affinity(ar_sub, k_sub=k_sub)
                sep_z = subcluster_separability(dz_sub, lbls, k_sub=k_sub)
                sep_p = subcluster_separability(dp_sub, lbls, k_sub=k_sub)
                sep_f = subcluster_separability(df_sub, lbls, k_sub=k_sub)
                row[f"k{k_sub}_z_acc"] = sep_z["knn1_loo_acc"]
                row[f"k{k_sub}_z_sil"] = sep_z["silhouette"]
                row[f"k{k_sub}_p_acc"] = sep_p["knn1_loo_acc"]
                row[f"k{k_sub}_p_sil"] = sep_p["silhouette"]
                row[f"k{k_sub}_oracle_df_acc"] = sep_f["knn1_loo_acc"]
                row[f"k{k_sub}_oracle_df_sil"] = sep_f["silhouette"]
            rows_c.append(row)

        partC_out = {
            "n_regions_ge30": len(subcluster_candidates),
            "n_evaluated": len(rows_c),
            "summary": {
                k: float(sum(r[k] for r in rows_c) / len(rows_c))
                for k in ["n_sampled", "mean_abs_cos", "mean_dF", "native_G_PR",
                          "k2_z_acc", "k2_z_sil", "k2_p_acc", "k2_p_sil", "k2_oracle_df_acc", "k2_oracle_df_sil",
                          "k4_z_acc", "k4_z_sil", "k4_p_acc", "k4_p_sil", "k4_oracle_df_acc", "k4_oracle_df_sil"]
            },
            "top5_regions": rows_c[:5],
        }

    return {
        "partA_4stage_chain": {
            "B5_B11": {
                "1_native_G": _avg_dicts(chain_native_G[:7]),
                "1b_native_rho": _avg_dicts(chain_native_rho[:7]),
                "2a_raw_B_6144": _avg_dicts(chain_B[:7]),
                "2b_raw_A_128": _avg_dicts(chain_A[:7]),
                "3_p_code_32": _avg_dicts(chain_p[:7]),
                "4a_tangent_z_uncentered": _avg_dicts(chain_z_unc[:7]),
                "4b_tangent_z_centered": _avg_dicts(chain_z_cen[:7]),
            },
            "B12": {
                "1_native_G": chain_native_G[7],
                "1b_native_rho": chain_native_rho[7],
                "2a_raw_B_6144": chain_B[7],
                "2b_raw_A_128": chain_A[7],
                "3_p_code_32": chain_p[7],
                "4a_tangent_z_uncentered": chain_z_unc[7],
                "4b_tangent_z_centered": chain_z_cen[7],
            },
        },
        "partA_neighborhood_consistency": {
            "B5_B11": _agg_knn(range(7)),
            "B12": _agg_knn([7]),
        },
        "partB_discrimination": {
            "B5_B11": _avg_dicts(partB_by_layer[:7]),
            "B12": partB_by_layer[7],
            "conditioned_within_ball": cond_within,
        },
        "partC_multiscale_substructure": partC_out,
    }


@torch.no_grad()
def build_dev_test_hb4(wrapper, heads: dict, val_preprocess, device: torch.device, n_per_split: int = 300) -> dict:
    """Build strictly disjoint dev and test sets + cached B4 outputs [197, N, 768] once across all tasks."""
    val_ds = load_val_datasets(val_preprocess, TASKS_3, batch_size=64, num_workers=2)
    hb4_dev, lbl_dev, hb4_test, lbl_test = [], [], [], []
    for task in TASKS_3:
        ds = val_ds[task].test_dataset
        n_tot = len(ds)
        n_half = min(n_per_split, n_tot // 2)
        idx_all = torch.linspace(0, n_tot - 1, 2 * n_half).long().tolist()
        dev_i = idx_all[0::2]
        test_i = idx_all[1::2]
        assert len(set(dev_i).intersection(set(test_i))) == 0

        def _extract_split(indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
            imgs, lbls, hb4s = [], [], []
            for ii in indices:
                item = ds[ii]
                if isinstance(item, (tuple, list)):
                    imgs.append(item[0]); lbls.append(int(item[1]))
                else:
                    imgs.append(item["images"]); lbls.append(int(item["labels"]))
                if len(imgs) == 150 or ii == indices[-1]:
                    b_img = torch.stack(imgs, dim=0).to(device)
                    hb4s.append(wrapper.extract_b4(b_img, use_bf16=True))
                    imgs = []
            return torch.cat(hb4s, dim=1), torch.tensor(lbls, dtype=torch.long, device=device)

        hd, ld = _extract_split(dev_i)
        ht, lt = _extract_split(test_i)
        hb4_dev.append(hd); lbl_dev.append(ld)
        hb4_test.append(ht); lbl_test.append(lt)
    return {
        "heads": [heads[t] for t in TASKS_3],
        "hb4_dev": hb4_dev, "lbl_dev": lbl_dev,
        "hb4_test": hb4_test, "lbl_test": lbl_test,
    }


@torch.no_grad()
def forward_from_b5_static_bf16(
    wrapper,
    h_b4: torch.Tensor,
    dW1: Optional[torch.Tensor] = None,
    db1: Optional[torch.Tensor] = None,
    dW2: Optional[torch.Tensor] = None,
    db2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast pure-BF16 static merged forward avoiding non-TF32 FP32 split-branch overhead."""
    v = wrapper.visual
    x = h_b4.to(torch.bfloat16)
    first_active = min(wrapper.block_indices)
    total_blocks = len(v.transformer.resblocks)
    with torch.amp.autocast(device_type=h_b4.device.type, dtype=torch.bfloat16, enabled=True):
        for idx in range(first_active, total_blocks):
            block = v.transformer.resblocks[idx]
            x = x + block.ls_1(block.attention(block.ln_1(x)))
            x_ln2 = block.ln_2(x)
            if dW1 is None or idx not in wrapper.block_set:
                y = block.ls_2(block.mlp(x_ln2))
            else:
                slot = wrapper.block_set[idx]
                mlp = block.mlp
                w1 = (mlp.c_fc.weight.float() + dW1[slot].float()).to(torch.bfloat16)
                b1 = (mlp.c_fc.bias.float() + db1[slot].float()).to(torch.bfloat16)
                w2 = (mlp.c_proj.weight.float() + dW2[slot].float()).to(torch.bfloat16)
                b2 = (mlp.c_proj.bias.float() + db2[slot].float()).to(torch.bfloat16)
                h_mid = mlp.gelu(F.linear(x_ln2, w1, b1))
                y = block.ls_2(F.linear(h_mid, w2, b2))
            x = x + y
        x = x.permute(1, 0, 2)
        x = x.mean(dim=1) if v.global_average_pool else x[:, 0]
        x = v.ln_post(x)
        if v.proj is not None:
            x = x @ v.proj
    return x.float()


@torch.no_grad()
def eval_cls_from_hb4(
    wrapper,
    heads,
    hb4_list,
    lbl_list,
    dW1=None,
    db1=None,
    dW2=None,
    db2=None,
    task_indices: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    accs = {}
    vals = []
    t_ids = list(range(len(TASKS_3))) if task_indices is None else list(task_indices)
    for pos, t_idx in enumerate(t_ids):
        task = TASKS_3[t_idx]
        hb4 = hb4_list[pos]
        N = hb4.shape[1]
        corr = 0
        for s0 in range(0, N, 300):
            s1 = min(N, s0 + 300)
            feats = forward_from_b5_static_bf16(wrapper, hb4[:, s0:s1], dW1, db1, dW2, db2)
            logits = heads[pos](feats)
            corr += int((logits.argmax(dim=-1) == lbl_list[pos][s0:s1]).sum().item())
        acc = 100.0 * corr / max(1, N)
        accs[task] = acc
        vals.append(acc)
    return {"mean": sum(vals) / max(1, len(vals)), "per_task": accs}


@torch.no_grad()
def run_partD_classification_conflict(
    model: dict,
    bundle: dict,
    deltas: dict,
    cls_probe: dict,
    alpha_star_dev: float,
    base_dev_acc: dict,
    base_test_acc: dict,
    ta05_dev_acc: dict,
) -> Dict[str, object]:
    """
    Evaluate single-task LORO selectivity, alpha=0.5 cross-task conflict localization,
    and held-out (dev -> test) static region weight control (both matched top-16 and full active blocks).
    """
    wrapper = bundle["wrapper"]
    heads = cls_probe["heads"]
    router: GlobalHyperbolicRouter = model["router"]
    as_ev = model["as_ev"]
    T, L = len(TASKS_3), len(TARGET_BLOCKS)

    a_hard_reg = as_ev["a_hard_reg"].float()   # [T, L*3072, K_max]
    a_hard_null = as_ev["a_hard_null"].float() # [T, L*3072]
    act_u = torch.where(router.active_region_mask)[0].tolist()

    act_dW1 = (deltas["exp_dW1"] - deltas["res_dW1"]).float()
    act_db1 = (deltas["exp_db1"] - deltas["res_db1"]).float()
    act_dW2 = (deltas["exp_dW2"] - deltas["res_dW2"]).float()
    res_dW1_sum = deltas["res_dW1"].sum(dim=0).float()
    res_db1_sum = deltas["res_db1"].sum(dim=0).float()
    res_dW2_sum = deltas["res_dW2"].sum(dim=0).float()
    db2_exp_sum = deltas["exp_db2"].sum(dim=0).float()

    def _assemble_merge(lam: torch.Tensor, lam_null: float, res_scale: float):
        w_tp = torch.einsum("tpu,tu->tp", a_hard_reg, lam).view(T, L, 3072) + lam_null * a_hard_null.view(T, L, 3072)
        dW1_m = (w_tp.unsqueeze(-1) * act_dW1).sum(dim=0) + res_scale * res_dW1_sum
        db1_m = (w_tp * act_db1).sum(dim=0) + res_scale * res_db1_sum
        dW2_m = (w_tp.unsqueeze(2) * act_dW2).sum(dim=0) + res_scale * res_dW2_sum
        db2_m = res_scale * db2_exp_sum
        return dW1_m, db1_m, dW2_m, db2_m

    # Precompute region carrier energy per (t, u)
    e_tu = torch.zeros((T, router.K_max), dtype=torch.float32, device=a_hard_reg.device)
    for t in range(T):
        for u in act_u:
            au = a_hard_reg[t, :, u].view(L, 3072)
            if float(au.sum().item()) > 1e-6:
                e_tu[t, u] = float(((au.unsqueeze(-1) * act_dW1[t]) ** 2).sum().item() + ((au.unsqueeze(1) * act_dW2[t]) ** 2).sum().item())

    # Build 120-img/task deterministic screening slice from dev for fast inner LORO/conflict/greedy screening
    hb4_scr, lbl_scr = [], []
    for t in range(T):
        nd = int(cls_probe["hb4_dev"][t].shape[1])
        k_scr = min(120, nd)
        idx_scr = torch.linspace(0, nd - 1, k_scr).long().to(cls_probe["hb4_dev"][t].device)
        hb4_scr.append(cls_probe["hb4_dev"][t][:, idx_scr])
        lbl_scr.append(cls_probe["lbl_dev"][t][idx_scr])
    ta05_scr_acc = eval_cls_from_hb4(
        wrapper, heads, hb4_scr, lbl_scr,
        0.5 * deltas["exp_dW1"].sum(dim=0), 0.5 * deltas["exp_db1"].sum(dim=0),
        0.5 * deltas["exp_dW2"].sum(dim=0), 0.5 * deltas["exp_db2"].sum(dim=0),
    )

    # 1. Single-task selectivity (LORO on each single-task expert on dev screening slice)
    expert_base_scr = [
        eval_cls_from_hb4(
            wrapper, [heads[t]], [hb4_scr[t]], [lbl_scr[t]],
            deltas["exp_dW1"][t], deltas["exp_db1"][t], deltas["exp_dW2"][t], deltas["exp_db2"][t],
            task_indices=[t],
        )["per_task"]
        for t in range(T)
    ]
    loro_drops: Dict[int, List[float]] = {u: [0.0] * T for u in act_u}
    for t in range(T):
        task = TASKS_3[t]
        for u in act_u:
            if float(e_tu[t, u].item()) <= 1e-8:
                continue
            w_t = (1.0 - a_hard_reg[t, :, u]).view(L, 3072)
            dW1_s = w_t.unsqueeze(-1) * act_dW1[t] + deltas["res_dW1"][t]
            db1_s = w_t * act_db1[t] + deltas["res_db1"][t]
            dW2_s = w_t.unsqueeze(1) * act_dW2[t] + deltas["res_dW2"][t]
            r_s = eval_cls_from_hb4(
                wrapper, [heads[t]], [hb4_scr[t]], [lbl_scr[t]],
                dW1_s, db1_s, dW2_s, deltas["exp_db2"][t], task_indices=[t],
            )
            loro_drops[u][t] = max(0.0, expert_base_scr[t][task] - r_s["per_task"][task])

    impactful_purities = []
    n_impactful = 0
    for u in act_u:
        dr = loro_drops[u]
        tot_d = sum(dr)
        if tot_d >= 1.0:
            n_impactful += 1
            impactful_purities.append(max(dr) / max(tot_d, 1e-8))

    # 2. Cross-task conflict localization at uniform alpha = 0.5 merge on dev screening slice
    lam_half = torch.zeros((T, router.K_max), dtype=torch.float32, device=a_hard_reg.device)
    lam_half[:, act_u] = 0.5
    dw1_h, db1_h, dw2_h, db2_h = _assemble_merge(lam_half, lam_null=0.5, res_scale=0.5)
    block_effects: List[dict] = []
    for t in range(T):
        t_name = TASKS_3[t]
        for u in act_u:
            if float(e_tu[t, u].item()) <= 1e-8:
                continue
            au = a_hard_reg[t, :, u].view(L, 3072)
            dw1 = dw1_h - 0.5 * (au.unsqueeze(-1) * act_dW1[t])
            db1 = db1_h - 0.5 * (au * act_db1[t])
            dw2 = dw2_h - 0.5 * (au.unsqueeze(1) * act_dW2[t])
            r_ab = eval_cls_from_hb4(wrapper, heads, hb4_scr, lbl_scr, dw1, db1, dw2, db2_h)
            own_drop = ta05_scr_acc["per_task"][t_name] - r_ab["per_task"][t_name]
            other_gains = [r_ab["per_task"][TASKS_3[ot]] - ta05_scr_acc["per_task"][TASKS_3[ot]] for ot in range(T) if ot != t]
            other_gain = sum(other_gains) / float(T - 1)
            net_gain = r_ab["mean"] - ta05_scr_acc["mean"]
            block_effects.append({
                "t": t, "task": t_name, "u": int(u),
                "own_drop": own_drop, "other_gain": other_gain, "net_gain": net_gain,
                "sens": abs(net_gain) + abs(own_drop) + abs(other_gain),
            })

    conflicting_blocks = [b for b in block_effects if b["other_gain"] >= 0.33 or b["net_gain"] > 0.15]
    net_positive_blocks = [b for b in block_effects if b["net_gain"] > 0.0]
    beneficial_blocks = [b for b in block_effects if b["own_drop"] >= 0.33 and b["net_gain"] <= -0.15]
    max_other_gain = max((b["other_gain"] for b in block_effects), default=0.0)
    max_net_gain = max((b["net_gain"] for b in block_effects), default=0.0)

    # 3. Held-out Static Region Control (screen on hb4_scr, then evaluate FULL 300-img dev and FULL 300-img test!)
    sorted_blocks = sorted(block_effects, key=lambda b: b["sens"], reverse=True)

    def _run_greedy(cand_blocks: List[dict]) -> dict:
        lam_cur = torch.zeros((T, router.K_max), dtype=torch.float32, device=a_hard_reg.device)
        lam_cur[:, act_u] = alpha_star_dev
        dW1_cur, db1_cur, dW2_cur, db2_cur = _assemble_merge(lam_cur, lam_null=alpha_star_dev, res_scale=alpha_star_dev)
        best_scr = eval_cls_from_hb4(wrapper, heads, hb4_scr, lbl_scr, dW1_cur, db1_cur, dW2_cur, db2_cur)["mean"]
        n_changed = 0
        for _ in range(2):
            for b in cand_blocks:
                bt, bu = b["t"], b["u"]
                cur_w = float(lam_cur[bt, bu].item())
                au = a_hard_reg[bt, :, bu].view(L, 3072)
                b_dW1 = au.unsqueeze(-1) * act_dW1[bt]
                b_db1 = au * act_db1[bt]
                b_dW2 = au.unsqueeze(1) * act_dW2[bt]
                best_w = cur_w
                for w_cand in (0.0, 0.25, 0.50, 0.75, 1.0):
                    dw = w_cand - cur_w
                    if abs(dw) < 1e-6:
                        continue
                    sc = eval_cls_from_hb4(
                        wrapper, heads, hb4_scr, lbl_scr,
                        dW1_cur + dw * b_dW1, db1_cur + dw * b_db1, dW2_cur + dw * b_dW2, db2_cur,
                    )["mean"]
                    if sc > best_scr + 1e-4:
                        best_scr = sc
                        best_w = w_cand
                if abs(best_w - cur_w) > 1e-6:
                    dw_best = best_w - cur_w
                    dW1_cur = dW1_cur + dw_best * b_dW1
                    db1_cur = db1_cur + dw_best * b_db1
                    dW2_cur = dW2_cur + dw_best * b_dW2
                    lam_cur[bt, bu] = best_w
                    n_changed += 1
        dev_res = eval_cls_from_hb4(wrapper, heads, cls_probe["hb4_dev"], cls_probe["lbl_dev"], dW1_cur, db1_cur, dW2_cur, db2_cur)
        test_res = eval_cls_from_hb4(wrapper, heads, cls_probe["hb4_test"], cls_probe["lbl_test"], dW1_cur, db1_cur, dW2_cur, db2_cur)
        return {
            "n_blocks_tuned": len(cand_blocks),
            "n_updates_accepted": n_changed,
            "dev": dev_res,
            "test": test_res,
            "dev_gain_over_best_ta": dev_res["mean"] - base_dev_acc["mean"],
            "test_gain_over_best_ta": test_res["mean"] - base_test_acc["mean"],
        }

    top16_res = _run_greedy(sorted_blocks[: min(16, len(sorted_blocks))])
    top32_res = _run_greedy(sorted_blocks[: min(32, len(sorted_blocks))])

    return {
        "n_nonempty_tu_blocks": len(block_effects),
        "single_task_loro_selectivity": {
            "n_impactful_regions_drop_ge1pp": n_impactful,
            "mean_task_purity": (sum(impactful_purities) / len(impactful_purities)) if impactful_purities else 0.0,
        },
        "conflict_localization_alpha05": {
            "n_conflicting_blocks": len(conflicting_blocks),
            "n_net_positive_blocks": len(net_positive_blocks),
            "n_beneficial_blocks": len(beneficial_blocks),
            "max_other_gain_pp": max_other_gain,
            "max_net_gain_pp": max_net_gain,
            "top5_conflicting": sorted(conflicting_blocks, key=lambda b: b["net_gain"], reverse=True)[:5],
        },
        "static_control_matched16": top16_res,
        "static_control_top32": top32_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "/root/autodl-tmp/mhron_v50/results/lor_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results_diag_unshackled/lor_16d_unshackled_64x32_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/euc_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/nogeom_cc_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/rand_part_checkpoint.pt",
        ],
    )
    parser.add_argument("--out", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_org_and_conflict_diag.json")
    parser.add_argument("--n_per_split", type=int, default=300)
    args = parser.parse_args()

    t_start = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_phase0_bundle(device=device)
    deltas = load_full_expert_deltas(bundle, device=device)

    L = len(TARGET_BLOCKS)
    val_idx = bundle["val_all_idx"]
    H0_mid, H0_last = bundle["H0_mid"], bundle["H0_last"]
    h_val = [H0_mid[l][val_idx].float().to(device) for l in range(L - 1)] + [H0_last[val_idx].float().to(device)]

    print("Building exact rank-2 native functional Gram matrices on 9,600 sampled neurons...", flush=True)
    layer_samples = build_native_layer_samples(bundle, h_val)

    # Load cached zero-shot classification heads + disjoint dev/test probe
    heads = {}
    for task in TASKS_3:
        hp = f"/root/autodl-tmp/mhron_v40/cache/heads/head_{task}Val.pt"
        heads[task] = torch.load(hp, map_location=device, weights_only=False)
        heads[task].eval()
    cls_probe = build_dev_test_hb4(bundle["wrapper"], heads, bundle["val_preprocess"], device, n_per_split=args.n_per_split)

    wrapper = bundle["wrapper"]
    head_list = cls_probe["heads"]
    zeroshot_dev = eval_cls_from_hb4(wrapper, head_list, cls_probe["hb4_dev"], cls_probe["lbl_dev"])
    zeroshot_test = eval_cls_from_hb4(wrapper, head_list, cls_probe["hb4_test"], cls_probe["lbl_test"])
    experts_test = {
        TASKS_3[t]: eval_cls_from_hb4(
            wrapper, [head_list[t]], [cls_probe["hb4_test"][t]], [cls_probe["lbl_test"][t]],
            deltas["exp_dW1"][t], deltas["exp_db1"][t], deltas["exp_dW2"][t], deltas["exp_db2"][t],
            task_indices=[t],
        )["per_task"][TASKS_3[t]]
        for t in range(len(TASKS_3))
    }

    ta_sweep = {}
    best_alpha, best_ta_dev = 0.5, None
    for a in (1.0 / 3.0, 0.4, 0.5, 0.6, 0.7, 1.0):
        dw1 = a * deltas["exp_dW1"].sum(dim=0)
        db1 = a * deltas["exp_db1"].sum(dim=0)
        dw2 = a * deltas["exp_dW2"].sum(dim=0)
        db2 = a * deltas["exp_db2"].sum(dim=0)
        r_d = eval_cls_from_hb4(wrapper, head_list, cls_probe["hb4_dev"], cls_probe["lbl_dev"], dw1, db1, dw2, db2)
        r_t = eval_cls_from_hb4(wrapper, head_list, cls_probe["hb4_test"], cls_probe["lbl_test"], dw1, db1, dw2, db2)
        ta_sweep[f"{a:.3f}"] = {"dev": r_d, "test": r_t}
        if best_ta_dev is None or r_d["mean"] > best_ta_dev["mean"]:
            best_ta_dev = r_d
            best_alpha = a
    ta_best_test = ta_sweep[f"{best_alpha:.3f}"]["test"]
    ta05_dev = ta_sweep["0.500"]["dev"]

    print(
        f"Baselines | ZS test={zeroshot_test['mean']:.2f}% | Experts test={experts_test} "
        f"| Best Uniform TA (alpha={best_alpha:.3f}) dev={best_ta_dev['mean']:.2f}% test={ta_best_test['mean']:.2f}%",
        flush=True,
    )

    models_out = {}
    for cp in args.ckpts:
        t_m = time.time()
        model = load_ckpt_and_route(cp, bundle, device)
        tag = model["tag"]
        print(f"Running Parts A-D on [{tag}]...", flush=True)
        t_abc = time.time()
        abc = run_parts_abc_for_model(model, layer_samples, device)
        print(f"  [Part A-C done in {time.time()-t_abc:.1f}s]", flush=True)
        t_pd = time.time()
        partD = run_partD_classification_conflict(
            model, bundle, deltas, cls_probe, best_alpha, best_ta_dev, ta_best_test, ta05_dev
        )
        print(f"  [Part D done in {time.time()-t_pd:.1f}s]", flush=True)
        models_out[tag] = {
            **abc,
            "partD_classification_conflict": partD,
        }
        print(
            f"  Done [{tag}] in {time.time()-t_m:.1f}s | z_kNN_xt={abc['partA_neighborhood_consistency']['B5_B11']['z_geom']['knn10_xtask_abs_cos']:.4f} "
            f"| AUROC_z={abc['partB_discrimination']['B5_B11']['auroc_z_geom']} "
            f"| test_16={partD['static_control_matched16']['test']['mean']:.2f}% "
            f"test_32={partD['static_control_top32']['test']['mean']:.2f}%",
            flush=True,
        )

    out_json = {
        "n_per_split_per_task": int(cls_probe["hb4_dev"][0].shape[1]),
        "baselines": {
            "zeroshot_dev": zeroshot_dev,
            "zeroshot_test": zeroshot_test,
            "experts_test_own": experts_test,
            "uniform_ta_sweep": ta_sweep,
            "best_uniform_alpha_dev": best_alpha,
            "best_uniform_ta_dev": best_ta_dev,
            "best_uniform_ta_test": ta_best_test,
        },
        "models": models_out,
        "elapsed_sec": time.time() - t_start,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"SAVED ORG & CONFLICT DIAGNOSTIC -> {args.out} ({time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
