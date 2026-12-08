import math
from typing import Dict, List, Sequence, Tuple
import torch
import torch.nn.functional as F

from lorentz_ops_v3 import euc_shadow_cone_exact, lorentz_shadow_cone_exact, wendland_c2_from_dist_sq
from mhron32_net import MHRON32Net, _compute_pr


def _spearman_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    x64 = x.detach().reshape(-1).to(torch.float64)
    y64 = y.detach().reshape(-1).to(torch.float64)
    if x64.numel() < 2 or x64.std() == 0 or y64.std() == 0:
        return 0.0
    rx = torch.argsort(torch.argsort(x64)).to(torch.float64)
    ry = torch.argsort(torch.argsort(y64)).to(torch.float64)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = torch.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if float(denom.item()) < 1e-12:
        return 0.0
    return float(((rx * ry).sum() / denom).item())


def disable_tf32() -> Dict[str, bool]:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return {
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        }
    return {"matmul_allow_tf32": False, "cudnn_allow_tf32": False}


def atomic_save_json(obj: dict, path: str) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    import os
    os.replace(tmp_path, path)


import json  # noqa: E402


@torch.no_grad()
def evaluate_multi_deltas_shared(
    wrapper,
    head,
    loader,
    device: torch.device,
    delta_dict: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    chunk_size: int = 48,
) -> Dict[str, Dict[str, float]]:
    """Strict FP32 (TF32=False, use_bf16=False) batch-shared evaluation over delta pairs."""
    disable_tf32()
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
            hb4 = wrapper.extract_b4(imgs, use_bf16=False)
            n_b = int(labels.numel())
            for k, (d1, d2) in gpu_pairs.items():
                feats = wrapper.forward_from_b5(hb4, d1, d2, use_bf16=False)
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


@torch.no_grad()
def compute_dag_and_hasse(x: torch.Tensor, r_sub: torch.Tensor, geometry: str, r0_val: float) -> dict:
    """Exact shadow cone DAG + exact Transitive Reduction (Hasse skeleton) on identical sample."""
    n = int(x.shape[0])
    x64 = x.double()
    cone_fn = lorentz_shadow_cone_exact if geometry == "lorentz" else euc_shadow_cone_exact
    E = cone_fn(x64.unsqueeze(1), x64.unsqueeze(0), r0=r0_val, eps_u=0.0)
    Adj = E > 0
    Adj.fill_diagonal_(False)

    Adj_f = Adj.float()
    two_hop = (Adj_f @ Adj_f) > 0
    Hasse = Adj & (~two_hop)

    depth = torch.zeros(n, dtype=torch.long, device=x.device)
    zeros_mat = torch.zeros((n, n), dtype=torch.long, device=x.device)
    converged = False
    for _ in range(n):
        cand = torch.where(Hasse, depth.unsqueeze(1) + 1, zeros_mat).max(dim=0).values
        nd = torch.maximum(depth, cand)
        if torch.equal(nd, depth):
            converged = True
            break
        depth = nd

    in_deg = Adj.sum(dim=0)
    out_deg = Adj.sum(dim=1)
    h_in = Hasse.sum(dim=0)
    h_out = Hasse.sum(dim=1)
    rows, cols = torch.where(Adj)
    frac_outward = float((r_sub[cols] > r_sub[rows]).float().mean().item()) if rows.numel() > 0 else 0.0
    non_iso = (in_deg + out_deg) > 0
    return {
        "Adj": Adj.cpu(),
        "Hasse": Hasse.cpu(),
        "depth": depth.cpu(),
        "n_dag": n,
        "n_edges": int(Adj.sum().item()),
        "n_hasse": int(Hasse.sum().item()),
        "edge_density": float(Adj.float().sum().item() / max(n * (n - 1), 1)),
        "max_depth": int(depth.max().item()) if n > 0 else 0,
        "cyclic": not converged,
        "frac_edges_outward": frac_outward,
        "frac_non_isolated": float(non_iso.float().mean().item()),
        "n_roots_active": int(((in_deg == 0) & (out_deg > 0)).sum().item()),
        "n_leaves_active": int(((out_deg == 0) & (in_deg > 0)).sum().item()),
        "hasse_roots_active": int(((h_in == 0) & (h_out > 0)).sum().item()),
        "hasse_leaves_active": int(((h_out == 0) & (h_in > 0)).sum().item()),
    }


@torch.no_grad()
def support_redundancy_stats(net: MHRON32Net, pR: torch.Tensor, seed: int = 101) -> dict:
    Q = net.quad_z.shape[0]
    pR_flat = pR.view(net.N * net.M_ch, net.d)
    rhoR_flat = net._port_aux["rhoR"].view(net.N * net.M_ch, 1)
    gR_flat = net._port_aux["gR"].view(net.N * net.M_ch, 1)

    total = pR_flat.shape[0]
    n_sub = min(2048, total)
    idx = torch.randperm(total, generator=torch.Generator(device="cpu").manual_seed(seed))[:n_sub].to(pR.device)
    ps = pR_flat[idx].unsqueeze(1)
    rhos = rhoR_flat[idx]
    gs = gR_flat[idx]
    z_exp = net.quad_z.view(1, Q, net.d)
    qw = net.quad_w.view(1, Q)
    tau_cone = F.softplus(net.raw_tau_cone).clamp(0.06, 1.0)

    L = wendland_c2_from_dist_sq(net._dist_sq(ps, z_exp), rhos)
    mL = (L * qw).sum(dim=-1, keepdim=True).clamp_min(net.mu_min)
    Lhat = L / mL

    H = net._cone_soft(ps, z_exp, tau_cone)
    mH = (H * qw).sum(dim=-1, keepdim=True).clamp_min(net.mu_min)
    Hhat = H / mH
    phi = (1.0 - gs) * Lhat + gs * Hhat

    sqrt_qw = torch.sqrt(qw)
    out = {}
    tri_r, tri_c = torch.triu_indices(n_sub, n_sub, offset=1, device=pR.device)
    for name, mat in (("phi_R", phi), ("Lhat_R", Lhat), ("Hhat_R", Hhat)):
        w_mat = mat * sqrt_qw
        G = (w_mat.t() @ w_mat).double()
        lam = torch.linalg.eigvalsh(G).clamp_min(0.0)
        s1 = float(lam.sum().item())
        s2 = float((lam * lam).sum().item())
        erank_pr = (s1 * s1) / max(s2, 1e-24)
        p_lam = lam / max(s1, 1e-24)
        ent = -float((p_lam * torch.log(p_lam.clamp_min(1e-24))).sum().item())
        erank_ent = math.exp(ent)

        w_norm = F.normalize(w_mat, p=2, dim=-1, eps=1e-12)
        cos_mat = w_norm @ w_norm.t()
        pairs = cos_mat[tri_r, tri_c]
        out[name] = {
            "erank_PR": erank_pr,
            "erank_entropy": erank_ent,
            "pair_cos_mean": float(pairs.mean().item()),
            "pair_cos_p50": float(pairs.median().item()),
            "pair_cos_p95": float(torch.quantile(pairs, 0.95).item()),
            "pair_frac_gt_08": float((pairs > 0.8).float().mean().item()),
        }
    return out


@torch.no_grad()
def radial_tercile_breakdown(net: MHRON32Net, pR_ctx: torch.Tensor, geo_ctx: dict, active_tasks: Sequence[str]) -> dict:
    L, M, C = net.L, net.M, net.M_ch
    Q = net.quad_z.shape[0]
    T = len(active_tasks)
    rR = net._radius(pR_ctx).view(L, M, C)
    pR_b = pR_ctx.view(L, M, C, net.d)
    z_exp = net.quad_z.view(1, 1, Q, net.d)
    qw = net.quad_w.view(1, 1, Q)
    tau_cone = F.softplus(net.raw_tau_cone).clamp(0.06, 1.0)
    rhoR_b = net._port_aux["rhoR"].view(L, M, C, 1)
    gR_b = net._port_aux["gR"].view(L, M, C, 1)

    pr_l_list, ccov_l, hit_l, chier_l, rins_l, mL_l, mH_l = [], [], [], [], [], [], []
    for l_idx in range(L):
        pr_l = pR_b[l_idx].unsqueeze(2)
        L_l = wendland_c2_from_dist_sq(net._dist_sq(pr_l, z_exp), rhoR_b[l_idx])
        mL_raw = (L_l * qw).sum(dim=-1)
        pr_l_list.append(_compute_pr(L_l, qw))

        inside_l = net._cone_margin(pr_l, z_exp) > 0.0
        ccov_l.append(inside_l.float().mean(dim=-1))
        hit_l.append(inside_l.any(dim=-1))

        H_l = net._cone_soft(pr_l, z_exp, tau_cone)
        mH_raw = (H_l * qw).sum(dim=-1)
        mH_cal = mH_raw / mH_raw.clamp_min(net.mu_min)
        chier_l.append(gR_b[l_idx].squeeze(-1) * mH_cal)
        in_mass = (H_l * inside_l.float() * qw).sum(dim=-1)
        rins_l.append(in_mass / (mH_raw + 1e-12))
        mL_l.append(mL_raw)
        mH_l.append(mH_raw)

    r_flat = rR.reshape(-1)
    rho_flat = rhoR_b.reshape(-1)
    g_flat = gR_b.reshape(-1)
    pr_flat = torch.stack(pr_l_list, dim=0).reshape(-1)
    ccov_flat = torch.stack(ccov_l, dim=0).reshape(-1)
    hit_flat = torch.stack(hit_l, dim=0).reshape(-1).float()
    chier_flat = torch.stack(chier_l, dim=0).reshape(-1)
    rins_flat = torch.stack(rins_l, dim=0).reshape(-1)
    mL_flat = torch.stack(mL_l, dim=0).reshape(-1)
    mH_flat = torch.stack(mH_l, dim=0).reshape(-1)

    A = torch.stack([net.compute_task_field(tid) for tid in range(T)], dim=0)  # [T, Q, C]
    u_abs = torch.einsum("lmcq,q,tqc->tlmc", geo_ctx["phi_R"], net.quad_w, A.abs())
    u_tot = u_abs.sum(dim=0).reshape(-1)
    u_sum_total = float(u_tot.sum().item()) + 1e-12
    p_port = u_abs / (u_abs.sum(dim=0, keepdim=True) + 1e-12)
    H_port_flat = (-(p_port * torch.log(p_port + 1e-12)).sum(dim=0) / math.log(float(max(T, 2)))).reshape(-1)
    active_mask = u_tot > 1e-8

    qs = torch.quantile(r_flat, torch.tensor([1.0 / 3.0, 2.0 / 3.0], device=r_flat.device))
    q33, q67 = float(qs[0].item()), float(qs[1].item())
    masks = {
        "inner": r_flat <= qs[0],
        "mid": (r_flat > qs[0]) & (r_flat <= qs[1]),
        "outer": r_flat > qs[1],
    }

    terciles = {}
    for name, mk in masks.items():
        n_m = int(mk.sum().item())
        mk_act = mk & active_mask
        terciles[name] = {
            "n_ports": n_m,
            "r_mean": float(r_flat[mk].mean().item()) if n_m > 0 else 0.0,
            "rho_mean": float(rho_flat[mk].mean().item()) if n_m > 0 else 0.0,
            "g_mean": float(g_flat[mk].mean().item()) if n_m > 0 else 0.0,
            "local_PR_p50": float(pr_flat[mk].median().item()) if n_m > 0 else 0.0,
            "exact_cone_cov_mean": float(ccov_flat[mk].mean().item()) if n_m > 0 else 0.0,
            "frac_hit_ge1": float(hit_flat[mk].mean().item()) if n_m > 0 else 0.0,
            "R_inside_p50": float(rins_flat[mk].median().item()) if n_m > 0 else 0.0,
            "C_hier_mean": float(chier_flat[mk].mean().item()) if n_m > 0 else 0.0,
            "port_call_mean": float(u_tot[mk].mean().item()) if n_m > 0 else 0.0,
            "port_call_share": float(u_tot[mk].sum().item()) / u_sum_total if n_m > 0 else 0.0,
            "active_frac": float(mk_act.float().sum().item() / max(n_m, 1)),
            "Hport_active_mean": float(H_port_flat[mk_act].mean().item()) if mk_act.any() else 0.0,
        }

    return {
        "q33_r": q33,
        "q67_r": q67,
        "spearman_r_PR": _spearman_torch(r_flat, pr_flat),
        "spearman_r_port_call": _spearman_torch(r_flat, u_tot),
        "spearman_Hport_rR_active": _spearman_torch(H_port_flat[active_mask], r_flat[active_mask]) if active_mask.any() else 0.0,
        "Hport_active_mean": float(H_port_flat[active_mask].mean().item()) if active_mask.any() else 0.0,
        "terciles": terciles,
    }
