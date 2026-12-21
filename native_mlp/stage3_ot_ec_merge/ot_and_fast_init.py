"""Stage 2: Homologous pre-reduction + mass-conserving semi-relaxed OT + fast
zero-iteration closed-form RW initialization + incremental 12-layer post-LN surrogate.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common.model_io import get_vision_encoder_layers
from ..stage2_functional.core import quick_gelu


def check_partition_invariants(
    assign: np.ndarray,
    n_teachers: int,
    k_slots: int,
    mu: np.ndarray,
    P_rows_sum: np.ndarray | None = None,
) -> dict[str, Any]:
    if assign.shape != (n_teachers,):
        raise AssertionError(f"assign shape {assign.shape} != ({n_teachers},)")
    if int(assign.min()) < 0 or int(assign.max()) >= k_slots:
        raise AssertionError(f"assign out of bounds [0, {k_slots})")
    counts = np.bincount(assign, minlength=k_slots)
    if (counts == 0).any():
        raise AssertionError(f"Found {int((counts == 0).sum())} empty student slots!")
    if P_rows_sum is not None:
        err = float(np.max(np.abs(P_rows_sum - mu)))
        if err > 1e-12:
            raise AssertionError(f"OT teacher mass conservation violated: max_err={err}")
    return {
        "n_teachers": int(n_teachers),
        "k_slots": int(k_slots),
        "min_group_size": int(counts.min()),
        "max_group_size": int(counts.max()),
        "mean_group_size": round(float(counts.mean()), 4),
    }


def _safe_unit_directions(layer_pack: dict[str, Any]) -> np.ndarray:
    """Return unit 64D spherical directions; fallback to deterministic hashed (r,w) only if exact-zero atom."""
    z = layer_pack["z"].detach().float().numpy().copy()
    has_c = layer_pack["has_coord"]
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    ok = has_c & np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-6)
    z[ok] = z[ok] / norms[ok]
    if not ok.all():
        # Deterministic zero-parameter fallback strictly for exact-zero B01 atoms
        rn = F.normalize(layer_pack["r"].float(), dim=-1).numpy()
        wn = F.normalize(layer_pack["w"].float(), dim=-1).numpy()
        rng = np.random.default_rng(1337 + int(layer_pack["layer_idx"]))
        proj = rng.normal(size=(rn.shape[1] * 2, 64)) / math.sqrt(64.0)
        fb = np.concatenate([rn[~ok], wn[~ok]], axis=1) @ proj
        fn = np.linalg.norm(fb, axis=1, keepdims=True)
        z[~ok] = np.where(fn > 1e-8, fb / np.maximum(fn, 1e-8), np.eye(1, 64, 0))
    return z.astype(np.float64)


def homologous_pre_reduction(
    layer_pack: dict[str, Any],
    mode: str = "sphere",
    target_m: int = 3072,
) -> list[list[int]]:
    """Greedily pair cross-private homologous twins until total cluster count == min(N_l, target_m)."""
    n_l = len(layer_pack["kind"])
    kind = layer_pack["kind"]
    if n_l <= target_m:
        return [[i] for i in range(n_l)]
    need_merges = n_l - target_m

    if mode == "sphere":
        z = _safe_unit_directions(layer_pack)
        sim = z @ z.T
    elif mode == "param_ref":
        rn = F.normalize(layer_pack["r"].float(), dim=-1).numpy().astype(np.float64)
        wn = F.normalize(layer_pack["w"].float(), dim=-1).numpy().astype(np.float64)
        sim = 0.5 * (rn @ rn.T + wn @ wn.T)
    else:
        raise ValueError(f"Unknown pre-reduction mode: {mode}")

    ci = np.flatnonzero(kind == 1)
    mi = np.flatnonzero(kind == 2)
    paired = np.zeros(n_l, dtype=bool)
    clusters: list[list[int]] = []

    if len(ci) > 0 and len(mi) > 0:
        sub = sim[np.ix_(ci, mi)].ravel()
        order = np.argsort(-sub, kind="mergesort")
        nm = len(mi)
        for idx in order:
            ri = int(idx // nm)
            cj = int(idx % nm)
            a = int(ci[ri])
            b = int(mi[cj])
            if paired[a] or paired[b]:
                continue
            paired[a] = True
            paired[b] = True
            clusters.append([a, b])
            if len(clusters) >= need_merges:
                break

    # If still above target_m (rare case), merge highest-similarity remaining pairs
    rem = [i for i in range(n_l) if not paired[i]]
    extra_needed = need_merges - len(clusters)
    if extra_needed > 0:
        ra = np.asarray(rem, dtype=np.int64)
        rs = sim[np.ix_(ra, ra)]
        iu, ju = np.triu_indices(len(ra), 1)
        vals = rs[iu, ju]
        cap = min(len(vals), max(50000, 100 * extra_needed))
        part = np.argpartition(-vals, cap - 1)[:cap]
        order = part[np.argsort(-vals[part], kind="mergesort")]
        for idx in order:
            a, b = int(ra[iu[idx]]), int(ra[ju[idx]])
            if paired[a] or paired[b]:
                continue
            paired[a] = True
            paired[b] = True
            clusters.append([a, b])
            extra_needed -= 1
            if extra_needed == 0:
                break

    for i in range(n_l):
        if not paired[i]:
            clusters.append([i])
    assert len(clusters) == target_m, f"Expected {target_m}, got {len(clusters)}"
    flat = [u for g in clusters for u in g]
    assert len(flat) == n_l and len(set(flat)) == n_l
    return clusters


def semi_relaxed_ot_partition(
    layer_pack: dict[str, Any],
    pre_clusters: list[list[int]],
    alpha: float = 0.5,
    k_slots: int = 2560,
    transport_metric: str = "sphere",
) -> dict[str, Any]:
    """Mass-conserving semi-relaxed OT (P_l 1 = mu_l(alpha), non-uniform student marginals).

    Compresses pre_clusters (M_l <= 3072) -> k_slots = 2560 by iteratively merging the
    minimum weighted-spherical-transport pair:
        Delta W(r, s) = [mu_r * mu_s / (mu_r + mu_s)] * d(z_r, z_s)
    where d(z_r, z_s) = 1 - z_r^T z_s (spherical functional metric).
    """
    n_l = len(layer_pack["kind"])
    m_c = np.maximum(layer_pack["m_cars"].astype(np.float64), 0.0)
    m_m = np.maximum(layer_pack["m_mnist"].astype(np.float64), 0.0)
    mu_raw = alpha * m_c + (1.0 - alpha) * m_m
    mu_raw = np.maximum(mu_raw, 1e-9)
    mu = mu_raw / mu_raw.sum()

    if transport_metric == "sphere":
        z_all = _safe_unit_directions(layer_pack)
    else:
        rn = F.normalize(layer_pack["r"].float(), dim=-1).numpy().astype(np.float64)
        wn = F.normalize(layer_pack["w"].float(), dim=-1).numpy().astype(np.float64)
        z_all = np.concatenate([rn, wn], axis=1) / math.sqrt(2.0)

    m0 = len(pre_clusters)
    if m0 < k_slots:
        raise ValueError(f"pre_clusters {m0} < k_slots {k_slots}")

    # Build initial cluster masses & weighted spherical barycenters
    alive = [True] * m0
    members: list[list[int]] = [list(g) for g in pre_clusters]
    c_mass = np.array([float(mu[g].sum()) for g in members], dtype=np.float64)
    c_vec = np.zeros((m0, z_all.shape[1]), dtype=np.float64)
    for r, g in enumerate(members):
        v = (mu[g, None] * z_all[g]).sum(axis=0)
        nv = np.linalg.norm(v)
        c_vec[r] = v / nv if nv > 1e-12 else z_all[g[0]]

    # Fast exact vectorized greedy Ward-like semi-relaxed OT merge on GPU/CPU
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vt = torch.tensor(c_vec, dtype=torch.float32, device=dev)
    mt = torch.tensor(c_mass, dtype=torch.float32, device=dev)
    cos_m = (vt @ vt.T).clamp(-1.0, 1.0)
    dist_m = (1.0 - cos_m).clamp_min(0.0)
    msum = mt[:, None] + mt[None, :]
    mprod = mt[:, None] * mt[None, :]
    cost_m = (mprod / msum.clamp_min(1e-30)) * dist_m
    cost_m.fill_diagonal_(float("inf"))

    n_merges = m0 - k_slots
    total_ot_cost = 0.0
    alive_t = torch.ones(m0, dtype=torch.bool, device=dev)

    for _ in range(n_merges):
        flat_idx = int(torch.argmin(cost_m).item())
        a = flat_idx // m0
        b = flat_idx % m0
        if a > b:
            a, b = b, a
        step_c = float(cost_m[a, b].item())
        total_ot_cost += step_c
        # Merge b into a
        ma, mb = float(mt[a].item()), float(mt[b].item())
        v_new = ma * vt[a] + mb * vt[b]
        nv = float(v_new.norm().item())
        vt[a] = v_new / nv if nv > 1e-12 else vt[a]
        mt[a] = ma + mb
        members[a].extend(members[b])
        members[b] = []
        alive[b] = False
        alive_t[b] = False

        # Recompute row/col a against all alive clusters
        dots = (vt @ vt[a]).clamp(-1.0, 1.0)
        d_row = (1.0 - dots).clamp_min(0.0)
        c_row = (mt * mt[a] / (mt + mt[a]).clamp_min(1e-30)) * d_row
        c_row = torch.where(alive_t, c_row, torch.full_like(c_row, float("inf")))
        c_row[a] = float("inf")
        cost_m[a, :] = c_row
        cost_m[:, a] = c_row
        cost_m[b, :] = float("inf")
        cost_m[:, b] = float("inf")

    assign = np.full(n_l, -1, dtype=np.int64)
    student_mass = np.zeros(k_slots, dtype=np.float64)
    slot_i = 0
    for r in range(m0):
        if alive[r]:
            for u in members[r]:
                assign[u] = slot_i
            student_mass[slot_i] = float(mu[members[r]].sum())
            slot_i += 1
    assert slot_i == k_slots
    # Exact teacher-mass-conserving hard transport plan P: row i has single nonzero entry mu[i] at col assign[i]
    p_row_sum = mu.copy()  # exact by construction
    inv_info = check_partition_invariants(assign, n_l, k_slots, mu, p_row_sum)
    inv_info["total_ot_cost"] = round(total_ot_cost, 6)
    inv_info["student_mass_min_med_max"] = [
        round(float(student_mass.min()), 6),
        round(float(np.median(student_mass)), 6),
        round(float(student_mass.max()), 6),
    ]
    return {
        "assign": assign,
        "mu": mu,
        "student_mass": student_mass,
        "info": inv_info,
    }


@torch.no_grad()
def fast_init_layer_slots(
    layer_pack: dict[str, Any],
    probe_layer: dict[str, Any],
    probe_env: np.ndarray,
    assign: np.ndarray,
    k_slots: int,
    device: torch.device,
    *,
    slot_subset: list[int] | None = None,
    prev_params: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Zero-iteration closed-form initialization of student RW parameters (r, b1, w, shared b2).

    For each slot j in slot_subset (or all 0..k_slots-1):
      - Pick dominant member i* = argmax_{i in G_j} (m_C[i] + m_M[i]).
      - Average (r_i, b_i) over homologous members with cos(r_i, r_{i*}) > 0.85,
        rescaling r_j to mean norm of averaged members to preserve gating sharpness.
      - If singleton shared atom, copy w_{i*} directly; otherwise solve 1-step
        balanced least-squares w_j against masked teacher sum T_{e,j}(h).
    Shared task-free output bias: c_l^S = 0.5 * (c_{l,C} + c_{l,M}).
    """
    r_t = layer_pack["r"].to(device=device, dtype=torch.float32)
    b_t = layer_pack["b"].to(device=device, dtype=torch.float32)
    w_t = layer_pack["w"].to(device=device, dtype=torch.float32)
    mask_t = torch.as_tensor(layer_pack["membership"], dtype=torch.bool, device=device)
    m_comb = layer_pack["m_cars"] + layer_pack["m_mnist"]

    h_p = probe_layer["h"].to(device=device, dtype=torch.float32)  # [S, T, D]
    s_n, t_n, d = h_p.shape
    nt = s_n * t_n
    h_f = h_p.reshape(nt, d)
    env_t = torch.as_tensor(probe_env, dtype=torch.long, device=device)
    # Balanced sample weights across both experts
    c0 = max(int((env_t == 0).sum().item()), 1)
    c1 = max(int((env_t == 1).sum().item()), 1)
    sw_row = torch.where(env_t == 0, torch.full_like(env_t, 0.5 / c0, dtype=torch.float32), torch.full_like(env_t, 0.5 / c1, dtype=torch.float32))
    sw = sw_row.repeat_interleave(t_n)  # [nt]

    if prev_params is not None and slot_subset is not None:
        r_out = prev_params["r"].clone()
        b_out = prev_params["b1"].clone()
        w_out = prev_params["w"].clone()
        c_out = prev_params["b2"].clone()
        targets = sorted(set(int(x) for x in slot_subset))
    else:
        r_out = torch.empty((k_slots, d), dtype=torch.float32, device="cpu")
        b_out = torch.empty((k_slots,), dtype=torch.float32, device="cpu")
        w_out = torch.empty((k_slots, d), dtype=torch.float32, device="cpu")
        c_out = 0.5 * (layer_pack["c_matrix"][0].float() + layer_pack["c_matrix"][1].float()).cpu()
        targets = list(range(k_slots))

    # Build adjacency lists only for targeted slots
    target_set = set(targets)
    groups: dict[int, list[int]] = {j: [] for j in targets}
    for i, s_id in enumerate(assign):
        si = int(s_id)
        if si in target_set:
            groups[si].append(i)

    rn_cpu = F.normalize(layer_pack["r"].float(), dim=-1).numpy()
    r_np = layer_pack["r"].float().numpy()
    b_np = layer_pack["b"].float().numpy()
    w_np = layer_pack["w"].float().numpy()
    mem_np = layer_pack["membership"]

    # Partition into fast-path exact singletons vs batched LS solve
    ls_slots: list[int] = []
    ls_groups: list[list[int]] = []
    ls_r_init: list[np.ndarray] = []
    ls_b_init: list[float] = []

    for j in targets:
        g = groups[j]
        if not g:
            raise RuntimeError(f"Empty group for slot {j}")
        if len(g) == 1:
            u = g[0]
            # Exact parameter copy for shared singleton; for private singleton, solve LS against masked target!
            if bool(mem_np[0, u] and mem_np[1, u]):
                r_out[j] = torch.from_numpy(r_np[u])
                b_out[j] = float(b_np[u])
                w_out[j] = torch.from_numpy(w_np[u])
                continue
        # Pick dominant representative by total functional mass
        dom = max(g, key=lambda idx: float(m_comb[idx]))
        # Average homologous read directions (cos(r_i, r_dom) > 0.85)
        hom = [i for i in g if float(rn_cpu[i] @ rn_cpu[dom]) > 0.85]
        w_hom = np.array([max(float(m_comb[i]), 1e-9) for i in hom], dtype=np.float64)
        w_hom /= w_hom.sum()
        r_avg = (w_hom[:, None] * r_np[hom]).sum(axis=0)
        mean_norm = float((w_hom * np.linalg.norm(r_np[hom], axis=1)).sum())
        rn_avg = float(np.linalg.norm(r_avg))
        if rn_avg > 1e-8:
            r_avg = r_avg * (mean_norm / rn_avg)
        else:
            r_avg = r_np[dom]
        b_avg = float((w_hom * b_np[hom]).sum())
        ls_slots.append(j)
        ls_groups.append(g)
        ls_r_init.append(r_avg.astype(np.float32))
        ls_b_init.append(b_avg)

    # Vectorized chunked 1-step least-squares solve for all non-shared-singleton slots
    if ls_slots:
        # Compute student activations [n_ls, nt] in chunks and masked teacher targets [n_ls, nt, D]
        r_init_all = torch.from_numpy(np.stack(ls_r_init, axis=0)).to(device)
        b_init_all = torch.tensor(ls_b_init, dtype=torch.float32, device=device)
        chunk = 64
        for c0 in range(0, len(ls_slots), chunk):
            c1 = min(c0 + chunk, len(ls_slots))
            sub_g = ls_groups[c0:c1]
            mc = len(sub_g)
            # Gather all unique teacher indices in this chunk to minimize matmuls
            uniq_t = sorted({u for g in sub_g for u in g})
            u2l = {u: idx for idx, u in enumerate(uniq_t)}
            ut_t = torch.tensor(uniq_t, dtype=torch.long, device=dev_or(device))
            g_u = quick_gelu(F.linear(h_f, r_t[ut_t], b_t[ut_t]))  # [nt, U]
            m_u = mask_t[env_t][:, ut_t].float().repeat_interleave(t_n, dim=0)  # [nt, U]
            g_u = g_u * m_u

            # Student gates for chunk
            g_s = quick_gelu(F.linear(h_f, r_init_all[c0:c1], b_init_all[c0:c1])).T  # [mc, nt]
            wg_s = g_s * sw[None, :]  # [mc, nt]
            denom = (wg_s * g_s).sum(dim=1).clamp_min(1e-12)  # [mc]

            # Exact inner product sum_t sw_t * g_s[j,t] * (sum_{u in G_j} g_u[t,u] * w_u)
            #   = sum_{u in G_j} (sum_t sw_t * g_s[j,t] * g_u[t,u]) * w_u
            # Avoids ever materializing [mc, nt, 768]! HUGE speedup + tiny VRAM!
            g_coeff = wg_s @ g_u  # [mc, U]
            w_sub = torch.zeros((mc, d), dtype=torch.float32, device=device)
            w_u_mat = w_t[ut_t]  # [U, D]
            for mi, g in enumerate(sub_g):
                locs = torch.tensor([u2l[u] for u in g], dtype=torch.long, device=device)
                w_sub[mi] = g_coeff[mi, locs] @ w_u_mat[locs]
            w_sub = w_sub / denom[:, None]

            idx_cpu = torch.tensor(ls_slots[c0:c1], dtype=torch.long)
            r_out[idx_cpu] = r_init_all[c0:c1].cpu()
            b_out[idx_cpu] = b_init_all[c0:c1].cpu()
            w_out[idx_cpu] = w_sub.cpu()

    return {"r": r_out, "b1": b_out, "w": w_out, "b2": c_out}


def dev_or(device: torch.device) -> torch.device:
    return device


def build_student_vision_from_params(
    base_vision,
    layer_params: list[dict[str, torch.Tensor]],
    device: torch.device,
):
    """Build standard routing-free CLIPVisionModel (intermediate_size=K_l, ONE shared fc2.bias per layer)."""
    student = copy.deepcopy(base_vision).to(device).float()
    for p in student.parameters():
        p.requires_grad_(False)
    s_layers = get_vision_encoder_layers(student)
    for ell, lp in enumerate(layer_params):
        k_l = int(lp["r"].shape[0])
        d_m = int(lp["r"].shape[1])
        fc1 = nn.Linear(d_m, k_l, bias=True, device=device, dtype=torch.float32)
        fc2 = nn.Linear(k_l, d_m, bias=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            fc1.weight.copy_(lp["r"].to(device=device, dtype=torch.float32))
            fc1.bias.copy_(lp["b1"].to(device=device, dtype=torch.float32))
            fc2.weight.copy_(lp["w"].T.contiguous().to(device=device, dtype=torch.float32))
            fc2.bias.copy_(lp["b2"].to(device=device, dtype=torch.float32))
        fc2.bias.requires_grad_(False)  # frozen shared task-free bias
        s_layers[ell].mlp.fc1 = fc1
        s_layers[ell].mlp.fc2 = fc2
    return student


def extract_student_rw_cpu(student) -> list[dict[str, torch.Tensor]]:
    s_layers = get_vision_encoder_layers(student)
    out = []
    for ell in range(len(s_layers)):
        mlp = s_layers[ell].mlp
        out.append({
            "r": mlp.fc1.weight.detach().cpu().clone(),
            "b1": mlp.fc1.bias.detach().cpu().clone(),
            "w": mlp.fc2.weight.detach().T.contiguous().cpu().clone(),
            "b2": mlp.fc2.bias.detach().cpu().clone(),
        })
    return out


class LayerwisePostLNSurrogate:
    """Fast 12-layer post-LN relative-error surrogate + archive-calibrated ridge correction.

    Strictly used ONLY to screen candidates before real q=10 evaluation.
    Surrogate predictions NEVER enter the real Pareto archive!
    """
    def __init__(self, layer_packs: list[dict[str, Any]], probe_pack: dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.n_layers = len(layer_packs)
        self.env = probe_pack["env"]
        self.m0 = torch.as_tensor(self.env == 0, device=device)
        self.m1 = torch.as_tensor(self.env == 1, device=device)
        self.t_h = []
        self.t_base_mlp = []
        self.t_bg_no_mlp = []
        self.t_ln_full = []
        self.t_lns = []
        self.t_energy = np.zeros((self.n_layers, 2), dtype=np.float64)

        with torch.no_grad():
            for ell in range(self.n_layers):
                pl = probe_pack["layers"][ell]
                lp = layer_packs[ell]
                h = pl["h"].to(device=device, dtype=torch.float32)
                full = pl["full"].to(device=device, dtype=torch.float32)
                lw = pl["ln_weight"].to(device=device, dtype=torch.float32)
                lb = pl["ln_bias"].to(device=device, dtype=torch.float32)
                leps = float(pl["ln_eps"])
                r_t = lp["r"].to(device)
                b_t = lp["b"].to(device)
                w_t = lp["w"].to(device)
                msk = torch.as_tensor(lp["membership"], dtype=torch.float32, device=device)
                env_t = torch.as_tensor(self.env, dtype=torch.long, device=device)
                c_t = lp["c_matrix"].to(device)[env_t]  # [S, D]

                mlp_t = torch.zeros_like(full)
                for j0 in range(0, r_t.shape[0], 512):
                    j1 = min(j0 + 512, r_t.shape[0])
                    g = quick_gelu(F.linear(h, r_t[j0:j1], b_t[j0:j1]))
                    g = g * msk[env_t, j0:j1][:, None, :]
                    mlp_t += F.linear(g, w_t[j0:j1].T)
                mlp_t = mlp_t + c_t[:, None, :]
                bg = full - mlp_t
                ln_full = F.layer_norm(full, (768,), lw, lb, leps)
                d_t = ln_full - F.layer_norm(bg, (768,), lw, lb, leps)
                self.t_energy[ell, 0] = max(float(d_t[self.m0].square().sum().item()), 1e-12)
                self.t_energy[ell, 1] = max(float(d_t[self.m1].square().sum().item()), 1e-12)
                self.t_h.append(h)
                self.t_base_mlp.append(mlp_t)
                self.t_bg_no_mlp.append(bg)
                self.t_ln_full.append(ln_full)
                self.t_lns.append((lw, lb, leps))

        self.ridge_w_c: np.ndarray | None = None
        self.ridge_b_c: float = 0.0
        self.ridge_w_m: np.ndarray | None = None
        self.ridge_b_m: float = 0.0
        self.xm: np.ndarray | None = None
        self.xs: np.ndarray | None = None
        self.prior_scale_c: float = 1.0
        self.prior_scale_m: float = 1.0

    @torch.no_grad()
    def layer_error(self, ell: int, params_ell: dict[str, torch.Tensor]) -> tuple[float, float]:
        h = self.t_h[ell]
        r_s = params_ell["r"].to(self.device)
        b_s = params_ell["b1"].to(self.device)
        w_s = params_ell["w"].to(self.device)
        c_s = params_ell["b2"].to(self.device)
        lw, lb, leps = self.t_lns[ell]
        mlp_s = F.linear(quick_gelu(F.linear(h, r_s, b_s)), w_s.T, c_s)
        ln_s = F.layer_norm(self.t_bg_no_mlp[ell] + mlp_s, (768,), lw, lb, leps)
        err = (ln_s - self.t_ln_full[ell]).square()
        e0 = float(err[self.m0].sum().item()) / self.t_energy[ell, 0]
        e1 = float(err[self.m1].sum().item()) / self.t_energy[ell, 1]
        return e0, e1

    def feature_vector(self, layer_params: list[dict[str, torch.Tensor]], cache: list[tuple[float, float]] | None = None) -> tuple[np.ndarray, list[tuple[float, float]]]:
        feats = []
        new_cache = []
        for ell in range(self.n_layers):
            pair = cache[ell] if cache is not None else self.layer_error(ell, layer_params[ell])
            new_cache.append(pair)
            feats.extend([pair[0], pair[1]])
        return np.asarray(feats, dtype=np.float64), new_cache

    def fit(self, real_archive: list[dict[str, Any]], lam: float = 1.0) -> None:
        if len(real_archive) < 3:
            self.ridge_w_c = None
            self.ridge_w_m = None
            self.xm = None
            self.xs = None
            self.prior_scale_c = 1.0
            self.prior_scale_m = 1.0
            return
        x = np.stack([ind["surr_feat"] for ind in real_archive], axis=0)  # [N, 24]
        yc = np.asarray([ind["val_loss_10"][0] for ind in real_archive], dtype=np.float64)
        ym = np.asarray([ind["val_loss_10"][1] for ind in real_archive], dtype=np.float64)
        xm = x.mean(axis=0, keepdims=True)
        xs = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
        xz = (x - xm) / xs
        eye = np.eye(xz.shape[1], dtype=np.float64) * lam
        a_mat = xz.T @ xz + eye
        self.xm = xm[0]
        self.xs = xs[0]
        self.ridge_w_c = np.linalg.solve(a_mat, xz.T @ (yc - yc.mean()))
        self.ridge_b_c = float(yc.mean())
        self.ridge_w_m = np.linalg.solve(a_mat, xz.T @ (ym - ym.mean()))
        self.ridge_b_m = float(ym.mean())
        self.prior_scale_c = float(yc.mean() / max(float(x[:, 0::2].mean()), 1e-8))
        self.prior_scale_m = float(ym.mean() / max(float(x[:, 1::2].mean()), 1e-8))

    def predict(self, feat: np.ndarray) -> tuple[float, float]:
        pc = float(feat[0::2].mean())
        pm = float(feat[1::2].mean())
        if self.ridge_w_c is None or self.ridge_w_m is None or self.xm is None or self.xs is None:
            # Uncalibrated prior: mean post-LN relative error per task
            return pc, pm
        xz = (feat - self.xm) / self.xs
        rc = float(self.ridge_b_c + xz @ self.ridge_w_c)
        rm = float(self.ridge_b_m + xz @ self.ridge_w_m)
        return (
            0.5 * rc + 0.5 * self.prior_scale_c * pc,
            0.5 * rm + 0.5 * self.prior_scale_m * pm,
        )
