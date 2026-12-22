"""Capacity-Reallocation Spherical Evolutionary Search & Multi-Task Feature Distillation
(`stage4_transport_evolution_distill/evolution_and_distillation.py`).

Implements the Stage 4 evolutionary capacity-reallocation pipeline:
  1. Search space: each individual consists strictly of 12 sparse transport matrices
     `P_l in R_+^{N_l x K}` (`P_{l,ij} = m_{l,i} * alpha_tilde_{l,ij}`, `K = 3,072`) satisfying:
       - `sum_j P_{l,ij} = m_{l,i}` (teacher functional mass conservation);
       - `P_{l,ij} >= 0` (non-negativity);
       - `sum_i P_{l,ij} > 0` (non-empty student primitives);
       - `||P_{l,i:}||_0 <= 4` (sparse row support).
     No equal-mass constraint across student primitives and no extra preference variables in the chromosome.
  2. Initial OT seeds: 24 diverse Sinkhorn OT initializations canonicalized under fixed `m_{l,i}`,
     decoded via parameter-free `Build(P)` (dynamic group medoids + `3072 x 3072` Trust-Region Cholesky),
     with 20 farthest-point diverse seeds evaluated under uniform 8-task `400`-step distillation.
  3. Core mutation (`reallocate_layer_capacity_plan`): on ONE chosen Block per candidate, execute
     atomic 2-step capacity reallocations:
       - Step 1 (Reclaim `v`): reassign every teacher primitive `i` in slot `v` to `k_i != v` using
         `p(j|i) = (1 - eps) * softmax(-C_{ij} / tau) + eps / |J_i|` (`C_{ij} = 1 - <z_i^L, z_j^S>`);
       - Step 2 (Reallocate `I subsetneq A_u` -> `v`): choose a heavy donor slot `u != v` (`|A_u| >= 2`)
         proportional to total carried mass `M'_u`, pick a non-empty proper subset `I`, and transfer it to `v`.
     No cross-layer crossover and no task-weighted distillation.
  4. Exact single-block Cholesky surrogate evaluation (`96D -> 8D` online Ridge): rebuild only the
     mutated Block's full RW parameters (`Build(P)` with dynamic group medoid `i_j^*`) and exact
     post-LN layer error while reusing the other 11 unmodified layers' valid cached features.
  5. Top `3` distinct MOEA/D-improving offspring per generation run `400`-step uniform distillation;
     Pareto representatives inherit their own `step-400` weights & AdamW state to `1,000` steps.
"""
from __future__ import annotations

import copy
import ctypes
import gc
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from core.architecture import (
    atomic_torch_save,
    atomic_write_json,
    build_student_vision_from_params,
    configure_precision,
    extract_student_rw_cpu,
    load_frozen_base_bundle,
    quick_gelu_exact as quick_gelu,
)
from core.config import TASKS_8, ProjectConfig
from stage2_shared_dictionary import (
    ProgressiveSharedDictionary,
    build_or_load_8task_teacher_caches,
)
from .student_dict_and_transport import (
    CalibrationTargetCache,
    canonical_primitive_masses,
    canonicalize_and_verify_transport_plan,
    checkpoint_matches_plan_sha256,
    compute_dynamic_group_medoids,
    compute_layer_spherical_transport_plan,
    compute_sign_consistent_read_gates,
    enforce_sparse_transport_support_floor,
    exact_transport_plan_sha256,
    load_teacher_spheres_and_calibration,
    measure_native_mlp_writeback_error,
    prepare_projected_student_dictionary,
    select_student_medoids_fastpam,
    solve_capacity_balanced_sinkhorn_ot,
    transport_plan_signature,
)


def _release_host_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return 0.0

    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a), dtype=np.float64)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            r[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r

    rx, ry = _ranks(xa), _ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / den) if den > 0.0 else 0.0


# --- 1. Multi-Objective Pareto Sorting & MOEA/D Tchebycheff Decomposition ---

def dominates_min_nd(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_sort_min_nd(objs: Sequence[Tuple[float, ...]]) -> List[List[int]]:
    n = len(objs)
    s_list: List[List[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates_min_nd(objs[p], objs[q]):
                s_list[p].append(q)
            elif dominates_min_nd(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in s_list[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
        else:
            break
    return fronts


def build_moead_decomposition_directions(tasks: Sequence[str]) -> List[Tuple[str, np.ndarray]]:
    """Builds 9 MOEA/D subproblem weight vectors: 1 balanced + 8 single-task (`0.44` target, `0.08` others)."""
    n_e = len(tasks)
    dirs: List[Tuple[str, np.ndarray]] = [("S0_Bal", np.full(n_e, 1.0 / n_e, dtype=np.float64))]
    dom = 0.44
    oth = (1.0 - dom) / max(n_e - 1, 1)
    for k, t in enumerate(tasks):
        vec = np.full(n_e, oth, dtype=np.float64)
        vec[k] = dom
        dirs.append((f"S{k + 1}_{t}", vec))
    return dirs


def build_moead_neighborhoods(dirs: Sequence[Tuple[str, np.ndarray]], k_nn: int = 3) -> List[List[int]]:
    vecs = np.stack([d[1] for d in dirs], axis=0)
    dists = np.linalg.norm(vecs[:, None, :] - vecs[None, :, :], axis=-1)
    return [np.argsort(dists[i]).tolist()[: min(k_nn + 1, len(dirs))] for i in range(len(dirs))]


def normalize_loss_vector(raw_loss: Sequence[float], ref_scale: Sequence[float]) -> Tuple[float, ...]:
    return tuple(float(v) / max(float(r), 1e-12) for v, r in zip(raw_loss, ref_scale))


def tchebycheff_scalarize(norm_loss: Sequence[float], lam: Sequence[float], ideal: Sequence[float]) -> float:
    return float(max(float(l) * abs(float(v) - float(z)) for v, l, z in zip(norm_loss, lam, ideal)))


def build_diverse_preference_vectors_24(tasks: Sequence[str], seed: int = 4042) -> List[Tuple[str, np.ndarray]]:
    """Constructs 24 diverse 8-task preferences: 1 balanced + 8 single-task + 8 semantic groups + 7 Dirichlet(0.8)."""
    e = len(tasks)
    if e != 8:
        raise ValueError(f"build_diverse_preference_vectors_24 expects 8 tasks, got {e}")
    idx = {t: i for i, t in enumerate(tasks)}
    prefs: List[Tuple[str, np.ndarray]] = []

    def _add(name: str, w: Sequence[float]) -> None:
        arr = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        prefs.append((name, arr / arr.sum()))

    _add("S00_Bal", [1.0] * e)

    for t in tasks:
        v = [0.06] * e
        v[idx[t]] = 0.58
        _add(f"S{idx[t] + 1:02d}_{t}", v)

    groups = [
        ("S09_NatHard", ["cars", "dtd", "sun397"]),
        ("S10_SignDigit", ["gtsrb", "svhn", "mnist", "eurosat"]),
        ("S11_Aerial", ["eurosat", "resisc45"]),
        ("S12_Digits", ["mnist", "svhn"]),
        ("S13_CarsSUN", ["cars", "sun397"]),
        ("S14_CarsDTD", ["cars", "dtd"]),
        ("S15_GTSRBSVHN", ["gtsrb", "svhn"]),
        ("S16_SUNDTDRes", ["sun397", "dtd", "resisc45"]),
    ]
    for gname, gtasks in groups:
        v = [0.03] * e
        rem = 1.0 - 0.03 * (e - len(gtasks))
        for t in gtasks:
            v[idx[t]] = rem / len(gtasks)
        _add(gname, v)

    rng = np.random.default_rng(seed + 2400)
    for k in range(7):
        v = rng.dirichlet(np.full(e, 0.8))
        _add(f"S{17 + k:02d}_Dir{k}", v)

    assert len(prefs) == 24
    return prefs


# --- 2. Layerwise Post-LN Error Evaluator & 104D Online Ridge Surrogate ---

class LayerwisePostLNErrorEvaluator:
    """Computes `12 layers x 8 tasks = 96D` post-LayerNorm relative reconstruction errors on calibration states."""

    def __init__(self, layer_packs: List[Dict[str, Any]], calib_pack: Dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.n_layers = len(layer_packs)
        self.n_e = int(layer_packs[0]["n_experts"])
        self.env = calib_pack["env"]
        self.e_masks = [torch.as_tensor(self.env == e, device=device) for e in range(self.n_e)]
        self.t_h: List[torch.Tensor] = []
        self.t_bg_no_mlp: List[torch.Tensor] = []
        self.t_ln_full: List[torch.Tensor] = []
        self.t_lns: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
        self.t_energy = np.zeros((self.n_layers, self.n_e), dtype=np.float64)

        with torch.no_grad():
            env_t = torch.as_tensor(self.env, dtype=torch.long, device=device)
            for ell in range(self.n_layers):
                pl = calib_pack["layers"][ell]
                lp = layer_packs[ell]
                h = pl["h"].to(device=device, dtype=torch.float32)
                full = pl["full"].to(device=device, dtype=torch.float32)
                lw = pl["ln_weight"].to(device=device, dtype=torch.float32)
                lb = pl["ln_bias"].to(device=device, dtype=torch.float32)
                leps = float(pl["ln_eps"])
                r_t, b_t, w_t = lp["r"].to(device), lp["b"].to(device), lp["w"].to(device)
                msk = torch.as_tensor(lp["membership"], dtype=torch.float32, device=device)
                c_t = lp["c_matrix"].to(device)[env_t]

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
                for e in range(self.n_e):
                    self.t_energy[ell, e] = max(float(d_t[self.e_masks[e]].square().sum().item()), 1e-12)
                self.t_h.append(h)
                self.t_bg_no_mlp.append(bg)
                self.t_ln_full.append(ln_full)
                self.t_lns.append((lw, lb, leps))

    @torch.no_grad()
    def layer_error(self, ell: int, params_ell: Dict[str, torch.Tensor]) -> Tuple[float, ...]:
        h = self.t_h[ell]
        r_s = params_ell["r"].to(self.device)
        b_s = params_ell["b1"].to(self.device)
        w_s = params_ell["w"].to(self.device)
        c_s = params_ell["b2"].to(self.device)
        lw, lb, leps = self.t_lns[ell]
        mlp_s = F.linear(quick_gelu(F.linear(h, r_s, b_s)), w_s.T, c_s)
        ln_s = F.layer_norm(self.t_bg_no_mlp[ell] + mlp_s, (768,), lw, lb, leps)
        err = (ln_s - self.t_ln_full[ell]).square()
        return tuple(float(err[self.e_masks[e]].sum().item()) / self.t_energy[ell, e] for e in range(self.n_e))

    def feature_vector(self, layer_params: List[Dict[str, torch.Tensor]]) -> Tuple[np.ndarray, List[Tuple[float, ...]]]:
        scache = [self.layer_error(ell, layer_params[ell]) for ell in range(self.n_layers)]
        feat = np.asarray([x for tup in scache for x in tup], dtype=np.float64)
        return feat, scache


class OnlineRidgeDistillationSurrogate:
    """Maps `96D` (`12 layers x 8 tasks` exact post-LN relative error from `Build(P)`) -> `8D` 400-step val loss."""

    def __init__(self, n_e: int = 8) -> None:
        self.n_e = n_e
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.xm: Optional[np.ndarray] = None
        self.xs: Optional[np.ndarray] = None

    @staticmethod
    def _feat(surr_mse: np.ndarray) -> np.ndarray:
        return np.asarray(surr_mse, dtype=np.float64)

    def fit_and_loo_log(self, archive: List[Dict[str, Any]], lam_reg: float = 10.0) -> Dict[str, Any]:
        n = len(archive)
        if n < 6:
            self.W = None
            return {"n": n, "status": "too_few"}
        X = np.stack([self._feat(a["surr_feat"]) for a in archive], axis=0)
        Y = np.asarray([a["val_loss_400"] for a in archive], dtype=np.float64)
        xm = X.mean(axis=0, keepdims=True)
        xs = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
        Xz = (X - xm) / xs
        Ym = Y.mean(axis=0, keepdims=True)
        A = Xz.T @ Xz + np.eye(Xz.shape[1], dtype=np.float64) * lam_reg
        self.W = np.linalg.solve(A, Xz.T @ (Y - Ym))
        self.b = Ym[0]
        self.xm = xm[0]
        self.xs = xs[0]

        preds_loo = np.zeros_like(Y)
        for i in range(n):
            tr_m = np.arange(n) != i
            Xt, Yt = X[tr_m], Y[tr_m]
            t_xm = Xt.mean(axis=0, keepdims=True)
            t_xs = np.maximum(Xt.std(axis=0, keepdims=True), 1e-6)
            t_Xz = (Xt - t_xm) / t_xs
            t_Ym = Yt.mean(axis=0, keepdims=True)
            t_W = np.linalg.solve(t_Xz.T @ t_Xz + np.eye(Xt.shape[1]) * lam_reg, t_Xz.T @ (Yt - t_Ym))
            preds_loo[i] = ((X[i : i + 1] - t_xm) / t_xs) @ t_W + t_Ym

        mae = float(np.mean(np.abs(preds_loo - Y)))
        rho_mean = _spearman_corr(preds_loo.mean(axis=1), Y.mean(axis=1))
        pt_rhos = [_spearman_corr(preds_loo[:, e], Y[:, e]) for e in range(self.n_e)]
        return {
            "n": n,
            "feat_dim": int(X.shape[1]),
            "lam_reg": lam_reg,
            "loo_mae": round(mae, 6),
            "loo_mean_loss_spearman": round(rho_mean, 4),
            "loo_per_task_spearman_mean": round(float(np.mean(pt_rhos)), 4),
            "loo_per_task_spearman": [round(x, 4) for x in pt_rhos],
        }

    def predict(self, surr_mse: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None and self.xm is not None and self.xs is not None
        x = self._feat(surr_mse)
        xz = (x - self.xm) / self.xs
        return np.maximum(xz @ self.W + self.b, 1e-5)


# --- 3. Core EC Mutation Operator: 2-Step Spherical Capacity Reallocation ---

def _sphere_explore_probs(costs: np.ndarray, tau: float, eps: float) -> np.ndarray:
    """Computes `p(j|i) = (1 - eps) * softmax(-C_{ij} / tau) + eps / |J_i|` row-wise."""
    n_dest = costs.shape[-1]
    if n_dest <= 1:
        return np.ones_like(costs, dtype=np.float64)
    logits = -(costs - np.min(costs, axis=-1, keepdims=True)) / max(float(tau), 1e-6)
    ex = np.exp(np.clip(logits, -60.0, 0.0))
    sm = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-30)
    probs = (1.0 - float(eps)) * sm + float(eps) / float(n_dest)
    return probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-30)


def _sample_row_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized categorical sampling across rows of `probs` (`[M, K]`)."""
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(probs.shape[0])[:, None]
    return np.argmax(u <= cdf, axis=1)


def reallocate_layer_capacity_plan(
    base_plan: Tuple[np.ndarray, np.ndarray],
    layer_pack: Dict[str, Any],
    *,
    k_student: int,
    n_reallocations: int = 1,
    sphere_temp_tau: float = 0.02,
    sphere_explore_eps: float = 0.20,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Executes `n_reallocations` atomic 2-step Capacity-Reallocation moves on ONE Block's transport matrix `P_l`:

      Step 1 (Reclaim a student primitive `v`):
        For every teacher primitive `i` currently assigned to `v` (`P_{iv} > 0`), sample destination
        `k_i != v` from `p(j|i) = (1 - eps) * softmax(-C_{ij} / tau) + eps / |J_i|` where
        `C_{ij} = 1 - <z_i^L, z_j^S>`, and transfer `P'_{i, k_i} = P_{i, k_i} + P_{iv}`, `P'_{iv} = 0`.
      Step 2 (Reallocate a non-empty proper subset `I` from heavy donor `u != v` to `v`):
        Pick `u` with `|A_u| >= 2` proportional to carried mass `M'_u`, draw a proper subset `I subsetneq A_u`
        via eps-exploratory spherical distortion seeding + spherical similarity growth, and move
        `P''_{iu} = 0`, `P''_{iv} = P'_{iu}` for all `i in I`.

    Row masses `sum_j P_{l,ij} = m_{l,i}`, non-negativity, non-empty slots, and row sparsity `<= 4`
    are preserved and verified at exit. Dynamic group medoids `z_S[j] = z_L[i_j^*]` update after each move.
    """
    m_l = canonical_primitive_masses(layer_pack)
    idx, val, _init_st = canonicalize_and_verify_transport_plan(
        base_plan[0], base_plan[1], m_l, k_student, max_nnz=base_plan[0].shape[1]
    )
    n_l, top_m = idx.shape
    z_L = F.normalize(layer_pack["z"].detach().float(), dim=-1).cpu().numpy().astype(np.float64)

    # Build sparse slot -> {atom_id: column_index} maps and total slot functional masses
    slot_map: List[Dict[int, int]] = [{} for _ in range(k_student)]
    slot_mass = np.zeros(k_student, dtype=np.float64)
    for c in range(top_m):
        pos = np.flatnonzero(val[:, c] > 0.0)
        for i in pos.tolist():
            j = int(idx[i, c])
            slot_map[j][i] = c
            slot_mass[j] += m_l[i] * float(val[i, c])

    med_ids = compute_dynamic_group_medoids(layer_pack["z"], idx, val, m_l, k_student)
    z_S = z_L[med_ids].copy()

    def _update_slot_medoid(s: int) -> None:
        sm = slot_map[s]
        if not sm:
            return
        atoms = np.fromiter(sm.keys(), dtype=np.int64, count=len(sm))
        weights = np.array([m_l[i] * float(val[i, sm[i]]) for i in atoms], dtype=np.float64)
        if len(atoms) == 1:
            best_a = int(atoms[0])
        else:
            za = z_L[atoms]
            zeta = (weights[:, None] * za).sum(axis=0)
            obj = float(weights.sum()) - (za @ zeta)
            order = np.lexsort((atoms, -weights, obj))
            best_a = int(atoms[order[0]])
        med_ids[s] = best_a
        z_S[s] = z_L[best_a]

    all_slots = np.arange(k_student, dtype=np.int64)
    recently_split: set[int] = set()
    moves_done = 0
    reclaimed_slots: List[int] = []
    donor_slots: List[int] = []
    atoms_moved_total = 0

    for _step in range(max(1, int(n_reallocations))):
        cnts = np.array([len(slot_map[j]) for j in range(k_student)], dtype=np.int64)
        n_splittable_all = int((cnts >= 2).sum())
        if n_splittable_all == 0:
            break

        # Ensure after picking v there remains at least one u != v with |A_u| >= 2
        if n_splittable_all >= 2:
            v_cands = np.flatnonzero(cnts >= 1)
        else:
            sole_big = int(np.flatnonzero(cnts >= 2)[0])
            v_cands = np.flatnonzero((cnts >= 1) & (all_slots != sole_big))
        if len(v_cands) == 0:
            break

        pref_v = np.array([j for j in v_cands.tolist() if j not in recently_split], dtype=np.int64)
        if len(pref_v) > 0:
            v_cands = pref_v

        inv_m = np.power(np.maximum(slot_mass[v_cands], 1e-12), -0.5)
        p_inv = inv_m / np.maximum(inv_m.sum(), 1e-30)
        p_v = 0.70 * p_inv + 0.30 / float(len(v_cands))
        p_v /= p_v.sum()
        v = int(rng.choice(v_cands, p=p_v))

        # --- Step 1: Reclaim student primitive v by moving all i in A_v to k_i != v ---
        atoms_v = np.fromiter(slot_map[v].keys(), dtype=np.int64, count=len(slot_map[v]))
        cols_v = np.array([slot_map[v][int(i)] for i in atoms_v], dtype=np.int32)
        dest_pool = np.delete(all_slots, v)
        costs_v = np.clip(1.0 - (z_L[atoms_v] @ z_S[dest_pool].T), 0.0, 2.0)
        probs_v = _sphere_explore_probs(costs_v, tau=sphere_temp_tau, eps=sphere_explore_eps)
        k_pos = _sample_row_categorical(probs_v, rng)
        k_dests = dest_pool[k_pos]

        touched_dests: set[int] = set()
        slot_map[v].clear()
        slot_mass[v] = 0.0
        for i_int, c_v, k_int in zip(atoms_v.tolist(), cols_v.tolist(), k_dests.tolist()):
            w_move = float(val[i_int, c_v])
            p_move = m_l[i_int] * w_move
            if i_int in slot_map[k_int]:
                c_k = slot_map[k_int][i_int]
                val[i_int, c_k] = np.float32(float(val[i_int, c_k]) + w_move)
                val[i_int, c_v] = np.float32(0.0)
                idx[i_int, c_v] = 0
            else:
                idx[i_int, c_v] = np.int32(k_int)
                slot_map[k_int][i_int] = c_v
            slot_mass[k_int] += p_move
            touched_dests.add(k_int)

        for kd in touched_dests:
            _update_slot_medoid(kd)

        # --- Step 2: Reallocate a non-empty proper subset I from heavy donor u != v to v ---
        splittable = np.array([u for u in range(k_student) if u != v and len(slot_map[u]) >= 2], dtype=np.int64)
        u_masses = np.maximum(slot_mass[splittable], 1e-12)
        p_u = u_masses / u_masses.sum()
        u = int(rng.choice(splittable, p=p_u))

        atoms_u = np.fromiter(slot_map[u].keys(), dtype=np.int64, count=len(slot_map[u]))
        if len(atoms_u) == 2:
            subset_size = 1
        else:
            frac = float(rng.uniform(0.25, 0.60))
            subset_size = int(min(max(1, round(frac * len(atoms_u))), len(atoms_u) - 1))

        # Prefer splitting away primitives with larger spherical distortion from donor medoid z_S[u]
        sim_u = np.clip(z_L[atoms_u] @ z_S[u], -1.0, 1.0)
        seed_costs = (1.0 - (1.0 - sim_u))[None, :]  # lower cost == higher distortion from u
        p_seed = _sphere_explore_probs(seed_costs, tau=max(sphere_temp_tau, 0.05), eps=sphere_explore_eps)[0]
        seed_pos = int(rng.choice(len(atoms_u), p=p_seed))
        i_seed = int(atoms_u[seed_pos])

        if subset_size == 1:
            chosen_I = [i_seed]
        else:
            rem_atoms = np.delete(atoms_u, seed_pos)
            costs_grow = np.clip(1.0 - (z_L[rem_atoms] @ z_L[i_seed]), 0.0, 2.0)[None, :]
            p_grow = _sphere_explore_probs(costs_grow, tau=sphere_temp_tau, eps=sphere_explore_eps)[0]
            extra = rng.choice(rem_atoms, size=subset_size - 1, replace=False, p=p_grow).tolist()
            chosen_I = [i_seed] + [int(x) for x in extra]

        for i_int in chosen_I:
            c_u = slot_map[u].pop(i_int)
            p_mv = m_l[i_int] * float(val[i_int, c_u])
            idx[i_int, c_u] = np.int32(v)
            slot_map[v][i_int] = c_u
            slot_mass[u] = max(0.0, slot_mass[u] - p_mv)
            slot_mass[v] += p_mv

        _update_slot_medoid(u)
        _update_slot_medoid(v)
        recently_split.add(v)
        reclaimed_slots.append(v)
        donor_slots.append(u)
        atoms_moved_total += len(atoms_v) + len(chosen_I)
        moves_done += 1

    idx_f, val_f, stats = canonicalize_and_verify_transport_plan(idx, val, m_l, k_student, max_nnz=top_m)
    stats["reallocations_done"] = moves_done
    stats["reclaimed_slots"] = reclaimed_slots[:8]
    stats["donor_slots"] = donor_slots[:8]
    stats["atoms_moved_total"] = atoms_moved_total
    return idx_f, val_f, stats


# --- 4. Concatenated 8-Task Deterministic Feature Distillation Trainer ---

def optimizer_state_to_cpu(opt: torch.optim.AdamW) -> Dict[str, Any]:
    st = copy.deepcopy(opt.state_dict())
    for k, v in st["state"].items():
        st["state"][k] = {
            sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv))
            for sk, sv in v.items()
        }
    return st


def load_optimizer_state_to_device(opt: torch.optim.AdamW, saved_cpu: Dict[str, Any], device: torch.device) -> None:
    st = copy.deepcopy(saved_cpu)
    for k, v in st["state"].items():
        st["state"][k] = {sk: (sv.to(device) if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
    opt.load_state_dict(st)


class ConcatMultiTaskDistillationTrainer:
    """Concatenates all 8 tasks' micro-batches (`8 x 8 = 64`) into a single forward/backward pass per step.

    Uses a pre-drawn deterministic batch schedule (`seed + 9001`) so `0 -> 400` + optimizer restore + `400 -> 1,000`
    matches uninterrupted `0 -> 1,000` distillation bit-for-bit.
    """

    def __init__(
        self,
        tasks: Sequence[str],
        caches: Dict[str, Dict[str, Any]],
        proj_w: torch.Tensor,
        heads: Dict[str, torch.Tensor],
        logit_scale: float,
        device: torch.device,
        *,
        total_steps: int = 1000,
        batch_per_task: int = 8,
        lr_peak: float = 1.2e-5,
        lr_start: float = 3.0e-6,
        lr_min: float = 2.0e-6,
        warmup_steps: int = 10,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        seed: int = 4042,
    ) -> None:
        self.tasks = tuple(tasks)
        self.n_e = len(self.tasks)
        self.device = device
        self.proj_w = proj_w.detach().float().to(device)
        self.heads = {t: F.normalize(heads[t].detach().float().to(device), p=2, dim=-1) for t in self.tasks}
        self.logit_scale = float(logit_scale)
        self.total_steps = int(total_steps)
        self.batch_per_task = int(batch_per_task)
        self.lr_peak = float(lr_peak)
        self.lr_start = float(lr_start)
        self.lr_min = float(lr_min)
        self.warmup_steps = int(warmup_steps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)

        use_gpu_cache = device.type == "cuda"
        self.tr_px = {t: caches[t]["train_pixels"].float().to(device if use_gpu_cache else "cpu") for t in self.tasks}
        self.tr_emb = {t: caches[t]["train_teacher_embeds"].float().to(device) for t in self.tasks}
        self.va_px = {t: caches[t]["val_pixels"].float().to(device if use_gpu_cache else "cpu") for t in self.tasks}
        self.va_emb = {t: caches[t]["val_teacher_embeds"].float().to(device) for t in self.tasks}
        self.va_lbl = {t: caches[t]["val_labels"].long().to(device) for t in self.tasks}

        rng = np.random.default_rng(seed + 9001)
        self.batches: Dict[str, np.ndarray] = {}
        for t in self.tasks:
            n_t = int(self.tr_px[t].shape[0])
            self.batches[t] = np.stack([rng.choice(n_t, self.batch_per_task, replace=False) for _ in range(self.total_steps)], axis=0)

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr_start + (float(step) / float(max(self.warmup_steps, 1))) * (self.lr_peak - self.lr_start)
        prog = min(max((step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps)), 0.0), 1.0)
        return self.lr_min + 0.5 * (self.lr_peak - self.lr_min) * (1.0 + math.cos(math.pi * prog))

    def make_optimizer(self, student: Any) -> torch.optim.AdamW:
        return torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=self.lr_start, weight_decay=self.weight_decay)

    def _embed(self, student: Any, px: torch.Tensor) -> torch.Tensor:
        out = student(pixel_values=px).pooler_output
        return F.normalize(F.linear(out, self.proj_w), p=2, dim=-1)

    def run_steps_with_efficiency(
        self,
        student: Any,
        opt: torch.optim.AdamW,
        start_step: int,
        end_step: int,
        *,
        eval_steps: Sequence[int] = (),
        tag: str = "",
        log_every: int = 0,
        prior_pure_kd_s: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], float]:
        eval_set = set(int(s) for s in eval_steps)
        student.train()
        params = [p for p in student.parameters() if p.requires_grad]
        records: List[Dict[str, Any]] = []
        pure_kd_s = float(prior_pure_kd_s)

        for step in range(start_step, end_step):
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()

            cur_lr = self.lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            px_parts, em_parts = [], []
            for t in self.tasks:
                ix_np = self.batches[t][step]
                ix = torch.as_tensor(ix_np, dtype=torch.long, device=self.tr_px[t].device)
                px_parts.append(self.tr_px[t].index_select(0, ix).to(self.device, non_blocking=True))
                em_parts.append(self.tr_emb[t].index_select(0, torch.as_tensor(ix_np, dtype=torch.long, device=self.device)))
            px_cat = torch.cat(px_parts, dim=0)
            em_cat = torch.cat(em_parts, dim=0)
            v_cat = self._embed(student, px_cat)
            loss = (v_cat - em_cat).pow(2).sum(dim=-1).mean()
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite KD loss at step {step} ({tag})")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
            opt.step()

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            pure_kd_s += time.perf_counter() - ts0

            cur_step_1 = step + 1
            if cur_step_1 in eval_set or (log_every > 0 and (cur_step_1 % log_every == 0 or cur_step_1 == end_step)):
                rec: Dict[str, Any] = {
                    "step": int(cur_step_1),
                    "lr": round(cur_lr, 8),
                    "train_loss": round(loss_val, 6),
                    "pure_kd_s": round(pure_kd_s, 3),
                }
                if cur_step_1 in eval_set:
                    rec["val"] = self.evaluate_val_cache(student)
                    student.train()
                records.append(rec)
                if log_every > 0 and ("val" in rec or cur_step_1 % log_every == 0 or cur_step_1 == end_step):
                    if "val" in rec:
                        mean_acc = float(np.mean([rec["val"][t]["acc"] for t in self.tasks]))
                        mean_l = float(np.mean([rec["val"][t]["kd_loss"] for t in self.tasks]))
                        print(
                            f"  [KD:{tag}] step {cur_step_1:4d}/{end_step} pure={pure_kd_s:5.1f}s "
                            f"tr={loss_val:.4f} val_mean_L={mean_l:.4f} mean_acc={mean_acc:.4f}",
                            flush=True,
                        )
                    else:
                        print(f"  [KD:{tag}] step {cur_step_1:4d}/{end_step} pure={pure_kd_s:5.1f}s tr={loss_val:.4f}", flush=True)
        return records, pure_kd_s

    @torch.no_grad()
    def evaluate_val_cache(self, student: Any, batch_size: int = 128) -> Dict[str, Dict[str, float]]:
        student.eval()
        out = {}
        for t in self.tasks:
            px_all, em_all, lb_all, hw = self.va_px[t], self.va_emb[t], self.va_lbl[t], self.heads[t]
            loss_sum = 0.0
            corr = 0
            n = int(px_all.shape[0])
            for i0 in range(0, n, batch_size):
                i1 = min(i0 + batch_size, n)
                v = self._embed(student, px_all[i0:i1].to(self.device))
                loss_sum += float((v - em_all[i0:i1]).pow(2).sum(dim=-1).sum().item())
                corr += int(((self.logit_scale * (v @ hw.T)).argmax(dim=-1) == lb_all[i0:i1]).sum().item())
            out[t] = {"kd_loss": round(loss_sum / n, 6), "acc": round(corr / n, 5)}
        return out


# --- 5. Stage 4 Context Loader & Top-Level Workflows ---

def _plot_distillation_efficiency_curves(
    out_path: Path,
    tasks: Sequence[str],
    curves_dict: Dict[str, Dict[str, Any]],
    teacher_val_acc: Dict[str, float],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 4, figsize=(18.5, 13.5))
        styles = {
            "Plain-KD-3072": ("#64748b", ":", "Plain-KD-3072 (ref)"),
            "Hybrid-OT_3072": ("#9467bd", "--", "Hybrid-OT_3072 (param_ref)"),
            "Sphere-OT-v1 (S0)": ("#9ca3af", "-.", "Sphere-OT-v1 (S0_Bal)"),
            "Sphere-OT-v2 (S0)": ("#2563eb", "-", "Spherical-OT (S00_Bal)"),
            "MP-Sphere-OT-v2 (best)": ("#f59e0b", "--", "Multi-Pref Spherical-OT (best)"),
            "Sphere-OT-EC-v2 (best)": ("#dc2626", "-", "Spherical-OT + EC (best)"),
        }
        for ti, task in enumerate(tasks):
            r_acc = (ti // 4) * 2
            r_los = r_acc + 1
            col = ti % 4
            ax_a, ax_l = axes[r_acc, col], axes[r_los, col]
            for key, (clr, ls, lbl) in styles.items():
                if key not in curves_dict:
                    continue
                cv = [p for p in curves_dict[key]["curve"] if "val" in p]
                xs = [p["step"] for p in cv]
                ax_a.plot(xs, [p["val"][task]["acc"] * 100 for p in cv], color=clr, linestyle=ls, linewidth=1.6, marker="o", markersize=2.0, label=lbl)
                ax_l.plot(xs, [p["val"][task]["kd_loss"] for p in cv], color=clr, linestyle=ls, linewidth=1.6, marker="o", markersize=2.0, label=lbl)
            ax_a.axhline(teacher_val_acc[task] * 100, color="black", linestyle=":", linewidth=1.0, alpha=0.65, label="Teacher")
            ax_a.set_title(f"{task.upper()} Val Acc (%)", fontsize=10)
            ax_l.set_title(f"{task.upper()} Val KD Loss", fontsize=10)
            ax_a.grid(True, alpha=0.3)
            ax_l.grid(True, alpha=0.3)
            if ti == 0:
                ax_a.legend(fontsize=6.2)
            if r_los == 3:
                ax_l.set_xlabel("Distillation Step")
        fig.suptitle("8-Task K=3,072 Spherical-OT + Surrogate-Assisted 400-Step Evolutionary Merging (0% param_ref)", fontsize=12.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"[stage4-plot] warning: {exc}", flush=True)


def _load_stage4_context(
    cfg: ProjectConfig,
    device: torch.device,
    *,
    version_tag: Optional[str] = None,
    spheres_dir_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    student_dict_override: Optional[str] = None,
    force_rebuild_medoids: bool = False,
    force_reproject: bool = False,
) -> Tuple[Any, List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], Path]:
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    tasks = tuple(cfg.shared_dict.task_order)
    dict_path = cfg.shared_dictionary_path(eff_version)
    if not dict_path.exists():
        raise FileNotFoundError(f"Shared dictionary missing: {dict_path}. Run `python main.py build-shared-dict` first.")

    spheres_dir = Path(spheres_dir_override) if spheres_dir_override else cfg.spherical_space_dir(eff_version)
    out_dir = Path(output_dir_override) if output_dir_override else cfg.fusion_output_dir(eff_version)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_frozen_base_bundle(cfg, tasks=tasks, device=device)
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location="cpu").eval()
    layer_packs, orig_slots_12, calib_pack = load_teacher_spheres_and_calibration(
        cfg,
        bundle,
        dictionary,
        spheres_dir,
        tasks,
        device,
        seed=cfg.fusion.seed,
        calib_per_task=cfg.fusion.calib_images_per_task,
    )
    del dictionary
    gc.collect()

    student_dicts, proj_summary = prepare_projected_student_dictionary(
        cfg,
        layer_packs,
        orig_slots_12,
        calib_pack,
        spheres_dir,
        out_dir,
        device,
        version_tag=eff_version,
        medoid_cache_override=student_dict_override,
        force_rebuild_medoids=force_rebuild_medoids,
        force_reproject=force_reproject,
    )
    return bundle, layer_packs, calib_pack, student_dicts, proj_summary, out_dir


def run_build_projected_student_dictionary(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    spheres_dir_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    student_dict_override: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Standalone Step 4A+4B entrypoint (`main.py build-student-dict`)."""
    torch.set_num_threads(4)
    configure_precision(disable_tf32=cfg.disable_tf32, seed=cfg.fusion.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _bundle, _lps, _calib, student_dicts, proj_summary, out_dir = _load_stage4_context(
        cfg,
        device,
        version_tag=version_tag,
        spheres_dir_override=spheres_dir_override,
        output_dir_override=output_dir_override,
        student_dict_override=student_dict_override,
        force_rebuild_medoids=overwrite,
        force_reproject=overwrite,
    )
    summary = {
        "k_student": int(cfg.fusion.student_width),
        "output_dir": str(out_dir),
        "medoid_stats": {sd["label"]: sd.get("stats", {}) for sd in student_dicts},
        "projection_summary": proj_summary,
    }
    atomic_write_json(out_dir / "student_dictionary_projection_report.json", summary)
    print(f"[DONE:build-student-dict] -> {out_dir / 'student_dictionary_projection_report.json'}", flush=True)
    return summary


def verify_spherical_ot_initialization(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    spheres_dir_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    student_dict_override: Optional[str] = None,
    reproject_student_dict: bool = True,
) -> Dict[str, Any]:
    """Pre-evolution quality verification (`main.py verify-ot-init`) on balanced `S00_Bal` at 0 & 20 steps."""
    t0 = time.time()
    torch.set_num_threads(4)
    fus = cfg.fusion
    configure_precision(disable_tf32=cfg.disable_tf32, seed=fus.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    tasks = tuple(cfg.shared_dict.task_order)

    bundle, layer_packs, calib_pack, student_dicts, proj_summary, out_dir = _load_stage4_context(
        cfg,
        device,
        version_tag=eff_version,
        spheres_dir_override=spheres_dir_override,
        output_dir_override=output_dir_override,
        student_dict_override=student_dict_override,
        force_reproject=reproject_student_dict,
    )
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    lam_bal = [1.0 / len(tasks)] * len(tasks)
    t_ot = time.time()
    calib_cache = CalibrationTargetCache(layer_packs, calib_pack, device)
    params_0, ot_stats = [], []
    for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
        idx_l, val_l, st_l = compute_layer_spherical_transport_plan(
            lp,
            sd,
            lam_bal,
            tau_cap=fus.capacity_penalty_tau,
            eps=fus.sinkhorn_reg_eps,
            sinkhorn_iters=fus.sinkhorn_iters,
            top_m=fus.sparse_top_m,
            enforce_floor=fus.medoid_self_support_floor,
            device=device,
        )
        pl = calib_cache.solve_trust_region_cholesky_parameters(
            ell,
            lp,
            sd,
            idx_l,
            val_l,
            None,
            cos_power=fus.read_gate_cos_power,
            eta=fus.trust_region_eta,
            ridge_lambda=fus.cholesky_ridge_lambda,
            use_dynamic_group_medoids=True,
        )
        params_0.append(pl)
        ot_stats.append(st_l)
    ot_init_s = time.time() - t_ot

    wb_err = measure_native_mlp_writeback_error(base_vision, params_0, calib_pack, device)
    print(
        f"[verify-ot-init] S00_Bal built in {ot_init_s:.1f}s | empty={sum(x['empty_slots'] for x in ot_stats)} "
        f"max_load={np.mean([x['max_slot_load_ratio'] for x in ot_stats]):.2f}x wb_max_abs_err={wb_err:.2e}",
        flush=True,
    )

    caches = build_or_load_8task_teacher_caches(cfg, bundle, device, version_tag=eff_version)
    trainer = ConcatMultiTaskDistillationTrainer(
        tasks,
        caches,
        bundle.visual_projection_weight,
        bundle.heads,
        bundle.logit_scale,
        device,
        total_steps=fus.total_distill_steps,
        batch_per_task=fus.batch_per_task,
        lr_peak=fus.lr_peak,
        lr_start=0.25 * fus.lr_peak,
        lr_min=fus.lr_peak / 6.0,
        warmup_steps=fus.warmup_steps,
        seed=fus.seed,
    )
    del caches
    gc.collect()

    student = build_student_vision_from_params(base_vision, params_0, device)
    opt = trainer.make_optimizer(student)
    v0 = trainer.evaluate_val_cache(student)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tc0 = time.time()
    trainer.run_steps_with_efficiency(student, opt, 0, 20, eval_steps=(), tag="verify-20")
    if device.type == "cuda":
        torch.cuda.synchronize()
    cal_dt = time.time() - tc0
    v20 = trainer.evaluate_val_cache(student)
    vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0

    m0_acc = float(np.mean([v0[t]["acc"] for t in tasks]))
    m0_l = float(np.mean([v0[t]["kd_loss"] for t in tasks]))
    m20_acc = float(np.mean([v20[t]["acc"] for t in tasks]))
    m20_l = float(np.mean([v20[t]["kd_loss"] for t in tasks]))

    rep = {
        "zero_param_ref": True,
        "tau_cap": fus.capacity_penalty_tau,
        "ot_eps": fus.sinkhorn_reg_eps,
        "top_m": fus.sparse_top_m,
        "eta": fus.trust_region_eta,
        "ridge_lambda": fus.cholesky_ridge_lambda,
        "ot_init_s": round(ot_init_s, 2),
        "writeback_max_abs_err": wb_err,
        "writeback_within_1e4": bool(wb_err <= 1e-4),
        "ms_per_step": round(cal_dt / 20.0 * 1000.0, 1),
        "est_400step_s": round(cal_dt / 20.0 * 400.0, 1),
        "est_600step_s": round(cal_dt / 20.0 * 600.0, 1),
        "peak_vram_mib": round(vram_mib, 1),
        "repair_a_meas_summary": proj_summary,
        "repair_b_ot_stats_12layers": ot_stats,
        "mean_step0_acc": round(m0_acc, 5),
        "mean_step0_loss": round(m0_l, 6),
        "mean_step20_acc": round(m20_acc, 5),
        "mean_step20_loss": round(m20_l, 6),
        "val_step0": v0,
        "val_step20": v20,
        "elapsed_s": round(time.time() - t0, 2),
    }
    atomic_write_json(out_dir / "verify_init_report.json", rep)
    print(
        f"[DONE:verify-ot-init] 0-step acc={m0_acc * 100:.2f}% (L={m0_l:.4f}) -> "
        f"20-step acc={m20_acc * 100:.2f}% (L={m20_l:.4f}) -> {out_dir / 'verify_init_report.json'}",
        flush=True,
    )
    return rep


def run_evolution_and_distillation(
    cfg: ProjectConfig,
    *,
    version_tag: Optional[str] = None,
    spheres_dir_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    student_dict_override: Optional[str] = None,
    reference_report_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Full Stage 4 execution (`main.py evolve-and-distill`):
    FastPAM `D^{S,0}` -> Frozen Spherical Projection -> 24 Sinkhorn OT Initial Plans ->
    Capacity-Reallocation MOEA/D EC (single-block exact Cholesky `96D -> 8D` Ridge surrogate,
    dynamic group medoids, uniform 8-task `400`-step KD) -> `400 -> 1,000`-step Continuation.
    """
    t_all = time.time()
    torch.set_num_threads(4)
    fus = cfg.fusion
    configure_precision(disable_tf32=cfg.disable_tf32, seed=fus.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_version = version_tag if version_tag is not None else cfg.expert_version
    tasks = tuple(cfg.shared_dict.task_order)

    bundle, layer_packs, calib_pack, student_dicts, proj_summary, out_dir = _load_stage4_context(
        cfg,
        device,
        version_tag=eff_version,
        spheres_dir_override=spheres_dir_override,
        output_dir_override=output_dir_override,
        student_dict_override=student_dict_override,
        force_reproject=False,
    )
    q_steps = int(fus.screening_distill_steps)
    total_steps = int(fus.total_distill_steps)
    ck_q_dir = out_dir / f"step{q_steps}_ckpts"
    fin_dir = out_dir / "final_models"
    ck_q_dir.mkdir(parents=True, exist_ok=True)
    fin_dir.mkdir(parents=True, exist_ok=True)

    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    calib_cache = CalibrationTargetCache(layer_packs, calib_pack, device)
    post_ln_eval = LayerwisePostLNErrorEvaluator(layer_packs, calib_pack, device)

    knn_12: List[np.ndarray] = []
    for sd in student_dicts:
        zs = F.normalize(sd["z_student_meas"].to(device), dim=-1)
        _, topk = torch.topk(zs @ zs.T, k=16, dim=1)
        knn_12.append(topk.cpu().numpy().astype(np.int32))

    caches = build_or_load_8task_teacher_caches(cfg, bundle, device, version_tag=eff_version)
    teacher_val_acc = {t: float(caches[t]["val_teacher_acc"]) for t in tasks}
    trainer = ConcatMultiTaskDistillationTrainer(
        tasks,
        caches,
        bundle.visual_projection_weight,
        bundle.heads,
        bundle.logit_scale,
        device,
        total_steps=total_steps,
        batch_per_task=fus.batch_per_task,
        lr_peak=fus.lr_peak,
        lr_start=0.25 * fus.lr_peak,
        lr_min=fus.lr_peak / 6.0,
        warmup_steps=fus.warmup_steps,
        seed=fus.seed,
    )
    del caches
    gc.collect()

    # Step 1: Build 24 initial sparse transport plans via OT, canonicalize under fixed m_{l,i},
    #         and decode strictly via parameter-free Build(P) (dynamic group medoids + uniform token weights).
    t_s0 = time.time()
    prefs_24 = build_diverse_preference_vectors_24(tasks, seed=fus.seed)
    canon_masses_12 = [canonical_primitive_masses(lp) for lp in layer_packs]
    all_24_seeds: List[Dict[str, Any]] = []
    for s_i, (sid, lam_init) in enumerate(prefs_24):
        ts = time.time()
        plans, params, sts = [], [], []
        for ell, (lp, sd) in enumerate(zip(layer_packs, student_dicts)):
            idx_raw, val_raw, _ot_st = compute_layer_spherical_transport_plan(
                lp,
                sd,
                lam_init,
                tau_cap=fus.capacity_penalty_tau,
                eps=fus.sinkhorn_reg_eps,
                sinkhorn_iters=fus.sinkhorn_iters,
                top_m=fus.sparse_top_m,
                enforce_floor=fus.medoid_self_support_floor,
                device=device,
            )
            idx_l, val_l, st_l = canonicalize_and_verify_transport_plan(
                idx_raw, val_raw, canon_masses_12[ell], fus.student_width, max_nnz=fus.sparse_top_m
            )
            pl = calib_cache.solve_trust_region_cholesky_parameters(
                ell,
                lp,
                sd,
                idx_l,
                val_l,
                None,
                cos_power=fus.read_gate_cos_power,
                eta=fus.trust_region_eta,
                ridge_lambda=fus.cholesky_ridge_lambda,
                use_dynamic_group_medoids=True,
            )
            plans.append((idx_l, val_l))
            params.append(pl)
            sts.append(st_l)
        feat, sc = post_ln_eval.feature_vector(params)
        all_24_seeds.append({
            "id": sid,
            "origin": f"sphere_ot_init_{s_i:02d}",
            "plans": plans,
            "surr_feat": feat,
            "surr_cache": sc,
            "ot_empty_sum": int(sum(x["empty_slots"] for x in sts)),
            "ot_max_load_mean": round(float(np.mean([x["max_slot_load_ratio"] for x in sts])), 3),
            "ot_ent_mean": round(float(np.mean([x["slot_mass_norm_entropy"] for x in sts])), 5),
            "real_evaluated": False,
        })
        if s_i in (0, 1, 8, 9, 16, 23):
            print(
                f"[seed24] {sid:15s} empty={all_24_seeds[-1]['ot_empty_sum']} "
                f"max_load={all_24_seeds[-1]['ot_max_load_mean']:.2f}x surr_mse={float(feat.mean()):.5f} ({time.time() - ts:.1f}s)",
                flush=True,
            )
    seed24_s = time.time() - t_s0

    # Farthest-point diversity selection in 96D feature space: keep S00_Bal + 8 single-task OT seeds + 11 spread seeds
    chosen_ix = list(range(min(9, len(all_24_seeds))))
    rem_ix = list(range(len(chosen_ix), len(all_24_seeds)))
    X_all = np.stack([s["surr_feat"] for s in all_24_seeds], axis=0)
    Xz = (X_all - X_all.mean(0, keepdims=True)) / np.maximum(X_all.std(0, keepdims=True), 1e-6)
    F_div = Xz / math.sqrt(Xz.shape[1])
    while len(chosen_ix) < fus.initial_evaluated_seeds and rem_ix:
        best_r = max(rem_ix, key=lambda ri: min(float(np.linalg.norm(F_div[ri] - F_div[ci])) for ci in chosen_ix))
        chosen_ix.append(best_r)
        rem_ix.remove(best_r)
    chosen_ix.sort()
    seeds_eval = [all_24_seeds[i] for i in chosen_ix]
    print(
        f"[stage4-ec] Selected {len(seeds_eval)}/{len(all_24_seeds)} diverse OT seeds for real {q_steps}-step KD: "
        f"{[s['id'] for s in seeds_eval]}",
        flush=True,
    )

    s0_params_0 = [
        calib_cache.solve_trust_region_cholesky_parameters(
            ell,
            layer_packs[ell],
            student_dicts[ell],
            seeds_eval[0]["plans"][ell][0],
            seeds_eval[0]["plans"][ell][1],
            None,
            cos_power=fus.read_gate_cos_power,
            eta=fus.trust_region_eta,
            ridge_lambda=fus.cholesky_ridge_lambda,
            use_dynamic_group_medoids=True,
        )
        for ell in range(len(layer_packs))
    ]
    atomic_torch_save(out_dir / "sphere_ot_v2_S0_0step.pt", {"rw_params": s0_params_0})
    del s0_params_0

    eval_steps_q = [s for s in (25, 50, 100, 200, 300, q_steps) if 0 < s <= q_steps]
    if q_steps not in eval_steps_q:
        eval_steps_q.append(q_steps)

    def _compute_ideal_q(arch: Sequence[Dict[str, Any]], rscale: Sequence[float], eps: float = 1e-4) -> np.ndarray:
        mat = np.asarray([[v / max(r, 1e-12) for v, r in zip(x["val_loss_400"], rscale)] for x in arch], dtype=np.float64)
        return mat.min(axis=0) - float(eps)

    def _build_meta(target_step: int) -> Dict[str, Any]:
        return {
            "ec_scheme": "capacity_reallocation_v1",
            "version_tag": eff_version,
            "k_student": int(fus.student_width),
            "use_dynamic_group_medoids": True,
            "cos_power": float(fus.read_gate_cos_power),
            "eta": float(fus.trust_region_eta),
            "ridge_lambda": float(fus.cholesky_ridge_lambda),
            "batch_per_task": int(fus.batch_per_task),
            "lr_peak": float(fus.lr_peak),
            "warmup_steps": int(fus.warmup_steps),
            "total_steps": int(total_steps),
            "target_step": int(target_step),
            "seed": int(fus.seed),
        }

    meta_q = _build_meta(q_steps)
    meta_full = _build_meta(total_steps)

    def _evaluate_individual_real_q(ind: Dict[str, Any], tag_lbl: str) -> None:
        plan_sha = exact_transport_plan_sha256(ind["plans"], meta_q)
        ind["plan_sha256"] = plan_sha
        ckpt_p = ck_q_dir / f"{ind['id']}_step{q_steps}.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if checkpoint_matches_plan_sha256(ck, plan_sha, q_steps):
                curve = ck["curve"]
                v0 = curve[0]["val"]
                v400 = curve[-1]["val"]
                pure_s = float(curve[-1].get("pure_kd_s", 0.0))
                if "surr_feat" in ck and "surr_cache" in ck:
                    ind["surr_feat"] = np.asarray(ck["surr_feat"], dtype=np.float64)
                    ind["surr_cache"] = ck["surr_cache"]
                del ck
                ind["real_evaluated"] = True
                ind["val_0"] = v0
                ind["val_400"] = v400
                ind["val_loss_400"] = tuple(float(v400[t]["kd_loss"]) for t in tasks)
                ind["q400_pure_s"] = round(pure_s, 2)
                ind["curve_400"] = curve
                ind["ckpt_400_path"] = str(ckpt_p)
                print(
                    f"  [resume-{q_steps}:{tag_lbl:14s}] sha={plan_sha[:10]} mean_L={np.mean(ind['val_loss_400']):.4f} "
                    f"mean_acc={np.mean([v400[t]['acc'] for t in tasks]) * 100:.2f}% pure={pure_s:.1f}s (verified cache)",
                    flush=True,
                )
                return
            print(
                f"  [cache-reject:{tag_lbl:14s}] {ckpt_p.name} missing/mismatched plan_sha256 "
                f"(saved={str(ck.get('plan_sha256'))[:10]} expected={plan_sha[:10]}) -> retraining fresh",
                flush=True,
            )
            del ck

        l_params = [
            calib_cache.solve_trust_region_cholesky_parameters(
                ell,
                layer_packs[ell],
                student_dicts[ell],
                ind["plans"][ell][0],
                ind["plans"][ell][1],
                None,
                cos_power=fus.read_gate_cos_power,
                eta=fus.trust_region_eta,
                ridge_lambda=fus.cholesky_ridge_lambda,
                use_dynamic_group_medoids=True,
            )
            for ell in range(len(layer_packs))
        ]
        feat, sc = post_ln_eval.feature_vector(l_params)
        screen_diff = 0.0
        if "surr_feat" in ind:
            screen_diff = float(np.max(np.abs(np.asarray(ind["surr_feat"], dtype=np.float64) - feat)))
            ind["screen_vs_full12_surr_diff"] = screen_diff
            if not (screen_diff < 1e-5):
                raise AssertionError(
                    f"Screening vs full-12 Build(P) 96D feature mismatch on {tag_lbl}: max_abs_diff={screen_diff:.3e}"
                )
        ind["surr_feat"] = feat
        ind["surr_cache"] = sc

        student = build_student_vision_from_params(base_vision, l_params, device)
        v0 = trainer.evaluate_val_cache(student)
        opt = trainer.make_optimizer(student)
        recs, pure_s = trainer.run_steps_with_efficiency(
            student, opt, 0, q_steps, eval_steps=eval_steps_q, tag=tag_lbl, log_every=200
        )
        curve = [{"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": v0}] + recs
        v400 = curve[-1]["val"]
        rw_cpu = extract_student_rw_cpu(student)
        opt_cpu = optimizer_state_to_cpu(opt)
        atomic_torch_save(
            ckpt_p,
            {
                "plan_sha256": plan_sha,
                "surr_feat": feat,
                "surr_cache": sc,
                "rw_params": rw_cpu,
                "opt_state": opt_cpu,
                "curve": curve,
            },
        )
        del student, opt, rw_cpu, opt_cpu, l_params
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ind["real_evaluated"] = True
        ind["val_0"] = v0
        ind["val_400"] = v400
        ind["val_loss_400"] = tuple(float(v400[t]["kd_loss"]) for t in tasks)
        ind["q400_pure_s"] = round(pure_s, 2)
        ind["curve_400"] = curve
        ind["ckpt_400_path"] = str(ckpt_p)
        print(
            f"  [real-{q_steps}:{tag_lbl:14s}] sha={plan_sha[:10]} phi_diff={screen_diff:.2e} "
            f"mean_L={np.mean(ind['val_loss_400']):.4f} "
            f"mean_acc={np.mean([v400[t]['acc'] for t in tasks]) * 100:.2f}% pure={pure_s:.1f}s free={_disk_free_gb(out_dir):.1f}G",
            flush=True,
        )

    def _prune_dominated_ckpts(archive: List[Dict[str, Any]], incumbents: List[Dict[str, Any]], keep_ids: set[str]) -> None:
        if _disk_free_gb(out_dir) > 22.0:
            return
        f0_idx = non_dominated_sort_min_nd([x["val_loss_400"] for x in archive])[0]
        protected = set(keep_ids) | {inc["id"] for inc in incumbents} | {archive[i]["id"] for i in f0_idx}
        for x in archive:
            if x["id"] not in protected and x.get("ckpt_400_path"):
                p = Path(x["ckpt_400_path"])
                if p.exists():
                    p.unlink()
                    x["ckpt_400_pruned"] = True

    t_s20 = time.time()
    for s_ind in seeds_eval:
        _evaluate_individual_real_q(s_ind, s_ind["id"])
    seeds_q_s = time.time() - t_s20

    dirs_9 = build_moead_decomposition_directions(tasks)
    neighbors_9 = build_moead_neighborhoods(dirs_9, k_nn=3)
    ref_scale = [float(np.mean([s["val_loss_400"][ti] for s in seeds_eval])) for ti in range(len(tasks))]
    ideal = _compute_ideal_q(seeds_eval, ref_scale, eps=1e-4)

    ec_archive: List[Dict[str, Any]] = list(seeds_eval)
    incumbents: List[Dict[str, Any]] = [
        min(seeds_eval, key=lambda x: tchebycheff_scalarize(normalize_loss_vector(x["val_loss_400"], ref_scale), lv, ideal))
        for _sid, lv in dirs_9
    ]
    seen_sigs = {transport_plan_signature(s["plans"]) for s in seeds_eval}

    ridge = OnlineRidgeDistillationSurrogate(n_e=len(tasks))
    loo0 = ridge.fit_and_loo_log(ec_archive, lam_reg=fus.surrogate_ridge_lambda)
    print(
        f"[surrogate gen 0] n={loo0['n']} LOO MAE={loo0.get('loo_mae')} "
        f"meanL_rho={loo0.get('loo_mean_loss_spearman')} pt_rho={loo0.get('loo_per_task_spearman_mean')}",
        flush=True,
    )

    # Step 2: Capacity-Reallocation MOEA/D Evolutionary Search (single Block mutation + exact Cholesky 96D surrogate)
    t_ec = time.time()
    rng_ec = np.random.default_rng(fus.seed + 40020)
    ec_history = []
    total_screened = 0
    n_l = len(layer_packs)

    for gen in range(1, fus.evolution_generations + 1):
        tg = time.time()
        cands: List[Dict[str, Any]] = []
        f0_cur = [ec_archive[i] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in ec_archive])[0]]
        parent_source_counts = {"moead_incumbent": 0, "pareto_archive": 0}
        realloc_hist: Dict[str, int] = {}

        for ci in range(fus.candidates_per_generation):
            m_idx = (gen * fus.candidates_per_generation + ci) % len(dirs_9)
            lam_dir = dirs_9[m_idx][1]
            if f0_cur and rng_ec.random() < 0.20:
                p1 = f0_cur[int(rng_ec.integers(0, len(f0_cur)))]
                parent_source_counts["pareto_archive"] += 1
            else:
                p1 = incumbents[m_idx]
                parent_source_counts["moead_incumbent"] += 1

            # Choose ONE single Block & apply atomic 2-step Capacity Reallocation
            ell = int(rng_ec.integers(0, n_l))
            n_realloc = int(rng_ec.choice(fus.reclaim_slots_choices))
            realloc_hist[str(n_realloc)] = realloc_hist.get(str(n_realloc), 0) + 1

            ni, nv, mut_stats = reallocate_layer_capacity_plan(
                p1["plans"][ell],
                layer_packs[ell],
                k_student=fus.student_width,
                n_reallocations=n_realloc,
                sphere_temp_tau=fus.sphere_temp_tau,
                sphere_explore_eps=fus.sphere_explore_eps,
                rng=rng_ec,
            )

            plans = list(p1["plans"])
            plans[ell] = (ni, nv)

            # Exact single-block RW rebuild Build(P) (dynamic group medoids + 3072x3072 Cholesky)
            # & exact post-LN layer error; the other 11 unmodified layers reuse valid cached features.
            params_ell = calib_cache.solve_trust_region_cholesky_parameters(
                ell,
                layer_packs[ell],
                student_dicts[ell],
                ni,
                nv,
                None,
                cos_power=fus.read_gate_cos_power,
                eta=fus.trust_region_eta,
                ridge_lambda=fus.cholesky_ridge_lambda,
                use_dynamic_group_medoids=True,
            )
            scache = list(p1["surr_cache"])
            scache[ell] = post_ln_eval.layer_error(ell, params_ell)
            feat = np.asarray([x for tup in scache for x in tup], dtype=np.float64)

            pred_400 = ridge.predict(feat)
            pred_g = tchebycheff_scalarize(normalize_loss_vector(pred_400, ref_scale), lam_dir, ideal)
            par_g = tchebycheff_scalarize(normalize_loss_vector(p1["val_loss_400"], ref_scale), lam_dir, ideal)
            cands.append({
                "id": f"G{gen}_C{ci:03d}",
                "origin": "capacity_reallocation",
                "target_dir": m_idx,
                "parent_id": p1["id"],
                "plans": plans,
                "surr_feat": feat,
                "surr_cache": scache,
                "surr_pred_400": pred_400,
                "pred_g": pred_g,
                "parent_g": par_g,
                "pred_improve": par_g - pred_g,
                "mutated_block": ell,
                "n_reallocations": int(mut_stats["reallocations_done"]),
                "atoms_moved": int(mut_stats["atoms_moved_total"]),
                "max_slot_load_ratio": float(mut_stats["max_slot_load_ratio"]),
                "real_evaluated": False,
            })

        total_screened += len(cands)
        cands_sorted = sorted(cands, key=lambda x: x["pred_improve"], reverse=True)
        chosen: List[Dict[str, Any]] = []
        used_dirs = set()
        n_real_gen = int(fus.evaluated_offspring_per_generation)
        for c in cands_sorted:
            sig = transport_plan_signature(c["plans"])
            if sig in seen_sigs or c["target_dir"] in used_dirs:
                continue
            chosen.append(c)
            used_dirs.add(c["target_dir"])
            seen_sigs.add(sig)
            if len(chosen) >= n_real_gen:
                break
        if len(chosen) < n_real_gen:
            for c in cands_sorted:
                sig = transport_plan_signature(c["plans"])
                if c in chosen or sig in seen_sigs:
                    continue
                chosen.append(c)
                seen_sigs.add(sig)
                if len(chosen) >= n_real_gen:
                    break
        screen_dt = time.time() - tg
        print(
            f"[stage4-ec gen {gen}/{fus.evolution_generations}] screened {len(cands)} "
            f"({1000.0 * screen_dt / max(len(cands), 1):.1f} ms/cand, parents={parent_source_counts}, reallocs={realloc_hist}) "
            f"in {screen_dt:.1f}s -> real {q_steps}-step eval: {[c['id'] for c in chosen]}",
            flush=True,
        )

        gen_recs = []
        for ch in chosen:
            _evaluate_individual_real_q(ch, ch["id"])
            ec_archive.append(ch)
            ideal = _compute_ideal_q(ec_archive, ref_scale, eps=1e-4)
            replaced = []
            ch_nl = normalize_loss_vector(ch["val_loss_400"], ref_scale)
            for mi, (_sn, lv) in enumerate(dirs_9):
                if tchebycheff_scalarize(ch_nl, lv, ideal) < tchebycheff_scalarize(
                    normalize_loss_vector(incumbents[mi]["val_loss_400"], ref_scale), lv, ideal
                ):
                    incumbents[mi] = ch
                    replaced.append(mi)
            gen_recs.append({
                "id": ch["id"],
                "origin": ch["origin"],
                "parent_id": ch["parent_id"],
                "target_dir": ch["target_dir"],
                "mutated_block": ch["mutated_block"],
                "n_reallocations": ch["n_reallocations"],
                "atoms_moved": ch["atoms_moved"],
                "max_slot_load_ratio": ch["max_slot_load_ratio"],
                "plan_sha256": ch.get("plan_sha256"),
                "screen_vs_full12_surr_diff": ch.get("screen_vs_full12_surr_diff", 0.0),
                "replaced_dirs": replaced,
                "pred_400_mean": round(float(np.mean(ch["surr_pred_400"])), 6),
                "real_400_mean": round(float(np.mean(ch["val_loss_400"])), 6),
                "val_0": ch["val_0"],
                "val_400": ch["val_400"],
                "mean_norm_L400": round(float(np.mean(ch_nl)), 6),
                "g_bal": round(tchebycheff_scalarize(ch_nl, dirs_9[0][1], ideal), 6),
                "q400_pure_s": ch["q400_pure_s"],
            })
            print(
                f"  [MOEA/D update] {ch['id']} (B{ch['mutated_block'] + 1:02d}, realloc={ch['n_reallocations']}, "
                f"replaced={replaced}) mean_L={np.mean(ch['val_loss_400']):.4f} (pred={np.mean(ch['surr_pred_400']):.4f})",
                flush=True,
            )

        loo_g = ridge.fit_and_loo_log(ec_archive, lam_reg=fus.surrogate_ridge_lambda)
        f0_idx = non_dominated_sort_min_nd([x["val_loss_400"] for x in ec_archive])[0]
        ec_history.append({
            "generation": gen,
            "screened": len(cands),
            "parent_source_counts": parent_source_counts,
            "realloc_hist": realloc_hist,
            "surrogate_loo": loo_g,
            "real_evaluated": gen_recs,
            "ideal_point": [round(float(x), 6) for x in ideal],
            "pareto_front_ids": [ec_archive[i]["id"] for i in f0_idx],
        })
        print(
            f"[surrogate gen {gen}] n={loo_g['n']} dim={loo_g.get('feat_dim')} LOO MAE={loo_g.get('loo_mae')} "
            f"meanL_rho={loo_g.get('loo_mean_loss_spearman')} pt_rho={loo_g.get('loo_per_task_spearman_mean')}",
            flush=True,
        )
        _prune_dominated_ckpts(ec_archive, incumbents, {"S00_Bal"})
        del cands
        _release_host_memory()

    ec_search_s = time.time() - t_ec
    del calib_cache, post_ln_eval
    _release_host_memory()

    # Step 3: Select Pareto representatives & seamlessly continue distillation from step 400 -> 1,000
    def _select_reps(arch: List[Dict[str, Any]], max_n: int, ensure_evolved: int = 0) -> List[Tuple[str, Dict[str, Any]]]:
        picks: List[Tuple[str, Dict[str, Any]]] = []
        seen = set()

        def _add(role: str, ind: Dict[str, Any]) -> None:
            if ind["id"] not in seen and not ind.get("ckpt_400_pruned", False):
                picks.append((role, ind))
                seen.add(ind["id"])

        valid = [x for x in arch if not x.get("ckpt_400_pruned", False)]
        _add("bal_tch", min(valid, key=lambda x: tchebycheff_scalarize(normalize_loss_vector(x["val_loss_400"], ref_scale), dirs_9[0][1], ideal)))
        _add("mean_loss", min(valid, key=lambda x: float(np.mean(normalize_loss_vector(x["val_loss_400"], ref_scale)))))
        for role, subset in [
            ("nat_scene", {"cars", "dtd", "sun397"}),
            ("sign_digit", {"gtsrb", "svhn", "mnist", "eurosat"}),
            ("hard_fine", {"cars", "resisc45", "sun397"}),
        ]:
            w = np.array([0.22 if t in subset else 0.04 for t in tasks], dtype=np.float64)
            w /= w.sum()
            _add(role, min(valid, key=lambda x: tchebycheff_scalarize(normalize_loss_vector(x["val_loss_400"], ref_scale), w, ideal)))
        if ensure_evolved > 0:
            ev = [x for x in valid if x["id"].startswith("G") and x["id"] not in seen]
            ev.sort(key=lambda x: float(np.mean(normalize_loss_vector(x["val_loss_400"], ref_scale))))
            cur_ev = sum(1 for _r, p in picks if p["id"].startswith("G"))
            for x in ev[: max(0, ensure_evolved - cur_ev)]:
                _add("ec_evolved", x)
        f0 = [valid[i] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in valid])[0]]
        while len(picks) < max_n:
            rem = [x for x in f0 if x["id"] not in seen] or [x for x in valid if x["id"] not in seen]
            if not rem:
                break
            best_x = max(
                rem,
                key=lambda x: min(
                    float(
                        np.linalg.norm(
                            np.asarray(normalize_loss_vector(x["val_loss_400"], ref_scale))
                            - np.asarray(normalize_loss_vector(p["val_loss_400"], ref_scale))
                        )
                    )
                    for _r, p in picks
                ),
            )
            _add("pareto_spread", best_x)
        return picks[:max_n]

    ot_reps = _select_reps(seeds_eval, max_n=fus.max_ot_representatives, ensure_evolved=0)
    if all(x["id"] != "S00_Bal" for _r, x in ot_reps):
        ot_reps = [("s0_bal", seeds_eval[0])] + ot_reps[: max(0, fus.max_ot_representatives - 1)]
    ec_reps = _select_reps(ec_archive, max_n=fus.max_evolved_representatives, ensure_evolved=2)
    print(f"[stage4-distill] OT-only reps: {[(r, x['id']) for r, x in ot_reps]}", flush=True)
    print(f"[stage4-distill] EC      reps: {[(r, x['id']) for r, x in ec_reps]}", flush=True)

    cont_cache: Dict[str, Dict[str, Any]] = {}
    eval_steps_rem = [s for s in (500, 600, 800, total_steps) if s > q_steps]
    if total_steps not in eval_steps_rem:
        eval_steps_rem.append(total_steps)

    def _continue_to_full(ind: Dict[str, Any], tag_lbl: str) -> Dict[str, Any]:
        cid = ind["id"]
        if cid in cont_cache:
            print(f"[cont-{total_steps}] {tag_lbl} -> reusing exact continuation of {cid}", flush=True)
            return cont_cache[cid]
        plan_sha_full = exact_transport_plan_sha256(ind["plans"], meta_full)
        fin_p = fin_dir / f"{cid}_3072_v2_step{total_steps}.pt"
        if fin_p.exists():
            ck_fin = torch.load(fin_p, map_location="cpu", weights_only=False)
            if checkpoint_matches_plan_sha256(ck_fin, plan_sha_full, total_steps):
                full_curve = ck_fin["curve"]
                tot_s = float(full_curve[-1].get("pure_kd_s", 0.0))
                del ck_fin
                res = {
                    "id": cid,
                    "origin": ind["origin"],
                    "plan_sha256": plan_sha_full,
                    "pure_kd_s": round(tot_s, 2),
                    "curve": full_curve,
                    "final_val": full_curve[-1]["val"],
                    "ckpt_1000_path": str(fin_p),
                }
                cont_cache[cid] = res
                print(f"[resume-{total_steps}] {cid} sha={plan_sha_full[:10]} loaded verified continuation", flush=True)
                return res
            print(
                f"[cache-reject-{total_steps}] {fin_p.name} missing/mismatched plan_sha256 -> recomputing from step {q_steps}",
                flush=True,
            )
            del ck_fin

        ck4 = torch.load(ind["ckpt_400_path"], map_location="cpu", weights_only=False)
        expected_q_sha = exact_transport_plan_sha256(ind["plans"], meta_q)
        if not checkpoint_matches_plan_sha256(ck4, expected_q_sha, q_steps):
            raise RuntimeError(f"Refusing to continue mismatched/legacy checkpoint: {ind['ckpt_400_path']}")
        student = build_student_vision_from_params(base_vision, ck4["rw_params"], device)
        opt = trainer.make_optimizer(student)
        load_optimizer_state_to_device(opt, ck4["opt_state"], device)
        prior_s = float(ck4["curve"][-1].get("pure_kd_s", ind["q400_pure_s"]))
        recs, tot_s = trainer.run_steps_with_efficiency(
            student,
            opt,
            q_steps,
            total_steps,
            eval_steps=eval_steps_rem,
            tag=f"{tag_lbl}:{cid}",
            log_every=200,
            prior_pure_kd_s=prior_s,
        )
        full_curve = list(ck4["curve"]) + recs
        rw_fin = extract_student_rw_cpu(student)
        atomic_torch_save(fin_p, {"plan_sha256": plan_sha_full, "rw_params": rw_fin, "curve": full_curve})
        del student, opt, ck4, rw_fin
        if device.type == "cuda":
            torch.cuda.empty_cache()
        res = {
            "id": cid,
            "origin": ind["origin"],
            "plan_sha256": plan_sha_full,
            "pure_kd_s": round(tot_s, 2),
            "curve": full_curve,
            "final_val": full_curve[-1]["val"],
            "ckpt_1000_path": str(fin_p),
        }
        cont_cache[cid] = res
        return res

    t_cont = time.time()
    ot_runs = {f"{role}:{ind['id']}": _continue_to_full(ind, "OT-v2") for role, ind in ot_reps}
    ec_runs = {f"{role}:{ind['id']}": _continue_to_full(ind, "EC-v2") for role, ind in ec_reps}
    cont_s = time.time() - t_cont

    curves_plot: Dict[str, Dict[str, Any]] = {}
    ref_rep_p = Path(reference_report_override) if reference_report_override else cfg.legacy_reference_report_path()
    if ref_rep_p is not None and ref_rep_p.exists():
        v1_rep = json.loads(ref_rep_p.read_text(encoding="utf-8"))
        for k_dst, k_src in (
            ("Plain-KD-3072", "Plain-KD"),
            ("Hybrid-OT_3072", "Hybrid-OT-KD"),
            ("Sphere-OT-v1 (S0)", "Sphere-OT-KD"),
        ):
            if k_src in v1_rep.get("runs", {}):
                curves_plot[k_dst] = v1_rep["runs"][k_src]

    s0_run = next((r for r in ot_runs.values() if r["id"] == "S00_Bal"), list(ot_runs.values())[0])
    ot_best = min(ot_runs.values(), key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    ec_best = min(ec_runs.values(), key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    curves_plot["Sphere-OT-v2 (S0)"] = s0_run
    curves_plot["MP-Sphere-OT-v2 (best)"] = ot_best
    curves_plot["Sphere-OT-EC-v2 (best)"] = ec_best
    plot_path = out_dir / "stage3_8task_k3072_v2_ec400_efficiency_curves.png"
    _plot_distillation_efficiency_curves(plot_path, tasks, curves_plot, teacher_val_acc)

    def _entry_json(ind: Dict[str, Any]) -> Dict[str, Any]:
        nl = normalize_loss_vector(ind["val_loss_400"], ref_scale)
        return {
            "id": ind["id"],
            "origin": ind["origin"],
            "real_evaluated": True,
            "val_0": ind["val_0"],
            "val_400": ind["val_400"],
            "mean_norm_L400": round(float(np.mean(nl)), 6),
            "g_bal": round(tchebycheff_scalarize(nl, dirs_9[0][1], ideal), 6),
            "q400_pure_s": ind["q400_pure_s"],
            "surr_pred_400": [round(float(x), 6) for x in ind["surr_pred_400"]] if "surr_pred_400" in ind else None,
        }

    f0_400_ot = [seeds_eval[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in seeds_eval])[0]]
    f0_400_ec = [ec_archive[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_400"] for x in ec_archive])[0]]
    ot_uniq = list({r["id"]: r for r in ot_runs.values()}.values())
    ec_uniq = list({r["id"]: r for r in ec_runs.values()}.values())
    f0_1000_ot = [ot_uniq[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ot_uniq])[0]]
    f0_1000_ec = [ec_uniq[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ec_uniq])[0]]

    pre_report = {
        "experiment": "stage4_8task_k3072_spherical_ot_ec400",
        "version_tag": eff_version,
        "tasks": list(tasks),
        "k_student": fus.student_width,
        "zero_param_ref": True,
        "tau_cap": fus.capacity_penalty_tau,
        "ot_eps": fus.sinkhorn_reg_eps,
        "top_m": fus.sparse_top_m,
        "eta": fus.trust_region_eta,
        "ridge_lambda": fus.cholesky_ridge_lambda,
        "q_steps": q_steps,
        "total_steps": total_steps,
        "batch_per_task": fus.batch_per_task,
        "total_batch_size": fus.batch_per_task * len(tasks),
        "lr_peak": fus.lr_peak,
        "seeds_built": len(all_24_seeds),
        "seeds_eval_400": len(seeds_eval),
        "total_surrogate_candidates_screened": total_screened,
        "real_ec_offspring_eval_400": fus.evolution_generations * fus.evaluated_offspring_per_generation,
        "total_real_400_evals": len(ec_archive),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "time_breakdown_s": {
            "seed24_build_s": round(seed24_s, 2),
            "seeds_20_q400_s": round(seeds_q_s, 2),
            "ec_search_and_12_q400_s": round(ec_search_s, 2),
            "continuation_600_s": round(cont_s, 2),
        },
        "repair_a_meas_summary": proj_summary,
        "seeds_24_ot_stats": [
            {
                "id": s["id"],
                "empty_slots": s["ot_empty_sum"],
                "max_load_mean": s["ot_max_load_mean"],
                "ent_mean": s["ot_ent_mean"],
                "surr_mse_mean": round(float(s["surr_feat"].mean()), 6),
            }
            for s in all_24_seeds
        ],
        "teacher_val_acc": teacher_val_acc,
        "ref_loss400_scale": [round(x, 6) for x in ref_scale],
        "final_ideal_point": [round(float(x), 6) for x in ideal],
        "moead_directions": [{"id": sid, "lambda": [round(float(v), 4) for v in lv]} for sid, lv in dirs_9],
        "moead_incumbents_final": [inc["id"] for inc in incumbents],
        "surrogate_loo_gen0": loo0,
        "seeds_q400": [_entry_json(s) for s in seeds_eval],
        "ec_archive_q400": [_entry_json(x) for x in ec_archive],
        "ot_q400_front_ids": f0_400_ot,
        "ec_q400_front_ids": f0_400_ec,
        "ot_step1000_front_ids": f0_1000_ot,
        "ec_step1000_front_ids": f0_1000_ec,
        "ec_history": ec_history,
        "runs": {
            "Multi-Pref-Sphere-OT-v2": ot_runs,
            "Sphere-OT-EC-v2": ec_runs,
        },
        "efficiency_plot": str(plot_path),
    }
    atomic_write_json(out_dir / "pre_test_v2_ec400_report.json", pre_report)
    print(f"[DONE:evolve-and-distill] total={time.time() - t_all:.1f}s -> {out_dir / 'pre_test_v2_ec400_report.json'}", flush=True)
    return pre_report


# --- 6. Offline Stage 4 Contract Self-Test ---

def run_stage4_selftest() -> Dict[str, Any]:
    """Verifies FastPAM medoid selection, capacity-balanced Sinkhorn zero-empty/row-sum=1 invariants,
    Trust-Region Cholesky determinism, bit-exact 0->4->8 distillation continuation, and 104D Ridge LOO.
    """
    configure_precision(disable_tf32=True, seed=11)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. FastPAM student medoid selection + capacity-balanced Sinkhorn OT (`empty_slots == 0`, row-sum == 1.0)
    n_e, n_l, k_s, d_m = 8, 400, 64, 16
    z_L = F.normalize(torch.randn(n_l, 64, device=dev), dim=-1)
    mu = np.random.default_rng(1).random(n_l)
    mu /= mu.sum()
    lp_syn = {
        "layer_idx": 0,
        "label": "B01",
        "tasks": TASKS_8,
        "n_experts": n_e,
        "r": torch.randn(n_l, d_m) * 0.2,
        "b": torch.zeros(n_l),
        "w": torch.randn(n_l, d_m) * 0.2,
        "c_matrix": torch.randn(n_e, d_m) * 0.01,
        "membership": np.ones((n_e, n_l), dtype=bool),
        "z": z_L.cpu(),
        "masses": np.tile(mu[None, :], (n_e, 1)),
    }
    m_canon = canonical_primitive_masses(lp_syn)
    orig_slots = (np.arange(n_l) % k_s).astype(np.int64)
    sd_fastpam = select_student_medoids_fastpam(lp_syn, orig_slots, k_student=k_s, max_swaps=16, cand_pool=128, device=dev)
    assert len(sd_fastpam["medoid_ids"]) == k_s

    med_ids = sd_fastpam["medoid_ids"]
    z_S0 = F.normalize(z_L[torch.from_numpy(med_ids).to(dev)] + 0.05 * torch.randn(k_s, 64, device=dev), dim=-1)
    sd_fastpam["z_student_meas"] = z_S0.cpu()
    idx, val, st = solve_capacity_balanced_sinkhorn_ot(z_L, z_S0, m_canon, med_ids, tau_cap=2.0, eps=0.015, top_m=4, device=dev)
    assert st["empty_slots"] == 0, f"Empty slots: {st['empty_slots']}"
    assert st["max_row_sum_err"] < 1e-4, f"Row sum err: {st['max_row_sum_err']}"

    # 2. Exact dynamic group medoid parity vs brute-force O(|A_j|^2) weighted spherical distance
    dyn_med = compute_dynamic_group_medoids(lp_syn["z"], idx, val, m_canon, k_s)
    z_u_np = F.normalize(lp_syn["z"].float(), dim=-1).numpy().astype(np.float64)
    for j in range(k_s):
        atoms_j, weights_j = [], []
        for c in range(idx.shape[1]):
            rows = np.flatnonzero((idx[:, c] == j) & (val[:, c] > 0.0))
            for i_r in rows.tolist():
                atoms_j.append(i_r)
                weights_j.append(m_canon[i_r] * float(val[i_r, c]))
        za = z_u_np[atoms_j]
        wa = np.asarray(weights_j, dtype=np.float64)
        dmat = 1.0 - np.clip(za @ za.T, -1.0, 1.0)
        objs = dmat @ wa
        order = np.lexsort((np.asarray(atoms_j), -wa, objs))
        assert int(dyn_med[j]) == int(atoms_j[order[0]]), f"Dynamic medoid mismatch at slot {j}"

    # 3. Capacity-Reallocation mutation constraints (1-move & 8-move) + read-gate reference tracking
    rng_mut = np.random.default_rng(7)
    idx_m1, val_m1, st_m1 = reallocate_layer_capacity_plan(
        (idx, val), lp_syn, k_student=k_s, n_reallocations=1, sphere_temp_tau=0.02, sphere_explore_eps=0.20, rng=rng_mut
    )
    idx_m8, val_m8, st_m8 = reallocate_layer_capacity_plan(
        (idx, val), lp_syn, k_student=k_s, n_reallocations=8, sphere_temp_tau=0.02, sphere_explore_eps=0.20, rng=rng_mut
    )
    for st_chk in (st_m1, st_m8):
        assert st_chk["empty_slots"] == 0, f"Empty slots after reallocation: {st_chk}"
        assert st_chk["max_mass_err"] < 1e-6, f"Mass conservation error: {st_chk}"
        assert st_chk["max_row_nnz"] <= 4, f"Row sparsity exceeded: {st_chk}"
    # Verify reassigned slot's synthesized read gate shifts cleanly with dynamic group medoids
    r_before, _b_before = compute_sign_consistent_read_gates(lp_syn, sd_fastpam, idx, val, None, use_dynamic_group_medoids=True, device=dev)
    r_after, _b_after = compute_sign_consistent_read_gates(lp_syn, sd_fastpam, idx_m8, val_m8, None, use_dynamic_group_medoids=True, device=dev)
    max_r_shift = float((r_after - r_before).abs().max().item())
    assert max_r_shift > 1e-4, f"Expected dynamic read gates to change after capacity reallocation, got {max_r_shift}"

    # 3b. Adversarial strict pre-normalization checks (NaN, Inf, negative weight, OOB index, unnormalized row)
    bad_cases = []
    v_nan = val.copy(); v_nan[0, 0] = np.nan
    bad_cases.append(("nan_weight", idx, v_nan))
    v_inf = val.copy(); v_inf[0, 0] = np.inf
    bad_cases.append(("inf_weight", idx, v_inf))
    v_neg = val.copy(); v_neg[0, 0] = -1e-4; v_neg[0, 1] += 1e-4
    bad_cases.append(("neg_weight", idx, v_neg))
    i_neg = idx.copy(); i_neg[0, 0] = -1
    bad_cases.append(("neg_index", i_neg, val))
    i_oob = idx.copy(); i_oob[0, 0] = k_s
    bad_cases.append(("oob_index", i_oob, val))
    v_unnorm = val.copy(); v_unnorm[0] *= 0.5
    bad_cases.append(("unnormalized_row", idx, v_unnorm))
    for cname, b_idx, b_val in bad_cases:
        raised = False
        try:
            canonicalize_and_verify_transport_plan(b_idx, b_val, m_canon, k_s, max_nnz=4)
        except (ValueError, AssertionError):
            raised = True
        assert raised, f"Adversarial case '{cname}' was NOT rejected!"

    # 3c. Exact SHA-256 checkpoint cache-isolation guard
    sha_orig = exact_transport_plan_sha256([(idx, val)], {"target_step": 400})
    sha_mut = exact_transport_plan_sha256([(idx_m8, val_m8)], {"target_step": 400})
    assert sha_orig != sha_mut
    fake_curve = [{"step": 400, "val": {}}]
    assert not checkpoint_matches_plan_sha256({"curve": fake_curve}, sha_orig, 400)
    assert not checkpoint_matches_plan_sha256({"plan_sha256": sha_mut, "curve": fake_curve}, sha_orig, 400)
    assert checkpoint_matches_plan_sha256({"plan_sha256": sha_orig, "curve": fake_curve}, sha_orig, 400)

    # 4. Trust-Region Joint Cholesky determinism + single-block exact surrogate cache parity
    cp_syn = {
        "env": np.repeat(np.arange(n_e), 2),
        "layers": [
            {
                "h": torch.randn(16, 8, d_m),
                "full": torch.randn(16, 8, d_m),
                "ln_weight": torch.ones(d_m),
                "ln_bias": torch.zeros(d_m),
                "ln_eps": 1e-5,
            }
        ],
    }
    cc = CalibrationTargetCache([lp_syn], cp_syn, dev)
    p1 = cc.solve_trust_region_cholesky_parameters(0, lp_syn, sd_fastpam, idx, val, None, use_dynamic_group_medoids=True)
    p2 = cc.solve_trust_region_cholesky_parameters(0, lp_syn, sd_fastpam, idx, val, None, use_dynamic_group_medoids=True)
    det_diff = float(max((p1[k] - p2[k]).abs().max().item() for k in ("r", "b1", "w", "b2")))
    assert det_diff < 1e-5, f"Cholesky init non-deterministic: {det_diff}"

    ev = LayerwisePostLNErrorEvaluator([lp_syn], cp_syn, dev)
    p_mut = cc.solve_trust_region_cholesky_parameters(0, lp_syn, sd_fastpam, idx_m8, val_m8, None, use_dynamic_group_medoids=True)
    err_single = ev.layer_error(0, p_mut)
    feat_full, _sc_full = ev.feature_vector([p_mut])
    surr_parity = float(np.max(np.abs(np.asarray(err_single) - feat_full)))
    assert surr_parity < 1e-6, f"Single-block surrogate cache mismatch: {surr_parity}"

    # 5. ConcatMultiTaskDistillationTrainer bit-exact 0->4 + restore + 4->8 == uninterrupted 0->8
    class _Out:
        def __init__(self, x: torch.Tensor) -> None:
            self.pooler_output = x

    class _TinyVis(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(16, 16)

        def forward(self, pixel_values: torch.Tensor) -> _Out:
            return _Out(F.gelu(self.fc(pixel_values)))

    tiny_caches = {
        t: {
            "train_pixels": torch.randn(16, 16),
            "train_teacher_embeds": F.normalize(torch.randn(16, 8), dim=-1),
            "val_pixels": torch.randn(8, 16),
            "val_teacher_embeds": F.normalize(torch.randn(8, 8), dim=-1),
            "val_labels": torch.randint(0, 4, (8,)),
        }
        for t in TASKS_8
    }
    tr = ConcatMultiTaskDistillationTrainer(
        TASKS_8,
        tiny_caches,
        torch.randn(8, 16),
        {t: torch.randn(4, 8) for t in TASKS_8},
        10.0,
        dev,
        total_steps=8,
        batch_per_task=2,
        warmup_steps=2,
        seed=99,
    )
    m_full = _TinyVis().to(dev)
    m_split = copy.deepcopy(m_full).to(dev)
    tr.run_steps_with_efficiency(m_full, tr.make_optimizer(m_full), 0, 8)

    opt_a = tr.make_optimizer(m_split)
    tr.run_steps_with_efficiency(m_split, opt_a, 0, 4)
    saved_w = {k: v.detach().cpu().clone() for k, v in m_split.state_dict().items()}
    saved_o = optimizer_state_to_cpu(opt_a)

    m_cont = _TinyVis().to(dev)
    m_cont.load_state_dict({k: v.to(dev) for k, v in saved_w.items()})
    opt_b = tr.make_optimizer(m_cont)
    load_optimizer_state_to_device(opt_b, saved_o, dev)
    tr.run_steps_with_efficiency(m_cont, opt_b, 4, 8)
    cont_diff = float(max((a - b).abs().max().item() for a, b in zip(m_full.parameters(), m_cont.parameters())))
    assert cont_diff < 1e-6, f"Continuation parity error: {cont_diff}"

    # 6. Pure 96D OnlineRidgeDistillationSurrogate Leave-One-Out CV
    rig = OnlineRidgeDistillationSurrogate(n_e=8)
    syn_arch = [
        {"surr_feat": np.random.default_rng(i).random(96), "val_loss_400": np.random.default_rng(100 + i).random(8)}
        for i in range(12)
    ]
    loo = rig.fit_and_loo_log(syn_arch)
    assert loo.get("feat_dim") == 96 and "loo_mae" in loo

    res = {
        "status": "PASS",
        "device": str(dev),
        "fastpam_medoids": len(med_ids),
        "sinkhorn_empty_slots": st["empty_slots"],
        "dynamic_medoid_brute_force_parity": "EXACT",
        "realloc_1_and_8_max_mass_err": max(st_m1["max_mass_err"], st_m8["max_mass_err"]),
        "adversarial_validation_cases_rejected": len(bad_cases),
        "checkpoint_sha256_isolation": "PASS",
        "realloc_dynamic_read_gate_shift": round(max_r_shift, 6),
        "cholesky_determinism_diff": det_diff,
        "single_block_surrogate_parity": surr_parity,
        "distill_continuation_diff": cont_diff,
        "ridge_96d_loo": "PASS",
    }
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res
