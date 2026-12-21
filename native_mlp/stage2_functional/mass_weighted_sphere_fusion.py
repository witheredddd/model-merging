"""Mass-weighted spherical OT distortion fusion (frozen F5 Encoder, no retraining).

Separates functional direction z_i on S^63 from training-only functional mass m_i:
    mu_e = sum_i m_{e,i} delta_{z_i},   m_i = 0.5 * (m_{0,i} + m_{1,i})

Exact pair distortion for merging (i, j) into one unit-sphere slot u*:
    C_ij = min_{||u||=1} [ m_i (1 - z_i^T u) + m_j (1 - z_j^T u) ]
         = m_i + m_j - || m_i z_i + m_j z_j ||_2

Zero hyperparameters, zero artificial energy thresholds, zero Rank-1 cost.
Compares 8 arms under identical 256->171 capacity, training images, RW distiller,
and blind evaluation images:
  - A_trained_sphere_mass : trained F5 coordinates + training-only mass
  - B_step0_sphere_mass   : untrained step-0 coordinates + training-only mass
  - C_mass_only           : exact orthogonal specialization (z_i^T z_j = 0):
                            m_i + m_j - sqrt(m_i^2 + m_j^2)
  - D_random_seed{0..4}   : 5 fixed random seeds (seed0 matches fusion-f5)
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import direct_functional_f5 as f5
from . import direct_functional_stl as stl
from .data import screen_active


def weighted_sphere_pair_cost(z: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Exact closed-form weighted spherical distortion C_ij = m_i + m_j - ||m_i z_i + m_j z_j||_2.

    Uses the cancellation-free algebraic identity:
        m_i + m_j - ||v|| = 2 m_i m_j (1 - z_i^T z_j) / (m_i + m_j + ||v||)
    """
    zf = np.asarray(z, dtype=np.float64)
    m = np.asarray(mass, dtype=np.float64)
    if zf.ndim != 2 or m.ndim != 1 or len(zf) != len(m):
        raise ValueError("shape mismatch between z and mass")
    if not np.isfinite(zf).all() or not np.allclose(np.linalg.norm(zf, axis=1), 1.0, atol=1e-5):
        raise ValueError("z rows must be finite unit vectors")
    if not np.isfinite(m).all() or (m < 0).any() or m.sum() <= 0:
        raise ValueError("mass must be finite, nonnegative, and have positive sum")
    cos_ij = np.clip(zf @ zf.T, -1.0, 1.0)
    msum = m[:, None] + m[None, :]
    mprod = m[:, None] * m[None, :]
    norm_sq = np.maximum(m[:, None] ** 2 + m[None, :] ** 2 + 2.0 * mprod * cos_ij, 0.0)
    norm_v = np.sqrt(norm_sq)
    denom = msum + norm_v
    cost = np.where(denom > 0.0, 2.0 * mprod * (1.0 - cos_ij) / np.where(denom > 0.0, denom, 1.0), 0.0)
    np.fill_diagonal(cost, 0.0)
    return 0.5 * (cost + cost.T)


def mass_only_pair_cost(mass: np.ndarray) -> np.ndarray:
    """Exact orthogonal specialization (z_i^T z_j == 0): C_ij = m_i + m_j - sqrt(m_i^2 + m_j^2)."""
    m = np.asarray(mass, dtype=np.float64)
    if m.ndim != 1 or not np.isfinite(m).all() or (m < 0).any() or m.sum() <= 0:
        raise ValueError("mass must be finite, nonnegative, and have positive sum")
    msum = m[:, None] + m[None, :]
    norm_v = np.hypot(m[:, None], m[None, :])
    denom = msum + norm_v
    cost = np.where(denom > 0.0, 2.0 * (m[:, None] * m[None, :]) / np.where(denom > 0.0, denom, 1.0), 0.0)
    np.fill_diagonal(cost, 0.0)
    return 0.5 * (cost + cost.T)


@torch.no_grad()
def compute_training_functional_mass(
    h_tr: torch.Tensor,
    full_tr: torch.Tensor,
    env_tr: torch.Tensor,
    r_t: torch.Tensor,
    b_t: torch.Tensor,
    w_t: torch.Tensor,
    mask_t: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
) -> dict:
    """Compute per-expert normalized OT masses m_{0,i}, m_{1,i} and combined m_i strictly from train_ctx."""
    d = h_tr.shape[-1]
    lw_f, lb_f = ln_weight.float(), ln_bias.float()
    ln_f = F.layer_norm(full_tr.float(), (d,), lw_f, lb_f, ln_eps)
    env_l = env_tr.long()
    g = f5.quick_gelu(torch.einsum("std,nd->nst", h_tr.float(), r_t.float()) + b_t.float()[:, None, None])
    g = g * mask_t[env_l].T.float()[:, :, None]

    n_t = r_t.shape[0]
    energies = np.zeros((n_t, 2), dtype=np.float64)
    for i0 in range(0, n_t, 16):
        i1 = min(i0 + 16, n_t)
        ec = g[i0:i1, ..., None] * w_t.float()[i0:i1, None, None, :]
        sd = ln_f[None] - F.layer_norm(full_tr.float()[None] - ec, (d,), lw_f, lb_f, ln_eps)
        for e in (0, 1):
            energies[i0:i1, e] = sd[:, env_l == e].square().sum(dim=(1, 2, 3)).double().cpu().numpy()

    env_totals = energies.sum(axis=0)
    if (env_totals <= 0).any():
        raise RuntimeError(f"Zero total training energy in an expert: {env_totals}")
    m_env = energies / env_totals[None, :]
    m_comb = 0.5 * (m_env[:, 0] + m_env[:, 1])
    return {
        "m0": m_env[:, 0],
        "m1": m_env[:, 1],
        "m": m_comb,
        "energies_tr": energies,
        "env_totals_tr": env_totals,
    }


def _pair_type(ka: int, kb: int) -> str:
    s = tuple(sorted((int(ka), int(kb))))
    return {
        (0, 0): "shared_shared",
        (1, 1): "intra_cars",
        (2, 2): "intra_mnist",
        (1, 2): "cross_private",
        (0, 1): "shared_cars",
        (0, 2): "shared_mnist",
    }[s]


def _exhaustive_min_matching(cost: np.ndarray, k: int) -> float:
    n = len(cost)
    need = n - k
    best = float("inf")
    for verts in itertools.combinations(range(n), 2 * need):
        v0 = verts[0]
        def _rec(rem: tuple[int, ...]) -> float:
            if not rem:
                return 0.0
            a = rem[0]
            b_best = float("inf")
            for idx in range(1, len(rem)):
                b = rem[idx]
                rest = rem[1:idx] + rem[idx + 1 :]
                b_best = min(b_best, float(cost[a, b]) + _rec(rest))
            return b_best
        best = min(best, _rec(verts))
    return best


def run_selftest() -> None:
    rng = np.random.default_rng(7)
    n, d = 12, 64
    z = rng.normal(size=(n, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    m = np.exp(rng.normal(scale=1.5, size=n))
    m /= m.sum()

    # 1. Closed-form vs direct minimization at u* = (m_i z_i + m_j z_j)/||...||
    c_closed = weighted_sphere_pair_cost(z, m)
    c_raw = m[:, None] + m[None, :] - np.linalg.norm(
        (m[:, None] * z)[:, None, :] + (m[:, None] * z)[None, :, :], axis=-1
    )
    np.fill_diagonal(c_raw, 0.0)
    raw_err = float(np.max(np.abs(c_closed - c_raw)))
    assert raw_err < 1e-12, f"closed vs raw mismatch: {raw_err}"

    max_u_err = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            v = m[i] * z[i] + m[j] * z[j]
            u_star = v / np.linalg.norm(v)
            direct = m[i] * (1.0 - float(z[i] @ u_star)) + m[j] * (1.0 - float(z[j] @ u_star))
            max_u_err = max(max_u_err, abs(direct - c_closed[i, j]))
            # Verify random perturbations of u* strictly increase distortion
            for _ in range(5):
                du = rng.normal(size=d) * 0.1
                u_pert = u_star + du
                u_pert /= np.linalg.norm(u_pert)
                val_p = m[i] * (1.0 - float(z[i] @ u_pert)) + m[j] * (1.0 - float(z[j] @ u_pert))
                assert val_p >= direct - 1e-12
    assert max_u_err < 1e-12, f"direct u* mismatch: {max_u_err}"

    # 2. Mass-only matches exact orthogonal specialization of weighted_sphere_pair_cost
    eye_z = np.eye(n, dtype=np.float64)
    c_orth = weighted_sphere_pair_cost(eye_z, m)
    c_mass = mass_only_pair_cost(m)
    orth_err = float(np.max(np.abs(c_orth - c_mass)))
    assert orth_err < 1e-12, f"orth vs mass_only mismatch: {orth_err}"

    # 3. N=8 -> K=5 MILP vs exhaustive enumeration:
    #    (0, 1) are high-mass identical twins (C_A = 0), 2 is a high-mass unique atom,
    #    3..7 are low-mass mutually orthogonal atoms.
    z8 = np.eye(8, dtype=np.float64)
    z8[1] = z8[0]
    m8 = np.array([0.20, 0.20, 0.45, 0.03, 0.03, 0.03, 0.03, 0.03], dtype=np.float64)
    ca = weighted_sphere_pair_cost(z8, m8)
    cc = mass_only_pair_cost(m8)
    ga = stl.exact_cost_matching(ca, 5)
    gc = stl.exact_cost_matching(cc, 5)
    opt_a = _exhaustive_min_matching(ca, 5)
    opt_c = _exhaustive_min_matching(cc, 5)
    sum_a = sum(float(ca[i, j]) for i, j in ga if i != j)
    sum_c = sum(float(cc[i, j]) for i, j in gc if i != j)
    assert abs(sum_a - opt_a) < 1e-12 and abs(sum_c - opt_c) < 1e-12
    assert (0, 1) in ga and (2, 2) in ga, f"Arm A should merge twins (0,1) and protect atom 2: {ga}"
    assert (0, 1) not in gc and (2, 2) in gc, f"Arm C should not merge high-mass twins (0,1) and must protect atom 2: {gc}"
    assert sum_a < sum_c, f"Arm A distortion should be strictly below Arm C: {sum_a} vs {sum_c}"

    print(json.dumps({
        "status": "PASS",
        "closed_vs_raw_max_err": raw_err,
        "closed_vs_u_star_max_err": max_u_err,
        "mass_only_vs_orth_max_err": orth_err,
        "n8_arm_A_groups": ga,
        "n8_arm_C_groups": gc,
        "n8_arm_A_milp_vs_exhaustive_err": abs(sum_a - opt_a),
        "n8_arm_C_milp_vs_exhaustive_err": abs(sum_c - opt_c),
    }, indent=2), flush=True)


def run_fusion(cli) -> Path:
    source = Path(cli.source)
    output = Path(cli.output)
    output.mkdir(parents=True, exist_ok=False)

    saved_cfg = json.loads((source / "config.json").read_text())
    args = argparse.Namespace(**saved_cfg)
    for key in ("device", "students", "fit_images", "eval_images", "fit_steps", "fit_lr", "fit_chunk", "eval_batch"):
        setattr(args, key, getattr(cli, key))
    args.source = str(source)
    args.output = str(output)
    f5._save_json(output / "config.json", vars(args))

    # Reproduce exact Stage-1 capture, atom splits, and provenance from F5
    data, splits = stl.setup(args, output, legacy=True)
    expected = json.loads((source / "splits.json").read_text())
    rebuilt = json.loads((output / "splits.json").read_text())
    for k in ("splits_global_ids", "threshold"):
        if expected[k] != rebuilt[k]:
            raise RuntimeError(f"F5 checkpoint reconstruction mismatch: {k}")
    for k in ("physical_image_records", "dictionary_ckpt", "layer", "tasks"):
        if expected["provenance"][k] != rebuilt["provenance"][k]:
            raise RuntimeError(f"F5 provenance mismatch: {k}")

    # Load frozen F5 encoder and untrained step-0 control (zero retraining!)
    enc = f5.DirectFunctionEncoder(
        d_model=data.r.shape[-1], tokens=data.parts["train"].h.shape[1],
        key_dim=args.key_dim, n_queries=args.n_queries, set_width=args.set_width,
        sphere_dim=64, set_heads=8, delta_gain=args.delta_gain,
    ).to(data.device)
    enc0 = copy.deepcopy(enc)
    enc.load_state_dict(torch.load(source / "best_trained.pt", map_location=data.device, weights_only=True)["state_dict"])
    enc0.load_state_dict(torch.load(source / "untrained_step0_encoder.pt", map_location=data.device, weights_only=True)["state_dict"])

    for name in ("test_ctx", "test_qry"):
        screen_active(data, name, args.screen_images, args.screen_atoms)

    kt, zt, _, _ = stl.encode_views(enc, data, "test_ctx", splits["unseen"], args.context, args.seed + 111, args.eval_batch, legacy=True)
    k0, z0, _, _ = stl.encode_views(enc0, data, "test_ctx", splits["unseen"], args.context, args.seed + 111, args.eval_batch, legacy=True)
    if not np.array_equal(kt, k0):
        raise RuntimeError("trained/step0 eligibility mismatch")
    atoms = kt
    n = len(atoms)
    k_students = math.ceil(2 * n / 3) if args.students == 0 else args.students
    gids = data.atom_ids[atoms]
    kinds = data.kind[atoms]

    # Exact same physical training/evaluation images as fusion-f5 (args.seed + 802)
    records = [r for rs in data.provenance["physical_image_records"].values() for r in rs]
    image_env = np.array([data.provenance["tasks"].index(r[0]) for r in records])
    rng = np.random.default_rng(args.seed + 802)

    def _rows(part: str, per_env: int):
        p = data.parts[part]
        rr = []
        for e in (0, 1):
            candidates = np.flatnonzero((p.env == e) & (image_env[p.image] == e))
            if len(candidates) < per_env:
                raise ValueError(f"{part}: env {e} has {len(candidates)} < {per_env} images")
            rr.extend(rng.choice(candidates, per_env, replace=False).tolist())
        ix = np.asarray(sorted(rr), dtype=np.int64)
        ix_t = torch.from_numpy(ix)
        return (
            p.h[ix_t].to(data.device),
            p.full[ix_t].to(data.device),
            torch.as_tensor(p.env[ix], device=data.device),
            p.image[ix],
        )

    htr, ftr, etr, itr = _rows("train_ctx", args.fit_images)
    hev, fev, eev, iev = _rows("test_qry", args.eval_images)
    if set(itr) & set(iev) or set(data.parts["test_ctx"].image) & (set(itr) | set(iev)):
        raise RuntimeError("grouping, RW fit, and blind-test physical images overlap")

    ix_a = torch.as_tensor(atoms, device=data.device)
    rt, bt, wt = data.r[ix_a], data.b[ix_a], data.w[ix_a]
    mask = torch.as_tensor(data.membership[:, atoms], device=data.device)

    # Compute training-only functional mass m_i strictly on train_ctx (never val/test!)
    mass_info = compute_training_functional_mass(
        htr, ftr, etr, rt, bt, wt, mask, data.ln_weight, data.ln_bias, data.ln_eps
    )
    m0, m1, m = mass_info["m0"], mass_info["m1"], mass_info["m"]
    print(
        f"[mass_tr] N={n} zeros={int((m == 0).sum())} min={m.min():.3e} med={np.median(m):.3e} max={m.max():.4f} sum={m.sum():.6f}",
        flush=True,
    )

    zt_np = zt.cpu().numpy().astype(np.float64)
    z0_np = z0.cpu().numpy().astype(np.float64)
    cost_a = weighted_sphere_pair_cost(zt_np, m)
    cost_b = weighted_sphere_pair_cost(z0_np, m)
    cost_c = mass_only_pair_cost(m)

    t_milp = time.time()
    arms = {
        "A_trained_sphere_mass": stl.exact_cost_matching(cost_a, k_students),
        "B_step0_sphere_mass": stl.exact_cost_matching(cost_b, k_students),
        "C_mass_only": stl.exact_cost_matching(cost_c, k_students),
    }
    for s in range(5):
        arms[f"D_random_seed{s}"] = stl.random_groups(n, k_students, np.random.default_rng(args.seed + 801 + s))
    print(f"[milp] all 3 certified optimal matchings + 5 random seeds done in {time.time() - t_milp:.2f}s", flush=True)

    # Persist complete grouping plan and training masses BEFORE fitting ANY RW parameters
    plan = {
        "n_teachers": int(n),
        "n_students": int(k_students),
        "n_pairs": int(n - k_students),
        "mass_definition": "m_i = 0.5*(m_{0,i} + m_{1,i}), m_{e,i} = E_{e,i}^{train_ctx} / sum_k E_{e,k}^{train_ctx}",
        "grouping_before_fit": True,
        "teacher_global_atom_ids": gids.tolist(),
        "teacher_kinds": kinds.tolist(),
        "mass_m0": m0.tolist(),
        "mass_m1": m1.tolist(),
        "mass_combined": m.tolist(),
        "env_totals_tr": mass_info["env_totals_tr"].tolist(),
        "fit_physical_ids": itr.tolist(),
        "blind_physical_ids": iev.tolist(),
        "groups": {
            aname: [[int(gids[i])] if i == j else [int(gids[i]), int(gids[j])] for i, j in grps]
            for aname, grps in arms.items()
        },
    }
    f5._save_json(output / "mass_ot_grouping_plan.json", plan)

    # Deduplicated exact native RW distillation (+ singletons for uncompressed reference)
    singletons = [(i, i) for i in range(n)]
    all_groups = sorted(set(singletons) | {g for grps in arms.values() for g in grps})
    g_idx = {g: idx for idx, g in enumerate(all_groups)}
    print(f"[fit] fitting {len(all_groups)} unique groups (incl. {n} singletons) on train_ctx", flush=True)
    t_fit = time.time()
    fit = f5._fit_student_groups_rank1(
        htr, ftr, etr, rt, bt, wt, mask, all_groups,
        data.ln_weight, data.ln_bias, data.ln_eps,
        steps=args.fit_steps, lr=args.fit_lr, chunk_size=args.fit_chunk,
        seed=args.seed, optimize=True,
    )
    print(f"[fit] done in {time.time() - t_fit:.1f}s", flush=True)

    tail = f5.ExpertTailEvaluator(args, data, data.device)
    logits = {e: tail.logits_from_b10(e, fev[eev == e]) for e in (0, 1)}

    # Reference baselines on the exact same 256-atom unseen pool
    zero_res = f5._eval_assembly_on_test_qry(
        tail, hev, fev, eev, iev, rt, bt, wt, mask,
        data.ln_weight, data.ln_bias, data.ln_eps, None, None, None, logits,
    )
    sing_idx = torch.as_tensor([g_idx[g] for g in singletons], device=data.device)
    uncomp_res = f5._eval_assembly_on_test_qry(
        tail, hev, fev, eev, iev, rt, bt, wt, mask,
        data.ln_weight, data.ln_bias, data.ln_eps,
        fit["r"][sing_idx], fit["b"][sing_idx], fit["w"][sing_idx], logits,
    )
    fixed_energy = [zero_res["by_environment"][str(e)]["teacher_energy"] for e in (0, 1)]

    # Post-hoc D_func audit ONLY (never read during mass or grouping!)
    npz_path = source / "neighbor_matrices_test_unseen.npz"
    npz = np.load(npz_path, allow_pickle=False)
    assert np.array_equal(npz["atom_ids"], gids), "NPZ atom_ids mismatch"
    df_mat = npz["d_func"]
    v_mat = npz["valid_bidir"]

    # Also evaluate exact single-pair errors on test_qry for post-hoc type breakdown
    cost_maps = {
        "A_trained_sphere_mass": cost_a,
        "B_step0_sphere_mass": cost_b,
        "C_mass_only": cost_c,
    }
    pair_list_unique = [g for g in all_groups if g[0] != g[1]]
    pair_slot_indices = [g_idx[g] for g in pair_list_unique]
    pair_ev_costs_arr, _ = f5._eval_group_costs_on_partition(
        hev, fev, eev, rt, bt, wt, mask, pair_list_unique,
        fit["r"][pair_slot_indices], fit["b"][pair_slot_indices], fit["w"][pair_slot_indices],
        data.ln_weight, data.ln_bias, data.ln_eps, chunk_size=16,
    )
    pair_ev_cost_map = {g: float(pair_ev_costs_arr[idx]) for idx, g in enumerate(pair_list_unique)}

    measured = {}
    for aname, grps in arms.items():
        j = torch.as_tensor([g_idx[g] for g in grps], device=data.device)
        res = f5._eval_assembly_on_test_qry(
            tail, hev, fev, eev, iev, rt, bt, wt, mask,
            data.ln_weight, data.ln_bias, data.ln_eps,
            fit["r"][j], fit["b"][j], fit["w"][j], logits,
        )
        en = [res["by_environment"][str(e)]["teacher_energy"] for e in (0, 1)]
        if en != fixed_energy:
            raise AssertionError("fixed teacher denominator changed across arms")

        merged = [(i, k) for i, k in grps if i != k]
        sings = [i for i, k in grps if i == k]
        evidenced = [(i, k) for i, k in merged if v_mat[i, k]]
        type_counts: dict[str, int] = {}
        cost_by_type: dict[str, float] = {}
        for i, k in merged:
            pt = _pair_type(kinds[i], kinds[k])
            type_counts[pt] = type_counts.get(pt, 0) + 1
            cost_by_type[pt] = cost_by_type.get(pt, 0.0) + pair_ev_cost_map[(i, k)]
        twins = [
            [int(gids[i]), int(gids[k]), round(float(df_mat[i, k]), 5), round(pair_ev_cost_map[(i, k)], 6)]
            for i, k in evidenced if df_mat[i, k] < 0.9
        ]
        c_mat = cost_maps.get(aname)
        res.update({
            "n_cross_private_pairs": int(sum(int({int(kinds[i]), int(kinds[k])} == {1, 2}) for i, k in merged)),
            "paired_train_mass_frac": round(float(sum(m[i] + m[k] for i, k in merged)), 6),
            "singleton_train_mass_frac": round(float(sum(m[i] for i in sings)), 6),
            "atom_4961_singleton": bool(any(int(gids[i]) == 4961 for i in sings)),
            "ot_distortion_sum_A": round(float(sum(cost_a[i, k] for i, k in merged)), 6),
            "ot_distortion_sum_B": round(float(sum(cost_b[i, k] for i, k in merged)), 6),
            "ot_distortion_sum_C": round(float(sum(cost_c[i, k] for i, k in merged)), 6),
            "own_ot_distortion_sum": round(float(sum(c_mat[i, k] for i, k in merged)), 6) if c_mat is not None else None,
            "mean_trained_pair_cos": round(float(np.mean([float(zt_np[i] @ zt_np[k]) for i, k in merged])), 5),
            "mean_step0_pair_cos": round(float(np.mean([float(z0_np[i] @ z0_np[k]) for i, k in merged])), 5),
            "fit_initial_sum": round(float(fit["loss_start_per_group"][[g_idx[g] for g in grps]].sum()), 6),
            "fit_final_sum": round(float(fit["loss_last_per_group"][[g_idx[g] for g in grps]].sum()), 6),
            "pair_ev_cost_sum": round(float(sum(pair_ev_cost_map[g] for g in merged)), 6),
            "pair_type_counts": type_counts,
            "pair_ev_cost_by_type": {t: round(v, 6) for t, v in sorted(cost_by_type.items())},
            "strong_twins_found": len(twins),
            "strong_twins_retro": twins,
            "retrospective_D_func_mean": round(float(np.mean([df_mat[i, k] for i, k in evidenced])), 6),
        })
        measured[aname] = res
        e0, e1 = res["by_environment"]["0"], res["by_environment"]["1"]
        print(
            f"  [{aname:22s}] macro={res['pool_joint_macro_env_rel_err']:.5f} worst={res['worst_task_rel_err']:.5f} "
            f"Cars={e0['joint_rel_err']:.5f}(kl={e0['kl_to_teacher']:.5f}) MNIST={e1['joint_rel_err']:.5f} "
            f"mass_p={res['paired_train_mass_frac']:.3f} cross={res['n_cross_private_pairs']:2d} twins={res['strong_twins_found']}/3 "
            f"4961_sing={str(res['atom_4961_singleton']):5s} fit={res['fit_final_sum']:.4f}",
            flush=True,
        )

    # 5-seed random summary
    rand_names = [f"D_random_seed{s}" for s in range(5)]
    def _stat(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std(ddof=1)), 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
            "values": [round(float(v), 6) for v in arr],
        }
    rand_summary = {
        "macro_rel_err": _stat([measured[rn]["pool_joint_macro_env_rel_err"] for rn in rand_names]),
        "worst_task_rel_err": _stat([measured[rn]["worst_task_rel_err"] for rn in rand_names]),
        "cars_rel_err": _stat([measured[rn]["by_environment"]["0"]["joint_rel_err"] for rn in rand_names]),
        "mnist_rel_err": _stat([measured[rn]["by_environment"]["1"]["joint_rel_err"] for rn in rand_names]),
        "cars_kl": _stat([measured[rn]["by_environment"]["0"]["kl_to_teacher"] for rn in rand_names]),
        "fit_final_sum": _stat([measured[rn]["fit_final_sum"] for rn in rand_names]),
        "paired_train_mass_frac": _stat([measured[rn]["paired_train_mass_frac"] for rn in rand_names]),
        "n_cross_private_pairs": _stat([measured[rn]["n_cross_private_pairs"] for rn in rand_names]),
        "strong_twins_found": _stat([measured[rn]["strong_twins_found"] for rn in rand_names]),
        "n_seeds_4961_singleton": int(sum(measured[rn]["atom_4961_singleton"] for rn in rand_names)),
    }

    report = {
        "method": "Mass-Weighted Spherical OT Distortion Fusion (frozen F5 Encoder, no retraining)",
        "formula": "C_ij = m_i + m_j - ||m_i z_i + m_j z_j||_2; C_mass_only = m_i + m_j - sqrt(m_i^2 + m_j^2)",
        "n_teachers": int(n),
        "n_students": int(k_students),
        "n_pairs": int(n - k_students),
        "n_unique_groups_fitted": int(len(all_groups)),
        "fixed_teacher_energy": fixed_energy,
        "mass_summary": {
            "source": "train_ctx only (32 Cars + 32 MNIST in-domain images)",
            "zeros": int((m == 0).sum()),
            "min": float(m.min()),
            "q10": float(np.quantile(m, 0.10)),
            "median": float(np.median(m)),
            "q90": float(np.quantile(m, 0.90)),
            "max": float(m.max()),
            "atom_4961_mass": float(m[int(np.flatnonzero(gids == 4961)[0])]) if 4961 in gids else None,
        },
        "zeroed_256_pool_baseline": zero_res,
        "uncompressed_256_unmasked_singletons": uncomp_res,
        "results": measured,
        "D_random_5seed_summary": rand_summary,
        "fit_physical_ids": itr.tolist(),
        "blind_physical_ids": iev.tolist(),
    }
    f5._save_json(output / "mass_ot_fusion_report.json", report)
    print(f"Saved mass-weighted OT fusion report to {output}", flush=True)
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--source", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--students", type=int, default=0)
    r.add_argument("--fit-images", type=int, default=32)
    r.add_argument("--eval-images", type=int, default=64)
    r.add_argument("--fit-steps", type=int, default=400)
    r.add_argument("--fit-lr", type=float, default=1e-3)
    r.add_argument("--fit-chunk", type=int, default=8)
    r.add_argument("--eval-batch", type=int, default=8)
    args = p.parse_args()
    if args.command == "selftest":
        run_selftest()
    else:
        run_fusion(args)


if __name__ == "__main__":
    main()
