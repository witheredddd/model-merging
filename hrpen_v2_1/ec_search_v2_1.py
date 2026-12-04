import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hlof_net import HyperbolicLocalOperatorField
from lorentz_ops import lorentz_log_o
from vit_wrapper import FrozenCLIPViTWithDelta


def load_hlof(ckpt_path: str, clip_visual, device: torch.device) -> HyperbolicLocalOperatorField:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    hlof = HyperbolicLocalOperatorField(
        clip_visual,
        num_tasks=len(TASKS_4),
        num_points=int(args.get("num_points", 4)),
        geometry=args["geometry"],
        use_native_stream=bool(args.get("use_native_stream", 1)),
        use_spatial_contrast=bool(args.get("use_spatial_contrast", 1)),
        nat_init_scale=float(args.get("nat_init_scale", 10.0)),
        perturb_std=0.0,
        use_checkpoint=False,
    ).to(device)
    hlof.load_state_dict(ckpt["hlof_state"])
    hlof.eval()
    return hlof


@torch.no_grad()
def precompute_train_b4_cache(wrapper, datasets_dict, device, n_samples: int = 512) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Precompute frozen B1-B4 features on fixed training subsets (zero test-set leakage during EC search)."""
    cache = {}
    for t_i, task in enumerate(TASKS_4):
        ds = datasets_dict[task].train_loader.dataset
        g = torch.Generator().manual_seed(2026 + t_i)
        idx = torch.randperm(len(ds), generator=g)[: min(n_samples, len(ds))].tolist()
        loader = DataLoader(Subset(ds, idx), batch_size=64, shuffle=False, num_workers=4)
        feats_list, lbls_list = [], []
        for imgs, lbls in loader:
            h_b4 = wrapper.extract_b4(imgs.to(device, non_blocking=True), use_bf16=False)
            feats_list.append(h_b4.half())
            lbls_list.append(lbls.to(device, non_blocking=True))
        cache[task] = (torch.cat(feats_list, dim=0), torch.cat(lbls_list, dim=0))
    return cache


@torch.no_grad()
def eval_b4_cache(wrapper, heads, b4_cache, dW1, dW2) -> Tuple[float, float, float, float]:
    accs = []
    for task in TASKS_4:
        h_b4, lbls = b4_cache[task]
        correct = 0
        for s in range(0, h_b4.shape[0], 128):
            feats = wrapper.forward_from_b5(h_b4[s : s + 128].float(), dW1, dW2, use_bf16=False)
            logits = heads[task](feats)
            correct += int((logits.argmax(dim=-1) == lbls[s : s + 128]).sum().item())
        accs.append(float(correct) / float(h_b4.shape[0]))
    return (accs[0], accs[1], accs[2], accs[3])


def dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def non_dominated_sort(objs: List[Tuple[float, ...]]) -> List[List[int]]:
    n = len(objs)
    S = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                S[p].append(q)
            elif dominates(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
        else:
            break
    return fronts


def crowding_distances(objs: List[Tuple[float, ...]], front: List[int]) -> Dict[int, float]:
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    m_dim = len(objs[0])
    for m in range(m_dim):
        s = sorted(front, key=lambda idx: objs[idx][m])
        dist[s[0]] = float("inf")
        dist[s[-1]] = float("inf")
        rng = objs[s[-1]][m] - objs[s[0]][m]
        if rng < 1e-12:
            continue
        for k in range(1, len(s) - 1):
            dist[s[k]] += (objs[s[k + 1]][m] - objs[s[k - 1]][m]) / rng
    return dist


def nsga2_select(pop: List[Dict], n_keep: int) -> List[Dict]:
    objs = [ind["obj"] for ind in pop]
    fronts = non_dominated_sort(objs)
    selected: List[Dict] = []
    for f in fronts:
        if len(selected) + len(f) <= n_keep:
            for idx in f:
                ind = dict(pop[idx])
                ind["rank"] = fronts.index(f)
                selected.append(ind)
        else:
            cd = crowding_distances(objs, f)
            for idx in sorted(f, key=lambda x: cd[x], reverse=True)[: n_keep - len(selected)]:
                ind = dict(pop[idx])
                ind["rank"] = fronts.index(f)
                selected.append(ind)
            break
    return selected


def normalize_constellation(v_list: List[torch.Tensor], a_list: List[float], k_max: int = 16) -> Tuple[List[torch.Tensor], List[float]]:
    """Keep 1 <= K <= k_max, filter near-zero weights, merge coincident points with additive alpha."""
    merged_v: List[torch.Tensor] = []
    merged_a: List[float] = []
    for v, a in zip(v_list, a_list):
        if a < 1e-3:
            continue
        matched = False
        for idx, mv in enumerate(merged_v):
            if float(torch.linalg.norm(v - mv).item()) < 1e-4:
                merged_a[idx] += float(a)
                matched = True
                break
        if not matched:
            merged_v.append(v.detach().clone())
            merged_a.append(min(3.0, float(a)))
    if not merged_v:
        merged_v = [v_list[0].detach().clone()]
        merged_a = [max(0.05, float(a_list[0]))]
    if len(merged_v) > k_max:
        order = sorted(range(len(merged_v)), key=lambda i: merged_a[i], reverse=True)[:k_max]
        merged_v = [merged_v[i] for i in order]
        merged_a = [merged_a[i] for i in order]
    return merged_v, merged_a


def compute_hypervolume_4d(front_pts: List[Tuple[float, float, float, float]], sobol_pts: torch.Tensor, ref: float) -> float:
    """Estimate 4D hypervolume above reference vector (ref, ref, ref, ref) over [ref, 1]^4 using shared Sobol samples."""
    if not front_pts:
        return 0.0
    pts = torch.tensor(front_pts, dtype=torch.float32)  # [M, 4]
    valid = (pts > ref).all(dim=-1)
    if not valid.any():
        return 0.0
    pts = pts[valid]
    box_samples = ref + (1.0 - ref) * sobol_pts  # [Q, 4] in [ref, 1]^4
    dom = (box_samples.unsqueeze(1) <= pts.unsqueeze(0)).all(dim=-1).any(dim=-1)
    frac = float(dom.float().mean().item())
    vol = frac * ((1.0 - ref) ** 4)
    return round(vol, 6)


def filter_pareto_front(items: List[Dict], key: str) -> List[Dict]:
    objs = [tuple(x[key]) for x in items]
    fronts = non_dominated_sort(objs)
    return [items[i] for i in fronts[0]] if fronts else []


def run_ec_for_model(name: str, hlof: HyperbolicLocalOperatorField, wrapper, heads, b4_cache, datasets_dict, sobol_pts, device) -> Dict:
    rng = random.Random(42)
    gen_t = torch.Generator(device=device).manual_seed(42)
    P = hlof.num_points
    K_MAX = 16
    N_POP = 24
    N_GEN = 16

    with torch.no_grad():
        task_pts = []
        all_atoms = []
        for t_idx in range(4):
            a_t = hlof.task_alphas(t_idx).tolist()
            pts_t = [(hlof.task_v[t_idx][p_i].detach().clone(), float(a_t[p_i])) for p_i in range(P)]
            task_pts.append(pts_t)
            all_atoms.extend(pts_t)

    def _mutate_pos(v: torch.Tensor, sigma: float = 0.08) -> torch.Tensor:
        with torch.no_grad():
            z = hlof._exp_o(v.float())
            eps = torch.randn(v.shape, generator=gen_t, device=device, dtype=torch.float32) * (sigma / math.sqrt(float(hlof.d)))
            z_p = hlof._exp_from_o_tangent(z, eps)
            return lorentz_log_o(z_p) if hlof.geometry == "lorentz" else z_p

    def _make_ind(v_list: List[torch.Tensor], a_list: List[float], tag: str = "search") -> Dict:
        v_n, a_n = normalize_constellation(v_list, a_list, k_max=K_MAX)
        with torch.no_grad():
            dw1, dw2, _ = hlof.forward_capability_field(v_n, a_n)
        obj = eval_b4_cache(wrapper, heads, b4_cache, dw1, dw2)
        return {"v": v_n, "a": a_n, "obj": obj, "tag": tag}

    # Build identical seeded initial population (24 candidates)
    pop: List[Dict] = []
    for t_idx, t_name in enumerate(TASKS_4):
        pop.append(_make_ind([x[0] for x in task_pts[t_idx]], [x[1] for x in task_pts[t_idx]], tag=f"endpoint_{t_name}"))
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        vs = [x[0] for x in task_pts[i]] + [x[0] for x in task_pts[j]]
        as_ = [x[1] for x in task_pts[i]] + [x[1] for x in task_pts[j]]
        pop.append(_make_ind(vs, as_, tag=f"pair_{TASKS_4[i]}_{TASKS_4[j]}"))
    for omit in range(4):
        vs, as_ = [], []
        for t_idx in range(4):
            if t_idx != omit:
                vs.extend([x[0] for x in task_pts[t_idx]])
                as_.extend([0.67 * x[1] for x in task_pts[t_idx]])
        pop.append(_make_ind(vs, as_, tag=f"triple_no_{TASKS_4[omit]}"))
    for sc in [0.25, 0.50, 0.75, 1.00]:
        vs = [x[0] for t_idx in range(4) for x in task_pts[t_idx]]
        as_ = [sc * x[1] for t_idx in range(4) for x in task_pts[t_idx]]
        pop.append(_make_ind(vs, as_, tag=f"quad_s{sc:.2f}"))
    while len(pop) < N_POP:
        k_sub = rng.randint(2, min(12, max(2, len(all_atoms))))
        chosen = rng.choices(all_atoms, k=k_sub)
        vs = [_mutate_pos(x[0], 0.04) for x in chosen]
        as_ = [x[1] * math.exp(rng.gauss(0.0, 0.25)) for x in chosen]
        pop.append(_make_ind(vs, as_, tag="rand_init"))

    archive: List[Dict] = list(pop)
    t0 = time.time()

    # NSGA-II loop: 16 generations x 24 offspring
    for _gen in range(N_GEN):
        objs = [ind["obj"] for ind in pop]
        fronts = non_dominated_sort(objs)
        ranks = {}
        cds = {}
        for r_idx, f in enumerate(fronts):
            for idx in f:
                ranks[idx] = r_idx
            cds.update(crowding_distances(objs, f))

        def _tourney() -> Dict:
            i1, i2 = rng.randrange(len(pop)), rng.randrange(len(pop))
            if ranks[i1] != ranks[i2]:
                return pop[i1] if ranks[i1] < ranks[i2] else pop[i2]
            return pop[i1] if cds[i1] >= cds[i2] else pop[i2]

        children: List[Dict] = []
        for _ in range(N_POP):
            p1, p2 = _tourney(), _tourney()
            if rng.random() < 0.70:
                idx1 = [i for i in range(len(p1["v"])) if rng.random() < 0.5] or [rng.randrange(len(p1["v"]))]
                idx2 = [i for i in range(len(p2["v"])) if rng.random() < 0.5] or [rng.randrange(len(p2["v"]))]
                vs = [p1["v"][i].clone() for i in idx1] + [p2["v"][i].clone() for i in idx2]
                as_ = [p1["a"][i] for i in idx1] + [p2["a"][i] for i in idx2]
            else:
                vs = [v.clone() for v in p1["v"]]
                as_ = list(p1["a"])

            # Intrinsic mutation (position + strength + add/drop up to K_MAX)
            if rng.random() < 0.90:
                vs = [_mutate_pos(v, 0.08) if rng.random() < 0.5 else v for v in vs]
                as_ = [a * math.exp(rng.gauss(0.0, 0.18)) if rng.random() < 0.6 else a for a in as_]
                op = rng.random()
                if op < 0.25 and len(vs) < K_MAX:
                    atom_v, atom_a = rng.choice(all_atoms)
                    vs.append(_mutate_pos(atom_v, 0.05))
                    as_.append(atom_a * math.exp(rng.gauss(0.0, 0.2)))
                elif op < 0.40 and len(vs) > 1:
                    drop_i = min(range(len(as_)), key=lambda idx: as_[idx])
                    vs.pop(drop_i)
                    as_.pop(drop_i)

            child = _make_ind(vs, as_)
            children.append(child)
            archive.append(child)

        pop = nsga2_select(pop + children, N_POP)

    search_sec = time.time() - t0

    # Extract final rank-0 archive candidates (select up to 24 diverse points preserving corners + min-max + best-mean)
    arch_objs = [ind["obj"] for ind in archive]
    arch_fronts = non_dominated_sort(arch_objs)
    r0_idx = arch_fronts[0]
    must_idx = set()
    for t_i in range(4):
        must_idx.add(t_i)  # exact single-task endpoints always evaluated in FP32!
        must_idx.add(max(r0_idx, key=lambda idx: archive[idx]["obj"][t_i]))
    must_idx.add(max(r0_idx, key=lambda idx: sum(archive[idx]["obj"]) / 4.0))
    must_idx.add(max(r0_idx, key=lambda idx: min(archive[idx]["obj"])))

    cand_idx = list(must_idx)
    cd_r0 = crowding_distances(arch_objs, r0_idx)
    for idx in sorted(r0_idx, key=lambda x: cd_r0[x], reverse=True):
        if len(cand_idx) >= 24:
            break
        if idx not in cand_idx:
            cand_idx.append(idx)

    # Evaluate selected archive candidates on FULL UNTOUCHED FP32 TEST LOADERS
    evaluated = []
    for idx in cand_idx:
        ind = archive[idx]
        with torch.no_grad():
            d1, d2, _ = hlof.forward_capability_field(ind["v"], ind["a"])
        fp32_ev = {
            task: evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1, d2, use_bf16=False)
            for task in TASKS_4
        }
        acc_vec = [round(fp32_ev[t]["acc"], 2) for t in TASKS_4]
        evaluated.append({
            "tag": ind["tag"],
            "k_points": len(ind["v"]),
            "alpha_sum": round(sum(ind["a"]), 4),
            "fp32_acc": acc_vec,
            "fp32_frac": [a / 100.0 for a in acc_vec],
            "mean_acc": round(sum(acc_vec) / 4.0, 2),
            "min_acc": round(min(acc_vec), 2),
        })

    # Single-task endpoint reference accuracies for this model (rows 0..3)
    single_refs = [evaluated[i]["fp32_acc"][i] for i in range(4)]
    for item in evaluated:
        item["ret_frac"] = [round(item["fp32_acc"][t_i] / max(single_refs[t_i], 1e-6), 4) for t_i in range(4)]
        item["mean_ret"] = round(sum(item["ret_frac"]) / 4.0, 4)
        item["min_ret"] = round(min(item["ret_frac"]), 4)

    pareto_acc = filter_pareto_front(evaluated, "fp32_frac")
    pareto_ret = filter_pareto_front(evaluated, "ret_frac")

    hv_acc_00 = compute_hypervolume_4d([tuple(x["fp32_frac"]) for x in pareto_acc], sobol_pts, 0.0)
    hv_acc_05 = compute_hypervolume_4d([tuple(x["fp32_frac"]) for x in pareto_acc], sobol_pts, 0.5)
    hv_ret_00 = compute_hypervolume_4d([tuple(x["ret_frac"]) for x in pareto_ret], sobol_pts, 0.0)
    hv_ret_05 = compute_hypervolume_4d([tuple(x["ret_frac"]) for x in pareto_ret], sobol_pts, 0.5)

    # Task Arithmetic plain weight-averaging baselines generated by the same model
    with torch.no_grad():
        d_singles = [hlof.forward_task_deltas(t_i, apply_perturb=False)[:2] for t_i in range(4)]
        sum_w1 = sum(x[0] for x in d_singles)
        sum_w2 = sum(x[1] for x in d_singles)
    ta_baselines = {}
    for w_scale in [0.25, 0.50, 0.75, 1.00]:
        ev_ta = {
            task: evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, w_scale * sum_w1, w_scale * sum_w2, use_bf16=False)
            for task in TASKS_4
        }
        ta_acc = [round(ev_ta[t]["acc"], 2) for t in TASKS_4]
        ta_ret = [round(ta_acc[i] / max(single_refs[i], 1e-6), 4) for i in range(4)]
        ta_baselines[f"ta_s{w_scale:.2f}"] = {
            "fp32_acc": ta_acc,
            "mean_acc": round(sum(ta_acc) / 4.0, 2),
            "min_acc": round(min(ta_acc), 2),
            "mean_ret": round(sum(ta_ret) / 4.0, 4),
            "min_ret": round(min(ta_ret), 4),
        }

    best_mean = max(evaluated, key=lambda x: x["mean_acc"])
    best_min = max(evaluated, key=lambda x: x["min_acc"])
    best_ret = max(evaluated, key=lambda x: x["mean_ret"])
    endpoint_rec = {TASKS_4[t_i]: round(max(x["fp32_acc"][t_i] for x in pareto_acc), 2) for t_i in range(4)}

    print(
        f"  [EC {name}] {search_sec:.1f}s | HV_acc(0/0.5)=({hv_acc_00:.4f}, {hv_acc_05:.5f}) | "
        f"HV_ret(0.5)={hv_ret_05:.5f} | best_mean={best_mean['mean_acc']:.2f}% {best_mean['fp32_acc']} (k={best_mean['k_points']}) | "
        f"best_min={best_min['min_acc']:.2f}% {best_min['fp32_acc']} | TA_best={max(v['mean_acc'] for v in ta_baselines.values()):.2f}%"
    )

    return {
        "search_budget": {"n_pop": N_POP, "n_gen": N_GEN, "total_evals": len(archive), "k_max": K_MAX, "train_samples_per_task": 512},
        "search_sec": round(search_sec, 2),
        "single_task_endpoints": {TASKS_4[i]: single_refs[i] for i in range(4)},
        "endpoint_recovery": endpoint_rec,
        "hv_acc_ref0": hv_acc_00,
        "hv_acc_ref05": hv_acc_05,
        "hv_ret_ref0": hv_ret_00,
        "hv_ret_ref05": hv_ret_05,
        "best_mean_solution": best_mean,
        "best_worst_task_solution": best_min,
        "best_retention_solution": best_ret,
        "task_arithmetic_baselines": ta_baselines,
        "pareto_front_fp32": pareto_acc,
    }


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(
        cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device
    )
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    print("Precomputing frozen B1-B4 search cache (512 train samples per task, zero val leakage)...")
    b4_cache = precompute_train_b4_cache(wrapper, datasets_dict, device, n_samples=512)
    sobol_pts = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=42).draw(200000)

    models = ["joint4_v21_lor", "joint4_v21_euc", "joint4_v21_lor_1pt", "joint4_v21_lor_nocontrast"]
    results = {}
    for name in models:
        ckpt_p = f"checkpoints/{name}_final.pt"
        if not os.path.exists(ckpt_p):
            continue
        print(f"\n=== Multi-Objective EC Search: {name} ===")
        hlof = load_hlof(ckpt_p, wrapper.visual, device)
        results[name] = run_ec_for_model(name, hlof, wrapper, heads, b4_cache, datasets_dict, sobol_pts, device)

    with open("results/stage2_v21_ec_search.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results/stage2_v21_ec_search.json")


if __name__ == "__main__":
    main()
