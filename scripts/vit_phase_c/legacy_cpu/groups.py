"""Label-blind mutual-neighbor graph, stability checks and group-level geometry."""

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import cophenet, cut_tree, linkage
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import squareform
from scipy.special import expit
from scipy.stats import spearmanr

MODELS = ("base", "self_DTD", "public_MNIST")
SEED = 20261202
M = 3072
K = 12
BOOT = 4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def quick(s):
    return s * expit(1.702 * s)


def derivative(s):
    p = expit(1.702 * s)
    return p + (1.702 * s) * p * (1. - p)


def descriptors(data, ids):
    values = data[ids]
    # Per-slot centering avoids letting a CLS-versus-patch mean offset dominate.
    raw = quick(values)
    center = raw - raw.mean(axis=0, keepdims=True)
    deriv = derivative(values)
    def flat(x):
        return np.ascontiguousarray(unit(x.reshape(-1, M).T))
    return flat(center), flat(raw), flat(deriv)


def graph_partition(preact, ids, vw, ur, seed, keep_edges=False):
    x, a, g = descriptors(preact, ids)
    score = x @ x.T
    score *= .50
    score += .30 * ((a @ a.T) * vw)
    score += .20 * ((g @ g.T) * ur)
    np.fill_diagonal(score, -np.inf)
    neighbor = np.argpartition(score, -K, axis=1)[:, -K:]
    allowed = np.zeros((M, M), dtype=bool)
    allowed[np.arange(M)[:, None], neighbor] = True
    i, j = np.where(np.triu(allowed & allowed.T & (score > 0), k=1))
    weight = score[i, j].copy()
    g = nx.Graph()
    g.add_weighted_edges_from((int(u), int(v), float(w)) for u, v, w in zip(i, j, weight))
    groups = nx.community.louvain_communities(g, weight="weight", seed=seed) if len(g) else []
    groups = sorted((set(row) for row in groups if len(row) >= 4), key=lambda a: (-len(a), min(a)))
    return groups, (i.astype(np.int16), j.astype(np.int16), weight) if keep_edges else None


def best_overlap(a, groups):
    return max((len(a & b) / len(a | b) for b in groups), default=0.)


def coh_indices(rows, name, task=None):
    return np.array([i for i, r in enumerate(rows)
                     if r["cohort"] == name and (task is None or task == r["task"])], dtype=int)


def correlations(a, b):
    if len(a) < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(spearmanr(a, b).statistic)


def annotation(model, layer, name, values, rows, discovery, confirmation, idx, activities):
    # Compare the same group across paired transforms and report exploratory class association.
    image_score = activities.mean(axis=1)
    lookup = {(rows[i]["task"], rows[i]["id"]): i for i in confirmation}
    result = []
    for task in ("DTD", "MNIST"):
        ix = np.array([i for i in confirmation if rows[i]["task"] == task], dtype=int)
        x = image_score[ix]
        y = np.array([rows[i]["label"] for i in ix])
        centered = x - x.mean()
        classes = [y == c for c in np.unique(y)]
        total = float(centered @ centered)
        between = sum(float(centered[mask].sum()) ** 2 / int(mask.sum()) for mask in classes)
        pairs = [(lookup[rows[j]["task"], rows[j]["id"]], j) for j in coh_indices(rows, "transform", task)]
        base, augment = zip(*pairs)
        case = dict(model=model, layer=layer, group=name, task=task, n_confirmation=len(ix),
                    group_RMS_mean=float(x.mean()), class_eta2=between / total if total > 0 else None,
                    class_eta2_chance=(len(classes) - 1) / (len(y) - 1),
                    transform_n=len(pairs), transform_spearman=correlations(image_score[list(base)],
                                                                          image_score[list(augment)]))
        example = int(ix[np.argmax(x)])
        slot = int(activities[example].argmax())
        r = rows[example]
        case.update(top_sample_id=r["id"], top_sample_label=r["label"], top_token=r["tokens"][slot],
                    top_sample_file=r.get("file", ""), top_signal=float(activities[example, slot]))
        result.append(case)
    return result


def analyze_model(output, model):
    start = time.monotonic()
    rows = read_json(output / "samples.json")["rows"]
    disc, conf, reserve = [coh_indices(rows, name) for name in ("discovery", "confirmation", "reserve")]
    cache = output / model
    assert read_json(cache / "done.json")["n"] == len(rows)
    pre = np.load(cache / "preact.npy", mmap_mode="r")
    write = np.load(cache / "write_weights.npy", mmap_mode="r")
    read = np.load(cache / "read_sketch.npy", mmap_mode="r")
    out = output / "groups"
    out.mkdir(exist_ok=True)
    graph_summary, groups, annotations, signatures = [], [], [], []
    rng = np.random.default_rng(SEED)
    boot = [rng.choice(disc, len(disc), replace=True) for _ in range(BOOT)]
    by_model = out / model
    by_model.mkdir(exist_ok=True)
    for li in range(9):
        b = li + 4
        data = pre[li]
        v = np.ascontiguousarray(unit(write[li].T))
        r = np.ascontiguousarray(unit(read[li]))
        vw, ur = v @ v.T, r @ r.T
        original, edges = graph_partition(data, disc, vw, ur, SEED + b, keep_edges=True)
        held, _ = graph_partition(data, conf, vw, ur, SEED + b)
        fresh, _ = graph_partition(data, reserve, vw, ur, SEED + b)
        repeats = [graph_partition(data, ids, vw, ur, SEED + b + offset)[0] for offset, ids in enumerate(boot)]
        accepted_nodes = set()
        rel = []
        for ordinal, members in enumerate(original):
            key = f"B{b:02d}_G{ordinal + 1:02d}"
            b_scores = [best_overlap(members, g) for g in repeats]
            conf_overlap = best_overlap(members, held)
            fresh_overlap = best_overlap(members, fresh)
            stable = sum(value >= .50 for value in b_scores) >= 3 and conf_overlap >= .50
            stable_record = dict(model=model, layer=b, group=key, size=len(members),
                                 bootstrap_jaccard=b_scores, confirmation_jaccard=conf_overlap,
                                 DTD_reserve_jaccard=fresh_overlap, stable=stable, neurons=sorted(members))
            groups.append(stable_record)
            rel.append(stable)
            if stable:
                accepted_nodes.update(members)
                idx = sorted(members)
                a = quick(data[:, :, idx])
                scale = np.sqrt((a[disc] ** 2).mean(axis=(0, 1))).clip(1e-6)
                activities = np.sqrt(((a / scale) ** 2).mean(-1))
                annotations.extend(annotation(model, b, key, data, rows, disc, conf, idx, activities))
                signatures.append((key, activities.mean(-1)))
        graph_summary.append(dict(model=model, layer=b, edges=len(edges[0]),
                                  discovery_groups=len(original), stable_groups=sum(rel),
                                  neurons_in_stable_groups=len(accepted_nodes), unassigned=M-len(accepted_nodes),
                                  reserve_confirmed_groups=sum(r["stable"] and r["DTD_reserve_jaccard"] >= .5
                                                               for r in groups if r["layer"] == b)))
        np.savez_compressed(by_model / f"B{b:02d}_edges.npz", row=edges[0], col=edges[1], score=edges[2])
        print("groups", model, b, "stable", sum(rel), "discovery", len(original),
              "time", round(time.monotonic() - start, 1), flush=True)
    write_json(by_model / "groups.json", groups)
    write_csv(by_model / "layer_summary.csv", graph_summary)
    write_csv(by_model / "annotations.csv", annotations)
    np.savez_compressed(by_model / "signatures.npz",
                        names=np.array([s[0] for s in signatures], dtype=str),
                        activity=np.stack([s[1] for s in signatures]) if signatures else np.empty((0, len(rows))))
    write_json(by_model / "done.json", dict(model=model, elapsed_s=time.monotonic()-start,
        methods="mutual 12, .50 centered activation + .30 raw output contributions + .20 projected Jacobian",
        criteria=">=4 neurons, best Jaccard >=.5 in >=3/4 image bootstrap partitions and confirmation"))


def distance(signatures, ids):
    x = signatures[:, ids].astype(np.float64)
    x = unit(x - x.mean(axis=1, keepdims=True))
    result = np.sqrt(np.maximum(2. - 2. * (x @ x.T), 0.))
    np.fill_diagonal(result, 0.)
    return result


def quartets(n, budget, seed):
    if math.comb(n, 4) <= budget:
        return np.asarray(list(itertools.combinations(range(n), 4)))
    rng = np.random.default_rng(seed)
    choices = set()
    while len(choices) < budget:
        choices.add(tuple(sorted(rng.choice(n, 4, replace=False).tolist())))
    return np.asarray(sorted(choices))


def topology(d, quads):
    a, b, c, e = quads.T
    pair_sums = np.stack([d[a, b] + d[c, e], d[a, c] + d[b, e], d[a, e] + d[b, c]], axis=-1)
    vals = np.sort(pair_sums, axis=-1)
    scale = max(float(d.max()), 1e-10)
    return (np.argmin(pair_sums, axis=-1), (vals[:, 2] - vals[:, 1]) / (2. * scale),
            (vals[:, 1] - vals[:, 0]) / (2. * scale))


def embedding_fit(target, hyperbolic, dimension):
    n = len(target)
    i, j = np.triu_indices(n, 1)
    desired = target[i, j]
    centered = np.eye(n) - np.ones((n,n)) / n
    evals, vectors = np.linalg.eigh(-.5 * centered @ target**2 @ centered)
    init = vectors[:, -dimension:] * np.sqrt(np.maximum(evals[-dimension:], 1e-5))

    def objective(v, full=False):
        x = v.reshape(n, dimension)
        p, q = x[i], x[j]
        if hyperbolic:
            tp, tq = np.sqrt(1.+np.sum(p*p,1)), np.sqrt(1.+np.sum(q*q,1))
            cc = np.maximum(tp*tq - np.sum(p*q,1), 1.+1e-9)
            dist = np.arccosh(cc)
            fac = 1. / np.sqrt(cc*cc - 1.)
            dp = (p*(tq/tp)[:,None] - q) * fac[:,None]
            dq = (q*(tp/tq)[:,None] - p) * fac[:,None]
        else:
            dt = p-q
            dist = np.sqrt(np.sum(dt*dt,1) + 1e-10)
            dp = dt / dist[:,None]
            dq = -dp
        if full:
            return squareform(dist)
        err = dist-desired
        grad = np.zeros_like(x)
        np.add.at(grad, i, (2./len(err))*err[:,None]*dp)
        np.add.at(grad, j, (2./len(err))*err[:,None]*dq)
        pen = 1e-6
        return float(np.mean(err**2) + pen*np.mean(x**2)), (grad+2.*pen*x/x.size).ravel()

    fit = minimize(objective, init.ravel(), jac=True, method="L-BFGS-B",
                   bounds=[(-4., 4.)]*(n*dimension), options={"maxiter": 240, "ftol": 1e-9})
    return objective(fit.x, True), int(fit.nit), bool(fit.success)


def distortion(predicted, measured):
    """Multiplicative metric distortion, invariant to rescaling."""
    use = (measured > 1e-8) & (predicted > 1e-8)
    if not use.any():
        return None, int(use.sum())
    ratio = predicted[use] / measured[use]
    return float(ratio.max()/ratio.min()), int(use.sum())


def geometry(output):
    rows = read_json(output / "samples.json")["rows"]
    cohorts = {k: coh_indices(rows, k) for k in ("discovery", "confirmation", "reserve")}
    main, metrics, near_edges, overlaps = [], [], [], []
    group_data = {model: read_json(output / "groups" / model / "groups.json") for model in MODELS}
    for model in MODELS:
        entries = [g for g in group_data[model] if g["stable"]]
        if model != "base":
            for item in entries:
                pool = [set(g["neurons"]) for g in group_data["base"] if g["stable"] and g["layer"] == item["layer"]]
                overlaps.append(dict(model=model, group=item["group"], layer=item["layer"],
                                     base_best_member_jaccard=best_overlap(set(item["neurons"]), pool)))
        by_layer = []
        for layer in range(4, 13):
            pool = [g for g in entries if g["layer"] == layer]
            # Compute-budget limit applies only to geometry, after unconditional community discovery.
            pool.sort(key=lambda g: (-np.mean(g["bootstrap_jaccard"]), -g["size"], g["group"]))
            by_layer.extend(pool[:6])
        with np.load(output / "groups" / model / "signatures.npz") as file:
            names = file["names"].tolist()
            selected = [names.index(item["group"]) for item in by_layer]
            signatures = file["activity"][selected]
        if len(signatures) < 8:
            main.append(dict(model=model, stable_groups=len(entries), compared_groups=len(signatures), fitted=False))
            continue
        mats = {k: distance(signatures, ix) for k, ix in cohorts.items()}
        d, dt = mats["discovery"], mats["confirmation"]
        i, j = np.triu_indices(len(d), 1)
        train, test = d[i,j], dt[i,j]
        rho = correlations(train, test)
        quads = quartets(len(d), 3000, SEED)
        ds, dd, dk = topology(d, quads)
        cs, cd, ck = topology(dt, quads)
        rs, rd, rk = topology(mats["reserve"], quads)
        informative = (dk >= .02) & (ck >= .02) & (dd <= dk) & (cd <= ck)
        fit_allowed = rho is not None and rho >= .40 and informative.sum() >= 30
        main.append(dict(model=model, stable_groups=len(entries), compared_groups=len(d), distance_spearman=rho,
                         quartets=len(quads), informative_quartets=int(informative.sum()),
                         heldout_split_agreement=float((ds[informative] == cs[informative]).mean())
                         if informative.any() else None,
                         reserve_split_agreement=float((ds[informative] == rs[informative]).mean())
                         if informative.any() else None,
                         delta_confirm_p95=float(np.quantile(cd,.95)), kappa_confirm_median=float(np.median(ck)),
                         fitted=bool(fit_allowed)))
        activity = signatures[:, cohorts["confirmation"]]
        cutoff = np.quantile(signatures[:, cohorts["discovery"]], .80, axis=1)
        active = activity > cutoff[:,None]
        for a, b in zip(i, j):
            if by_layer[a]["layer"] == by_layer[b]["layer"]:
                continue
            for source, target in [(a,b), (b,a)]:
                u, v = active[source], active[target]
                if u.sum() >= 5:
                    p = float((u & v).sum()/u.sum())
                    near_edges.append(dict(model=model, source=by_layer[source]["group"],
                                           target=by_layer[target]["group"], source_n=int(u.sum()),
                                           target_n=int(v.sum()), n=len(u), conditional_support=p,
                                           discovery_distance=float(d[source,target]),
                                           confirmation_distance=float(dt[source,target])))
        if not fit_allowed:
            continue
        z = linkage(train, method="average")
        tree = cophenet(z)
        split = cut_tree(z, n_clusters=2).reshape(-1)
        factor = float((tree @ train) / (tree @ tree))
        candidates = {"tree": (factor * tree, None, True)}
        for dim in (2, 4, 8):
            if dim >= len(d):
                continue
            for is_h in (False, True):
                m, iters, success = embedding_fit(d, is_h, dim)
                name = f"{'hyperbolic' if is_h else 'euclidean'}_{dim}d"
                candidates[name] = (m[i,j], iters, success)
                if is_h:
                    # Fix a sparse shortcut budget using discovery-only distances.
                    cross = train - m[i,j]
                    across = np.flatnonzero(split[i] != split[j])
                    order = across[np.argsort(cross[across])][:max(1,len(d)//4)]
                    hybrid = m.copy()
                    for k in order:
                        if cross[k] < 0:
                            v = max(float(train[k]), 1e-8)
                            hybrid[i[k],j[k]] = hybrid[j[k],i[k]] = v
                    hybrid = shortest_path(hybrid, directed=False)
                    candidates[f"hyperbolic_plus_shortcuts_{dim}d"] = (hybrid[i,j], iters, success)
        for name, (pred, iters, success) in candidates.items():
            d_conf,n_dist=distortion(pred,test)
            d_res,n_res=distortion(pred,mats["reserve"][i,j])
            metrics.append(dict(model=model, method=name, n_groups=len(d), n_pairs=len(train),
                                iterations=iters, stopped_normally=success,
                                discovery_RMSE=float(np.sqrt(np.mean((pred-train)**2))),
                                confirmation_RMSE=float(np.sqrt(np.mean((pred-test)**2))),
                                DTD_reserve_RMSE=float(np.sqrt(np.mean((pred-mats["reserve"][i,j])**2))),
                                confirmation_multiplicative_distortion=d_conf, n_distortion_pairs=n_dist,
                                DTD_reserve_multiplicative_distortion=d_res,n_reserve_distortion_pairs=n_res,
                                confirmation_spearman=correlations(pred,test)))
    write_json(output / "geometry_summary.json", main)
    write_csv(output / "geometry_comparison.csv", metrics)
    write_csv(output / "group_support.csv", near_edges)
    write_csv(output / "cross_model_overlap.csv", overlaps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--geometry", action="store_true")
    args = p.parse_args()
    if args.geometry:
        geometry(args.output)
    else:
        for key in ((args.model,) if args.model else MODELS):
            analyze_model(args.output, key)


if __name__ == "__main__":
    main()
