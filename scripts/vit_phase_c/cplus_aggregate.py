"""Validate and aggregate Phase C+ raw paired records without model weights."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


MODELS = ("self_DTD", "base")
METRICS = ("margin", "ce", "accuracy")
COHORTS = ("combined", "unused_reserve", "historical_clean_confirmation")
SEED = 20261203


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scalar(x):
    return float(np.mean(x))


def ranks(x):
    order = np.argsort(x, kind="stable")
    a = np.empty(len(order), dtype=float)
    vals = np.asarray(x)[order]
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and vals[end] == vals[start]:
            end += 1
        a[order[start:end]] = (start + end - 1) / 2
        start = end
    return a


def rho(a, b):
    z, v = ranks(a), ranks(b)
    if z.std() == 0 or v.std() == 0:
        return None
    return float(np.corrcoef(z, v)[0, 1])


def check(root, model, manifest, plan):
    expected = {r["id"]: r for r in manifest["test"]}
    base = root / model
    rows = [load(f) for f in sorted((base / "rows").glob("*.json"))]
    assert {r["id"] for r in rows} == set(expected) and len(rows) == 200
    assert len(plan["responses"]) == len(manifest["calibration"]) == 24
    assert {r["id"] for r in plan["responses"]} == {r["id"] for r in manifest["calibration"]}
    assert max(r["max_abs"] for r in plan["verify"]) < 3e-5
    assert {"5", "8"} == set(plan["sources"])
    arm_names = set(rows[0]["arms"])
    assert len(arm_names) == (22 if model == "self_DTD" else 11), arm_names
    ids = plan["groups"][plan["sources"]["8"]]["ids"]
    if model == "self_DTD":
        for control in [plan["uniform"], *(x["ids"] for x in plan["controls"])]:
            assert len(control) == len(ids) and set(control).isdisjoint(ids)
        assert plan["dominant_b08"]["id"] in ids
    raw = base / "traces"
    assert {int(p.stem) for p in raw.glob("*.npz")} == set(expected)
    for r in rows:
        assert all(expected[r["id"]][k] == r[k] for k in ("id", "label", "cohort", "category", "file"))
        assert r["model"] == model and set(r["arms"]) == arm_names
        assert all(np.isfinite(v) for a in (*r["arms"].values(), r["baseline"]) for v in a.values())
        assert len(r["flow"]) == 33
        assert {r["detailed_tokens"], r["raw_precision"]} in ({50, "float16"}, {197, "float32"})
        for dose in (.25, .5, 1):
            for source in (5, 8):
                a = [e["layer"] for e in r["flow"] if e["dose"] == dose and e["source_layer"] == source]
                assert a == list(range(source + 1, 13))
        for obs in r["flow"]:
            assert max(obs[k] for k in ("read_closure", "write_closure", "activation_closure")) < 4e-4
        if model == "self_DTD":
            assert r["control_rms"]["token_norm_abs_error"] < 5e-5
    full = [r for r in rows if r["detailed_tokens"] == 197]
    assert len(full) == 3 and all(r["cohort"] == "unused_reserve" for r in full)
    for row in [rows[0], *full]:
        with np.load(raw / f"{row['id']}.npz") as f:
            tokens = f["tokens"]
            assert len(tokens) == row["detailed_tokens"] and tokens[0] == 0 and len(set(tokens)) == len(tokens)
            assert f["layers"].tolist() == list(range(4, 13))
            assert f["h"].shape == (9, len(tokens), 768) and f["s"].shape == (9, len(tokens), 3072)
            if len(tokens) == 50:
                grid = tokens[1:] - 1
                assert len(set((grid // 14 // 2) * 7 + (grid % 14 // 2))) == 49
            else:
                assert f["ablate_B05_a"].shape == (7, 197, 3072) and f["ablate_B08_a"].shape == (4, 197, 3072)
    return rows


def difference(row, arm, baseline):
    if baseline is None:
        baseline = "baseline"
    get = lambda n: row["baseline"] if n == "baseline" else row["arms"][n]
    treated = get(arm)
    if baseline == "additive":
        ab5, ab8 = get("B05_dose_1"), get("B08_dose_1")
        return [treated[k] - ab5[k] - ab8[k] + row["baseline"][k] for k in METRICS]
    if baseline == "components_additive":
        dom, rest = get("B08_dominant_unit"), get("B08_remaining_units")
        return [treated[k] - dom[k] - rest[k] + row["baseline"][k] for k in METRICS]
    ref = get(baseline)
    return [treated[k] - ref[k] for k in METRICS]


def paired(x, labels, draws, class_draws):
    samples = x[draws].mean(axis=1)
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    labels = np.asarray(labels)
    means = np.stack([x[labels == c].mean(axis=0) for c in np.unique(labels)])
    c_lo, c_hi = np.quantile(means[class_draws].mean(axis=1), [.025, .975], axis=0)
    return {m: dict(mean=scalar(x[:, i]), lo=float(lo[i]), hi=float(hi[i]), n=int(len(x)),
                    macro_mean=scalar(means[:, i]), macro_lo=float(c_lo[i]), macro_hi=float(c_hi[i]),
                    n_classes=len(means)) for i,m in enumerate(METRICS)}


def effects(rows):
    pairs = {arm: (arm, "baseline") for arm in rows[0]["arms"]}
    repairs = {"B05_early_group_restore":"B05_dose_1", "B08_single_group_restore":"B08_dose_1",
               "B08_three_group_restore":"B08_dose_1", "B08_single_full_mlp_restore":"B08_dose_1",
               "B08_all_downstream_mlp_restore":"B08_dose_1", "joint_shared_group_restore":"B05_B08_joint_ablation"}
    for arm, against in repairs.items():
        if arm in rows[0]["arms"]:
            pairs[arm+"_gain"] = (arm, against)
    pairs["B08_three_vs_single"] = ("B08_three_group_restore", "B08_single_group_restore")
    for layer in ("B05", "B08"):
        pairs[f"{layer}_propagated_minus_residual"] = (f"{layer}_dose_1", f"{layer}_residual_only")
    if "B08_dominant_unit" in rows[0]["arms"]:
        for arm in ("same_size","energy_1","energy_2","exact_rms","exact_token_norms"):
            pairs[f"B08_vs_{arm}"] = ("B08_dose_1", f"B08_control_{arm}")
        pairs["B08_full_vs_dominant"] = ("B08_dose_1", "B08_dominant_unit")
        pairs["B08_unit_interaction"] = ("B08_dose_1", "components_additive")
        pairs["joint_interaction"] = ("B05_B08_joint_ablation", "additive")
    report = {}
    for c in COHORTS:
        rng = np.random.default_rng(SEED)
        cohort = [r for r in rows if c == "combined" or r["cohort"] == c]
        y = [r["label"] for r in cohort]
        draws = rng.integers(0, len(cohort), size=(4000,len(cohort)))
        k = len(set(y))
        cd = rng.integers(0, k, size=(4000,k))
        out = {key: paired(np.asarray([difference(r, a, b) for r in cohort]), y, draws, cd)
               for key,(a,b) in pairs.items()}
        out["native_baseline"] = paired(np.asarray([[r["baseline"][m] for m in METRICS] for r in cohort]),y,draws,cd)
        report[c] = out
    return report


def layer_data(rows):
    calc = {}
    for c in COHORTS:
        cohort = [r for r in rows if c == "combined" or r["cohort"] == c]
        out = {}
        for source in (5, 8):
            result = []
            for dose in (.25, .5, 1):
                for layer in range(source + 1, 13):
                    data = [next(x for x in r["flow"] if x["layer"] == layer and x["source_layer"] == source
                                 and x["dose"] == dose) for r in cohort]
                    avg = {k: scalar([a[k] for a in data]) for k in
                          ("dh_cls","dh_patch","ds_cls","ds_patch","da_cls","da_patch","dm_cls","dm_patch",
                           "patch_p90_write_norm","attention_rms")}
                    avg["attention_counter"] = sum(a["attention_counter_dot"] for a in data) / sum(a["input_power"] for a in data)
                    avg["mlp_counter"] = sum(a["mlp_counter_dot"] for a in data) / sum(a["after_attention_power"] for a in data)
                    avg["block_power_gain"] = sum(a["out_power"] for a in data) / sum(a["input_power"] for a in data)
                    avg["max_closure"] = max(a[k] for a in data for k in ("read_closure","write_closure","activation_closure"))
                    if dose == 1:
                        names = data[0]["group_writes"]
                        avg["group_writes"] = {n: scalar([a["group_writes"][n] for a in data]) for n in names}
                        counts = Counter(n for a in data for n in a["top_writers"])
                        consensus = {n for n,_ in counts.most_common(20)}
                        avg["top_twenty_overlap"] = scalar([len(consensus & set(a["top_writers"])) / 20 for a in data])
                        avg["most_frequent_writers"] = counts.most_common(10)
                    result.append(dict(layer=layer, dose=dose, **avg))
            out[str(source)] = result
        calc[c] = out
    return calc


def assay_consistency(rows, plans, layer_summary):
    out = {}
    reserve = [r for r in rows if r["cohort"] == "unused_reserve"]
    historic = [r for r in rows if r["cohort"] == "historical_clean_confirmation"]
    for source in ("5", "8"):
        means = {}
        for name, table in layer_summary.items():
            means[name] = {n:v for a in table[source] if a["dose"] == 1 for n,v in a["group_writes"].items()}
        order = list(plans["ranking"][source])
        class_cal = {r["label"]:r["source_response"][source] for r in plans["responses"]}
        res_labels = {r["label"] for r in reserve}
        labels = sorted(set(class_cal) & res_labels)
        reserve_by_class = [scalar([r["source_response"][source]["patch_rms"] for r in reserve if r["label"] == y])
                            for y in labels]
        res_ranks = [means["unused_reserve"][n] for n in order]
        hist_ranks = [means["historical_clean_confirmation"][n] for n in order]
        out[source] = dict(group_rank_correlation_calibration_reserve=rho([plans["ranking"][source][n] for n in order],res_ranks),
                           group_rank_correlation_reserve_historic=rho(res_ranks,hist_ranks),
                           group_rank_n=len(order), response_class_rank_rho=rho([class_cal[y] for y in labels],reserve_by_class),
                           response_class_n=len(labels),
                           immediate_read={cohort: {k: scalar([r["direct"][source][k] for r in selected])
                                       for k in selected[0]["direct"][source]}
                                       for cohort,selected in zip(COHORTS,(rows,reserve,historic))})
    return out


def control_energy(rows):
    if not rows[0]["control_rms"]:
        return {}
    out = {}
    for name, selected in [(c, [r for r in rows if c=="combined" or r["cohort"] == c]) for c in COHORTS]:
        out[name] = {}
        for key in ("same_size", "energy_1", "energy_2"):
            out[name][key] = {}
            for param in ("full_rms", "cls_rms"):
                num = sum(r["control_rms"][key][param] ** 2 for r in selected)
                den = sum(r["source_response"]["8"][param] ** 2 for r in selected)
                out[name][key][param + "_power_ratio"] = num / den
        out[name]["token_norm_max_residual_error"] = max(r["control_rms"]["token_norm_abs_error"] for r in selected)
        out[name]["global_scale_median"] = float(np.median([r["control_rms"]["norm_equalized_scale"] for r in selected]))
    return out


def run(root, dest):
    manifest = load(root / "samples.json")
    assert len({r["id"] for r in manifest["test"]}) == len(manifest["test"]) == 200
    assert len({r["label"] for r in manifest["test"]}) == 47
    assert len({r["id"] for r in manifest["calibration"]}) == 24
    assert {r["id"] for r in manifest["test"]}.isdisjoint(r["id"] for r in manifest["calibration"])
    report = {"cohorts": dict(Counter(r["cohort"] for r in manifest["test"])), "models": {}}
    for model in MODELS:
        plan = load(root / model / "plan.json")
        rows = check(root, model, manifest, plan)
        layers = layer_data(rows)
        report["models"][model] = dict(effects=effects(rows), layers=layers, energy=control_energy(rows),
                          functional_consistency=assay_consistency(rows, plan, layers),
                          checks=plan["verify"], repair=dict(plan["repair"], early=rows[0]["early_repair"]),
                          source_names=plan["sources"], dominant=plan.get("dominant_b08"))
        print(model, "verified", len(rows), "paired rows, 49 stratified patches and 3 full audit files", flush=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.root, args.output)
