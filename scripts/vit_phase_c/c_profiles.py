"""Export the continuous signed read profiles, paired graph and compact audit records."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from c_path_summary import MODELS, PHASES, load_rows


FIELDS = ("cls_signed", "patch_signed", "patch_abs", "patch_positive_fraction")


def cohort_profile(root, model, phase):
    by_id = load_rows(root, model, phase)
    folder = root / model / phase
    assert by_id
    result, winners, separations = {}, {}, {}
    for image_id, row in by_id.items():
        by_receiver = {}
        with np.load(folder / f"{image_id}_signed_profiles.npz") as signal:
            for edge in row["edges"]:
                if not edge["receiver"].endswith("_mlp"):
                    continue
                path = edge["source"]+"__to__"+edge["receiver"]
                for what in ("s","a"):
                    key = f"{path}__direct__{what}"
                    raw = signal[key].astype(np.float64)
                    assert raw.shape == (4,3072)
                    raw[0] /= max(edge["removed"]["cls"],1e-9)
                    raw[1:3] /= max(edge["removed"]["patch"],1e-9)
                    # Keep the sign and magnitude of each receiver neuron without building groups.
                    if what == "a":
                        by_receiver.setdefault(edge["receiver"], []).append((key,raw[2].copy()))
                    if key in result:
                        result[key] += raw
                    else:
                        result[key] = raw
        for receiver, strains in by_receiver.items():
            response = np.stack([p for _,p in sorted(strains)])
            best = response.argmax(axis=0)
            total = response.sum(axis=0).clip(1e-12)
            top = np.partition(response,-2,axis=0)[-2:]
            margin = (top[1]-top[0])/total
            if receiver not in winners:
                winners[receiver]=np.zeros(response.shape,dtype=np.int32)
                separations[receiver]=np.zeros(response.shape,dtype=np.int32)
            index = np.arange(response.shape[1])
            winners[receiver][best,index] += 1
            separations[receiver][best,index] += margin >= .05
    profiles = {key:(z/len(by_id)).astype(np.float32) for key,z in result.items()}
    winning = {name: (winners[name]/len(by_id),separations[name]/len(by_id)) for name in winners}
    return profiles, sorted(by_id), winning


def paired_cos(a, b):
    sa, sb = np.linalg.norm(a,axis=0), np.linalg.norm(b,axis=0)
    good = (sa>1e-8) & (sb>1e-8)
    sim = np.sum(a[:,good]*b[:,good],axis=0)/(sa[good]*sb[good])
    if not sim.size:
        return dict(n=0,median=None,p10=None,p90=None)
    return dict(n=int(good.sum()), median=float(np.median(sim)),
                p10=float(np.quantile(sim,.10)), p90=float(np.quantile(sim,.90)))


def source_organization(response):
    total = response.sum(axis=0)
    p = response[:,total>1e-8] / total[total>1e-8]
    if not p.size:
        return dict(neurons=0, top_source_share_median=None, normalized_entropy_median=None,
                    two_sources_15pct_fraction=None)
    entropy = -np.sum(p*np.log(np.maximum(p,1e-12)),axis=0) / np.log(len(p))
    return dict(neurons=p.shape[1], top_source_share_median=float(np.median(p.max(axis=0))),
                normalized_entropy_median=float(np.median(entropy)),
                two_sources_15pct_fraction=float(((p>=.15).sum(axis=0)>=2).mean()),
                population_source_share=(p.mean(axis=1)).tolist())


def winner_stability(disc, confirm):
    a, _ = disc
    b, bc = confirm
    index = np.arange(a.shape[1])
    top = a.argmax(axis=0)
    clear = bc.sum(axis=0) > 0
    match_clear = bc[top,index][clear] / bc.sum(axis=0)[clear]
    return dict(discovery_modal_source_confirmation_fraction=float(np.median(b[top,index])),
                confirm_winner_population_mode_fraction=float(np.median(b.max(axis=0))),
                median_winner_agreement_resampled_confirmation_images=float(np.median(np.sum(b*b,axis=0))),
                confirm_clear_margin_rate=float(bc.sum(axis=0).mean()),
                discovery_modal_source_confirmation_clear_fraction=float(np.median(match_clear)) if clear.any() else None)


def aggregate(root):
    details, samples, winners = {}, {}, {}
    for model in MODELS:
        for phase in PHASES:
            details[model,phase], samples[model,phase], winners[model,phase] = cohort_profile(root,model,phase)
    assert all(samples[MODELS[0],p]==samples[MODELS[1],p] for p in PHASES)
    stats = {}
    for layer in range(5,13):
        key = f"B{layer:02}_mlp"
        names = sorted(n for n in details["base","discovery"] if f"__to__{key}__direct__s" in n)
        act = [n.removesuffix("__s")+"__a" for n in names]
        stats[key] = dict(source_count=len(names), source_order=[n.split("__to__")[0] for n in names], views={},
                          selectivity={m:{p:source_organization(np.stack([details[m,p][n][2] for n in act]))
                                          for p in PHASES} for m in MODELS},
                          image_dependence={m:winner_stability(winners[m,"discovery"][key],winners[m,"confirmation"][key])
                                            for m in MODELS})
        for index, view in ((0,"cls"),(1,"patch")):
            signals = {mode:np.stack([d[n][index] for n in names]) for mode,d in details.items()}
            stats[key]["views"][view] = {
                "within_base":paired_cos(signals["base","discovery"],signals["base","confirmation"]),
                "within_DTD":paired_cos(signals["self_DTD","discovery"],signals["self_DTD","confirmation"]),
                "between_checkpoints_confirmation":paired_cos(signals["base","confirmation"],signals["self_DTD","confirmation"]),
            }
    compact = {f"{m}__{p}__{k}":value for (m,p),records in details.items() for k,value in records.items()}
    compact.update({f"{m}__{p}__{k}__winner_frequencies":np.stack(value).astype(np.float32)
                    for (m,p),records in winners.items() for k,value in records.items()})
    for layer in range(6,13):
        node, prior = stats[f"B{layer:02}_mlp"], stats[f"B{layer-1:02}_mlp"]
        positions = [node["source_order"].index(src) for src in prior["source_order"]]
        persistence = {}
        for model in MODELS:
            previous = np.asarray(prior["selectivity"][model]["confirmation"]["population_source_share"])
            current = np.asarray(node["selectivity"][model]["confirmation"]["population_source_share"])
            continued=current[positions]
            persistence[model] = dict(old_sources_share=float(continued.sum()),
                population_profile_cosine=float((continued @ previous)/(np.linalg.norm(continued)*np.linalg.norm(previous))))
        node["adjacent_population_persistence"]=persistence
    return stats, compact


def export(root, output):
    stats, compact = aggregate(root)
    meta = dict(fields=FIELDS, winner_frequency_fields=("all_images","clear_margin_images_as_fraction_of_all"),
        description="Separate sample means. First three fields normalized by the "
        "RMS of the injected source at CLS or Patch, respectively. Fourth field is a fraction of Patch activations. "
        "Between-checkpoint comparison uses coordinate-preserving neurons. Cosine compares signed profiles across sources. "
        "Source selectivity uses absolute activation effects. Winner changes per image are descriptive, "
        "with a second count requiring a top-two gap of 5% of total absolute response. Adjacent persistence compares "
        "population shares over their common source set.",
        layers=stats)
    npz = root / "signed_receiver_profiles.npz"
    np.savez_compressed(npz, **compact)
    temp = output.with_suffix(".tmp")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for file in ("summary.json","signed_receiver_profiles.npz","git_commit.txt","run.log","smoke.log","run_provenance.json",
                     "flagged_base.json","flagged_base_native_check.json"):
            if (root/file).exists():
                z.write(root/file,"data/"+file)
        z.writestr("data/signed_profile_summary.json",json.dumps(meta,indent=2))
        for m in MODELS:
            for phase in ("smoke",*PHASES):
                folder=root/m/phase
                ordered=sorted(folder.glob("*.json"))
                z.writestr(f"data/{m}/{phase}.jsonl",b"".join(
                    json.dumps(json.loads(f.read_text()),separators=(",",":")).encode()+b"\n" for f in ordered))
                if phase=="smoke":
                    exemplar=sorted(folder.glob("*_anchor_full.npz"))[0]
                    slice_path=root/f"{m}_anchor_excerpt.npz"
                    with np.load(exemplar) as npz_file:
                        indices=np.array([0,1,19,55,106,156,196])
                        excerpt={k:npz_file[k][indices] for k in npz_file.files if k.startswith("anchor_0.5__")}
                    np.savez_compressed(slice_path,tokens=indices,**excerpt)
                    z.write(slice_path,f"data/{m}/anchor_excerpt.npz")
    with ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(output)
    print(f"Verified evidence {output} ({output.stat().st_size} bytes)",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    export(a.root,a.output)
