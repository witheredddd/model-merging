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
    result = {}
    for image_id, row in by_id.items():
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
                    if key in result:
                        result[key] += raw
                    else:
                        result[key] = raw
    return {key:(z/len(by_id)).astype(np.float32) for key,z in result.items()}, sorted(by_id)


def paired_cos(a, b):
    sa, sb = np.linalg.norm(a,axis=0), np.linalg.norm(b,axis=0)
    good = (sa>1e-8) & (sb>1e-8)
    sim = np.sum(a[:,good]*b[:,good],axis=0)/(sa[good]*sb[good])
    return dict(n=int(good.sum()), median=float(np.median(sim)),
                p10=float(np.quantile(sim,.10)), p90=float(np.quantile(sim,.90)))


def aggregate(root):
    details, samples = {}, {}
    for model in MODELS:
        for phase in PHASES:
            details[model,phase], samples[model,phase] = cohort_profile(root,model,phase)
    assert all(samples[MODELS[0],p]==samples[MODELS[1],p] for p in PHASES)
    stats = {}
    for layer in range(5,13):
        key = f"B{layer:02}_mlp"
        names = sorted(n for n in details["base","discovery"] if f"__to__{key}__direct__s" in n)
        stats[key] = dict(source_count=len(names), views={})
        for index, view in ((0,"cls"),(1,"patch")):
            signals = {mode:np.stack([d[n][index] for n in names]) for mode,d in details.items()}
            stats[key]["views"][view] = {
                "within_base":paired_cos(signals["base","discovery"],signals["base","confirmation"]),
                "within_DTD":paired_cos(signals["self_DTD","discovery"],signals["self_DTD","confirmation"]),
                "between_checkpoints_confirmation":paired_cos(signals["base","confirmation"],signals["self_DTD","confirmation"]),
            }
    compact = {f"{m}__{p}__{k}":value for (m,p),records in details.items() for k,value in records.items()}
    return stats, compact


def export(root, output):
    stats, compact = aggregate(root)
    meta = dict(fields=FIELDS, description="Separate sample means. First three fields normalized by the "
        "RMS of the injected source at CLS or Patch, respectively. Fourth field is a fraction of Patch activations. "
        "Between-checkpoint comparison uses coordinate-preserving neurons. Cosine compares signed profiles across sources.",
        layers=stats)
    npz = root / "signed_receiver_profiles.npz"
    np.savez_compressed(npz, **compact)
    temp = output.with_suffix(".tmp")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for file in ("summary.json","signed_receiver_profiles.npz","git_commit.txt","run.log","smoke.log"):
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
