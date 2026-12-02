"""Export one compact research bundle with raw per-image records and numeric checks."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from cplus_aggregate import MODELS, run
from cplus_model import HERE, Visual, quickgelu, save_npz


def audit_excerpt(model):
    folder = HERE / model
    rows = (json.loads(f.read_text()) for f in sorted((folder / "rows").glob("*.json")))
    selected = next(r for r in rows if r["detailed_tokens"] == 197)
    v = Visual(model)
    excerpt = {"image_id": np.array(selected["id"]), "label": np.array(selected["label"])}
    positions = np.array([0, 1, 18, 53, 98, 148, 196])
    neurons = np.arange(7, 3072, 79)
    dims = np.arange(3, 768, 37)
    excerpt.update(tokens=positions, neurons=neurons, output_dims=dims)
    errors = {}
    with np.load(folder / "traces" / f"{selected['id']}.npz") as src:
        for lag in (5,8):
            l = lag + 1
            j = l - 4
            b = v.blocks[l]
            key = f"ablate_B{lag:02}"
            assert src[key + "_layers"][0] == l
            slab = dict(h0=src["h"][j, positions], h1=src[key + "_h"][0, positions],
                        s0=src["s"][j, positions][:, neurons], s1=src[key + "_s"][0, positions][:, neurons],
                        a0=src["a"][j, positions], a1=src[key + "_a"][0, positions],
                        m0=src["m"][j, positions][:, dims], m1=src[key + "_m"][0, positions][:, dims],
                        w1=b.w1[neurons], w2=b.w2[dims], source_write=src[key+"_source"][positions])
            prefix=f"B{l:02}_"
            excerpt.update({prefix+n:a for n,a in slab.items()})
            dh = slab["h1"] - slab["h0"]
            ds = slab["s1"] - slab["s0"]
            da = slab["a1"] - slab["a0"]
            dm = slab["m1"] - slab["m0"]
            e = [float(np.max(np.abs(ds - dh @ slab["w1"].T))),
                 float(np.max(np.abs(da[:, neurons] - (quickgelu(slab["s0"]+ds) - slab["a0"][:,neurons])))),
                 float(np.max(np.abs(dm - da @ slab["w2"].T)))]
            assert max(e) < 4e-4
            errors[f"B{l:02}"] = e
    path = HERE / f"{model}_audit_excerpt.npz"
    save_npz(path, **excerpt)
    return path, dict(id=selected["id"], closure_max_abs=errors)


def main(output):
    aggregated = HERE / "summary.json"
    run(HERE, aggregated)
    excerpts = {model:audit_excerpt(model) for model in MODELS}
    temporary = output.with_suffix(".tmp")
    digests = {}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=5) as zipout:
        def add(name, content):
            digests[name] = hashlib.sha256(content).hexdigest()
            zipout.writestr(name, content)

        add("data/summary.json", aggregated.read_bytes())
        add("data/samples.json", (HERE / "samples.json").read_bytes())
        add("data/audit_checks.json", json.dumps({m:x[1] for m,x in excerpts.items()}, indent=2).encode())
        log = HERE / "run.log"
        if log.exists():
            add("logs/run.log", log.read_bytes())
        for model in MODELS:
            folder = HERE / model
            add(f"data/{model}/plan.json", (folder / "plan.json").read_bytes())
            add(f"data/{model}/paired_images.jsonl", b"".join(
                json.dumps(json.loads(f.read_text()), separators=(",",":"), ensure_ascii=False).encode()+b"\n"
                for f in sorted((folder / "rows").glob("*.json"))))
            add(f"data/{model}/numeric_excerpt.npz", excerpts[model][0].read_bytes())
        for name in ("cplus.py", "cplus_model.py", "cplus_aggregate.py", "cplus_export.py", "replay_numpy.py"):
            add("code/"+name, (HERE/name).read_bytes())
        zipout.writestr("bundle_checksums.json", json.dumps(digests, indent=2))
    with ZipFile(temporary) as z:
        assert z.testzip() is None
    temporary.replace(output)
    print(output, output.stat().st_size, flush=True)


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
