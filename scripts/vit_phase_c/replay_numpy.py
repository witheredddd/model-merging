"""Continue staged CLS/patch replay with NumPy when torch workers are interrupted."""

import csv
import json
import mmap
import pickle
from collections import OrderedDict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open


def layer_norm(h, weight, bias):
    centered = h - h.mean(axis=-1, keepdims=True)
    return centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5) * weight + bias


def evaluate(h, params, removed):
    def norm(x, label):
        return layer_norm(x, params(label + ".weight"), params(label + ".bias"))

    def linear(x, label):
        return x @ params(label + ".weight").T + params(label + ".bias")

    ready = norm(h, "layer_norm1")
    q, k, v = [linear(ready, "self_attn." + name + "_proj").reshape(197, 12, 64).transpose(1, 0, 2)
               for name in "qkv"]
    logits = (q * 0.125) @ k.transpose(0, 2, 1)
    logits -= logits.max(axis=-1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=-1, keepdims=True)
    y = (logits @ v).transpose(1, 0, 2).reshape(197, 768)
    h = h + linear(y, "self_attn.out_proj")
    pre = linear(norm(h, "layer_norm2"), "mlp.fc1")
    a = pre / (1 + np.exp(-1.702 * pre))
    residual = linear(a, "mlp.fc2")
    if removed is not None:
        residual -= a[:, removed] @ params("mlp.fc2.weight")[:, removed].T
    return h + residual


def tensor_description(storage, offset, shape, stride, requires_grad, hooks):
    return storage, offset, shape, stride


class CheckpointLayout(pickle.Unpickler):
    def find_class(self, module, name):
        known = {("collections", "OrderedDict"): OrderedDict,
                 ("torch", "FloatStorage"): "float32",
                 ("torch._utils", "_rebuild_tensor_v2"): tensor_description}
        try:
            return known[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unsupported checkpoint class {module}.{name}") from None

    def persistent_load(self, record):
        kind, dtype, number, _, count = record
        assert kind == "storage" and dtype == "float32" and number.isdecimal()
        return number, count


def read_projection(path):
    with ZipFile(path) as archive:
        layout = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = layout.removesuffix("data.pkl")
        with archive.open(layout) as stream:
            storage, offset, shape, stride = CheckpointLayout(stream).load()["visual.proj"]
        assert shape == (768, 512) and stride == (512, 1)
        number, count = storage
        byte_order = archive.read(prefix + "byteorder")
        dtype = np.dtype({b"little": "<f4", b"big": ">f4"}[byte_order])
        flat = np.frombuffer(archive.read(prefix + "data/" + number), dtype=dtype, count=count)
    return flat[offset:offset + 768 * 512].reshape(shape)


def finish(weight_path, run, text_head, base_path, sources):
    states = np.load(run / "public_replay/layer_12.npy", mmap_mode="r")
    cls = states[:, :, 0, :].copy()
    with safe_open(weight_path, framework="numpy") as checkpoint:
        prefix = "vision_model.post_layernorm."
        hidden = layer_norm(cls, checkpoint.get_tensor(prefix + "weight"), checkpoint.get_tensor(prefix + "bias"))
    z = hidden @ read_projection(base_path)
    expected = np.load(run / "public_MNIST/output.npy", mmap_mode="r")[0].copy()
    np.testing.assert_allclose(z[0, 0], expected, atol=3e-5, rtol=1e-4)
    print("Maximum difference against C1 reference embedding", np.max(np.abs(z[0, 0] - expected)), flush=True)
    assert np.isfinite(z).all()
    with np.load(text_head) as readout:
        vectors, bias = readout["text_w"], readout["text_b"]
    selected = json.loads((run / "causal_splits.json").read_text())["DTD"]["test"]
    labels = np.asarray([r["label"] for r in selected])
    z = z[1:] / np.linalg.norm(z[1:], axis=-1, keepdims=True)
    logits = z @ vectors.T + bias
    index = np.arange(len(labels))[:, None], np.arange(logits.shape[1])[None, :], labels[:, None]
    correct = logits[index].copy()
    maximum = logits.max(axis=-1)
    loss = maximum + np.log(np.exp(logits - maximum[:, :, None]).sum(axis=-1)) - correct
    accuracy = logits.argmax(axis=-1) == labels[:, None]
    logits[index] = -np.inf
    values = np.stack([accuracy, loss, correct - logits.max(axis=-1)], axis=-1).astype(np.float64)
    rows = []
    rng = np.random.default_rng(20261202 + 87)
    for j, group in enumerate(sources, 1):
        diff = values[:, j] - values[:, 0]
        sample = rng.integers(0, len(diff), size=(1000, len(diff)))
        low, high = np.quantile(diff[sample].mean(axis=1), [.025, .975], axis=0)
        for i, metric in enumerate(("accuracy", "cross_entropy", "margin")):
            rows.append(dict(task="DTD", model="public_MNIST", group_source_model="public_MNIST",
                             source=group["group"], contrast="ablation_vs_ref", metric=metric, n=len(diff),
                             value=values[:, j, i].mean(), delta=diff[:, i].mean(), ci95_low=low[i], ci95_high=high[i]))
    with (run / "causal/public_MNIST/interventions.csv").open() as native:
        rows.extend({field: r.get(field, "public_MNIST") for field in rows[0]}
                    for r in csv.DictReader(native) if r["contrast"] == "ablation_vs_ref")
    output = run / "readout_part_public_MNIST.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"Saved DTD cross-task replay and MNIST native counterpart in {output}", flush=True)


def main(weight_path, run, text_head, base_path):
    stage = run / "public_replay"
    layers = sorted(stage.glob("layer_*.npy"))
    previous = int(layers[-1].stem.split("_")[-1])
    assert previous >= 7
    model = "public_MNIST"
    groups = {g["group"]: g for g in json.loads((run / "groups" / model / "groups.json").read_text())}
    with (run / "causal" / model / "interventions.csv").open() as stream:
        sources = [groups[r["source"]] for r in csv.DictReader(stream)
                   if r["metric"] == "margin" and r["contrast"] == "ablation_vs_ref"]
    masks = {(g["layer"], j): np.asarray(g["neurons"], dtype=np.intp) for j, g in enumerate(sources, 1)}
    for depth in range(previous + 1, 13):
        states = np.load(stage / f"layer_{depth - 1:02d}.npy", mmap_mode="r")
        assert states.shape[1] == 1 + len(sources)
        dest = stage / f"layer_{depth:02d}.npy"
        temp = dest.with_suffix(".partial")
        replacement = np.lib.format.open_memmap(temp, "w+", dtype=np.float32, shape=states.shape)
        with safe_open(weight_path, framework="numpy") as native:
            prefix = f"vision_model.encoder.layers.{depth - 1}."
            matrices = {name[len(prefix):]: native.get_tensor(name)
                        for name in native.keys() if name.startswith(prefix)}
            for i, batch in enumerate(states):
                for j, h in enumerate(batch):
                    replacement[i, j] = evaluate(h, matrices.__getitem__, masks.get((depth, j)))
                if (i + 1) % 7 == 0:
                    replacement.flush()
                    replacement._mmap.madvise(mmap.MADV_DONTNEED)
                    states._mmap.madvise(mmap.MADV_DONTNEED)
        replacement.flush()
        del replacement, states, matrices
        temp.replace(dest)
        print(f"NumPy replay block {depth}, saved {i+1} images", flush=True)
    finish(weight_path, run, text_head, base_path, sources)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4])
