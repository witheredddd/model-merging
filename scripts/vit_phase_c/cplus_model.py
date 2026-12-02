"""CPU ViT checkpoint loading, input provenance and exact block calculations."""

import hashlib
import json
import mmap
import os
import struct
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from replay_numpy import CheckpointLayout


ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PREVIOUS = RESULTS / "vit_functional_groups_cpu_v4/run"
V2 = RESULTS / "vit_intra_task_residual_mechanism_v2"
BASE = ROOT / "models/checkpoints/ViT-B-16/pretrained.pt"
EXPERT = RESULTS / "ONLINE_CONSTRAINTS_20261112/adamw_42/best.pt"
HEAD = RESULTS / "vit_classification_interface_v3/cache/DTD.npz"
SEED = 20261203
IMG = ROOT / "datasets/dtd/val"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, rows):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as fd:
        value = hashlib.file_digest(fd, "sha256").hexdigest()
        os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return value


class Checkpoint:
    def __init__(self, path, namespace, prefix):
        self.fd = path.open("rb")
        self.mapping = mmap.mmap(self.fd.fileno(), 0, access=mmap.ACCESS_READ)
        self.params = {}
        with ZipFile(self.fd) as archive:
            layout = next(s for s in archive.namelist() if s.endswith("/data.pkl"))
            root = layout.removesuffix("data.pkl")
            with archive.open(layout) as f:
                descriptions = CheckpointLayout(f).load()
            if namespace:
                descriptions = descriptions[namespace]
            dtype = np.dtype({b"little": "<f4", b"big": ">f4"}[archive.read(root + "byteorder")])
            for key, (storage, offset, shape, stride) in descriptions.items():
                if not key.startswith(prefix):
                    continue
                number, count = storage
                info = archive.getinfo(root + "data/" + number)
                assert info.compress_type == ZIP_STORED and info.file_size == count * dtype.itemsize
                header = self.mapping[info.header_offset:info.header_offset + 30]
                name_len, extra_len = struct.unpack_from("<HH", header, 26)
                start = info.header_offset + 30 + name_len + extra_len
                self.params[key.removeprefix(prefix)] = np.ndarray(shape, dtype, self.mapping,
                    offset=start + offset * dtype.itemsize, strides=tuple(s * dtype.itemsize for s in stride))


def norm(x, w, b):
    c = x - x.mean(axis=-1, keepdims=True)
    return c / np.sqrt((c * c).mean(axis=-1, keepdims=True) + 1e-5) * w + b


def quickgelu(x):
    return x / (1 + np.exp(np.clip(-1.702 * x, -87, 87)))


class Block:
    def __init__(self, state, layer):
        prefix = f"transformer.resblocks.{layer-1}."
        self.p = {k.removeprefix(prefix): val for k, val in state.items() if k.startswith(prefix)}
        self.w1 = self.p["mlp.c_fc.weight"]
        self.w2 = self.p["mlp.c_proj.weight"]
        self.b1 = self.p["mlp.c_fc.bias"]
        self.b2 = self.p["mlp.c_proj.bias"]
        assert self.w1.shape == (3072, 768) and self.w2.shape == (768, 3072)

    def layernorm(self, x, key):
        return norm(x, self.p[key + ".weight"], self.p[key + ".bias"])

    def project_attention(self, x):
        p = self.p
        qkv = self.layernorm(x, "ln_1") @ p["attn.in_proj_weight"].T + p["attn.in_proj_bias"]
        q, k, v = qkv.reshape(197, 3, 12, 64).transpose(1, 2, 0, 3)
        logits = (q * .125) @ k.transpose(0, 2, 1)
        logits -= logits.max(axis=-1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=-1, keepdims=True)
        values = (logits @ v).transpose(1, 0, 2).reshape(197, 768)
        return values @ p["attn.out_proj.weight"].T + p["attn.out_proj.bias"]

    def write(self, a, ix):
        return a[:, ix] @ self.w2[:, ix].T

    def run(self, x):
        at = self.project_attention(x)
        h = self.layernorm(x + at, "ln_2")
        s = h @ self.w1.T + self.b1
        a = quickgelu(s)
        m = a @ self.w2.T + self.b2
        return dict(x=x, attn=at, h=h, s=s, a=a, m=m, out=(x + at) + m)


class Visual:
    def __init__(self, model):
        audit = read_json(V2 / "run/model_audit.json")
        expected_base = audit["base_sha256"]
        assert sha(BASE) == expected_base
        self.sources = [Checkpoint(BASE, None, "visual.")]
        self.p = self.sources[0].params.copy()
        self.hashes = {"base": expected_base, "head_cache": sha(HEAD)}
        if model == "self_DTD":
            expected = audit["self_sha256"]
            assert sha(EXPERT) == expected
            self.hashes[model] = expected
            expert = Checkpoint(EXPERT, "visual", "model.visual.")
            assert len(expert.params) == 48 and set(expert.params).issubset(self.p)
            self.sources.append(expert)
            self.p.update(expert.params)
        self.blocks = {l: Block(self.p, l) for l in range(1, 13)}
        with np.load(HEAD) as f:
            self.text = f["text_w"]
            self.bias = f["text_b"]

    def prefix(self, image):
        patches = image.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, 768)
        v = patches @ self.p["conv1.weight"].reshape(768, 768).T
        x = np.concatenate((self.p["class_embedding"][None], v)) + self.p["positional_embedding"]
        return norm(x, self.p["ln_pre.weight"], self.p["ln_pre.bias"])

    def embed(self, x):
        return norm(x[0], self.p["ln_post.weight"], self.p["ln_post.bias"]) @ self.p["proj"]

    def metrics(self, x, label):
        v = self.embed(x)
        logits = (v / np.linalg.norm(v)) @ self.text.T + self.bias
        correct = logits[label]
        max_logit = logits.max()
        loss = max_logit + np.log(np.exp(logits - max_logit).sum()) - correct
        acc = logits.argmax() == label
        logits[label] = -np.inf
        return {"margin": float(correct - logits.max()), "ce": float(loss), "accuracy": int(acc)}

    def baseline(self, sample):
        x = self.prefix(image_tensor(sample["file"]))
        trace = {}
        for l, block in self.blocks.items():
            step = block.run(x)
            x = step["out"]
            if l >= 4:
                trace[l] = step
        return trace


def image_tensor(file):
    with Image.open(ROOT / file) as original:
        image = original.convert("RGB")
    w, h = image.size
    if min(w, h) != 224:
        w, h = (224, int(224 * h / w)) if w <= h else (int(224 * w / h), 224)
        image = image.resize((w, h), Image.Resampling.BICUBIC)
    left, top = int(round((w - 224) / 2)), int(round((h - 224) / 2))
    image = image.crop((left, top, left + 224, top + 224))
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.
    mean = np.asarray([.48145466, .4578275, .40821073], np.float32)[:, None, None]
    std = np.asarray([.26862954, .26130258, .27577711], np.float32)[:, None, None]
    return (x - mean) / std


def stratified_tokens(sample_id):
    rng = np.random.default_rng(SEED + sample_id)
    i, j = np.indices((7, 7))
    row = i * 2 + rng.integers(0, 2, (7, 7))
    col = j * 2 + rng.integers(0, 2, (7, 7))
    return np.r_[0, (1 + row * 14 + col).ravel()]


def sample_manifest(path):
    if path.exists():
        return read_json(path)
    prior_manifest = V2 / "phase_b/phase_b_split_manifest.json"
    prior = read_json(prior_manifest)["tasks"]["DTD"]
    folders = sorted(p for p in IMG.iterdir() if p.is_dir())
    rows = []
    for label, folder in enumerate(folders):
        for file in sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
            rows.append(dict(id=len(rows), label=label, category=folder.name, file=str(file.relative_to(ROOT))))
    old_rows = [r for r in read_json(PREVIOUS / "samples.json")["rows"] if r["task"] == "DTD"]
    assert all(rows[r["id"]]["file"] == r["file"] and rows[r["id"]]["label"] == r["label"] for r in old_rows)
    for key in ("discovery_clean", "confirmation_clean"):
        assert [rows[i]["label"] for i in prior[key]["ids"]] == prior[key]["labels"]
    used = {r["id"] for r in old_rows}
    used.update(r["id"] for r in read_json(PREVIOUS / "causal_splits.json")["DTD"]["test"])
    rng = np.random.default_rng(SEED)
    seen = np.asarray([rows[i]["label"] for i in range(len(rows))])
    fresh = [int(i) for i in rng.permutation(prior["final_reserve_untouched"]["ids"]) if i not in used]
    confirm = [int(i) for i in rng.permutation(prior["confirmation_clean"]["ids"]) if i not in used]
    discovery = [int(i) for i in rng.permutation(prior["discovery_clean"]["ids"]) if i not in used]
    existing = np.bincount(seen[fresh], minlength=len(folders))
    selected = []
    for _ in range(200 - len(fresh)):
        i = min(confirm, key=lambda n: existing[seen[n]])
        confirm.remove(i)
        selected.append(i)
        existing[seen[i]] += 1
    picks, classes = [], set()
    for i in discovery:
        if int(seen[i]) not in classes:
            picks.append(i)
            classes.add(int(seen[i]))
            if len(picks) == 24:
                break
    sets = {"calibration": picks, "unused_reserve": fresh, "historical_clean_confirmation": selected}
    assert sum(len(x) for x in sets.values()) == len(set().union(*sets.values())) == 224
    assert not set().union(*sets.values()) & used and len(set(seen[fresh + selected])) == 47
    feed = [dict(rows[i], cohort=cohort) for cohort, ids in sets.items() for i in ids]
    test = feed[24:]
    test = [test[j] for j in rng.permutation(len(test))]
    data = dict(seed=SEED, source_split_sha256=sha(prior_manifest), calibration=feed[:24], test=test,
                sentinels=old_rows[:6], previous_reserve=len(prior["final_reserve_untouched"]))
    write_json(path, data)
    return data


def save_npz(path, **data):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez(out, **data)
        out.flush()
        os.fsync(out.fileno())
        os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    temp.replace(path)
