"""CPU-only streaming ViT activation pilot; caches factors and sampled token rows."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import ImageFolder, MNIST
from torchvision import transforms
from safetensors.torch import load_file
from PIL import Image

ROOT = Path.cwd()
V1 = ROOT / "results/vit_residual_geometry_diagnosis_v1"
V2 = ROOT / "results/vit_intra_task_residual_mechanism_v2"
V3 = ROOT / "results/vit_classification_interface_v3"
V4 = Path(__file__).resolve().parent
BASE = ROOT / "models/checkpoints/ViT-B-16/pretrained.pt"
DTD = ROOT / "results/ONLINE_CONSTRAINTS_20261112/adamw_42/best.pt"
MN = V1 / "weights/mnist.safetensors"
MODEL_NAMES = ("base", "self_DTD", "public_MNIST")
LAYERS = range(4, 13)
SEED = 20261202
T, D, M, H = 197, 768, 3072, 12


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


def public_visual(path, projection):
    incoming = load_file(str(path))
    rows = {k.removeprefix("vision_model."): v for k, v in incoming.items()}
    dst = {"proj": projection}
    for k, src in {"class_embedding": "embeddings.class_embedding",
                   "positional_embedding": "embeddings.position_embedding.weight",
                   "conv1.weight": "embeddings.patch_embedding.weight"}.items():
        dst[k] = rows.pop(src)
    for p in ("weight", "bias"):
        dst[f"ln_pre.{p}"] = rows.pop(f"pre_layrnorm.{p}")
        dst[f"ln_post.{p}"] = rows.pop(f"post_layernorm.{p}")
    for n in range(12):
        a, b = f"transformer.resblocks.{n}.", f"encoder.layers.{n}."
        for p in ("weight", "bias"):
            dst[a + "attn.in_proj_" + p] = torch.cat(
                [rows.pop(b + f"self_attn.{q}_proj.{p}") for q in ("q", "k", "v")])
            for k, src in {"attn.out_proj": "self_attn.out_proj", "ln_1": "layer_norm1",
                           "ln_2": "layer_norm2", "mlp.c_fc": "mlp.fc1",
                           "mlp.c_proj": "mlp.fc2"}.items():
                dst[f"{a}{k}.{p}"] = rows.pop(f"{b}{src}.{p}")
    assert set(rows) <= {"embeddings.position_ids"}
    return dst


def load_visual(name):
    from open_clip.transformer import VisionTransformer
    audit = load_json(V2 / "run/model_audit.json")
    assert digest(BASE) == audit["base_sha256"]
    native = torch.load(BASE, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("visual."): v for k, v in native.items() if k.startswith("visual.")}
    if name == "self_DTD":
        sha = digest(DTD)
        assert sha == audit["self_sha256"]
        expert = torch.load(DTD, map_location="cpu", weights_only=True, mmap=True)["visual"]
        assert len(expert) == 48 and set(expert) == set(audit["parameter_names"])
        state.update({k.removeprefix("model.visual."): v for k, v in expert.items()})
    elif name == "public_MNIST":
        sha = digest(MN)
        assert sha == load_json(V1 / "run/protocol.json")["weights"]["MNIST"]["sha256"]
        state = public_visual(MN, state["proj"])
    else:
        sha = audit["base_sha256"]
    with torch.device("meta"):
        visual = VisionTransformer(224, 16, D, 12, H, 4., output_dim=512, act_layer=QuickGELU)
    visual.load_state_dict(state, strict=True, assign=True)
    assert {p.device.type for p in visual.parameters()} == {"cpu"}
    return visual.eval().requires_grad_(False), sha


def dataset_objects():
    prep = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                               transforms.CenterCrop(224), transforms.ToTensor(),
                               transforms.Normalize((.48145466,.4578275,.40821073),
                                                    (.26862954,.26130258,.27577711))])
    dtd = ImageFolder(ROOT / "datasets/dtd/val")
    mn = MNIST(str(ROOT / "datasets"), train=False)
    return {"DTD": dtd, "MNIST": mn}, prep


def input_image(data, prep, row):
    pic, y = data[row["task"]][row["id"]]
    assert int(y) == row["label"]
    pic = pic.convert("RGB")
    if row["cohort"] == "transform":
        if row["task"] == "DTD":
            pic = transforms.functional.hflip(pic)
        else:
            pic = transforms.functional.affine(pic, 0, [2, 0], 1., [0., 0.])
    return prep(pic)[None]


def select_manifest(output, datasets):
    path = output / "samples.json"
    if path.exists():
        return load_json(path)
    source = V2 / "phase_b/phase_b_split_manifest.json"
    old = load_json(source)["tasks"]
    rng = np.random.default_rng(SEED)
    rows = []
    for task, dataset in datasets.items():
        y = np.asarray(dataset.targets)
        labels = np.unique(y).tolist()
        reserve = np.array(old[task]["final_reserve_untouched"]["ids"], dtype=int)
        if task == "DTD":
            disc = old[task]["discovery_clean"]
            conf = old[task]["confirmation_clean"]
            assert y[disc["ids"]].tolist() == disc["labels"] and y[conf["ids"]].tolist() == conf["labels"]
            pools = [("discovery", np.array(disc["ids"]), 2),
                     ("confirmation", np.array(conf["ids"]), 2), ("reserve", reserve, 1)]
        else:
            pools = [("discovery", reserve, 4), ("confirmation", reserve, 4)]
        used = set()
        for cohort, pool, take in pools:
            selected = []
            for cls in labels:
                candidates = [int(i) for i in pool[y[pool] == cls] if i not in used]
                if not candidates:
                    assert (task, cohort) == ("DTD", "reserve")
                    continue
                chosen = rng.choice(candidates, take, replace=False).tolist()
                used.update(chosen)
                selected.extend(chosen)
            for i in rng.permutation(selected):
                row = {"task": task, "cohort": cohort, "id": int(i), "label": int(y[i]),
                       "tokens": [0, *(rng.choice(np.arange(1, T), 3, replace=False).tolist())]}
                if task == "DTD":
                    row["file"] = str(Path(dataset.samples[i][0]).relative_to(ROOT))
                rows.append(row)
    for task in ("DTD", "MNIST"):
        pool = [row for row in rows if row["task"] == task and row["cohort"] == "confirmation"]
        for i in rng.choice(len(pool), 8, replace=False):
            row = dict(pool[i], cohort="transform")
            if task == "DTD":
                row["tokens"] = [p if p == 0 else 1 + 14 * ((p - 1) // 14) + 13 - (p - 1) % 14
                                 for p in row["tokens"]]
            rows.append(row)
    for i, row in enumerate(rows):
        row["cache_index"] = i
    meta = dict(seed=SEED, phase_b_manifest_sha256=digest(source), rows=rows,
                notes={"DTD_discovery_confirmation": "Phase B clean partitions reused, disjoint in new fit",
                       "DTD_reserve": "previously unused 45-class reserve, separate from full coverage",
                       "MNIST": "two disjoint samples from previously unused official test reserve",
                       "transform": "paired confirmation repeat, DTD flip / MNIST +2 pixel translation"})
    write_json(path, meta)
    return meta


def prefix_embed(v, x):
    z = v.conv1(x).flatten(2).transpose(1, 2)
    return v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), z], 1) +
                    v.positional_embedding).transpose(0, 1)


def attn_parts(block, h):
    t, b, _ = h.shape
    qkv = F.linear(block.ln_1(h), block.attn.in_proj_weight, block.attn.in_proj_bias)
    qkv = qkv.reshape(t, b, 3, H, D // H).permute(2, 1, 3, 0, 4)
    q, k, val = qkv.unbind(0)
    prob = ((q * .125) @ k.transpose(-1, -2)).softmax(-1)
    return qkv, prob, val, prob @ val


def compose_attention(block, heads):
    b, _, t, _ = heads.shape
    concat = heads.permute(2, 0, 1, 3).reshape(t, b, D)
    return block.ls_1(block.attn.out_proj(concat))


def mlp_parts(block, h):
    s = block.mlp.c_fc(block.ln_2(h))
    a = list(block.mlp.children())[1](s)
    return s, a, block.ls_2(block.mlp.c_proj(a))


def finish(v, h):
    return v.ln_post(h[0]) @ v.proj


def make_map(directory, name, dtype, shape):
    return np.lib.format.open_memmap(directory / f"{name}.npy", "w+", dtype=dtype, shape=shape)


@torch.inference_mode()
def capture(name, output):
    start = time.monotonic()
    datasets, prep = dataset_objects()
    manifest = select_manifest(output, datasets)
    rows = manifest["rows"]
    v, sha = load_visual(name)
    sub = output / name
    sub.mkdir(exist_ok=True)
    maps = {}
    specs = {"preact": (np.float32, (9, len(rows), 4, M)),
             "patch_peak": (np.float16, (9, len(rows), M)),
             "patch_peak_token": (np.uint8, (9, len(rows), M)),
             "qkv": (np.float16, (9, len(rows), 3, 4, D)),
             "attention_rows": (np.float16, (9, len(rows), H, 4, T)),
             "head_write_norm": (np.float32, (9, len(rows), H, 4)),
             "write_weights": (np.float32, (9, D, M)),
             "read_sketch": (np.float32, (9, M, 24)),
             "output": (np.float32, (len(rows), 512))}
    for key, (dtype, shape) in specs.items():
        maps[key] = make_map(sub, key, dtype, shape)
    rng = torch.Generator().manual_seed(SEED + 111)
    project = torch.randn(D, 24, generator=rng) / np.sqrt(24.)
    for li, b in enumerate(v.transformer.resblocks[3:]):
        maps["write_weights"][li] = b.mlp.c_proj.weight.numpy()
        maps["read_sketch"][li] = (b.mlp.c_fc.weight @ project).numpy()
    max_error = 0.
    t0 = time.monotonic()
    for i, row in enumerate(rows):
        x = input_image(datasets, prep, row)
        h = prefix_embed(v, x)
        tk = torch.tensor(row["tokens"])
        for j, block in enumerate(v.transformer.resblocks):
            if j < 3:
                h = block(h)
                continue
            li = j - 3
            qkv, prob, val, out = attn_parts(block, h)
            h = h + compose_attention(block, out)
            s, a, r = mlp_parts(block, h)
            h = h + r
            pk, ix = a[1:, 0].max(0)
            maps["preact"][li, i] = s[:, 0].index_select(0, tk).numpy()
            maps["patch_peak"][li, i] = pk.numpy()
            maps["patch_peak_token"][li, i] = ix.numpy() + 1
            maps["qkv"][li, i] = qkv[:, 0].index_select(2, tk).transpose(1, 2).reshape(3, 4, D).numpy()
            maps["attention_rows"][li, i] = prob[0].index_select(1, tk).numpy()
            ov = block.attn.out_proj.weight.view(D, H, D // H).permute(1, 2, 0)
            maps["head_write_norm"][li, i] = (out[0].index_select(1, tk) @ ov).norm(dim=-1).numpy()
        logits_state = finish(v, h)
        maps["output"][i] = logits_state[0].numpy()
        if i in (0, 1):
            actual = v(x)
            assert torch.allclose(logits_state, actual, atol=3e-5, rtol=1e-4)
            max_error = max(max_error, (logits_state - actual).abs().max().item())
        if (i + 1) % 24 == 0:
            print(name, i + 1, "/", len(rows), round(time.monotonic() - t0, 1), flush=True)
    for data in maps.values():
        data.flush()
    write_json(sub / "done.json", dict(model=name, checkpoint_sha256=sha, n=len(rows),
               elapsed_s=time.monotonic() - start, stream_s=time.monotonic() - t0,
               max_forward_error=max_error, rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--output", type=Path, default=V4 / "run")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_threads()
    capture(args.model, args.output)


if __name__ == "__main__":
    main()
