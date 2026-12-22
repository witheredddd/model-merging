"""Unified 8-Task Dataset Pipelines, RRC Transforms & Stratified Splitting (`core/datasets.py`).

Fixes two engineering risks identified during the SUN397 audit:
  1. Stratified `train / val` splitting (`split_mode="stratified"`) with automatic split-index
     JSON persistence (`splits/{task}_{split_mode}_seed{seed}.json`) and class-balance diagnostics,
     preventing rare-class validation variance on 397-class SUN397 (strictly 45 train + 5 val/class).
  2. Safe regex class-name parsing for SUN397 (`parse_sun397_class_name`) instead of fragile
     hardcoded `folder_name[2:]` string slicing.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import CLIPImageProcessor

from .config import ExpertTrainSpec, ProjectConfig
from .architecture import CLIP_MEAN, CLIP_STD, atomic_write_json

ImageFile.LOAD_TRUNCATED_IMAGES = True


GTSRB_CLASS_NAMES: List[str] = [
    "red and white circle 20 kph speed limit",
    "red and white circle 30 kph speed limit",
    "red and white circle 50 kph speed limit",
    "red and white circle 60 kph speed limit",
    "red and white circle 70 kph speed limit",
    "red and white circle 80 kph speed limit",
    "end / de-restriction of 80 kph speed limit",
    "red and white circle 100 kph speed limit",
    "red and white circle 120 kph speed limit",
    "red and white circle red car and black car no passing",
    "red and white circle red truck and black car no passing",
    "red and white triangle road intersection warning",
    "white and yellow diamond priority road",
    "red and white upside down triangle yield right-of-way",
    "stop",
    "empty red and white circle",
    "red and white circle no truck entry",
    "red circle with white horizonal stripe no entry",
    "red and white triangle with exclamation mark warning",
    "red and white triangle with black left curve approaching warning",
    "red and white triangle with black right curve approaching warning",
    "red and white triangle with black double curve approaching warning",
    "red and white triangle rough / bumpy road warning",
    "red and white triangle car skidding / slipping warning",
    "red and white triangle with merging / narrow lanes warning",
    "red and white triangle with person digging / construction / road work warning",
    "red and white triangle with traffic light approaching warning",
    "red and white triangle with person walking warning",
    "red and white triangle with child and person walking warning",
    "red and white triangle with bicyle warning",
    "red and white triangle with snowflake / ice warning",
    "red and white triangle with deer warning",
    "white circle with gray strike bar no speed limit",
    "blue circle with white right turn arrow mandatory",
    "blue circle with white left turn arrow mandatory",
    "blue circle with white forward arrow mandatory",
    "blue circle with white forward or right turn arrow mandatory",
    "blue circle with white forward or left turn arrow mandatory",
    "blue circle with white keep right arrow mandatory",
    "blue circle with white keep left arrow mandatory",
    "blue circle with white arrows indicating a traffic circle",
    "white circle with gray strike bar indicating no passing for cars has ended",
    "white circle with gray strike bar indicating no passing for trucks has ended",
]


def parse_sun397_class_name(raw_folder_name: str) -> str:
    """Safely converts SUN397 directory names ('a_abbey', '/a/abbey', 'b_bedroom', 'abbey') into clean prompt text.

    Avoids the old `raw_folder_name[2:]` bug which silently truncated the first 2 characters whenever
    a directory lacked a single-letter `x_` prefix.
    """
    s = raw_folder_name.strip().strip("/")
    # Strip leading single-letter index bucket ('a_abbey' or 'a/abbey') only when actually present
    s = re.sub(r"^[a-zA-Z][_/]", "", s)
    # Hierarchical subcategories ('abbey' or 'airplane_cabin' or 'apartment_building/outdoor')
    s = s.replace("/", " ").replace("_", " ")
    cleaned = re.sub(r"\s+", " ", s).strip()
    if not cleaned:
        raise ValueError(f"Parsed empty SUN397 class name from '{raw_folder_name}'")
    return cleaned


def build_train_transform(spec: ExpertTrainSpec) -> transforms.Compose:
    """Builds unified RRC or deterministic CLIP training transform matching `ExpertTrainSpec`."""
    ops: List[Any] = []
    if spec.use_rrc:
        ops.append(
            transforms.RandomResizedCrop(
                size=(224, 224),
                scale=spec.rrc_scale,
                ratio=spec.rrc_ratio,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        )
        if spec.hflip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
    else:
        ops.extend([
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop((224, 224)),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])
    return transforms.Compose(ops)


def make_train_val_indices(
    labels: Sequence[int],
    *,
    task: str,
    seed: int = 42,
    val_count: Optional[int] = None,
    val_ratio: float = 0.10,
    split_mode: str = "stratified",
    save_dir: Optional[Path] = None,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Builds reproducible train/val indices (`stratified` or historical `unstratified`) and saves audit JSON."""
    y = np.asarray(labels, dtype=np.int64)
    n_total = int(len(y))
    n_classes = int(y.max()) + 1 if n_total > 0 else 0
    target_val = int(val_count) if val_count is not None else max(int(round(n_total * val_ratio)), 1)
    split_seed = int(seed) + sum(ord(c) for c in task)
    rng = np.random.default_rng(split_seed)

    if split_mode == "unstratified":
        perm = rng.permutation(n_total).tolist()
        val_idx = perm[:target_val]
        trn_idx = perm[target_val:]
    elif split_mode == "stratified":
        # Proportional per-class allocation summing exactly to `target_val`, minimum 1 sample per non-empty class
        cls_indices = [np.flatnonzero(y == c) for c in range(n_classes)]
        cls_sizes = np.array([len(ix) for ix in cls_indices], dtype=np.float64)
        raw_alloc = cls_sizes * (float(target_val) / max(float(n_total), 1.0))
        alloc = np.floor(raw_alloc).astype(np.int64)
        non_empty = cls_sizes > 0
        if target_val >= int(non_empty.sum()):
            alloc = np.where(non_empty & (alloc == 0), 1, alloc)
        # Adjust remainder by largest fractional parts so sum(alloc) == target_val
        diff = target_val - int(alloc.sum())
        frac = raw_alloc - np.floor(raw_alloc)
        if diff > 0:
            order = np.argsort(-frac, kind="mergesort")
            for c in order:
                if diff == 0:
                    break
                if alloc[c] < int(cls_sizes[c]):
                    alloc[c] += 1
                    diff -= 1
        elif diff < 0:
            order = np.argsort(frac, kind="mergesort")
            for c in order:
                if diff == 0:
                    break
                min_keep = 1 if (target_val >= int(non_empty.sum()) and cls_sizes[c] > 1) else 0
                if alloc[c] > min_keep:
                    alloc[c] -= 1
                    diff += 1

        val_idx, trn_idx = [], []
        for c, ix in enumerate(cls_indices):
            if len(ix) == 0:
                continue
            p_c = rng.permutation(ix).tolist()
            k_c = int(alloc[c])
            val_idx.extend(p_c[:k_c])
            trn_idx.extend(p_c[k_c:])
        # Shuffle combined train/val index lists deterministically so class order isn't grouped
        val_idx = rng.permutation(np.asarray(val_idx, dtype=np.int64)).tolist()
        trn_idx = rng.permutation(np.asarray(trn_idx, dtype=np.int64)).tolist()
    else:
        raise ValueError(f"Unsupported split_mode='{split_mode}' for index carving")

    val_counts = np.bincount(y[val_idx], minlength=max(n_classes, 1)) if val_idx else np.zeros(1, dtype=np.int64)
    trn_counts = np.bincount(y[trn_idx], minlength=max(n_classes, 1)) if trn_idx else np.zeros(1, dtype=np.int64)
    meta: Dict[str, Any] = {
        "task": task,
        "split_mode": split_mode,
        "base_seed": int(seed),
        "effective_split_seed": split_seed,
        "total_samples": n_total,
        "train_samples": len(trn_idx),
        "val_samples": len(val_idx),
        "num_classes": n_classes,
        "val_per_class_min": int(val_counts.min()),
        "val_per_class_max": int(val_counts.max()),
        "val_zero_sample_classes": int((val_counts == 0).sum()),
        "train_per_class_min": int(trn_counts.min()),
        "train_per_class_max": int(trn_counts.max()),
    }

    if save_dir is not None:
        out_file = Path(save_dir) / f"{task}_{split_mode}_seed{seed}.json"
        atomic_write_json(
            out_file,
            {**meta, "val_indices": val_idx, "train_indices": trn_idx},
        )
        meta["saved_split_file"] = str(out_file)

    return trn_idx, val_idx, meta


# --- 1. Dataset Wrappers (Streaming Disk Paths, In-RAM PIL & Deterministic Eval) ---

class PathListTransformDataset(Dataset):
    """Streams RGB PIL images directly from disk paths (keeps RAM flat on high-res SUN397/RESISC45)."""

    def __init__(self, samples: Sequence[Tuple[str, int]], transform: Any) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[int(idx)]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), int(label)


class InMemoryPILDataset(Dataset):
    """Applies dynamic RRC transforms on preloaded in-RAM RGB PIL tuples `(PIL.Image, label)`."""

    def __init__(self, items: Sequence[Tuple[Any, int]], transform: Any) -> None:
        self.items = list(items)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, lbl = self.items[int(idx)]
        return self.transform(img), int(lbl)


class IndexedRawTransformDataset(Dataset):
    """Applies dynamic transforms over selected indices of an underlying PIL-yielding dataset."""

    def __init__(self, raw_ds: Any, indices: Sequence[int], transform: Any) -> None:
        self.raw_ds = raw_ds
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        raw_idx = self.indices[int(idx)]
        item = self.raw_ds[raw_idx]
        if isinstance(item, dict):
            img = item.get("image", item.get("img"))
            lbl = item.get("label", item.get("labels"))
        else:
            img, lbl = item
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        return self.transform(img), int(lbl)


class ProcessorEvalDataset(Dataset):
    """Applies deterministic `CLIPImageProcessor` for validation/test evaluation."""

    def __init__(
        self,
        source: Any,
        image_processor: CLIPImageProcessor,
        is_path_samples: bool = False,
    ) -> None:
        self.source = source
        self.image_processor = image_processor
        self.is_path_samples = is_path_samples

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.is_path_samples:
            p, lbl = self.source[int(idx)]
            with Image.open(p) as im:
                pil_img = im.convert("RGB")
        else:
            item = self.source[int(idx)]
            if isinstance(item, dict):
                pil_img = item.get("image", item.get("img"))
                lbl = item.get("label", item.get("labels"))
            else:
                pil_img, lbl = item
            if hasattr(pil_img, "convert"):
                pil_img = pil_img.convert("RGB")
        px = self.image_processor(images=pil_img, return_tensors="pt")["pixel_values"].squeeze(0)
        return px, int(lbl)


# --- 2. Local & HuggingFace 8-Task Split Loaders ---

def load_gtsrb_raw_samples(datasets_root: Path, split: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    from torchvision.datasets.folder import make_dataset

    base = datasets_root / "gtsrb"
    if split == "train":
        tr_dir = base / "GTSRB" / "Training"
        cls_dirs = sorted(e.name for e in os.scandir(tr_dir) if e.is_dir())
        samples = make_dataset(str(tr_dir), extensions=(".ppm",), class_to_idx={c: i for i, c in enumerate(cls_dirs)})
    else:
        te_dir = base / "GTSRB" / "Final_Test" / "Images"
        with open(base / "GT-final_test.csv", encoding="utf-8") as f:
            samples = [
                (str(te_dir / row["Filename"]), int(row["ClassId"]))
                for row in csv.DictReader(f, delimiter=";", skipinitialspace=True)
            ]
    return samples, list(GTSRB_CLASS_NAMES)


def load_resisc45_raw_samples(datasets_root: Path, split: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    from torchvision.datasets import ImageFolder

    base = datasets_root / "resisc45"
    full = ImageFolder(root=str(base / "NWPU-RESISC45"))
    with open(base / f"resisc45-{split}.txt", encoding="utf-8") as f:
        valid_fns = {ln.strip() for ln in f if ln.strip()}
    samples = [(p, int(lbl)) for p, lbl in full.samples if os.path.basename(p) in valid_fns]
    class_names = [c.replace("_", " ") for c in full.classes]
    return samples, class_names


def _prettify_eurosat_to_openai(raw_class_name: str) -> str:
    parts = re.findall(r"[A-Z](?:[a-z]+|[A-Z]*(?=[A-Z]|$))", raw_class_name)
    out = " ".join(p.lower() for p in parts) if parts else raw_class_name.replace("_", " ").lower()
    if out.endswith("al"):
        out = out + " area"
    mapping = {
        "annual crop": "annual crop land",
        "forest": "forest",
        "herbaceous vegetation": "brushland or shrubland",
        "highway": "highway or road",
        "industrial area": "industrial buildings or commercial buildings",
        "pasture": "pasture land",
        "permanent crop": "permanent crop land",
        "residential area": "residential buildings or homes or apartments",
        "river": "river",
        "sea lake": "lake or sea",
    }
    return mapping.get(out, out)


def load_task_splits(
    task: str,
    cfg: ProjectConfig,
    image_processor: CLIPImageProcessor,
) -> Tuple[Dataset, Dataset, List[str]]:
    """Loads deterministic `(train_ds, test_ds, class_names)` for any of the 8 tasks."""
    ds_root = Path(cfg.local_datasets_root)

    if task == "cars" and (ds_root / "stanford_cars").exists():
        from torchvision.datasets import StanfordCars

        tr = StanfordCars(root=str(ds_root), split="train", download=False)
        te = StanfordCars(root=str(ds_root), split="test", download=False)
        return ProcessorEvalDataset(tr, image_processor), ProcessorEvalDataset(te, image_processor), [str(n) for n in tr.classes]

    if task == "mnist" and (ds_root / "MNIST").exists():
        from torchvision.datasets import MNIST

        tr = MNIST(root=str(ds_root), train=True, download=False)
        te = MNIST(root=str(ds_root), train=False, download=False)
        return ProcessorEvalDataset(tr, image_processor), ProcessorEvalDataset(te, image_processor), [str(i) for i in range(10)]

    if task == "dtd" and (ds_root / "dtd" / "train").exists():
        from torchvision.datasets import ImageFolder

        tr = ImageFolder(root=str(ds_root / "dtd" / "train"))
        te = ImageFolder(root=str(ds_root / "dtd" / "val"))
        idx_to_cls = {v: k for k, v in tr.class_to_idx.items()}
        cnames = [idx_to_cls[i].replace("_", " ") for i in range(len(idx_to_cls))]
        return ProcessorEvalDataset(tr, image_processor), ProcessorEvalDataset(te, image_processor), cnames

    if task == "eurosat" and (ds_root / "EuroSAT_splits" / "train").exists():
        from torchvision.datasets import ImageFolder

        tr = ImageFolder(root=str(ds_root / "EuroSAT_splits" / "train"))
        te = ImageFolder(root=str(ds_root / "EuroSAT_splits" / "test"))
        idx_to_cls = {v: k for k, v in tr.class_to_idx.items()}
        cnames = [_prettify_eurosat_to_openai(idx_to_cls[i]) for i in range(len(idx_to_cls))]
        return ProcessorEvalDataset(tr, image_processor), ProcessorEvalDataset(te, image_processor), cnames

    if task == "gtsrb" and (ds_root / "gtsrb" / "GTSRB" / "Training").exists():
        tr_s, cnames = load_gtsrb_raw_samples(ds_root, "train")
        te_s, _ = load_gtsrb_raw_samples(ds_root, "test")
        return ProcessorEvalDataset(tr_s, image_processor, True), ProcessorEvalDataset(te_s, image_processor, True), cnames

    if task == "resisc45" and (ds_root / "resisc45" / "NWPU-RESISC45").exists():
        tr_s, cnames = load_resisc45_raw_samples(ds_root, "train")
        te_s, _ = load_resisc45_raw_samples(ds_root, "test")
        return ProcessorEvalDataset(tr_s, image_processor, True), ProcessorEvalDataset(te_s, image_processor, True), cnames

    if task == "sun397" and (ds_root / "sun397" / "train").exists():
        from torchvision.datasets import ImageFolder

        tr = ImageFolder(root=str(ds_root / "sun397" / "train"))
        te = ImageFolder(root=str(ds_root / "sun397" / "val"))
        idx_to_cls = {v: k for k, v in tr.class_to_idx.items()}
        cnames = [parse_sun397_class_name(idx_to_cls[i]) for i in range(len(idx_to_cls))]
        return ProcessorEvalDataset(tr, image_processor), ProcessorEvalDataset(te, image_processor), cnames

    if task == "svhn" and (ds_root / "svhn" / "train_32x32.mat").exists():
        from torchvision.datasets import SVHN

        tr = SVHN(root=str(ds_root / "svhn"), split="train", download=False)
        te = SVHN(root=str(ds_root / "svhn"), split="test", download=False)
        return ProcessorEvalDataset(tr, image_processor), ProcessorEvalDataset(te, image_processor), [str(i) for i in range(10)]

    # HuggingFace Hub fallback
    from datasets import load_dataset

    ds_id = cfg.hf_dataset_ids[task]
    ds = load_dataset(ds_id, cache_dir=cfg.cache_dir)
    tr_raw, te_raw = ds["train"], ds["test"]
    lbl_feat = tr_raw.features["label"]
    if hasattr(lbl_feat, "names") and lbl_feat.names:
        cnames = [parse_sun397_class_name(str(n)) if task == "sun397" else str(n) for n in lbl_feat.names]
    elif task in ("mnist", "svhn"):
        cnames = [str(i) for i in range(10)]
    else:
        raise RuntimeError(f"Could not infer class names from HF dataset '{ds_id}'")
    return ProcessorEvalDataset(tr_raw, image_processor), ProcessorEvalDataset(te_raw, image_processor), cnames


def _encode_val_pixels(
    pil_items: Sequence[Tuple[Any, int]],
    image_processor: CLIPImageProcessor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pxs = [image_processor(images=img.convert("RGB"), return_tensors="pt")["pixel_values"].squeeze(0) for img, _ in pil_items]
    lbs = torch.tensor([int(lb) for _, lb in pil_items], dtype=torch.long)
    return torch.stack(pxs, dim=0).contiguous(), lbs


def build_expert_train_and_val_data(
    spec: ExpertTrainSpec,
    cfg: ProjectConfig,
    image_processor: CLIPImageProcessor,
) -> Tuple[Dataset, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Builds `(train_dataset_with_rrc, val_pixels_tensor, val_labels_tensor, split_meta)` for Stage 1 expert training.

    Strictly carves validation data from `train` (or official `val` on RESISC45), persists the exact split
    indices to `cfg.splits_path`, and never touches `test_ds`.
    """
    t0 = time.time()
    task = spec.task
    ds_root = Path(cfg.local_datasets_root)
    train_tf = build_train_transform(spec)
    cfg.splits_path.mkdir(parents=True, exist_ok=True)

    # Path-streaming tasks (SUN397, GTSRB, RESISC45, DTD, EuroSAT on local disk)
    if task == "resisc45" and (ds_root / "resisc45" / "NWPU-RESISC45").exists():
        tr_s, _ = load_resisc45_raw_samples(ds_root, "train")
        va_s, _ = load_resisc45_raw_samples(ds_root, "val")
        va_labels = [int(lb) for _, lb in va_s]
        if spec.split_mode == "official_val":
            # Stratified or seeded subset from official 6,300-image val split
            _, va_pick, meta = make_train_val_indices(
                va_labels,
                task=f"{task}_official_val",
                seed=spec.seed,
                val_count=spec.val_count or 2000,
                split_mode="unstratified" if not spec.save_dual_selectors and spec.val_count == 2000 else "stratified",
                save_dir=cfg.splits_path,
            )
            meta["split_mode"] = "official_val"
            meta["train_samples"] = len(tr_s)
        else:
            va_pick = list(range(len(va_s)))
            meta = {"task": task, "split_mode": "official_val_full", "train_samples": len(tr_s), "val_samples": len(va_s)}
        val_pil = []
        for idx in va_pick:
            with Image.open(va_s[idx][0]) as im:
                val_pil.append((im.convert("RGB"), int(va_s[idx][1])))
        val_px, val_lb = _encode_val_pixels(val_pil, image_processor)
        del val_pil
        return PathListTransformDataset(tr_s, train_tf), val_px, val_lb, {**meta, "load_sec": round(time.time() - t0, 2)}

    path_samples: Optional[List[Tuple[str, int]]] = None
    if task == "sun397" and (ds_root / "sun397" / "train").exists():
        from torchvision.datasets import ImageFolder

        path_samples = [(p, int(lb)) for p, lb in ImageFolder(root=str(ds_root / "sun397" / "train")).samples]
    elif task == "gtsrb" and (ds_root / "gtsrb" / "GTSRB" / "Training").exists():
        s_raw, _ = load_gtsrb_raw_samples(ds_root, "train")
        path_samples = [(p, int(lb)) for p, lb in s_raw]
    elif task == "dtd" and (ds_root / "dtd" / "train").exists():
        from torchvision.datasets import ImageFolder

        path_samples = [(p, int(lb)) for p, lb in ImageFolder(root=str(ds_root / "dtd" / "train")).samples]
    elif task == "eurosat" and (ds_root / "EuroSAT_splits" / "train").exists():
        from torchvision.datasets import ImageFolder

        path_samples = [(p, int(lb)) for p, lb in ImageFolder(root=str(ds_root / "EuroSAT_splits" / "train")).samples]

    if path_samples is not None:
        labels = [lb for _, lb in path_samples]
        trn_idx, val_idx, meta = make_train_val_indices(
            labels, task=task, seed=spec.seed, val_count=spec.val_count,
            val_ratio=spec.val_ratio, split_mode=spec.split_mode, save_dir=cfg.splits_path,
        )
        val_pil = []
        for idx in val_idx:
            with Image.open(path_samples[idx][0]) as im:
                val_pil.append((im.convert("RGB"), path_samples[idx][1]))
        val_px, val_lb = _encode_val_pixels(val_pil, image_processor)
        del val_pil
        trn_samples = [path_samples[i] for i in trn_idx]
        return PathListTransformDataset(trn_samples, train_tf), val_px, val_lb, {**meta, "load_sec": round(time.time() - t0, 2)}

    # Torchvision PIL datasets (Cars, MNIST, SVHN) or HuggingFace fallback
    raw_ds: Any = None
    labels_list: List[int] = []
    if task == "cars" and (ds_root / "stanford_cars").exists():
        from torchvision.datasets import StanfordCars

        raw_ds = StanfordCars(root=str(ds_root), split="train", download=False)
        labels_list = [int(s[1]) for s in raw_ds._samples]
    elif task == "mnist" and (ds_root / "MNIST").exists():
        from torchvision.datasets import MNIST

        raw_ds = MNIST(root=str(ds_root), train=True, download=False)
        labels_list = [int(t) for t in raw_ds.targets]
    elif task == "svhn" and (ds_root / "svhn" / "train_32x32.mat").exists():
        from torchvision.datasets import SVHN

        raw_ds = SVHN(root=str(ds_root / "svhn"), split="train", download=False)
        labels_list = [int(t) for t in raw_ds.labels]
    else:
        from datasets import load_dataset

        hf_tr = load_dataset(cfg.hf_dataset_ids[task], cache_dir=cfg.cache_dir)["train"]
        raw_ds = hf_tr
        lbl_col = "label" if "label" in hf_tr.column_names else "labels"
        labels_list = [int(x) for x in hf_tr[lbl_col]]

    trn_idx, val_idx, meta = make_train_val_indices(
        labels_list, task=task, seed=spec.seed, val_count=spec.val_count,
        val_ratio=spec.val_ratio, split_mode=spec.split_mode, save_dir=cfg.splits_path,
    )

    def _get_pil_and_lbl(ds_obj: Any, i: int) -> Tuple[Any, int]:
        item = ds_obj[int(i)]
        if isinstance(item, dict):
            im = item.get("image", item.get("img"))
            lb = item.get("label", item.get("labels"))
        else:
            im, lb = item
        rgb = im.convert("RGB")
        rgb.load()
        return rgb, int(lb)

    val_pil = [_get_pil_and_lbl(raw_ds, i) for i in val_idx]
    val_px, val_lb = _encode_val_pixels(val_pil, image_processor)
    del val_pil

    if len(trn_idx) <= 75000 and task in ("cars", "svhn", "mnist"):
        trn_pil = [_get_pil_and_lbl(raw_ds, i) for i in trn_idx]
        tr_dataset: Dataset = InMemoryPILDataset(trn_pil, train_tf)
    else:
        tr_dataset = IndexedRawTransformDataset(raw_ds, trn_idx, train_tf)

    return tr_dataset, val_px, val_lb, {**meta, "load_sec": round(time.time() - t0, 2)}
