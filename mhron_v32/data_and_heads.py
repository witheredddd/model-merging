import os
import sys
import types
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

try:
    import datasets as _hf_datasets
    if not hasattr(_hf_datasets, "load_dataset"):
        raise ImportError("datasets missing load_dataset")
except ImportError:
    _stub_datasets = types.ModuleType("datasets")
    _stub_datasets.load_dataset = lambda *args, **kwargs: (_ for _ in ()).throw(
        ImportError("HuggingFace datasets is not installed on this machine")
    )
    sys.modules["datasets"] = _stub_datasets

MERGING_FR_ROOT = "/root/autodl-tmp/merging-fr"
if MERGING_FR_ROOT not in sys.path:
    sys.path.insert(0, MERGING_FR_ROOT)

from src.datasets.registry import get_dataset
from src.datasets.templates import get_templates
from src.models.heads import build_classification_head
from src.models.modeling import ClassificationHead, ImageEncoder

TASKS_4 = ["DTD", "MNIST", "SVHN", "EuroSAT"]


def load_clip_and_heads(
    cache_dir: str = "/root/autodl-tmp/hbnn_clip_v2/cache/heads",
    device: torch.device = torch.device("cuda"),
) -> Tuple[ImageEncoder, Dict[str, ClassificationHead]]:
    os.makedirs(cache_dir, exist_ok=True)
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    enc = ImageEncoder("ViT-B-16", keep_lang=True)
    enc.model.eval()
    enc.model.to(device)

    heads: Dict[str, ClassificationHead] = {}
    for task in TASKS_4:
        val_name = f"{task}Val"
        head_path = os.path.join(cache_dir, f"head_{val_name}.pt")
        if os.path.exists(head_path):
            head = torch.load(head_path, map_location=device, weights_only=False)
        else:
            head = build_classification_head(
                enc.model, val_name, get_templates(val_name), data_loc, device
            )
            torch.save(head, head_path)
        for p in head.parameters():
            p.requires_grad_(False)
        head.eval()
        head.to(device)
        heads[task] = head

    if hasattr(enc.model, "transformer"):
        delattr(enc.model, "transformer")
    return enc, heads


def load_4task_datasets(
    preprocess,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Dict[str, object]:
    """Load *Val datasets (train_loader = training split, test_loader = validation split)."""
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    datasets_dict = {}
    for task in TASKS_4:
        val_name = f"{task}Val"
        datasets_dict[task] = get_dataset(
            val_name, preprocess, location=data_loc, batch_size=batch_size, num_workers=num_workers
        )
    return datasets_dict


def load_4task_test_datasets(
    preprocess,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Dict[str, object]:
    """Load true held-out test datasets (DTD, MNIST, SVHN, EuroSAT) strictly for Stage D final eval."""
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    datasets_dict = {}
    for task in TASKS_4:
        datasets_dict[task] = get_dataset(
            task, preprocess, location=data_loc, batch_size=batch_size, num_workers=num_workers
        )
    return datasets_dict


def sample_train_calibration_batch(
    datasets_dict: Dict[str, object],
    n_per_task: int = 32,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """
    Deterministically sample calibration images strictly from each task's training split
    (NEVER validation or test splits), recording dataset splits, sample indices, and seed.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    imgs_all: List[torch.Tensor] = []
    meta_indices: Dict[str, List[int]] = {}
    meta_sizes: Dict[str, int] = {}

    for task in TASKS_4:
        ds = datasets_dict[task]
        assert hasattr(ds, "train_dataset"), f"{task} missing train_dataset"
        train_ds = ds.train_dataset
        n_total = len(train_ds)
        assert n_total >= n_per_task
        perm = torch.randperm(n_total, generator=gen)[:n_per_task].tolist()
        meta_indices[task] = perm
        meta_sizes[task] = n_total
        for idx in perm:
            item = train_ds[idx]
            img = item[0] if isinstance(item, (tuple, list)) else item["images"]
            imgs_all.append(img.float().cpu())

    calib_tensor = torch.stack(imgs_all, dim=0)
    metadata = {
        "seed": seed,
        "n_per_task": n_per_task,
        "total_images": calib_tensor.shape[0],
        "tasks": list(TASKS_4),
        "split_source": [f"{t}Val.train_dataset" for t in TASKS_4],
        "dataset_sizes": meta_sizes,
        "indices": meta_indices,
    }
    return calib_tensor, metadata


@torch.no_grad()
def evaluate_task(
    vit_wrapper,
    head: ClassificationHead,
    loader,
    device: torch.device,
    dW1: torch.Tensor = None,
    dW2: torch.Tensor = None,
    use_bf16: bool = True,
) -> Dict[str, float]:
    vit_wrapper.eval()
    total_correct = 0
    total_loss = 0.0
    total_n = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        feats = vit_wrapper(imgs, dW1, dW2, use_bf16=use_bf16)
        logits = head(feats)
        loss = F.cross_entropy(logits.float(), labels, reduction="sum")
        preds = logits.argmax(dim=-1)
        total_correct += int((preds == labels).sum().item())
        total_loss += float(loss.item())
        total_n += int(labels.numel())
    return {
        "acc": 100.0 * total_correct / max(total_n, 1),
        "ce": total_loss / max(total_n, 1),
        "n": total_n,
    }
