import os
import sys
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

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

    # Drop language transformer after heads are built to save memory
    if hasattr(enc.model, "transformer"):
        delattr(enc.model, "transformer")
    return enc, heads


def load_4task_datasets(
    preprocess,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Dict[str, object]:
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    datasets_dict = {}
    for task in TASKS_4:
        val_name = f"{task}Val"
        ds = get_dataset(val_name, preprocess, location=data_loc, batch_size=batch_size, num_workers=num_workers)
        datasets_dict[task] = ds
    return datasets_dict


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
