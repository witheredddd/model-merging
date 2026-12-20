"""Unified Task Accuracy & Teacher Fidelity Evaluation (`common/evaluation.py`)."""
from __future__ import annotations

from typing import Any, Dict, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .model_io import UnifiedCLIPClassifier


@torch.no_grad()
def evaluate_classifier_accuracy(
    classifier: UnifiedCLIPClassifier,
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device = torch.device("cpu"),
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates top-1 task accuracy and cross-entropy loss."""
    classifier.eval().to(device)
    ds = Subset(dataset, list(range(max_samples))) if (max_samples and max_samples < len(dataset)) else dataset
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    correct = 0
    total = 0
    loss_sum = 0.0
    for pixels, labels in loader:
        pixels = pixels.to(device)
        labels = labels.to(device)
        logits = classifier(pixels)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
        loss_sum += float(loss.item())

    return {
        "num_samples": total,
        "num_correct": correct,
        "accuracy": round(correct / max(total, 1), 5),
        "cross_entropy": round(loss_sum / max(total, 1), 6),
    }


@torch.no_grad()
def evaluate_teacher_fidelity(
    student_clf: UnifiedCLIPClassifier,
    teacher_clf: UnifiedCLIPClassifier,
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device = torch.device("cpu"),
    temperature: float = 1.0,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates functional fidelity of a reconstructed/dictionary student against an original expert teacher."""
    student_clf.eval().to(device)
    teacher_clf.eval().to(device)
    ds = Subset(dataset, list(range(max_samples))) if (max_samples and max_samples < len(dataset)) else dataset
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    kl_sum = 0.0
    cos_sum = 0.0
    agree_sum = 0
    stu_correct = 0
    tea_correct = 0
    total = 0

    for pixels, labels in loader:
        pixels = pixels.to(device)
        labels = labels.to(device)

        stu_emb = student_clf.forward_image_embeds(pixels)
        tea_emb = teacher_clf.forward_image_embeds(pixels)

        stu_logits = student_clf.logit_scale * F.linear(stu_emb, student_clf.zeroshot_head_weight)
        tea_logits = teacher_clf.logit_scale * F.linear(tea_emb, teacher_clf.zeroshot_head_weight)

        p_tea = F.softmax(tea_logits / temperature, dim=-1)
        log_p_stu = F.log_softmax(stu_logits / temperature, dim=-1)
        kl_batch = F.kl_div(log_p_stu, p_tea, reduction="sum") * (temperature ** 2)

        cos_batch = (stu_emb * tea_emb).sum(dim=-1).sum()
        stu_pred = stu_logits.argmax(dim=-1)
        tea_pred = tea_logits.argmax(dim=-1)

        kl_sum += float(kl_batch.item())
        cos_sum += float(cos_batch.item())
        agree_sum += int((stu_pred == tea_pred).sum().item())
        stu_correct += int((stu_pred == labels).sum().item())
        tea_correct += int((tea_pred == labels).sum().item())
        total += int(labels.numel())

    denom = max(total, 1)
    return {
        "num_samples": total,
        "kl_teacher_to_student": round(kl_sum / denom, 6),
        "top1_agreement": round(agree_sum / denom, 5),
        "embed_cosine_mean": round(cos_sum / denom, 6),
        "student_accuracy": round(stu_correct / denom, 5),
        "teacher_accuracy": round(tea_correct / denom, 5),
        "accuracy_retention_diff": round((stu_correct - tea_correct) / denom, 5),
    }
