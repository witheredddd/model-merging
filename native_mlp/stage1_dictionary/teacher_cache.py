"""Stage 1 — Original Expert Final Visual Feature Cache (`stage1_dictionary/teacher_cache.py`).

Caches ONLY the original trained expert's final 512-d L2-normalized CLIP visual embeddings f_t(x)
on disjoint subsets of the training split (never touching the test split!), then immediately frees
the expert model from GPU memory so multi-expert dictionary learning uses O(1) teacher VRAM.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..common.model_io import (
    FrozenBaseBundle,
    UnifiedCLIPClassifier,
    check_non_mlp_identical_to_base,
    load_hf_task_splits,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import atomic_torch_save
from ..config import UnifiedExperimentConfig


@torch.no_grad()
def _extract_split_features(
    clf: UnifiedCLIPClassifier,
    dataset: Any,
    indices: list[int],
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    pixels_list, labels_list, embeds_list = [], [], []
    clf.eval().to(device)
    for px, lbl in loader:
        px_dev = px.to(device=device, dtype=torch.float32)
        emb = clf.forward_image_embeds(px_dev)
        pixels_list.append(px.float().cpu())
        labels_list.append(lbl.long().cpu())
        embeds_list.append(emb.float().cpu())

    pixels_all = torch.cat(pixels_list, dim=0)
    labels_all = torch.cat(labels_list, dim=0)
    embeds_all = torch.cat(embeds_list, dim=0)
    logits = clf.logit_scale * (embeds_all.to(device) @ clf.zeroshot_head_weight.t())
    preds = logits.argmax(dim=-1).cpu()
    acc = float((preds == labels_all).float().mean().item())
    return {
        "pixels": pixels_all,
        "labels": labels_all,
        "teacher_embeds": embeds_all,
        "teacher_acc": acc,
    }


def build_or_load_teacher_cache(
    cfg: UnifiedExperimentConfig,
    task: str,
    base_bundle: FrozenBaseBundle,
    device: torch.device,
) -> Dict[str, Any]:
    """Builds or loads cached final visual embeddings f_t(x) for original expert `task`."""
    cache_dir = cfg.work_path / "teacher_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{task}_teacher_cache.pt"
    ckpt_path = cfg.resolve_expert_ckpt(task)

    expected_meta = {
        "task": task,
        "expert_ckpt": str(ckpt_path.resolve()) if ckpt_path.exists() else str(ckpt_path),
        "train_n": int(cfg.stage1.train_images_per_task),
        "val_n": int(cfg.stage1.val_images_per_task),
        "probe_n": int(cfg.stage1.probe_images_per_task),
        "seed": int(cfg.stage1.seed),
    }

    if cache_file.exists():
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        if cached.get("meta") == expected_meta:
            return cached

    expert_vision = load_trained_vision_checkpoint(
        ckpt_path,
        base_vision_template=base_bundle.base_vision,
        cache_dir=cfg.registry.cache_dir,
        device=device,
    )
    non_mlp_audit = check_non_mlp_identical_to_base(expert_vision, base_bundle.base_vision)
    if not non_mlp_audit["all_non_mlp_bit_identical"] and not cfg.registry.allow_public_fallback:
        raise ValueError(
            f"Expert checkpoint for '{task}' ({ckpt_path}) modified non-MLP parameters "
            f"({len(non_mlp_audit['non_mlp_modified_tensors'])} tensors differ from base). "
            "Stage 1 requires MLP-only experts sharing the frozen base backbone!"
        )

    train_ds, _test_ds, _ = load_hf_task_splits(task, cfg, base_bundle.image_processor)
    total_avail = len(train_ds)
    rng = np.random.default_rng(cfg.stage1.seed + sum(ord(c) for c in task))
    perm = rng.permutation(total_avail).tolist()

    n_val = min(cfg.stage1.val_images_per_task, max(total_avail // 5, 1))
    n_trn = min(cfg.stage1.train_images_per_task, max(total_avail - n_val, 1))
    val_idx = perm[:n_val]
    trn_idx = perm[n_val : n_val + n_trn]
    prb_idx = trn_idx[: min(cfg.stage1.probe_images_per_task, len(trn_idx))]

    teacher_clf = UnifiedCLIPClassifier(
        vision_model=expert_vision,
        visual_projection_weight=base_bundle.visual_projection_weight,
        zeroshot_head_weight=base_bundle.heads[task],
        logit_scale=base_bundle.logit_scale,
    ).to(device)

    trn_pack = _extract_split_features(
        teacher_clf, train_ds, trn_idx, cfg.stage1.micro_batch_size, cfg.stage1.num_workers, device
    )
    val_pack = _extract_split_features(
        teacher_clf, train_ds, val_idx, cfg.stage1.micro_batch_size, cfg.stage1.num_workers, device
    )
    probe_pixels = trn_pack["pixels"][: len(prb_idx)].clone()

    payload: Dict[str, Any] = {
        "meta": expected_meta,
        "non_mlp_audit": non_mlp_audit,
        "train_pixels": trn_pack["pixels"],
        "train_labels": trn_pack["labels"],
        "train_teacher_embeds": trn_pack["teacher_embeds"],
        "train_teacher_acc": trn_pack["teacher_acc"],
        "val_pixels": val_pack["pixels"],
        "val_labels": val_pack["labels"],
        "val_teacher_embeds": val_pack["teacher_embeds"],
        "val_teacher_acc": val_pack["teacher_acc"],
        "probe_pixels": probe_pixels,
    }
    atomic_torch_save(cache_file, payload)

    del teacher_clf, expert_vision
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload
