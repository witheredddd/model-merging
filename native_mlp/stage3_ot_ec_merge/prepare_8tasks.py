"""Stage 0 & Stage 1 Preparation for 8-Task Merging
(`cars [E2 88.47%], mnist, dtd, eurosat, gtsrb, resisc45, sun397, svhn`).

1. Promote `cars_mlp_ablation_seed42/e2_base_improved_vision` -> `checkpoints/mlp_only_cars_e2_vision`
   (leaving old `mlp_only_cars_vision` untouched!).
2. Build local OpenAI CLIP zero-shot heads for `gtsrb, resisc45, sun397, svhn`.
3. Train the 4 missing MLP-only experts (`gtsrb, resisc45, sun397, svhn`) using the E2 improved recipe:
   - Strictly 48 MLP tensors trainable, all 151 non-MLP tensors bit-identical to `base_vision`.
   - AdamW(lr=1e-5, wd_2d=0.1, wd_bias=0.0, grad_clip=1.0), effective_batch=128 (64 x 2), bf16.
   - NO horizontal flip on `gtsrb` and `svhn`; RandomResizedCrop + RandomHorizontalFlip on `resisc45` and `sun397`.
   - Pre-registered checkpoint selection: min `val_cross_entropy` (tie-break: max `val_accuracy`).
   - Official `test_ds` evaluated strictly ONCE per newly trained expert after selection.
4. Build dedicated fresh teacher caches in `<work_dir>/teacher_caches_8task/{task}_teacher_cache.pt`
   (recording & checking `expert_ckpt` so `E2` Cars cache is guaranteed fresh).
5. Build a FRESH 8-task progressive shared dictionary `checkpoints/shared_dictionary_8tasks.pt`
   (starting with `cars` E2, then appending `mnist, dtd, eurosat, gtsrb, resisc45, sun397, svhn`),
   strictly asserting `val_mse <= 0.005` and `writeback rel_l2_embed_diff < 1e-4` on all 8 tasks.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder, SVHN
from torchvision.transforms import InterpolationMode
from transformers import CLIPImageProcessor, CLIPTokenizer

from ..common.evaluation import evaluate_classifier_accuracy
from ..common.model_io import (
    LOCAL_DATASETS_ROOT,
    LOCAL_OPENAI_CLIP_PATH,
    TASK_PROMPT_TEMPLATES,
    UnifiedCLIPClassifier,
    build_zeroshot_head,
    check_non_mlp_identical_to_base,
    configure_mlp_only_trainable_,
    load_frozen_base_bundle,
    load_gtsrb_raw_samples,
    load_hf_task_splits,
    load_local_openai_clip_as_hf,
    load_resisc45_raw_samples,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage0_diagnosis.cars_mlp_teacher_ablation import (
    CLIP_MEAN,
    CLIP_STD,
    InMemoryPILDataset,
    _cosine_lr_with_warmup,
    _extract_trainable_state_cpu,
    _restore_state_,
    build_mlp_param_groups,
    eval_tensor_dataset,
    select_min_val_ce,
)
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage1_dictionary.train_progressive import (
    CandidateSharePair,
    _fidelity_tolerance,
    _measure_dict_vs_native_writeback,
    _passes_fidelity,
    _validate_entry,
    collect_sharing_candidates,
    evaluate_task_on_val_cache,
)

TASKS_8: Tuple[str, ...] = ("cars", "mnist", "dtd", "eurosat", "gtsrb", "resisc45", "sun397", "svhn")
NEW_TASKS_4: Tuple[str, ...] = ("gtsrb", "resisc45", "sun397", "svhn")

NEW_TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "gtsrb": {
        "hflip": False,
        "scale": (0.85, 1.0),
        "ratio": (0.85, 1.18),
        "max_steps": 2400,
        "warmup_steps": 200,
        "eval_every": 200,
        "val_count": 2664,
    },
    "resisc45": {
        "hflip": True,
        "scale": (0.8, 1.0),
        "ratio": (0.75, 4.0 / 3.0),
        "max_steps": 2400,
        "warmup_steps": 200,
        "eval_every": 200,
        "val_count": 2000,  # seeded subset from official resisc45-val (6,300)
    },
    "sun397": {
        "hflip": True,
        "scale": (0.8, 1.0),
        "ratio": (0.75, 4.0 / 3.0),
        "max_steps": 2800,
        "warmup_steps": 250,
        "eval_every": 200,
        "val_count": 1985,
    },
    "svhn": {
        "hflip": False,
        "scale": (0.9, 1.0),
        "ratio": (0.9, 1.11),
        "max_steps": 2800,
        "warmup_steps": 250,
        "eval_every": 200,
        "val_count": 5000,
    },
}


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


def build_task_train_transform(task: str) -> transforms.Compose:
    sp = NEW_TASK_SPECS[task]
    ops: List[Any] = [
        transforms.RandomResizedCrop(
            size=(224, 224),
            scale=sp["scale"],
            ratio=sp["ratio"],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    ]
    if sp["hflip"]:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)])
    return transforms.Compose(ops)


def resolve_8task_expert_ckpt(cfg, task: str) -> Path:
    if task == "cars":
        return cfg.checkpoints_path / "mlp_only_cars_e2_vision"
    return cfg.checkpoints_path / f"mlp_only_{task}_vision"


def promote_cars_e2_checkpoint(cfg) -> Path:
    src = cfg.work_path / "cars_mlp_ablation_seed42" / "e2_base_improved_vision"
    dst = cfg.checkpoints_path / "mlp_only_cars_e2_vision"
    if dst.exists() and (dst / "model.safetensors").exists():
        print(f"[prep-8t] found existing {dst.name}", flush=True)
        return dst
    if not src.exists():
        raise FileNotFoundError(f"Expected Cars E2 checkpoint at {src}")
    shutil.copytree(src, dst)
    print(f"[prep-8t] promoted Cars E2 -> {dst} (old mlp_only_cars_vision preserved untouched)", flush=True)
    return dst


def build_missing_heads(cfg, tasks: Sequence[str], device: torch.device) -> Dict[str, Any]:
    missing = [t for t in tasks if not (cfg.heads_path / f"{t}_zeroshot_head.pt").exists()]
    if not missing:
        print(f"[prep-8t-heads] all heads exist for {list(tasks)}", flush=True)
        return {"built": []}

    proj_ck = torch.load(cfg.resolve_projection_path(), map_location="cpu", weights_only=True)
    ref_proj = proj_ck["visual_projection_weight"].float()
    ref_scale = float(proj_ck["logit_scale"])
    clip_full = load_local_openai_clip_as_hf(LOCAL_OPENAI_CLIP_PATH)

    proj_diff = float((clip_full.visual_projection.weight.detach().float().cpu() - ref_proj).abs().max().item())
    scale_diff = abs(float(clip_full.logit_scale.detach().exp().item()) - ref_scale)
    if proj_diff > 1e-6 or scale_diff > 1e-4:
        raise RuntimeError(f"Projection mismatch: proj_diff={proj_diff}, scale_diff={scale_diff}")

    tok_caches = [
        cfg.registry.cache_dir,
        "/root/autodl-tmp/native_mlp/hf_cache",
        str(Path(cfg.registry.work_dir).resolve().parents[1] / "hf_cache"),
    ]
    tokenizer = None
    for tc in tok_caches:
        if Path(tc).exists():
            try:
                tokenizer = CLIPTokenizer.from_pretrained(cfg.registry.base_model_id, cache_dir=tc, local_files_only=True)
                print(f"[prep-8t-heads] loaded local CLIPTokenizer from {tc}", flush=True)
                break
            except Exception:
                continue
    if tokenizer is None:
        raise RuntimeError("Could not load local CLIPTokenizer from any cache path")

    proc_dir = cfg.checkpoints_path / "image_processor"
    image_processor = CLIPImageProcessor.from_pretrained(
        str(proc_dir) if proc_dir.exists() else cfg.registry.base_model_id,
        cache_dir=cfg.registry.cache_dir,
    )

    built = []
    for task in missing:
        _tr, _te, class_names = load_hf_task_splits(task, cfg, image_processor)
        head_w = build_zeroshot_head(clip_full, tokenizer, class_names, TASK_PROMPT_TEMPLATES[task], device)
        out_p = cfg.heads_path / f"{task}_zeroshot_head.pt"
        atomic_torch_save(out_p, {
            "task": task,
            "class_names": class_names,
            "zeroshot_head_weight": head_w,
            "visual_projection_weight": ref_proj,
            "logit_scale": ref_scale,
        })
        built.append({"task": task, "num_classes": len(class_names), "path": str(out_p)})
        print(f"[prep-8t-heads] saved {out_p.name} ({len(class_names)} classes)", flush=True)

    del clip_full
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"built": built, "proj_max_diff": proj_diff, "scale_diff": scale_diff}


class PathListTransformDataset(torch.utils.data.Dataset):
    """Streams RGB PIL images directly from disk (avoids high-res RAM spikes on SUN397)."""
    def __init__(self, samples: List[Tuple[str, int]], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        p, lb = self.samples[int(idx)]
        im = Image.open(p).convert("RGB")
        return self.transform(im), int(lb)


def _load_pil_train_val_for_task(
    task: str,
    image_processor: CLIPImageProcessor,
    seed: int = 42,
) -> Tuple[Any, torch.Tensor, torch.Tensor, bool]:
    """Returns `(train_source, val_px, val_lb, is_path_list)` keeping RAM tiny on large high-res tasks."""
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True

    t0 = time.time()
    sp = NEW_TASK_SPECS[task]
    rng = np.random.default_rng(seed + sum(ord(c) for c in task))

    def _to_val_tensor(items: List[Tuple[Any, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        pxs = [image_processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0) for img, _ in items]
        lbs = torch.tensor([int(lb) for _, lb in items], dtype=torch.long)
        return torch.stack(pxs, dim=0).contiguous(), lbs

    if task == "sun397":
        ds = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "sun397" / "train"))
        perm = rng.permutation(len(ds.samples)).tolist()
        nv = sp["val_count"]
        val_raw = []
        for idx in perm[:nv]:
            im = Image.open(ds.samples[idx][0]).convert("RGB"); im.load()
            val_raw.append((im, int(ds.samples[idx][1])))
        trn_paths = [(ds.samples[idx][0], int(ds.samples[idx][1])) for idx in perm[nv:]]
        val_px, val_lb = _to_val_tensor(val_raw)
        del val_raw
        print(f"[prep-8t-load] {task}: train={len(trn_paths)} streaming paths, val={tuple(val_px.shape)} in {time.time()-t0:.1f}s", flush=True)
        return trn_paths, val_px, val_lb, True
    elif task == "svhn":
        sv = SVHN(root=str(LOCAL_DATASETS_ROOT / "svhn"), split="train", download=False)
        perm = rng.permutation(len(sv)).tolist()
        nv = sp["val_count"]
        val_raw = [(sv[idx][0].convert("RGB"), int(sv[idx][1])) for idx in perm[:nv]]
        trn_raw = [(sv[idx][0].convert("RGB"), int(sv[idx][1])) for idx in perm[nv:]]
        val_px, val_lb = _to_val_tensor(val_raw)
        del val_raw
        print(f"[prep-8t-load] {task}: train={len(trn_raw)} PIL (in-RAM 32x32), val={tuple(val_px.shape)} in {time.time()-t0:.1f}s", flush=True)
        return trn_raw, val_px, val_lb, False
    elif task == "gtsrb":
        samples, _ = load_gtsrb_raw_samples("train")
        perm = rng.permutation(len(samples)).tolist()
        nv = sp["val_count"]
        val_raw = []
        for idx in perm[:nv]:
            im = Image.open(samples[idx][0]).convert("RGB"); im.load()
            val_raw.append((im, int(samples[idx][1])))
        trn_paths = [(samples[idx][0], int(samples[idx][1])) for idx in perm[nv:]]
        val_px, val_lb = _to_val_tensor(val_raw)
        del val_raw
        return trn_paths, val_px, val_lb, True
    elif task == "resisc45":
        tr_s, _ = load_resisc45_raw_samples("train")
        va_s, _ = load_resisc45_raw_samples("val")
        va_pick = rng.choice(len(va_s), min(sp["val_count"], len(va_s)), replace=False).tolist()
        val_raw = []
        for idx in va_pick:
            im = Image.open(va_s[idx][0]).convert("RGB"); im.load()
            val_raw.append((im, int(va_s[idx][1])))
        val_px, val_lb = _to_val_tensor(val_raw)
        del val_raw
        return [(p, int(lb)) for p, lb in tr_s], val_px, val_lb, True
    else:
        raise ValueError(f"Unsupported task: {task}")


def train_new4_mlp_experts(
    cfg,
    device: torch.device,
    *,
    resume: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    rep_path = cfg.reports_path / "mlp_only_training_8tasks_new4_report.json"
    report: Dict[str, Any] = json.loads(rep_path.read_text(encoding="utf-8")) if (resume and rep_path.exists()) else {"tasks": {}}
    bundle = load_frozen_base_bundle(cfg, NEW_TASKS_4, device=device)
    base_vision = bundle.base_vision.cpu().float().requires_grad_(False).eval()

    for task in NEW_TASKS_4:
        ckpt_dir = resolve_8task_expert_ckpt(cfg, task)
        if resume and (ckpt_dir / "model.safetensors").exists() and task in report.get("tasks", {}):
            print(f"[prep-8t-exp] resuming existing '{task}' (test_acc={report['tasks'][task]['final_heldout_test_eval']['accuracy']:.5f})", flush=True)
            continue

        sp = NEW_TASK_SPECS[task]
        t0 = time.time()
        configure_precision(disable_tf32=True, seed=seed + sum(ord(c) for c in task))
        trn_src, val_px, val_lb, is_paths = _load_pil_train_val_for_task(task, bundle.image_processor, seed=seed)

        vision = deepcopy(base_vision).to(device).float()
        clf = UnifiedCLIPClassifier(
            vision, bundle.visual_projection_weight, bundle.heads[task], logit_scale=bundle.logit_scale
        ).to(device)
        freeze_scope = configure_mlp_only_trainable_(clf)
        assert freeze_scope["trainable_tensor_count"] == 48 and not freeze_scope["non_mlp_leaked_tensors"]

        param_groups, pg_counts = build_mlp_param_groups(clf, weight_decay_2d=0.1)
        assert pg_counts == {"weight_tensors_wd": 24, "bias_tensors_no_wd": 24}
        opt = torch.optim.AdamW(param_groups, lr=1e-5)

        tf = build_task_train_transform(task)
        tr_ds = PathListTransformDataset(trn_src, tf) if is_paths else InMemoryPILDataset(trn_src, tf)
        loader = DataLoader(
            tr_ds,
            batch_size=64, shuffle=True, num_workers=(6 if is_paths else 4), drop_last=True, pin_memory=(device.type == "cuda"),
        )
        it = iter(loader)

        v0 = eval_tensor_dataset(clf, val_px, val_lb, device, batch_size=128)
        curve = [{"step": 0, "lr": 0.0, "train_loss": None, "val_accuracy": v0["accuracy"], "val_cross_entropy": v0["cross_entropy"], "elapsed_sec": round(time.time() - t0, 2)}]
        best_rec = curve[0]
        best_state = _extract_trainable_state_cpu(clf.vision_model)
        max_steps = int(sp["max_steps"])
        warmup = int(sp["warmup_steps"])
        eval_every = int(sp["eval_every"])
        print(f"\n[prep-8t-exp] START '{task}': hflip={sp['hflip']} scale={sp['scale']} steps={max_steps} val0={v0['accuracy']:.5f} (ce={v0['cross_entropy']:.4f})", flush=True)

        loss_win: List[float] = []
        for step in range(max_steps):
            lr_cur = 1e-5 * _cosine_lr_with_warmup(step, max_steps=max_steps, warmup_steps=warmup)
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            clf.train()
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _m in range(2):
                try:
                    px, lb = next(it)
                except StopIteration:
                    it = iter(loader)
                    px, lb = next(it)
                px = px.to(device=device, dtype=torch.float32, non_blocking=True)
                lb = lb.to(device=device, dtype=torch.long, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = clf(px)
                    loss = F.cross_entropy(logits, lb) / 2.0
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite loss on {task} at step {step+1}")
                loss.backward()
                step_loss += float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_([p for p in clf.parameters() if p.requires_grad], 1.0)
            opt.step()
            loss_win.append(step_loss)

            if (step + 1) % eval_every == 0 or (step + 1) == max_steps:
                vr = eval_tensor_dataset(clf, val_px, val_lb, device, batch_size=128)
                avg_l = float(np.mean(loss_win))
                loss_win.clear()
                rec = {
                    "step": step + 1, "lr": lr_cur, "train_loss": round(avg_l, 6),
                    "val_accuracy": vr["accuracy"], "val_cross_entropy": vr["cross_entropy"],
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                curve.append(rec)
                is_better = (float(rec["val_cross_entropy"]), -float(rec["val_accuracy"])) < (
                    float(best_rec["val_cross_entropy"]), -float(best_rec["val_accuracy"])
                )
                if is_better:
                    best_rec = rec
                    best_state = _extract_trainable_state_cpu(clf.vision_model)
                print(
                    f"  [{task}] step {step+1:4d}/{max_steps} lr={lr_cur:.2e} tr={avg_l:.4f} "
                    f"val_acc={vr['accuracy']:.5f} val_ce={vr['cross_entropy']:.4f} "
                    f"(best={best_rec['val_cross_entropy']:.4f}@{best_rec['step']}){' *' if is_better else ''}",
                    flush=True,
                )

        _restore_state_(clf.vision_model, best_state)
        assert select_min_val_ce(curve)["step"] == best_rec["step"]
        nm_chk = check_non_mlp_identical_to_base(clf.vision_model, base_vision)
        if not nm_chk["all_non_mlp_bit_identical"]:
            raise RuntimeError(f"Non-MLP leaked on '{task}': {nm_chk}")
        if best_rec["val_accuracy"] <= v0["accuracy"]:
            raise RuntimeError(f"Expert '{task}' did not beat zero-shot on val: {v0['accuracy']} -> {best_rec['val_accuracy']}")

        # Evaluate official test_ds STRICTLY ONCE after selection
        _tr_unused, test_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        test_res = evaluate_classifier_accuracy(clf, test_ds, batch_size=128, num_workers=6, device=device)
        clf.vision_model.eval().save_pretrained(ckpt_dir)

        report["tasks"][task] = {
            "saved_checkpoint": str(ckpt_dir),
            "spec": sp,
            "zero_shot_val": v0,
            "selected_step": int(best_rec["step"]),
            "selected_val": best_rec,
            "final_heldout_test_eval": test_res,
            "reference_accuracies": cfg.registry.reference_accuracies.get(task, {}),
            "non_mlp_bit_identical_check": nm_chk,
            "freeze_scope": freeze_scope,
            "training_curve": curve,
            "wall_time_sec": round(time.time() - t0, 2),
        }
        atomic_write_json(rep_path, report)
        print(
            f"[prep-8t-exp] DONE '{task}': sel@{best_rec['step']} val={best_rec['val_accuracy']:.5f} "
            f"TEST_ACC={test_res['accuracy']:.5f} (ce={test_res['cross_entropy']:.4f}) nonMLP_id=True ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del clf, vision, opt, loader, tr_ds, trn_src, val_px, val_lb, test_ds
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return report


@torch.no_grad()
def build_or_load_8task_teacher_caches(cfg, bundle, device: torch.device) -> Dict[str, Dict[str, Any]]:
    """Dedicated `<work_dir>/teacher_caches_8task/` strictly from train_ds, checking `expert_ckpt` matches!"""
    cache_dir = cfg.work_path / "teacher_caches_8task"
    cache_dir.mkdir(parents=True, exist_ok=True)
    caches: Dict[str, Dict[str, Any]] = {}
    n_tr, n_va = 1024, 512

    for task in TASKS_8:
        ckpt_p = resolve_8task_expert_ckpt(cfg, task)
        cfile = cache_dir / f"{task}_teacher_cache.pt"
        if cfile.exists():
            obj = torch.load(cfile, map_location="cpu", weights_only=False)
            if obj.get("expert_ckpt") == str(ckpt_p) and obj["train_pixels"].shape[0] == n_tr and obj["val_pixels"].shape[0] == n_va:
                caches[task] = obj
                print(f"[prep-8t-cache] loaded fresh cache for '{task}' (val_acc={obj['val_teacher_acc']:.5f})", flush=True)
                continue

        t0 = time.time()
        train_ds, _test_unused, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        rng = np.random.default_rng(cfg.stage1.seed + sum(ord(c) for c in task) + 101)
        idx = rng.choice(len(train_ds), n_tr + n_va, replace=False)
        tr_idx, va_idx = idx[:n_tr].tolist(), idx[n_tr:].tolist()

        tr_px = torch.stack([train_ds[i][0] for i in tr_idx], dim=0).float()
        tr_lb = torch.tensor([int(train_ds[i][1]) for i in tr_idx], dtype=torch.long)
        va_px = torch.stack([train_ds[i][0] for i in va_idx], dim=0).float()
        va_lb = torch.tensor([int(train_ds[i][1]) for i in va_idx], dtype=torch.long)

        ev = load_trained_vision_checkpoint(ckpt_p, base_vision_template=bundle.base_vision, cache_dir=cfg.registry.cache_dir, device=device).float().eval()
        clf = UnifiedCLIPClassifier(ev, bundle.visual_projection_weight, bundle.heads[task], logit_scale=bundle.logit_scale).to(device).eval()

        def _emb_and_acc(px_all: torch.Tensor, lb_all: torch.Tensor) -> Tuple[torch.Tensor, float]:
            embs = []
            corr = 0
            for s in range(0, len(px_all), 64):
                x = px_all[s : s + 64].to(device=device, dtype=torch.float32)
                e = clf.forward_image_embeds(x)
                embs.append(e.cpu())
                lg = clf.logit_scale * F.linear(e, clf.zeroshot_head_weight)
                corr += int((lg.argmax(dim=-1).cpu() == lb_all[s : s + 64]).sum().item())
            return torch.cat(embs, dim=0).contiguous(), float(corr / len(lb_all))

        tr_emb, tr_acc = _emb_and_acc(tr_px, tr_lb)
        va_emb, va_acc = _emb_and_acc(va_px, va_lb)
        obj = {
            "meta": {"task": task, "expert_ckpt": str(ckpt_p), "train_n": n_tr, "val_n": n_va, "probe_n": 32, "seed": int(cfg.stage1.seed)},
            "task": task,
            "expert_ckpt": str(ckpt_p),
            "train_pixels": tr_px,
            "train_labels": tr_lb,
            "train_teacher_embeds": tr_emb,
            "train_teacher_acc": round(tr_acc, 6),
            "val_pixels": va_px,
            "val_labels": va_lb,
            "val_teacher_embeds": va_emb,
            "val_teacher_acc": round(va_acc, 6),
            "probe_pixels": tr_px[:32].clone(),
        }
        atomic_torch_save(cfile, obj)
        caches[task] = obj
        print(f"[prep-8t-cache] built '{task}' ({time.time()-t0:.1f}s) tr_acc={tr_acc:.4f} va_acc={va_acc:.4f}", flush=True)
        del clf, ev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return caches


def build_8task_shared_dictionary(
    cfg,
    device: torch.device,
    *,
    fidelity_eps: float = 0.005,
    share_batch_size: int = 64,
    max_share_trials: int = 500,
    resume: bool = True,
) -> Dict[str, Any]:
    ckpt_out = cfg.checkpoints_path / "shared_dictionary_8tasks.pt"
    rep_out = cfg.reports_path / "stage1_train_8tasks.json"
    if resume and ckpt_out.exists() and rep_out.exists():
        print(f"[prep-8t-dict] found existing {ckpt_out.name}, skipping rebuild", flush=True)
        return json.loads(rep_out.read_text(encoding="utf-8"))

    t_start = time.time()
    cfg.stage1.task_order = TASKS_8
    cfg.stage1.fidelity_mse_eps = float(fidelity_eps)
    cfg.stage1.share_batch_size = int(share_batch_size)
    cfg.stage1.joint_rw_steps = 0
    cfg.stage1.max_share_trials = int(max_share_trials)

    bundle = load_frozen_base_bundle(cfg, tasks=TASKS_8, device=device)
    bundle.base_vision.eval().requires_grad_(False)
    caches = build_or_load_8task_teacher_caches(cfg, bundle, device)

    # Fresh 8-task dictionary starting with Cars E2 (88.47%!)
    dictionary = None
    raw_primitives = 0
    phase_logs: List[Dict[str, Any]] = []
    entry_feature_errors: Dict[str, Dict[str, float]] = {}

    for new_task in TASKS_8:
        p_t0 = time.time()
        ckpt_p = resolve_8task_expert_ckpt(cfg, new_task)
        ev = load_trained_vision_checkpoint(ckpt_p, base_vision_template=bundle.base_vision, cache_dir=cfg.registry.cache_dir, device=device)
        if dictionary is None:
            dictionary = ProgressiveSharedDictionary.from_first_expert(ev, new_task, native_width=cfg.mlp_width, device=device)
            new_ranges = [(0, cfg.mlp_width) for _ in range(cfg.num_layers)]
            raw_primitives = cfg.num_layers * cfg.mlp_width
        else:
            new_ranges = dictionary.append_expert_(ev, new_task)
            raw_primitives += sum(hi - lo for lo, hi in new_ranges)
        del ev
        if device.type == "cuda":
            torch.cuda.empty_cache()

        entry_eval = evaluate_task_on_val_cache(bundle, dictionary, new_task, caches[new_task], device, cfg.stage1.micro_batch_size)
        _validate_entry(new_task, entry_eval, cfg)
        entry_feature_errors[new_task] = entry_eval
        print(
            f"[prep-8t-dict] appended '{new_task}': raw={raw_primitives} active={dictionary.total_active_primitives()} "
            f"val_mse={entry_eval['val_mse']:.6f} val_acc={entry_eval['student_val_acc']:.5f}",
            flush=True,
        )

        if len(dictionary.registered_tasks) == 1:
            phase_logs.append({"task": new_task, "entry_eval": entry_eval, "accepted_direct_reuse_pairs": 0, "elapsed_s": round(time.time() - p_t0, 2)})
            continue

        accepted_direct = 0
        rejected_single = 0
        consec_reject = 0
        num_trials = 0
        rejected_triplets: Set[Tuple[int, int, int]] = set()
        stop_reason = "trial_budget_reached"
        bsz = cfg.stage1.share_batch_size

        while num_trials < cfg.stage1.max_share_trials:
            candidates = collect_sharing_candidates(
                bundle, dictionary, caches, new_task, new_ranges, cfg, device, rejected_triplets=rejected_triplets
            )
            if not candidates:
                stop_reason = "ranked_alternatives_exhausted"
                break
            seen_t: Set[Tuple[int, int]] = set()
            prim, sec = [], []
            for cand in candidates:
                k = (cand.layer_idx, cand.i_shared)
                if k not in seen_t:
                    seen_t.add(k)
                    prim.append(cand)
                else:
                    sec.append(cand)
            ordered = prim + sec
            pending = [ordered[s : s + bsz] for s in range(0, len(ordered), bsz)][::-1]

            early_stop = False
            while pending and num_trials < cfg.stage1.max_share_trials:
                batch = pending.pop()
                grouped: Dict[int, Tuple[List[int], List[int]]] = {}
                for item in batch:
                    sh_l, pr_l = grouped.setdefault(item.layer_idx, ([], []))
                    sh_l.append(item.i_shared)
                    pr_l.append(item.j_private)
                trial_masks = {
                    ell: dictionary.layers[ell].build_trial_mask_row(new_task, sorted(set(sh_ids)), pr_ids)
                    for ell, (sh_ids, pr_ids) in grouped.items()
                }
                d_eval = evaluate_task_on_val_cache(
                    bundle, dictionary, new_task, caches[new_task], device,
                    batch_size=cfg.stage1.micro_batch_size, trial_masks=trial_masks, param_overrides=None,
                )
                num_trials += 1
                if _passes_fidelity(new_task, d_eval, cfg):
                    dictionary.commit_trial_(new_task, trial_masks, param_overrides=None)
                    accepted_direct += len(batch)
                    rejected_triplets.clear()
                    consec_reject = 0
                elif len(batch) > 1:
                    mid = len(batch) // 2
                    pending.extend([batch[mid:], batch[:mid]])
                else:
                    c0 = batch[0]
                    rejected_triplets.add((c0.layer_idx, c0.i_shared, c0.j_private))
                    rejected_single += 1
                    consec_reject += 1
                    if consec_reject >= 30:
                        stop_reason = "early_stop_30_consecutive_rejects"
                        early_stop = True
                        break
            if early_stop:
                break

        pruned = dictionary.prune_all_unreferenced_slots_()
        print(
            f"[prep-8t-dict] DONE '{new_task}' ({time.time()-p_t0:.1f}s): stop={stop_reason} trials={num_trials} "
            f"direct={accepted_direct} rejected={rejected_single} pruned={pruned} active={dictionary.total_active_primitives()}/{raw_primitives}",
            flush=True,
        )
        phase_logs.append({
            "task": new_task, "entry_eval": entry_eval, "num_trials_run": num_trials,
            "accepted_direct_reuse_pairs": accepted_direct, "rejected_singleton_trials": rejected_single,
            "sharing_stop_reason": stop_reason, "pruned_replaced_temp_slots": pruned,
            "elapsed_s": round(time.time() - p_t0, 2),
        })

    final_val_eval = {
        t: evaluate_task_on_val_cache(bundle, dictionary, t, caches[t], device, cfg.stage1.micro_batch_size)
        for t in dictionary.registered_tasks
    }
    for t, ev in final_val_eval.items():
        if ev["val_mse"] > _fidelity_tolerance(t, cfg):
            raise RuntimeError(f"Post-sharing fidelity violated on '{t}': {ev}")
    wb_err = _measure_dict_vs_native_writeback(bundle, dictionary, caches, device)
    for t, we in wb_err.items():
        if we["rel_l2_embed_diff"] >= 1e-4:
            raise RuntimeError(f"Writeback parity violated on '{t}': {we}")

    wall_sec = round(time.time() - t_start, 2)
    dictionary.save_checkpoint(ckpt_out, extra_info={"wall_time_sec": wall_sec, "cars_expert": "mlp_only_cars_e2_vision"})
    summary = {
        "task_order": list(TASKS_8),
        "cars_expert": str(resolve_8task_expert_ckpt(cfg, "cars")),
        "dictionary_checkpoint": str(ckpt_out),
        "wall_time_sec": wall_sec,
        "fidelity_mse_eps": float(fidelity_eps),
        "raw_primitives": int(raw_primitives),
        "active_primitives": int(dictionary.total_active_primitives()),
        "entry_feature_errors": entry_feature_errors,
        "final_val_eval": final_val_eval,
        "dict_vs_native_writeback_error": wb_err,
        "reuse_summary": dictionary.cross_task_reuse_summary(),
        "phases": phase_logs,
    }
    atomic_write_json(rep_out, summary)
    print(f"[prep-8t-dict] SAVED {ckpt_out} | active={dictionary.total_active_primitives()}/{raw_primitives} ({wall_sec:.1f}s)", flush=True)
    return summary


def run_selftest() -> None:
    from PIL import Image
    cfg = native_mlp_default_config(work_dir=_default_work_dir())
    # Verify transforms respect horizontal flip rules
    for t in NEW_TASKS_4:
        tf = build_task_train_transform(t)
        has_flip = any(isinstance(op, transforms.RandomHorizontalFlip) for op in tf.transforms)
        expected_flip = t in ("resisc45", "sun397")
        assert has_flip == expected_flip, f"Flip mismatch on {t}: {has_flip} vs {expected_flip}"
        x = tf(Image.new("RGB", (64, 64), (100, 150, 200)))
        assert tuple(x.shape) == (3, 224, 224) and bool(torch.isfinite(x).all())
    # Verify local datasets if on remote server
    ds_info = {}
    if (LOCAL_DATASETS_ROOT / "gtsrb").exists():
        ip = CLIPImageProcessor(do_resize=True, size={"shortest_edge": 224}, resample=3, do_center_crop=True, crop_size={"height": 224, "width": 224}, do_rescale=True, do_normalize=True, image_mean=list(CLIP_MEAN), image_std=list(CLIP_STD))
        for t in NEW_TASKS_4:
            tr_d, te_d, cn = load_hf_task_splits(t, cfg, ip)
            ds_info[t] = {"train": len(tr_d), "test": len(te_d), "classes": len(cn)}
        assert ds_info["gtsrb"] == {"train": 26640, "test": 12630, "classes": 43}, ds_info["gtsrb"]
        assert ds_info["resisc45"] == {"train": 18900, "test": 6300, "classes": 45}, ds_info["resisc45"]
        assert ds_info["sun397"] == {"train": 19850, "test": 19850, "classes": 397}, ds_info["sun397"]
        assert ds_info["svhn"] == {"train": 73257, "test": 26032, "classes": 10}, ds_info["svhn"]
    print(json.dumps({"status": "PASS", "tasks_8": list(TASKS_8), "datasets": ds_info}, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", nargs="?", default="all", choices=("all", "selftest"))
    p.add_argument("--work-dir", default=_default_work_dir())
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--max-share-trials", type=int, default=500)
    args = p.parse_args()

    if args.cmd == "selftest":
        run_selftest()
        return

    configure_precision(disable_tf32=True, seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = native_mlp_default_config(work_dir=args.work_dir)
    t0 = time.time()
    promote_cars_e2_checkpoint(cfg)
    build_missing_heads(cfg, TASKS_8, device)
    train_new4_mlp_experts(cfg, device, resume=args.resume, seed=42)
    build_8task_shared_dictionary(cfg, device, resume=args.resume, max_share_trials=args.max_share_trials)
    print(f"[DONE:prepare_8tasks] total elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
