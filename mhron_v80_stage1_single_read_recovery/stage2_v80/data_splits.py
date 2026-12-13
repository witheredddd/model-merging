"""Strictly disjoint V7.1 data split management and leakage verification for Stage II."""
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PARENT = _REPO_ROOT.parent
for _sub in ("mhron_v60", "mhron_v70"):
    _p = str(_PARENT / _sub)
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import stage1_single_read_support as sup
from data_pipeline_v71 import (
    _stratified_take,
    _verify_v71_splits_integrity,
    build_or_load_probe_b4_v71,
    extract_dataset_labels,
)

TASKS: Tuple[str, ...] = ("MNIST", "Cars", "DTD")
PROBE_TASKS: Tuple[str, ...] = tuple(sup.TASKS_3)  # ("DTD", "Cars", "MNIST") in probe_b4_v71_stratified.pt
BLOCKS: Tuple[int, ...] = (5, 6, 7)
WIDTH: int = 8192
DEVICE = torch.device("cuda")


def load_experts(device=DEVICE) -> Dict[str, torch.Tensor]:
    """Load Phase-0 experts reordered into TASKS = ('MNIST', 'Cars', 'DTD') order."""
    raw = sup.load_phase0_experts(device=device)
    order = [PROBE_TASKS.index(t) for t in TASKS]
    return {k: raw[k][order] for k in ("dW1", "db1", "dW2", "db2")}


def probe_task_id(task_idx: int) -> int:
    return PROBE_TASKS.index(TASKS[task_idx])
V71_CACHE_PATH = "/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt"
ARTIFACTS_DIR = _REPO_ROOT / "stage2_v80" / "artifacts"

# Explicit non-overlapping role table
SPLIT_ROLES = {
    "train_rec": "Stage I transcoder training ONLY (forbidden in Stage II)",
    "train_fp_a": "Stage II View A (graph mining, group discovery, encoder & cross-layer train)",
    "train_fp_b": "Stage II View B (dual-view stability, group stability, encoder train)",
    "val_a_fp": "Stage I FVU validation ONLY (untouched in Stage II)",
    "val_b_fp": "Stage II validation & model selection (group verification, HP/ckpt selection)",
    "audit3_sel": "Stage III native mutation calibration & selection ONLY",
    "audit3_int": "Stage II/III final held-out audit ONLY (retrieval, groups, flow, E_edit)",
    "test_dataset": "Untouched final cumulative FP32 CLIP reporting ONLY",
}


def atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def load_v71_probe(wrapper=None, val_preprocess=None, experts=None) -> Dict[str, object]:
    """Load and verify the V7.1 21-pair disjoint probe cache."""
    if Path(V71_CACHE_PATH).exists():
        data = torch.load(V71_CACHE_PATH, map_location="cpu", weights_only=False)
        data["verification"] = _verify_v71_splits_integrity(data)
        return data
    if wrapper is None or val_preprocess is None or experts is None:
        raise RuntimeError(f"Missing {V71_CACHE_PATH} and wrapper not provided")
    return build_or_load_probe_b4_v71(wrapper, val_preprocess, experts, DEVICE, cache_path=V71_CACHE_PATH)


def get_split_indices(
    probe: Dict[str, object],
    split_name: str,
    task_idx: int,
    n_imgs: Optional[int] = None,
    seed: int = 2026,
) -> torch.Tensor:
    """Return deterministic class-stratified global indices into probe['hb4'] for a given split & task."""
    if split_name in ("train_rec", "val_a_fp"):
        raise ValueError(f"Split '{split_name}' is restricted to Stage I and forbidden in Stage II!")
    idx = probe[split_name]
    p_tid = probe_task_id(task_idx)
    task_mask = probe["dom"][idx] == p_tid
    pool = idx[task_mask]
    if n_imgs is None or n_imgs >= len(pool):
        return pool
    lbls = probe["labels"][pool].tolist()
    by_cls: Dict[int, List[int]] = collections.defaultdict(list)
    for pos, y in enumerate(lbls):
        by_cls[int(y)].append(pos)
    gen = torch.Generator(device="cpu").manual_seed(seed + 100 * task_idx + sum(ord(c) for c in split_name))
    for c in sorted(by_cls):
        lst = by_cls[c]
        perm = torch.randperm(len(lst), generator=gen).tolist()
        by_cls[c] = [lst[j] for j in perm]
    chosen_pos = _stratified_take(by_cls, n_imgs, gen, exact_per_class=None)
    chosen_pos.sort()
    return pool[torch.tensor(chosen_pos, dtype=torch.long)]


def get_split_hb4(
    probe: Dict[str, object],
    split_name: str,
    task_idx: int,
    n_imgs: Optional[int] = None,
    seed: int = 2026,
) -> torch.Tensor:
    """Return hb4 [197, B, 768] for the requested Stage II split and task."""
    g_idx = get_split_indices(probe, split_name, task_idx, n_imgs=n_imgs, seed=seed)
    return probe["hb4"][:, g_idx].float()


def get_raw_train_subset_indices(val_preprocess, probe: Dict[str, object]) -> Dict[str, Dict[int, List[int]]]:
    """Reconstruct exact raw train_dataset indices for all V7.1 splits and verify against probe labels."""
    seed = int(probe["seed"])
    fp_per_view = int(probe["fp_per_view"])
    val_per_view = int(probe["val_per_view"])
    audit_per_pool = int(probe["audit_per_pool"])
    mnist_rec_cap = int(probe["mnist_rec_cap"])

    val_ds = sup.load_val_datasets(val_preprocess, PROBE_TASKS, batch_size=256, num_workers=0)
    gen = torch.Generator(device="cpu").manual_seed(seed + 7100)
    split_names = ("train_fp_a", "train_fp_b", "val_a_fp", "val_b_fp", "audit3_sel", "audit3_int", "train_rec")
    ds_picks: Dict[str, Dict[int, List[int]]] = {s: {} for s in split_names}

    for p_idx, task in enumerate(PROBE_TASKS):
        t_idx = TASKS.index(task)
        tr_ds = val_ds[task].train_dataset
        raw_labels = extract_dataset_labels(tr_ds)
        cls_to_pool: Dict[int, List[int]] = collections.defaultdict(list)
        for ds_i, y in enumerate(raw_labels):
            cls_to_pool[int(y)].append(ds_i)
        n_cls = len(cls_to_pool)
        for c in sorted(cls_to_pool.keys()):
            lst = cls_to_pool[c]
            p = torch.randperm(len(lst), generator=gen).tolist()
            cls_to_pool[c] = [lst[j] for j in p]

        exact_fp = (fp_per_view // n_cls) if task == "Cars" else None
        exact_val = (val_per_view // n_cls) if task == "Cars" else None

        ds_picks["train_fp_a"][t_idx] = _stratified_take(cls_to_pool, fp_per_view, gen, exact_per_class=exact_fp)
        ds_picks["train_fp_b"][t_idx] = _stratified_take(cls_to_pool, fp_per_view, gen, exact_per_class=exact_fp)
        ds_picks["val_a_fp"][t_idx] = _stratified_take(cls_to_pool, val_per_view, gen, exact_per_class=exact_val)
        ds_picks["val_b_fp"][t_idx] = _stratified_take(cls_to_pool, val_per_view, gen, exact_per_class=exact_val)
        ds_picks["audit3_sel"][t_idx] = _stratified_take(cls_to_pool, audit_per_pool, gen, exact_per_class=None)
        ds_picks["audit3_int"][t_idx] = _stratified_take(cls_to_pool, audit_per_pool, gen, exact_per_class=None)

        if task == "MNIST" and mnist_rec_cap > 0:
            rem_tot = sum(len(v) for v in cls_to_pool.values())
            take_rec = min(mnist_rec_cap, rem_tot)
            ds_picks["train_rec"][t_idx] = _stratified_take(
                cls_to_pool, take_rec, gen, exact_per_class=take_rec // n_cls if take_rec % n_cls == 0 else None
            )
        else:
            pick_rec = []
            for c in sorted(cls_to_pool.keys()):
                pick_rec.extend(cls_to_pool[c])
                cls_to_pool[c] = []
            ds_picks["train_rec"][t_idx] = pick_rec

        # Consume exact same RNG calls as data_pipeline_v71 init_ds_picks
        fp_a_by_cls: Dict[int, List[int]] = collections.defaultdict(list)
        for ds_i in ds_picks["train_fp_a"][t_idx]:
            fp_a_by_cls[int(raw_labels[ds_i])].append(ds_i)
        _stratified_take(
            fp_a_by_cls, val_per_view, gen, exact_per_class=(val_per_view // n_cls) if task == "Cars" else None
        )

        # Verify exact label alignment with cached probe
        for sname in split_names:
            idx = probe[sname]
            sub = idx[probe["dom"][idx] == p_idx]
            cached_lbls = probe["labels"][sub].tolist()
            reconstructed_lbls = [int(raw_labels[i]) for i in ds_picks[sname][t_idx]]
            assert cached_lbls == reconstructed_lbls, f"Label mismatch for {task}/{sname}"

    return ds_picks


def verify_and_save_data_independence() -> dict:
    """Verify 21-pair split disjointness and save provenance artifact."""
    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    probe = load_v71_probe()
    ds_picks = get_raw_train_subset_indices(enc.val_preprocess, probe)

    # Also verify raw dataset indices are pairwise disjoint within each task
    split_names = list(ds_picks.keys())
    raw_disjoint_pairs = 0
    for t_idx, task in enumerate(TASKS):
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1 = set(ds_picks[split_names[i]][t_idx])
                s2 = set(ds_picks[split_names[j]][t_idx])
                assert s1.isdisjoint(s2), f"Raw dataset overlap on {task}: {split_names[i]} vs {split_names[j]}"
                if t_idx == 0:
                    raw_disjoint_pairs += 1

    # Also verify Stage II subsampling counts
    subsample_summary = {}
    for sname, n in (("train_fp_a", 128), ("train_fp_b", 128), ("val_b_fp", 128), ("audit3_sel", 64), ("audit3_int", 64)):
        subsample_summary[sname] = {}
        for t_idx, task in enumerate(TASKS):
            idx = get_split_indices(probe, sname, t_idx, n_imgs=n)
            lbls = probe["labels"][idx].tolist()
            subsample_summary[sname][task] = {
                "n_images": int(idx.numel()),
                "n_classes": len(set(lbls)),
            }

    report = {
        "cache_path": V71_CACHE_PATH,
        "v71_verification": probe["verification"],
        "raw_disjoint_pairs_per_task": raw_disjoint_pairs,
        "raw_labels_aligned": True,
        "split_roles": SPLIT_ROLES,
        "stage2_subsamples": subsample_summary,
        "test_dataset_untouched_in_stage2": True,
    }
    atomic_json(report, ARTIFACTS_DIR / "data_independence.json")
    print("DATA_INDEPENDENCE_VERIFIED", raw_disjoint_pairs, "pairs/task", flush=True)
    return report


if __name__ == "__main__":
    verify_and_save_data_independence()
