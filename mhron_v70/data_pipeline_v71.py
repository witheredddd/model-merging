"""
MHRON 7.1 Experiment D Data Pipeline:
  - Strictly class-stratified, 21-pair pairwise-disjoint probe cache (v71_stratified_disjoint_392ab_v1)
  - Track 1: ClassBalancedQueueSampler (task-level 1:1:1, within-task class-balanced without-replacement queue)
  - Track 2: Disjoint 2-view anchors (392/task/view -> 1,176 per view, Cars exact 2/class/view) in CPU RAM
  - Track 3: Disjoint held-out val_a_fp (196/task), val_b_fp (196/task), audit3_sel (64/task), audit3_int (64/task)
  - Single-pass selective Flow forward: full B=12 RW (h_ln2, dF_native) + selective B=3 Flow intermediates
"""

import collections
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_V60_DIR = os.path.join(os.path.dirname(_HERE), "mhron_v60")
if os.path.isdir(_V60_DIR) and _V60_DIR not in sys.path:
    sys.path.insert(0, _V60_DIR)

from mhron60_common import FrozenCLIPMLPWrapper, TASKS_3, load_val_datasets  # noqa: E402
from phase0_probe_ops import (  # noqa: E402
    _attn_forward_with_weights,
    _ln_std,
    compute_cache_fingerprint,
    run_expert_trajectories,
)


def extract_dataset_labels(ds) -> List[int]:
    """Extract integer class labels rapidly without decoding images, supporting nested Subsets."""
    indices = None
    cur = ds
    while hasattr(cur, "dataset") and hasattr(cur, "indices"):
        sub_idx = [int(i) for i in cur.indices]
        indices = sub_idx if indices is None else [sub_idx[i] for i in indices]
        cur = cur.dataset

    raw_labels: Optional[List[int]] = None
    if hasattr(cur, "targets"):
        raw_labels = [int(x) for x in cur.targets]
    elif hasattr(cur, "_samples"):
        raw_labels = [int(s[1]) for s in cur._samples]
    elif hasattr(cur, "samples"):
        raw_labels = [int(s[1]) for s in cur.samples]

    if raw_labels is not None:
        return [raw_labels[i] for i in indices] if indices is not None else raw_labels

    # Fallback: direct indexing (only if custom dataset without targets/samples metadata)
    if indices is not None:
        return [int(cur[i][1]) for i in indices]
    return [int(cur[i][1]) for i in range(len(cur))]


def _stratified_take(
    cls_to_pool: Dict[int, List[int]],
    total_take: int,
    gen: torch.Generator,
    exact_per_class: Optional[int] = None,
) -> List[int]:
    """Pop `total_take` items from `cls_to_pool` in-place in a class-balanced deterministic order."""
    classes = sorted(cls_to_pool.keys())
    k = len(classes)
    taken: List[int] = []

    if exact_per_class is not None:
        assert total_take == exact_per_class * k, f"Mismatch: {total_take} != {exact_per_class} * {k}"
        for c in classes:
            pool = cls_to_pool[c]
            assert len(pool) >= exact_per_class, f"Class {c} exhausted: need {exact_per_class}, have {len(pool)}"
            taken.extend(pool[:exact_per_class])
            del pool[:exact_per_class]
        return taken

    # General balanced round-robin quota across classes (randomized leftover order)
    base_q, rem = divmod(total_take, k)
    cls_perm = [classes[int(i)] for i in torch.randperm(k, generator=gen).tolist()]
    for rank_i, c in enumerate(cls_perm):
        q = base_q + (1 if rank_i < rem else 0)
        pool = cls_to_pool[c]
        if q > 0:
            assert len(pool) >= q, f"Class {c} exhausted: need {q}, have {len(pool)}"
            taken.extend(pool[:q])
            del pool[:q]
    assert len(taken) == total_take, f"Expected {total_take}, got {len(taken)}"
    return taken


def _compute_v71_fingerprint(
    wrapper: FrozenCLIPMLPWrapper,
    val_preprocess,
    experts: Dict[str, object],
    seed: int,
    fp_per_view: int,
    val_per_view: int,
    audit_per_pool: int,
    mnist_rec_cap: int,
) -> Dict[str, object]:
    fp = compute_cache_fingerprint(
        wrapper=wrapper,
        val_preprocess=val_preprocess,
        experts=experts,
        n_per_task=-1,
        val_per_task=-1,
        seed=seed,
    )
    fp["split_layout"] = "v71_stratified_disjoint_392ab_v1"
    fp["fp_per_view"] = int(fp_per_view)
    fp["val_per_view"] = int(val_per_view)
    fp["audit_per_pool"] = int(audit_per_pool)
    fp["mnist_rec_cap"] = int(mnist_rec_cap)
    return fp


def _verify_v71_splits_integrity(payload: dict) -> Dict[str, object]:
    """Strict 21-pair disjointness & per-task class-coverage verification."""
    pool_names = (
        "train_rec",
        "train_fp_a",
        "train_fp_b",
        "val_a_fp",
        "val_b_fp",
        "audit3_sel",
        "audit3_int",
    )
    pools = {name: payload[name] for name in pool_names}
    sets = {name: set(pools[name].tolist()) for name in pool_names}
    for name in pool_names:
        assert len(sets[name]) == int(pools[name].numel()), f"Duplicate index inside {name}"
    for i in range(len(pool_names)):
        for j in range(i + 1, len(pool_names)):
            ni, nj = pool_names[i], pool_names[j]
            assert sets[ni].isdisjoint(sets[nj]), f"Split overlap between {ni} and {nj}!"

    # Verify init_calib is strictly inside train_fp_a (zero val/audit/rec leakage)
    init_set = set(payload["init_calib"].tolist())
    assert len(init_set) == int(payload["init_calib"].numel())
    assert init_set.issubset(sets["train_fp_a"]), "init_calib must be a subset of train_fp_a"
    for name in ("train_rec", "val_a_fp", "val_b_fp", "audit3_sel", "audit3_int"):
        assert init_set.isdisjoint(sets[name]), f"init_calib leaked into {name}"

    dom = payload["dom"]
    labels = payload["labels"]
    T = len(TASKS_3)
    coverage_report: Dict[str, dict] = {}
    for name in (*pool_names, "init_calib"):
        idx = payload[name]
        coverage_report[name] = {}
        for t_idx, task in enumerate(TASKS_3):
            sub = idx[dom[idx] == t_idx]
            lbls = labels[sub].tolist()
            cnt = collections.Counter(lbls)
            vals = list(cnt.values())
            coverage_report[name][task] = {
                "n_images": int(sub.numel()),
                "n_classes": len(cnt),
                "min_per_class": int(min(vals)) if vals else 0,
                "max_per_class": int(max(vals)) if vals else 0,
            }

    # Hard Cars 196-class assertions
    fp_v = int(payload["fp_per_view"])
    val_v = int(payload["val_per_view"])
    assert coverage_report["train_fp_a"]["Cars"]["n_images"] == fp_v
    assert coverage_report["train_fp_a"]["Cars"]["n_classes"] == 196
    assert coverage_report["train_fp_a"]["Cars"]["min_per_class"] >= 2
    assert coverage_report["train_fp_b"]["Cars"]["n_images"] == fp_v
    assert coverage_report["train_fp_b"]["Cars"]["n_classes"] == 196
    assert coverage_report["train_fp_b"]["Cars"]["min_per_class"] >= 2
    assert coverage_report["val_a_fp"]["Cars"]["n_images"] == val_v
    assert coverage_report["val_a_fp"]["Cars"]["n_classes"] == 196
    assert coverage_report["val_a_fp"]["Cars"]["min_per_class"] >= 1
    assert coverage_report["val_b_fp"]["Cars"]["n_images"] == val_v
    assert coverage_report["val_b_fp"]["Cars"]["n_classes"] == 196
    assert coverage_report["val_b_fp"]["Cars"]["min_per_class"] >= 1
    assert coverage_report["init_calib"]["Cars"]["n_classes"] == 196
    assert coverage_report["init_calib"]["Cars"]["min_per_class"] >= 1
    assert coverage_report["train_rec"]["Cars"]["n_classes"] == 196
    assert coverage_report["train_rec"]["DTD"]["n_classes"] == 47
    assert coverage_report["train_rec"]["MNIST"]["n_classes"] == 10
    return {"n_disjoint_pairs_verified": 21, "coverage": coverage_report}


@torch.no_grad()
def build_or_load_probe_b4_v71(
    wrapper: FrozenCLIPMLPWrapper,
    val_preprocess,
    experts: Dict[str, object],
    device: torch.device,
    cache_path: str = "/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt",
    fp_per_view: int = 392,
    val_per_view: int = 196,
    audit_per_pool: int = 64,
    mnist_rec_cap: int = 8000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Build or load the MHRON 7.1 Experiment D class-stratified disjoint B4 probe cache:
      - train_fp_a: 392/task (Cars 2/class x 196)
      - train_fp_b: 392/task (Cars 2/class x 196)
      - val_a_fp:   196/task (Cars 1/class x 196)
      - val_b_fp:   196/task (Cars 1/class x 196)
      - audit3_sel:  64/task
      - audit3_int:  64/task
      - train_rec:  all remaining Cars (6,026), all remaining DTD (2,080), stratified 8,000 MNIST (800/class)
      - init_calib: deterministic stratified 196/task subset of train_fp_a (Cars 1/class)
    """
    expected_fp = _compute_v71_fingerprint(
        wrapper, val_preprocess, experts, seed, fp_per_view, val_per_view, audit_per_pool, mnist_rec_cap
    )
    if os.path.exists(cache_path):
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        if not isinstance(data, dict) or "cache_fingerprint" not in data:
            raise RuntimeError(f"Corrupt v7.1 probe cache at {cache_path}")
        if data.get("cache_fingerprint") != expected_fp:
            raise RuntimeError(
                f"v7.1 probe cache fingerprint mismatch at {cache_path}! Delete stale cache to rebuild."
            )
        data["verification"] = _verify_v71_splits_integrity(data)
        return data

    t0 = time.time()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    val_ds = load_val_datasets(val_preprocess, TASKS_3, batch_size=256, num_workers=4)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7100)

    split_names = ("train_fp_a", "train_fp_b", "val_a_fp", "val_b_fp", "audit3_sel", "audit3_int", "train_rec")
    ds_picks: Dict[int, Dict[str, List[int]]] = {t: {} for t in range(len(TASKS_3))}
    init_ds_picks: Dict[int, List[int]] = {}

    hb4_parts: List[torch.Tensor] = []
    dom_parts: List[torch.Tensor] = []
    lbl_parts: List[torch.Tensor] = []
    global_idx_map: Dict[Tuple[int, int], int] = {}
    verify_imgs: Dict[str, torch.Tensor] = {}

    offset = 0
    for t_idx, task in enumerate(TASKS_3):
        tr_ds = val_ds[task].train_dataset
        raw_labels = extract_dataset_labels(tr_ds)
        cls_to_pool: Dict[int, List[int]] = collections.defaultdict(list)
        for ds_i, y in enumerate(raw_labels):
            cls_to_pool[int(y)].append(ds_i)
        n_cls = len(cls_to_pool)

        # Deterministic per-class shuffle
        for c in sorted(cls_to_pool.keys()):
            lst = cls_to_pool[c]
            p = torch.randperm(len(lst), generator=gen).tolist()
            cls_to_pool[c] = [lst[j] for j in p]

        exact_fp = (fp_per_view // n_cls) if task == "Cars" else None
        exact_val = (val_per_view // n_cls) if task == "Cars" else None

        pick_fp_a = _stratified_take(cls_to_pool, fp_per_view, gen, exact_per_class=exact_fp)
        pick_fp_b = _stratified_take(cls_to_pool, fp_per_view, gen, exact_per_class=exact_fp)
        pick_va = _stratified_take(cls_to_pool, val_per_view, gen, exact_per_class=exact_val)
        pick_vb = _stratified_take(cls_to_pool, val_per_view, gen, exact_per_class=exact_val)
        pick_a3s = _stratified_take(cls_to_pool, audit_per_pool, gen, exact_per_class=None)
        pick_a3i = _stratified_take(cls_to_pool, audit_per_pool, gen, exact_per_class=None)

        # Remaining items go to train_rec (full remaining for Cars & DTD; stratified 8000 for MNIST)
        if task == "MNIST" and mnist_rec_cap > 0:
            rem_tot = sum(len(v) for v in cls_to_pool.values())
            take_rec = min(mnist_rec_cap, rem_tot)
            pick_rec = _stratified_take(cls_to_pool, take_rec, gen, exact_per_class=take_rec // n_cls if take_rec % n_cls == 0 else None)
        else:
            pick_rec = []
            for c in sorted(cls_to_pool.keys()):
                pick_rec.extend(cls_to_pool[c])
                cls_to_pool[c] = []

        # Deterministic stratified subset of train_fp_a for Gate D init calibration (Cars exact 1/class)
        fp_a_by_cls: Dict[int, List[int]] = collections.defaultdict(list)
        for ds_i in pick_fp_a:
            fp_a_by_cls[int(raw_labels[ds_i])].append(ds_i)
        init_ds_picks[t_idx] = _stratified_take(
            fp_a_by_cls, val_per_view, gen, exact_per_class=(val_per_view // n_cls) if task == "Cars" else None
        )

        ds_picks[t_idx]["train_fp_a"] = pick_fp_a
        ds_picks[t_idx]["train_fp_b"] = pick_fp_b
        ds_picks[t_idx]["val_a_fp"] = pick_va
        ds_picks[t_idx]["val_b_fp"] = pick_vb
        ds_picks[t_idx]["audit3_sel"] = pick_a3s
        ds_picks[t_idx]["audit3_int"] = pick_a3i
        ds_picks[t_idx]["train_rec"] = pick_rec

        all_task_ds_idx = pick_fp_a + pick_fp_b + pick_va + pick_vb + pick_a3s + pick_a3i + pick_rec
        assert len(set(all_task_ds_idx)) == len(all_task_ds_idx), f"Duplicate ds index in task {task}"
        for local_pos, ds_i in enumerate(all_task_ds_idx):
            global_idx_map[(t_idx, ds_i)] = offset + local_pos

        sub_ds = torch.utils.data.Subset(tr_ds, all_task_ds_idx)
        loader = torch.utils.data.DataLoader(sub_ds, batch_size=256, shuffle=False, num_workers=4)
        chunks = []
        for batch in loader:
            b_img = batch[0].to(device) if isinstance(batch, (tuple, list)) else batch["images"].to(device)
            if task not in verify_imgs:
                verify_imgs[task] = b_img[:8].detach().cpu()
            chunks.append(wrapper.extract_b4(b_img, use_bf16=True).cpu())
        hb4_t = torch.cat(chunks, dim=1)
        hb4_parts.append(hb4_t)
        dom_parts.append(torch.full((len(all_task_ds_idx),), t_idx, dtype=torch.long))
        lbl_parts.append(torch.tensor([int(raw_labels[ds_i]) for ds_i in all_task_ds_idx], dtype=torch.long))
        offset += len(all_task_ds_idx)
        print(
            f"[Probe v7.1][{task}] total_cached={len(all_task_ds_idx)} | fpA={len(pick_fp_a)} fpB={len(pick_fp_b)} "
            f"valA={len(pick_va)} valB={len(pick_vb)} a3={len(pick_a3s)}+{len(pick_a3i)} rec={len(pick_rec)}",
            flush=True,
        )

    hb4_all = torch.cat(hb4_parts, dim=1).contiguous()
    dom_all = torch.cat(dom_parts, dim=0).contiguous()
    lbl_all = torch.cat(lbl_parts, dim=0).contiguous()

    # Deterministic B4 verification
    max_det_diff = 0.0
    for t_idx, task in enumerate(TASKS_3):
        first_g = global_idx_map[(t_idx, ds_picks[t_idx]["train_fp_a"][0])]
        re_hb4 = wrapper.extract_b4(verify_imgs[task].to(device), use_bf16=True).cpu()
        ref_hb4 = hb4_all[:, first_g : first_g + 8]
        max_det_diff = max(max_det_diff, float((re_hb4.float() - ref_hb4.float()).abs().max().item()))
    assert max_det_diff < 1e-4, f"Non-deterministic B4 extraction: {max_det_diff}"

    payload: Dict[str, object] = {
        "hb4": hb4_all,
        "dom": dom_all,
        "labels": lbl_all,
        "tasks": list(TASKS_3),
        "fp_per_view": int(fp_per_view),
        "val_per_view": int(val_per_view),
        "audit_per_pool": int(audit_per_pool),
        "mnist_rec_cap": int(mnist_rec_cap),
        "seed": int(seed),
        "determinism_max_diff": max_det_diff,
        "cache_fingerprint": expected_fp,
    }
    for sname in split_names:
        g_idx = [global_idx_map[(t_idx, ds_i)] for t_idx in range(len(TASKS_3)) for ds_i in ds_picks[t_idx][sname]]
        payload[sname] = torch.tensor(g_idx, dtype=torch.long)
    init_g = [global_idx_map[(t_idx, ds_i)] for t_idx in range(len(TASKS_3)) for ds_i in init_ds_picks[t_idx]]
    payload["init_calib"] = torch.tensor(init_g, dtype=torch.long)
    # Convenient aliases matching trainer/evaluator usage
    payload["train_idx"] = payload["train_rec"]
    payload["val_idx"] = payload["val_a_fp"]

    payload["verification"] = _verify_v71_splits_integrity(payload)
    torch.save(payload, cache_path)
    print(f"[Probe v7.1] Saved {cache_path} ({hb4_all.shape}, det_diff={max_det_diff:.2e}, {time.time()-t0:.1f}s)", flush=True)
    return payload


class ClassBalancedQueueSampler:
    """
    Task-fair (1:1:1 across tasks) and within-task class-balanced without-replacement sampler.
    Maintains an independent round-robin shuffled class queue and per-class shuffled item queues
    for each task, plus balanced 1-per-task random selection of local Flow indices from the RW batch.
    """

    def __init__(
        self,
        probe_v71: dict,
        split_key: str = "train_rec",
        seed: int = 42,
    ):
        self.tasks = list(probe_v71["tasks"])
        self.T = len(self.tasks)
        self.gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7171)

        rec_idx = probe_v71[split_key]
        dom = probe_v71["dom"]
        labels = probe_v71["labels"]

        self.task_pools: List[Dict[int, List[int]]] = []
        self.cls_queues: List[List[int]] = []
        self.cls_item_queues: List[Dict[int, List[int]]] = []
        self.unique_seen: List[set] = [set() for _ in range(self.T)]
        self.draws_per_task: List[int] = [0 for _ in range(self.T)]
        self.total_pool_per_task: List[int] = []
        self.class_draws: List[collections.Counter] = [collections.Counter() for _ in range(self.T)]

        for t_idx in range(self.T):
            sub = rec_idx[dom[rec_idx] == t_idx]
            self.total_pool_per_task.append(int(sub.numel()))
            pools_t: Dict[int, List[int]] = collections.defaultdict(list)
            for g_i in sub.tolist():
                c_i = int(labels[g_i].item())
                pools_t[c_i].append(int(g_i))
            self.task_pools.append(dict(pools_t))
            self.cls_queues.append([])
            self.cls_item_queues.append({})
            self._refill_class_queue(t_idx)
            for c_i in pools_t:
                self._refill_item_queue(t_idx, c_i)

    def _refill_class_queue(self, t_idx: int) -> None:
        classes = sorted(self.task_pools[t_idx].keys())
        perm = torch.randperm(len(classes), generator=self.gen).tolist()
        self.cls_queues[t_idx] = [classes[i] for i in perm]

    def _refill_item_queue(self, t_idx: int, c_i: int) -> None:
        items = list(self.task_pools[t_idx][c_i])
        perm = torch.randperm(len(items), generator=self.gen).tolist()
        self.cls_item_queues[t_idx][c_i] = [items[i] for i in perm]

    def _pop_one(self, t_idx: int) -> int:
        if not self.cls_queues[t_idx]:
            self._refill_class_queue(t_idx)
        c_i = self.cls_queues[t_idx].pop()
        if not self.cls_item_queues[t_idx][c_i]:
            self._refill_item_queue(t_idx, c_i)
        g_i = self.cls_item_queues[t_idx][c_i].pop()
        self.unique_seen[t_idx].add(g_i)
        self.draws_per_task[t_idx] += 1
        self.class_draws[t_idx][c_i] += 1
        return g_i

    def sample_step(self, n_per_task: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return:
          - idx_batch: [T * n_per_task] ordered [Task0 x n, Task1 x n, Task2 x n]
          - flow_local_idx: [T] containing 1 random index inside EACH task block [0..n-1] + t * n
        """
        idx_list: List[int] = []
        flow_local: List[int] = []
        for t_idx in range(self.T):
            base = t_idx * n_per_task
            for _ in range(n_per_task):
                idx_list.append(self._pop_one(t_idx))
            pick = int(torch.randint(0, n_per_task, (1,), generator=self.gen).item())
            flow_local.append(base + pick)
        return torch.tensor(idx_list, dtype=torch.long), torch.tensor(flow_local, dtype=torch.long)

    def sample_step_task_focused(
        self, n_own: int = 6, n_other_each: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Task-focused 75% own + 25% shared cross-task anchoring batching:
          - Draws n_own images per task from its class-balanced without-replacement queue
          - Picks n_other_each random shared anchor images from each task's draw
          - Returns:
              * idx_per_task: [T, n_own + (T - 1) * n_other_each] (default [3, 8])
              * flow_local_idx_per_task: [T, 3] (2 random own + 1 random shared other per expert)
        """
        own_lists: List[List[int]] = []
        shared_picks: List[List[int]] = []
        for t_idx in range(self.T):
            own_t = [self._pop_one(t_idx) for _ in range(n_own)]
            own_lists.append(own_t)
            perm_sh = torch.randperm(n_own, generator=self.gen)[:n_other_each].tolist()
            shared_picks.append([own_t[j] for j in perm_sh])

        idx_rows: List[List[int]] = []
        flow_rows: List[List[int]] = []
        n_other_tot = (self.T - 1) * n_other_each
        for t_idx in range(self.T):
            cross_t = [x for t2 in range(self.T) if t2 != t_idx for x in shared_picks[t2]]
            idx_rows.append(own_lists[t_idx] + cross_t)
            own_picks = torch.randperm(n_own, generator=self.gen)[: min(2, n_own)].tolist()
            if n_other_tot > 0:
                other_pick = n_own + int(torch.randint(0, n_other_tot, (1,), generator=self.gen).item())
                flow_rows.append(sorted(own_picks) + [other_pick])
            else:
                flow_rows.append(sorted(own_picks))
        return torch.tensor(idx_rows, dtype=torch.long), torch.tensor(flow_rows, dtype=torch.long)

    def summary(self) -> Dict[str, dict]:
        out = {}
        for t_idx, task in enumerate(self.tasks):
            tot = max(1, self.total_pool_per_task[t_idx])
            seen = len(self.unique_seen[t_idx])
            c_vals = list(self.class_draws[t_idx].values())
            out[task] = {
                "pool_size": self.total_pool_per_task[t_idx],
                "total_draws": self.draws_per_task[t_idx],
                "unique_images_seen": seen,
                "pool_unique_coverage_frac": round(seen / float(tot), 4),
                "classes_covered": len(self.class_draws[t_idx]),
                "min_draws_per_class": int(min(c_vals)) if c_vals else 0,
                "max_draws_per_class": int(max(c_vals)) if c_vals else 0,
            }
        return out


@torch.no_grad()
def build_dual_view_cpu_h_ln2(
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    split_key: str,
    device: torch.device,
    layer_indices: Sequence[int],
    batch_imgs: int = 24,
) -> Dict[str, object]:
    """
    Build contiguous BF16 h_ln2_layers [N_imgs, L_sel, T, 197, 768] (layout="NLTSD") strictly on CPU RAM
    for a given stratified split (e.g. train_fp_a, train_fp_b, val_a_fp, val_b_fp).
    Contiguous per-image major layout ensures single contiguous DMA transfers to GPU.
    """
    idx = probe[split_key]
    n_tot = int(idx.numel())
    l_sel = [int(x) for x in layer_indices]
    L_sel = len(l_sel)
    T = len(TASKS_3)
    h_layers = torch.empty((n_tot, L_sel, T, 197, 768), dtype=torch.bfloat16)

    for s0 in range(0, n_tot, batch_imgs):
        s1 = min(n_tot, s0 + batch_imgs)
        hb4_s = probe["hb4"][:, idx[s0:s1]].to(device)
        traj = run_expert_trajectories(wrapper, hb4_s, experts, return_counterfactual=False)
        for loc_l, glob_l in enumerate(l_sel):
            h_layers[s0:s1, loc_l].copy_(traj["h_ln2"][glob_l].permute(1, 0, 2, 3).to(torch.bfloat16).cpu())
        del hb4_s, traj

    return {
        "h_ln2_layers": h_layers,
        "layout": "NLTSD",
        "layer_indices": l_sel,
        "idx": idx.cpu(),
        "n_images": n_tot,
        "n_contexts": int(T * n_tot * 197),
    }


@torch.no_grad()
def _forward_single_expert_trajectory(
    wrapper: FrozenCLIPMLPWrapper,
    hb4_t: torch.Tensor,
    dW1_t: torch.Tensor,
    db1_t: torch.Tensor,
    dW2_t: torch.Tensor,
    db2_t: torch.Tensor,
    f_idx: Optional[torch.Tensor] = None,
) -> Dict[str, List[torch.Tensor]]:
    """Run one task expert across CLIP B5..B12, computing Flow intermediates ONLY on f_idx if provided."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    L = len(blocks)
    device = hb4_t.device
    has_flow = f_idx is not None

    h_ln2_t: List[torch.Tensor] = []
    dF_t: List[torch.Tensor] = []
    h_cf_next_t: List[torch.Tensor] = []
    attn_w_t: List[torch.Tensor] = []
    std_ln1_t: List[torch.Tensor] = []
    std_ln2_t: List[torch.Tensor] = []

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
        x = hb4_t.to(device=device, dtype=torch.bfloat16)
        for l, blk_idx in enumerate(blocks):
            blk = v.transformer.resblocks[blk_idx]
            q_ln1 = blk.ln_1(x)
            if has_flow and l > 0:
                x_f = x[:, f_idx]
                q_f = q_ln1[:, f_idx]
                std1_f = _ln_std(x_f, float(blk.ln_1.eps))
                _, aw_f = _attn_forward_with_weights(blk, q_f)
                attn_out = blk.attention(q_ln1)
                x_mid = x + blk.ls_1(attn_out)
                std2_f = _ln_std(x_mid[:, f_idx], float(blk.ln_2.eps))

                attn_w_t.append(aw_f.to(torch.bfloat16))
                std_ln1_t.append(std1_f.permute(1, 0, 2).squeeze(-1))
                std_ln2_t.append(std2_f.permute(1, 0, 2).squeeze(-1))
            else:
                x_mid = x + blk.ls_1(blk.attention(q_ln1))

            x_ln2 = blk.ln_2(x_mid)
            h_ln2_t.append(x_ln2.permute(1, 0, 2).float())

            mlp = blk.mlp
            with torch.amp.autocast(device_type=device.type, enabled=False):
                h32 = x_ln2.float()
                u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                ut = F.linear(h32, mlp.c_fc.weight.float() + dW1_t[l], mlp.c_fc.bias.float() + db1_t[l])
                y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
                yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2_t[l], mlp.c_proj.bias.float() + db2_t[l])
                y_base = blk.ls_2(y0.to(x.dtype))
                dF_l = blk.ls_2(yt - y0)
            dF_t.append(dF_l.permute(1, 0, 2))

            if has_flow and l < L - 1:
                x_cf_f = (x_mid[:, f_idx].float() + y_base[:, f_idx].float()).to(x.dtype)
                x = (x_mid.float() + y_base.float() + dF_l).to(x.dtype)
                blk_next = v.transformer.resblocks[blocks[l + 1]]
                x_cf_mid_f = x_cf_f + blk_next.ls_1(blk_next.attention(blk_next.ln_1(x_cf_f)))
                h_cf_next_t.append(blk_next.ln_2(x_cf_mid_f).permute(1, 0, 2).float())
            else:
                x = (x_mid.float() + y_base.float() + dF_l).to(x.dtype)

    out = {"h_ln2": h_ln2_t, "dF_native": dF_t}
    if has_flow:
        out.update({"h_cf_next": h_cf_next_t, "std_ln1": std_ln1_t, "std_ln2": std_ln2_t, "attn_w": attn_w_t})
    return out


def _stack_expert_trajectories(per_t: List[Dict[str, List[torch.Tensor]]], n_layers: int, has_flow: bool) -> Dict[str, object]:
    res: Dict[str, object] = {
        "h_ln2": [torch.stack([tr["h_ln2"][l] for tr in per_t], dim=0) for l in range(n_layers)],
        "dF_native": [torch.stack([tr["dF_native"][l] for tr in per_t], dim=0) for l in range(n_layers)],
    }
    if has_flow:
        for k in ("h_cf_next", "std_ln1", "std_ln2", "attn_w"):
            res[k] = [torch.stack([tr[k][l] for tr in per_t], dim=0) for l in range(n_layers - 1)]
    return res


@torch.no_grad()
def run_expert_trajectories_selective_flow(
    wrapper: FrozenCLIPMLPWrapper,
    hb4_batch: torch.Tensor,
    experts: Dict[str, object],
    flow_local_indices: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """
    Single CLIP B5..B12 forward over ALL B=12 RW images saving full [T, B, 197, 768] h_ln2 and dF_native,
    while saving Flow intermediates ONLY for the selected `flow_local_indices`.
    """
    if flow_local_indices is None:
        return run_expert_trajectories(wrapper, hb4_batch, experts, return_counterfactual=False)

    T = int(experts["dW1"].shape[0])
    L = len(wrapper.block_indices)
    f_idx = flow_local_indices.to(device=hb4_batch.device, dtype=torch.long)
    per_t = [
        _forward_single_expert_trajectory(
            wrapper, hb4_batch,
            experts["dW1"][t], experts["db1"][t], experts["dW2"][t], experts["db2"][t],
            f_idx=f_idx,
        )
        for t in range(T)
    ]
    return _stack_expert_trajectories(per_t, L, has_flow=True)


@torch.no_grad()
def run_expert_trajectories_per_task(
    wrapper: FrozenCLIPMLPWrapper,
    hb4_all: torch.Tensor,
    idx_per_task: torch.Tensor,
    experts: Dict[str, object],
    flow_local_indices_per_task: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """
    Task-focused per-expert forward: expert t runs ONLY on hb4_all[:, idx_per_task[t]] ([197, B_t, 768]),
    and saves Flow intermediates ONLY for flow_local_indices_per_task[t] if provided.
    """
    T = int(experts["dW1"].shape[0])
    L = len(wrapper.block_indices)
    device = experts["dW1"].device
    has_flow = flow_local_indices_per_task is not None
    per_t = []
    for t in range(T):
        hb4_t = hb4_all[:, idx_per_task[t]].to(device)
        f_idx_t = flow_local_indices_per_task[t].to(device=device, dtype=torch.long) if has_flow else None
        per_t.append(
            _forward_single_expert_trajectory(
                wrapper, hb4_t,
                experts["dW1"][t], experts["db1"][t], experts["dW2"][t], experts["db2"][t],
                f_idx=f_idx_t,
            )
        )
    return _stack_expert_trajectories(per_t, L, has_flow=has_flow)
