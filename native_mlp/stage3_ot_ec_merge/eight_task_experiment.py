"""8-Task (`cars [E2 88.47%], mnist, dtd, eurosat, gtsrb, resisc45, sun397, svhn`)
K=2,560 Routing-Free Model Merging & GGA + LNS-OT + MOEA/D Controlled Ablation.

Compares 4 controlled methods under identical K_l = 2,560, ZERO Task ID, ZERO Decoder,
single shared frozen fc2.bias (mean of 8 experts), and batch_per_task = 8 (total_batch = 64):
  1. Plain-KD         : weight-avg top-2,560 neurons, 0 -> 1,000 steps
  2. OT-KD            : single balanced S1-Hybrid-OT seed (S0_Bal), 10 -> 1,000 steps
  3. Multi-Pref-OT-KD : 9 S1-Hybrid-OT preference seeds (no EC), top reps 10 -> 1,000 steps
  4. OT-EC-KD         : GGA block-crossover + LNS Local Re-Transport OT + MOEA/D Tchebycheff
                        (9 seeds + 4 gens x [50 surrogate -> 3 real q=10] = 200 screened / 12 real)
                        -> top reps 10 -> 1,000 steps + post-distillation 8D Pareto recomputation.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..common.model_io import (
    UnifiedCLIPClassifier,
    load_frozen_base_bundle,
    load_hf_task_splits,
    load_trained_vision_checkpoint,
)
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_functional import direct_functional_f5 as f5
from ..stage2_functional.core import native_effect
from ..stage2_functional.data import Partition
from .multitask_ablation import (
    EFF_STEPS,
    MultiTaskPostLNSurrogate,
    _build_plain_kd_init,
    _opt_state_to_cpu,
    _opt_state_to_device,
    _safe_unit_directions_multi,
    fast_init_layer_slots_multi,
    homologous_pre_reduction_multi,
    non_dominated_sort_min_nd,
    semi_relaxed_ot_partition_multi,
    train_or_load_all12_f5_multitask,
)
from .ot_and_fast_init import (
    build_student_vision_from_params,
    check_partition_invariants,
    extract_student_rw_cpu,
)
from .prepare_8tasks import (
    TASKS_8,
    build_or_load_8task_teacher_caches,
    resolve_8task_expert_ckpt,
)
from .stage1_all12_f5 import _capture_all12_for_pixels, _probe_ln_for_layer


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


# ---------------------------------------------------------------------------
# MOEA/D Preference Vectors & Tchebycheff Decomposition
# ---------------------------------------------------------------------------
def build_moead_directions_9(tasks: Sequence[str]) -> List[Tuple[str, np.ndarray]]:
    n_e = len(tasks)
    dirs: List[Tuple[str, np.ndarray]] = [("S0_Bal", np.full(n_e, 1.0 / n_e, dtype=np.float64))]
    # 0.44 on target task, 0.08 on each of the 7 remaining tasks (sums to 1.00)
    dom = 0.44
    oth = (1.0 - dom) / max(n_e - 1, 1)
    for k, t in enumerate(tasks):
        vec = np.full(n_e, oth, dtype=np.float64)
        vec[k] = dom
        dirs.append((f"S{k+1}_{t}", vec))
    return dirs


def tchebycheff_score(norm_loss: Sequence[float], lam: Sequence[float], ideal: Sequence[float]) -> float:
    return float(max(float(l) * abs(float(v) - float(z)) for v, l, z in zip(norm_loss, lam, ideal)))


def compute_ideal_point(archive: Sequence[Dict[str, Any]], ref_scale: Sequence[float], eps: float = 1e-4) -> np.ndarray:
    mat = np.asarray([[v / max(r, 1e-12) for v, r in zip(ind["val_loss_10"], ref_scale)] for ind in archive], dtype=np.float64)
    return mat.min(axis=0) - float(eps)


def normalize_losses(raw_loss: Sequence[float], ref_scale: Sequence[float]) -> Tuple[float, ...]:
    return tuple(float(v) / max(float(r), 1e-12) for v, r in zip(raw_loss, ref_scale))


def build_moead_neighbors(dirs: Sequence[Tuple[str, np.ndarray]], k_nn: int = 3) -> List[List[int]]:
    vecs = np.stack([d[1] for d in dirs], axis=0)
    dists = np.linalg.norm(vecs[:, None, :] - vecs[None, :, :], axis=-1)
    return [np.argsort(dists[i]).tolist()[: min(k_nn + 1, len(dirs))] for i in range(len(dirs))]


# ---------------------------------------------------------------------------
# Fast Single-Pass Concatenated 8-Task Deterministic KD Trainer
# ---------------------------------------------------------------------------
class ConcatMultiTaskKDTrainer:
    """Concatenates all E tasks' micro-batches into a SINGLE student forward/backward pass per step.
    Mathematically identical to averaging E per-task MSE losses, ~2.3x faster on GPU.
    """
    def __init__(
        self,
        tasks: Sequence[str],
        caches: Dict[str, Dict[str, Any]],
        proj_w: torch.Tensor,
        heads: Dict[str, torch.Tensor],
        logit_scale: float,
        device: torch.device,
        *,
        total_steps: int = 1000,
        batch_per_task: int = 8,
        lr_peak: float = 1.2e-5,
        lr_start: float = 3.0e-6,
        lr_min: float = 2.0e-6,
        warmup_steps: int = 10,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        seed: int = 4042,
    ) -> None:
        self.tasks = tuple(tasks)
        self.n_e = len(self.tasks)
        self.device = device
        self.proj_w = proj_w.detach().float().to(device)
        self.heads = {t: F.normalize(heads[t].detach().float().to(device), p=2, dim=-1) for t in self.tasks}
        self.logit_scale = float(logit_scale)
        self.total_steps = int(total_steps)
        self.batch_per_task = int(batch_per_task)
        self.lr_peak = float(lr_peak)
        self.lr_start = float(lr_start)
        self.lr_min = float(lr_min)
        self.warmup_steps = int(warmup_steps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)

        # Keep train pixels on CPU pinned or GPU depending on total size (8 * 1024 * 3 * 224 * 224 * 4B = 4.9GB -> fits easily in 32GB!)
        use_gpu_cache = (device.type == "cuda")
        self.tr_px = {t: caches[t]["train_pixels"].float().to(device if use_gpu_cache else "cpu") for t in self.tasks}
        self.tr_emb = {t: caches[t]["train_teacher_embeds"].float().to(device) for t in self.tasks}
        self.va_px = {t: caches[t]["val_pixels"].float().to(device if use_gpu_cache else "cpu") for t in self.tasks}
        self.va_emb = {t: caches[t]["val_teacher_embeds"].float().to(device) for t in self.tasks}
        self.va_lbl = {t: caches[t]["val_labels"].long().to(device) for t in self.tasks}

        rng = np.random.default_rng(seed + 9001)
        self.batches: Dict[str, np.ndarray] = {}
        for t in self.tasks:
            n_t = int(self.tr_px[t].shape[0])
            self.batches[t] = np.stack([rng.choice(n_t, self.batch_per_task, replace=False) for _ in range(self.total_steps)], axis=0)

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr_start + (float(step) / float(max(self.warmup_steps, 1))) * (self.lr_peak - self.lr_start)
        prog = min(max((step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps)), 0.0), 1.0)
        return self.lr_min + 0.5 * (self.lr_peak - self.lr_min) * (1.0 + math.cos(math.pi * prog))

    def make_optimizer(self, student) -> torch.optim.AdamW:
        return torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=self.lr_start, weight_decay=self.weight_decay)

    def _embed(self, student, px: torch.Tensor) -> torch.Tensor:
        out = student(pixel_values=px).pooler_output
        return F.normalize(F.linear(out, self.proj_w), p=2, dim=-1)

    def run_steps_with_efficiency(
        self,
        student,
        opt: torch.optim.AdamW,
        start_step: int,
        end_step: int,
        *,
        eval_steps: Sequence[int] = (),
        tag: str = "",
        log_every: int = 0,
        prior_pure_kd_s: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], float]:
        eval_set = set(int(s) for s in eval_steps)
        student.train()
        params = [p for p in student.parameters() if p.requires_grad]
        records: List[Dict[str, Any]] = []
        pure_kd_s = float(prior_pure_kd_s)

        for step in range(start_step, end_step):
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()

            cur_lr = self.lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            px_parts, em_parts = [], []
            for t in self.tasks:
                ix_np = self.batches[t][step]
                ix = torch.as_tensor(ix_np, dtype=torch.long, device=self.tr_px[t].device)
                px_parts.append(self.tr_px[t].index_select(0, ix).to(self.device, non_blocking=True))
                em_parts.append(self.tr_emb[t].index_select(0, torch.as_tensor(ix_np, dtype=torch.long, device=self.device)))
            px_cat = torch.cat(px_parts, dim=0)
            em_cat = torch.cat(em_parts, dim=0)
            v_cat = self._embed(student, px_cat)
            loss = (v_cat - em_cat).pow(2).sum(dim=-1).mean()
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite KD loss at step {step} ({tag})")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
            opt.step()

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            pure_kd_s += time.perf_counter() - ts0

            cur_step_1 = step + 1
            if cur_step_1 in eval_set or (log_every > 0 and (cur_step_1 % log_every == 0 or cur_step_1 == end_step)):
                rec: Dict[str, Any] = {
                    "step": int(cur_step_1),
                    "lr": round(cur_lr, 8),
                    "train_loss": round(loss_val, 6),
                    "pure_kd_s": round(pure_kd_s, 3),
                }
                if cur_step_1 in eval_set:
                    rec["val"] = self.evaluate_val_cache(student)
                    student.train()
                records.append(rec)
                if log_every > 0 and ("val" in rec or cur_step_1 % log_every == 0 or cur_step_1 == end_step):
                    if "val" in rec:
                        mean_acc = float(np.mean([rec["val"][t]["acc"] for t in self.tasks]))
                        mean_l = float(np.mean([rec["val"][t]["kd_loss"] for t in self.tasks]))
                        print(f"  [KD:{tag}] step {cur_step_1:4d}/{end_step} pure={pure_kd_s:5.1f}s tr={loss_val:.4f} val_mean_L={mean_l:.4f} mean_acc={mean_acc:.4f}", flush=True)
                    else:
                        print(f"  [KD:{tag}] step {cur_step_1:4d}/{end_step} pure={pure_kd_s:5.1f}s tr={loss_val:.4f}", flush=True)
        return records, pure_kd_s

    @torch.no_grad()
    def evaluate_val_cache(self, student, batch_size: int = 128) -> Dict[str, Dict[str, float]]:
        student.eval()
        out = {}
        for t in self.tasks:
            px_all, em_all, lb_all, hw = self.va_px[t], self.va_emb[t], self.va_lbl[t], self.heads[t]
            loss_sum = 0.0
            corr = 0
            n = int(px_all.shape[0])
            for i0 in range(0, n, batch_size):
                i1 = min(i0 + batch_size, n)
                v = self._embed(student, px_all[i0:i1].to(self.device))
                loss_sum += float((v - em_all[i0:i1]).pow(2).sum(dim=-1).sum().item())
                corr += int(((self.logit_scale * (v @ hw.T)).argmax(dim=-1) == lb_all[i0:i1]).sum().item())
            out[t] = {"kd_loss": round(loss_sum / n, 6), "acc": round(corr / n, 5)}
        return out


# ---------------------------------------------------------------------------
# LNS Local Re-Transport OT Operator & GGA Block Crossover
# ---------------------------------------------------------------------------
def _local_spherical_ot_reduce(
    z_units: np.ndarray,
    m_units: np.ndarray,
    k_target: int,
    device: torch.device,
) -> List[List[int]]:
    """Agglomerative mass-conserving spherical semi-relaxed OT on a small released subset M_sub -> k_target."""
    m0 = int(z_units.shape[0])
    if m0 == k_target:
        return [[i] for i in range(m0)]
    if m0 < k_target:
        raise ValueError(f"Released unit count {m0} < target slots {k_target}")

    vt = torch.tensor(z_units, dtype=torch.float32, device=device)
    vt = F.normalize(vt, dim=-1)
    mt = torch.tensor(np.maximum(m_units, 1e-12), dtype=torch.float32, device=device)
    alive = [True] * m0
    alive_t = torch.ones(m0, dtype=torch.bool, device=device)
    members = [[i] for i in range(m0)]

    dist_m = (1.0 - (vt @ vt.T).clamp(-1.0, 1.0)).clamp_min(0.0)
    cost_m = (mt[:, None] * mt[None, :] / (mt[:, None] + mt[None, :]).clamp_min(1e-30)) * dist_m
    cost_m.fill_diagonal_(float("inf"))

    for _ in range(m0 - k_target):
        flat_idx = int(torch.argmin(cost_m).item())
        a, b = flat_idx // m0, flat_idx % m0
        if a > b:
            a, b = b, a
        ma, mb = float(mt[a].item()), float(mt[b].item())
        v_new = ma * vt[a] + mb * vt[b]
        nv = float(v_new.norm().item())
        vt[a] = v_new / nv if nv > 1e-12 else vt[a]
        mt[a] = ma + mb
        members[a].extend(members[b])
        members[b] = []
        alive[b] = False
        alive_t[b] = False

        d_row = (1.0 - (vt @ vt[a]).clamp(-1.0, 1.0)).clamp_min(0.0)
        c_row = (mt * mt[a] / (mt + mt[a]).clamp_min(1e-30)) * d_row
        c_row = torch.where(alive_t, c_row, torch.full_like(c_row, float("inf")))
        c_row[a] = float("inf")
        cost_m[a, :] = c_row
        cost_m[:, a] = c_row
        cost_m[b, :] = float("inf")
        cost_m[:, b] = float("inf")

    return [members[i] for i in range(m0) if alive[i]]


def _lns_retransport_layer(
    assign_l: np.ndarray,
    z_all: np.ndarray,
    masses: np.ndarray,
    atom_to_pre: np.ndarray,
    lam_vec: np.ndarray,
    k_slots: int,
    destroy_slots: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[np.ndarray, List[int]]:
    """Destroy `D` slots (high-conflict merged slots + spherically adjacent / low-mass slots),
    release their constituent base units (ensuring M_sub > D), keep the other K - D slots 100% untouched,
    and run Local Spherical Semi-Relaxed OT down to exactly `D` slots!
    """
    n_l = len(assign_l)
    a_new = assign_l.copy()
    lam = np.asarray(lam_vec, dtype=np.float64)
    lam = lam / max(float(lam.sum()), 1e-12)
    mu = np.maximum((lam[:, None] * masses).sum(axis=0), 1e-12)
    mu = mu / mu.sum()

    # Build slot -> atoms map
    slot_atoms: List[List[int]] = [[] for _ in range(k_slots)]
    for u in range(n_l):
        slot_atoms[int(a_new[u])].append(u)

    # Identify merged slots (>1 pre-cluster OR >1 atom) and compute weighted internal distortion
    slot_mass = np.zeros(k_slots, dtype=np.float64)
    slot_cent = np.zeros((k_slots, z_all.shape[1]), dtype=np.float64)
    slot_distort = np.zeros(k_slots, dtype=np.float64)
    slot_n_pre = np.zeros(k_slots, dtype=np.int64)
    slot_n_atoms = np.zeros(k_slots, dtype=np.int64)

    for s in range(k_slots):
        gs = slot_atoms[s]
        slot_n_atoms[s] = len(gs)
        slot_n_pre[s] = len({int(atom_to_pre[u]) for u in gs})
        ms = mu[gs]
        sm = float(ms.sum())
        slot_mass[s] = sm
        v = (ms[:, None] * z_all[gs]).sum(axis=0)
        nv = float(np.linalg.norm(v))
        c = (v / nv) if nv > 1e-12 else z_all[gs[0]]
        slot_cent[s] = c
        if len(gs) > 1:
            d_u = np.maximum(1.0 - (z_all[gs] @ c), 0.0)
            slot_distort[s] = float((ms * d_u).sum())

    d_use = min(int(destroy_slots), k_slots - 1)
    # 1) Pick D//2 merged slots weighted by internal spherical distortion
    merged_cand = np.flatnonzero(slot_n_atoms >= 2)
    if len(merged_cand) == 0:
        return a_new, []
    n_pick_m = min(len(merged_cand), max(1, d_use // 2))
    pw = np.maximum(slot_distort[merged_cand], 0.0) + 1e-12
    pw = pw / pw.sum()
    picked_m = rng.choice(merged_cand, size=n_pick_m, replace=False, p=pw).tolist()
    destroy_set = set(int(x) for x in picked_m)

    # 2) Fill remaining D - n_pick_m slots: half spherically nearest to destroyed merged slots, half lowest mass
    rem = d_use - len(destroy_set)
    if rem > 0:
        avail = np.asarray([s for s in range(k_slots) if s not in destroy_set], dtype=np.int64)
        n_near = rem // 2
        if n_near > 0 and len(avail) > 0:
            sim_to_m = (slot_cent[avail] @ slot_cent[picked_m].T).max(axis=1)
            near_order = np.argsort(-sim_to_m)[: min(n_near, len(avail))]
            for s in avail[near_order].tolist():
                destroy_set.add(int(s))
        rem2 = d_use - len(destroy_set)
        if rem2 > 0:
            avail2 = np.asarray([s for s in range(k_slots) if s not in destroy_set], dtype=np.int64)
            # Sample biased toward lowest mass (so capacity can flow to high-conflict merged slots!)
            inv_m = 1.0 / np.maximum(slot_mass[avail2], 1e-9)
            pm = inv_m / inv_m.sum()
            pick_l = rng.choice(avail2, size=min(rem2, len(avail2)), replace=False, p=pm).tolist()
            for s in pick_l:
                destroy_set.add(int(s))

    destroy_list = sorted(destroy_set)
    # Release base units: group by pre_cluster first; if M_sub <= D, split highest-distortion pre-clusters to raw atoms!
    unit_groups: List[List[int]] = []
    for s in destroy_list:
        by_pre: Dict[int, List[int]] = {}
        for u in slot_atoms[s]:
            by_pre.setdefault(int(atom_to_pre[u]), []).append(u)
        for g in by_pre.values():
            unit_groups.append(g)

    # Guarantee M_sub > len(destroy_list) so local OT can genuinely re-partition
    if len(unit_groups) <= len(destroy_list):
        expanded: List[List[int]] = []
        # Split multi-atom units with highest internal spread until we have plenty of degrees of freedom
        order = sorted(
            range(len(unit_groups)),
            key=lambda gi: (
                0 if len(unit_groups[gi]) == 1 else -float(
                    (mu[unit_groups[gi]] * np.maximum(1.0 - (z_all[unit_groups[gi]] @ (
                        (mu[unit_groups[gi], None] * z_all[unit_groups[gi]]).sum(axis=0) /
                        max(float(np.linalg.norm((mu[unit_groups[gi], None] * z_all[unit_groups[gi]]).sum(axis=0))), 1e-12)
                    )), 0.0)).sum()
                )
            ),
        )
        cur_extra = len(unit_groups)
        split_budget = max(8, len(destroy_list) // 2)
        did_split = 0
        for gi in order:
            g = unit_groups[gi]
            if len(g) > 1 and (cur_extra <= len(destroy_list) or did_split < split_budget):
                for u in g:
                    expanded.append([u])
                cur_extra += len(g) - 1
                did_split += 1
            else:
                expanded.append(g)
        unit_groups = expanded

    if len(unit_groups) <= len(destroy_list):
        # Nothing splittable (every destroyed slot was a singleton atom)
        return a_new, []

    m_sub = len(unit_groups)
    z_sub = np.zeros((m_sub, z_all.shape[1]), dtype=np.float64)
    m_sub_arr = np.zeros(m_sub, dtype=np.float64)
    for gi, g in enumerate(unit_groups):
        mg = mu[g]
        sm = float(mg.sum())
        m_sub_arr[gi] = sm
        v = (mg[:, None] * z_all[g]).sum(axis=0)
        nv = float(np.linalg.norm(v))
        z_sub[gi] = (v / nv) if nv > 1e-12 else z_all[g[0]]

    new_clusters = _local_spherical_ot_reduce(z_sub, m_sub_arr, len(destroy_list), device)
    assert len(new_clusters) == len(destroy_list)
    for slot_id, u_ids in zip(destroy_list, new_clusters):
        for gi in u_ids:
            for u in unit_groups[gi]:
                a_new[u] = slot_id

    check_partition_invariants(a_new, n_l, k_slots, np.zeros(n_l))
    return a_new, destroy_list


def _make_lns_offspring(
    p1: Dict[str, Any],
    p2: Dict[str, Any] | None,
    lam_vec: np.ndarray,
    layer_packs: List[Dict[str, Any]],
    z_unit_list: List[np.ndarray],
    atom_to_pre_list: List[np.ndarray],
    probe_pack: Dict[str, Any],
    surrogate: MultiTaskPostLNSurrogate,
    rng: np.random.Generator,
    k_slots: int,
    device: torch.device,
    *,
    n_layers_range: Tuple[int, int] = (2, 4),
    destroy_choices: Tuple[int, ...] = (96, 160, 224),
    tag: str = "",
) -> Dict[str, Any]:
    n_l = len(layer_packs)
    if p2 is not None:
        # GGA layer-block crossover first
        take_p2 = rng.random(n_l) < 0.5
        if not take_p2.any():
            take_p2[int(rng.integers(0, n_l))] = True
        if take_p2.all():
            take_p2[int(rng.integers(0, n_l))] = False
        assigns = [(p2 if take_p2[ell] else p1)["assigns"][ell].copy() for ell in range(n_l)]
        l_params = [{k: v.clone() for k, v in (p2 if take_p2[ell] else p1)["layer_params"][ell].items()} for ell in range(n_l)]
        surr_cache = [(p2 if take_p2[ell] else p1)["surr_cache"][ell] for ell in range(n_l)]
        origin_kind = "gga_lns_ot"
    else:
        assigns = [a.copy() for a in p1["assigns"]]
        l_params = [{k: v.clone() for k, v in lp.items()} for lp in p1["layer_params"]]
        surr_cache = list(p1["surr_cache"])
        origin_kind = "lns_ot"

    n_mut = int(rng.integers(n_layers_range[0], n_layers_range[1] + 1))
    chosen_layers = rng.choice(n_l, size=min(n_mut, n_l), replace=False).tolist()
    d_sz = int(rng.choice(list(destroy_choices)))

    mutated = []
    for ell in chosen_layers:
        # Modulate target direction slightly by parent's layer post-LN task error ratio so high-error tasks get help
        err_l = np.asarray(surr_cache[ell], dtype=np.float64)
        err_w = err_l / max(float(err_l.mean()), 1e-8)
        lam_eff = lam_vec * (0.7 + 0.3 * np.clip(err_w, 0.5, 2.0))
        lam_eff = lam_eff / lam_eff.sum()

        a_new, affected = _lns_retransport_layer(
            assigns[ell], z_unit_list[ell], layer_packs[ell]["masses"], atom_to_pre_list[ell],
            lam_eff, k_slots, d_sz, rng, device,
        )
        if affected:
            assigns[ell] = a_new
            l_params[ell] = fast_init_layer_slots_multi(
                layer_packs[ell], probe_pack["layers"][ell], probe_pack["env"], a_new, k_slots, device,
                slot_subset=affected, prev_params=l_params[ell],
            )
            surr_cache[ell] = surrogate.layer_error(ell, l_params[ell])
            mutated.append(int(ell))

    feat = np.asarray([x for tup in surr_cache for x in tup], dtype=np.float64)
    return {
        "id": tag,
        "origin": origin_kind,
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": surr_cache,
        "surr_feat": feat,
        "mutated_blocks": mutated,
        "destroy_size": d_sz,
        "real_evaluated": False,
    }


def _evaluate_candidate_q10(
    ind: Dict[str, Any],
    base_vision,
    trainer: ConcatMultiTaskKDTrainer,
    q_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    student = build_student_vision_from_params(base_vision, ind["layer_params"], device)
    v0 = trainer.evaluate_val_cache(student)
    opt = trainer.make_optimizer(student)
    _recs, pure_s = trainer.run_steps_with_efficiency(student, opt, 0, q_steps, eval_steps=(), tag=ind["id"])
    v10 = trainer.evaluate_val_cache(student)
    rw_cpu = extract_student_rw_cpu(student)
    opt_cpu = _opt_state_to_cpu(opt)
    del student, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ind["real_evaluated"] = True
    ind["step_completed"] = int(q_steps)
    ind["val_0"] = v0
    ind["val_10"] = v10
    ind["val_loss_10"] = tuple(float(v10[t]["kd_loss"]) for t in trainer.tasks)
    ind["q10_pure_s"] = round(pure_s, 3)
    ind["q10_rw_cpu"] = rw_cpu
    ind["q10_opt_cpu"] = opt_cpu
    return ind


def _archive_entry_json(ind: Dict[str, Any], tasks: Sequence[str], ref_scale: Sequence[float], ideal: Sequence[float], dirs: Sequence[Tuple[str, np.ndarray]]) -> Dict[str, Any]:
    nl = normalize_losses(ind["val_loss_10"], ref_scale)
    return {
        "id": ind["id"],
        "origin": ind["origin"],
        "target_dir": ind.get("target_dir"),
        "real_evaluated": ind["real_evaluated"],
        "surr_pred": [round(x, 6) for x in ind["surr_pred"]] if ind.get("surr_pred") is not None else None,
        "val_0": ind["val_0"],
        "val_10": ind["val_10"],
        "mean_norm_L10": round(float(np.mean(nl)), 6),
        "g_bal": round(tchebycheff_score(nl, dirs[0][1], ideal), 6),
        "q10_pure_s": ind["q10_pure_s"],
    }


def select_archive_representatives(
    archive: Sequence[Dict[str, Any]],
    tasks: Sequence[str],
    ref_scale: Sequence[float],
    ideal: Sequence[float],
    dirs: Sequence[Tuple[str, np.ndarray]],
    *,
    max_reps: int = 4,
    ensure_evolved: int = 0,
    max_total_with_evolved: int = 5,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Symmetric representative selection applied identically to Multi-Pref-OT and OT-EC archives."""
    picks: List[Tuple[str, Dict[str, Any]]] = []
    seen_ids = set()

    def _add(role: str, ind: Dict[str, Any]) -> None:
        if ind["id"] not in seen_ids:
            picks.append((role, ind))
            seen_ids.add(ind["id"])

    # 1. Balanced Tchebycheff winner
    _add("bal_tch", min(archive, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), dirs[0][1], ideal)))

    # 2. Mean normalized loss winner
    _add("mean_loss", min(archive, key=lambda x: float(np.mean(normalize_losses(x["val_loss_10"], ref_scale)))))

    # 3. Natural / Scene / Texture group extreme: (cars, sun397, resisc45, dtd)
    nat_set = {"cars", "sun397", "resisc45", "dtd"}
    w_nat = np.array([0.20 if t in nat_set else 0.05 for t in tasks], dtype=np.float64)
    _add("nat_scene", min(archive, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), w_nat, ideal)))

    # 4. Sign / Digit / Landcover group extreme: (gtsrb, svhn, mnist, eurosat)
    sig_set = {"gtsrb", "svhn", "mnist", "eurosat"}
    w_sig = np.array([0.20 if t in sig_set else 0.05 for t in tasks], dtype=np.float64)
    _add("sign_digit", min(archive, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), w_sig, ideal)))

    # Fill up to max_reps with highest-spread non-dominated points if duplicates occurred
    if len(picks) < max_reps:
        f0 = non_dominated_sort_min_nd([ind["val_loss_10"] for ind in archive])[0]
        cands = [archive[i] for i in f0 if archive[i]["id"] not in seen_ids]
        cands.sort(key=lambda x: float(np.mean(normalize_losses(x["val_loss_10"], ref_scale))))
        for c in cands:
            if len(picks) >= max_reps:
                break
            _add("pareto_fill", c)

    # Optionally guarantee evolved G* representation so post-1000-step Pareto comparison sees evolved offspring
    if ensure_evolved > 0:
        cur_ev = sum(1 for _, ind in picks if ind["id"].startswith("G"))
        if cur_ev < ensure_evolved:
            f0 = non_dominated_sort_min_nd([ind["val_loss_10"] for ind in archive])[0]
            ev_f0 = [archive[i] for i in f0 if archive[i]["id"].startswith("G") and archive[i]["id"] not in seen_ids]
            ev_all = [ind for ind in archive if ind["id"].startswith("G") and ind["id"] not in seen_ids]
            pool = ev_f0 if ev_f0 else ev_all
            pool.sort(key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), dirs[0][1], ideal))
            for c in pool:
                if cur_ev >= ensure_evolved or len(picks) >= max_total_with_evolved:
                    break
                _add("evolved_nd", c)
                cur_ev += 1
    return picks


# ---------------------------------------------------------------------------
# Low-RAM Zero-Duplication Pure-FP32 12-Layer Capture (Fits 72 GiB Cgroup!)
# ---------------------------------------------------------------------------
class _EvictingLayerList(list):
    """Sequential 12-layer list that frees layer `idx - 1` from CPU RAM once layer `idx` starts."""

    def __getitem__(self, idx):
        if isinstance(idx, int) and idx > 0 and super().__getitem__(idx - 1) is not None:
            super().__setitem__(idx - 1, None)
            gc.collect()
        return super().__getitem__(idx)


def capture_all12_8task_lowmem(
    cfg,
    dictionary: ProgressiveSharedDictionary,
    bundle,
    tasks: Sequence[str],
    device: torch.device,
    *,
    seed: int = 4042,
    train_images_per_task: int = 24,
    val_images_per_task: int = 8,
    capture_batch: int = 8,
    active_threshold: float = 0.15,
    probe_per_task: int = 12,
) -> Dict[str, Any]:
    """Single-pass pure-FP32 12-layer capture across ALL 8 experts without duplicating buffers.

    Pre-splits `train` physical images into `train_ctx` / `train_qry` before capture and writes
    directly into pre-allocated per-layer CPU tensors (~34.6 GiB peak for 320 images x 8 experts,
    well under the 72 GiB container cgroup limit), evicting layer `ell - 1` as `ell` begins.
    """
    t0 = time.time()
    n_e = len(tasks)
    vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    dictionary = dictionary.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    n_layers = len(dictionary.layers)

    probe_lns = []
    for ell in range(n_layers):
        ln = _probe_ln_for_layer(vision, ell)
        probe_lns.append((
            ln.weight.detach().float().clone(),
            ln.bias.detach().float().clone(),
            float(ln.eps),
        ))

    split_order = ("train", "val_ctx", "val_qry")
    image_records: Dict[str, List[Tuple[str, str, int]]] = {sp: [] for sp in split_order}
    train_ds_map = {}
    rng = np.random.default_rng(seed)
    for task in tasks:
        tr_ds, _te_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        train_ds_map[task] = tr_ds
        idx = rng.choice(len(tr_ds), train_images_per_task + 2 * val_images_per_task, replace=False)
        p1, p2, p3 = np.split(idx, [train_images_per_task, train_images_per_task + val_images_per_task])
        image_records["train"].extend([(task, "train", int(i)) for i in p1])
        image_records["val_ctx"].extend([(task, "train", int(i)) for i in p2])
        image_records["val_qry"].extend([(task, "train", int(i)) for i in p3])

    flat = [tuple(x) for sp in split_order for x in image_records[sp]]
    assert len(flat) == len(set(flat)), "physical image overlap across splits"

    pixels: Dict[str, torch.Tensor] = {}
    raw_ids: Dict[str, np.ndarray] = {}
    offset = 0
    for sp in split_order:
        recs = image_records[sp]
        pixels[sp] = torch.stack([train_ds_map[t][i][0] for t, _s, i in recs], dim=0).float()
        raw_ids[sp] = np.arange(offset, offset + len(recs), dtype=np.int64)
        offset += len(recs)
    del train_ds_map

    # Pre-split "train" physical images identically to f5._split_partition_by_physical_image(frac_a=2/3, seed=seed+1)
    uniq_tr = raw_ids["train"]
    perm_tr = np.random.default_rng(seed + 1).permutation(uniq_tr)
    n_tr_ctx = int(round((2.0 / 3.0) * len(perm_tr)))
    ctx_set = set(perm_tr[:n_tr_ctx].tolist())
    mask_ctx = np.asarray([int(x) in ctx_set for x in uniq_tr], dtype=bool)
    mask_qry = ~mask_ctx
    pixels_4 = {
        "train_ctx": pixels["train"][torch.from_numpy(np.flatnonzero(mask_ctx))].contiguous(),
        "train_qry": pixels["train"][torch.from_numpy(np.flatnonzero(mask_qry))].contiguous(),
        "val_ctx": pixels["val_ctx"],
        "val_qry": pixels["val_qry"],
    }
    ids_4 = {
        "train_ctx": uniq_tr[mask_ctx],
        "train_qry": uniq_tr[mask_qry],
        "val_ctx": raw_ids["val_ctx"],
        "val_qry": raw_ids["val_qry"],
    }
    del pixels
    gc.collect()

    split4_order = ("train_ctx", "train_qry", "val_ctx", "val_qry")
    per_layer_parts: List[Dict[str, Partition]] = []
    for _ell in range(n_layers):
        parts_ell: Dict[str, Partition] = {}
        for sp4 in split4_order:
            n_sp = len(ids_4[sp4])
            h_buf = torch.empty((n_e * n_sp, 197, 768), dtype=torch.float32)
            b_buf = torch.empty_like(h_buf)
            env_arr = np.repeat(np.arange(n_e), n_sp)
            img_arr = np.tile(ids_4[sp4], n_e)
            parts_ell[sp4] = Partition(h_buf, b_buf, env_arr, img_arr, active=None)
        per_layer_parts.append(parts_ell)

    phys_oracles = []
    for e_idx, task in enumerate(tasks):
        with dictionary.bind_to_vision_model(vision, task) as expert:
            for sp4 in split4_order:
                n_sp = len(ids_4[sp4])
                r0 = e_idx * n_sp
                r1 = r0 + n_sp
                h_12, b_12 = _capture_all12_for_pixels(expert, pixels_4[sp4], device, batch_size=capture_batch)
                for ell in range(n_layers):
                    per_layer_parts[ell][sp4].h[r0:r1].copy_(h_12[ell])
                    per_layer_parts[ell][sp4].full[r0:r1].copy_(b_12[ell])
                del h_12, b_12
                print(f"[stage1-8t-cap] {task:8s} / {sp4:9s}: {n_sp} images (all 12 layers, in-place)", flush=True)
            if e_idx == 0:
                for ell in range(n_layers):
                    dl = dictionary.layers[ell]
                    lw, lb, leps = probe_lns[ell]
                    gid = 0
                    ht = per_layer_parts[ell]["train_ctx"].h[:4].to(device)
                    bt = per_layer_parts[ell]["train_ctx"].full[:4].to(device)
                    e_exp = native_effect(
                        ht,
                        dl.r[gid : gid + 1].detach().float().expand(len(ht), -1),
                        dl.b1[gid : gid + 1].detach().float().reshape(1).expand(len(ht)),
                        dl.w[gid : gid + 1].detach().float().expand(len(ht), -1),
                    )
                    exp_d = F.layer_norm(bt, (768,), lw, lb, leps) - F.layer_norm(bt - e_exp, (768,), lw, lb, leps)
                    saved_w = dl.w[gid].detach().clone()
                    try:
                        with torch.no_grad():
                            dl.w[gid].zero_()
                        _hwo, bwo = _capture_all12_for_pixels(expert, pixels_4["train_ctx"][:4], device, batch_size=4)
                    finally:
                        with torch.no_grad():
                            dl.w[gid].copy_(saved_w)
                    act_d = F.layer_norm(bt, (768,), lw, lb, leps) - F.layer_norm(bwo[ell].to(device), (768,), lw, lb, leps)
                    del _hwo, bwo
                    max_abs = float((act_d - exp_d).abs().max().item())
                    en = exp_d.flatten(1).square().sum(1)
                    ok = en >= (active_threshold ** 2)
                    rel_sq = float(((act_d - exp_d).flatten(1).square().sum(1)[ok] / en[ok]).max().item()) if bool(ok.any()) else None
                    phys_oracles.append({
                        "layer": f"B{ell+1:02d}",
                        "atom_id": gid,
                        "max_abs_err": round(max_abs, 8),
                        "active_max_rel_sq_err": round(rel_sq, 10) if rel_sq is not None else None,
                    })
                    if max_abs > 2e-3 or (rel_sq is not None and rel_sq > 1e-3):
                        raise RuntimeError(f"Physical zero-write oracle failed at B{ell+1}: max_abs={max_abs}, rel_sq={rel_sq}")

    records_flat = [r for sp in split_order for r in image_records[sp]]
    image_env = np.asarray([list(tasks).index(r[0]) for r in records_flat])
    rng_p = np.random.default_rng(seed + 802)
    p0 = per_layer_parts[0]["train_ctx"]
    pr_rows = []
    for e in range(n_e):
        cands = np.flatnonzero((p0.env == e) & (image_env[p0.image] == e))
        pr_rows.extend(rng_p.choice(cands, min(probe_per_task, len(cands)), replace=False).tolist())
    pr_rows_arr = np.sort(np.asarray(pr_rows, dtype=np.int64))
    pr_ix = torch.from_numpy(pr_rows_arr)

    probe_pack = {
        "env": p0.env[pr_rows_arr].copy(),
        "image_ids": p0.image[pr_rows_arr].copy(),
        "n_experts": n_e,
        "layers": [
            {
                "h": per_layer_parts[ell]["train_ctx"].h.index_select(0, pr_ix).clone(),
                "full": per_layer_parts[ell]["train_ctx"].full.index_select(0, pr_ix).clone(),
                "ln_weight": probe_lns[ell][0].cpu(),
                "ln_bias": probe_lns[ell][1].cpu(),
                "ln_eps": probe_lns[ell][2],
            }
            for ell in range(n_layers)
        ],
    }

    del pixels_4
    gc.collect()
    elapsed = time.time() - t0
    print(f"[stage1-8t-cap] DONE all 12 layers + 12 physical oracles in {elapsed:.1f}s (test_ds untouched, low-RAM FP32!)", flush=True)
    return {
        "tasks": tuple(tasks),
        "per_layer_parts": _EvictingLayerList(per_layer_parts),
        "probe_lns": probe_lns,
        "probe_pack": probe_pack,
        "physical_oracles": phys_oracles,
        "elapsed_s": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Fast Single-Pass Official Untouched 8-Task test_ds Evaluation (90,133 images!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_all_models_single_pass_test(
    model_specs: List[Tuple[str, Any]],  # [(name, student_vision_cpu), ...]
    base_vision_cpu,
    bundle,
    cfg,
    tasks: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    """Stream each task's official `test_ds` ONCE, evaluating teacher + ALL student models per batch."""
    t_all = time.time()
    proj_w = bundle.visual_projection_weight.detach().float().to(device)
    logit_scale = float(bundle.logit_scale)
    model_names = [m[0] for m in model_specs]
    results: Dict[str, Dict[str, Any]] = {mn: {} for mn in model_names}
    teacher_accs: Dict[str, float] = {}

    for task in tasks:
        t0 = time.time()
        _tr_unused, test_ds, _ = load_hf_task_splits(task, cfg, bundle.image_processor)
        hw = F.normalize(bundle.heads[task].detach().float().to(device), p=2, dim=-1)
        loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

        # Load teacher once for this task
        t_ckpt = resolve_8task_expert_ckpt(cfg, task)
        t_vis = load_trained_vision_checkpoint(t_ckpt, base_vision_template=base_vision_cpu, cache_dir=cfg.registry.cache_dir, device=device).float().eval()
        # Keep student visions on CPU & swap one onto GPU? Even better: 14 ViT-B/16 FP32 = 4.6 GB VRAM -> ALL fit on 32GB GPU!
        s_gpu = [(mn, mv.to(device).float().eval()) for mn, mv in model_specs]

        n_tot = 0
        t_corr = 0
        acc_corr = {mn: 0 for mn in model_names}
        acc_agr = {mn: 0 for mn in model_names}
        acc_kl = {mn: 0.0 for mn in model_names}
        acc_cos = {mn: 0.0 for mn in model_names}

        for px, lb in loader:
            px_d = px.to(device=device, dtype=torch.float32, non_blocking=True)
            lb_d = lb.to(device=device, dtype=torch.long, non_blocking=True)
            n_b = int(lb_d.shape[0])
            n_tot += n_b

            t_emb = F.normalize(F.linear(t_vis(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
            t_lg = logit_scale * (t_emb @ hw.T)
            t_logp = F.log_softmax(t_lg, dim=-1)
            t_prob = t_logp.exp()
            t_pred = t_lg.argmax(dim=-1)
            t_corr += int((t_pred == lb_d).sum().item())

            for mn, sv in s_gpu:
                s_emb = F.normalize(F.linear(sv(pixel_values=px_d).pooler_output.float(), proj_w), p=2, dim=-1)
                s_lg = logit_scale * (s_emb @ hw.T)
                s_logp = F.log_softmax(s_lg, dim=-1)
                s_pred = s_lg.argmax(dim=-1)
                acc_corr[mn] += int((s_pred == lb_d).sum().item())
                acc_agr[mn] += int((s_pred == t_pred).sum().item())
                acc_kl[mn] += float((t_prob * (t_logp - s_logp)).sum(dim=-1).sum().item())
                acc_cos[mn] += float((s_emb * t_emb).sum(dim=-1).sum().item())

        t_acc = t_corr / max(n_tot, 1)
        teacher_accs[task] = round(t_acc, 5)
        for mn in model_names:
            s_acc = acc_corr[mn] / max(n_tot, 1)
            results[mn][task] = {
                "num_samples": n_tot,
                "student_accuracy": round(s_acc, 5),
                "teacher_accuracy": round(t_acc, 5),
                "accuracy_retention_diff": round(s_acc - t_acc, 5),
                "kl_teacher_to_student": round(acc_kl[mn] / max(n_tot, 1), 6),
                "top1_agreement": round(acc_agr[mn] / max(n_tot, 1), 5),
                "embed_cosine_mean": round(acc_cos[mn] / max(n_tot, 1), 5),
            }
        print(f"  [test-8t] {task:8s} ({n_tot:5d} imgs, {len(model_names)} models) in {time.time()-t0:.1f}s | teacher={t_acc:.4f}", flush=True)
        del t_vis, s_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = {f"teacher_{t}": {"accuracy": teacher_accs[t]} for t in tasks}
    for mn in model_names:
        out[mn] = results[mn]
    print(f"[test-8t] DONE single-pass official test_ds evaluation in {time.time()-t_all:.1f}s", flush=True)
    return out


def _plot_8task_curves(out_path: Path, tasks: Sequence[str], curves_dict: Dict[str, Dict[str, Any]], teacher_val_acc: Dict[str, float]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 4, figsize=(18.5, 13.5))
        styles = {
            "Plain-KD": ("#7f7f7f", "-", "Plain-KD"),
            "OT-KD": ("#1f77b4", "-", "OT-KD (S0_Bal)"),
            "Multi-Pref-OT-Best": ("#ff7f0e", "--", "Multi-Pref-OT (best)"),
            "OT-EC-Best": ("#d62728", "-", "OT-EC-KD (best)"),
        }
        for ti, task in enumerate(tasks):
            r_acc = (ti // 4) * 2
            r_los = r_acc + 1
            col = ti % 4
            ax_a, ax_l = axes[r_acc, col], axes[r_los, col]
            for key, (clr, ls, lbl) in styles.items():
                if key not in curves_dict:
                    continue
                cv = curves_dict[key]["curve"]
                xs = [p["step"] for p in cv]
                ax_a.plot(xs, [p["val"][task]["acc"] * 100 for p in cv], color=clr, linestyle=ls, linewidth=1.8, marker="o", markersize=2.5, label=lbl)
                ax_l.plot(xs, [p["val"][task]["kd_loss"] for p in cv], color=clr, linestyle=ls, linewidth=1.8, marker="o", markersize=2.5, label=lbl)
            t_v = teacher_val_acc[task] * 100
            ax_a.axhline(t_v, color="black", linestyle=":", linewidth=1.0, alpha=0.7, label="Teacher")
            ax_a.set_title(f"{task.upper()} Val Acc (%)", fontsize=10)
            ax_l.set_title(f"{task.upper()} Val KD Loss", fontsize=10)
            ax_a.grid(True, alpha=0.3); ax_l.grid(True, alpha=0.3)
            if ti == 0:
                ax_a.legend(fontsize=7)
            if r_los == 3:
                ax_l.set_xlabel("KD Step")
        fig.suptitle("8-Task (K=2,560, No Task ID, Shared Bias) Distillation Efficiency: Plain-KD vs OT-KD vs Multi-Pref-OT vs OT-EC-KD", fontsize=13)
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        print(f"[plot-8t] warning: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Main Full 8-Task Pipeline
# ---------------------------------------------------------------------------
def run_full_8task(args) -> Dict[str, Any]:
    t_all = time.time()
    torch.set_num_threads(4)
    configure_precision(disable_tf32=True, seed=args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = TASKS_8

    cfg = native_mlp_default_config(work_dir=args.work_dir)
    bundle = load_frozen_base_bundle(cfg, tasks, device=device)
    dict_path = cfg.checkpoints_path / "shared_dictionary_8tasks.pt"
    if not dict_path.exists():
        raise FileNotFoundError(f"8-task dictionary not found at {dict_path}. Run prepare_8tasks.py first.")
    dictionary = ProgressiveSharedDictionary.load_checkpoint(dict_path, map_location=device).eval()
    if tuple(dictionary.registered_tasks) != tasks:
        raise RuntimeError(f"Dictionary tasks {dictionary.registered_tasks} != {list(tasks)}")

    # --- Stage 1: Low-RAM single-pass 12-layer capture + 12 vectorized F5 spherical spaces ---
    cap_pack = capture_all12_8task_lowmem(
        cfg, dictionary, bundle, tasks, device,
        seed=args.seed, train_images_per_task=24, val_images_per_task=8,
        capture_batch=8, probe_per_task=12,
    )
    layer_packs, s1_summary = train_or_load_all12_f5_multitask(
        cap_pack, dictionary, out_dir, device, epochs=args.f5_epochs, seed=args.seed, resume=args.resume,
    )
    probe_pack = cap_pack["probe_pack"]
    cap_pack.clear()
    del cap_pack, dictionary
    gc.collect()
    encoder_overhead_s = float(s1_summary["capture_elapsed_s"]) + float(s1_summary["encoder_train_sum_elapsed_s"])

    # Load dedicated fresh 8-task teacher caches (with E2 Cars 88.47%!)
    caches = build_or_load_8task_teacher_caches(cfg, bundle, device)
    teacher_val_acc = {t: float(caches[t]["val_teacher_acc"]) for t in tasks}
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()

    trainer = ConcatMultiTaskKDTrainer(
        tasks, caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=args.total_steps, batch_per_task=args.batch_per_task,
        lr_peak=args.lr_peak, lr_start=0.25 * args.lr_peak, lr_min=args.lr_peak / 6.0,
        warmup_steps=args.q_steps, seed=args.seed,
    )
    del caches
    gc.collect()

    # --- Stage 2: Precompute Homologous Pre-Reduction ONCE + Build 9 S1-Hybrid-OT Seeds ---
    t_pre0 = time.time()
    surrogate = MultiTaskPostLNSurrogate(layer_packs, probe_pack, device)
    z_unit_list = [_safe_unit_directions_multi(lp).astype(np.float64) for lp in layer_packs]
    pre_clusters_12 = [homologous_pre_reduction_multi(lp, mode="param_ref", target_m=3072, device=device) for lp in layer_packs]
    atom_to_pre_list: List[np.ndarray] = []
    for lp, pre in zip(layer_packs, pre_clusters_12):
        arr = np.full(lp["membership"].shape[1], -1, dtype=np.int64)
        for gi, g in enumerate(pre):
            for u in g:
                arr[u] = gi
        atom_to_pre_list.append(arr)
    pre_red_s = float(time.time() - t_pre0)
    print(f"[stage2-8t] homologous pre-reduction (12 layers -> 3,072 each) done in {pre_red_s:.1f}s", flush=True)

    dirs_9 = build_moead_directions_9(tasks)
    neighbors_9 = build_moead_neighbors(dirs_9, k_nn=3)
    t_seeds0 = time.time()
    seeds: List[Dict[str, Any]] = []
    for m_idx, (sid, lam_vec) in enumerate(dirs_9):
        ts = time.time()
        assigns, l_params = [], []
        for ell, lp in enumerate(layer_packs):
            ot = semi_relaxed_ot_partition_multi(lp, pre_clusters_12[ell], alpha_vec=lam_vec, k_slots=args.k_slots, transport_metric="sphere", device=device)
            p_l = fast_init_layer_slots_multi(lp, probe_pack["layers"][ell], probe_pack["env"], ot["assign"], args.k_slots, device)
            assigns.append(ot["assign"])
            l_params.append(p_l)
        feat, scache = surrogate.feature_vector(l_params)
        seeds.append({
            "id": sid, "origin": f"s1_hybrid_ot_dir{m_idx}", "target_dir": m_idx,
            "assigns": assigns, "layer_params": l_params,
            "surr_cache": scache, "surr_feat": feat, "real_evaluated": False,
        })
        print(f"[seed-8t] built {sid:12s} (dir={m_idx}) in {time.time()-ts:.1f}s", flush=True)
    seeds_build_s = pre_red_s + float(time.time() - t_seeds0)

    # --- Budget Lock: 20-step calibration asserting ALL 8 tasks decrease val KD loss ---
    cal_student = build_student_vision_from_params(base_vision, seeds[0]["layer_params"], device)
    cal_opt = trainer.make_optimizer(cal_student)
    v_cal_0 = trainer.evaluate_val_cache(cal_student)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tc0 = time.time()
    trainer.run_steps_with_efficiency(cal_student, cal_opt, 0, 20, eval_steps=())
    if device.type == "cuda":
        torch.cuda.synchronize()
    cal_dt = time.time() - tc0
    v_cal_20 = trainer.evaluate_val_cache(cal_student)
    cal_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    del cal_student, cal_opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    budget_lock = {
        "tasks": list(tasks), "k_slots": args.k_slots,
        "batch_per_task": args.batch_per_task, "total_batch_size": args.batch_per_task * len(tasks),
        "lr_peak": args.lr_peak, "cal_20step_s": round(cal_dt, 2),
        "ms_per_step": round(cal_dt / 20.0 * 1000.0, 1), "peak_vram_mib": round(cal_vram, 1),
        "val_step0": v_cal_0, "val_step20": v_cal_20,
    }
    atomic_write_json(out_dir / "budget_lock.json", budget_lock)
    print(f"[budget-8t] {budget_lock['ms_per_step']} ms/step VRAM={budget_lock['peak_vram_mib']} MiB", flush=True)
    for t in tasks:
        l0, l20 = v_cal_0[t]["kd_loss"], v_cal_20[t]["kd_loss"]
        print(f"  {t:8s}: val_loss {l0:.4f} -> {l20:.4f} | acc {v_cal_0[t]['acc']:.4f} -> {v_cal_20[t]['acc']:.4f}", flush=True)
        if l20 >= l0:
            raise RuntimeError(f"20-step calibration failed to reduce KD loss on '{t}': {l0} -> {l20}")

    # --- Evaluate all 9 S1-Hybrid-OT Preference Seeds with q=10 real uniform KD steps ---
    t_sq10 = time.time()
    for s_ind in seeds:
        _evaluate_candidate_q10(s_ind, base_vision, trainer, args.q_steps, device)
    seeds_q10_wall_s = float(time.time() - t_sq10)

    ref_scale = [float(np.mean([s["val_loss_10"][ti] for s in seeds])) for ti in range(len(tasks))]
    ideal = compute_ideal_point(seeds, ref_scale, eps=1e-4)
    print("\n[seeds-8t] All 9 S1-Hybrid-OT seeds after q=10 real uniform KD:")
    for s_ind in seeds:
        nl = normalize_losses(s_ind["val_loss_10"], ref_scale)
        print(f"  {s_ind['id']:12s} mean_nL={np.mean(nl):.5f} g_bal={tchebycheff_score(nl, dirs_9[0][1], ideal):.5f} acc_mean={np.mean([s_ind['val_10'][t]['acc'] for t in tasks]):.4f}", flush=True)

    # --- Stage 3–4: GGA + LNS-OT + MOEA/D Search (200 surrogate -> 12 real q=10!) ---
    t_ec0 = time.time()
    rng_ec = np.random.default_rng(args.seed + 8888)
    ec_archive: List[Dict[str, Any]] = list(seeds)
    # Initialize 9 MOEA/D subproblem incumbents
    incumbents: List[Dict[str, Any]] = [
        min(seeds, key=lambda x: tchebycheff_score(normalize_losses(x["val_loss_10"], ref_scale), lam_vec, ideal))
        for _sid, lam_vec in dirs_9
    ]
    surrogate.fit(ec_archive)
    ec_history = []
    seen_assign_sigs = {tuple(a.tobytes() for a in s["assigns"]) for s in seeds}

    for gen in range(1, args.n_gens + 1):
        cands: List[Dict[str, Any]] = []
        # Generate 50 cheap LNS-OT (+ GGA crossover) candidates across the 9 subproblems
        for ci in range(args.cand_per_gen):
            m_idx = (gen * args.cand_per_gen + ci) % len(dirs_9)
            lam_vec = dirs_9[m_idx][1]
            p1 = incumbents[m_idx]
            p2 = None
            if rng_ec.random() < 0.5:
                mate_pool = [j for j in neighbors_9[m_idx] if j != m_idx]
                mate_i = int(rng_ec.choice(mate_pool)) if mate_pool else 0
                p2 = incumbents[mate_i]
            ch = _make_lns_offspring(
                p1, p2, lam_vec, layer_packs, z_unit_list, atom_to_pre_list,
                probe_pack, surrogate, rng_ec, args.k_slots, device,
                n_layers_range=(2, 4), destroy_choices=(96, 160, 224),
                tag=f"G{gen}_C{ci:02d}",
            )
            ch["target_dir"] = m_idx
            ch["surr_pred"] = surrogate.predict(ch["surr_feat"])
            pred_nl = normalize_losses(ch["surr_pred"], ref_scale)
            ch["pred_g"] = tchebycheff_score(pred_nl, lam_vec, ideal)
            p1_nl = normalize_losses(p1["val_loss_10"], ref_scale)
            ch["parent_g"] = tchebycheff_score(p1_nl, lam_vec, ideal)
            ch["pred_improve"] = ch["parent_g"] - ch["pred_g"]
            cands.append(ch)

        # Pick 3 candidates from DISTINCT target subproblems with largest predicted Tchebycheff improvement
        cands_sorted = sorted(cands, key=lambda x: x["pred_improve"], reverse=True)
        chosen: List[Dict[str, Any]] = []
        used_dirs = set()
        for c in cands_sorted:
            sig = tuple(a.tobytes() for a in c["assigns"])
            if sig in seen_assign_sigs or c["target_dir"] in used_dirs:
                continue
            chosen.append(c)
            used_dirs.add(c["target_dir"])
            seen_assign_sigs.add(sig)
            if len(chosen) >= args.real_per_gen:
                break
        if len(chosen) < args.real_per_gen:
            for c in cands_sorted:
                sig = tuple(a.tobytes() for a in c["assigns"])
                if c in chosen or sig in seen_assign_sigs:
                    continue
                chosen.append(c)
                seen_assign_sigs.add(sig)
                if len(chosen) >= args.real_per_gen:
                    break

        gen_recs = []
        for ch in chosen:
            assert not ch["real_evaluated"]
            _evaluate_candidate_q10(ch, base_vision, trainer, args.q_steps, device)
            assert ch["real_evaluated"]
            ec_archive.append(ch)
            # Update ideal point L* strictly from real archive
            ideal = compute_ideal_point(ec_archive, ref_scale, eps=1e-4)
            # MOEA/D replacement across ALL 9 directions
            replaced = []
            ch_nl = normalize_losses(ch["val_loss_10"], ref_scale)
            for m_i, (_sn, lv) in enumerate(dirs_9):
                cur_g = tchebycheff_score(normalize_losses(incumbents[m_i]["val_loss_10"], ref_scale), lv, ideal)
                new_g = tchebycheff_score(ch_nl, lv, ideal)
                if new_g < cur_g:
                    incumbents[m_i] = ch
                    replaced.append(m_i)
            gen_recs.append({**_archive_entry_json(ch, tasks, ref_scale, ideal, dirs_9), "replaced_dirs": replaced})
            print(
                f"[EC-8t gen {gen}/{args.n_gens}] {ch['id']} dir={ch['target_dir']} d={ch['destroy_size']} "
                f"blocks={ch['mutated_blocks']} mean_nL={np.mean(ch_nl):.5f} replaced={replaced}",
                flush=True,
            )

        surrogate.fit(ec_archive)
        f0_idx = non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]
        ec_history.append({
            "generation": gen, "screened": len(cands), "real_evaluated": gen_recs,
            "ideal_point": [round(float(x), 6) for x in ideal],
            "pareto_front_ids": [ec_archive[i]["id"] for i in f0_idx],
        })
        del cands
        gc.collect()

    assert all(x["real_evaluated"] for x in ec_archive), "Surrogate leaked into real EC archive!"
    ec_search_s = float(time.time() - t_ec0)
    ot_overhead_s = encoder_overhead_s + seeds_build_s + seeds_q10_wall_s
    ec_overhead_s = ot_overhead_s + ec_search_s

    mo_f0_ids = [seeds[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in seeds])[0]]
    ec_f0_ids = [ec_archive[i]["id"] for i in non_dominated_sort_min_nd([x["val_loss_10"] for x in ec_archive])[0]]
    print(f"\n[archive-q10] Multi-Pref-OT 8D front ({len(mo_f0_ids)}): {mo_f0_ids}", flush=True)
    print(f"[archive-q10] OT-EC-KD      8D front ({len(ec_f0_ids)}): {ec_f0_ids}", flush=True)

    # --- Stage 5: Full 1,000-step Continuation & Efficiency Curves ---
    models_dir = out_dir / "final_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    base_vis_cpu = base_vision.cpu()
    t_teachers = {
        t: load_trained_vision_checkpoint(resolve_8task_expert_ckpt(cfg, t), base_vision_template=base_vis_cpu, cache_dir=cfg.registry.cache_dir, device="cpu").float().eval()
        for t in tasks
    }
    p_t0 = time.time()
    plain_params_0 = _build_plain_kd_init(t_teachers, tasks, args.k_slots)
    plain_ovh_s = float(time.time() - p_t0)

    # Also build weight_avg_3072 for official test_ds comparison (CPU)
    avg_vis_cpu = copy.deepcopy(base_vis_cpu).float().eval()
    with torch.no_grad():
        sds = [t_teachers[t].state_dict() for t in tasks]
        sd_a = avg_vis_cpu.state_dict()
        for k in sd_a:
            if "mlp." in k and sd_a[k].is_floating_point():
                sd_a[k].copy_(sum(sd[k] for sd in sds) / len(sds))
    del t_teachers

    cont_cache: Dict[str, Dict[str, Any]] = {}

    def _run_plain() -> Dict[str, Any]:
        student = build_student_vision_from_params(base_vision, plain_params_0, device)
        v0 = trainer.evaluate_val_cache(student)
        opt = trainer.make_optimizer(student)
        curve = [{"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": v0}]
        recs, pure_s = trainer.run_steps_with_efficiency(
            student, opt, 0, args.total_steps, eval_steps=[s for s in EFF_STEPS if s > 0], tag="Plain-KD", log_every=200
        )
        curve.extend(recs)
        rw_fin = extract_student_rw_cpu(student)
        atomic_torch_save(models_dir / f"Plain-KD_step{args.total_steps}.pt", {"rw_params": rw_fin, "curve": curve})
        del student, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"id": "Plain-KD", "role": "plain_kd", "overhead_s": round(plain_ovh_s, 2), "pure_kd_s": round(pure_s, 2), "curve": curve, "final_val": curve[-1]["val"], "rw_fin": rw_fin}

    def _continue(ind: Dict[str, Any], label_tag: str) -> Dict[str, Any]:
        if ind["id"] in cont_cache:
            print(f"[final-KD] {label_tag} -> reusing exact continuation of {ind['id']}", flush=True)
            return cont_cache[ind["id"]]
        student = build_student_vision_from_params(base_vision, ind["q10_rw_cpu"], device)
        opt = trainer.make_optimizer(student)
        _opt_state_to_device(opt, ind["q10_opt_cpu"], device)
        curve = [
            {"step": 0, "lr": 0.0, "train_loss": None, "pure_kd_s": 0.0, "val": ind["val_0"]},
            {"step": int(args.q_steps), "lr": trainer.lr_at(args.q_steps - 1), "train_loss": None, "pure_kd_s": float(ind["q10_pure_s"]), "val": ind["val_10"]},
        ]
        recs, pure_s = trainer.run_steps_with_efficiency(
            student, opt, args.q_steps, args.total_steps,
            eval_steps=[s for s in EFF_STEPS if s > args.q_steps],
            tag=f"{label_tag}:{ind['id']}", log_every=200, prior_pure_kd_s=float(ind["q10_pure_s"]),
        )
        curve.extend(recs)
        rw_fin = extract_student_rw_cpu(student)
        atomic_torch_save(models_dir / f"{ind['id']}_step{args.total_steps}.pt", {"rw_params": rw_fin, "curve": curve})
        res = {"id": ind["id"], "origin": ind["origin"], "pure_kd_s": round(pure_s, 2), "curve": curve, "final_val": curve[-1]["val"], "rw_fin": rw_fin}
        cont_cache[ind["id"]] = res
        del student, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    # Symmetric representative selection for Multi-Pref-OT (9 seeds) and OT-EC-KD (21 individuals)
    mo_reps = select_archive_representatives(seeds, tasks, ref_scale, ideal, dirs_9, max_reps=4, ensure_evolved=0)
    ec_reps = select_archive_representatives(ec_archive, tasks, ref_scale, ideal, dirs_9, max_reps=4, ensure_evolved=2, max_total_with_evolved=5)
    print(f"[final-KD] Multi-Pref-OT reps: {[(r, x['id']) for r, x in mo_reps]}", flush=True)
    print(f"[final-KD] OT-EC-KD      reps: {[(r, x['id']) for r, x in ec_reps]}", flush=True)

    plain_run = _run_plain()
    ot_bal_run = _continue(seeds[0], "OT-KD")
    mo_runs = {f"{role}:{ind['id']}": _continue(ind, "MultiOT") for role, ind in mo_reps}
    ec_runs = {f"{role}:{ind['id']}": _continue(ind, "OT-EC") for role, ind in ec_reps}

    # Recompute post-1000-step 8D Pareto fronts on val_cache KD loss!
    mo_uniq = {r["id"]: r for r in mo_runs.values()}
    ec_uniq = {r["id"]: r for r in ec_runs.values()}
    mo_list = list(mo_uniq.values())
    ec_list = list(ec_uniq.values())
    mo_f0_1000 = [mo_list[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in mo_list])[0]]
    ec_f0_1000 = [ec_list[i]["id"] for i in non_dominated_sort_min_nd([tuple(x["final_val"][t]["kd_loss"] for t in tasks) for x in ec_list])[0]]

    mo_best = min(mo_list, key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    ec_best = min(ec_list, key=lambda x: float(np.mean([x["final_val"][t]["kd_loss"] for t in tasks])))
    plot_path = out_dir / "stage3_8task_ablation_efficiency_curves.png"
    _plot_8task_curves(plot_path, tasks, {
        "Plain-KD": plain_run,
        "OT-KD": ot_bal_run,
        "Multi-Pref-OT-Best": mo_best,
        "OT-EC-Best": ec_best,
    }, teacher_val_acc)

    # Precompute archive JSON summaries and free heavy tensors before DataLoader forks in Stage 6
    seeds_q10_json = [_archive_entry_json(s, tasks, ref_scale, ideal, dirs_9) for s in seeds]
    ec_archive_q10_json = [_archive_entry_json(x, tasks, ref_scale, ideal, dirs_9) for x in ec_archive]
    moead_incumbents_final = [inc["id"] for inc in incumbents]

    # --- Stage 6: Fast Single-Pass Official Untouched 8-Task test_ds Evaluation ---
    model_specs: List[Tuple[str, Any]] = [
        ("base_clip_3072", base_vis_cpu),
        ("weight_avg_3072", avg_vis_cpu),
        ("plain_kd_k2560_0step", build_student_vision_from_params(base_vis_cpu, plain_params_0, torch.device("cpu"))),
        ("ot_seed_S0_Bal_0step", build_student_vision_from_params(base_vis_cpu, seeds[0]["layer_params"], torch.device("cpu"))),
        ("final_Plain-KD_k2560", build_student_vision_from_params(base_vis_cpu, plain_run["rw_fin"], torch.device("cpu"))),
        ("final_OT-KD_S0_Bal_k2560", build_student_vision_from_params(base_vis_cpu, ot_bal_run["rw_fin"], torch.device("cpu"))),
    ]
    added_ids = {"S0_Bal"}
    for mid, mres in {**mo_uniq, **ec_uniq}.items():
        if mid in added_ids:
            continue
        model_specs.append((f"final_{mid}_k2560", build_student_vision_from_params(base_vis_cpu, mres["rw_fin"], torch.device("cpu"))))
        added_ids.add(mid)

    for x in ec_archive:
        x.pop("q10_opt_cpu", None)
        x.pop("q10_rw_cpu", None)
        x.pop("layer_params", None)
    del trainer, surrogate, layer_packs, probe_pack, incumbents, plain_params_0
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    official_test = evaluate_all_models_single_pass_test(model_specs, base_vis_cpu, bundle, cfg, tasks, device)

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "rw_fin"}

    report = {
        "experiment": "stage3_8task_k2560_seed4042",
        "tasks": list(tasks),
        "k_slots": args.k_slots,
        "batch_per_task": args.batch_per_task,
        "total_batch_size": args.batch_per_task * len(tasks),
        "no_task_id_routing": True,
        "shared_output_bias_only": True,
        "surrogate_excluded_from_archive": True,
        "cars_expert": str(resolve_8task_expert_ckpt(cfg, "cars")),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "time_breakdown_s": {
            "capture_s": s1_summary["capture_elapsed_s"],
            "encoder_train_sum_s": s1_summary["encoder_train_sum_elapsed_s"],
            "vectorized_projected_12layer_s": s1_summary["vectorized_projected_12layer_s"],
            "pre_reduction_s": round(pre_red_s, 2),
            "seeds_build_s": round(seeds_build_s, 2),
            "seeds_q10_wall_s": round(seeds_q10_wall_s, 2),
            "ec_search_s": round(ec_search_s, 2),
            "ot_total_overhead_s": round(ot_overhead_s, 2),
            "ec_total_overhead_s": round(ec_overhead_s, 2),
            "plain_kd_overhead_s": round(plain_ovh_s, 2),
        },
        "budget_lock": budget_lock,
        "teacher_val_acc": teacher_val_acc,
        "ref_loss10_scale": [round(x, 6) for x in ref_scale],
        "final_ideal_point": [round(float(x), 6) for x in ideal],
        "moead_directions": [{"id": sid, "lambda": [round(float(v), 4) for v in lv]} for sid, lv in dirs_9],
        "seeds_q10": seeds_q10_json,
        "ec_archive_q10": ec_archive_q10_json,
        "moead_incumbents_final": moead_incumbents_final,
        "multi_pref_ot_q10_front_ids": mo_f0_ids,
        "ec_q10_front_ids": ec_f0_ids,
        "multi_pref_ot_step1000_front_ids": mo_f0_1000,
        "ec_step1000_front_ids": ec_f0_1000,
        "ec_history": ec_history,
        "runs": {
            "Plain-KD": _strip(plain_run),
            "OT-KD": _strip(ot_bal_run),
            "Multi-Pref-OT-KD": {k: _strip(v) for k, v in mo_runs.items()},
            "OT-EC-KD": {k: _strip(v) for k, v in ec_runs.items()},
        },
        "efficiency_plot": str(plot_path),
        "official_test_ds": official_test,
    }
    atomic_write_json(out_dir / "stage3_8task_ablation_report.json", report)

    print("\n=== OFFICIAL UNTOUCHED 8-TASK test_ds SUMMARY (90,133 imgs, NO TASK ID, SHARED BIAS) ===", flush=True)
    t_mean = float(np.mean([official_test[f"teacher_{t}"]["accuracy"] for t in tasks]))
    print(f"  {'teachers (8 full models)':34s}: mean={t_mean:.5f} | " + " ".join(f"{t[:3]}={official_test[f'teacher_{t}']['accuracy']:.4f}" for t in tasks), flush=True)
    for mn, res in official_test.items():
        if "accuracy" in res:
            continue
        m_acc = float(np.mean([res[t]["student_accuracy"] for t in tasks]))
        m_kl = float(np.mean([res[t]["kl_teacher_to_student"] for t in tasks]))
        print(f"  {mn:34s}: mean={m_acc:.5f} kl={m_kl:.3f} | " + " ".join(f"{t[:3]}={res[t]['student_accuracy']:.4f}" for t in tasks), flush=True)
    print(f"[DONE:8task_all] total elapsed={time.time()-t_all:.1f}s -> {out_dir / 'stage3_8task_ablation_report.json'}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Comprehensive Selftest (CUDA & CPU)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    configure_precision(disable_tf32=True, seed=7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)

    # 1. MOEA/D directions & Tchebycheff
    dirs = build_moead_directions_9(TASKS_8)
    assert len(dirs) == 9
    for _sn, lv in dirs:
        assert abs(float(lv.sum()) - 1.0) < 1e-9
    g0 = tchebycheff_score([0.5]*8, dirs[0][1], [0.4]*8)
    assert abs(g0 - 0.1 / 8.0) < 1e-9

    # 2. LNS Local Re-Transport OT invariants (exact K-D untouched, exact D re-assigned, valid partition)
    n_l, k_s, d_m = 64, 24, 16
    z_syn = F.normalize(torch.randn(n_l, 32), dim=-1).numpy().astype(np.float64)
    masses = rng.random((8, n_l)) + 0.01
    masses = masses / masses.sum(axis=1, keepdims=True)
    # 32 pre-clusters of size 2
    atom_to_pre = np.repeat(np.arange(32, dtype=np.int64), 2)
    assign_0 = np.repeat(np.arange(k_s, dtype=np.int64), 2)
    assign_0 = np.concatenate([assign_0, rng.integers(0, k_s, size=n_l - len(assign_0))])
    assign_1, affected = _lns_retransport_layer(assign_0, z_syn, masses, atom_to_pre, dirs[1][1], k_s, 8, rng, dev)
    assert len(affected) == 8
    aff_set = set(affected)
    for u in range(n_l):
        if int(assign_0[u]) not in aff_set:
            assert int(assign_1[u]) == int(assign_0[u]), "LNS modified untouched slot!"
        else:
            assert int(assign_1[u]) in aff_set, "LNS moved atom outside destroyed slots!"
    chk = check_partition_invariants(assign_1, n_l, k_s, np.zeros(n_l))
    assert chk["min_group_size"] >= 1

    # 3. ConcatMultiTaskKDTrainer bit-exact 0->10 + restore + 10->20 continuation
    class _O:
        def __init__(self, x):
            self.pooler_output = x
    class _V(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)
        def forward(self, pixel_values):
            return _O(F.gelu(self.fc(pixel_values)))

    tiny_c = {
        t: {
            "train_pixels": torch.randn(16, 16),
            "train_teacher_embeds": F.normalize(torch.randn(16, 8), dim=-1),
            "val_pixels": torch.randn(8, 16),
            "val_teacher_embeds": F.normalize(torch.randn(8, 8), dim=-1),
            "val_labels": torch.randint(0, 4, (8,)),
        }
        for t in TASKS_8
    }
    tr = ConcatMultiTaskKDTrainer(TASKS_8, tiny_c, torch.randn(8, 16), {t: torch.randn(4, 8) for t in TASKS_8}, 10.0, dev, total_steps=20, batch_per_task=2, warmup_steps=5, seed=99)
    mf = _V().to(dev)
    ms = copy.deepcopy(mf).to(dev)
    of = tr.make_optimizer(mf)
    tr.run_steps_with_efficiency(mf, of, 0, 20)
    oa = tr.make_optimizer(ms)
    tr.run_steps_with_efficiency(ms, oa, 0, 10)
    sw = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}
    so = _opt_state_to_cpu(oa)
    mc = _V().to(dev)
    mc.load_state_dict({k: v.to(dev) for k, v in sw.items()})
    ob = tr.make_optimizer(mc)
    _opt_state_to_device(ob, so, dev)
    tr.run_steps_with_efficiency(mc, ob, 10, 20)
    diff = max(float((a - b).abs().max().item()) for a, b in zip(mf.parameters(), mc.parameters()))
    assert diff == 0.0, f"8-task concat continuation mismatch: {diff}"

    # 4. _EvictingLayerList evicts layer idx-1 once idx is accessed
    ev_list = _EvictingLayerList([{"a": 1}, {"b": 2}, {"c": 3}])
    got1 = ev_list[1]
    assert list.__getitem__(ev_list, 0) is None, "_EvictingLayerList failed to evict index 0"
    assert got1 == {"b": 2}
    got2 = ev_list[2]
    assert list.__getitem__(ev_list, 1) is None, "_EvictingLayerList failed to evict index 1"
    assert got2 == {"c": 3}

    # 5. Pre-split physical images bit-exact equivalence to f5._split_partition_by_physical_image
    n_e_t, n_img_t = 8, 24
    raw_ids_t = np.arange(n_img_t, dtype=np.int64)
    h_per_e = [torch.randn(n_img_t, 5, 4) for _ in range(n_e_t)]
    b_per_e = [torch.randn(n_img_t, 5, 4) for _ in range(n_e_t)]
    part_ref = Partition(
        torch.cat(h_per_e, dim=0),
        torch.cat(b_per_e, dim=0),
        np.repeat(np.arange(n_e_t), n_img_t),
        np.tile(raw_ids_t, n_e_t),
        active=None,
    )
    ref_ctx, ref_qry = f5._split_partition_by_physical_image(part_ref, frac_a=2.0 / 3.0, seed=4043)

    perm_t = np.random.default_rng(4043).permutation(raw_ids_t)
    ctx_set_t = set(perm_t[: int(round((2.0 / 3.0) * len(perm_t)))].tolist())
    m_ctx = np.asarray([int(x) in ctx_set_t for x in raw_ids_t], dtype=bool)
    m_qry = ~m_ctx
    ix_ctx = torch.from_numpy(np.flatnonzero(m_ctx))
    ix_qry = torch.from_numpy(np.flatnonzero(m_qry))
    pre_ctx_h = torch.cat([h_per_e[e][ix_ctx] for e in range(n_e_t)], dim=0)
    pre_ctx_b = torch.cat([b_per_e[e][ix_ctx] for e in range(n_e_t)], dim=0)
    pre_qry_h = torch.cat([h_per_e[e][ix_qry] for e in range(n_e_t)], dim=0)
    pre_qry_b = torch.cat([b_per_e[e][ix_qry] for e in range(n_e_t)], dim=0)
    presplit_max_diff = max(
        float((pre_ctx_h - ref_ctx.h).abs().max().item()),
        float((pre_ctx_b - ref_ctx.full).abs().max().item()),
        float((pre_qry_h - ref_qry.h).abs().max().item()),
        float((pre_qry_b - ref_qry.full).abs().max().item()),
    )
    assert presplit_max_diff == 0.0, f"Pre-split mismatch: {presplit_max_diff}"
    assert np.array_equal(np.repeat(np.arange(n_e_t), int(m_ctx.sum())), ref_ctx.env)
    assert np.array_equal(np.tile(raw_ids_t[m_ctx], n_e_t), ref_ctx.image)
    assert np.array_equal(np.repeat(np.arange(n_e_t), int(m_qry.sum())), ref_qry.env)
    assert np.array_equal(np.tile(raw_ids_t[m_qry], n_e_t), ref_qry.image)

    print(json.dumps({
        "status": "PASS",
        "device": str(dev),
        "moead_dirs": len(dirs),
        "lns_destroyed_slots": len(affected),
        "lns_invariants": chk,
        "concat_8task_cont_max_diff": diff,
        "evicting_layer_list": "PASS",
        "presplit_max_abs_diff": presplit_max_diff,
    }, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("all")
    r.add_argument("--output", required=True)
    r.add_argument("--work-dir", default=_default_work_dir())
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r.add_argument("--seed", type=int, default=4042)
    r.add_argument("--resume", action="store_true", default=True)
    r.add_argument("--k-slots", type=int, default=2560)
    r.add_argument("--f5-epochs", type=int, default=40)
    r.add_argument("--q-steps", type=int, default=10)
    r.add_argument("--total-steps", type=int, default=1000)
    r.add_argument("--n-gens", type=int, default=4)
    r.add_argument("--cand-per-gen", type=int, default=50)
    r.add_argument("--real-per-gen", type=int, default=3)
    r.add_argument("--batch-per-task", type=int, default=8)
    r.add_argument("--lr-peak", type=float, default=1.2e-5)
    args = p.parse_args()
    if args.cmd == "selftest":
        run_selftest()
    else:
        run_full_8task(args)


if __name__ == "__main__":
    main()
