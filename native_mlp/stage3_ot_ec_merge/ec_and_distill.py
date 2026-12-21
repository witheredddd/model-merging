"""Stages 3-6: Unified short-horizon (q=10) learnability + surrogate-assisted
sphere-KNN EC + seamless 10->1000-step continuation + untouched official test_ds eval.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..common.evaluation import evaluate_classifier_accuracy, evaluate_teacher_fidelity
from ..common.model_io import UnifiedCLIPClassifier, load_hf_task_splits, load_trained_vision_checkpoint
from ..common.native_ops import atomic_torch_save, atomic_write_json
from .ot_and_fast_init import (
    LayerwisePostLNSurrogate,
    build_student_vision_from_params,
    check_partition_invariants,
    extract_student_rw_cpu,
    fast_init_layer_slots,
    homologous_pre_reduction,
    semi_relaxed_ot_partition,
)


def dominates_min(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])


def non_dominated_sort_min(objs: list[tuple[float, float]]) -> list[list[int]]:
    n = len(objs)
    s_list: list[list[int]] = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates_min(objs[p], objs[q]):
                s_list[p].append(q)
            elif dominates_min(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in s_list[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
        else:
            break
    return fronts


def crowding_distances_min(objs: list[tuple[float, float]], front: list[int]) -> dict[int, float]:
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    for m in range(2):
        s = sorted(front, key=lambda idx: objs[idx][m])
        dist[s[0]] = float("inf")
        dist[s[-1]] = float("inf")
        rng = objs[s[-1]][m] - objs[s[0]][m]
        if rng < 1e-12:
            continue
        for k in range(1, len(s) - 1):
            dist[s[k]] += (objs[s[k + 1]][m] - objs[s[k - 1]][m]) / rng
    return dist


def nsga2_select_min(pop: list[dict[str, Any]], n_keep: int) -> list[dict[str, Any]]:
    objs = [ind["val_loss_10"] for ind in pop]
    fronts = non_dominated_sort_min(objs)
    selected: list[dict[str, Any]] = []
    for r_idx, f in enumerate(fronts):
        if len(selected) + len(f) <= n_keep:
            for idx in f:
                selected.append(pop[idx])
        else:
            cd = crowding_distances_min(objs, f)
            for idx in sorted(f, key=lambda x: cd[x], reverse=True)[: n_keep - len(selected)]:
                selected.append(pop[idx])
            break
    return selected


def select_up_to_3_representatives(real_archive: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Pick up to 3 diverse non-dominated representatives: best-Cars, balanced knee, best-MNIST."""
    objs = [ind["val_loss_10"] for ind in real_archive]
    f0 = non_dominated_sort_min(objs)[0]
    front = [real_archive[i] for i in f0]
    seen_keys: set[tuple[float, float]] = set()
    unique_front: list[dict[str, Any]] = []
    for ind in front:
        key = (round(float(ind["val_loss_10"][0]), 9), round(float(ind["val_loss_10"][1]), 9))
        if key not in seen_keys:
            seen_keys.add(key)
            unique_front.append(ind)
    unique_front.sort(key=lambda x: (float(x["val_loss_10"][0]), float(x["val_loss_10"][1])))
    if len(unique_front) == 1:
        return [("pareto_single", unique_front[0])]
    if len(unique_front) == 2:
        return [("best_cars", unique_front[0]), ("best_mnist", unique_front[1])]
    c_best = unique_front[0]
    m_best = unique_front[-1]
    # Normalized knee on [0, 1]^2
    c_lo, c_hi = c_best["val_loss_10"][0], m_best["val_loss_10"][0]
    m_lo, m_hi = m_best["val_loss_10"][1], c_best["val_loss_10"][1]
    cands = unique_front[1:-1]
    def _knee_score(x):
        cn = (x["val_loss_10"][0] - c_lo) / max(c_hi - c_lo, 1e-12)
        mn = (x["val_loss_10"][1] - m_lo) / max(m_hi - m_lo, 1e-12)
        return max(cn, mn) + 0.1 * (cn + mn)
    knee = min(cands, key=_knee_score)
    return [("best_cars", c_best), ("balanced_knee", knee), ("best_mnist", m_best)]


class DeterministicKDTrainer:
    """Shared deterministic batch stream & LR schedule so step 0..10 + restore + 10..1000
    is bit-identical to uninterrupted 0..1000 training!
    """
    def __init__(
        self,
        caches: dict[str, dict[str, Any]],
        proj_w: torch.Tensor,
        heads: dict[str, torch.Tensor],
        logit_scale: float,
        device: torch.device,
        *,
        total_steps: int = 1000,
        batch_per_task: int = 32,
        lr_peak: float = 1.2e-5,
        lr_start: float = 3.0e-6,
        lr_min: float = 2.0e-6,
        warmup_steps: int = 10,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        seed: int = 4042,
    ) -> None:
        self.device = device
        self.proj_w = proj_w.detach().float().to(device)
        self.heads = {t: F.normalize(heads[t].detach().float().to(device), p=2, dim=-1) for t in ("cars", "mnist")}
        self.logit_scale = float(logit_scale)
        self.total_steps = int(total_steps)
        self.batch_per_task = int(batch_per_task)
        self.lr_peak = float(lr_peak)
        self.lr_start = float(lr_start)
        self.lr_min = float(lr_min)
        self.warmup_steps = int(warmup_steps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)

        # Keep train & val caches on GPU/CPU (1024+512 x 2 = 3072 images ~ 1.8 GB total in FP32)
        self.tr_px = {t: caches[t]["train_pixels"].float().to(device) for t in ("cars", "mnist")}
        self.tr_emb = {t: caches[t]["train_teacher_embeds"].float().to(device) for t in ("cars", "mnist")}
        self.va_px = {t: caches[t]["val_pixels"].float().to(device) for t in ("cars", "mnist")}
        self.va_emb = {t: caches[t]["val_teacher_embeds"].float().to(device) for t in ("cars", "mnist")}
        self.va_lbl = {t: caches[t]["val_labels"].long().to(device) for t in ("cars", "mnist")}

        rng = np.random.default_rng(seed + 9001)
        self.batches: dict[str, np.ndarray] = {}
        for t in ("cars", "mnist"):
            n_t = self.tr_px[t].shape[0]
            self.batches[t] = np.stack([rng.choice(n_t, self.batch_per_task, replace=False) for _ in range(self.total_steps)], axis=0)

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            frac = float(step) / float(max(self.warmup_steps, 1))
            return self.lr_start + frac * (self.lr_peak - self.lr_start)
        prog = float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        return self.lr_min + 0.5 * (self.lr_peak - self.lr_min) * (1.0 + math.cos(math.pi * prog))

    def make_optimizer(self, student) -> torch.optim.AdamW:
        params = [p for p in student.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=self.lr_start, weight_decay=self.weight_decay)

    def _embed(self, student, px: torch.Tensor) -> torch.Tensor:
        out = student(pixel_values=px).pooler_output
        return F.normalize(F.linear(out, self.proj_w), p=2, dim=-1)

    def run_steps(
        self,
        student,
        opt: torch.optim.AdamW,
        start_step: int,
        end_step: int,
        *,
        log_every: int = 0,
        tag: str = "",
        eval_every: int = 0,
    ) -> list[dict[str, Any]]:
        student.train()
        params = [p for p in student.parameters() if p.requires_grad]
        curve: list[dict[str, Any]] = []
        t0 = time.time()
        for step in range(start_step, end_step):
            cur_lr = self.lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            ix_c = torch.as_tensor(self.batches["cars"][step], dtype=torch.long, device=self.device)
            ix_m = torch.as_tensor(self.batches["mnist"][step], dtype=torch.long, device=self.device)
            opt.zero_grad(set_to_none=True)
            vc = self._embed(student, self.tr_px["cars"].index_select(0, ix_c))
            lc = (vc - self.tr_emb["cars"].index_select(0, ix_c)).pow(2).sum(dim=-1).mean()
            vm = self._embed(student, self.tr_px["mnist"].index_select(0, ix_m))
            lm = (vm - self.tr_emb["mnist"].index_select(0, ix_m)).pow(2).sum(dim=-1).mean()
            loss = 0.5 * (lc + lm)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite KD loss at step {step} ({tag})")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
            opt.step()
            if (log_every > 0 and ((step + 1) % log_every == 0 or step + 1 == end_step)) or (eval_every > 0 and (step + 1) % eval_every == 0):
                rec = {
                    "step": int(step + 1),
                    "lr": round(cur_lr, 8),
                    "train_loss": round(float(loss.detach().item()), 6),
                    "train_lc": round(float(lc.detach().item()), 6),
                    "train_lm": round(float(lm.detach().item()), 6),
                    "elapsed_s": round(time.time() - t0, 2),
                }
                if eval_every > 0 and ((step + 1) % eval_every == 0 or step + 1 == end_step):
                    rec["val"] = self.evaluate_val_cache(student)
                    student.train()
                curve.append(rec)
                if log_every > 0:
                    vs = f" val_L=({rec['val']['cars']['kd_loss']:.4f},{rec['val']['mnist']['kd_loss']:.4f}) acc=({rec['val']['cars']['acc']:.4f},{rec['val']['mnist']['acc']:.4f})" if "val" in rec else ""
                    print(f"  [KD:{tag}] step {step+1:4d}/{end_step} lr={cur_lr:.2e} tr={rec['train_loss']:.4f}{vs} ({rec['elapsed_s']:.1f}s)", flush=True)
        return curve

    @torch.no_grad()
    def evaluate_val_cache(self, student, batch_size: int = 64) -> dict[str, Any]:
        student.eval()
        out = {}
        for t in ("cars", "mnist"):
            px_all = self.va_px[t]
            em_all = self.va_emb[t]
            lb_all = self.va_lbl[t]
            hw = self.heads[t]
            loss_sum = 0.0
            corr = 0
            n = int(px_all.shape[0])
            for i0 in range(0, n, batch_size):
                i1 = min(i0 + batch_size, n)
                v = self._embed(student, px_all[i0:i1])
                loss_sum += float((v - em_all[i0:i1]).pow(2).sum(dim=-1).sum().item())
                logits = self.logit_scale * (v @ hw.T)
                corr += int((logits.argmax(dim=-1) == lb_all[i0:i1]).sum().item())
            out[t] = {
                "kd_loss": round(loss_sum / n, 6),
                "acc": round(corr / n, 5),
            }
        return out


def _opt_state_to_cpu(opt: torch.optim.AdamW) -> dict:
    st = copy.deepcopy(opt.state_dict())
    for k, v in st["state"].items():
        st["state"][k] = {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv)) for sk, sv in v.items()}
    return st


def _opt_state_to_device(opt: torch.optim.AdamW, saved_cpu: dict, device: torch.device) -> None:
    st = copy.deepcopy(saved_cpu)
    for k, v in st["state"].items():
        st["state"][k] = {sk: (sv.to(device) if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
    opt.load_state_dict(st)


def build_sphere_knn_table(layer_packs: list[dict[str, Any]], k_nn: int = 24) -> list[np.ndarray]:
    """Precompute top-K spherical nearest neighbors per teacher atom on all 12 layers."""
    knns = []
    for lp in layer_packs:
        z = lp["z"].float().numpy()
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        zn = np.where(norms > 1e-6, z / np.maximum(norms, 1e-6), 0.0)
        sim = zn @ zn.T
        np.fill_diagonal(sim, -2.0)
        k_use = min(k_nn, len(z) - 1)
        idx = np.argpartition(-sim, k_use - 1, axis=1)[:, :k_use]
        # Sort each row descending
        row_s = np.take_along_axis(sim, idx, axis=1)
        ord_r = np.argsort(-row_s, axis=1)
        knns.append(np.take_along_axis(idx, ord_r, axis=1).astype(np.int64))
    return knns


def mutate_individual_sphere_knn(
    parent: dict[str, Any],
    layer_packs: list[dict[str, Any]],
    probe_pack: dict[str, Any],
    knn_tables: list[np.ndarray],
    surrogate: LayerwisePostLNSurrogate,
    rng: np.random.Generator,
    k_slots: int,
    device: torch.device,
    *,
    n_blocks: int | None = None,
    n_edits_per_block: int = 32,
) -> dict[str, Any]:
    """Mutate 1-2 blocks using spherical KNN neighborhood, recomputing ONLY affected student slots."""
    assigns = [a.copy() for a in parent["assigns"]]
    l_params = [{k: v.clone() for k, v in lp.items()} for lp in parent["layer_params"]]
    surr_cache = list(parent["surr_cache"])

    nb = int(n_blocks if n_blocks is not None else rng.choice([1, 2]))
    chosen_blocks = rng.choice(len(layer_packs), nb, replace=False).tolist()
    for ell in chosen_blocks:
        lp = layer_packs[ell]
        a = assigns[ell]
        knn = knn_tables[ell]
        n_l = len(a)
        counts = np.bincount(a, minlength=k_slots)
        affected_slots: set[int] = set()

        # Reassign teachers from larger groups (>1) to a spherical KNN neighbor's slot
        for _ in range(n_edits_per_block):
            multi = np.flatnonzero(counts[a] >= 2)
            if len(multi) == 0:
                break
            u = int(rng.choice(multi))
            old_s = int(a[u])
            if counts[old_s] < 2:
                continue
            nbs = knn[u]
            cand_slots = [int(a[v]) for v in nbs if int(a[v]) != old_s]
            if not cand_slots:
                continue
            new_s = int(cand_slots[int(rng.integers(0, min(8, len(cand_slots))))])
            a[u] = new_s
            counts[old_s] -= 1
            counts[new_s] += 1
            affected_slots.add(old_s)
            affected_slots.add(new_s)

        if affected_slots:
            check_partition_invariants(a, n_l, k_slots, lp["m_cars"])
            l_params[ell] = fast_init_layer_slots(
                lp, probe_pack["layers"][ell], probe_pack["env"], a, k_slots, device,
                slot_subset=sorted(affected_slots), prev_params=l_params[ell],
            )
            surr_cache[ell] = surrogate.layer_error(ell, l_params[ell])

    feat = np.asarray([x for pair in surr_cache for x in pair], dtype=np.float64)
    return {
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": surr_cache,
        "surr_feat": feat,
        "mutated_blocks": chosen_blocks,
        "real_evaluated": False,
    }


def crossover_blocks(
    p1: dict[str, Any],
    p2: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Uniform block-level crossover exchanging complete layer assignments & cached parameters."""
    n_l = len(p1["assigns"])
    take_p2 = rng.random(n_l) < 0.5
    if not take_p2.any():
        take_p2[int(rng.integers(0, n_l))] = True
    if take_p2.all():
        take_p2[int(rng.integers(0, n_l))] = False
    assigns = [(p2 if take_p2[ell] else p1)["assigns"][ell].copy() for ell in range(n_l)]
    l_params = [{k: v.clone() for k, v in (p2 if take_p2[ell] else p1)["layer_params"][ell].items()} for ell in range(n_l)]
    surr_cache = [(p2 if take_p2[ell] else p1)["surr_cache"][ell] for ell in range(n_l)]
    feat = np.asarray([x for pair in surr_cache for x in pair], dtype=np.float64)
    return {
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": surr_cache,
        "surr_feat": feat,
        "real_evaluated": False,
    }


def _evaluate_candidate_q10(
    ind: dict[str, Any],
    base_vision,
    trainer: DeterministicKDTrainer,
    q_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    student = build_student_vision_from_params(base_vision, ind["layer_params"], device)
    v0 = trainer.evaluate_val_cache(student)
    opt = trainer.make_optimizer(student)
    t0 = time.time()
    curve = trainer.run_steps(student, opt, 0, q_steps)
    v10 = trainer.evaluate_val_cache(student)
    dt = time.time() - t0
    rw_cpu = extract_student_rw_cpu(student)
    opt_cpu = _opt_state_to_cpu(opt)
    del student, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ind["real_evaluated"] = True
    ind["step_completed"] = int(q_steps)
    ind["val_0"] = v0
    ind["val_10"] = v10
    ind["val_loss_10"] = (float(v10["cars"]["kd_loss"]), float(v10["mnist"]["kd_loss"]))
    ind["learnability_gain"] = (
        round(float(v0["cars"]["kd_loss"] - v10["cars"]["kd_loss"]), 6),
        round(float(v0["mnist"]["kd_loss"] - v10["mnist"]["kd_loss"]), 6),
    )
    ind["q10_elapsed_s"] = round(dt, 2)
    ind["q10_rw_cpu"] = rw_cpu
    ind["q10_opt_cpu"] = opt_cpu
    ind["q10_curve"] = curve
    return ind


def _build_seed_individual(
    seed_id: str,
    layer_packs: list[dict[str, Any]],
    probe_pack: dict[str, Any],
    surrogate: LayerwisePostLNSurrogate,
    pre_mode: str,
    alpha: float,
    k_slots: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    assigns = []
    l_params = []
    ot_infos = []
    for lp in layer_packs:
        pre = homologous_pre_reduction(lp, mode=pre_mode, target_m=3072)
        ot = semi_relaxed_ot_partition(lp, pre, alpha=alpha, k_slots=k_slots, transport_metric="sphere")
        params_l = fast_init_layer_slots(lp, probe_pack["layers"][lp["layer_idx"]], probe_pack["env"], ot["assign"], k_slots, device)
        assigns.append(ot["assign"])
        l_params.append(params_l)
        ot_infos.append(ot["info"])
    feat, scache = surrogate.feature_vector(l_params)
    print(f"[seed] built {seed_id} (pre={pre_mode}, alpha={alpha:.2f}, K={k_slots}) in {time.time()-t0:.1f}s", flush=True)
    return {
        "id": seed_id,
        "origin": f"seed_{pre_mode}_a{alpha:.2f}",
        "assigns": assigns,
        "layer_params": l_params,
        "surr_cache": scache,
        "surr_feat": feat,
        "ot_infos": ot_infos,
        "real_evaluated": False,
    }


def _evaluate_official_test(
    student_vision,
    bundle,
    test_datasets: dict[str, Any],
    device: torch.device,
    teachers: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a routing-free student vision model on untouched official test_ds (8,041 Cars + 10,000 MNIST)."""
    out = {}
    for task in ("cars", "mnist"):
        s_clf = UnifiedCLIPClassifier(student_vision, bundle.visual_projection_weight, bundle.heads[task], bundle.logit_scale).to(device).eval()
        fid = evaluate_teacher_fidelity(s_clf, teachers[task], test_datasets[task], batch_size=64, num_workers=4, device=device)
        out[task] = fid
    return out


def run_ec_and_final_distill(
    cfg,
    bundle,
    dictionary,
    caches: dict[str, dict[str, Any]],
    layer_packs: list[dict[str, Any]],
    probe_pack: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    k_slots: int = 2560,
    q_steps: int = 10,
    total_steps: int = 1000,
    n_gens: int = 4,
    cand_per_gen: int = 16,
    real_per_gen: int = 2,
    pop_size: int = 8,
    max_final_reps: int = 3,
    batch_per_task: int = 32,
    lr_peak: float = 1.2e-5,
    seed: int = 4042,
    resume: bool = True,
) -> dict[str, Any]:
    t_all = time.time()
    base_vision = bundle.base_vision.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    trainer = DeterministicKDTrainer(
        caches, bundle.visual_projection_weight, bundle.heads, bundle.logit_scale, device,
        total_steps=total_steps, batch_per_task=batch_per_task, lr_peak=lr_peak,
        lr_start=0.25 * lr_peak, lr_min=lr_peak / 6.0, warmup_steps=q_steps, seed=seed,
    )
    surrogate = LayerwisePostLNSurrogate(layer_packs, probe_pack, device)
    knn_tables = build_sphere_knn_table(layer_packs, k_nn=24)

    # 1. Build 4 complementary OT seeds (ZERO test_ds access!)
    seed_specs = [
        ("S0_Sphere_Bal", "sphere", 0.50),
        ("S1_Hybrid_Bal", "param_ref", 0.50),
        ("S2_Cars_Prio", "sphere", 0.80),
        ("S3_MNIST_Prio", "sphere", 0.20),
    ]
    seeds = [
        _build_seed_individual(sid, layer_packs, probe_pack, surrogate, pm, al, k_slots, device)
        for sid, pm, al in seed_specs
    ]

    # 2. Measure 20-step rate calibration on a throwaway copy of S0 & verify loss drops!
    cal_student = build_student_vision_from_params(base_vision, seeds[0]["layer_params"], device)
    cal_opt = trainer.make_optimizer(cal_student)
    v_cal_0 = trainer.evaluate_val_cache(cal_student)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tc0 = time.time()
    trainer.run_steps(cal_student, cal_opt, 0, 20)
    if device.type == "cuda":
        torch.cuda.synchronize()
    cal_dt = time.time() - tc0
    v_cal_20 = trainer.evaluate_val_cache(cal_student)
    cal_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
    del cal_student, cal_opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    budget_lock = {
        "k_slots": k_slots,
        "batch_per_task": batch_per_task,
        "lr_peak": lr_peak,
        "cal_20step_s": round(cal_dt, 2),
        "ms_per_step": round(cal_dt / 20.0 * 1000.0, 1),
        "peak_vram_mib": round(cal_vram, 1),
        "val_step0": v_cal_0,
        "val_step20": v_cal_20,
        "ec_total_grad_steps": int((len(seeds) + n_gens * real_per_gen) * q_steps),
        "est_ec_grad_s": round((len(seeds) + n_gens * real_per_gen) * q_steps * cal_dt / 20.0, 1),
        "est_final_per_rep_s": round((total_steps - q_steps) * cal_dt / 20.0, 1),
    }
    atomic_write_json(out_dir / "budget_lock.json", budget_lock)
    print(f"[budget] {budget_lock['ms_per_step']} ms/step, VRAM={budget_lock['peak_vram_mib']} MiB | "
          f"val_loss 0->20: Cars {v_cal_0['cars']['kd_loss']:.4f}->{v_cal_20['cars']['kd_loss']:.4f}, "
          f"MNIST {v_cal_0['mnist']['kd_loss']:.4f}->{v_cal_20['mnist']['kd_loss']:.4f}", flush=True)
    if v_cal_20["cars"]["kd_loss"] >= v_cal_0["cars"]["kd_loss"] or v_cal_20["mnist"]["kd_loss"] >= v_cal_0["mnist"]["kd_loss"]:
        raise RuntimeError(f"20-step rate calibration failed to decrease BOTH tasks' KD loss: {v_cal_0} -> {v_cal_20}")

    # 3. Also evaluate read-only K=3072 Homologous Fast-Init reference (0 gradient steps, val_cache only for now)
    k3072_params = []
    for lp in layer_packs:
        pre = homologous_pre_reduction(lp, mode="param_ref", target_m=3072)
        assign_3072 = np.zeros(len(lp["kind"]), dtype=np.int64)
        for j, g in enumerate(pre):
            for u in g:
                assign_3072[u] = j
        k3072_params.append(fast_init_layer_slots(lp, probe_pack["layers"][lp["layer_idx"]], probe_pack["env"], assign_3072, 3072, device))
    s3072 = build_student_vision_from_params(base_vision, k3072_params, device)
    k3072_val = trainer.evaluate_val_cache(s3072)
    del s3072
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[ref:K3072_hom_fast] val Cars loss={k3072_val['cars']['kd_loss']:.4f} acc={k3072_val['cars']['acc']:.4f} | "
          f"MNIST loss={k3072_val['mnist']['kd_loss']:.4f} acc={k3072_val['mnist']['acc']:.4f}", flush=True)

    # 4. Evaluate 4 initial OT seeds with exact q=10 real KD steps (40 steps total)
    real_archive: list[dict[str, Any]] = []
    for s_ind in seeds:
        _evaluate_candidate_q10(s_ind, base_vision, trainer, q_steps, device)
        real_archive.append(s_ind)
        print(
            f"[seed:q{q_steps}] {s_ind['id']:15s} | L_0=({s_ind['val_0']['cars']['kd_loss']:.4f},{s_ind['val_0']['mnist']['kd_loss']:.4f}) "
            f"-> L_10=({s_ind['val_10']['cars']['kd_loss']:.4f},{s_ind['val_10']['mnist']['kd_loss']:.4f}) "
            f"acc_10=({s_ind['val_10']['cars']['acc']:.4f},{s_ind['val_10']['mnist']['acc']:.4f})",
            flush=True,
        )
    pop = nsga2_select_min(list(real_archive), pop_size)
    surrogate.fit(real_archive)

    # 5. Surrogate-assisted Sphere-KNN EC loop: 4 gens x (16 screened -> 2 real q=10 evals) = 80 steps
    rng_ec = np.random.default_rng(seed + 4242)
    ec_history: list[dict[str, Any]] = []
    total_grad_steps = len(real_archive) * q_steps
    for gen in range(1, n_gens + 1):
        candidates: list[dict[str, Any]] = []
        for ci in range(cand_per_gen):
            if len(pop) >= 2 and rng_ec.random() < 0.50:
                p_idx = rng_ec.choice(len(pop), 2, replace=False)
                child = crossover_blocks(pop[int(p_idx[0])], pop[int(p_idx[1])], rng_ec)
                child = mutate_individual_sphere_knn(child, layer_packs, probe_pack, knn_tables, surrogate, rng_ec, k_slots, device, n_blocks=1, n_edits_per_block=32)
                child["origin"] = f"gen{gen}_xover_mut"
            else:
                p_i = int(rng_ec.integers(0, len(pop)))
                child = mutate_individual_sphere_knn(pop[p_i], layer_packs, probe_pack, knn_tables, surrogate, rng_ec, k_slots, device, n_edits_per_block=32)
                child["origin"] = f"gen{gen}_mut"
            child["id"] = f"G{gen}_C{ci:02d}"
            pred_obj = surrogate.predict(child["surr_feat"])
            child["surr_pred"] = (round(pred_obj[0], 6), round(pred_obj[1], 6))
            candidates.append(child)

        # Screen candidates with surrogate via NSGA-II rank + crowding distance (surrogate NEVER enters real_archive!)
        pred_objs = [c["surr_pred"] for c in candidates]
        p_fronts = non_dominated_sort_min(pred_objs)
        chosen: list[dict[str, Any]] = []
        for f in p_fronts:
            if len(chosen) + len(f) <= real_per_gen:
                chosen.extend(candidates[i] for i in f)
            else:
                cd = crowding_distances_min(pred_objs, f)
                for i in sorted(f, key=lambda idx: cd[idx], reverse=True)[: real_per_gen - len(chosen)]:
                    chosen.append(candidates[i])
                break

        gen_evals = []
        for ch in chosen:
            assert not ch["real_evaluated"]
            _evaluate_candidate_q10(ch, base_vision, trainer, q_steps, device)
            assert ch["real_evaluated"]
            real_archive.append(ch)
            total_grad_steps += q_steps
            gen_evals.append({
                "id": ch["id"],
                "origin": ch["origin"],
                "surr_pred": ch["surr_pred"],
                "val_loss_10": [round(x, 6) for x in ch["val_loss_10"]],
                "val_acc_10": [ch["val_10"]["cars"]["acc"], ch["val_10"]["mnist"]["acc"]],
            })
            print(
                f"[EC gen {gen}/{n_gens}] {ch['id']} ({ch['origin']}) pred={ch['surr_pred']} -> "
                f"REAL L_10=({ch['val_10']['cars']['kd_loss']:.4f},{ch['val_10']['mnist']['kd_loss']:.4f}) "
                f"acc_10=({ch['val_10']['cars']['acc']:.4f},{ch['val_10']['mnist']['acc']:.4f})",
                flush=True,
            )

        pop = nsga2_select_min(pop + chosen, pop_size)
        surrogate.fit(real_archive)
        f0_idx = non_dominated_sort_min([x["val_loss_10"] for x in real_archive])[0]
        ec_history.append({
            "generation": gen,
            "screened": cand_per_gen,
            "real_evaluated": gen_evals,
            "pareto_front_ids": [real_archive[i]["id"] for i in f0_idx],
            "cumulative_ec_grad_steps": int(total_grad_steps),
        })

    # Assert strict archive integrity: ZERO surrogate-only individuals in real_archive!
    assert all(ind["real_evaluated"] for ind in real_archive), "Surrogate-only individual leaked into real archive!"

    # 6. Select up to 3 diverse non-dominated representatives & seamlessly continue 10 -> 1000 steps!
    reps = select_up_to_3_representatives(real_archive)[:max_final_reps]
    print(f"[final-KD] continuing {len(reps)} representatives from step {q_steps} -> {total_steps}: {[(r, x['id']) for r, x in reps]}", flush=True)

    final_models_dir = out_dir / "final_models"
    final_models_dir.mkdir(parents=True, exist_ok=True)
    final_reports: dict[str, Any] = {}
    final_students_cpu: dict[str, dict] = {}
    for role, ind in reps:
        save_pt = final_models_dir / f"{role}_{ind['id']}_step{total_steps}.pt"
        if resume and save_pt.exists():
            saved = torch.load(save_pt, map_location="cpu", weights_only=False)
            final_reports[role] = saved["meta"]
            final_students_cpu[role] = saved["rw_params"]
            print(f"[final-KD] resumed {role} ({ind['id']}) from {save_pt.name}", flush=True)
            continue
        student = build_student_vision_from_params(base_vision, ind["q10_rw_cpu"], device)
        opt = trainer.make_optimizer(student)
        _opt_state_to_device(opt, ind["q10_opt_cpu"], device)
        t_r = time.time()
        curve = trainer.run_steps(student, opt, q_steps, total_steps, log_every=100, eval_every=200, tag=f"{role}:{ind['id']}")
        v_fin = trainer.evaluate_val_cache(student)
        rw_fin = extract_student_rw_cpu(student)
        meta = {
            "role": role,
            "individual_id": ind["id"],
            "origin": ind["origin"],
            "continued_from_step": q_steps,
            "total_steps": total_steps,
            "q10_val_loss": [round(x, 6) for x in ind["val_loss_10"]],
            "final_val": v_fin,
            "elapsed_s": round(time.time() - t_r, 2),
            "curve": curve,
        }
        atomic_torch_save(save_pt, {"rw_params": rw_fin, "meta": meta})
        final_reports[role] = meta
        final_students_cpu[role] = rw_fin
        del student, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 7. Final UNTOUCHED official test_ds evaluation (8,041 Cars + 10,000 MNIST) — ONLY HERE!
    print("[test] evaluating teachers, baselines & final K=2560 models on UNTOUCHED official test_ds...", flush=True)
    teachers: dict[str, UnifiedCLIPClassifier] = {}
    teacher_visions: dict[str, Any] = {}
    for task in ("cars", "mnist"):
        t_vis = load_trained_vision_checkpoint(cfg.resolve_expert_ckpt(task), base_vision_template=base_vision, cache_dir=cfg.registry.cache_dir, device=device)
        t_vis = t_vis.to(device).float().eval().requires_grad_(False)
        teacher_visions[task] = t_vis
        teachers[task] = UnifiedCLIPClassifier(t_vis, bundle.visual_projection_weight, bundle.heads[task], bundle.logit_scale).to(device).eval()

    test_datasets = {t: load_hf_task_splits(t, cfg, bundle.image_processor)[1] for t in ("cars", "mnist")}
    official_test: dict[str, Any] = {}
    # Single-task teachers
    for task in ("cars", "mnist"):
        official_test[f"teacher_{task}"] = evaluate_classifier_accuracy(teachers[task], test_datasets[task], batch_size=64, num_workers=4, device=device)

    # Pretrained Base CLIP
    official_test["base_clip_3072"] = _evaluate_official_test(base_vision, bundle, test_datasets, device, teachers)

    # 3072-wide Task-Arithmetic weight average (0.5 * W_C + 0.5 * W_M)
    avg_vis = copy.deepcopy(base_vision).to(device).float().eval()
    with torch.no_grad():
        sd_c = teacher_visions["cars"].state_dict()
        sd_m = teacher_visions["mnist"].state_dict()
        sd_a = avg_vis.state_dict()
        for k in sd_a:
            if "mlp." in k and sd_a[k].is_floating_point():
                sd_a[k].copy_(0.5 * (sd_c[k] + sd_m[k]))
    official_test["weight_avg_3072"] = _evaluate_official_test(avg_vis, bundle, test_datasets, device, teachers)
    del avg_vis, teacher_visions
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3072-wide Homologous Fast-Init reference (0 gradient steps)
    s3072_ev = build_student_vision_from_params(base_vision, k3072_params, device)
    official_test["k3072_hom_fast_0step"] = _evaluate_official_test(s3072_ev, bundle, test_datasets, device, teachers)
    del s3072_ev
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2560-wide OT Seed S1 reference (0 gradient steps, before any KD)
    s2560_0_ev = build_student_vision_from_params(base_vision, seeds[1]["layer_params"], device)
    official_test["k2560_seed_s1_0step"] = _evaluate_official_test(s2560_0_ev, bundle, test_datasets, device, teachers)
    del s2560_0_ev
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Final 1000-step K=2560 routing-free Pareto models (SAME student_vision passed to both heads!)
    for role, rw_fin in final_students_cpu.items():
        st_v = build_student_vision_from_params(base_vision, rw_fin, device).eval()
        official_test[f"final_{role}_k2560"] = _evaluate_official_test(st_v, bundle, test_datasets, device, teachers)
        del st_v
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compact archive summary (drop heavy CPU state tensors for JSON)
    archive_json = [
        {
            "id": ind["id"],
            "origin": ind["origin"],
            "real_evaluated": ind["real_evaluated"],
            "surr_pred": ind.get("surr_pred"),
            "val_0": ind["val_0"],
            "val_10": ind["val_10"],
            "learnability_gain": ind["learnability_gain"],
            "q10_elapsed_s": ind["q10_elapsed_s"],
        }
        for ind in real_archive
    ]
    f0_final = non_dominated_sort_min([x["val_loss_10"] for x in real_archive])[0]

    report = {
        "experiment": "stage3_ot_ec_k2560_seed4042",
        "no_task_id_routing": True,
        "shared_output_bias_only": True,
        "surrogate_excluded_from_archive": True,
        "total_ec_grad_steps": int(total_grad_steps),
        "total_final_continuation_steps": int(len(reps) * (total_steps - q_steps)),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "budget_lock": budget_lock,
        "k3072_hom_fast_val": k3072_val,
        "real_archive_q10": archive_json,
        "real_q10_pareto_front_ids": [real_archive[i]["id"] for i in f0_final],
        "ec_history": ec_history,
        "final_distill_reps": final_reports,
        "official_test_ds": official_test,
    }
    atomic_write_json(out_dir / "stage3_ot_ec_report.json", report)
    print("\n=== OFFICIAL UNTOUCHED test_ds RESULTS (NO TASK ID, SHARED BIAS) ===", flush=True)
    for name, res in official_test.items():
        if "accuracy" in res:
            print(f"  {name:28s}: acc={res['accuracy']:.5f}", flush=True)
        else:
            print(
                f"  {name:28s}: Cars={res['cars']['student_accuracy']:.5f} (KL={res['cars']['kl_teacher_to_student']:.4f}, agr={res['cars']['top1_agreement']:.4f}) | "
                f"MNIST={res['mnist']['student_accuracy']:.5f} (KL={res['mnist']['kl_teacher_to_student']:.4f}, agr={res['mnist']['top1_agreement']:.4f})",
                flush=True,
            )
    return report
