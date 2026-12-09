import argparse
import hashlib
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from diag_oracle_and_read import load_phase0_bundle, project_chunked
from diag_v50_org_and_conflict import forward_from_b5_static_bf16, load_ckpt_and_route
from mhron40_data import MERGING_FR_ROOT, TASKS_3, disable_tf32, load_val_datasets
from rw_crosscoder import TARGET_BLOCKS
from src.datasets.registry import get_dataset
from train_mhron50_stage2 import load_full_expert_deltas


def exact_binom_sf(k_min: int, n: int) -> float:
    """Exact P(Binomial(n, 0.5) >= k_min) in log-space without SciPy."""
    if k_min <= 0:
        return 1.0
    if k_min > n:
        return 0.0
    if n > 2000:
        # Normal approximation with continuity correction for huge discordant counts
        z = (k_min - 0.5 - 0.5 * n) / (0.5 * math.sqrt(n))
        return 0.5 * math.erfc(z / math.sqrt(2.0))
    log2_n = n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for k in range(k_min, n + 1):
        total += math.exp(lg_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) - log2_n)
    return min(1.0, total)


def bh_fdr(p_vals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg step-up adjusted q-values."""
    m = len(p_vals)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    q_vals = [1.0] * m
    prev_q = 1.0
    for r_idx in range(m - 1, -1, -1):
        orig_i, p = indexed[r_idx]
        q = min(prev_q, p * m / float(r_idx + 1))
        q_vals[orig_i] = min(1.0, q)
        prev_q = q_vals[orig_i]
    return q_vals


def exact_stratified_boot_delta_mean(
    n10_list: Sequence[int],
    n01_list: Sequence[int],
    n_tot_list: Sequence[int],
    B: int = 2000,
    seed: int = 2026,
) -> Dict[str, float]:
    """
    Exact stratified paired bootstrap for macro-mean accuracy shift using exact Multinomial draws
    on the discordant counts (n10, n01, N - n10 - n01) per task.
    """
    T = len(n_tot_list)
    obs = sum(100.0 * (n01_list[t] - n10_list[t]) / float(n_tot_list[t]) for t in range(T)) / float(T)
    if sum(n10_list) + sum(n01_list) == 0:
        return {"delta_mean_pp": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_two_sided": 1.0}

    gen = torch.Generator(device="cpu").manual_seed(seed)
    boot_sum = torch.zeros(B, dtype=torch.float64)
    for t in range(T):
        n10, n01, nt = int(n10_list[t]), int(n01_list[t]), int(n_tot_list[t])
        nd = n10 + n01
        if nd == 0:
            continue
        p_disc = min(1.0, float(nd) / float(nt))
        k_disc = torch.binomial(torch.full((B,), float(nt)), torch.full((B,), p_disc), generator=gen)
        p_gain = float(n01) / float(nd)
        k_01 = torch.binomial(k_disc, torch.full((B,), p_gain), generator=gen)
        k_10 = k_disc - k_01
        boot_sum += 100.0 * (k_01 - k_10) / float(nt)

    boot_mean = boot_sum / float(T)
    ci_l = float(torch.quantile(boot_mean, 0.025).item())
    ci_h = float(torch.quantile(boot_mean, 0.975).item())
    p_le0 = float((boot_mean <= 0.0).double().mean().item())
    p_ge0 = float((boot_mean >= 0.0).double().mean().item())
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {"delta_mean_pp": obs, "ci95_low": ci_l, "ci95_high": ci_h, "p_two_sided": p_two}


def _file_md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


@torch.no_grad()
def build_full_dev_hb4(wrapper, heads: dict, val_preprocess, device: torch.device) -> dict:
    """
    Load Full Dev excluding the 1 DTD Dev/Test MD5 duplicate image:
      DTDVal: 375 (376 minus 1 dup), CarsVal: 814, MNISTVal: 5000 -> 6,189 images.
    """
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    dtd_full = get_dataset("DTD", None, location=data_loc, batch_size=64, num_workers=0)
    dtd_test_md5 = {_file_md5(p) for p, _ in dtd_full.test_dataset.samples}
    dtd_train_samples = dtd_full.train_dataset.samples

    val_ds = load_val_datasets(val_preprocess, TASKS_3, batch_size=128, num_workers=2)
    hb4_parts, lbl_list, slices = [], [], []
    dtd_excluded_dups = []
    offset = 0
    for task in TASKS_3:
        ds = val_ds[task].test_dataset
        n_tot = len(ds)
        keep_indices = []
        for ii in range(n_tot):
            if task == "DTD":
                orig_idx = ds.indices[ii]
                src_path = dtd_train_samples[orig_idx][0]
                md5 = _file_md5(src_path)
                if md5 in dtd_test_md5:
                    dtd_excluded_dups.append({"dev_pos": ii, "orig_train_idx": int(orig_idx), "file": os.path.basename(src_path), "md5": md5})
                    continue
            keep_indices.append(ii)

        if task == "DTD":
            assert len(dtd_excluded_dups) == 1, f"Expected 1 DTD Dev/Test dup, found {len(dtd_excluded_dups)}"
            assert len(keep_indices) == 375, f"Expected 375 DTD Dev images, got {len(keep_indices)}"

        sub_ds = torch.utils.data.Subset(ds, keep_indices)
        loader = torch.utils.data.DataLoader(sub_ds, batch_size=256, shuffle=False, num_workers=4)
        lbls, hb4s = [], []
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                b_img, b_lbl = batch[0].to(device), batch[1].long().to(device)
            else:
                b_img, b_lbl = batch["images"].to(device), batch["labels"].long().to(device)
            hb4s.append(wrapper.extract_b4(b_img, use_bf16=True))
            lbls.append(b_lbl)
        hb4_t = torch.cat(hb4s, dim=1).to(torch.bfloat16)
        hb4_parts.append(hb4_t)
        lbl_list.append(torch.cat(lbls, dim=0))
        slices.append((offset, offset + len(keep_indices)))
        offset += len(keep_indices)
    hb4_all = torch.cat(hb4_parts, dim=1)  # [197, 6189, 768] BF16
    return {
        "heads": [heads[t] for t in TASKS_3],
        "hb4_all": hb4_all,
        "lbl_list": lbl_list,
        "slices": slices,
        "n_per_task": [s1 - s0 for s0, s1 in slices],
        "dtd_excluded_dups": dtd_excluded_dups,
    }


@torch.no_grad()
def build_ta_layer_weights(wrapper, deltas: dict, alpha: float) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Precompute merged BF16 MLP weights [w1, b1, w2, b2] for alpha * sum(deltas)."""
    dW1_sum = alpha * deltas["exp_dW1"].sum(dim=0)
    db1_sum = alpha * deltas["exp_db1"].sum(dim=0)
    dW2_sum = alpha * deltas["exp_dW2"].sum(dim=0)
    db2_sum = alpha * deltas["exp_db2"].sum(dim=0)
    w1_l, b1_l, w2_l, b2_l = [], [], [], []
    for slot, idx in enumerate(wrapper.block_indices):
        mlp = wrapper.visual.transformer.resblocks[idx].mlp
        w1_l.append((mlp.c_fc.weight.float() + dW1_sum[slot].float()).to(torch.bfloat16))
        b1_l.append((mlp.c_fc.bias.float() + db1_sum[slot].float()).to(torch.bfloat16))
        w2_l.append((mlp.c_proj.weight.float() + dW2_sum[slot].float()).to(torch.bfloat16))
        b2_l.append((mlp.c_proj.bias.float() + db2_sum[slot].float()).to(torch.bfloat16))
    return w1_l, b1_l, w2_l, b2_l


@torch.no_grad()
def eval_from_cached_layer(
    wrapper,
    heads: Sequence[torch.nn.Module],
    slices: Sequence[Tuple[int, int]],
    lbl_list: Sequence[torch.Tensor],
    start_layer: int,
    x_after_attn: torch.Tensor,
    x_ln2: torch.Tensor,
    w1_list: Sequence[torch.Tensor],
    b1_list: Sequence[torch.Tensor],
    w2_list: Sequence[torch.Tensor],
    b2_list: Sequence[torch.Tensor],
    bs: int = 2048,
    return_logits: bool = False,
) -> dict:
    """
    Evaluate all 6,190 dev images starting directly from cached (x_after_attn, x_ln2) at `start_layer`.
    Runs fast batched BF16 forward through remaining blocks -> ln_post -> proj -> per-task heads.
    """
    v = wrapper.visual
    N = x_after_attn.shape[1]
    feats_parts = []
    with torch.amp.autocast(device_type=x_after_attn.device.type, dtype=torch.bfloat16, enabled=True):
        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            xa = x_after_attn[:, s0:s1].contiguous()
            xl = x_ln2[:, s0:s1].contiguous()

            # Start layer MLP only
            idx0 = wrapper.block_indices[start_layer]
            blk0 = v.transformer.resblocks[idx0]
            h_mid0 = blk0.mlp.gelu(F.linear(xl, w1_list[start_layer], b1_list[start_layer]))
            y0 = blk0.ls_2(F.linear(h_mid0, w2_list[start_layer], b2_list[start_layer]))
            x = xa + y0

            # Remaining blocks start_layer + 1 .. 7
            for l in range(start_layer + 1, len(wrapper.block_indices)):
                idx = wrapper.block_indices[l]
                blk = v.transformer.resblocks[idx]
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                x_l = blk.ln_2(x)
                hm = blk.mlp.gelu(F.linear(x_l, w1_list[l], b1_list[l]))
                x = x + blk.ls_2(F.linear(hm, w2_list[l], b2_list[l]))

            x = x.permute(1, 0, 2)
            x = x.mean(dim=1) if v.global_average_pool else x[:, 0]
            x = v.ln_post(x)
            if v.proj is not None:
                x = x @ v.proj
            feats_parts.append(x.float())

    feats_all = torch.cat(feats_parts, dim=0).float()
    corr_list, accs, logits_list = [], {}, []
    with torch.amp.autocast(device_type=x_after_attn.device.type, enabled=False):
        for t, (a0, a1) in enumerate(slices):
            lg = heads[t](feats_all[a0:a1])
            corr = (lg.argmax(dim=-1) == lbl_list[t]).to(torch.uint8)
            corr_list.append(corr)
            accs[TASKS_3[t]] = 100.0 * float(corr.float().mean().item())
            if return_logits:
                logits_list.append(lg)
    out = {"mean": sum(accs.values()) / len(TASKS_3), "per_task": accs, "corr_list": corr_list}
    if return_logits:
        out["logits_list"] = logits_list
    return out


@torch.no_grad()
def compute_layer_caches(wrapper, hb4_all: torch.Tensor, w1_ta: Sequence[torch.Tensor], b1_ta: Sequence[torch.Tensor], w2_ta: Sequence[torch.Tensor], b2_ta: Sequence[torch.Tensor], bs: int = 2048):
    """Generator yielding (l, x_after_attn_l, x_ln2_l) layer-by-layer to keep VRAM under ~7 GiB.
    Note: autocast is scoped strictly inside each layer step (NEVER across `yield`) so downstream FP32 heads never inherit BF16 autocast!
    """
    v = wrapper.visual
    N = hb4_all.shape[1]
    x_cur = hb4_all.clone()
    for l, idx in enumerate(wrapper.block_indices):
        blk = v.transformer.resblocks[idx]
        xa_parts, xl_parts, xnext_parts = [], [], []
        with torch.amp.autocast(device_type=hb4_all.device.type, dtype=torch.bfloat16, enabled=True):
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                xc = x_cur[:, s0:s1].contiguous()
                xa = xc + blk.ls_1(blk.attention(blk.ln_1(xc)))
                xl = blk.ln_2(xa)
                hm = blk.mlp.gelu(F.linear(xl, w1_ta[l], b1_ta[l]))
                xn = xa + blk.ls_2(F.linear(hm, w2_ta[l], b2_ta[l]))
                xa_parts.append(xa)
                xl_parts.append(xl)
                xnext_parts.append(xn)
        x_after_attn = torch.cat(xa_parts, dim=1)
        x_ln2 = torch.cat(xl_parts, dim=1)
        yield l, x_after_attn, x_ln2
        x_cur = torch.cat(xnext_parts, dim=1)


def score_ablation_against_baseline(
    t_src: int,
    base_corr: Sequence[torch.Tensor],
    ab_corr: Sequence[torch.Tensor],
    base_accs: Dict[str, float],
    ab_accs: Dict[str, float],
    n_per_task: Sequence[int],
) -> dict:
    """Compute exact McNemar counts, one-sided & two-sided exact binomial p-values, IUT conflict p, and bootstrap CI."""
    T = len(TASKS_3)
    deltas = {}
    n10_l, n01_l, p_two_l = [], [], []
    for s in range(T):
        cb = base_corr[s]
        ca = ab_corr[s]
        n10 = int(((cb == 1) & (ca == 0)).sum().item())
        n01 = int(((cb == 0) & (ca == 1)).sum().item())
        n10_l.append(n10)
        n01_l.append(n01)
        deltas[TASKS_3[s]] = ab_accs[TASKS_3[s]] - base_accs[TASKS_3[s]]
        nd = n10 + n01
        p_two_l.append(min(1.0, 2.0 * exact_binom_sf(max(n10, n01), nd)) if nd > 0 else 1.0)

    # Own task drop: delta_t < 0 <=> n10[t_src] > n01[t_src]
    nd_own = n10_l[t_src] + n01_l[t_src]
    p_own_drop = exact_binom_sf(n10_l[t_src], nd_own) if n10_l[t_src] > n01_l[t_src] else 1.0

    # Other task gains: delta_s > 0 <=> n01[s] > n10[s] for s != t_src
    p_other_gains = {}
    for s in range(T):
        if s == t_src:
            continue
        nd_s = n10_l[s] + n01_l[s]
        p_other_gains[TASKS_3[s]] = exact_binom_sf(n01_l[s], nd_s) if n01_l[s] > n10_l[s] else 1.0

    min_other_gain_p = min(p_other_gains.values())
    p_best_other_gain = min(1.0, 2.0 * min_other_gain_p)  # Bonferroni across the 2 other tasks
    p_conflict_iut = max(p_own_drop, p_best_other_gain)

    # Shared beneficial check: both t_src and at least one s != t_src have drop (n10 > n01)
    p_other_drops = []
    for s in range(T):
        if s == t_src:
            continue
        nd_s = n10_l[s] + n01_l[s]
        p_other_drops.append(exact_binom_sf(n10_l[s], nd_s) if n10_l[s] > n01_l[s] else 1.0)
    p_shared_beneficial = max(p_own_drop, min(1.0, 2.0 * min(p_other_drops)))

    # Harmful-to-merge check: source non-inferior (p_own_drop > 0.20 and delta_own >= -0.50 pp), >=1 task improves
    p_any_gains = [
        exact_binom_sf(n01_l[s], n10_l[s] + n01_l[s]) if n01_l[s] > n10_l[s] else 1.0
        for s in range(T)
    ]
    p_harmful_gain = min(1.0, float(T) * min(p_any_gains))

    boot = exact_stratified_boot_delta_mean(n10_l, n01_l, n_per_task, B=2000, seed=2026)

    return {
        "deltas_pp": deltas,
        "delta_own_pp": deltas[TASKS_3[t_src]],
        "max_other_gain_pp": max(deltas[TASKS_3[s]] for s in range(T) if s != t_src),
        "delta_mean_pp": boot["delta_mean_pp"],
        "boot_ci95": [boot["ci95_low"], boot["ci95_high"]],
        "p_boot_mean": boot["p_two_sided"],
        "n10": n10_l,
        "n01": n01_l,
        "p_two_sided": p_two_l,
        "p_own_drop": p_own_drop,
        "p_other_gains": p_other_gains,
        "p_any_gains": {TASKS_3[s]: p_any_gains[s] for s in range(T)},
        "p_best_other_gain": p_best_other_gain,
        "p_conflict_iut": p_conflict_iut,
        "p_shared_beneficial": p_shared_beneficial,
        "p_harmful_gain": p_harmful_gain,
    }


def classify_blocks_taxonomy(records: List[dict]) -> Tuple[List[dict], dict]:
    """Apply BH-FDR (q=0.05 and q=0.10) + raw p<0.05 taxonomy classification."""
    if not records:
        return records, {}
    q_conf = bh_fdr([r["p_conflict_iut"] for r in records])
    q_own = bh_fdr([r["p_own_drop"] for r in records])
    q_shar = bh_fdr([r["p_shared_beneficial"] for r in records])
    q_harm = bh_fdr([r["p_harmful_gain"] for r in records])

    def _cat(i: int, thr_key: str) -> str:
        r = records[i]
        pc = r["p_conflict_iut"] if thr_key == "raw" else q_conf[i]
        po = r["p_own_drop"] if thr_key == "raw" else q_own[i]
        ps = r["p_shared_beneficial"] if thr_key == "raw" else q_shar[i]
        ph = r["p_harmful_gain"] if thr_key == "raw" else q_harm[i]
        thr = 0.05 if thr_key in ("raw", "bh05") else 0.10
        if pc < thr:
            return "true_conflict"
        if ps < thr:
            return "shared_beneficial"
        if po < thr:
            return "source_beneficial"
        non_inferior = (r["p_own_drop"] > 0.20) and (r["delta_own_pp"] >= -0.50)
        if non_inferior and ph < thr:
            return "harmful_to_merge"
        return "insignificant"

    counts = {lvl: {k: 0 for k in ("true_conflict", "source_beneficial", "shared_beneficial", "harmful_to_merge", "insignificant")} for lvl in ("raw", "bh10", "bh05")}
    for i, r in enumerate(records):
        r["q_conflict_iut"] = q_conf[i]
        r["q_own_drop"] = q_own[i]
        r["q_shared_beneficial"] = q_shar[i]
        r["q_harmful_gain"] = q_harm[i]
        for lvl in ("raw", "bh10", "bh05"):
            c = _cat(i, lvl)
            r[f"cat_{lvl}"] = c
            counts[lvl][c] += 1
    return records, counts


def stratified_mnist_indices(lbl_mnist: torch.Tensor, n_per_class: int = 100, seed: int = 2026) -> torch.Tensor:
    """Deterministic class-stratified sampling: exactly n_per_class images per digit 0..9."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lbl_cpu = lbl_mnist.cpu()
    picks = []
    for c in range(10):
        idx_c = torch.where(lbl_cpu == c)[0]
        perm = torch.randperm(int(idx_c.numel()), generator=gen)[:n_per_class]
        picks.append(idx_c[perm])
    out = torch.cat(picks, dim=0).sort().values
    return out.to(lbl_mnist.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "/root/autodl-tmp/mhron_v50/results/lor_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results_diag_unshackled/lor_16d_unshackled_64x32_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/euc_16d_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/nogeom_cc_checkpoint.pt",
            "/root/autodl-tmp/mhron_v50/results/rand_part_checkpoint.pt",
        ],
    )
    parser.add_argument("--out", type=str, default="/root/autodl-tmp/mhron_v50/results/v50_sealoff_p2_causal.json")
    parser.add_argument("--out_rankings", type=str, default="/root/autodl-tmp/mhron_v50/results/p2_rankings.pt")
    parser.add_argument("--mnist_per_class", type=int, default=100)
    parser.add_argument("--bs", type=int, default=2500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_phase0_bundle(device=device)
    deltas = load_full_expert_deltas(bundle, device=device)
    wrapper = bundle["wrapper"]
    T, L = len(TASKS_3), len(TARGET_BLOCKS)

    heads = {}
    for task in TASKS_3:
        hp = f"/root/autodl-tmp/mhron_v40/cache/heads/head_{task}Val.pt"
        heads[task] = torch.load(hp, map_location=device, weights_only=False)
        heads[task].eval()

    print("Loading Full Dev (excluding 1 DTD Dev/Test MD5 dup -> DTD:375, Cars:814, MNIST:5000 = 6,189 imgs)...", flush=True)
    dev_probe = build_full_dev_hb4(wrapper, heads, bundle["val_preprocess"], device)
    hb4_full = dev_probe["hb4_all"]
    lbl_full = dev_probe["lbl_list"]
    slices_full = dev_probe["slices"]
    head_list = dev_probe["heads"]
    dtd_excluded_dups = dev_probe["dtd_excluded_dups"]
    print(f"DTD Dev/Test MD5 dup excluded: {dtd_excluded_dups}", flush=True)

    # Full-Dev Uniform TA alpha sweep (macro-average) -> lock alpha*
    alpha_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.00]
    ta_sweep_full = {}
    alpha_star = 0.60
    best_ta_mean = -1.0
    for a in alpha_grid:
        dw1 = a * deltas["exp_dW1"].sum(dim=0)
        db1 = a * deltas["exp_db1"].sum(dim=0)
        dw2 = a * deltas["exp_dW2"].sum(dim=0)
        db2 = a * deltas["exp_db2"].sum(dim=0)
        accs = {}
        for t, (s0, s1) in enumerate(slices_full):
            corrs = []
            for b0 in range(s0, s1, args.bs):
                b1 = min(s1, b0 + args.bs)
                feats = forward_from_b5_static_bf16(wrapper, hb4_full[:, b0:b1], dw1, db1, dw2, db2)
                lg = head_list[t](feats)
                corrs.append((lg.argmax(dim=-1) == lbl_full[t][b0 - s0 : b1 - s0]).to(torch.uint8))
            accs[TASKS_3[t]] = 100.0 * float(torch.cat(corrs).float().mean().item())
        m_acc = sum(accs.values()) / len(TASKS_3)
        ta_sweep_full[f"{a:.2f}"] = {"mean": m_acc, "per_task": accs}
        print(f"  Full-Dev TA alpha={a:.2f}: macro_mean={m_acc:.3f}% | {accs}", flush=True)
        if m_acc > best_ta_mean:
            best_ta_mean = m_acc
            alpha_star = a

    assert 0.0 <= alpha_star <= 1.25, f"alpha_star={alpha_star} must be inside [0.0, 1.25]"
    # Build efficient stratified Dev split for P2 causal ablations: DTD 375 + Cars 814 + stratified MNIST 1,000 (100/class)
    mnist_strat_idx = stratified_mnist_indices(lbl_full[2], n_per_class=args.mnist_per_class, seed=2026)
    m_s0, _ = slices_full[2]
    hb4_all = torch.cat([
        hb4_full[:, slices_full[0][0] : slices_full[0][1]],
        hb4_full[:, slices_full[1][0] : slices_full[1][1]],
        hb4_full[:, m_s0 + mnist_strat_idx],
    ], dim=1)
    lbl_list = [lbl_full[0], lbl_full[1], lbl_full[2][mnist_strat_idx]]
    n_per_task = [int(x.numel()) for x in lbl_list]
    slices = [(0, n_per_task[0]), (n_per_task[0], n_per_task[0] + n_per_task[1]), (n_per_task[0] + n_per_task[1], sum(n_per_task))]
    del hb4_full
    torch.cuda.empty_cache()

    print(f"LOCKED alpha* on Full Dev = {alpha_star:.2f} (full macro={best_ta_mean:.3f}%) | P2 Stratified Dev n_per_task={n_per_task} (total={sum(n_per_task)})", flush=True)
    w1_ta, b1_ta, w2_ta, b2_ta = build_ta_layer_weights(wrapper, deltas, alpha_star)

    # Compute exact reference predictions & logits using identical bs chunking as eval_from_cached_layer
    dw1_star = alpha_star * deltas["exp_dW1"].sum(dim=0)
    db1_star = alpha_star * deltas["exp_db1"].sum(dim=0)
    dw2_star = alpha_star * deltas["exp_dW2"].sum(dim=0)
    db2_star = alpha_star * deltas["exp_db2"].sum(dim=0)
    n_tot_dev = int(hb4_all.shape[1])
    ref_feats_parts = [
        forward_from_b5_static_bf16(wrapper, hb4_all[:, b0 : min(n_tot_dev, b0 + args.bs)].contiguous(), dw1_star, db1_star, dw2_star, db2_star)
        for b0 in range(0, n_tot_dev, args.bs)
    ]
    ref_feats_all = torch.cat(ref_feats_parts, dim=0).float()
    ref_logits, base_corr = [], []
    ref_accs = {}
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for t, (s0, s1) in enumerate(slices):
            lg_t = head_list[t](ref_feats_all[s0:s1])
            ref_logits.append(lg_t)
            ct = (lg_t.argmax(dim=-1) == lbl_list[t]).to(torch.uint8)
            base_corr.append(ct)
            ref_accs[TASKS_3[t]] = 100.0 * float(ct.float().mean().item())

    # UNIT CHECK A: Incremental layer-cached forward parity across ALL 8 layers & stratified Dev images
    check_a_rows = []
    for l, xa_l, xl_l in compute_layer_caches(wrapper, hb4_all, w1_ta, b1_ta, w2_ta, b2_ta, bs=args.bs):
        res_chk = eval_from_cached_layer(wrapper, head_list, slices, lbl_list, l, xa_l, xl_l, w1_ta, b1_ta, w2_ta, b2_ta, bs=args.bs, return_logits=True)
        flips = sum(int((res_chk["corr_list"][t] != base_corr[t]).sum().item()) for t in range(T))
        max_ld = max(float((res_chk["logits_list"][t] - ref_logits[t]).abs().max().item()) for t in range(T))
        check_a_rows.append({"layer": f"B{l+5}", "flips": flips, "max_logit_diff": max_ld})
        assert flips == 0 and max_ld < 1e-4, f"Unit Check A failed at B{l+5}: flips={flips}, max_ld={max_ld}"
    print(f"UNIT CHECK A PASSED (0 flips across all 8 layers & {sum(n_per_task)} imgs): max_ld={max(r['max_logit_diff'] for r in check_a_rows):.2e}", flush=True)

    act_dW1 = (deltas["exp_dW1"] - deltas["res_dW1"]).float()
    act_db1 = (deltas["exp_db1"] - deltas["res_db1"]).float()
    act_dW2 = (deltas["exp_dW2"] - deltas["res_dW2"]).float()

    taxonomy_definitions = {
        "audited_carrier": "Region-attributed active MLP neuron updates (W1 rows, b1 scalars, W2 columns); Null, inactive residual, and db2 remain locked at alpha*.",
        "true_conflict": "Single-block marginal cross-task negative transfer (IUT p_conflict_iut < threshold: removing block hurts source task AND improves >=1 other task). Does NOT rule out intra-region opposing-parameter cancellation or multi-block interaction conflicts.",
        "harmful_to_merge": "Own-task non-inferior (p_own_drop > 0.20 and delta_own_pp >= -0.50 pp) AND p_harmful_gain < threshold.",
        "source_beneficial": "Removing block significantly hurts source task (p_own_drop / q_own < threshold) without significant harm/gain crossing true_conflict or shared_beneficial.",
        "shared_beneficial": "Removing block significantly hurts both source task and >=1 other task simultaneously.",
    }

    models_out = {}
    rankings_save = {
        "alpha_star_dev": alpha_star,
        "mnist_strat_idx": mnist_strat_idx.cpu(),
        "models": {},
    }
    if args.resume and os.path.exists(args.out) and os.path.exists(args.out_rankings):
        with open(args.out, "r") as f_prev:
            prev_p2 = json.load(f_prev)
        prev_rk = torch.load(args.out_rankings, map_location="cpu", weights_only=False)
        models_out = prev_p2.get("models", {})
        rankings_save = prev_rk
        print(f"[RESUME] Loaded {len(models_out)} completed models from {args.out}", flush=True)

    for cp in args.ckpts:
        cp_meta = torch.load(cp, map_location="cpu", weights_only=False)
        tag_probe = cp_meta.get("args", {}).get("tag", os.path.basename(cp))
        del cp_meta
        if args.resume and tag_probe in models_out and tag_probe in rankings_save.get("models", {}):
            print(f"[RESUME] Skipping completed model [{tag_probe}]", flush=True)
            continue

        tm = time.time()
        model = load_ckpt_and_route(cp, bundle, device)
        tag = model["tag"]
        router = model["router"]
        a_hard = model["as_ev"]["a_hard_reg"].float().view(T, L, 3072, -1)
        a_null = model["as_ev"]["a_hard_null"].float().view(T, L, 3072)
        act_u = torch.where(router.active_region_mask)[0].tolist()

        # UNIT CHECK B: Zero-perturbation TA algebraic identity & conservation across W1, b1, W2, db2
        cons_err = float((a_hard.sum(dim=-1) + a_null - 1.0).abs().max().item())
        assert cons_err < 1e-5, f"Partition conservation failed for {tag}: max_err={cons_err}"
        w_tp_star = alpha_star * (a_hard.sum(dim=-1) + a_null)
        res_dw1_l = deltas["res_dW1"].float()
        res_db1_l = deltas["res_db1"].float()
        res_dw2_l = deltas["res_dW2"].float()
        dw1_recon = (w_tp_star.unsqueeze(-1) * act_dW1 + alpha_star * res_dw1_l).sum(dim=0)
        db1_recon = (w_tp_star * act_db1 + alpha_star * res_db1_l).sum(dim=0)
        dw2_recon = (w_tp_star.unsqueeze(-2) * act_dW2 + alpha_star * res_dw2_l).sum(dim=0)
        db2_recon = alpha_star * deltas["exp_db2"].float().sum(dim=0)
        max_w1_diff = float((dw1_recon - dw1_star).abs().max().item())
        max_b1_diff = float((db1_recon - db1_star).abs().max().item())
        max_w2_diff = float((dw2_recon - dw2_star).abs().max().item())
        max_db2_diff = float((db2_recon - db2_star).abs().max().item())
        unit_check_b = {
            "cons_err": cons_err,
            "max_w1_diff": max_w1_diff,
            "max_b1_diff": max_b1_diff,
            "max_w2_diff": max_w2_diff,
            "max_db2_diff": max_db2_diff,
        }
        for nm, val in unit_check_b.items():
            assert val < 1e-5, f"Unit Check B failed for {tag}: {nm}={val}"
        print(
            f"\n[{tag}] Unit Check B PASSED (cons={cons_err:.2e}, W1={max_w1_diff:.2e}, b1={max_b1_diff:.2e}, W2={max_w2_diff:.2e}, db2={max_db2_diff:.2e}). Starting Stratified Dev (t, l, u) causal audit...",
            flush=True,
        )

        # Enumerate active (t, l, u) and (t, u) blocks INCLUDING act_db1 energy
        tlu_by_layer: List[List[Tuple[int, int]]] = [[] for _ in range(L)]
        tu_layers: Dict[Tuple[int, int], List[int]] = {}
        for t in range(T):
            for u in act_u:
                ls_present = []
                for l in range(L):
                    au_l = a_hard[t, l, :, u]
                    if float(au_l.sum().item()) > 1e-6:
                        ew1 = float(((au_l.unsqueeze(-1) * act_dW1[t, l]) ** 2).sum().item())
                        eb1 = float(((au_l * act_db1[t, l]) ** 2).sum().item())
                        ew2 = float(((au_l.unsqueeze(0) * act_dW2[t, l]) ** 2).sum().item())
                        if (ew1 + eb1 + ew2) > 1e-8:
                            tlu_by_layer[l].append((t, u))
                            ls_present.append(l)
                if ls_present:
                    tu_layers[(t, u)] = ls_present

        total_tlu = sum(len(x) for x in tlu_by_layer)
        tlu_records: Dict[Tuple[int, int, int], dict] = {}

        # Precompute layer caches once for this model's layer-by-layer (t,l,u) and (t,u) passes
        # Wait: (t, l, u) needs only current layer's cache; multi-layer (t, u) starts at l_min(t,u), so keep xa/xl only for layers that start a multi-layer (t,u)!
        tu_by_lmin: Dict[int, List[Tuple[int, int]]] = {l: [] for l in range(L)}
        for (t, u), ls_p in tu_layers.items():
            if len(ls_p) > 1:
                tu_by_lmin[min(ls_p)].append((t, u))

        # Store current layer caches? Wait: 6190 * 197 * 768 * 2B = 1.87 GB per tensor -> keep xa_l, xl_l for layers [0..6] on CPU pinned/BF16 only for multi-layer (t, u) (~1.87 * 2 * 7 = 26 GB CPU RAM, trivially fits in system RAM!), or just re-eval layer-by-layer? Checking CPU copy is tiny & instant!
        cpu_xa_cache, cpu_xl_cache = {}, {}

        done_cnt = 0
        for l, xa_l, xl_l in compute_layer_caches(wrapper, hb4_all, w1_ta, b1_ta, w2_ta, b2_ta, bs=args.bs):
            tl0 = time.time()
            if tu_by_lmin[l]:
                cpu_xa_cache[l] = xa_l.cpu()
                cpu_xl_cache[l] = xl_l.cpu()

            w1_mod_l = list(w1_ta)
            b1_mod_l = list(b1_ta)
            w2_mod_l = list(w2_ta)

            for (t, u) in tlu_by_layer[l]:
                au_l = a_hard[t, l, :, u]
                dW1_sub = alpha_star * (au_l.unsqueeze(-1) * act_dW1[t, l])
                db1_sub = alpha_star * (au_l * act_db1[t, l])
                dW2_sub = alpha_star * (au_l.unsqueeze(0) * act_dW2[t, l])

                w1_mod_l[l] = (w1_ta[l].float() - dW1_sub).to(torch.bfloat16)
                b1_mod_l[l] = (b1_ta[l].float() - db1_sub).to(torch.bfloat16)
                w2_mod_l[l] = (w2_ta[l].float() - dW2_sub).to(torch.bfloat16)

                r_ab = eval_from_cached_layer(wrapper, head_list, slices, lbl_list, l, xa_l, xl_l, w1_mod_l, b1_mod_l, w2_mod_l, b2_ta, bs=args.bs)
                st = score_ablation_against_baseline(t, base_corr, r_ab["corr_list"], ref_accs, r_ab["per_task"], n_per_task)
                e_w1 = float((dW1_sub ** 2).sum().item())
                e_b1 = float((db1_sub ** 2).sum().item())
                e_w2 = float((dW2_sub ** 2).sum().item())
                e_l = e_w1 + e_b1 + e_w2
                rec = {
                    "t": int(t), "task": TASKS_3[t], "l": int(l), "layer": f"B{l+5}", "u": int(u),
                    "energy_w1": e_w1, "energy_b1": e_b1, "energy_w2": e_w2, "energy": e_l, **st,
                }
                tlu_records[(t, l, u)] = rec
                done_cnt += 1

            print(
                f"  [{tag}] Layer B{l+5}: {len(tlu_by_layer[l])} blocks in {time.time()-tl0:.1f}s "
                f"({done_cnt}/{total_tlu}, total elapsed {time.time()-tm:.1f}s)",
                flush=True,
            )

        # Whole-region (t, u) ablation on Full Dev: reuse single-layer results, compute multi-layer starting from l_min!
        tu_records: List[dict] = []
        tu_single_cnt, tu_multi_cnt = 0, 0
        for (t, u), ls_p in tu_layers.items():
            if len(ls_p) == 1:
                l0 = ls_p[0]
                rec_s = dict(tlu_records[(t, l0, u)])
                rec_s["layers"] = [l0]
                tu_records.append(rec_s)
                tu_single_cnt += 1
            else:
                l_min = min(ls_p)
                xa_m = cpu_xa_cache[l_min].to(device)
                xl_m = cpu_xl_cache[l_min].to(device)
                w1_mod = list(w1_ta)
                b1_mod = list(b1_ta)
                w2_mod = list(w2_ta)
                e_w1_tot, e_b1_tot, e_w2_tot = 0.0, 0.0, 0.0
                for l in ls_p:
                    au_l = a_hard[t, l, :, u]
                    dW1_sub = alpha_star * (au_l.unsqueeze(-1) * act_dW1[t, l])
                    db1_sub = alpha_star * (au_l * act_db1[t, l])
                    dW2_sub = alpha_star * (au_l.unsqueeze(0) * act_dW2[t, l])
                    w1_mod[l] = (w1_ta[l].float() - dW1_sub).to(torch.bfloat16)
                    b1_mod[l] = (b1_ta[l].float() - db1_sub).to(torch.bfloat16)
                    w2_mod[l] = (w2_ta[l].float() - dW2_sub).to(torch.bfloat16)
                    e_w1_tot += float((dW1_sub ** 2).sum().item())
                    e_b1_tot += float((db1_sub ** 2).sum().item())
                    e_w2_tot += float((dW2_sub ** 2).sum().item())
                e_tot = e_w1_tot + e_b1_tot + e_w2_tot
                r_ab = eval_from_cached_layer(wrapper, head_list, slices, lbl_list, l_min, xa_m, xl_m, w1_mod, b1_mod, w2_mod, b2_ta, bs=args.bs)
                st = score_ablation_against_baseline(t, base_corr, r_ab["corr_list"], ref_accs, r_ab["per_task"], n_per_task)
                tu_records.append({
                    "t": int(t), "task": TASKS_3[t], "u": int(u), "layers": ls_p,
                    "energy_w1": e_w1_tot, "energy_b1": e_b1_tot, "energy_w2": e_w2_tot, "energy": e_tot, **st,
                })
                tu_multi_cnt += 1

        cpu_xa_cache.clear()
        cpu_xl_cache.clear()

        tlu_list = list(tlu_records.values())
        tlu_list, tlu_counts = classify_blocks_taxonomy(tlu_list)
        tu_records, tu_counts = classify_blocks_taxonomy(tu_records)

        # Cross-layer consistency analysis across multi-layer (t, u)
        consistency_counts = {
            "total_multilayer_tu": 0,
            "consistent_beneficial": 0,
            "consistent_conflict": 0,
            "mixed_opposing_layers": 0,
            "only_one_active_or_insig": 0,
        }
        for (t, u), ls_p in tu_layers.items():
            if len(ls_p) < 2:
                continue
            consistency_counts["total_multilayer_tu"] += 1
            sub_recs = [tlu_records[(t, l, u)] for l in ls_p]
            has_conf = any(r["cat_raw"] in ("true_conflict", "harmful_to_merge") for r in sub_recs)
            has_ben = any(r["cat_raw"] in ("source_beneficial", "shared_beneficial") for r in sub_recs)
            n_conf = sum(1 for r in sub_recs if r["cat_raw"] in ("true_conflict", "harmful_to_merge"))
            n_ben = sum(1 for r in sub_recs if r["cat_raw"] in ("source_beneficial", "shared_beneficial"))
            if has_conf and has_ben:
                consistency_counts["mixed_opposing_layers"] += 1
            elif n_conf >= 2 and not has_ben:
                consistency_counts["consistent_conflict"] += 1
            elif n_ben >= 2 and not has_conf:
                consistency_counts["consistent_beneficial"] += 1
            else:
                consistency_counts["only_one_active_or_insig"] += 1

        # Top blocks summaries
        top_tlu_conf = sorted([r for r in tlu_list if r["cat_raw"] == "true_conflict"], key=lambda x: x["p_conflict_iut"])[:15]
        top_tlu_mean = sorted(tlu_list, key=lambda x: x["delta_mean_pp"], reverse=True)[:15]
        top_tu_conf = sorted([r for r in tu_records if r["cat_raw"] == "true_conflict"], key=lambda x: x["p_conflict_iut"])[:15]
        top_tu_mean = sorted(tu_records, key=lambda x: x["delta_mean_pp"], reverse=True)[:15]

        models_out[tag] = {
            "geometry": model["geometry"],
            "unit_check_b": unit_check_b,
            "n_tlu_blocks": len(tlu_list),
            "n_tu_blocks": len(tu_records),
            "n_tu_single_layer": tu_single_cnt,
            "n_tu_multi_layer": tu_multi_cnt,
            "tlu_taxonomy_counts": tlu_counts,
            "tu_taxonomy_counts": tu_counts,
            "harmful_strict_ge0_comparison": {
                "tlu_raw": sum(1 for r in tlu_list if r["cat_raw"] == "insignificant" and r["delta_own_pp"] >= -1e-6 and r["p_harmful_gain"] < 0.05),
                "tu_raw": sum(1 for r in tu_records if r["cat_raw"] == "insignificant" and r["delta_own_pp"] >= -1e-6 and r["p_harmful_gain"] < 0.05),
            },
            "cross_layer_consistency": consistency_counts,
            "top15_tlu_true_conflict": top_tlu_conf,
            "top15_tlu_by_delta_mean": top_tlu_mean,
            "top15_tu_true_conflict": top_tu_conf,
            "top15_tu_by_delta_mean": top_tu_mean,
            "all_tlu_records": tlu_list,
            "all_tu_records": tu_records,
            "elapsed_sec": time.time() - tm,
        }

        # Rank blocks for Pillar 3 EC (by |delta_own| + max(delta_other) + |delta_mean|)
        def _rank_key(r: dict) -> Tuple[float, float]:
            score = abs(r["delta_own_pp"]) + max(0.0, r["max_other_gain_pp"]) + abs(r["delta_mean_pp"])
            return (score, r["energy"])

        tlu_ranked = sorted(tlu_list, key=_rank_key, reverse=True)
        tu_ranked = sorted(tu_records, key=_rank_key, reverse=True)
        rankings_save["models"][tag] = {
            "tlu_ranked": tlu_ranked,
            "tu_ranked": tu_ranked,
        }
        print(
            f"DONE [{tag}] in {time.time()-tm:.1f}s | (t,l,u) raw={tlu_counts['raw']} bh05={tlu_counts['bh05']} "
            f"| (t,u) raw={tu_counts['raw']} bh05={tu_counts['bh05']} | mix_opp={consistency_counts['mixed_opposing_layers']}",
            flush=True,
        )

        # Incremental flush after every model
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({
                "n_dev_per_task": n_per_task,
                "dtd_excluded_dups": dtd_excluded_dups,
                "alpha_star_dev": alpha_star,
                "ta_sweep_dev": ta_sweep_full,
                "unit_check_a": check_a_rows,
                "taxonomy_definitions": taxonomy_definitions,
                "models": models_out,
                "elapsed_sec": time.time() - t0,
            }, f, indent=2)
        torch.save(rankings_save, args.out_rankings)

    print(f"SAVED PILLAR 2 -> {args.out} & {args.out_rankings} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
