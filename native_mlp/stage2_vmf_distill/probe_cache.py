"""Unified B10 public observation cache, native-vs-public fidelity audit, 3-way splits & NP episodes.

Mathematical Contract Alignments:
- Single shared exact intervention interface `apply_ln11_intervention(B, effect, ln_w, ln_b, ln_eps)`
  used identically by Teacher, Student, and Distillation (NO U0 inversion, NO clamping ln_weight).
- Expert-masked group delta `compute_expert_masked_group_delta(...)` strictly zeros non-member atoms.
- Default FP32 public cache (1024 probe + 512 official test images) avoiding BF16 background rounding.
- Genuine functional-effect filtering ||Delta_k(x)||_F >= active_thr (covers both QuickGELU lobes).
- Zero H_test leakage into primitive selection (`eligible` depends ONLY on train + val counts).
- Full-range quartile-stratified context/query splitters (`split_full_range_contexts`,
  `split_ctx_qry_full_range`) replacing the legacy `pool[:8]` Q1-only slice.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..common.model_io import get_vision_encoder_layers, load_hf_task_splits
from ..common.native_ops import quick_gelu_exact


TARGET_LAYER_IDX = 9   # B10 (0-indexed)
PROBE_LAYER_IDX = 10   # B11 first LayerNorm probe


def apply_ln11_intervention(
    B: torch.Tensor,
    effect: torch.Tensor,
    ln11_weight: torch.Tensor,
    ln11_bias: torch.Tensor,
    ln11_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single shared exact LayerNorm intervention interface for Teacher, Student & Distillation.

    Computes Delta = LN11(B + effect) - LN11(B) in FP32 (or FP64 if inputs are FP64).
    NO U0 inversion, NO clamping of negative/zero ln11_weight, NO post-LN amplitude scaling.

    Returns (delta, u0, v_unit, s_norm):
      delta:  [B, T, D] exact functional change LN11(B + effect) - LN11(B)
      u0:     [B, T, D] baseline LN11(B)
      v_unit: [B, T, D] unit Frobenius direction (zero if s_norm == 0)
      s_norm: [B]       exact Frobenius magnitude ||delta||_F
    """
    work_dt = torch.float64 if (B.dtype == torch.float64 or effect.dtype == torch.float64) else torch.float32
    B_f = B.to(dtype=work_dt)
    eff_f = effect.to(dtype=work_dt)
    ln_w = ln11_weight.to(device=B_f.device, dtype=work_dt)
    ln_b = ln11_bias.to(device=B_f.device, dtype=work_dt)
    D = int(B_f.shape[-1])
    u0 = F.layer_norm(B_f, (D,), ln_w, ln_b, float(ln11_eps))
    u1 = F.layer_norm(B_f + eff_f, (D,), ln_w, ln_b, float(ln11_eps))
    delta = u1 - u0
    s = delta.flatten(1).norm(p=2, dim=1)
    eps_v = 1e-12 if work_dt == torch.float64 else 1e-8
    v = torch.where(
        (s > 0.0)[:, None, None],
        delta / (s[:, None, None] + eps_v),
        torch.zeros_like(delta),
    )
    return delta, u0, v, s


@dataclass
class B10ProbeCache:
    """In-memory cache for Stage-2 B10 functional primitive distillation (default FP32)."""

    # Public probe pool (1024 balanced dataset-train images: 0..511 cars, 512..1023 mnist)
    H_1024: torch.Tensor               # [1024, 197, 768] float32 (or bfloat16 if requested)
    B_1024: torch.Tensor               # [1024, 197, 768]
    img_is_cars: torch.Tensor          # [1024] bool
    train_img_ids: np.ndarray          # 704 ids (352 cars + 352 mnist)
    val_img_ids: np.ndarray            # 320 ids (160 cars + 160 mnist)

    # Independent official test-split pool (512 images: 0..255 cars test, 256..511 mnist test)
    H_test: torch.Tensor               # [512, 197, 768]
    B_test: torch.Tensor               # [512, 197, 768]
    test_is_cars: torch.Tensor         # [512] bool

    # Frozen dictionary B10 parameters (on device, fp32)
    r_all: torch.Tensor                # [5504, 768] fp32
    b1_all: torch.Tensor               # [5504] fp32
    w_all: torch.Tensor                # [5504, 768] fp32
    mask_cars: torch.Tensor            # [5504] bool (CPU)
    mask_mnist: torch.Tensor           # [5504] bool (CPU)

    # Frozen B11 LayerNorm probe (fp32, untouched raw weights)
    ln11_weight: torch.Tensor          # [768] fp32
    ln11_bias: torch.Tensor            # [768] fp32
    ln11_eps: float

    # Genuine functional-effect activation records (||Delta_k(x)||_F >= active_thr)
    active_thr: float
    delta_norm_1024: torch.Tensor      # [1024, 5504] fp32 (CPU)
    delta_norm_test: torch.Tensor      # [512, 5504] fp32 (CPU)
    active_mask_1024: torch.Tensor     # [1024, 5504] bool (CPU)
    active_mask_test: torch.Tensor     # [512, 5504] bool (CPU)
    active_rate_cars: np.ndarray       # [5504]
    active_rate_mnist: np.ndarray      # [5504]
    coverage_summary: Dict[str, object]

    # Round-1 selected 1024 unique primitives & strict 3-way split
    selected_atom_ids: np.ndarray      # [1024] global dict ids in B10
    train_pos: np.ndarray              # [768] positions inside selected_atom_ids
    val_pos: np.ndarray                # [128] positions inside selected_atom_ids
    test_unseen_pos: np.ndarray        # [128] positions inside selected_atom_ids

    # Ascending score-sorted quantile-stratified genuine active image pools (Q1 -> Q4)
    atom_train_pool: List[np.ndarray]  # len 1024, each [16..32] ids in train_img_ids
    atom_val_pool: List[np.ndarray]    # len 1024, each [12..32] ids in val_img_ids
    atom_test_pool: List[np.ndarray]   # len 1024, each [16..32] ids in [0..512) of H_test

    # Inverted index for fast shared-query-image episode sampling
    train_img_to_train_pos: Dict[int, List[int]]
    val_img_to_pos: Dict[int, List[int]]

    cache_dtype: str
    build_sec: float


def _stratified_quantile_pick(
    img_ids: np.ndarray,
    scores: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    preserve_score_order: bool = True,
) -> np.ndarray:
    """Pick k images evenly stratified across score quantiles.

    When `preserve_score_order=True`, returns indices ordered ascending by score so
    index `0..L-1` monotonically spans Q1 -> Q4.
    """
    n = int(len(img_ids))
    if n <= k:
        if preserve_score_order:
            order = np.argsort(scores, kind='mergesort')
            return img_ids[order].astype(np.int64)
        out = img_ids.copy().astype(np.int64)
        rng.shuffle(out)
        return out
    order = np.argsort(scores, kind='mergesort')
    sorted_ids = img_ids[order]
    sorted_scores = scores[order]
    edges = np.linspace(0, n, k + 1, dtype=int)
    picked_pos: List[int] = []
    for i in range(k):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            lo = min(lo, n - 1)
            hi = lo + 1
        picked_pos.append(int(rng.integers(lo, hi)))
    picked_pos_arr = np.array(picked_pos, dtype=np.int64)
    if preserve_score_order:
        sub_ord = np.argsort(sorted_scores[picked_pos_arr], kind='mergesort')
        picked_pos_arr = picked_pos_arr[sub_ord]
    return sorted_ids[picked_pos_arr].astype(np.int64)


def split_full_range_contexts(
    pool_sorted: np.ndarray,
    n_uniform: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split an ascending-sorted pool into two disjoint full-range contexts (ctx1, ctx2).

    Interleaves even/odd quantile indices across [0..L-1] so BOTH ctx1 and ctx2 cover
    all 4 quartiles ([2, 2, 2, 2] for n_uniform=8) with zero overlap.
    """
    pool = np.asarray(pool_sorted, dtype=np.int64)
    need = 2 * int(n_uniform)
    L = int(len(pool))
    if L < need:
        raise ValueError(f'Pool too small for disjoint {n_uniform}+{n_uniform} split: L={L} < {need}')
    if L == need:
        idx = np.arange(need, dtype=np.int64)
    else:
        # Partition into 4 quartiles and take need//4 evenly spaced unique indices per quartile
        q_edges = np.linspace(0, L, 5, dtype=int)
        per_q = need // 4
        rem = need % 4
        idx_list: List[int] = []
        for q in range(4):
            q_lo, q_hi = int(q_edges[q]), int(q_edges[q + 1])
            nq = per_q + (1 if q < rem else 0)
            q_len = q_hi - q_lo
            if q_len < nq:
                idx = np.round(np.linspace(0, L - 1, need)).astype(np.int64)
                break
            rel = np.linspace(0, q_len - 1, nq)
            taken: List[int] = []
            for v in rel:
                cand = q_lo + int(round(v))
                while cand in taken and cand + 1 < q_hi:
                    cand += 1
                while cand in taken and cand - 1 >= q_lo:
                    cand -= 1
                taken.append(cand)
            idx_list.extend(sorted(taken))
        else:
            idx = np.array(idx_list, dtype=np.int64)
    assert len(np.unique(idx)) == need, f'Non-unique split indices for L={L}, need={need}'
    ctx1 = pool[idx[0::2]]
    ctx2 = pool[idx[1::2]]
    assert len(set(ctx1.tolist()) & set(ctx2.tolist())) == 0
    return ctx1, ctx2


def split_ctx_qry_full_range(
    pool_sorted: np.ndarray,
    n_ctx: int = 8,
    n_qry: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split an ascending-sorted pool into disjoint full-range (ctx, qry).

    For standard (n_ctx=8, n_qry=4), draws 3 distinct indices from each of the 4 quartiles
    Q1..Q4: 2 into ctx ([2,2,2,2]) and 1 into qry ([1,1,1,1]), strictly disjoint.
    """
    pool = np.asarray(pool_sorted, dtype=np.int64)
    L = int(len(pool))
    need = int(n_ctx) + int(n_qry)
    if L < need:
        raise ValueError(f'Pool too small for full-range ({n_ctx}+{n_qry}) split: L={L} < {need}')
    if (n_ctx % 4 == 0) and (n_qry % 4 == 0):
        c_q = n_ctx // 4
        q_q = n_qry // 4
        q_edges = np.linspace(0, L, 5, dtype=int)
        if all((int(q_edges[q + 1]) - int(q_edges[q])) >= (c_q + q_q) for q in range(4)):
            ctx_idx, qry_idx = [], []
            for q in range(4):
                arr = np.arange(int(q_edges[q]), int(q_edges[q + 1]), dtype=np.int64)
                if rng is not None:
                    pick = rng.choice(arr, size=c_q + q_q, replace=False)
                else:
                    rel = np.linspace(0, len(arr) - 1, c_q + q_q).round().astype(np.int64)
                    # Guarantee uniqueness
                    used_l = []
                    for r in rel:
                        c = int(r)
                        while c in used_l and c + 1 < len(arr):
                            c += 1
                        while c in used_l and c - 1 >= 0:
                            c -= 1
                        used_l.append(c)
                    pick = arr[np.array(sorted(used_l), dtype=np.int64)]
                if rng is not None:
                    ctx_idx.extend(pick[:c_q].tolist())
                    qry_idx.extend(pick[c_q:].tolist())
                else:
                    # Interleave so qry sits inside the quartile instead of at an extreme
                    for pos_i in range(c_q + q_q):
                        if (pos_i % 3 == 1) and len(qry_idx) < (q + 1) * q_q:
                            qry_idx.append(int(pick[pos_i]))
                        elif len(ctx_idx) < (q + 1) * c_q:
                            ctx_idx.append(int(pick[pos_i]))
                        else:
                            qry_idx.append(int(pick[pos_i]))
            ctx = pool[np.array(ctx_idx, dtype=np.int64)]
            qry = pool[np.array(qry_idx, dtype=np.int64)]
            assert len(set(ctx.tolist()) & set(qry.tolist())) == 0
            return ctx, qry
    # Fallback evenly interleaved
    idx = np.round(np.linspace(0, L - 1, need)).astype(np.int64)
    if len(np.unique(idx)) < need:
        idx = np.arange(need, dtype=np.int64)
    qry_sel = np.round(np.linspace(1, need - 2, n_qry)).astype(np.int64) if n_qry > 0 else np.array([], dtype=np.int64)
    q_mask = np.zeros(need, dtype=bool)
    q_mask[qry_sel] = True
    return pool[idx[~q_mask]], pool[idx[q_mask]]


@torch.no_grad()
def _capture_b10_hb(
    base_vision: nn.Module,
    pixels_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
    cache_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    elayers = get_vision_encoder_layers(base_vision)
    H_parts, B_parts = [], []
    in_dt = next(base_vision.parameters()).dtype
    for ch in pixels_cpu.split(batch_size):
        buf: Dict[str, torch.Tensor] = {}
        h1 = elayers[TARGET_LAYER_IDX].layer_norm2.register_forward_hook(
            lambda _m, _i, o: buf.__setitem__('H', o.detach())
        )
        h2 = elayers[TARGET_LAYER_IDX].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__('B', (o[0] if isinstance(o, tuple) else o).detach())
        )
        try:
            base_vision(pixel_values=ch.to(device=device, dtype=in_dt))
        finally:
            h1.remove()
            h2.remove()
        H_parts.append(buf['H'].to(dtype=cache_dtype).cpu())
        B_parts.append(buf['B'].to(dtype=cache_dtype).cpu())
    return torch.cat(H_parts, dim=0).contiguous(), torch.cat(B_parts, dim=0).contiguous()


@torch.no_grad()
def _compute_pos_norm_matrix(
    H_src: torch.Tensor,
    r_all: torch.Tensor,
    b1_all: torch.Tensor,
    device: torch.device,
    chunk_size: int = 64,
) -> torch.Tensor:
    n = int(H_src.shape[0])
    cap = int(r_all.shape[0])
    out = torch.empty((n, cap), dtype=torch.float32)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        h_ch = H_src[i0:i1].to(device=device, dtype=torch.float32)
        a_pos = F.relu(quick_gelu_exact(F.linear(h_ch, r_all, b1_all)))
        out[i0:i1] = a_pos.norm(dim=1).cpu()
    return out


@torch.no_grad()
def _compute_delta_norm_matrix(
    H_src: torch.Tensor,
    B_src: torch.Tensor,
    r_all: torch.Tensor,
    b1_all: torch.Tensor,
    w_all: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    device: torch.device,
    img_chunk: int = 8,
    atom_chunk: int = 64,
) -> torch.Tensor:
    """Compute exact FP32 ||Delta_k(x)||_F matrix [N_img, cap] via vectorized GPU LayerNorm."""
    n = int(H_src.shape[0])
    cap = int(r_all.shape[0])
    D = int(r_all.shape[1])
    out = torch.empty((n, cap), dtype=torch.float32)
    for i0 in range(0, n, img_chunk):
        i1 = min(n, i0 + img_chunk)
        Hi = H_src[i0:i1].to(device=device, dtype=torch.float32)
        Bi = B_src[i0:i1].to(device=device, dtype=torch.float32)
        u0 = F.layer_norm(Bi, (D,), ln_w, ln_b, float(ln_eps))  # [ci, T, D]
        pre_all = F.linear(Hi, r_all, b1_all)
        act_all = quick_gelu_exact(pre_all)  # [ci, T, cap]
        for a0 in range(0, cap, atom_chunk):
            a1 = min(cap, a0 + atom_chunk)
            act_sub = act_all[:, :, a0:a1].permute(0, 2, 1).unsqueeze(-1)  # [ci, ca, T, 1]
            w_sub = w_all[a0:a1].unsqueeze(0).unsqueeze(2)                 # [1, ca, 1, D]
            u1 = F.layer_norm(Bi.unsqueeze(1) + act_sub * w_sub, (D,), ln_w, ln_b, float(ln_eps))
            diff = u1 - u0.unsqueeze(1)
            out[i0:i1, a0:a1] = diff.flatten(2).norm(p=2, dim=2).cpu()
    return out


@torch.no_grad()
def _audit_public_vs_native_functional_fidelity(
    H_pub: torch.Tensor,
    B_pub: torch.Tensor,
    H_nat: torch.Tensor,
    B_nat: torch.Tensor,
    r_all: torch.Tensor,
    b1_all: torch.Tensor,
    w_all: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    atom_ids: np.ndarray,
    active_thr: float,
    device: torch.device,
) -> Dict[str, object]:
    """Compare Public-Insertion Delta vs Native-Expert-Ablation Delta on identical images."""
    from scipy.stats import pearsonr, spearmanr

    n_img = int(H_pub.shape[0])
    n_at = int(len(atom_ids))
    D = int(r_all.shape[1])
    Hp = H_pub.to(device=device, dtype=torch.float32)
    Bp = B_pub.to(device=device, dtype=torch.float32)
    Hn = H_nat.to(device=device, dtype=torch.float32)
    Bn = B_nat.to(device=device, dtype=torch.float32)
    u0_p = F.layer_norm(Bp, (D,), ln_w, ln_b, float(ln_eps))
    u0_n = F.layer_norm(Bn, (D,), ln_w, ln_b, float(ln_eps))

    cos_all, sp_all, sn_all = [], [], []
    n_pw_at = min(32, n_at)
    n_pw_im = min(16, n_img)
    pw_pub, pw_nat = [], []

    for idx_a, aid in enumerate(atom_ids):
        ai = int(aid)
        rk = r_all[ai:ai + 1]
        bk = b1_all[ai:ai + 1]
        wk = w_all[ai:ai + 1]
        ap = quick_gelu_exact(F.linear(Hp, rk, bk))
        an = quick_gelu_exact(F.linear(Hn, rk, bk))
        dp = F.layer_norm(Bp + ap * wk.unsqueeze(1), (D,), ln_w, ln_b, float(ln_eps)) - u0_p
        dn = u0_n - F.layer_norm(Bn - an * wk.unsqueeze(1), (D,), ln_w, ln_b, float(ln_eps))
        sp = dp.flatten(1).norm(p=2, dim=1)
        sn = dn.flatten(1).norm(p=2, dim=1)
        cf = F.cosine_similarity(dp.flatten(1), dn.flatten(1), dim=-1, eps=1e-8)
        cos_all.append(cf.cpu())
        sp_all.append(sp.cpu())
        sn_all.append(sn.cpu())
        if idx_a < n_pw_at:
            pw_pub.append(F.normalize(dp[:n_pw_im].reshape(-1), dim=0, eps=1e-8))
            pw_nat.append(F.normalize(dn[:n_pw_im].reshape(-1), dim=0, eps=1e-8))

    cf_np = torch.cat(cos_all).numpy()
    sp_np = torch.cat(sp_all).numpy()
    sn_np = torch.cat(sn_all).numpy()
    pub_act = sp_np >= float(active_thr)
    nat_act = sn_np >= float(active_thr)
    nat_ge025 = sn_np >= 0.25
    q75 = float(np.quantile(sn_np, 0.75))
    strong = sn_np >= q75
    inter = int((pub_act & nat_act).sum())
    union = int((pub_act | nat_act).sum())
    log_sr = float(pearsonr(np.log(sp_np + 1e-6), np.log(sn_np + 1e-6))[0])
    log_ssp = float(spearmanr(np.log(sp_np + 1e-6), np.log(sn_np + 1e-6))[0])
    Vp = torch.stack(pw_pub, dim=0)
    Vn = torch.stack(pw_nat, dim=0)
    Cp = (Vp @ Vp.T).cpu().numpy()
    Cn = (Vn @ Vn.T).cpu().numpy()
    iu = np.triu_indices(n_pw_at, k=1)
    return {
        'n_atoms': n_at,
        'n_images': n_img,
        'n_pairs': int(len(cf_np)),
        'cos_F_mean_all': round(float(cf_np.mean()), 4),
        'cos_F_median_all': round(float(np.median(cf_np)), 4),
        'cos_F_mean_native_s_ge_025': round(float(cf_np[nat_ge025].mean()), 4) if nat_ge025.any() else None,
        'cos_F_mean_native_top25pct': round(float(cf_np[strong].mean()), 4),
        'active_jaccard_at_thr': round(float(inter / max(union, 1)), 4),
        'log_s_pearson_r': round(log_sr, 4),
        'log_s_spearman_rho': round(log_ssp, 4),
        'pairwise_inter_atom_sim_pearson_r': round(float(pearsonr(Cp[iu], Cn[iu])[0]), 4),
        'pairwise_inter_atom_sim_spearman_rho': round(float(spearmanr(Cp[iu], Cn[iu])[0]), 4),
    }


@torch.no_grad()
def build_b10_probe_cache(
    cfg,
    bundle,
    dictionary,
    device: torch.device,
    *,
    n_probe_per_task: int = 512,
    n_val_probe_per_task: int = 160,
    n_test_per_task: int = 256,
    active_thr: float = 0.15,
    legacy_pos_thr: float = 0.05,
    n_shared_atoms: int = 128,
    n_priv_per_task: int = 448,
    n_shared_val: int = 16,
    n_priv_val_per_task: int = 56,
    n_shared_test_unseen: int = 16,
    n_priv_test_unseen_per_task: int = 56,
    pool_cap: int = 32,
    min_train_imgs: int = 16,
    min_val_imgs: int = 12,
    cache_dtype: torch.dtype = torch.float32,
    native_audit_imgs: int = 128,
    native_audit_atoms: int = 128,
    seed: int = 42,
) -> B10ProbeCache:
    """Capture FP32 B10 (H, B) states, audit native-vs-public fidelity, and build leak-free splits."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    cars_tr, cars_te, _ = load_hf_task_splits('cars', cfg, bundle.image_processor)
    mnist_tr, mnist_te, _ = load_hf_task_splits('mnist', cfg, bundle.image_processor)

    c_tr_idx = rng.choice(len(cars_tr), size=n_probe_per_task, replace=False)
    m_tr_idx = rng.choice(len(mnist_tr), size=n_probe_per_task, replace=False)
    pixels_cars_probe = torch.stack([cars_tr[int(i)][0] for i in c_tr_idx], dim=0)
    pixels_mnist_probe = torch.stack([mnist_tr[int(i)][0] for i in m_tr_idx], dim=0)
    pixels_probe = torch.cat([pixels_cars_probe, pixels_mnist_probe], dim=0)

    c_te_idx = rng.choice(len(cars_te), size=n_test_per_task, replace=False)
    m_te_idx = rng.choice(len(mnist_te), size=n_test_per_task, replace=False)
    pixels_test = torch.stack(
        [cars_te[int(i)][0] for i in c_te_idx] + [mnist_te[int(i)][0] for i in m_te_idx],
        dim=0,
    )

    H_1024, B_1024 = _capture_b10_hb(bundle.base_vision, pixels_probe, device, cache_dtype=cache_dtype)
    H_test, B_test = _capture_b10_hb(bundle.base_vision, pixels_test, device, cache_dtype=cache_dtype)

    ln11 = get_vision_encoder_layers(bundle.base_vision)[PROBE_LAYER_IDX].layer_norm1
    ln11_w = ln11.weight.detach().float().to(device).contiguous()
    ln11_b = ln11.bias.detach().float().to(device).contiguous()
    ln11_eps = float(ln11.eps)

    L9 = dictionary.layers[TARGET_LAYER_IDX]
    r_all = L9.r.detach().float().to(device).contiguous()
    b1_all = L9.b1.detach().float().to(device).contiguous()
    w_all = L9.w.detach().float().to(device).contiguous()
    mask_cars = L9.mask_matrix[L9.task_id('cars')].detach().bool().cpu()
    mask_mnist = L9.mask_matrix[L9.task_id('mnist')].detach().bool().cpu()
    cap = int(L9.capacity)

    # Exact FP32 functional intervention norm matrices ||Delta_k(x)||_F
    delta_norm_1024 = _compute_delta_norm_matrix(
        H_1024, B_1024, r_all, b1_all, w_all, ln11_w, ln11_b, ln11_eps, device
    )
    delta_norm_test = _compute_delta_norm_matrix(
        H_test, B_test, r_all, b1_all, w_all, ln11_w, ln11_b, ln11_eps, device
    )
    active_mask_1024 = delta_norm_1024 >= float(active_thr)
    active_mask_test = delta_norm_test >= float(active_thr)

    # Compare against legacy positive-gate criterion (||ReLU(a_k)||_2 > 0.05) for audit logging only
    pos_norm_1024 = _compute_pos_norm_matrix(H_1024, r_all, b1_all, device)
    legacy_sil = pos_norm_1024 <= float(legacy_pos_thr)
    legacy_act = ~legacy_sil
    dn_np = delta_norm_1024.numpy()
    ls_np = legacy_sil.numpy()
    la_np = legacy_act.numpy()
    legacy_criterion_audit = {
        'legacy_silent_frac': round(float(ls_np.mean()), 4),
        'legacy_silent_but_delta_ge_thr_frac': round(float((dn_np[ls_np] >= active_thr).mean()), 4) if ls_np.any() else 0.0,
        'legacy_silent_delta_p90': round(float(np.quantile(dn_np[ls_np], 0.90)), 4) if ls_np.any() else 0.0,
        'legacy_active_but_delta_lt_thr_frac': round(float((dn_np[la_np] < active_thr).mean()), 4) if la_np.any() else 0.0,
        'new_active_frac': round(float(active_mask_1024.float().mean().item()), 4),
    }
    del pos_norm_1024, legacy_sil, legacy_act

    # Native expert functional fidelity audit (Public Insertion vs Native Expert Ablation)
    n_nat_i = min(int(native_audit_imgs), n_probe_per_task)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'cars') as vm_cars:
        H_cars_nat, B_cars_nat = _capture_b10_hb(vm_cars, pixels_cars_probe[:n_nat_i], device, cache_dtype=torch.float32)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'mnist') as vm_mnist:
        H_mnist_nat, B_mnist_nat = _capture_b10_hb(vm_mnist, pixels_mnist_probe[:n_nat_i], device, cache_dtype=torch.float32)
    cars_aud_ids = rng.choice(np.nonzero(mask_cars.numpy())[0], size=min(native_audit_atoms, int(mask_cars.sum())), replace=False)
    mnist_aud_ids = rng.choice(np.nonzero(mask_mnist.numpy())[0], size=min(native_audit_atoms, int(mask_mnist.sum())), replace=False)
    pub_vs_nat_fidelity = {
        'cars': _audit_public_vs_native_functional_fidelity(
            H_1024[:n_nat_i], B_1024[:n_nat_i], H_cars_nat, B_cars_nat,
            r_all, b1_all, w_all, ln11_w, ln11_b, ln11_eps, cars_aud_ids, active_thr, device,
        ),
        'mnist': _audit_public_vs_native_functional_fidelity(
            H_1024[n_probe_per_task:n_probe_per_task + n_nat_i],
            B_1024[n_probe_per_task:n_probe_per_task + n_nat_i],
            H_mnist_nat, B_mnist_nat,
            r_all, b1_all, w_all, ln11_w, ln11_b, ln11_eps, mnist_aud_ids, active_thr, device,
        ),
    }
    del H_cars_nat, B_cars_nat, H_mnist_nat, B_mnist_nat

    # Strict 3-way image split: train 704 (352+352), val 320 (160+160), test 512 (256+256 official test)
    n_total_probe = 2 * n_probe_per_task
    img_is_cars = torch.zeros(n_total_probe, dtype=torch.bool)
    img_is_cars[:n_probe_per_task] = True
    test_is_cars = torch.zeros(2 * n_test_per_task, dtype=torch.bool)
    test_is_cars[:n_test_per_task] = True

    n_tr_each = n_probe_per_task - n_val_probe_per_task
    train_img_ids = np.concatenate([
        np.arange(0, n_tr_each, dtype=np.int64),
        np.arange(n_probe_per_task, n_probe_per_task + n_tr_each, dtype=np.int64),
    ])
    val_img_ids = np.concatenate([
        np.arange(n_tr_each, n_probe_per_task, dtype=np.int64),
        np.arange(n_probe_per_task + n_tr_each, n_total_probe, dtype=np.int64),
    ])
    test_img_ids = np.arange(2 * n_test_per_task, dtype=np.int64)

    cnt_all = active_mask_1024.sum(dim=0).numpy()
    cnt_tr = active_mask_1024[train_img_ids].sum(dim=0).numpy()
    cnt_va = active_mask_1024[val_img_ids].sum(dim=0).numpy()
    active_rate_cars = active_mask_1024[:n_probe_per_task].float().mean(dim=0).numpy()
    active_rate_mnist = active_mask_1024[n_probe_per_task:].float().mean(dim=0).numpy()

    # ZERO H_test leakage into primitive selection!
    eligible = (cnt_tr >= int(min_train_imgs)) & (cnt_va >= int(min_val_imgs))
    shared_pool = np.nonzero((mask_cars & mask_mnist).numpy() & eligible)[0]
    cars_priv_pool = np.nonzero((mask_cars & ~mask_mnist).numpy() & eligible)[0]
    mnist_priv_pool = np.nonzero((~mask_cars & mask_mnist).numpy() & eligible)[0]

    assert len(shared_pool) >= n_shared_atoms, f'Only {len(shared_pool)} eligible shared atoms (thr={active_thr})'
    assert len(cars_priv_pool) >= n_priv_per_task, f'Only {len(cars_priv_pool)} eligible cars-private atoms (thr={active_thr})'
    assert len(mnist_priv_pool) >= n_priv_per_task, f'Only {len(mnist_priv_pool)} eligible mnist-private atoms (thr={active_thr})'

    def _pick_stratified_atoms(pool: np.ndarray, k: int) -> np.ndarray:
        rates = 0.5 * (active_rate_cars[pool] + active_rate_mnist[pool])
        return _stratified_quantile_pick(pool, rates, k, rng, preserve_score_order=False)

    sel_sh = _pick_stratified_atoms(shared_pool, n_shared_atoms)
    sel_cp = _pick_stratified_atoms(cars_priv_pool, n_priv_per_task)
    sel_mp = _pick_stratified_atoms(mnist_priv_pool, n_priv_per_task)
    selected_atom_ids = np.concatenate([sel_sh, sel_cp, sel_mp]).astype(np.int64)
    assert len(np.unique(selected_atom_ids)) == len(selected_atom_ids)

    # Strict 3-way primitive split: train 768 / val 128 / test_unseen 128
    sh_perm = rng.permutation(len(sel_sh))
    cp_perm = rng.permutation(len(sel_cp)) + len(sel_sh)
    mp_perm = rng.permutation(len(sel_mp)) + len(sel_sh) + len(sel_cp)

    val_pos = np.sort(np.concatenate([
        sh_perm[:n_shared_val],
        cp_perm[:n_priv_val_per_task],
        mp_perm[:n_priv_val_per_task],
    ])).astype(np.int64)
    test_unseen_pos = np.sort(np.concatenate([
        sh_perm[n_shared_val:n_shared_val + n_shared_test_unseen],
        cp_perm[n_priv_val_per_task:n_priv_val_per_task + n_priv_test_unseen_per_task],
        mp_perm[n_priv_val_per_task:n_priv_val_per_task + n_priv_test_unseen_per_task],
    ])).astype(np.int64)
    used_set = set(val_pos.tolist()) | set(test_unseen_pos.tolist())
    train_pos = np.array([i for i in range(len(selected_atom_ids)) if i not in used_set], dtype=np.int64)

    assert len(set(train_pos) & set(val_pos)) == 0
    assert len(set(train_pos) & set(test_unseen_pos)) == 0
    assert len(set(val_pos) & set(test_unseen_pos)) == 0

    # Ascending ||Delta||_F-sorted quantile-stratified active image pools (Q1 -> Q4)
    atom_train_pool: List[np.ndarray] = []
    atom_val_pool: List[np.ndarray] = []
    atom_test_pool: List[np.ndarray] = []
    am_np = active_mask_1024.numpy()
    am_te_np = active_mask_test.numpy()
    dn_te_np = delta_norm_test.numpy()
    test_atoms_below_16 = 0

    for aid in selected_atom_ids:
        ai = int(aid)
        tr_act = train_img_ids[am_np[train_img_ids, ai]]
        va_act = val_img_ids[am_np[val_img_ids, ai]]
        te_act = test_img_ids[am_te_np[test_img_ids, ai]]
        if len(te_act) < 16:
            test_atoms_below_16 += 1
            te_cand = test_img_ids[dn_te_np[:, ai] > 1e-4]
            if len(te_cand) < 16:
                te_cand = test_img_ids[np.argsort(dn_te_np[:, ai])[-16:]]
            te_act = te_cand
        atom_train_pool.append(
            _stratified_quantile_pick(tr_act, dn_np[tr_act, ai], min(pool_cap, len(tr_act)), rng, preserve_score_order=True)
        )
        atom_val_pool.append(
            _stratified_quantile_pick(va_act, dn_np[va_act, ai], min(pool_cap, len(va_act)), rng, preserve_score_order=True)
        )
        atom_test_pool.append(
            _stratified_quantile_pick(te_act, dn_te_np[te_act, ai], min(pool_cap, len(te_act)), rng, preserve_score_order=True)
        )

    train_img_to_train_pos: Dict[int, List[int]] = {}
    for pos in train_pos:
        p_int = int(pos)
        for img_id in atom_train_pool[p_int]:
            train_img_to_train_pos.setdefault(int(img_id), []).append(p_int)

    val_img_to_pos: Dict[int, List[int]] = {}
    for pos in val_pos:
        p_int = int(pos)
        for img_id in atom_val_pool[p_int]:
            val_img_to_pos.setdefault(int(img_id), []).append(p_int)

    elem_bytes = 4 if cache_dtype == torch.float32 else 2
    coverage_summary = {
        'b10_total_dictionary_atoms': cap,
        'cars_expert_atoms': int(mask_cars.sum()),
        'mnist_expert_atoms': int(mask_mnist.sum()),
        'stage1_shared_atoms': int((mask_cars & mask_mnist).sum()),
        'cache_dtype': str(cache_dtype).replace('torch.', ''),
        'active_criterion': f'||LN11(B + f_k(H)) - LN11(B)||_F >= {active_thr}',
        'selection_uses_test_set': False,
        'legacy_pos_criterion_audit': legacy_criterion_audit,
        'public_vs_native_functional_fidelity': pub_vs_nat_fidelity,
        'ln11_weight_stats': {
            'min': float(ln11_w.min().item()),
            'max': float(ln11_w.max().item()),
            'neg_count': int((ln11_w < 0).sum().item()),
            'abs_lt_1e-3_count': int((ln11_w.abs() < 1e-3).sum().item()),
        },
        'atoms_eligible_tr_va_only': int(eligible.sum()),
        'test_atoms_below_16_active': int(test_atoms_below_16),
        'min_active_in_1024': int(cnt_all.min()),
        'median_active_in_1024': int(np.median(cnt_all)),
        'max_active_in_1024': int(cnt_all.max()),
        'selected_total': int(len(selected_atom_ids)),
        'selected_shared': int(len(sel_sh)),
        'selected_cars_private': int(len(sel_cp)),
        'selected_mnist_private': int(len(sel_mp)),
        'train_atoms': int(len(train_pos)),
        'val_atoms': int(len(val_pos)),
        'test_unseen_atoms': int(len(test_unseen_pos)),
        'train_probe_images': int(len(train_img_ids)),
        'val_probe_images': int(len(val_img_ids)),
        'test_official_images': int(len(test_img_ids)),
        'cache_bytes_mb': {
            'H_1024': round(H_1024.numel() * elem_bytes / (1024 * 1024), 2),
            'B_1024': round(B_1024.numel() * elem_bytes / (1024 * 1024), 2),
            'H_test': round(H_test.numel() * elem_bytes / (1024 * 1024), 2),
            'B_test': round(B_test.numel() * elem_bytes / (1024 * 1024), 2),
        },
    }

    H_1024 = H_1024.to(device=device, dtype=cache_dtype).contiguous()
    B_1024 = B_1024.to(device=device, dtype=cache_dtype).contiguous()
    H_test = H_test.to(device=device, dtype=cache_dtype).contiguous()
    B_test = B_test.to(device=device, dtype=cache_dtype).contiguous()

    return B10ProbeCache(
        H_1024=H_1024, B_1024=B_1024, img_is_cars=img_is_cars,
        train_img_ids=train_img_ids, val_img_ids=val_img_ids,
        H_test=H_test, B_test=B_test, test_is_cars=test_is_cars,
        r_all=r_all, b1_all=b1_all, w_all=w_all,
        mask_cars=mask_cars, mask_mnist=mask_mnist,
        ln11_weight=ln11_w, ln11_bias=ln11_b, ln11_eps=ln11_eps,
        active_thr=float(active_thr),
        delta_norm_1024=delta_norm_1024,
        delta_norm_test=delta_norm_test,
        active_mask_1024=active_mask_1024,
        active_mask_test=active_mask_test,
        active_rate_cars=active_rate_cars,
        active_rate_mnist=active_rate_mnist,
        coverage_summary=coverage_summary,
        selected_atom_ids=selected_atom_ids,
        train_pos=train_pos, val_pos=val_pos, test_unseen_pos=test_unseen_pos,
        atom_train_pool=atom_train_pool, atom_val_pool=atom_val_pool, atom_test_pool=atom_test_pool,
        train_img_to_train_pos=train_img_to_train_pos, val_img_to_pos=val_img_to_pos,
        cache_dtype=str(cache_dtype).replace('torch.', ''),
        build_sec=round(time.time() - t0, 2),
    )


@torch.no_grad()
def compute_functional_deltas_single_batch(
    cache: B10ProbeCache,
    img_ids: torch.Tensor,
    atom_ids: torch.Tensor,
    *,
    H_source: Optional[torch.Tensor] = None,
    B_source: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 controlled functional intervention for a batch of single-primitive (img, atom) pairs.

    Returns (H32, B32, U0, V, s, Delta), all FP32, via the single shared `apply_ln11_intervention`.
    """
    dev = cache.r_all.device
    aid_dev = atom_ids.to(dev, dtype=torch.long)
    H_src = cache.H_1024 if H_source is None else H_source
    B_src = cache.B_1024 if B_source is None else B_source
    img_idx = img_ids.to(H_src.device, dtype=torch.long)
    H32 = H_src.index_select(0, img_idx).to(device=dev, dtype=torch.float32)
    B32 = B_src.index_select(0, img_idx).to(device=dev, dtype=torch.float32)
    r_k = cache.r_all.index_select(0, aid_dev)
    b_k = cache.b1_all.index_select(0, aid_dev)
    w_k = cache.w_all.index_select(0, aid_dev)

    a_k = quick_gelu_exact(torch.einsum('btd,bd->bt', H32, r_k) + b_k.unsqueeze(1))
    effect = a_k.unsqueeze(-1) * w_k.unsqueeze(1)
    Delta, U0, V, s = apply_ln11_intervention(B32, effect, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
    return H32, B32, U0, V, s, Delta


def compute_group_functional_delta(
    H32: torch.Tensor,
    B32: torch.Tensor,
    r_g: torch.Tensor,
    b_g: torch.Tensor,
    w_g: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified differentiable observation interface for micro-cluster g (also works for |g|=1)."""
    act = quick_gelu_exact(F.linear(H32, r_g, b_g))
    effect = F.linear(act, w_g.t())
    Delta, U0, _v, s = apply_ln11_intervention(B32, effect, ln_w, ln_b, ln_eps)
    return Delta, U0, s


def compute_expert_masked_group_delta(
    H32: torch.Tensor,
    B32: torch.Tensor,
    img_is_cars: torch.Tensor,
    r_g: torch.Tensor,
    b_g: torch.Tensor,
    w_g: torch.Tensor,
    in_cars_g: torch.Tensor,
    in_mnist_g: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact expert-membership-masked group delta (0.0 contribution for non-member atoms)."""
    ic_img = img_is_cars.to(device=H32.device, dtype=torch.bool).unsqueeze(1)   # [B, 1]
    ic_atom = in_cars_g.to(device=H32.device, dtype=torch.bool).unsqueeze(0)    # [1, K]
    im_atom = in_mnist_g.to(device=H32.device, dtype=torch.bool).unsqueeze(0)   # [1, K]
    gate_mask = ((ic_img & ic_atom) | ((~ic_img) & im_atom)).to(dtype=H32.dtype)  # [B, K]
    act = quick_gelu_exact(F.linear(H32, r_g, b_g)) * gate_mask.unsqueeze(1)
    effect = F.linear(act, w_g.t())
    Delta, U0, _v, s = apply_ln11_intervention(B32, effect, ln_w, ln_b, ln_eps)
    return Delta, U0, s


def sample_shared_query_np_step(
    cache: B10ProbeCache,
    atom_positions: Sequence[int],
    *,
    episodes_per_step: int = 16,
    n_ctx: int = 8,
    n_qry: int = 4,
    anchors: int = 4,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a Spherical Neural Process batch sharing query images across distinct primitives."""
    per_anchor = max(1, int(episodes_per_step) // max(int(anchors), 1))
    valid_pos_set = set(int(p) for p in atom_positions)
    candidate_imgs = [
        img_id for img_id, plist in cache.train_img_to_train_pos.items()
        if len(plist) >= per_anchor
    ]
    chosen_entries: List[Tuple[int, int]] = []
    used_pos: set[int] = set()

    if len(candidate_imgs) >= anchors and all(int(p) in cache.train_pos for p in list(atom_positions)[:8]):
        rng.shuffle(candidate_imgs)
        for img_id in candidate_imgs:
            avail = [p for p in cache.train_img_to_train_pos[img_id] if p in valid_pos_set and p not in used_pos]
            if len(avail) < per_anchor:
                continue
            pick_p = rng.choice(avail, size=per_anchor, replace=False)
            for p in pick_p:
                chosen_entries.append((int(p), int(img_id)))
                used_pos.add(int(p))
            if len(chosen_entries) >= episodes_per_step:
                break

    if len(chosen_entries) < episodes_per_step:
        rem = [int(p) for p in atom_positions if int(p) not in used_pos]
        rng.shuffle(rem)
        for p in rem[:episodes_per_step - len(chosen_entries)]:
            pool = cache.atom_train_pool[p]
            chosen_entries.append((p, int(pool[int(rng.integers(0, len(pool)))])))

    chosen_entries = chosen_entries[:episodes_per_step]
    B = len(chosen_entries)
    ctx_imgs = np.empty((B, n_ctx), dtype=np.int64)
    qry_imgs = np.empty((B, n_qry), dtype=np.int64)
    atom_ids = np.empty((B,), dtype=np.int64)

    for i, (pos, anchor_img) in enumerate(chosen_entries):
        pool = cache.atom_train_pool[pos]
        other = pool[pool != anchor_img]
        if len(other) < n_ctx + n_qry - 1:
            full_act = cache.train_img_ids[cache.active_mask_1024[cache.train_img_ids, cache.selected_atom_ids[pos]].numpy()]
            other = full_act[full_act != anchor_img]
        perm = rng.permutation(other)
        q_rest = perm[:n_qry - 1]
        c_sel = perm[n_qry - 1:n_qry - 1 + n_ctx]
        qry_imgs[i, 0] = anchor_img
        qry_imgs[i, 1:] = q_rest
        ctx_imgs[i] = c_sel
        atom_ids[i] = int(cache.selected_atom_ids[pos])
        assert len(set(ctx_imgs[i].tolist()) & set(qry_imgs[i].tolist())) == 0

    return ctx_imgs, qry_imgs, atom_ids


@torch.no_grad()
def audit_b11_attention_propagation(
    cache: B10ProbeCache,
    base_vision: nn.Module,
    *,
    n_atoms: int = 24,
    n_images: int = 4,
    seed: int = 777,
) -> Dict[str, object]:
    """Compare pairwise functional cosines under LN11-only probe vs full B11 block (incl. Self-Attn)."""
    from scipy.stats import pearsonr, spearmanr

    dev = cache.r_all.device
    rng = np.random.default_rng(seed)
    b11_block = get_vision_encoder_layers(base_vision)[PROBE_LAYER_IDX]

    img_ids = rng.choice(cache.val_img_ids, size=min(n_images, len(cache.val_img_ids)), replace=False)
    img_t = torch.from_numpy(img_ids).to(device=cache.H_1024.device, dtype=torch.long)
    H_s = cache.H_1024.index_select(0, img_t).to(device=dev, dtype=torch.float32)
    B_s = cache.B_1024.index_select(0, img_t).to(device=dev, dtype=torch.float32)
    out0_raw = b11_block(B_s, None, None)
    out0 = out0_raw[0] if isinstance(out0_raw, tuple) else out0_raw

    atom_pick = rng.choice(cache.selected_atom_ids, size=min(n_atoms, len(cache.selected_atom_ids)), replace=False)
    v_ln_list, v_b11_list = [], []
    for aid in atom_pick:
        ai = int(aid)
        ak = quick_gelu_exact(F.linear(H_s, cache.r_all[ai:ai + 1], cache.b1_all[ai:ai + 1]))
        eff = ak * cache.w_all[ai][None, None, :]
        d_ln, _, _, _ = apply_ln11_intervention(B_s, eff, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
        out1_raw = b11_block(B_s + eff, None, None)
        out1 = out1_raw[0] if isinstance(out1_raw, tuple) else out1_raw
        d_b11 = (out1 - out0).reshape(-1)
        v_ln_list.append(F.normalize(d_ln.reshape(-1), dim=0, eps=1e-12))
        v_b11_list.append(F.normalize(d_b11, dim=0, eps=1e-12))

    V_ln = torch.stack(v_ln_list, dim=0)
    V_b11 = torch.stack(v_b11_list, dim=0)
    C_ln = (V_ln @ V_ln.T).cpu().numpy()
    C_b11 = (V_b11 @ V_b11.T).cpu().numpy()
    iu = np.triu_indices(len(atom_pick), k=1)
    x_ln, y_b11 = C_ln[iu], C_b11[iu]
    pr, pp = pearsonr(x_ln, y_b11)
    sr, sp = spearmanr(x_ln, y_b11)
    return {
        'n_atoms': int(len(atom_pick)),
        'n_images': int(len(img_ids)),
        'n_pairs': int(len(x_ln)),
        'pearson_r': float(pr),
        'pearson_p': float(pp),
        'spearman_rho': float(sr),
        'spearman_p': float(sp),
        'mean_ln11_pair_cos': float(x_ln.mean()),
        'mean_full_b11_pair_cos': float(y_b11.mean()),
    }


@dataclass
class B10NativeAblationCache:
    """True native-expert-state ablation cache for Stage-2 v2 closed-loop functional learning.

    For expert e in {cars, mnist} and member primitive k:
        B_{e,-k}(x) = B_e(x) - f_k(H_e(x))
        Delta_{e,k}(x) = LN_shared(B_e(x)) - LN_shared(B_{e,-k}(x))
    """

    # Native expert probe states (0..511 cars expert, 512..1023 mnist expert)
    H_1024: torch.Tensor               # [1024, 197, 768] fp32
    B_1024: torch.Tensor               # [1024, 197, 768] fp32
    img_is_cars: torch.Tensor          # [1024] bool (CPU)
    train_img_ids: np.ndarray          # 704 ids (352 cars + 352 mnist)
    val_img_ids: np.ndarray            # 320 ids (160 cars + 160 mnist)

    # Independent official test-split native expert states (0..255 cars, 256..511 mnist)
    H_test: torch.Tensor               # [512, 197, 768] fp32
    B_test: torch.Tensor               # [512, 197, 768] fp32
    test_is_cars: torch.Tensor         # [512] bool (CPU)

    # Frozen Stage-1 dictionary B10 parameters (on device, fp32)
    r_all: torch.Tensor                # [5504, 768] fp32
    b1_all: torch.Tensor               # [5504] fp32
    w_all: torch.Tensor                # [5504, 768] fp32
    mask_cars: torch.Tensor            # [5504] bool (CPU)
    mask_mnist: torch.Tensor           # [5504] bool (CPU)

    # Single shared frozen B11 LayerNorm probe (fp32, untouched raw weights)
    ln11_weight: torch.Tensor          # [768] fp32
    ln11_bias: torch.Tensor            # [768] fp32
    ln11_eps: float

    # Exact native-ablation functional effect norms (0.0 on non-member expert states)
    active_thr: float
    delta_norm_1024: torch.Tensor      # [1024, 5504] fp32 (CPU)
    delta_norm_test: torch.Tensor      # [512, 5504] fp32 (CPU)
    active_mask_1024: torch.Tensor     # [1024, 5504] bool (CPU)
    active_mask_test: torch.Tensor     # [512, 5504] bool (CPU)
    coverage_summary: Dict[str, object]

    # Large-coverage selected atoms & leak-free 3-way split
    selected_atom_ids: np.ndarray      # [N_sel] global dict ids
    atom_kind: np.ndarray              # [N_sel] 0=shared_bilingual, 1=shared_uni, 2=cars_priv, 3=mnist_priv
    train_pos: np.ndarray
    val_pos: np.ndarray
    test_unseen_pos: np.ndarray

    # Bilingual shared atom subsets (positions inside selected_atom_ids)
    shared_bi_train_pos: np.ndarray
    shared_bi_val_pos: np.ndarray
    shared_bi_test_unseen_pos: np.ndarray

    # Ascending ||Delta||_F-sorted Q1..Q4 genuine active image pools
    atom_train_pool: List[np.ndarray]
    atom_val_pool: List[np.ndarray]
    atom_test_pool: List[np.ndarray]

    # Separate Cars vs MNIST pools for bilingual shared atoms (keyed by pos inside selected_atom_ids)
    shared_cars_train_pool: Dict[int, np.ndarray]
    shared_mnist_train_pool: Dict[int, np.ndarray]
    shared_cars_val_pool: Dict[int, np.ndarray]
    shared_mnist_val_pool: Dict[int, np.ndarray]
    shared_cars_test_pool: Dict[int, np.ndarray]
    shared_mnist_test_pool: Dict[int, np.ndarray]

    # Inverted co-active index (ONLY genuinely active train primitives on each train image)
    train_img_to_train_pos: Dict[int, List[int]]
    val_img_to_pos: Dict[int, List[int]]

    cache_dtype: str
    build_sec: float


@torch.no_grad()
def _compute_native_ablation_norm_matrix(
    H_src: torch.Tensor,
    B_src: torch.Tensor,
    img_is_cars: torch.Tensor,
    r_all: torch.Tensor,
    b1_all: torch.Tensor,
    w_all: torch.Tensor,
    mask_cars: torch.Tensor,
    mask_mnist: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    device: torch.device,
    img_chunk: int = 8,
    atom_chunk: int = 64,
) -> torch.Tensor:
    """Compute exact FP32 native ablation ||LN(B_e) - LN(B_e - f_k(H_e))||_F [N_img, cap].

    Strictly zeros non-member (img, atom) pairs according to expert membership mask.
    """
    n = int(H_src.shape[0])
    cap = int(r_all.shape[0])
    D = int(r_all.shape[1])
    out = torch.zeros((n, cap), dtype=torch.float32)
    mc_dev = mask_cars.to(device=device, dtype=torch.bool)
    mm_dev = mask_mnist.to(device=device, dtype=torch.bool)
    ic_cpu = img_is_cars.to(dtype=torch.bool).cpu()
    for i0 in range(0, n, img_chunk):
        i1 = min(n, i0 + img_chunk)
        Hi = H_src[i0:i1].to(device=device, dtype=torch.float32)
        Bi = B_src[i0:i1].to(device=device, dtype=torch.float32)
        ic_i = ic_cpu[i0:i1].to(device=device).unsqueeze(1)  # [ci, 1]
        u0 = F.layer_norm(Bi, (D,), ln_w, ln_b, float(ln_eps))  # [ci, T, D]
        pre_all = F.linear(Hi, r_all, b1_all)
        act_all = quick_gelu_exact(pre_all)  # [ci, T, cap]
        for a0 in range(0, cap, atom_chunk):
            a1 = min(cap, a0 + atom_chunk)
            gate = (ic_i & mc_dev[a0:a1].unsqueeze(0)) | ((~ic_i) & mm_dev[a0:a1].unsqueeze(0))  # [ci, ca]
            act_sub = act_all[:, :, a0:a1].permute(0, 2, 1).unsqueeze(-1)  # [ci, ca, T, 1]
            w_sub = w_all[a0:a1].unsqueeze(0).unsqueeze(2)                 # [1, ca, 1, D]
            b_minus = Bi.unsqueeze(1) - act_sub * w_sub
            u_minus = F.layer_norm(b_minus, (D,), ln_w, ln_b, float(ln_eps))
            diff = u0.unsqueeze(1) - u_minus
            norms = diff.flatten(2).norm(p=2, dim=2) * gate.to(dtype=torch.float32)
            out[i0:i1, a0:a1] = norms.cpu()
    return out


@torch.no_grad()
def compute_native_ablation_deltas_batch(
    cache: B10NativeAblationCache,
    img_ids: torch.Tensor,
    atom_ids: torch.Tensor,
    *,
    H_source: Optional[torch.Tensor] = None,
    B_source: Optional[torch.Tensor] = None,
    is_cars_source: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 native expert ablation for a batch of (img, atom) pairs.

    Returns (H32, B_minus_k, a_true, eff_true, s_norm, Delta):
      - Non-member pairs strictly return a_true=0, eff_true=0, B_minus_k=B_e, Delta=0.
      - Uses `apply_ln11_intervention(B_minus_k, eff_true, ...)` so Student predicting
        `eff_hat == eff_true` on `(H32, B_minus_k)` achieves exact 0.0 interface error.
    """
    dev = cache.r_all.device
    aid_cpu = atom_ids.to(device='cpu', dtype=torch.long)
    aid_dev = aid_cpu.to(device=dev, dtype=torch.long)
    H_src = cache.H_1024 if H_source is None else H_source
    B_src = cache.B_1024 if B_source is None else B_source
    ic_src = cache.img_is_cars if is_cars_source is None else is_cars_source
    img_cpu = img_ids.to(device='cpu', dtype=torch.long)
    img_dev = img_cpu.to(device=H_src.device, dtype=torch.long)

    H32 = H_src.index_select(0, img_dev).to(device=dev, dtype=torch.float32)
    B32 = B_src.index_select(0, img_dev).to(device=dev, dtype=torch.float32)
    r_k = cache.r_all.index_select(0, aid_dev)
    b_k = cache.b1_all.index_select(0, aid_dev)
    w_k = cache.w_all.index_select(0, aid_dev)

    ic_b = ic_src[img_cpu].to(device=dev, dtype=torch.bool)
    mc_b = cache.mask_cars[aid_cpu].to(device=dev, dtype=torch.bool)
    mm_b = cache.mask_mnist[aid_cpu].to(device=dev, dtype=torch.bool)
    member = ((ic_b & mc_b) | ((~ic_b) & mm_b)).to(dtype=torch.float32)

    a_true = quick_gelu_exact(torch.einsum('btd,bd->bt', H32, r_k) + b_k.unsqueeze(1)) * member.unsqueeze(1)
    eff_true = a_true.unsqueeze(-1) * w_k.unsqueeze(1)
    B_minus_k = B32 - eff_true
    Delta, _u_minus, _v, s_norm = apply_ln11_intervention(
        B_minus_k, eff_true, cache.ln11_weight, cache.ln11_bias, cache.ln11_eps
    )
    return H32, B_minus_k, a_true, eff_true, s_norm, Delta


@torch.no_grad()
def build_b10_native_ablation_cache(
    cfg,
    bundle,
    dictionary,
    device: torch.device,
    *,
    n_probe_per_task: int = 512,
    n_val_probe_per_task: int = 160,
    n_test_per_task: int = 256,
    active_thr: float = 0.15,
    max_priv_per_task: int = 1024,
    max_shared_atoms: int = 640,
    pool_cap: int = 32,
    min_train_imgs: int = 16,
    min_val_imgs: int = 12,
    min_bi_train_per_task: int = 12,
    min_bi_val_per_task: int = 8,
    min_test_imgs_warn: int = 16,
    cache_dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> B10NativeAblationCache:
    """Build true native-expert-state FP32 B10 ablation cache with zero H_test leakage."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    cars_tr, cars_te, _ = load_hf_task_splits('cars', cfg, bundle.image_processor)
    mnist_tr, mnist_te, _ = load_hf_task_splits('mnist', cfg, bundle.image_processor)

    c_tr_idx = rng.choice(len(cars_tr), size=n_probe_per_task, replace=False)
    m_tr_idx = rng.choice(len(mnist_tr), size=n_probe_per_task, replace=False)
    px_cars_probe = torch.stack([cars_tr[int(i)][0] for i in c_tr_idx], dim=0)
    px_mnist_probe = torch.stack([mnist_tr[int(i)][0] for i in m_tr_idx], dim=0)

    c_te_idx = rng.choice(len(cars_te), size=n_test_per_task, replace=False)
    m_te_idx = rng.choice(len(mnist_te), size=n_test_per_task, replace=False)
    px_cars_test = torch.stack([cars_te[int(i)][0] for i in c_te_idx], dim=0)
    px_mnist_test = torch.stack([mnist_te[int(i)][0] for i in m_te_idx], dim=0)

    # Capture TRUE native expert states under dictionary.bind_to_vision_model
    with dictionary.bind_to_vision_model(bundle.base_vision, 'cars') as vm_cars:
        Hc_p, Bc_p = _capture_b10_hb(vm_cars, px_cars_probe, device, cache_dtype=cache_dtype)
        Hc_t, Bc_t = _capture_b10_hb(vm_cars, px_cars_test, device, cache_dtype=cache_dtype)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'mnist') as vm_mnist:
        Hm_p, Bm_p = _capture_b10_hb(vm_mnist, px_mnist_probe, device, cache_dtype=cache_dtype)
        Hm_t, Bm_t = _capture_b10_hb(vm_mnist, px_mnist_test, device, cache_dtype=cache_dtype)

    H_1024 = torch.cat([Hc_p, Hm_p], dim=0).contiguous()
    B_1024 = torch.cat([Bc_p, Bm_p], dim=0).contiguous()
    H_test = torch.cat([Hc_t, Hm_t], dim=0).contiguous()
    B_test = torch.cat([Bc_t, Bm_t], dim=0).contiguous()
    del Hc_p, Bc_p, Hc_t, Bc_t, Hm_p, Bm_p, Hm_t, Bm_t

    n_total_probe = 2 * n_probe_per_task
    img_is_cars = torch.zeros(n_total_probe, dtype=torch.bool)
    img_is_cars[:n_probe_per_task] = True
    test_is_cars = torch.zeros(2 * n_test_per_task, dtype=torch.bool)
    test_is_cars[:n_test_per_task] = True

    ln11 = get_vision_encoder_layers(bundle.base_vision)[PROBE_LAYER_IDX].layer_norm1
    ln11_w = ln11.weight.detach().float().to(device).contiguous()
    ln11_b = ln11.bias.detach().float().to(device).contiguous()
    ln11_eps = float(ln11.eps)

    L9 = dictionary.layers[TARGET_LAYER_IDX]
    r_all = L9.r.detach().float().to(device).contiguous()
    b1_all = L9.b1.detach().float().to(device).contiguous()
    w_all = L9.w.detach().float().to(device).contiguous()
    mask_cars = L9.mask_matrix[L9.task_id('cars')].detach().bool().cpu()
    mask_mnist = L9.mask_matrix[L9.task_id('mnist')].detach().bool().cpu()
    cap = int(L9.capacity)

    # Exact FP32 native ablation delta norm matrices
    delta_norm_1024 = _compute_native_ablation_norm_matrix(
        H_1024, B_1024, img_is_cars, r_all, b1_all, w_all, mask_cars, mask_mnist,
        ln11_w, ln11_b, ln11_eps, device,
    )
    delta_norm_test = _compute_native_ablation_norm_matrix(
        H_test, B_test, test_is_cars, r_all, b1_all, w_all, mask_cars, mask_mnist,
        ln11_w, ln11_b, ln11_eps, device,
    )
    active_mask_1024 = delta_norm_1024 >= float(active_thr)
    active_mask_test = delta_norm_test >= float(active_thr)

    # Interface identity check between LN(B_e) - LN(B_{e,-k}) and apply_ln11_intervention(B_{e,-k}, eff)
    iface_check_max_abs = 0.0
    for idx_i, aid_i in ((0, int(np.nonzero(mask_cars.numpy())[0][0])),
                         (n_probe_per_task, int(np.nonzero(mask_mnist.numpy())[0][0]))):
        Hi_chk = H_1024[idx_i:idx_i + 1].to(device=device, dtype=torch.float32)
        Bi_chk = B_1024[idx_i:idx_i + 1].to(device=device, dtype=torch.float32)
        ai_chk = quick_gelu_exact(torch.einsum('btd,d->bt', Hi_chk, r_all[aid_i]) + b1_all[aid_i])
        eff_chk = ai_chk.unsqueeze(-1) * w_all[aid_i][None, None, :]
        bm_chk = Bi_chk - eff_chk
        d_api, _, _, _ = apply_ln11_intervention(bm_chk, eff_chk, ln11_w, ln11_b, ln11_eps)
        d_dir = F.layer_norm(Bi_chk, (Bi_chk.shape[-1],), ln11_w, ln11_b, ln11_eps) - F.layer_norm(bm_chk, (Bi_chk.shape[-1],), ln11_w, ln11_b, ln11_eps)
        iface_check_max_abs = max(iface_check_max_abs, float((d_api - d_dir).abs().max().item()))

    # Strict 3-way image split
    n_tr_each = n_probe_per_task - n_val_probe_per_task
    c_tr_ids = np.arange(0, n_tr_each, dtype=np.int64)
    c_va_ids = np.arange(n_tr_each, n_probe_per_task, dtype=np.int64)
    m_tr_ids = np.arange(n_probe_per_task, n_probe_per_task + n_tr_each, dtype=np.int64)
    m_va_ids = np.arange(n_probe_per_task + n_tr_each, n_total_probe, dtype=np.int64)
    train_img_ids = np.concatenate([c_tr_ids, m_tr_ids])
    val_img_ids = np.concatenate([c_va_ids, m_va_ids])
    c_te_ids = np.arange(0, n_test_per_task, dtype=np.int64)
    m_te_ids = np.arange(n_test_per_task, 2 * n_test_per_task, dtype=np.int64)
    test_img_ids = np.arange(2 * n_test_per_task, dtype=np.int64)

    am_np = active_mask_1024.numpy()
    dn_np = delta_norm_1024.numpy()
    am_te_np = active_mask_test.numpy()
    dn_te_np = delta_norm_test.numpy()

    cnt_tr_c = am_np[c_tr_ids].sum(axis=0)
    cnt_va_c = am_np[c_va_ids].sum(axis=0)
    cnt_tr_m = am_np[m_tr_ids].sum(axis=0)
    cnt_va_m = am_np[m_va_ids].sum(axis=0)
    cnt_tr = cnt_tr_c + cnt_tr_m
    cnt_va = cnt_va_c + cnt_va_m

    mc_np = mask_cars.numpy()
    mm_np = mask_mnist.numpy()
    # ZERO H_test leakage into primitive eligibility!
    cp_elig = np.nonzero((mc_np & ~mm_np) & (cnt_tr_c >= min_train_imgs) & (cnt_va_c >= min_val_imgs))[0]
    mp_elig = np.nonzero((~mc_np & mm_np) & (cnt_tr_m >= min_train_imgs) & (cnt_va_m >= min_val_imgs))[0]
    sh_bi_elig = np.nonzero(
        (mc_np & mm_np)
        & (cnt_tr_c >= min_bi_train_per_task) & (cnt_va_c >= min_bi_val_per_task)
        & (cnt_tr_m >= min_bi_train_per_task) & (cnt_va_m >= min_bi_val_per_task)
    )[0]
    sh_bi_set = set(sh_bi_elig.tolist())
    sh_uni_elig = np.array([
        int(i) for i in np.nonzero((mc_np & mm_np) & (cnt_tr >= min_train_imgs) & (cnt_va >= min_val_imgs))[0]
        if int(i) not in sh_bi_set
    ], dtype=np.int64)

    # Also compute threshold sensitivity diagnostic for shared atoms
    sh_all_mask = mc_np & mm_np
    sh_bi_thr_audit = {}
    for thr_a in (0.10, 0.15, 0.20, 0.25):
        m_a = dn_np >= thr_a
        cc_tr = m_a[c_tr_ids].sum(axis=0); cc_va = m_a[c_va_ids].sum(axis=0)
        cm_tr = m_a[m_tr_ids].sum(axis=0); cm_va = m_a[m_va_ids].sum(axis=0)
        n_bi = int((sh_all_mask & (cc_tr >= min_bi_train_per_task) & (cc_va >= min_bi_val_per_task) & (cm_tr >= min_bi_train_per_task) & (cm_va >= min_bi_val_per_task)).sum())
        sh_bi_thr_audit[f'thr_{thr_a:.2f}'] = n_bi

    def _strat_pick(pool: np.ndarray, k: int, scores: np.ndarray) -> np.ndarray:
        if len(pool) <= k:
            return pool.copy().astype(np.int64)
        return _stratified_quantile_pick(pool, scores, k, rng, preserve_score_order=False)

    sel_sh_bi = _strat_pick(
        sh_bi_elig,
        min(max_shared_atoms, len(sh_bi_elig)),
        0.5 * (cnt_tr_c[sh_bi_elig] + cnt_tr_m[sh_bi_elig]).astype(np.float64),
    )
    rem_sh_budget = max(0, max_shared_atoms - len(sel_sh_bi))
    sel_sh_uni = _strat_pick(
        sh_uni_elig,
        min(rem_sh_budget, len(sh_uni_elig)),
        cnt_tr[sh_uni_elig].astype(np.float64),
    )
    sel_cp = _strat_pick(cp_elig, min(max_priv_per_task, len(cp_elig)), cnt_tr_c[cp_elig].astype(np.float64))
    sel_mp = _strat_pick(mp_elig, min(max_priv_per_task, len(mp_elig)), cnt_tr_m[mp_elig].astype(np.float64))

    selected_atom_ids = np.concatenate([sel_sh_bi, sel_sh_uni, sel_cp, sel_mp]).astype(np.int64)
    atom_kind = np.concatenate([
        np.full(len(sel_sh_bi), 0, dtype=np.int64),
        np.full(len(sel_sh_uni), 1, dtype=np.int64),
        np.full(len(sel_cp), 2, dtype=np.int64),
        np.full(len(sel_mp), 3, dtype=np.int64),
    ])
    assert len(np.unique(selected_atom_ids)) == len(selected_atom_ids)

    # Leak-free 75% train / 12.5% val / 12.5% test_unseen split stratified within each kind
    train_l, val_l, un_l = [], [], []
    sh_bi_tr_l, sh_bi_va_l, sh_bi_un_l = [], [], []
    off_k = 0
    for kind_id, arr in ((0, sel_sh_bi), (1, sel_sh_uni), (2, sel_cp), (3, sel_mp)):
        n_k = len(arr)
        if n_k == 0:
            continue
        perm_k = rng.permutation(n_k) + off_k
        off_k += n_k
        n_va_k = max(1, int(round(n_k * 0.125))) if n_k >= 8 else 0
        n_un_k = max(1, int(round(n_k * 0.125))) if n_k >= 8 else 0
        va_k = perm_k[:n_va_k]
        un_k = perm_k[n_va_k:n_va_k + n_un_k]
        tr_k = perm_k[n_va_k + n_un_k:]
        train_l.append(tr_k); val_l.append(va_k); un_l.append(un_k)
        if kind_id == 0:
            sh_bi_tr_l.append(tr_k); sh_bi_va_l.append(va_k); sh_bi_un_l.append(un_k)

    train_pos = np.sort(np.concatenate(train_l)).astype(np.int64)
    val_pos = np.sort(np.concatenate(val_l)).astype(np.int64)
    test_unseen_pos = np.sort(np.concatenate(un_l)).astype(np.int64)
    shared_bi_train_pos = np.sort(np.concatenate(sh_bi_tr_l)).astype(np.int64) if sh_bi_tr_l else np.array([], dtype=np.int64)
    shared_bi_val_pos = np.sort(np.concatenate(sh_bi_va_l)).astype(np.int64) if sh_bi_va_l else np.array([], dtype=np.int64)
    shared_bi_test_unseen_pos = np.sort(np.concatenate(sh_bi_un_l)).astype(np.int64) if sh_bi_un_l else np.array([], dtype=np.int64)
    assert len(set(train_pos) & set(val_pos)) == 0
    assert len(set(train_pos) & set(test_unseen_pos)) == 0
    assert len(set(val_pos) & set(test_unseen_pos)) == 0

    def _make_pool(cand_ids: np.ndarray, dn_mat: np.ndarray, ai: int, fallback_ids: np.ndarray) -> np.ndarray:
        if len(cand_ids) < 12:
            fb_pos = fallback_ids[dn_mat[fallback_ids, ai] > 1e-4]
            if len(fb_pos) < 12:
                fb_pos = fallback_ids[np.argsort(dn_mat[fallback_ids, ai])[-min(16, len(fallback_ids)):]]
            cand_ids = fb_pos
        return _stratified_quantile_pick(
            cand_ids, dn_mat[cand_ids, ai], min(pool_cap, len(cand_ids)), rng, preserve_score_order=True
        )

    atom_train_pool: List[np.ndarray] = []
    atom_val_pool: List[np.ndarray] = []
    atom_test_pool: List[np.ndarray] = []
    sh_c_tr: Dict[int, np.ndarray] = {}
    sh_m_tr: Dict[int, np.ndarray] = {}
    sh_c_va: Dict[int, np.ndarray] = {}
    sh_m_va: Dict[int, np.ndarray] = {}
    sh_c_te: Dict[int, np.ndarray] = {}
    sh_m_te: Dict[int, np.ndarray] = {}
    test_below_16 = 0

    for pos, aid in enumerate(selected_atom_ids):
        ai = int(aid)
        kind = int(atom_kind[pos])
        if kind == 2:
            fb_tr, fb_va, fb_te = c_tr_ids, c_va_ids, c_te_ids
        elif kind == 3:
            fb_tr, fb_va, fb_te = m_tr_ids, m_va_ids, m_te_ids
        else:
            fb_tr, fb_va, fb_te = train_img_ids, val_img_ids, test_img_ids

        tr_act = fb_tr[am_np[fb_tr, ai]]
        va_act = fb_va[am_np[fb_va, ai]]
        te_act = fb_te[am_te_np[fb_te, ai]]
        if len(te_act) < min_test_imgs_warn:
            test_below_16 += 1
        atom_train_pool.append(_make_pool(tr_act, dn_np, ai, fb_tr))
        atom_val_pool.append(_make_pool(va_act, dn_np, ai, fb_va))
        atom_test_pool.append(_make_pool(te_act, dn_te_np, ai, fb_te))

        if kind == 0:
            sh_c_tr[pos] = _make_pool(c_tr_ids[am_np[c_tr_ids, ai]], dn_np, ai, c_tr_ids)
            sh_m_tr[pos] = _make_pool(m_tr_ids[am_np[m_tr_ids, ai]], dn_np, ai, m_tr_ids)
            sh_c_va[pos] = _make_pool(c_va_ids[am_np[c_va_ids, ai]], dn_np, ai, c_va_ids)
            sh_m_va[pos] = _make_pool(m_va_ids[am_np[m_va_ids, ai]], dn_np, ai, m_va_ids)
            sh_c_te[pos] = _make_pool(c_te_ids[am_te_np[c_te_ids, ai]], dn_te_np, ai, c_te_ids)
            sh_m_te[pos] = _make_pool(m_te_ids[am_te_np[m_te_ids, ai]], dn_te_np, ai, m_te_ids)

    # Inverted index using FULL active masks on train_img_ids restricted to selected train_pos
    train_img_to_train_pos: Dict[int, List[int]] = {}
    tr_sel_aids = selected_atom_ids[train_pos]
    for img_id in train_img_ids:
        ii = int(img_id)
        act_local = np.nonzero(am_np[ii, tr_sel_aids])[0]
        if len(act_local) > 0:
            train_img_to_train_pos[ii] = [int(train_pos[j]) for j in act_local]

    val_img_to_pos: Dict[int, List[int]] = {}
    va_sel_aids = selected_atom_ids[val_pos]
    for img_id in val_img_ids:
        ii = int(img_id)
        act_local = np.nonzero(am_np[ii, va_sel_aids])[0]
        if len(act_local) > 0:
            val_img_to_pos[ii] = [int(val_pos[j]) for j in act_local]

    # Native B10 parameter distribution summary (reference only, never passed to Encoder)
    r_norms = r_all.norm(dim=-1).cpu().numpy()
    w_norms = w_all.norm(dim=-1).cpu().numpy()
    b_vals = b1_all.cpu().numpy()
    coverage_summary = {
        'mode': 'native_expert_ablation',
        'b10_total_dictionary_atoms': cap,
        'cars_expert_atoms': int(mask_cars.sum()),
        'mnist_expert_atoms': int(mask_mnist.sum()),
        'stage1_shared_atoms': int((mask_cars & mask_mnist).sum()),
        'cache_dtype': str(cache_dtype).replace('torch.', ''),
        'active_thr': float(active_thr),
        'active_criterion': f'||LN_shared(B_e) - LN_shared(B_e - f_k(H_e))||_F >= {active_thr} (expert-masked)',
        'selection_uses_test_set': False,
        'interface_identity_max_abs_diff': iface_check_max_abs,
        'shared_bilingual_threshold_audit': sh_bi_thr_audit,
        'eligible_counts': {
            'shared_bilingual': int(len(sh_bi_elig)),
            'shared_unilingual': int(len(sh_uni_elig)),
            'cars_private': int(len(cp_elig)),
            'mnist_private': int(len(mp_elig)),
        },
        'selected_counts': {
            'total': int(len(selected_atom_ids)),
            'shared_bilingual': int(len(sel_sh_bi)),
            'shared_unilingual': int(len(sel_sh_uni)),
            'cars_private': int(len(sel_cp)),
            'mnist_private': int(len(sel_mp)),
        },
        'split_counts': {
            'train_atoms': int(len(train_pos)),
            'val_atoms': int(len(val_pos)),
            'test_unseen_atoms': int(len(test_unseen_pos)),
            'shared_bi_train': int(len(shared_bi_train_pos)),
            'shared_bi_val': int(len(shared_bi_val_pos)),
            'shared_bi_test_unseen': int(len(shared_bi_test_unseen_pos)),
        },
        'test_atoms_below_16_active': int(test_below_16),
        'b10_rw_reference_medians': {
            'r_norm_p10_50_90': [round(float(x), 4) for x in np.quantile(r_norms, [0.1, 0.5, 0.9])],
            'b1_p10_50_90': [round(float(x), 4) for x in np.quantile(b_vals, [0.1, 0.5, 0.9])],
            'w_norm_p10_50_90': [round(float(x), 4) for x in np.quantile(w_norms, [0.1, 0.5, 0.9])],
        },
        'ln11_weight_stats': {
            'min': float(ln11_w.min().item()),
            'max': float(ln11_w.max().item()),
            'neg_count': int((ln11_w < 0).sum().item()),
        },
    }

    H_1024 = H_1024.to(device=device, dtype=cache_dtype).contiguous()
    B_1024 = B_1024.to(device=device, dtype=cache_dtype).contiguous()
    H_test = H_test.to(device=device, dtype=cache_dtype).contiguous()
    B_test = B_test.to(device=device, dtype=cache_dtype).contiguous()

    return B10NativeAblationCache(
        H_1024=H_1024, B_1024=B_1024, img_is_cars=img_is_cars,
        train_img_ids=train_img_ids, val_img_ids=val_img_ids,
        H_test=H_test, B_test=B_test, test_is_cars=test_is_cars,
        r_all=r_all, b1_all=b1_all, w_all=w_all,
        mask_cars=mask_cars, mask_mnist=mask_mnist,
        ln11_weight=ln11_w, ln11_bias=ln11_b, ln11_eps=ln11_eps,
        active_thr=float(active_thr),
        delta_norm_1024=delta_norm_1024, delta_norm_test=delta_norm_test,
        active_mask_1024=active_mask_1024, active_mask_test=active_mask_test,
        coverage_summary=coverage_summary,
        selected_atom_ids=selected_atom_ids, atom_kind=atom_kind,
        train_pos=train_pos, val_pos=val_pos, test_unseen_pos=test_unseen_pos,
        shared_bi_train_pos=shared_bi_train_pos,
        shared_bi_val_pos=shared_bi_val_pos,
        shared_bi_test_unseen_pos=shared_bi_test_unseen_pos,
        atom_train_pool=atom_train_pool, atom_val_pool=atom_val_pool, atom_test_pool=atom_test_pool,
        shared_cars_train_pool=sh_c_tr, shared_mnist_train_pool=sh_m_tr,
        shared_cars_val_pool=sh_c_va, shared_mnist_val_pool=sh_m_va,
        shared_cars_test_pool=sh_c_te, shared_mnist_test_pool=sh_m_te,
        train_img_to_train_pos=train_img_to_train_pos, val_img_to_pos=val_img_to_pos,
        cache_dtype=str(cache_dtype).replace('torch.', ''),
        build_sec=round(time.time() - t0, 2),
    )

