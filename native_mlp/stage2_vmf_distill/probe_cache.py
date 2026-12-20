"""Unified B10 public observation cache, native-vs-public visibility audit, 3-way splits & NP episodes.

Implements V1 Sections 3.1, 3.2, 3.3, 5.1, 7, 8:
- Public probe pool: 1024 balanced images (512 Cars + 512 MNIST) caching ONLY (H, B) in BF16 (~620 MB).
- Official test-split pool: 512 balanced images (256 Cars test + 256 MNIST test) in BF16.
- Native expert activation audit under bound 'cars' and 'mnist' experts vs public reference.
- Strict 3-way disjoint splits on BOTH images (train 704 / val 320 / test 512) AND primitives
  (train 768 / val 128 / test_unseen 128; total 1024 unique primitives = 512 per expert budget).
- High-dimensional deltas Delta_k(x) = LN11(B(x) + f_k(H(x))) - LN11(B(x)) computed on the fly in FP32.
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


@dataclass
class B10ProbeCache:
    """In-memory compact cache for V1 Spherical Neural Process on Cars B10 + MNIST B10."""

    # Public probe pool (1024 balanced dataset-train images: 0..511 cars, 512..1023 mnist), BF16 (~620 MB)
    H_1024: torch.Tensor               # [1024, 197, 768] bfloat16
    B_1024: torch.Tensor               # [1024, 197, 768] bfloat16
    img_is_cars: torch.Tensor          # [1024] bool
    train_img_ids: np.ndarray          # 704 ids (352 cars + 352 mnist)
    val_img_ids: np.ndarray            # 320 ids (160 cars + 160 mnist)

    # Independent official test-split pool (512 images: 0..255 cars test, 256..511 mnist test), BF16
    H_test: torch.Tensor               # [512, 197, 768] bfloat16
    B_test: torch.Tensor               # [512, 197, 768] bfloat16
    test_is_cars: torch.Tensor         # [512] bool

    # Frozen dictionary B10 parameters (on device, fp32)
    r_all: torch.Tensor                # [5504, 768] fp32
    b1_all: torch.Tensor               # [5504] fp32
    w_all: torch.Tensor                # [5504, 768] fp32
    mask_cars: torch.Tensor            # [5504] bool (CPU)
    mask_mnist: torch.Tensor           # [5504] bool (CPU)

    # Frozen B11 LayerNorm probe (fp32)
    ln11_weight: torch.Tensor          # [768] fp32
    ln11_bias: torch.Tensor            # [768] fp32
    ln11_eps: float

    # Genuine QuickGELU positive-gate activation records (||ReLU(a_k(x))||_2 > thr)
    active_thr: float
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

    # Stratified genuine active image pools (NO silent padding, NO top-k only bias)
    atom_train_pool: List[np.ndarray]  # len 1024, each [16..32] ids in train_img_ids
    atom_val_pool: List[np.ndarray]    # len 1024, each [12..32] ids in val_img_ids
    atom_test_pool: List[np.ndarray]   # len 1024, each [16..32] ids in [0..512) of H_test

    # Inverted index for fast shared-query-image episode sampling: train_img_id -> list of train atom positions
    train_img_to_train_pos: Dict[int, List[int]]
    val_img_to_pos: Dict[int, List[int]]

    build_sec: float


def _stratified_quantile_pick(
    img_ids: np.ndarray,
    scores: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick k active images evenly stratified across quantiles of positive-gate norm."""
    n = int(len(img_ids))
    if n <= k:
        out = img_ids.copy()
        rng.shuffle(out)
        return out
    order = np.argsort(scores, kind='mergesort')
    sorted_ids = img_ids[order]
    edges = np.linspace(0, n, k + 1, dtype=int)
    picked = []
    for i in range(k):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            lo = min(lo, n - 1)
            hi = lo + 1
        picked.append(int(sorted_ids[int(rng.integers(lo, hi))]))
    return np.array(picked, dtype=np.int64)


@torch.no_grad()
def _capture_b10_hb(
    base_vision: nn.Module,
    pixels_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    elayers = get_vision_encoder_layers(base_vision)
    H_parts, B_parts = [], []
    for ch in pixels_cpu.split(batch_size):
        buf: Dict[str, torch.Tensor] = {}
        h1 = elayers[TARGET_LAYER_IDX].layer_norm2.register_forward_hook(
            lambda _m, _i, o: buf.__setitem__('H', o.detach())
        )
        h2 = elayers[TARGET_LAYER_IDX].register_forward_hook(
            lambda _m, _i, o: buf.__setitem__('B', (o[0] if isinstance(o, tuple) else o).detach())
        )
        try:
            base_vision(pixel_values=ch.to(device=device, dtype=torch.float32))
        finally:
            h1.remove()
            h2.remove()
        H_parts.append(buf['H'].to(dtype=torch.bfloat16).cpu())
        B_parts.append(buf['B'].to(dtype=torch.bfloat16).cpu())
    return torch.cat(H_parts, dim=0).contiguous(), torch.cat(B_parts, dim=0).contiguous()


@torch.no_grad()
def _capture_b10_h_only(
    vision_model: nn.Module,
    pixels_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    elayers = get_vision_encoder_layers(vision_model)
    H_parts = []
    for ch in pixels_cpu.split(batch_size):
        buf: Dict[str, torch.Tensor] = {}
        h1 = elayers[TARGET_LAYER_IDX].layer_norm2.register_forward_hook(
            lambda _m, _i, o: buf.__setitem__('H', o.detach())
        )
        try:
            vision_model(pixel_values=ch.to(device=device, dtype=torch.float32))
        finally:
            h1.remove()
        H_parts.append(buf['H'].to(dtype=torch.bfloat16).cpu())
    return torch.cat(H_parts, dim=0).contiguous()


@torch.no_grad()
def _compute_pos_norm_matrix(
    H_bf16: torch.Tensor,
    r_all: torch.Tensor,
    b1_all: torch.Tensor,
    device: torch.device,
    chunk_size: int = 64,
) -> torch.Tensor:
    n = int(H_bf16.shape[0])
    cap = int(r_all.shape[0])
    out = torch.empty((n, cap), dtype=torch.float32)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        h_ch = H_bf16[i0:i1].to(device=device, dtype=torch.float32)
        a_pos = F.relu(quick_gelu_exact(F.linear(h_ch, r_all, b1_all)))
        out[i0:i1] = a_pos.norm(dim=1).cpu()
    return out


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
    active_thr: float = 0.05,
    n_shared_atoms: int = 128,
    n_priv_per_task: int = 448,
    n_shared_val: int = 16,
    n_priv_val_per_task: int = 56,
    n_shared_test_unseen: int = 16,
    n_priv_test_unseen_per_task: int = 56,
    pool_cap: int = 32,
    min_train_imgs: int = 16,
    min_val_imgs: int = 12,
    min_test_imgs: int = 16,
    seed: int = 42,
) -> B10ProbeCache:
    """Capture BF16 B10 (H, B) states, audit native-vs-public visibility, and build 3-way splits."""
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

    # Public reference BF16 caches (~620 MB for 1024 probe images' H + B)
    H_1024, B_1024 = _capture_b10_hb(bundle.base_vision, pixels_probe, device)
    H_test, B_test = _capture_b10_hb(bundle.base_vision, pixels_test, device)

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

    # Public-reference activation masks on 1024 probe & 512 official test images
    pos_norm_1024 = _compute_pos_norm_matrix(H_1024, r_all, b1_all, device)
    pos_norm_test = _compute_pos_norm_matrix(H_test, r_all, b1_all, device)
    active_mask_1024 = pos_norm_1024 > float(active_thr)
    active_mask_test = pos_norm_test > float(active_thr)

    # V1 Section 3.2: Native expert activation range audit (does public reference hide native functionality?)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'cars') as vm_cars:
        H_cars_native = _capture_b10_h_only(vm_cars, pixels_cars_probe, device)
    with dictionary.bind_to_vision_model(bundle.base_vision, 'mnist') as vm_mnist:
        H_mnist_native = _capture_b10_h_only(vm_mnist, pixels_mnist_probe, device)

    pn_cars_nat = _compute_pos_norm_matrix(H_cars_native, r_all, b1_all, device)
    pn_mnist_nat = _compute_pos_norm_matrix(H_mnist_native, r_all, b1_all, device)
    am_cars_nat = (pn_cars_nat > float(active_thr))[:, mask_cars]
    am_mnist_nat = (pn_mnist_nat > float(active_thr))[:, mask_mnist]
    am_cars_pub = active_mask_1024[:n_probe_per_task, mask_cars]
    am_mnist_pub = active_mask_1024[n_probe_per_task:, mask_mnist]

    def _vis_stats(am_nat: torch.Tensor, am_pub: torch.Tensor) -> Dict[str, object]:
        c_nat = am_nat.sum(dim=0)
        c_pub = am_pub.sum(dim=0)
        n_at = int(c_nat.numel())
        nat_ge1 = c_nat >= 1
        pub_ge1 = c_pub >= 1
        nat_ge8 = c_nat >= 8
        pub_ge8 = c_pub >= 8
        hidden_ge1 = nat_ge1 & (~pub_ge1)
        hidden_ge8 = nat_ge8 & (~pub_ge8)
        return {
            'expert_atoms': n_at,
            'native_active_ge1_frac': round(float(nat_ge1.float().mean().item()), 4),
            'public_active_ge1_frac': round(float(pub_ge1.float().mean().item()), 4),
            'native_active_ge8_frac': round(float(nat_ge8.float().mean().item()), 4),
            'public_active_ge8_frac': round(float(pub_ge8.float().mean().item()), 4),
            'native_active_but_public_silent_ge1': int(hidden_ge1.sum().item()),
            'native_ge8_but_public_lt8': int(hidden_ge8.sum().item()),
            'native_median_active_in_512': int(c_nat.float().median().item()),
            'public_median_active_in_512': int(c_pub.float().median().item()),
        }

    native_vs_public = {
        'cars_on_512_cars_imgs': _vis_stats(am_cars_nat, am_cars_pub),
        'mnist_on_512_mnist_imgs': _vis_stats(am_mnist_nat, am_mnist_pub),
    }

    del H_cars_native, H_mnist_native, pn_cars_nat, pn_mnist_nat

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
    cnt_te = active_mask_test.sum(dim=0).numpy()
    active_rate_cars = active_mask_1024[:n_probe_per_task].float().mean(dim=0).numpy()
    active_rate_mnist = active_mask_1024[n_probe_per_task:].float().mean(dim=0).numpy()

    eligible = (cnt_tr >= min_train_imgs) & (cnt_va >= min_val_imgs) & (cnt_te >= min_test_imgs)
    shared_pool = np.nonzero((mask_cars & mask_mnist).numpy() & eligible)[0]
    cars_priv_pool = np.nonzero((mask_cars & ~mask_mnist).numpy() & eligible)[0]
    mnist_priv_pool = np.nonzero((~mask_cars & mask_mnist).numpy() & eligible)[0]

    assert len(shared_pool) >= n_shared_atoms, f'Only {len(shared_pool)} eligible shared atoms'
    assert len(cars_priv_pool) >= n_priv_per_task, f'Only {len(cars_priv_pool)} eligible cars-private atoms'
    assert len(mnist_priv_pool) >= n_priv_per_task, f'Only {len(mnist_priv_pool)} eligible mnist-private atoms'

    def _pick_stratified_atoms(pool: np.ndarray, k: int) -> np.ndarray:
        rates = 0.5 * (active_rate_cars[pool] + active_rate_mnist[pool])
        return _stratified_quantile_pick(pool, rates, k, rng)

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

    # Quantile-stratified genuine active image pools (NO top-k bias, NO zero padding)
    atom_train_pool: List[np.ndarray] = []
    atom_val_pool: List[np.ndarray] = []
    atom_test_pool: List[np.ndarray] = []
    am_np = active_mask_1024.numpy()
    pn_np = pos_norm_1024.numpy()
    am_te_np = active_mask_test.numpy()
    pn_te_np = pos_norm_test.numpy()

    for aid in selected_atom_ids:
        ai = int(aid)
        tr_act = train_img_ids[am_np[train_img_ids, ai]]
        va_act = val_img_ids[am_np[val_img_ids, ai]]
        te_act = test_img_ids[am_te_np[test_img_ids, ai]]
        atom_train_pool.append(_stratified_quantile_pick(tr_act, pn_np[tr_act, ai], min(pool_cap, len(tr_act)), rng))
        atom_val_pool.append(_stratified_quantile_pick(va_act, pn_np[va_act, ai], min(pool_cap, len(va_act)), rng))
        atom_test_pool.append(_stratified_quantile_pick(te_act, pn_te_np[te_act, ai], min(pool_cap, len(te_act)), rng))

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

    del pos_norm_1024, pos_norm_test

    coverage_summary = {
        'b10_total_dictionary_atoms': cap,
        'cars_expert_atoms': int(mask_cars.sum()),
        'mnist_expert_atoms': int(mask_mnist.sum()),
        'stage1_shared_atoms': int((mask_cars & mask_mnist).sum()),
        'active_criterion': f'||ReLU(QuickGELU(H r_k + b1_k))||_2 > {active_thr}',
        'native_vs_public_visibility': native_vs_public,
        'atoms_with_ge16_active_in_1024': int((cnt_all >= 16).sum()),
        'atoms_with_ge32_active_in_1024': int((cnt_all >= 32).sum()),
        'atoms_eligible_tr16_va12_te16': int(eligible.sum()),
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
            'H_1024_bf16': round(H_1024.numel() * 2 / (1024 * 1024), 2),
            'B_1024_bf16': round(B_1024.numel() * 2 / (1024 * 1024), 2),
            'H_test_bf16': round(H_test.numel() * 2 / (1024 * 1024), 2),
            'B_test_bf16': round(B_test.numel() * 2 / (1024 * 1024), 2),
        },
    }
    # Move BF16 probe caches onto device (only ~886.5 MB total) to eliminate CPU->GPU copies per step
    H_1024 = H_1024.to(device=device, dtype=torch.bfloat16).contiguous()
    B_1024 = B_1024.to(device=device, dtype=torch.bfloat16).contiguous()
    H_test = H_test.to(device=device, dtype=torch.bfloat16).contiguous()
    B_test = B_test.to(device=device, dtype=torch.bfloat16).contiguous()

    return B10ProbeCache(
        H_1024=H_1024, B_1024=B_1024, img_is_cars=img_is_cars,
        train_img_ids=train_img_ids, val_img_ids=val_img_ids,
        H_test=H_test, B_test=B_test, test_is_cars=test_is_cars,
        r_all=r_all, b1_all=b1_all, w_all=w_all,
        mask_cars=mask_cars, mask_mnist=mask_mnist,
        ln11_weight=ln11_w, ln11_bias=ln11_b, ln11_eps=ln11_eps,
        active_thr=float(active_thr),
        active_mask_1024=active_mask_1024,
        active_mask_test=active_mask_test,
        active_rate_cars=active_rate_cars,
        active_rate_mnist=active_rate_mnist,
        coverage_summary=coverage_summary,
        selected_atom_ids=selected_atom_ids,
        train_pos=train_pos, val_pos=val_pos, test_unseen_pos=test_unseen_pos,
        atom_train_pool=atom_train_pool, atom_val_pool=atom_val_pool, atom_test_pool=atom_test_pool,
        train_img_to_train_pos=train_img_to_train_pos, val_img_to_pos=val_img_to_pos,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 controlled functional intervention for a batch of single-primitive (img, atom) pairs.

    Returns (H32, U0, V, s, Delta), all FP32:
      H32:   [B, 197, 768] public B10 MLP input
      U0:    [B, 197, 768] public LN11(B) state
      V:     [B, 197, 768] unit Frobenius direction
      s:     [B]           Frobenius magnitude ||Delta||_F
      Delta: [B, 197, 768] raw functional change LN11(B + f_k(H)) - LN11(B)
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
    U0 = F.layer_norm(B32, (768,), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
    U1 = F.layer_norm(B32 + effect, (768,), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
    Delta = U1 - U0
    s = Delta.flatten(1).norm(p=2, dim=1)
    V = Delta / (s[:, None, None] + 1e-8)
    return H32, U0, V, s, Delta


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
    U0 = F.layer_norm(B32, (768,), ln_w, ln_b, ln_eps)
    Ug = F.layer_norm(B32 + effect, (768,), ln_w, ln_b, ln_eps)
    Delta = Ug - U0
    s = Delta.flatten(1).norm(p=2, dim=1)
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
    """Sample a Spherical Neural Process batch sharing query images across distinct primitives.

    Picks `anchors` active train images and `episodes_per_step // anchors` distinct active
    primitives per anchor image. For each chosen primitive k:
      - Q_k has `n_qry` distinct active images containing the anchor query image x*
      - C_k has `n_ctx` distinct active images strictly disjoint from Q_k (C_k ∩ Q_k = ∅)
    Returns (ctx_imgs [B, n_ctx], qry_imgs [B, n_qry], atom_ids [B]).
    """
    per_anchor = max(1, int(episodes_per_step) // max(int(anchors), 1))
    valid_pos_set = set(int(p) for p in atom_positions)
    # Use the train inverted index when sampling train atoms; fallback to scanning otherwise
    candidate_imgs = [
        img_id for img_id, plist in cache.train_img_to_train_pos.items()
        if len(plist) >= per_anchor
    ]
    chosen_entries: List[Tuple[int, int]] = []  # (pos, anchor_img)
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

    # Fallback top-up if fewer entries were matched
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
        # Ensure anchor_img is inside Q_k
        other = pool[pool != anchor_img]
        if len(other) < n_ctx + n_qry - 1:
            # Extremely rare safeguard: pull from full train active mask
            full_act = cache.train_img_ids[cache.active_mask_1024[cache.train_img_ids, cache.selected_atom_ids[pos]].numpy()]
            other = full_act[full_act != anchor_img]
        perm = rng.permutation(other)
        q_rest = perm[:n_qry - 1]
        c_sel = perm[n_qry - 1:n_qry - 1 + n_ctx]
        qry_imgs[i, 0] = anchor_img
        qry_imgs[i, 1:] = q_rest
        ctx_imgs[i] = c_sel
        atom_ids[i] = int(cache.selected_atom_ids[pos])
        # Guarantee strict disjointness C_k ∩ Q_k == ∅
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
    U0 = F.layer_norm(B_s, (768,), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
    out0_raw = b11_block(B_s, None, None)
    out0 = out0_raw[0] if isinstance(out0_raw, tuple) else out0_raw

    atom_pick = rng.choice(cache.selected_atom_ids, size=min(n_atoms, len(cache.selected_atom_ids)), replace=False)
    v_ln_list, v_b11_list = [], []
    for aid in atom_pick:
        ai = int(aid)
        ak = quick_gelu_exact(F.linear(H_s, cache.r_all[ai:ai + 1], cache.b1_all[ai:ai + 1]))
        eff = ak * cache.w_all[ai][None, None, :]
        B1 = B_s + eff
        U1 = F.layer_norm(B1, (768,), cache.ln11_weight, cache.ln11_bias, cache.ln11_eps)
        d_ln = (U1 - U0).reshape(-1)
        out1_raw = b11_block(B1, None, None)
        out1 = out1_raw[0] if isinstance(out1_raw, tuple) else out1_raw
        d_b11 = (out1 - out0).reshape(-1)
        v_ln_list.append(F.normalize(d_ln, dim=0, eps=1e-12))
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
