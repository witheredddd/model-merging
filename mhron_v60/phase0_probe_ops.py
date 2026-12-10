import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from mhron60_common import (
    DEFAULT_BLOCKS,
    TASKS_3,
    FrozenCLIPMLPWrapper,
    disable_tf32,
    load_clip_and_heads,
    load_val_datasets,
    sha256_file,
    sha256_state_dict,
)


def load_phase0_experts(
    device: torch.device,
    phase0_dir: str = "/root/autodl-tmp/mhron_v40/phase0",
) -> Dict[str, object]:
    """Load frozen Phase 0 MLP-only B5..B12 deltas for DTD, Cars, MNIST + exact SHA-256 hashes."""
    dW1, db1, dW2, db2 = [], [], [], []
    hashes: Dict[str, str] = {}
    for task in TASKS_3:
        ckpt_path = os.path.join(phase0_dir, "experts", f"{task}_mlp_b5_b12.pt")
        hashes[task] = sha256_file(ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert tuple(payload["block_indices"]) == DEFAULT_BLOCKS, f"Unexpected blocks in {ckpt_path}"
        deltas = payload["deltas"]
        dW1.append(deltas["dW1"].float().to(device))
        db1.append(deltas["db1"].float().to(device))
        dW2.append(deltas["dW2"].float().to(device))
        db2.append(deltas["db2"].float().to(device))
    return {
        "dW1": torch.stack(dW1, dim=0),
        "db1": torch.stack(db1, dim=0),
        "dW2": torch.stack(dW2, dim=0),
        "db2": torch.stack(db2, dim=0),
        "experts_sha256": hashes,
    }


def compute_cache_fingerprint(
    wrapper: FrozenCLIPMLPWrapper,
    val_preprocess,
    experts: Dict[str, object],
    n_per_task: int,
    val_per_task: int,
    seed: int,
) -> Dict[str, object]:
    preprocess_clean = re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(val_preprocess))
    return {
        "clip_model": "ViT-B-16",
        "clip_visual_sha256": sha256_state_dict(wrapper.visual.state_dict()),
        "experts_sha256": dict(experts["experts_sha256"]),
        "preprocess_repr": preprocess_clean,
        "tasks": list(TASKS_3),
        "block_indices": list(wrapper.block_indices),
        "n_per_task": int(n_per_task),
        "val_per_task": int(val_per_task),
        "seed": int(seed),
        "split_layout": "v62_5way_shuffled_64x4val",
    }


@torch.no_grad()
def build_or_load_probe_b4_val(
    wrapper: FrozenCLIPMLPWrapper,
    val_preprocess,
    experts: Dict[str, object],
    device: torch.device,
    cache_path: str = "/root/autodl-tmp/mhron_v60/cache/probe_b4_val_v62.pt",
    n_per_task: int = 1024,
    val_per_task: int = 256,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Build or load deterministic val_preprocess B4 probe cache (2,304 train + 768 held-out val)
    with strict cache_fingerprint verification (rejects mismatched caches).
    """
    expected_fp = compute_cache_fingerprint(wrapper, val_preprocess, experts, n_per_task, val_per_task, seed)
    if os.path.exists(cache_path):
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        if not isinstance(data, dict) or tuple(data.get("hb4", torch.empty(0)).shape) != (197, len(TASKS_3) * n_per_task, 768):
            raise RuntimeError(f"Corrupt or incompatible probe cache shape at {cache_path}")
        if data.get("cache_fingerprint") != expected_fp:
            raise RuntimeError(
                f"Probe cache fingerprint mismatch at {cache_path}! "
                f"Expected={expected_fp}, got={data.get('cache_fingerprint')}. Delete stale cache to rebuild."
            )
        return data

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    val_ds = load_val_datasets(val_preprocess, TASKS_3, batch_size=256, num_workers=4)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    hb4_parts: List[torch.Tensor] = []
    dom_parts: List[torch.Tensor] = []
    train_idx_parts: List[torch.Tensor] = []
    val_idx_parts: List[torch.Tensor] = []
    selected_ds_indices: Dict[str, List[int]] = {}
    verify_imgs: Dict[str, torch.Tensor] = {}

    n_train = n_per_task - val_per_task
    offset = 0
    for t_idx, task in enumerate(TASKS_3):
        tr_ds = val_ds[task].train_dataset
        perm = torch.randperm(len(tr_ds), generator=gen)[:n_per_task].tolist()
        selected_ds_indices[task] = [int(i) for i in perm]
        sub_ds = torch.utils.data.Subset(tr_ds, perm)
        loader = torch.utils.data.DataLoader(sub_ds, batch_size=256, shuffle=False, num_workers=4)
        chunks = []
        for batch in loader:
            b_img = batch[0].to(device) if isinstance(batch, (tuple, list)) else batch["images"].to(device)
            if task not in verify_imgs:
                verify_imgs[task] = b_img[:8].detach().cpu()
            chunks.append(wrapper.extract_b4(b_img, use_bf16=True).cpu())
        hb4_t = torch.cat(chunks, dim=1)

        hb4_parts.append(hb4_t)
        dom_parts.append(torch.full((n_per_task,), t_idx, dtype=torch.long))
        train_idx_parts.append(torch.arange(offset, offset + n_train, dtype=torch.long))
        val_idx_parts.append(torch.arange(offset + n_train, offset + n_per_task, dtype=torch.long))
        offset += n_per_task

    hb4_all = torch.cat(hb4_parts, dim=1).contiguous()
    max_det_diff = 0.0
    for t_idx, task in enumerate(TASKS_3):
        re_hb4 = wrapper.extract_b4(verify_imgs[task].to(device), use_bf16=True).cpu()
        ref_hb4 = hb4_all[:, t_idx * n_per_task : t_idx * n_per_task + 8]
        max_det_diff = max(max_det_diff, float((re_hb4.float() - ref_hb4.float()).abs().max().item()))
    assert max_det_diff < 1e-4

    payload = {
        "hb4": hb4_all,
        "dom": torch.cat(dom_parts, dim=0),
        "train_idx": torch.cat(train_idx_parts, dim=0),
        "val_idx": torch.cat(val_idx_parts, dim=0),
        "tasks": list(TASKS_3),
        "n_per_task": n_per_task,
        "val_per_task": val_per_task,
        "seed": seed,
        "selected_ds_indices": selected_ds_indices,
        "determinism_max_diff": max_det_diff,
        "cache_fingerprint": expected_fp,
    }
    torch.save(payload, cache_path)
    return payload


@torch.no_grad()
def extract_frozen_block_linear_params(wrapper: FrozenCLIPMLPWrapper) -> List[Dict[str, object]]:
    """Pre-extract frozen LN1/LN2/LS1/OV parameters for transitions B5->B6 .. B11->B12."""
    out: List[Dict[str, object]] = []
    for l in range(len(wrapper.block_indices) - 1):
        blk_idx = wrapper.block_indices[l + 1]
        blk = wrapper.visual.transformer.resblocks[blk_idx]
        attn = blk.attn
        n_heads = int(attn.num_heads)
        d_model = int(attn.embed_dim)
        d_head = d_model // n_heads

        w_v = attn.in_proj_weight[2 * d_model : 3 * d_model, :].detach().float().view(n_heads, d_head, d_model)
        w_o = attn.out_proj.weight.detach().float().view(d_model, n_heads, d_head).permute(1, 0, 2)
        ov_h = torch.bmm(w_o, w_v)  # [12, 768, 768]

        ls1_w = blk.ls_1.gamma.detach().float() if hasattr(blk.ls_1, "gamma") else torch.ones(d_model, device=ov_h.device)
        ln1_w = blk.ln_1.weight.detach().float()
        ln2_w = blk.ln_2.weight.detach().float()
        out.append({
            "ov_h": ov_h,
            "ls1_w": ls1_w,
            "ln1_w": ln1_w,
            "ln2_w": ln2_w,
        })
    return out


def _attn_forward_with_weights(blk, q_ln1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    attn_mask = getattr(blk, "attn_mask", None)
    if attn_mask is not None and callable(attn_mask):
        attn_mask = attn_mask(q_ln1)
    if attn_mask is not None:
        attn_mask = attn_mask.to(dtype=q_ln1.dtype, device=q_ln1.device)
    out, w = blk.attn(q_ln1, q_ln1, q_ln1, need_weights=True, average_attn_weights=False, attn_mask=attn_mask)
    return out, w


def _ln_std(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xc = xf - xf.mean(dim=-1, keepdim=True)
    var = (xc * xc).mean(dim=-1, keepdim=True)
    return torch.sqrt(var + eps)


@torch.no_grad()
def run_expert_trajectories(
    wrapper: FrozenCLIPMLPWrapper,
    hb4_batch: torch.Tensor,
    experts: Dict[str, object],
    return_counterfactual: bool = False,
    return_attn: bool = False,
) -> Dict[str, object]:
    """Run all T=3 experts across B5..B12 over full 197 tokens on hb4_batch [197, B, 768]."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    L = len(blocks)
    T = int(experts["dW1"].shape[0])
    device = hb4_batch.device
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]

    h_ln2_list: List[List[torch.Tensor]] = [[] for _ in range(L)]
    dF_list: List[List[torch.Tensor]] = [[] for _ in range(L)]
    h_cf_next_list: List[List[torch.Tensor]] = [[] for _ in range(L - 1)]
    attn_w_list: List[List[torch.Tensor]] = [[] for _ in range(L - 1)]
    std_ln1_list: List[List[torch.Tensor]] = [[] for _ in range(L - 1)]
    std_ln2_list: List[List[torch.Tensor]] = [[] for _ in range(L - 1)]
    x_post_list: List[List[torch.Tensor]] = [[] for _ in range(L - 1)]

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
        for t in range(T):
            x = hb4_batch.to(device=device, dtype=torch.bfloat16)
            for l, blk_idx in enumerate(blocks):
                blk = v.transformer.resblocks[blk_idx]
                q_ln1 = blk.ln_1(x)
                if return_counterfactual and l > 0:
                    std1 = _ln_std(x, float(blk.ln_1.eps))
                    if return_attn:
                        attn_out, aw = _attn_forward_with_weights(blk, q_ln1)
                        attn_w_list[l - 1].append(aw.to(torch.bfloat16))
                    else:
                        attn_out = blk.attention(q_ln1)
                    x_mid = x + blk.ls_1(attn_out)
                    std2 = _ln_std(x_mid, float(blk.ln_2.eps))
                    std_ln1_list[l - 1].append(std1.permute(1, 0, 2).squeeze(-1))
                    std_ln2_list[l - 1].append(std2.permute(1, 0, 2).squeeze(-1))
                else:
                    x_mid = x + blk.ls_1(blk.attention(q_ln1))

                x_ln2 = blk.ln_2(x_mid)
                h_ln2_list[l].append(x_ln2.permute(1, 0, 2).float())

                mlp = blk.mlp
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    h32 = x_ln2.float()
                    u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
                    ut = F.linear(h32, mlp.c_fc.weight.float() + dW1[t, l], mlp.c_fc.bias.float() + db1[t, l])
                    y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
                    yt = F.linear(mlp.gelu(ut), mlp.c_proj.weight.float() + dW2[t, l], mlp.c_proj.bias.float() + db2[t, l])
                    y_base = blk.ls_2(y0.to(x.dtype))
                    dF_l = blk.ls_2(yt - y0)
                dF_list[l].append(dF_l.permute(1, 0, 2))

                if return_counterfactual and l < L - 1:
                    x_cf_l = (x_mid.float() + y_base.float()).to(x.dtype)
                    x = (x_cf_l.float() + dF_l).to(x.dtype)
                    x_post_list[l].append(x)
                    blk_next = v.transformer.resblocks[blocks[l + 1]]
                    x_cf_mid = x_cf_l + blk_next.ls_1(blk_next.attention(blk_next.ln_1(x_cf_l)))
                    h_cf_next_list[l].append(blk_next.ln_2(x_cf_mid).permute(1, 0, 2).float())
                else:
                    x = (x_mid.float() + y_base.float() + dF_l).to(x.dtype)

    out: Dict[str, object] = {
        "h_ln2": [torch.stack(h_ln2_list[l], dim=0) for l in range(L)],
        "dF_native": [torch.stack(dF_list[l], dim=0) for l in range(L)],
    }
    if return_counterfactual:
        out["h_cf_next"] = [torch.stack(h_cf_next_list[l], dim=0) for l in range(L - 1)]
        out["std_ln1"] = [torch.stack(std_ln1_list[l], dim=0) for l in range(L - 1)]
        out["std_ln2"] = [torch.stack(std_ln2_list[l], dim=0) for l in range(L - 1)]
        out["x_post"] = [torch.stack(x_post_list[l], dim=0) for l in range(L - 1)]
        if return_attn:
            out["attn_w"] = [torch.stack(attn_w_list[l], dim=0) for l in range(L - 1)]
    return out


def make_token_pos_enc(n_tokens: int = 197, dim: int = 64, device: Optional[torch.device] = None) -> torch.Tensor:
    """Fixed sinusoidal positional encoding e_p [197, 64] for SetEncoder (zero Task-ID, zero Layer-ID)."""
    assert dim % 2 == 0
    pos = torch.arange(n_tokens, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n_tokens, dim, dtype=torch.float32, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


@torch.no_grad()
def build_disjoint_fp_splits(
    wrapper: FrozenCLIPMLPWrapper,
    probe: dict,
    experts: Dict[str, object],
    device: torch.device,
    n_per_task: int = 64,
    batch_imgs: int = 24,
    seed: int = 42,
    layer_indices: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    Build 5 strictly pairwise-disjoint 64/task (= 192 images each, full 197 tokens) public probe pools:
      - train_fp:       train_idx[0 : 64/task]   (192 imgs, CPU BF16 h_ln2_layers)
      - val_a_fp:       shuffled val_idx[0 : 64/task]     (192 imgs, CPU BF16 h_ln2_layers)
      - val_b_fp:       shuffled val_idx[64 : 128/task]   (192 imgs, CPU BF16 h_ln2_layers)
      - audit3_sel_idx: shuffled val_idx[128 : 192/task]  (192 imgs, index tensor for Audit 3 target selection)
      - audit3_int_idx: shuffled val_idx[192 : 256/task]  (192 imgs, index tensor for independent Audit 3 interventions)
    Asserts ALL 10 index-set pairs are strictly disjoint.
    """
    T = len(TASKS_3)
    L = len(wrapper.block_indices)
    l_sel = list(range(L)) if layer_indices is None else [int(x) for x in layer_indices]
    dom = probe["dom"]
    train_idx = probe["train_idx"]
    val_idx = probe["val_idx"]
    assert 4 * n_per_task <= int(probe["val_per_task"]), f"Need 4*{n_per_task} <= val_per_task={probe['val_per_task']}"

    gen_s = torch.Generator(device="cpu").manual_seed(seed + 2026)
    val_shuffled_by_t = []
    for t in range(T):
        vt = val_idx[dom[val_idx] == t]
        perm_vt = torch.randperm(int(vt.numel()), generator=gen_s)
        val_shuffled_by_t.append(vt[perm_vt])

    splits_idx: Dict[str, torch.Tensor] = {
        "train_fp": torch.cat([train_idx[dom[train_idx] == t][:n_per_task] for t in range(T)], dim=0),
        "val_a_fp": torch.cat([val_shuffled_by_t[t][:n_per_task] for t in range(T)], dim=0),
        "val_b_fp": torch.cat([val_shuffled_by_t[t][n_per_task : 2 * n_per_task] for t in range(T)], dim=0),
        "audit3_sel_idx": torch.cat([val_shuffled_by_t[t][2 * n_per_task : 3 * n_per_task] for t in range(T)], dim=0),
        "audit3_int_idx": torch.cat([val_shuffled_by_t[t][3 * n_per_task : 4 * n_per_task] for t in range(T)], dim=0),
    }
    names = list(splits_idx.keys())
    sets = {k: set(v.tolist()) for k, v in splits_idx.items()}
    for i in range(len(names)):
        assert len(sets[names[i]]) == T * n_per_task, f"Duplicate indices in {names[i]}"
        for j in range(i + 1, len(names)):
            assert sets[names[i]].isdisjoint(sets[names[j]]), f"Overlap between {names[i]} and {names[j]}"

    out: Dict[str, object] = {
        "audit3_sel_idx": splits_idx["audit3_sel_idx"].cpu(),
        "audit3_int_idx": splits_idx["audit3_int_idx"].cpu(),
        "layer_indices": l_sel,
    }
    for name in ("train_fp", "val_a_fp", "val_b_fp"):
        idx = splits_idx[name]
        per_layer_chunks: List[List[torch.Tensor]] = [[] for _ in l_sel]
        for s0 in range(0, int(idx.numel()), batch_imgs):
            hb4_s = probe["hb4"][:, idx[s0 : s0 + batch_imgs]].to(device)
            traj = run_expert_trajectories(wrapper, hb4_s, experts, return_counterfactual=False)
            for loc_l, l in enumerate(l_sel):
                per_layer_chunks[loc_l].append(traj["h_ln2"][l].to(torch.bfloat16).cpu())
        h_layers = torch.stack([torch.cat(per_layer_chunks[loc_l], dim=1) for loc_l in range(len(l_sel))], dim=0)
        out[name] = {
            "h_ln2_layers": h_layers.contiguous(),
            "layer_indices": l_sel,
            "idx": idx.cpu(),
            "n_images": int(idx.numel()),
            "n_contexts": int(T * int(idx.numel()) * 197),
        }
    return out
