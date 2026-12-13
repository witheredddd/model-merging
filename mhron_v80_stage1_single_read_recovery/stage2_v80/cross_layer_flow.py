"""Real residual-stream cross-layer interventions (B5->B6, B5->B7, B6->B7) preserving magnitude & sign."""
import json
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_v80.data_splits import (
    ARTIFACTS_DIR,
    DEVICE,
    TASKS,
    WIDTH,
    atomic_json,
    atomic_save,
    get_split_hb4,
    load_experts,
    load_v71_probe,
)
from stage2_v80.relations_and_groups import activate, execute

FLOW_PAIRS: Tuple[Tuple[int, int], ...] = ((5, 6), (5, 7), (6, 7))


def attention(block, x: torch.Tensor) -> torch.Tensor:
    return x + block.ls_1(block.attention(block.ln_1(x)))


def expert_step(wrapper, experts: dict, task_idx: int, layer: int, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    blk = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
    m = blk.mlp
    mid = attention(blk, x)
    q = blk.ln_2(mid)
    w1 = m.c_fc.weight.float() + experts["dW1"][task_idx, layer].float()
    b1 = m.c_fc.bias.float() + experts["db1"][task_idx, layer].float()
    w2 = m.c_proj.weight.float() + experts["dW2"][task_idx, layer].float()
    b2 = m.c_proj.bias.float() + experts["db2"][task_idx, layer].float()
    y = F.linear(m.gelu(F.linear(q, w1, b1)), w2, b2)
    return mid + blk.ls_2(y).float(), q


def stratified_probes(src_data: dict, task_idx: int, seed: int) -> torch.Tensor:
    sl = slice(task_idx * WIDTH, (task_idx + 1) * WIDTH)
    supp = src_data["supported"][sl]
    tok = src_data["tok_A"][sl]
    gen = torch.Generator(device="cpu").manual_seed(seed + task_idx)
    selected: List[int] = []
    orders = (
        tok.argsort(descending=True),
        tok.argsort(descending=False),
        torch.randperm(WIDTH, generator=gen),
    )
    for order in orders:
        for idx in order.tolist():
            if supp[idx] and idx not in selected:
                selected.append(idx)
                if len(selected) % 64 == 0:
                    break
        if len(selected) >= 192:
            break
    return torch.tensor(selected[:192], dtype=torch.long)


@torch.no_grad()
def measure_flow(
    wrapper,
    experts: dict,
    task_idx: int,
    src: int,
    dst: int,
    up_theta: torch.Tensor,
    down_theta: torch.Tensor,
    hb4: torch.Tensor,
    prim_ids: torch.Tensor,
    groups: List[dict],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure downstream activation impact & signed shift under exact FP32 residual-stream ablation."""
    x = hb4.to(DEVICE).float()
    for l in range(src - 4):
        x, h = expert_step(wrapper, experts, task_idx, l, x)
    # h has shape [197, B, 768]
    a_prim = activate(h, up_theta[prim_ids])  # [197, B, K]

    def target(res: torch.Tensor) -> torch.Tensor:
        for l in range(src - 4, dst - 5):
            res, _ = expert_step(wrapper, experts, task_idx, l, res)
        blk = wrapper.visual.transformer.resblocks[wrapper.block_indices[dst - 5]]
        return activate(blk.ln_2(attention(blk, res)), down_theta)  # [197, B, WIDTH]

    ref = target(x)
    energy = ref.square().mean((0, 1))
    floor = energy.mean().clamp_min(1e-10) * 0.01
    denom = energy.clamp_min(floor)

    p_impact, p_signed = [], []
    for j, pid in enumerate(prim_ids.tolist()):
        delta_x = a_prim[:, :, j, None] * up_theta[pid, 770:]
        change = ref - target(x - delta_x)
        p_signed.append(change.mean((0, 1)).cpu())
        p_impact.append((change.square().mean((0, 1)) / denom).cpu())

    g_impact, g_signed = [], []
    for g in groups:
        g_ids = g["local_ids"].to(DEVICE)
        delta_x = execute(h, up_theta[g_ids])
        change = ref - target(x - delta_x)
        g_signed.append(change.mean((0, 1)).cpu())
        g_impact.append((change.square().mean((0, 1)) / denom).cpu())

    g_imp_t = torch.stack(g_impact) if g_impact else torch.empty(0, len(down_theta))
    g_sig_t = torch.stack(g_signed) if g_signed else torch.empty(0, len(down_theta))
    return torch.stack(p_impact), torch.stack(p_signed), g_imp_t, g_sig_t


@torch.no_grad()
def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    manifest = json.loads((ARTIFACTS_DIR / "stage1_manifest.json").read_text())
    m_sha = manifest["manifest_sha256"]

    block_data = {b: torch.load(ARTIFACTS_DIR / f"B{b}_relations_groups.pt", map_location="cpu", weights_only=False) for b in (5, 6, 7)}
    for b, bd in block_data.items():
        assert bd["manifest_sha256"] == m_sha, f"Stale B{b}_relations_groups.pt"

    summary = {"manifest_sha256": m_sha, "flows": []}
    for src, dst in FLOW_PAIRS:
        src_d = block_data[src]
        dst_d = block_data[dst]
        for t_idx, task in enumerate(TASKS):
            out_path = ARTIFACTS_DIR / f"flow_{src}_{dst}_{task}.pt"
            if out_path.exists():
                cached = torch.load(out_path, map_location="cpu", weights_only=False)
                if cached.get("manifest_sha256") == m_sha:
                    print(f"SKIP flow_{src}_{dst}_{task}", flush=True)
                    summary["flows"].append(cached["meta"])
                    continue

            sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
            up_th = src_d["theta"][sl].to(DEVICE)
            down_th = dst_d["theta"][sl].to(DEVICE)
            prim_ids = stratified_probes(src_d, t_idx, seed=5000 + 10 * src + dst)
            t_groups = [g for g in src_d["groups"] if g["task_idx"] == t_idx][:32]

            hb4_tr = get_split_hb4(probe, "train_fp_a", t_idx, n_imgs=32)
            hb4_va = get_split_hb4(probe, "val_b_fp", t_idx, n_imgs=32)
            hb4_te = get_split_hb4(probe, "audit3_int", t_idx, n_imgs=32)

            tr_i, tr_s, tr_gi, tr_gs = measure_flow(wrapper, experts, t_idx, src, dst, up_th, down_th, hb4_tr, prim_ids, t_groups)
            va_i, va_s, va_gi, va_gs = measure_flow(wrapper, experts, t_idx, src, dst, up_th, down_th, hb4_va, prim_ids, t_groups)
            te_i, te_s, te_gi, te_gs = measure_flow(wrapper, experts, t_idx, src, dst, up_th, down_th, hb4_te, prim_ids, t_groups)

            seen = torch.arange(len(prim_ids)) % 4 != 3
            seen_g = torch.arange(len(t_groups)) % 4 != 3
            pos_sum = tr_i[seen].sum(1)
            scale = float(pos_sum[pos_sum > 0].median().clamp_min(1e-8)) if (pos_sum > 0).any() else 1.0

            meta = {
                "src": src,
                "dst": dst,
                "task": task,
                "n_prims": int(len(prim_ids)),
                "n_seen": int(seen.sum()),
                "n_unseen": int((~seen).sum()),
                "n_groups": int(len(t_groups)),
                "scale": scale,
                "mean_test_positive_frac": float((te_s.abs() > 1e-5).float().mean()),
            }
            payload = {
                "manifest_sha256": m_sha,
                "src": src,
                "dst": dst,
                "task": task,
                "task_idx": t_idx,
                "ids": prim_ids,
                "seen": seen,
                "group_ids": [g["group_id"] for g in t_groups],
                "seen_groups": seen_g,
                "train_impact": tr_i,
                "train_signed": tr_s,
                "val_impact": va_i,
                "val_signed": va_s,
                "test_impact": te_i,
                "test_signed": te_s,
                "train_group_impact": tr_gi,
                "train_group_signed": tr_gs,
                "val_group_impact": va_gi,
                "val_group_signed": va_gs,
                "test_group_impact": te_gi,
                "test_group_signed": te_gs,
                "scale": scale,
                "meta": meta,
            }
            atomic_save(payload, out_path)
            summary["flows"].append(meta)
            print(f"FLOW B{src}->B{dst} {task}: prims={len(prim_ids)} groups={len(t_groups)} scale={scale:.4f}", flush=True)

    atomic_json(summary, ARTIFACTS_DIR / "flow_summary.json")


if __name__ == "__main__":
    main()
