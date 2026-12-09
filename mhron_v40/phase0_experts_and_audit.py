import argparse
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple
import torch
import torch.nn.functional as F

from mhron40_data import (
    DEFAULT_BLOCKS,
    FrozenCLIPMLPWrapper,
    TASKS_3,
    disable_tf32,
    evaluate_task,
    load_clip_and_heads,
    load_val_datasets,
)


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def _unpack_batch(batch):
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    return batch["images"], batch["labels"]


def _get_item_image(ds, idx: int) -> torch.Tensor:
    item = ds[idx]
    img = item[0] if isinstance(item, (tuple, list)) else item["images"]
    return img.float().cpu()


def _parse_steps_map(spec: str, tasks: Sequence[str], smoke: bool) -> Dict[str, int]:
    if smoke:
        return {t: 5 for t in tasks}
    out = {}
    for kv in spec.split(","):
        kv = kv.strip()
        if not kv:
            continue
        k, v = kv.split(":")
        out[k.strip()] = int(v.strip())
    return {t: out.get(t, 1000) for t in tasks}


def _atomic_save_json(obj: dict, path: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _deterministic_top_eigvecs(cov64: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric eigendecomposition in FP64 with descending order and deterministic sign."""
    evals, evecs = torch.linalg.eigh(cov64.double())
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]
    k_use = min(k, evecs.shape[1])
    V = evecs[:, :k_use]
    idx_max = torch.argmax(V.abs(), dim=0)
    signs = torch.where(V[idx_max, torch.arange(k_use, device=V.device)] >= 0.0, 1.0, -1.0)
    V = V * signs.unsqueeze(0)
    return V.float(), evals.float()


def train_pure_mlp_expert(
    task: str,
    wrapper: FrozenCLIPMLPWrapper,
    head,
    ds,
    device: torch.device,
    steps: int,
    lr: float,
    wd: float,
    eval_every: int,
    save_dir: str,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    L = len(wrapper.block_indices)
    dW1 = torch.zeros((L, 3072, 768), dtype=torch.float32, device=device, requires_grad=True)
    db1 = torch.zeros((L, 3072), dtype=torch.float32, device=device, requires_grad=True)
    dW2 = torch.zeros((L, 768, 3072), dtype=torch.float32, device=device, requires_grad=True)
    db2 = torch.zeros((L, 768), dtype=torch.float32, device=device, requires_grad=True)
    params = [dW1, db1, dW2, db2]

    disable_tf32()
    zs_val = evaluate_task(wrapper, head, ds.test_loader, device, use_bf16=False)
    print(f"[P0.1][{task}] zero-shot Val acc={zs_val['acc']:.2f}% ce={zs_val['ce']:.4f} (n={zs_val['n']})")

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    warmup = min(50, max(1, steps // 10))

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    it = _infinite_loader(ds.train_loader)

    best_acc = zs_val["acc"]
    best_ce = zs_val["ce"]
    best_step = 0
    best_state = {
        "dW1": dW1.detach().cpu().clone(),
        "db1": db1.detach().cpu().clone(),
        "dW2": dW2.detach().cpu().clone(),
        "db2": db2.detach().cpu().clone(),
    }

    t0 = time.time()
    for step in range(1, steps + 1):
        wrapper.eval()
        imgs, labels = _unpack_batch(next(it))
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        hb4 = wrapper.extract_b4(imgs, use_bf16=True)
        feats = wrapper.forward_from_b5(hb4, dW1, db1, dW2, db2, use_bf16=True)
        logits = head(feats)
        loss = F.cross_entropy(logits.float(), labels)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            disable_tf32()
            ev = evaluate_task(wrapper, head, ds.test_loader, device, dW1, db1, dW2, db2, use_bf16=False)
            elapsed = time.time() - t0
            print(
                f"[P0.1][{task}] step={step}/{steps} train_ce={loss.item():.4f} "
                f"val_acc={ev['acc']:.2f}% val_ce={ev['ce']:.4f} ({elapsed:.1f}s)"
            )
            if (ev["acc"] > best_acc + 1e-6) or (abs(ev["acc"] - best_acc) <= 1e-6 and ev["ce"] < best_ce):
                best_acc = ev["acc"]
                best_ce = ev["ce"]
                best_step = step
                best_state = {
                    "dW1": dW1.detach().cpu().clone(),
                    "db1": db1.detach().cpu().clone(),
                    "dW2": dW2.detach().cpu().clone(),
                    "db2": db2.detach().cpu().clone(),
                }

    # Verify strict b4 invariance and FP32 static export equivalence on a val batch
    disable_tf32()
    chk_imgs, _ = _unpack_batch(next(iter(ds.test_loader)))
    chk_imgs = chk_imgs[:16].to(device)
    bw = {k: v.to(device) for k, v in best_state.items()}
    with torch.no_grad():
        hb4_base = wrapper.extract_b4(chk_imgs, use_bf16=False)
        hb4_again = wrapper.extract_b4(chk_imgs, use_bf16=False)
        hb4_diff = float((hb4_base - hb4_again).abs().max().item())
        f_split = wrapper.forward(chk_imgs, bw["dW1"], bw["db1"], bw["dW2"], bw["db2"], use_bf16=False)
        f_merged = wrapper.forward_merged_fp32(chk_imgs, bw["dW1"], bw["db1"], bw["dW2"], bw["db2"])
        l_split = head(f_split)
        l_merged = head(f_merged)
        logit_diff = float((l_split - l_merged).abs().max().item())
        pred_agree = float((l_split.argmax(-1) == l_merged.argmax(-1)).float().mean().item())

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{task}_mlp_b5_b12.pt")
    torch.save(
        {
            "task": task,
            "block_indices": wrapper.block_indices,
            "best_step": best_step,
            "zero_shot_val": zs_val,
            "best_val": {"acc": best_acc, "ce": best_ce},
            "deltas": best_state,
        },
        ckpt_path,
    )
    meta = {
        "zero_shot_acc": float(zs_val["acc"]),
        "zero_shot_ce": float(zs_val["ce"]),
        "best_val_acc": float(best_acc),
        "best_val_ce": float(best_ce),
        "best_step": int(best_step),
        "steps_run": int(steps),
        "hb4_max_abs_diff": hb4_diff,
        "export_fp32_max_logit_diff": logit_diff,
        "export_pred_agree": pred_agree,
        "dW1_fro": float(best_state["dW1"].norm().item()),
        "dW2_fro": float(best_state["dW2"].norm().item()),
        "ckpt_path": ckpt_path,
    }
    return best_state, meta


def verify_b12_cls_truncation(wrapper: FrozenCLIPMLPWrapper, imgs: torch.Tensor) -> dict:
    """Verify resblocks[11] spatial token (tau >= 1) Jacobian onto 512D CLIP output is strictly zero."""
    hb4 = wrapper.extract_b4(imgs[:4], use_bf16=False)
    out = wrapper.forward_from_b5(hb4, use_bf16=False, return_y_handles=True)
    feats = out["feats"]
    y11 = out["y_hooks"][-1]  # [197, B, 768]
    grad_y11 = torch.autograd.grad((feats ** 2).sum(), y11, retain_graph=False)[0]
    cls_max = float(grad_y11[0].abs().max().item())
    spatial_max = float(grad_y11[1:].abs().max().item())
    print(f"[Gate-G0] B12 Jacobian check: cls_max={cls_max:.6e}, spatial_max(tau>=1)={spatial_max:.6e}")
    return {"cls_grad_max_abs": cls_max, "spatial_grad_max_abs": spatial_max}


def compute_stacked_svd_capacity(
    deltas_list: Sequence[Dict[str, torch.Tensor]],
    L: int,
    energy_thresh: float = 0.99,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[dict]]:
    """Compute per-layer stacked SVD across tasks for R_tilde ([T*3072, 769]) and W_out ([T*3072, 768])."""
    V_in_list: List[torch.Tensor] = []
    V_out_list: List[torch.Tensor] = []
    layer_stats: List[dict] = []

    for l in range(L):
        R_rows = torch.cat(
            [torch.cat([d["dW1"][l], d["db1"][l].unsqueeze(-1)], dim=-1) for d in deltas_list],
            dim=0,
        ).double()  # [T*3072, 769]
        W_rows = torch.cat([d["dW2"][l].t() for d in deltas_list], dim=0).double()  # [T*3072, 768]

        V_in_all, lam_in = _deterministic_top_eigvecs(R_rows.t() @ R_rows, k=769)
        if float(lam_in.sum().item()) <= 1e-18:
            r_in_90 = r_in_95 = r_in_99 = 0
        else:
            cum_in = torch.cumsum(lam_in, dim=0) / lam_in.sum().clamp_min(1e-24)
            r_in_90 = min(769, int((cum_in < 0.90).sum().item()) + 1)
            r_in_95 = min(769, int((cum_in < 0.95).sum().item()) + 1)
            r_in_99 = min(769, int((cum_in < energy_thresh).sum().item()) + 1)

        V_out_all, lam_out = _deterministic_top_eigvecs(W_rows.t() @ W_rows, k=768)
        if float(lam_out.sum().item()) <= 1e-18:
            r_out_90 = r_out_95 = r_out_99 = 0
        else:
            cum_out = torch.cumsum(lam_out, dim=0) / lam_out.sum().clamp_min(1e-24)
            r_out_90 = min(768, int((cum_out < 0.90).sum().item()) + 1)
            r_out_95 = min(768, int((cum_out < 0.95).sum().item()) + 1)
            r_out_99 = min(768, int((cum_out < energy_thresh).sum().item()) + 1)

        V_in_list.append(V_in_all[:, : max(1, r_in_99)].contiguous())
        V_out_list.append(V_out_all[:, : max(1, r_out_99)].contiguous())
        st = {
            "slot": l,
            "r_in_90": r_in_90,
            "r_in_95": r_in_95,
            "r_in_99": r_in_99,
            "r_out_90": r_out_90,
            "r_out_95": r_out_95,
            "r_out_99": r_out_99,
        }
        layer_stats.append(st)
        print(
            f"[P0.2] slot={l} (blk={DEFAULT_BLOCKS[l]}) "
            f"R_in_ranks=(90:{r_in_90}, 95:{r_in_95}, 99:{r_in_99}/769) "
            f"W_out_ranks=(90:{r_out_90}, 95:{r_out_95}, 99:{r_out_99}/768)"
        )
    return V_in_list, V_out_list, layer_stats


def sample_b_shared(
    datasets: Dict[str, object],
    tasks: Sequence[str],
    n_per_task: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, List[int]]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    imgs_all: List[torch.Tensor] = []
    dom_all: List[int] = []
    indices_meta: Dict[str, List[int]] = {}
    for t_id, task in enumerate(tasks):
        train_ds = datasets[task].train_dataset
        n_total = len(train_ds)
        n_pick = min(n_per_task, n_total)
        perm = torch.randperm(n_total, generator=gen)[:n_pick].tolist()
        indices_meta[task] = perm
        for idx in perm:
            imgs_all.append(_get_item_image(train_ds, idx))
            dom_all.append(t_id)
    return torch.stack(imgs_all, dim=0), torch.tensor(dom_all, dtype=torch.long), indices_meta


def build_offline_cache_and_fingerprints(
    wrapper: FrozenCLIPMLPWrapper,
    deltas_list: Sequence[Dict[str, torch.Tensor]],
    imgs_sh: torch.Tensor,
    dom_sh: torch.Tensor,
    device: torch.device,
    pass1_bs: int = 64,
    pass2_bs: int = 32,
) -> Tuple[dict, dict]:
    """
    Offline Pass 1 & Pass 2 over full B_shared:
      - Selects fixed 16 token indices per image
      - Extracts H0_sh (BF16), Sigma_in, base energy E_{t,l,i}, 99% act_mask, idle residual, collision stats
      - Computes Global Shared SVD bases (P_in_global, P_out_global, Q_vjp)
      - Computes exact FP32 Rank-2 factored offline fingerprints (A_fp, B_fp, f_bar_out) -> stored BF16
    """
    T = len(deltas_list)
    L = len(wrapper.block_indices)
    N_img = int(imgs_sh.shape[0])
    base = wrapper.get_base_mlp_params(device=device)
    W1_0, b1_0, W2_0, b2_0, ls2 = base["W1"], base["b1"], base["W2"], base["b2"], base["ls2"]

    # Effective Read/Write vectors in FP32 on GPU
    R0_tilde = torch.cat([W1_0, b1_0.unsqueeze(-1)], dim=-1)  # [L, 3072, 769]
    w0_eff = W2_0.permute(0, 2, 1) * ls2.unsqueeze(1)  # [L, 3072, 768]
    dR_tilde = torch.stack(
        [
            torch.cat([d["dW1"].to(device), d["db1"].to(device).unsqueeze(-1)], dim=-1)
            for d in deltas_list
        ],
        dim=0,
    )  # [T, L, 3072, 769]
    Rt_tilde = R0_tilde.unsqueeze(0) + dR_tilde
    dw_eff = torch.stack(
        [d["dW2"].to(device).permute(0, 2, 1) * ls2.unsqueeze(1) for d in deltas_list],
        dim=0,
    )  # [T, L, 3072, 768]
    db2_eff = torch.stack(
        [d["db2"].to(device) * ls2 for d in deltas_list],
        dim=0,
    )  # [T, L, 768]

    # Precompute pairwise norms for exact Rank-2 local energy
    w0_norm2 = (w0_eff * w0_eff).sum(dim=-1)  # [L, 3072]
    dw_norm2 = (dw_eff * dw_eff).sum(dim=-1)  # [T, L, 3072]
    w0_dw_dot = (w0_eff.unsqueeze(0) * dw_eff).sum(dim=-1)  # [T, L, 3072]

    # --- PASS 1: Extract H0_sh, fixed tau_idx, Sigma_in, energy E, and Global Covariances ---
    t_p1 = time.time()
    tau_idx = torch.zeros((N_img, 16), dtype=torch.long)
    H0_mid = [torch.empty((N_img, 16, 768), dtype=torch.bfloat16) for _ in range(L - 1)]
    H0_last = torch.empty((N_img, 1, 768), dtype=torch.bfloat16)

    Sigma_in = torch.zeros((L, 769, 769), dtype=torch.float64, device=device)
    C_in_sum = torch.zeros((768,), dtype=torch.float64, device=device)
    C_in_cov = torch.zeros((768, 768), dtype=torch.float64, device=device)
    C_in_cnt = 0
    C_out_cov = torch.zeros((768, 768), dtype=torch.float64, device=device)
    C_vjp_sum = torch.zeros((512,), dtype=torch.float64, device=device)
    C_vjp_cov = torch.zeros((512, 512), dtype=torch.float64, device=device)

    s11 = torch.zeros((T, L, 3072), dtype=torch.float64, device=device)
    s22 = torch.zeros((T, L, 3072), dtype=torch.float64, device=device)
    s12 = torch.zeros((T, L, 3072), dtype=torch.float64, device=device)
    tok_cnts = [0 for _ in range(L)]

    with torch.no_grad():
        for i0 in range(0, N_img, pass1_bs):
            i1 = min(N_img, i0 + pass1_bs)
            imgs_b = imgs_sh[i0:i1].to(device)
            hb4 = wrapper.extract_b4(imgs_b, use_bf16=False)
            out = wrapper.forward_from_b5(hb4, use_bf16=False, return_ln2=True)
            feats_b = out["feats"].double()  # [B, 512]
            C_vjp_sum += feats_b.sum(dim=0)
            C_vjp_cov += feats_b.t() @ feats_b

            ln2_list = out["ln2"]  # L * [B, 197, 768]
            # Rank spatial patches (1..196) by summed local RW energy across tasks and slots 0..L-2
            spatial_score = torch.zeros((i1 - i0, 196), dtype=torch.float32, device=device)
            for slot in range(L - 1):
                h_sp = ln2_list[slot][:, 1:, :].float().reshape(-1, 768)
                gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[slot]].mlp.gelu
                a0_sp = gelu_fn(F.linear(h_sp, W1_0[slot], b1_0[slot]))
                for t in range(T):
                    at_sp = gelu_fn(F.linear(h_sp, Rt_tilde[t, slot, :, :-1], Rt_tilde[t, slot, :, -1]))
                    y_sp = (at_sp - a0_sp) @ w0_eff[slot] + at_sp @ dw_eff[t, slot] + db2_eff[t, slot]
                    spatial_score += (y_sp * y_sp).sum(dim=-1).view(i1 - i0, 196)
            top15 = torch.topk(spatial_score, k=15, dim=1).indices + 1  # [B, 15]
            cls_col = torch.zeros((i1 - i0, 1), dtype=torch.long, device=device)
            tau_b = torch.cat([cls_col, top15], dim=1)  # [B, 16]
            tau_idx[i0:i1] = tau_b.cpu()

            for slot in range(L):
                h_full = ln2_list[slot].float()  # [B, 197, 768]
                if slot < L - 1:
                    b_idx = torch.arange(i1 - i0, device=device).unsqueeze(1)
                    h_sel = h_full[b_idx, tau_b]  # [B, 16, 768]
                    H0_mid[slot][i0:i1] = h_sel.to(torch.bfloat16).cpu()
                    h_flat = h_sel.reshape(-1, 768)
                else:
                    h_sel = h_full[:, 0:1, :]  # [B, 1, 768]
                    H0_last[i0:i1] = h_sel.to(torch.bfloat16).cpu()
                    h_flat = h_sel.reshape(-1, 768)

                n_tok = int(h_flat.shape[0])
                tok_cnts[slot] += n_tok
                h_tilde = torch.cat([h_flat, torch.ones((n_tok, 1), device=device)], dim=-1)  # [N, 769]
                Sigma_in[slot] += h_tilde.double().t() @ h_tilde.double()
                C_in_sum += h_flat.double().sum(dim=0)
                C_in_cov += h_flat.double().t() @ h_flat.double()
                C_in_cnt += n_tok

                gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[slot]].mlp.gelu
                a0 = gelu_fn(h_tilde @ R0_tilde[slot].t())  # [N, 3072]
                for t in range(T):
                    at = gelu_fn(h_tilde @ Rt_tilde[t, slot].t())
                    da = at - a0
                    s11[t, slot] += (da * da).double().sum(dim=0)
                    s22[t, slot] += (at * at).double().sum(dim=0)
                    s12[t, slot] += (da * at).double().sum(dim=0)
                    f_tot = da @ w0_eff[slot] + at @ dw_eff[t, slot] + db2_eff[t, slot]
                    C_out_cov += f_tot.double().t() @ f_tot.double()

    for slot in range(L):
        Sigma_in[slot] = Sigma_in[slot] / float(tok_cnts[slot]) + 1e-4 * torch.eye(769, dtype=torch.float64, device=device)

    # Energy E_{t,l,i} and 99% active mask + 1% idle residual
    denom_t = torch.tensor(tok_cnts, dtype=torch.float64, device=device).view(1, L, 1)
    E_tli = (
        (s11 * w0_norm2.double().unsqueeze(0) + s22 * dw_norm2.double() + 2.0 * s12 * w0_dw_dot.double()) / denom_t
    ).clamp_min(0.0).float()  # [T, L, 3072]

    act_mask = torch.zeros((T, L, 3072), dtype=torch.bool, device=device)
    for t in range(T):
        for slot in range(L):
            e_row = E_tli[t, slot]
            tot = e_row.sum()
            if float(tot.item()) <= 1e-18:
                continue
            vals, idx_sort = torch.sort(e_row, descending=True)
            cum = torch.cumsum(vals, dim=0) / tot
            n_keep = min(3072, int((cum < 0.99).sum().item()) + 1)
            act_mask[t, slot, idx_sort[:n_keep]] = True

    act_mask_flat = act_mask.reshape(T, L * 3072)
    E_flat = E_tli.reshape(T, L * 3072)
    eta_flat = act_mask_flat.float() * torch.sqrt(E_flat.clamp_min(0.0))

    idle_mask = ~act_mask  # [T, L, 3072]
    res_dW1 = torch.stack([d["dW1"].to(device) * idle_mask[t].unsqueeze(-1).float() for t, d in enumerate(deltas_list)], dim=0)
    res_db1 = torch.stack([d["db1"].to(device) * idle_mask[t].float() for t, d in enumerate(deltas_list)], dim=0)
    res_dW2 = torch.stack([d["dW2"].to(device) * idle_mask[t].unsqueeze(1).float() for t, d in enumerate(deltas_list)], dim=0)

    slot_active_cnt = act_mask_flat.sum(dim=0)  # [24576]
    # High-energy collision (neurons in top-90% energy for >=2 tasks)
    top90_mask = torch.zeros((T, L, 3072), dtype=torch.bool, device=device)
    for t in range(T):
        for slot in range(L):
            e_row = E_tli[t, slot]
            tot = e_row.sum()
            if float(tot.item()) > 1e-18:
                vals, idx_sort = torch.sort(e_row, descending=True)
                cum = torch.cumsum(vals, dim=0) / tot
                n90 = min(3072, int((cum < 0.90).sum().item()) + 1)
                top90_mask[t, slot, idx_sort[:n90]] = True
    top90_cnt = top90_mask.reshape(T, L * 3072).sum(dim=0)

    # Global Shared SVD Bases
    mean_in = C_in_sum / float(C_in_cnt)
    C_in_centered = C_in_cov / float(C_in_cnt) - torch.outer(mean_in, mean_in)
    P_in_global, _ = _deterministic_top_eigvecs(C_in_centered, k=64)  # [768, 64]
    P_out_global, _ = _deterministic_top_eigvecs(C_out_cov / float(T * C_in_cnt), k=64)  # [768, 64]
    mean_v = C_vjp_sum / float(N_img)
    C_vjp_centered = C_vjp_cov / float(N_img) - torch.outer(mean_v, mean_v)
    Q_vjp, _ = _deterministic_top_eigvecs(C_vjp_centered, k=32)  # [512, 32]

    print(
        f"[P0.3] Pass 1 done in {time.time() - t_p1:.1f}s | active_frac={float(act_mask_flat.float().mean().item()):.3f} "
        f"| ge2_act={float((slot_active_cnt >= 2).float().mean().item()):.3f} "
        f"| ge2_top90={float((top90_cnt >= 2).float().mean().item()):.3f}"
    )

    # --- PASS 2: Layer-shared VJP + Exact Rank-2 Offline Fingerprints (A_fp, B_fp, f_bar_out) ---
    t_p2 = time.time()
    w0_pout = w0_eff @ P_out_global  # [L, 3072, 64]
    dw_pout = dw_eff @ P_out_global  # [T, L, 3072, 64]

    sum_w = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
    sum_wh = torch.zeros((T, L, 3072, 64), dtype=torch.float32, device=device)
    sum_wh2 = torch.zeros((T, L, 3072, 64), dtype=torch.float32, device=device)
    sum_wdom = torch.zeros((T, L, 3072, T), dtype=torch.float32, device=device)
    C1 = torch.zeros((T, L, 3072, 64), dtype=torch.float32, device=device)
    C2 = torch.zeros((T, L, 3072, 64), dtype=torch.float32, device=device)
    M_down = torch.zeros((T, L, 3072, 64, 32), dtype=torch.float32, device=device)

    sum_da = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
    sum_at = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
    sum_da_pos = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
    sum_at_pos = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)
    pos_cnt = torch.zeros((T, L, 3072), dtype=torch.float32, device=device)

    for i0 in range(0, N_img, pass2_bs):
        i1 = min(N_img, i0 + pass2_bs)
        B = i1 - i0
        imgs_b = imgs_sh[i0:i1].to(device)
        dom_b = dom_sh[i0:i1].to(device)  # [B]
        tau_b = tau_idx[i0:i1].to(device)  # [B, 16]

        hb4 = wrapper.extract_b4(imgs_b, use_bf16=False)
        out = wrapper.forward_from_b5(hb4, use_bf16=False, return_y_handles=True)
        v_proj = out["feats"] @ Q_vjp  # [B, 32]
        y_hooks = out["y_hooks"]  # L * [197, B, 768]

        # Extract G_l [N_tok, 768, 32] across all L layers simultaneously using 32 VJPs
        G_layers: List[torch.Tensor] = [None] * L  # type: ignore
        for q in range(32):
            grads = torch.autograd.grad(v_proj[:, q].sum(), y_hooks, retain_graph=(q < 31))
            for slot in range(L):
                g_full = grads[slot].detach().permute(1, 0, 2)  # [B, 197, 768]
                if slot < L - 1:
                    b_idx = torch.arange(B, device=device).unsqueeze(1)
                    g_sel = g_full[b_idx, tau_b].reshape(-1, 768)
                else:
                    g_sel = g_full[:, 0:1, :].reshape(-1, 768)
                if q == 0:
                    K_tok = 16 if slot < L - 1 else 1
                    G_layers[slot] = torch.empty((B * K_tok, 768, 32), dtype=torch.float32, device=device)
                G_layers[slot][:, :, q] = g_sel

        with torch.no_grad():
            for slot in range(L):
                K_tok = 16 if slot < L - 1 else 1
                h_sel = (H0_mid[slot][i0:i1] if slot < L - 1 else H0_last[i0:i1]).to(device).float()  # [B, K_tok, 768]
                h_flat = h_sel.reshape(-1, 768)  # [N_b, 768]
                N_b = int(h_flat.shape[0])
                h_tilde = torch.cat([h_flat, torch.ones((N_b, 1), device=device)], dim=-1)
                h_hat = h_flat @ P_in_global  # [N_b, 64]
                h_hat_sq = h_hat * h_hat
                dom_tok = dom_b.unsqueeze(1).expand(B, K_tok).reshape(-1)  # [N_b]
                dom_onehot = F.one_hot(dom_tok, num_classes=T).float()  # [N_b, T]

                G_l = G_layers[slot]  # [N_b, 768, 32]
                # Contract G_l with base w0_eff once for this layer (3072 chunked 512)
                gelu_fn = wrapper.visual.transformer.resblocks[wrapper.block_indices[slot]].mlp.gelu
                a0 = gelu_fn(h_tilde @ R0_tilde[slot].t())  # [N_b, 3072]

                g_w0_chunks = [
                    torch.einsum("ndq,id->niq", G_l, w0_eff[slot, c0 : min(3072, c0 + 512)])
                    for c0 in range(0, 3072, 512)
                ]

                for t in range(T):
                    at = gelu_fn(h_tilde @ Rt_tilde[t, slot].t())  # [N_b, 3072]
                    da = at - a0

                    omega2 = (
                        w0_norm2[slot].unsqueeze(0) * (da * da)
                        + dw_norm2[t, slot].unsqueeze(0) * (at * at)
                        + 2.0 * w0_dw_dot[t, slot].unsqueeze(0) * (da * at)
                    ).clamp_min(0.0)
                    omega = torch.sqrt(omega2)  # [N_b, 3072]

                    sum_w[t, slot] += omega.sum(dim=0)
                    sum_wh[t, slot] += omega.t() @ h_hat
                    sum_wh2[t, slot] += omega.t() @ h_hat_sq
                    sum_wdom[t, slot] += omega.t() @ dom_onehot

                    C1[t, slot] += da.t() @ h_hat
                    C2[t, slot] += at.t() @ h_hat

                    # Sign tracking for f_bar_out (plus positive-half fallback)
                    sum_da[t, slot] += da.sum(dim=0)
                    sum_at[t, slot] += at.sum(dim=0)
                    proj_sign = (da * w0_dw_dot[t, slot].unsqueeze(0)) + (at * dw_norm2[t, slot].unsqueeze(0))
                    # Fallback reference direction: where f_i aligns positively with main axis (da + at > 0)
                    pos_m = (da + at > 0).float()
                    sum_da_pos[t, slot] += (da * pos_m).sum(dim=0)
                    sum_at_pos[t, slot] += (at * pos_m).sum(dim=0)
                    pos_cnt[t, slot] += pos_m.sum(dim=0)

                    for c_idx, c0 in enumerate(range(0, 3072, 512)):
                        c1 = min(3072, c0 + 512)
                        g_w0_c = g_w0_chunks[c_idx]  # [N_b, C, 32]
                        g_dw_c = torch.einsum("ndq,id->niq", G_l, dw_eff[t, slot, c0:c1])
                        da_h = torch.einsum("ni,nc->nic", da[:, c0:c1], h_hat)  # [N_b, C, 64]
                        at_h = torch.einsum("ni,nc->nic", at[:, c0:c1], h_hat)  # [N_b, C, 64]
                        M_down[t, slot, c0:c1] += (
                            torch.einsum("nic,niq->icq", da_h, g_w0_c)
                            + torch.einsum("nic,niq->icq", at_h, g_dw_c)
                        )

    with torch.no_grad():
        eps = 1e-12
        mu_R = sum_wh / (sum_w.unsqueeze(-1) + eps)  # [T, L, 3072, 64]
        var_R = (sum_wh2 / (sum_w.unsqueeze(-1) + eps) - mu_R * mu_R).clamp_min(0.0)
        sigma_R = torch.sqrt(var_R + eps)
        rho = sum_wdom / (sum_w.unsqueeze(-1) + eps)  # [T, L, 3072, T]
        A_fp = torch.cat([mu_R, sigma_R, rho], dim=-1).reshape(T, L * 3072, 128 + T)  # [T, 24576, 131]

        M_local = (
            torch.einsum("tlic,lid->tlicd", C1, w0_pout)
            + torch.einsum("tlic,tlid->tlicd", C2, dw_pout)
        )  # [T, L, 3072, 64, 64]
        loc_norm = torch.sqrt((M_local * M_local).sum(dim=(-2, -1), keepdim=True).clamp_min(0.0)) + eps
        M_local_normed = (M_local / loc_norm).reshape(T, L * 3072, 64 * 64)

        down_norm = torch.sqrt((M_down * M_down).sum(dim=(-2, -1), keepdim=True).clamp_min(0.0)) + eps
        M_down_normed = (M_down / down_norm).reshape(T, L * 3072, 64 * 32)
        B_fp = torch.cat([M_local_normed, M_down_normed], dim=-1)  # [T, 24576, 6144]

        # Dominant write vector f_bar_out with positive-half fallback when near-zero bipolar
        da_m = sum_da / denom_t
        at_m = sum_at / denom_t
        f_bar = da_m.unsqueeze(-1) * w0_eff.unsqueeze(0) + at_m.unsqueeze(-1) * dw_eff  # [T, L, 3072, 768]
        f_bar_norm = torch.sqrt((f_bar * f_bar).sum(dim=-1, keepdim=True))
        need_fb = f_bar_norm < (1e-4 * torch.sqrt(E_tli.clamp_min(0.0)).unsqueeze(-1) + 1e-12)
        da_pm = sum_da_pos / pos_cnt.clamp_min(1.0)
        at_pm = sum_at_pos / pos_cnt.clamp_min(1.0)
        f_bar_fb = da_pm.unsqueeze(-1) * w0_eff.unsqueeze(0) + at_pm.unsqueeze(-1) * dw_eff
        f_bar_out = torch.where(need_fb, f_bar_fb, f_bar).reshape(T, L * 3072, 768)

        nan_check = (
            int(torch.isnan(A_fp).sum().item())
            + int(torch.isnan(B_fp).sum().item())
            + int(torch.isnan(f_bar_out).sum().item())
        )
        print(
            f"[P0.3] Pass 2 done in {time.time() - t_p2:.1f}s | A_fp={tuple(A_fp.shape)} "
            f"| B_fp={tuple(B_fp.shape)} | nan_count={nan_check}"
        )

    cache_payload = {
        "block_indices": wrapper.block_indices,
        "N_img": N_img,
        "dom_sh": dom_sh.cpu(),
        "tau_idx": tau_idx.cpu(),
        "H0_mid": [x.cpu() for x in H0_mid],
        "H0_last": H0_last.cpu(),
        "Sigma_in": Sigma_in.float().cpu(),
        "P_in_global": P_in_global.cpu(),
        "P_out_global": P_out_global.cpu(),
        "Q_vjp": Q_vjp.cpu(),
        "E_flat": E_flat.cpu(),
        "act_mask": act_mask_flat.cpu(),
        "eta_flat": eta_flat.cpu(),
        "res_dW1": res_dW1.cpu(),
        "res_db1": res_db1.cpu(),
        "res_dW2": res_dW2.cpu(),
        "dc_db2": torch.stack([d["db2"].cpu() for d in deltas_list], dim=0),
        "A_fp": A_fp.to(torch.bfloat16).cpu(),
        "B_fp": B_fp.to(torch.bfloat16).cpu(),
        "f_bar_out": f_bar_out.to(torch.bfloat16).cpu(),
    }
    audit_stats = {
        "act_frac_mean": float(act_mask_flat.float().mean().item()),
        "act_frac_per_task": [float(act_mask_flat[t].float().mean().item()) for t in range(T)],
        "ge2_act_frac": float((slot_active_cnt >= 2).float().mean().item()),
        "eq3_act_frac": float((slot_active_cnt == T).float().mean().item()),
        "ge2_top90_frac": float((top90_cnt >= 2).float().mean().item()),
        "eq3_top90_frac": float((top90_cnt == T).float().mean().item()),
        "nan_count": nan_check,
        "A_fp_shape": list(A_fp.shape),
        "B_fp_shape": list(B_fp.shape),
    }
    return cache_payload, audit_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, default="DTD,Cars,MNIST")
    parser.add_argument("--out_dir", type=str, default="/root/autodl-tmp/mhron_v40/phase0")
    parser.add_argument("--steps_map", type=str, default="DTD:800,Cars:1500,MNIST:1200")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--n_shared_per_task", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_state = disable_tf32()

    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    steps_map = _parse_steps_map(args.steps_map, tasks, args.smoke)
    if args.smoke:
        args.n_shared_per_task = 16
        args.eval_every = 5

    os.makedirs(args.out_dir, exist_ok=True)
    enc, heads = load_clip_and_heads(tasks=tasks, device=device)
    datasets = load_val_datasets(enc.train_preprocess, tasks=tasks, batch_size=args.batch_size)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, block_indices=DEFAULT_BLOCKS).to(device)
    wrapper.eval()

    experts_dir = os.path.join(args.out_dir, "experts")
    deltas_list: List[Dict[str, torch.Tensor]] = []
    experts_meta: Dict[str, dict] = {}
    for task in tasks:
        ds = datasets[task]
        print(f"=== [P0.1] Fine-tuning pure B5-B12 MLP expert: {task} (train={len(ds.train_dataset)}, val={len(ds.test_loader.dataset)}, steps={steps_map[task]}) ===")
        deltas_t, meta_t = train_pure_mlp_expert(
            task=task,
            wrapper=wrapper,
            head=heads[task],
            ds=ds,
            device=device,
            steps=steps_map[task],
            lr=args.lr,
            wd=args.wd,
            eval_every=args.eval_every,
            save_dir=experts_dir,
        )
        deltas_list.append(deltas_t)
        experts_meta[task] = meta_t

    # Build balanced B_shared strictly from train_dataset
    imgs_sh, dom_sh, sh_indices = sample_b_shared(datasets, tasks, args.n_shared_per_task, args.seed)
    b12_check = verify_b12_cls_truncation(wrapper, imgs_sh[:8].to(device))
    V_in_list, V_out_list, svd_stats = compute_stacked_svd_capacity(deltas_list, L=len(DEFAULT_BLOCKS))

    pass1_bs = 64 if not args.smoke else 16
    pass2_bs = 32 if not args.smoke else 16
    cache_payload, fp_audit = build_offline_cache_and_fingerprints(
        wrapper=wrapper,
        deltas_list=deltas_list,
        imgs_sh=imgs_sh,
        dom_sh=dom_sh,
        device=device,
        pass1_bs=pass1_bs,
        pass2_bs=pass2_bs,
    )
    cache_payload["tasks"] = list(tasks)
    cache_payload["b_shared_indices"] = sh_indices
    cache_payload["V_in_list"] = [v.cpu() for v in V_in_list]
    cache_payload["V_out_list"] = [v.cpu() for v in V_out_list]
    cache_payload["svd_stats"] = svd_stats

    cache_path = os.path.join(args.out_dir, "offline_cache.pt")
    torch.save(cache_payload, cache_path)

    gate_g0_pass = (
        all(m["hb4_max_abs_diff"] == 0.0 and m["export_pred_agree"] == 1.0 for m in experts_meta.values())
        and b12_check["spatial_grad_max_abs"] == 0.0
        and b12_check["cls_grad_max_abs"] > 0.0
        and fp_audit["nan_count"] == 0
    )

    report = {
        "tasks": list(tasks),
        "smoke": bool(args.smoke),
        "tf32_state": tf32_state,
        "block_indices": list(DEFAULT_BLOCKS),
        "experts": experts_meta,
        "b12_jacobian_check": b12_check,
        "stacked_svd_capacity": svd_stats,
        "fingerprint_and_collision_audit": fp_audit,
        "offline_cache_path": cache_path,
        "GATE_G0_PASS": bool(gate_g0_pass),
    }
    report_path = os.path.join(args.out_dir, "gate_g0_report.json")
    _atomic_save_json(report, report_path)
    print(f"=== [Phase 0 COMPLETE] GATE_G0_PASS={gate_g0_pass} | report={report_path} ===")


if __name__ == "__main__":
    main()
