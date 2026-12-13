"""Direct sparse nonlinear native MLP parameter solver (Prox-AdamW Neuron Group Lasso) & FP32 CLIP evaluator."""
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F

import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from mhron60_common import MERGING_FR_ROOT, get_dataset
from stage2_slim import REPORTS_DIR
from stage2_slim.models import CapabilitySpaceModel
from stage2_v80.data_splits import BLOCKS, DEVICE, TASKS


def assert_dfunc_gate1b_passed(
    report_path: Optional[Path] = None,
    fvu_max_allowed: float = 0.12,
) -> float:
    """Hard blocker: refuse D_func decoding unless Gate 1B block-sum FVU <= fvu_max_allowed."""
    rpath = Path(report_path) if report_path is not None else (REPORTS_DIR / "gate1b_space_report.json")
    if not rpath.exists():
        raise RuntimeError(
            f"Hard Gate-1B D_func blocker triggered: missing Gate 1B report at {rpath}"
        )
    data = json.loads(rpath.read_text(encoding="utf-8"))
    fvu = float(data.get("lorentz_64d", {}).get("val_metrics", {}).get("val_block_sum_fvu_mean", 1.0))
    if (not math.isfinite(fvu)) or fvu > float(fvu_max_allowed):
        raise RuntimeError(
            f"Hard Gate-1B D_func blocker triggered: val_block_sum_fvu_mean={fvu:.6f} > {fvu_max_allowed:.6f} "
            f"(from {rpath}). D_func is blocked; use real frozen Stage-I RW sets in Route A."
        )
    return fvu


def extract_real_rw_set(
    groups: List[dict],
    raw_thetas: Dict[Tuple[int, int], torch.Tensor],
    raw_biases: Dict[Tuple[int, int], torch.Tensor],
    gids: List[int],
    device: torch.device = DEVICE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract executable frozen Stage-I RW parameters (r, b, tau, w, bias_sum) for group IDs."""
    r_l, b_l, t_l, w_l = [], [], [], []
    bias_sum = torch.zeros(768, device=device, dtype=torch.float32)
    for gid in gids:
        g = groups[int(gid)]
        key = (int(g["block"]), int(g["task_idx"]))
        if key not in raw_thetas:
            key = (int(g["block"]), g["task"])
        if g.get("is_bias", False):
            cb = g.get("const_bias")
            if cb is None:
                cb = raw_biases[key]
            bias_sum = bias_sum + cb.float().to(device)
        else:
            lids = torch.as_tensor(g["local_ids"], device=raw_thetas[key].device, dtype=torch.long)
            if len(lids) == 0:
                continue
            th = raw_thetas[key][lids].float().to(device)
            r_l.append(th[:, :768])
            b_l.append(th[:, 768])
            t_l.append(th[:, 769])
            w_l.append(th[:, 770:])
    if not r_l:
        empty_m = torch.empty((0, 768), device=device, dtype=torch.float32)
        empty_v = torch.empty((0,), device=device, dtype=torch.float32)
        return empty_m, empty_v, empty_v, empty_m, bias_sum
    return torch.cat(r_l, 0), torch.cat(b_l, 0), torch.cat(t_l, 0), torch.cat(w_l, 0), bias_sum


@torch.no_grad()
def decode_group_set_slots(
    model: CapabilitySpaceModel,
    z_all: torch.Tensor,
    sp_all: torch.Tensor,
    gids: List[int],
    gate1b_report_path: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a set of group IDs into stacked executable JumpReLU slots (r, b, tau, w)."""
    assert_dfunc_gate1b_passed(report_path=gate1b_report_path)
    if not gids:
        empty_m = torch.empty((0, 768), device=z_all.device, dtype=torch.float32)
        empty_v = torch.empty((0,), device=z_all.device, dtype=torch.float32)
        return empty_m, empty_v, empty_v, empty_m
    idx_t = torch.tensor(gids, device=z_all.device, dtype=torch.long)
    r_l, b_l, t_l, w_l = [], [], [], []
    for chunk in idx_t.split(128):
        r, b, tau, w = model.decode_slots(z_all[chunk], sp_all[chunk])
        r_l.append(r.reshape(-1, 768))
        b_l.append(b.reshape(-1))
        t_l.append(tau.reshape(-1))
        w_l.append(w.reshape(-1, 768))
    return torch.cat(r_l, 0), torch.cat(b_l, 0), torch.cat(t_l, 0), torch.cat(w_l, 0)


@torch.no_grad()
def eval_rw_slots(
    h_flat: torch.Tensor,
    slots: Tuple[torch.Tensor, ...],
    chunk: int = 8192,
) -> torch.Tensor:
    """Evaluate stacked hard JumpReLU RW slots (4-tuple or 5-tuple with bias_sum) on h_flat [N, 768]."""
    if len(slots) == 5:
        r, b, tau, w, bias_sum = slots
        bias_dev = bias_sum.float().to(h_flat.device)
    else:
        r, b, tau, w = slots
        bias_dev = None
    if len(r) == 0:
        if bias_dev is None:
            return torch.zeros_like(h_flat)
        return bias_dev.unsqueeze(0).expand(len(h_flat), -1).clone()
    out = torch.empty_like(h_flat)
    for p0 in range(0, len(h_flat), chunk):
        p1 = min(len(h_flat), p0 + chunk)
        hc = h_flat[p0:p1]
        pre = F.linear(hc, r, b)
        act = pre * (pre > tau)
        res = act @ w
        if bias_dev is not None:
            res = res + bias_dev
        out[p0:p1] = res
    return out


def get_ls2_vec(blk, device: torch.device) -> torch.Tensor:
    if hasattr(blk.ls_2, "gamma"):
        return blk.ls_2.gamma.detach().float().to(device)
    return torch.ones(768, device=device, dtype=torch.float32)


def solve_sparse_native_mlp(
    blk,
    h_opt: torch.Tensor,
    target_fn_or_slots,
    eps0_rms: float,
    lam: float = 6e-3,
    gamma: float = 1e-4,
    lr: float = 2e-4,
    prox_steps: int = 800,
    polish_steps: int = 250,
    batch_size: int = 2048,
    seed: int = 2026,
    eps_target_rms: float = 1e-4,
    fail_on_empty_support: bool = True,
) -> dict:
    """
    Solve non-linear Group-Lasso inverse problem from frozen CLIP base MLP W_0:
      min_{dW} E[||dF_{W0+dW}(h) - C_hat_S(h)||^2] / (E[||C_hat_S(h)||^2] + eps0^2)
               + lam * sum_{m=1}^{3072} ||(dW1[m,:], db1[m], ls2 * dW2[:,m])||_2 + gamma * ||dW||_F^2
    Uses metric-consistent Group-RMS Preconditioned Proximal Adam (Prox-GroupAdam) + support polishing.
    """
    dev = DEVICE
    mlp = blk.mlp
    w1_0 = mlp.c_fc.weight.detach().float().to(dev)
    b1_0 = mlp.c_fc.bias.detach().float().to(dev)
    w2_0 = mlp.c_proj.weight.detach().float().to(dev)
    b2_0 = mlp.c_proj.bias.detach().float().to(dev)
    ls2 = get_ls2_vec(blk, dev)
    ls2_safe = torch.where(ls2 < 0, ls2.clamp_max(-1e-6), ls2.clamp_min(1e-6))

    h_gpu = h_opt.float().to(dev)
    with torch.no_grad():
        if isinstance(target_fn_or_slots, tuple):
            tgt_gpu = eval_rw_slots(h_gpu, target_fn_or_slots)
        else:
            tgt_gpu = target_fn_or_slots(h_gpu).float().to(dev)

        y0_chunks = []
        for hc in h_gpu.split(8192):
            u0 = F.linear(hc, w1_0, b1_0)
            y0_chunks.append(ls2 * F.linear(mlp.gelu(u0), w2_0, b2_0))
        y0_gpu = torch.cat(y0_chunks, dim=0)
        tgt_ms = float(tgt_gpu.square().sum(dim=1).mean())
        tgt_rms = math.sqrt(max(tgt_ms, 0.0))
        tgt_centered = tgt_gpu - tgt_gpu.mean(dim=0, keepdim=True)
        centered_tgt_ms = float(tgt_centered.square().sum(dim=1).mean())
        centered_tgt_rms = math.sqrt(max(centered_tgt_ms, 0.0))
        if (not math.isfinite(tgt_rms)) or tgt_rms <= float(eps_target_rms):
            raise ValueError(
                f"Refusing near-zero/non-finite target in solve_sparse_native_mlp: "
                f"target_rms={tgt_rms:.6e} <= eps_target_rms={eps_target_rms:.6e}"
            )
        denom = tgt_ms + float(eps0_rms ** 2)

    dW1 = torch.zeros_like(w1_0, requires_grad=True)
    db1 = torch.zeros_like(b1_0, requires_grad=True)
    dV2 = torch.zeros_like(w2_0, requires_grad=True)       # physical output-scaled Write delta: ls2 * dW2
    db2_phys = torch.zeros_like(b2_0, requires_grad=True)  # physical output bias delta: ls2 * db2

    m_W1 = torch.zeros_like(dW1)
    m_b1 = torch.zeros_like(db1)
    m_V2 = torch.zeros_like(dV2)
    m_b2 = torch.zeros_like(db2_phys)
    v_grp = torch.zeros(w1_0.shape[0], device=dev, dtype=torch.float32)  # [3072]
    v_b2 = torch.zeros_like(db2_phys)

    rng = torch.Generator(device=dev).manual_seed(seed)
    n_tok = len(h_gpu)
    total_steps = prox_steps + polish_steps
    active_mask = torch.ones(w1_0.shape[0], device=dev, dtype=torch.bool)

    for st in range(1, total_steps + 1):
        if st <= prox_steps:
            cos_fac = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - 1) / max(prox_steps - 1, 1)))
            lam_t = lam * min(1.0, max(0.0, (st - 100) / 150.0))
        else:
            p_st = st - prox_steps
            cos_fac = 0.02 + 0.23 * 0.5 * (1.0 + math.cos(math.pi * (p_st - 1) / max(polish_steps - 1, 1)))
            lam_t = 0.0
        lr_cur = lr * cos_fac

        idx = torch.randint(0, n_tok, (min(batch_size, n_tok),), generator=rng, device=dev)
        hb = h_gpu[idx]
        tb = tgt_gpu[idx]
        y0b = y0_gpu[idx]

        u = F.linear(hb, w1_0 + dW1, b1_0 + db1)
        ymod = ls2 * F.linear(mlp.gelu(u), w2_0, b2_0) + F.linear(mlp.gelu(u), dV2, db2_phys)
        df = ymod - y0b
        rec_loss = (df - tb).square().sum(dim=1).mean() / denom
        reg_loss = gamma * (dW1.square().sum() + db1.square().sum() + dV2.square().sum() + db2_phys.square().sum())
        loss = rec_loss + reg_loss

        for p in (dW1, db1, dV2, db2_phys):
            p.grad = None
        loss.backward()

        with torch.no_grad():
            gW1, gb1, gV2, gb2 = dW1.grad, db1.grad, dV2.grad, db2_phys.grad
            if st > prox_steps:
                am_f = active_mask.to(torch.float32)
                gW1 = gW1 * am_f[:, None]
                gb1 = gb1 * am_f
                gV2 = gV2 * am_f[None, :]

            g_ms = (gW1.square().sum(dim=1) + gb1.square() + gV2.square().sum(dim=0)) / 1537.0
            m_W1.mul_(0.9).add_(gW1, alpha=0.1)
            m_b1.mul_(0.9).add_(gb1, alpha=0.1)
            m_V2.mul_(0.9).add_(gV2, alpha=0.1)
            m_b2.mul_(0.9).add_(gb2, alpha=0.1)

            v_grp.mul_(0.99).add_(g_ms, alpha=0.01)
            v_b2.mul_(0.999).addcmul_(gb2, gb2, value=0.001)

            bc1 = 1.0 - (0.9 ** st)
            bc2_grp = 1.0 - (0.99 ** st)
            bc2_b2 = 1.0 - (0.999 ** st)

            h_m = (v_grp / bc2_grp).sqrt() + 1e-8
            step_m = lr_cur / h_m

            dW1.add_(-(step_m[:, None] / bc1) * m_W1)
            db1.add_(-(step_m / bc1) * m_b1)
            dV2.add_(-(step_m[None, :] / bc1) * m_V2)
            db2_phys.add_(-(lr_cur / bc1) * m_b2 / ((v_b2 / bc2_b2).sqrt() + 1e-8))

            if st <= prox_steps and lam_t > 0.0:
                norm_m = torch.sqrt(dW1.square().sum(dim=1) + db1.square() + dV2.square().sum(dim=0) + 1e-24)
                shrink = (1.0 - (step_m * lam_t) / norm_m).clamp_min(0.0)
                dW1.mul_(shrink[:, None])
                db1.mul_(shrink)
                dV2.mul_(shrink[None, :])
            elif st > prox_steps:
                am_f = active_mask.to(torch.float32)
                dW1.mul_(am_f[:, None])
                db1.mul_(am_f)
                dV2.mul_(am_f[None, :])

            if st == prox_steps:
                neuron_norms_end = torch.sqrt(dW1.square().sum(dim=1) + db1.square() + dV2.square().sum(dim=0))
                active_mask = neuron_norms_end > 0.0

    with torch.no_grad():
        neuron_norms = torch.sqrt(dW1.square().sum(dim=1) + db1.square() + dV2.square().sum(dim=0))
        final_active = neuron_norms > 0.0
        k_active = int(final_active.sum())
        dW2 = dV2 / ls2_safe[:, None]
        db2 = db2_phys / ls2_safe

        solver_failed_all_zero_neurons = (k_active == 0) and (centered_tgt_rms > float(eps_target_rms))
        if solver_failed_all_zero_neurons and fail_on_empty_support:
            raise RuntimeError(
                f"solve_sparse_native_mlp failed with k_active=0 "
                f"(lam={lam}, target_rms={tgt_rms:.6e}, centered_target_rms={centered_tgt_rms:.6e})"
            )

        # Final training probe E_opt
        sq_err = 0.0
        for p0 in range(0, n_tok, 8192):
            p1 = min(n_tok, p0 + 8192)
            u = F.linear(h_gpu[p0:p1], w1_0 + dW1, b1_0 + db1)
            ymod = ls2 * F.linear(mlp.gelu(u), w2_0, b2_0) + F.linear(mlp.gelu(u), dV2, db2_phys)
            df = ymod - y0_gpu[p0:p1]
            sq_err += float((df - tgt_gpu[p0:p1]).square().sum(dtype=torch.float64))
        e_opt = sq_err / max((tgt_ms + float(eps0_rms ** 2)) * n_tok, 1e-12)

        read_delta_frob = float((dW1.square().sum() + db1.square().sum()).sqrt())
        write_delta_phys_frob = float(dV2.square().sum().sqrt())
        write_delta_raw_frob = float(dW2.square().sum().sqrt())
        bias_out_phys_l2 = float(db2_phys.square().sum().sqrt())
        bias_out_raw_l2 = float(db2.square().sum().sqrt())
        total_param_phys_frob = float(
            (dW1.square().sum() + db1.square().sum() + dV2.square().sum() + db2_phys.square().sum()).sqrt()
        )

    return {
        "dW1": dW1.detach().cpu(),
        "db1": db1.detach().cpu(),
        "dW2": dW2.detach().cpu(),
        "db2": db2.detach().cpu(),
        "k_active": k_active,
        "sparsity_active_frac": round(k_active / 3072.0, 5),
        "e_opt": e_opt,
        "param_l2": total_param_phys_frob,
        "read_delta_frob": read_delta_frob,
        "write_delta_phys_frob": write_delta_phys_frob,
        "write_delta_raw_frob": write_delta_raw_frob,
        "bias_out_phys_l2": bias_out_phys_l2,
        "bias_out_raw_l2": bias_out_raw_l2,
        "total_param_phys_frob": total_param_phys_frob,
        "target_rms": tgt_rms,
        "centered_target_rms": centered_tgt_rms,
        "solver_failed_all_zero_neurons": bool(solver_failed_all_zero_neurons),
    }


@torch.no_grad()
def eval_compiled_delta_on_states(
    blk,
    h_eval: torch.Tensor,
    params: dict,
    slots_or_fn,
    eps0_rms: float,
) -> dict:
    """Evaluate compiled native MLP delta vs target functional output on unseen states."""
    dev = DEVICE
    mlp = blk.mlp
    w1_0 = mlp.c_fc.weight.detach().float().to(dev)
    b1_0 = mlp.c_fc.bias.detach().float().to(dev)
    w2_0 = mlp.c_proj.weight.detach().float().to(dev)
    b2_0 = mlp.c_proj.bias.detach().float().to(dev)
    ls2 = get_ls2_vec(blk, dev)

    w1 = w1_0 + params["dW1"].to(dev)
    b1 = b1_0 + params["db1"].to(dev)
    w2 = w2_0 + params["dW2"].to(dev)
    b2 = b2_0 + params["db2"].to(dev)

    sq_err = 0.0
    sq_tgt = 0.0
    sq_nat = 0.0
    dot = 0.0
    sum_diff = torch.zeros(768, device=dev, dtype=torch.float64)
    sum_tgt = torch.zeros(768, device=dev, dtype=torch.float64)
    n_tok = len(h_eval)
    for p0 in range(0, n_tok, 8192):
        p1 = min(n_tok, p0 + 8192)
        hc = h_eval[p0:p1].float().to(dev)
        y0 = ls2 * F.linear(mlp.gelu(F.linear(hc, w1_0, b1_0)), w2_0, b2_0)
        y1 = ls2 * F.linear(mlp.gelu(F.linear(hc, w1, b1)), w2, b2)
        df = y1 - y0
        if isinstance(slots_or_fn, tuple):
            tc = eval_rw_slots(hc, slots_or_fn)
        else:
            tc = slots_or_fn(hc).float().to(dev)
        diff = df - tc
        sq_err += float(diff.square().sum(dtype=torch.float64))
        sq_tgt += float(tc.square().sum(dtype=torch.float64))
        sq_nat += float(df.square().sum(dtype=torch.float64))
        dot += float((df * tc).sum(dtype=torch.float64))
        sum_diff += diff.sum(dim=0, dtype=torch.float64)
        sum_tgt += tc.sum(dim=0, dtype=torch.float64)

    eps_tot = float(eps0_rms ** 2) * n_tok
    e_nat = sq_err / max(sq_tgt + eps_tot, 1e-12)
    mean_diff = sum_diff / max(n_tok, 1)
    mean_tgt = sum_tgt / max(n_tok, 1)
    sq_err_centered = max(sq_err - n_tok * float(mean_diff.square().sum()), 0.0)
    sq_tgt_centered = max(sq_tgt - n_tok * float(mean_tgt.square().sum()), 0.0)
    centered_e_nat = sq_err_centered / max(sq_tgt_centered + eps_tot, 1e-12)
    cossim = dot / (math.sqrt(max(sq_nat, 0.0)) * math.sqrt(max(sq_tgt, 0.0)) + eps_tot)
    ramp = math.sqrt(max(sq_nat, 0.0)) / (math.sqrt(max(sq_tgt, 0.0)) + math.sqrt(eps_tot))
    return {
        "e_native": e_nat,
        "centered_e_native": centered_e_nat,
        "cossim": cossim,
        "r_amp": ramp,
        "native_rms": math.sqrt(sq_nat / max(n_tok, 1)),
        "target_rms": math.sqrt(sq_tgt / max(n_tok, 1)),
        "centered_target_rms": math.sqrt(sq_tgt_centered / max(n_tok, 1)),
    }


@torch.no_grad()
def propagate_compiled_ln2(
    wrapper,
    hb4: torch.Tensor,
    target_layer_idx: int,
    native_params_by_layer: Optional[Dict[int, dict]] = None,
    rw_slots_by_layer: Optional[Dict[int, tuple]] = None,
) -> torch.Tensor:
    """Propagate hb4 [197, N_img, 768] in strict FP32 up to ln_2 of target_layer_idx (0=B5, 1=B6, 2=B7)."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    n_img = hb4.shape[1]
    out_chunks = []
    with torch.amp.autocast(device_type="cuda", enabled=False):
        for p0 in range(0, n_img, 32):
            p1 = min(n_img, p0 + 32)
            x = hb4[:, p0:p1].float().to(DEVICE)
            for l in range(target_layer_idx):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x_mid)
                if native_params_by_layer and l in native_params_by_layer:
                    pr = native_params_by_layer[l]
                    w1 = mlp.c_fc.weight.float() + pr["dW1"].to(DEVICE)
                    b1 = mlp.c_fc.bias.float() + pr["db1"].to(DEVICE)
                    w2 = mlp.c_proj.weight.float() + pr["dW2"].to(DEVICE)
                    b2 = mlp.c_proj.bias.float() + pr["db2"].to(DEVICE)
                    y_l = blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
                elif rw_slots_by_layer and l in rw_slots_by_layer:
                    y_base = blk.ls_2(mlp(h_l)).float()
                    h_flat = h_l.reshape(-1, 768)
                    rw_delta = eval_rw_slots(h_flat, rw_slots_by_layer[l]).reshape_as(h_l)
                    y_l = y_base + rw_delta
                else:
                    y_l = blk.ls_2(mlp(h_l)).float()
                x = x_mid + y_l
            blk_t = v.transformer.resblocks[blocks[target_layer_idx]]
            x_mid_t = x + blk_t.ls_1(blk_t.attention(blk_t.ln_1(x)))
            out_chunks.append(blk_t.ln_2(x_mid_t).permute(1, 0, 2).cpu())
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def evaluate_clip_test_datasets(
    wrapper,
    heads: dict,
    test_caches: Dict[str, dict],
    native_params_by_layer: Optional[Dict[int, dict]] = None,
    rw_slots_by_layer: Optional[Dict[int, tuple]] = None,
    expert_override: Optional[Tuple[dict, int]] = None,
    expert_layers: Tuple[int, ...] = (0, 1, 2),
    tail_expert_override: Optional[Tuple[dict, int]] = None,
) -> Dict[str, float]:
    """
    Strict FP32 end-to-end CLIP test_dataset evaluation.
    Any layer l in 0..7 not in custom override stays at frozen base CLIP W_0,
    unless tail_expert_override=(experts, task_idx) is passed for B8-B12 (l >= 3).
    """
    v = wrapper.visual
    blocks = wrapper.block_indices
    accs = {}
    with torch.amp.autocast(device_type="cuda", enabled=False):
        for task, cache in test_caches.items():
            hb4 = cache["hb4"]
            lbl = cache["labels"].to(DEVICE)
            head = heads[task]
            correct = 0
            total = int(lbl.numel())
            for p0 in range(0, total, 128):
                p1 = min(total, p0 + 128)
                x = hb4[:, p0:p1].float().to(DEVICE)
                for l in range(len(blocks)):
                    blk = v.transformer.resblocks[blocks[l]]
                    mlp = blk.mlp
                    x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x_mid)
                    if expert_override is not None and l in expert_layers:
                        ex, t_ex = expert_override
                        w1 = mlp.c_fc.weight.float() + ex["dW1"][t_ex, l].float()
                        b1 = mlp.c_fc.bias.float() + ex["db1"][t_ex, l].float()
                        w2 = mlp.c_proj.weight.float() + ex["dW2"][t_ex, l].float()
                        b2 = mlp.c_proj.bias.float() + ex["db2"][t_ex, l].float()
                        y_l = blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
                    elif native_params_by_layer and l in native_params_by_layer:
                        pr = native_params_by_layer[l]
                        w1 = mlp.c_fc.weight.float() + pr["dW1"].to(DEVICE)
                        b1 = mlp.c_fc.bias.float() + pr["db1"].to(DEVICE)
                        w2 = mlp.c_proj.weight.float() + pr["dW2"].to(DEVICE)
                        b2 = mlp.c_proj.bias.float() + pr["db2"].to(DEVICE)
                        y_l = blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
                    elif rw_slots_by_layer and l in rw_slots_by_layer:
                        y_base = blk.ls_2(mlp(h_l)).float()
                        rw_delta = eval_rw_slots(h_l.reshape(-1, 768), rw_slots_by_layer[l]).reshape_as(h_l)
                        y_l = y_base + rw_delta
                    elif tail_expert_override is not None and l >= 3:
                        tex, tt = tail_expert_override
                        w1 = mlp.c_fc.weight.float() + tex["dW1"][tt, l].float()
                        b1 = mlp.c_fc.bias.float() + tex["db1"][tt, l].float()
                        w2 = mlp.c_proj.weight.float() + tex["dW2"][tt, l].float()
                        b2 = mlp.c_proj.bias.float() + tex["db2"][tt, l].float()
                        y_l = blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()
                    else:
                        y_l = blk.ls_2(mlp(h_l)).float()
                    x = x_mid + y_l
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj.float()
                logits = head(xf)
                correct += int((logits.argmax(dim=-1) == lbl[p0:p1]).sum())
            accs[task] = round(100.0 * correct / max(total, 1), 3)
    return accs


@torch.no_grad()
def build_or_load_test_hb4_cache(wrapper, val_preprocess) -> Dict[str, dict]:
    """Extract strict FP32 B4 cache for untouched official test_dataset of MNIST, Cars, DTD."""
    from stage2_slim import ARTIFACTS_DIR
    from stage2_v80.data_splits import atomic_save

    cache_path = ARTIFACTS_DIR / "test_dataset_b4_fp32.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("[ClipTestCache] Extracting FP32 B4 cache for official test_dataset...", flush=True)
    data_loc = str(Path(MERGING_FR_ROOT) / "datasets")
    out = {}
    for task in TASKS:
        ds = get_dataset(task, val_preprocess, location=data_loc, batch_size=128, num_workers=2)
        loader = torch.utils.data.DataLoader(ds.test_dataset, batch_size=64, shuffle=False, num_workers=2)
        hb4s, lbls = [], []
        with torch.amp.autocast(device_type="cuda", enabled=False):
            for batch in loader:
                if isinstance(batch, (tuple, list)):
                    b_img, b_lbl = batch[0].to(DEVICE), batch[1].long()
                else:
                    b_img, b_lbl = batch["images"].to(DEVICE), batch["labels"].long()
                hb4s.append(wrapper.extract_b4(b_img.float(), use_bf16=False).cpu())
                lbls.append(b_lbl.cpu())
        out[task] = {"hb4": torch.cat(hb4s, dim=1), "labels": torch.cat(lbls, dim=0)}
        print(f"  cached test_dataset {task}: {len(out[task]['labels'])} imgs", flush=True)
    atomic_save(out, cache_path)
    return out
