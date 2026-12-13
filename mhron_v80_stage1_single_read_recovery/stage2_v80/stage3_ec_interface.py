"""Stage III EC Interface: Parent-centric differentiable native MLP mutation & calibration diagnostics."""
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_v80.data_splits import (
    ARTIFACTS_DIR,
    BLOCKS,
    DEVICE,
    TASKS,
    atomic_json,
    get_split_hb4,
    load_experts,
    load_v71_probe,
)
from stage2_v80.relations_and_groups import execute, forward_hidden

Params = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def base_params(blk) -> Params:
    m = blk.mlp
    return (
        m.c_fc.weight.detach().float().clone(),
        m.c_fc.bias.detach().float().clone(),
        m.c_proj.weight.detach().float().clone(),
        m.c_proj.bias.detach().float().clone(),
    )


def forward_native(q: torch.Tensor, params: Params, blk) -> torch.Tensor:
    w1, b1, w2, b2 = params
    return blk.ls_2(F.linear(blk.mlp.gelu(F.linear(q, w1, b1)), w2, b2))


def rel_err(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = target.square().sum(dtype=torch.float64).clamp_min(1e-12)
    return float((pred - target).square().sum(dtype=torch.float64) / denom)


@torch.no_grad()
def primal_parent_oracle(parent: Params, blk, q: torch.Tensor, target_y: torch.Tensor, ridge_frac: float = 1e-3) -> Tuple[Params, float, float]:
    """Parent-centered Primal Ridge Write Solver Oracle + effective rank & condition number."""
    w1, b1, w2, b2 = parent
    h = blk.mlp.gelu(F.linear(q, w1, b1))  # [N, 3072]
    # Note: ls_2 is elementwise scaling gamma; handle general ls_2 cleanly
    ones = torch.ones_like(target_y[:1])
    ls_scale = blk.ls_2(ones).squeeze(0).clamp_min(1e-8)
    res = (target_y - forward_native(q, parent, blk)) / ls_scale

    hc = h - h.mean(0)
    rc = res - res.mean(0)
    gram = hc.T @ hc
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    s_tot = eigvals.sum().clamp_min(1e-12)
    p = (eigvals / s_tot).clamp_min(1e-12)
    erank = float(torch.exp(-(p * p.log()).sum()))
    cond = float(eigvals.max() / eigvals.min().clamp_min(1e-12))

    reg = gram.diagonal().mean().clamp_min(1e-6) * ridge_frac
    factor = torch.linalg.cholesky(gram + torch.eye(len(gram), device=q.device) * reg)
    delta_w2 = torch.cholesky_solve(hc.T @ rc, factor)  # [3072, 768]
    delta_b2 = res.mean(0) - h.mean(0) @ delta_w2
    return (w1.clone(), b1.clone(), w2 + delta_w2.T, b2 + delta_b2), erank, cond


def mutate_native_mlp(
    parent: Params,
    blk,
    group_theta: torch.Tensor,
    eps: float,
    h_cal: torch.Tensor,
    steps: int = 240,
    lr: float = 8e-4,
    batch_tokens: int = 4096,
    trust_reg: float = 1e-5,
) -> Params:
    """
    Minimal parent-centric differentiable mutation operator (Stage III EC interface):
      Y_target(h_cal) = F_{W_k}(h_cal) + eps * C_g(h_cal)
      Optimize W starting from parent W_k via Adam.
    """
    with torch.no_grad():
        delta_target = eps * execute(h_cal, group_theta)
        y_parent = forward_native(h_cal, parent, blk)
        y_target = y_parent + delta_target
        scale = delta_target.square().mean().clamp_min(1e-8)

    params = tuple(p.detach().clone().requires_grad_(True) for p in parent)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=0.0, fused=True)
    n_tok = len(h_cal)
    bs = min(batch_tokens, n_tok)

    for step in range(1, steps + 1):
        prog = (step - 1) / max(steps, 1)
        cur_lr = lr * (0.0625 + 0.9375 * (math.cos(prog * math.pi / 2) ** 2))
        opt.param_groups[0]["lr"] = cur_lr
        idx = torch.randint(n_tok, (bs,), device=h_cal.device)
        q_b = h_cal[idx]
        pred = forward_native(q_b, params, blk)
        fit = (pred - y_target[idx]).square().mean() / scale
        reg = sum((p - p0).square().mean() for p, p0 in zip(params, parent))
        loss = fit + trust_reg * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    return tuple(p.detach() for p in params)


@torch.no_grad()
def clip_logits_with_native_params(wrapper, head_t, experts, task_idx: int, layer: int, hb4: torch.Tensor, params: Params) -> torch.Tensor:
    """Plug mutated native MLP weights directly into unmodified CLIP (zero wrappers)."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    x = hb4.to(DEVICE).float()
    for l in range(len(blocks)):
        blk = v.transformer.resblocks[blocks[l]]
        m = blk.mlp
        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        h_l = blk.ln_2(x)
        if l == layer:
            y = forward_native(h_l, params, blk)
        else:
            w1 = m.c_fc.weight.float() + experts["dW1"][task_idx, l].float()
            b1 = m.c_fc.bias.float() + experts["db1"][task_idx, l].float()
            w2 = m.c_proj.weight.float() + experts["dW2"][task_idx, l].float()
            b2 = m.c_proj.bias.float() + experts["db2"][task_idx, l].float()
            y = blk.ls_2(F.linear(m.gelu(F.linear(h_l, w1, b1)), w2, b2))
        x = x + y.float()
    xf = x.permute(1, 0, 2)
    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
    xf = v.ln_post(xf)
    if v.proj is not None:
        xf = xf @ v.proj.float()
    return head_t(xf)


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    manifest = json.loads((ARTIFACTS_DIR / "stage1_manifest.json").read_text())
    m_sha = manifest["manifest_sha256"]

    report: Dict[str, object] = {"manifest_sha256": m_sha, "blocks": {}, "calibration_sweep": {}}

    for block in BLOCKS:
        layer = block - 5
        blk = wrapper.visual.transformer.resblocks[wrapper.block_indices[layer]]
        w0 = base_params(blk)
        bd = torch.load(ARTIFACTS_DIR / f"B{block}_relations_groups.pt", map_location="cpu", weights_only=False)
        assert bd["manifest_sha256"] == m_sha
        theta_all = bd["theta"].to(DEVICE)

        # Calibration (audit3_sel) and held-out audit (audit3_int) hidden states (own-context AND base-context)
        cal_own = {}
        aud_own = {}
        hb4_aud = {}
        for t_idx in range(3):
            hb4_cal = get_split_hb4(probe, "audit3_sel", t_idx, n_imgs=64)
            hb4_aud[t_idx] = get_split_hb4(probe, "audit3_int", t_idx, n_imgs=64)
            cal_own[t_idx] = forward_hidden(wrapper, hb4_cal, experts, t_idx, block)
            aud_own[t_idx] = forward_hidden(wrapper, hb4_aud[t_idx], experts, t_idx, block)

        # Base-CLIP context for starting from W_0 on non-target interference checks
        cal_base_mix = torch.cat([forward_hidden(wrapper, get_split_hb4(probe, "audit3_sel", t, n_imgs=21), experts, None, block) for t in range(3)], dim=0)
        aud_base = {t: forward_hidden(wrapper, hb4_aud[t], experts, None, block) for t in range(3)}

        block_res = {"tasks": {}, "multistep_inheritance": {}, "undo_test": {}}
        selected_groups_for_chain = {}

        for t_idx, task in enumerate(TASKS):
            # Pick 5 certified groups with strong non-trivial target energy (mix of coherent & complementary)
            t_grps = [g for g in bd["groups"] if g["task_idx"] == t_idx]
            coh = sorted([g for g in t_grps if g["type"] == "coherent"], key=lambda x: -x["val_energy_share"])[:3]
            comp = sorted([g for g in t_grps if g["type"] == "complementary"], key=lambda x: -x["val_energy_share"])[:2]
            chosen = coh + comp
            if len(chosen) < 5:
                chosen = sorted(t_grps, key=lambda x: -x["val_energy_share"])[:5]
            selected_groups_for_chain[task] = chosen[0]

            # Combine own-task calibration + small base mix to guard unexcited background
            h_cal = torch.cat((cal_own[t_idx].flatten(0, 1), cal_base_mix.flatten(0, 1)[:2048]), dim=0)
            q_aud_t = aud_own[t_idx].flatten(0, 1)
            q_aud_other = torch.cat([aud_base[o].flatten(0, 1) for o in range(3) if o != t_idx], dim=0)

            y0_aud = forward_native(q_aud_t, w0, blk)
            y0_other = forward_native(q_aud_other, w0, blk)
            logits_base = clip_logits_with_native_params(wrapper, heads[task], experts, t_idx, layer, hb4_aud[t_idx], w0)

            grp_results = []
            for g in chosen:
                g_th = theta_all[g["global_ids"].to(DEVICE)]
                w1 = mutate_native_mlp(w0, blk, g_th, eps=1.0, h_cal=h_cal)

                with torch.no_grad():
                    cg_aud = execute(q_aud_t, g_th)
                    actual_diff = forward_native(q_aud_t, w1, blk) - y0_aud
                    e_edit = rel_err(actual_diff, cg_aud)

                    # Oracle comparison on same calibration tokens
                    y_cal_tgt = forward_native(h_cal, w0, blk) + execute(h_cal, g_th)
                    w_oracle, erank_h, cond_h = primal_parent_oracle(w0, blk, h_cal, y_cal_tgt)
                    oracle_diff = forward_native(q_aud_t, w_oracle, blk) - y0_aud
                    e_oracle = rel_err(oracle_diff, cg_aud)

                    # Non-target interference on other 2 tasks
                    other_shift = forward_native(q_aud_other, w1, blk) - y0_other
                    interference = float(other_shift.norm() / y0_other.norm().clamp_min(1e-9))

                    # Real CLIP logit shift
                    logits_mut = clip_logits_with_native_params(wrapper, heads[task], experts, t_idx, layer, hb4_aud[t_idx], w1)
                    logit_kl = float(
                        F.kl_div(logits_mut.log_softmax(dim=-1), logits_base.softmax(dim=-1).clamp_min(1e-8), reduction="batchmean")
                    )

                grp_results.append(
                    {
                        "group_id": g["group_id"],
                        "type": g["type"],
                        "size": g["size"],
                        "e_edit_gd": e_edit,
                        "e_edit_oracle": e_oracle,
                        "other_task_interference": interference,
                        "target_energy_norm": float(cg_aud.norm()),
                        "clip_logit_kl": logit_kl,
                        "param_rel_change": float(
                            sum((a - b).square().sum() for a, b in zip(w1, w0)).sqrt()
                            / sum(b.square().sum() for b in w0).sqrt()
                        ),
                    }
                )
            block_res["tasks"][task] = {
                "mean_e_edit_gd": sum(r["e_edit_gd"] for r in grp_results) / len(grp_results),
                "max_e_edit_gd": max(r["e_edit_gd"] for r in grp_results),
                "mean_e_edit_oracle": sum(r["e_edit_oracle"] for r in grp_results) / len(grp_results),
                "mean_interference": sum(r["other_task_interference"] for r in grp_results) / len(grp_results),
                "groups": grp_results,
            }
            print(
                f"STAGE3_IF B{block} {task}: mean_E_edit={block_res['tasks'][task]['mean_e_edit_gd']:.4f} "
                f"oracle={block_res['tasks'][task]['mean_e_edit_oracle']:.4f} "
                f"interf={block_res['tasks'][task]['mean_interference']:.4f}",
                flush=True,
            )

        # Multi-step parent inheritance: W0 -> (+MNIST group) W1 -> (+Cars group) W2
        g1 = selected_groups_for_chain["MNIST"]
        g2 = selected_groups_for_chain["Cars"]
        g1_th = theta_all[g1["global_ids"].to(DEVICE)]
        g2_th = theta_all[g2["global_ids"].to(DEVICE)]
        h_cal_12 = torch.cat((cal_own[0].flatten(0, 1), cal_own[1].flatten(0, 1), cal_base_mix.flatten(0, 1)[:2048]), dim=0)
        q_aud_12 = torch.cat((aud_own[0].flatten(0, 1), aud_own[1].flatten(0, 1)), dim=0)

        w1 = mutate_native_mlp(w0, blk, g1_th, eps=1.0, h_cal=h_cal_12)
        w2 = mutate_native_mlp(w1, blk, g2_th, eps=1.0, h_cal=h_cal_12)
        with torch.no_grad():
            c1 = execute(q_aud_12, g1_th)
            c2 = execute(q_aud_12, g2_th)
            f0 = forward_native(q_aud_12, w0, blk)
            f1 = forward_native(q_aud_12, w1, blk)
            f2 = forward_native(q_aud_12, w2, blk)
            block_res["multistep_inheritance"] = {
                "step1_e_edit": rel_err(f1 - f0, c1),
                "step2_incremental_e_edit": rel_err(f2 - f1, c2),
                "cumulative_e_edit": rel_err(f2 - f0, c1 + c2),
            }

        # Sign-flip undo test: W0 -> (+Cars group) W1 -> (-Cars group) W_undo
        h_cal_undo = torch.cat((cal_own[1].flatten(0, 1), cal_base_mix.flatten(0, 1)[:2048]), dim=0)
        q_aud_undo = aud_own[1].flatten(0, 1)
        w_pos = mutate_native_mlp(w0, blk, g2_th, eps=1.0, h_cal=h_cal_undo)
        w_undo = mutate_native_mlp(w_pos, blk, g2_th, eps=-1.0, h_cal=h_cal_undo)
        with torch.no_grad():
            f0_u = forward_native(q_aud_undo, w0, blk)
            fpos_u = forward_native(q_aud_undo, w_pos, blk)
            fundo_u = forward_native(q_aud_undo, w_undo, blk)
            c2_u = execute(q_aud_undo, g2_th)
            block_res["undo_test"] = {
                "forward_e_edit": rel_err(fpos_u - f0_u, c2_u),
                "residual_after_undo_vs_c2": rel_err(fundo_u - f0_u, torch.zeros_like(c2_u) + c2_u) if False else float((fundo_u - f0_u).square().sum() / c2_u.square().sum().clamp_min(1e-10)),
            }

        report["blocks"][str(block)] = block_res

        # P0-6 Calibration capacity sweep (N_cal in {6, 16, 32, 64}) on Cars group
        sweep_rows = []
        g_sweep = selected_groups_for_chain["Cars"]
        g_sw_th = theta_all[g_sweep["global_ids"].to(DEVICE)]
        q_sw_aud = aud_own[1].flatten(0, 1)
        f0_sw = forward_native(q_sw_aud, w0, blk)
        c_sw_aud = execute(q_sw_aud, g_sw_th)
        for n_cal in (6, 16, 32, 64):
            h_sub = cal_own[1][:n_cal].flatten(0, 1)
            w_gd = mutate_native_mlp(w0, blk, g_sw_th, eps=1.0, h_cal=h_sub)
            with torch.no_grad():
                y_tgt_sub = forward_native(h_sub, w0, blk) + execute(h_sub, g_sw_th)
                w_or, erank_h, cond_h = primal_parent_oracle(w0, blk, h_sub, y_tgt_sub)
                e_gd = rel_err(forward_native(q_sw_aud, w_gd, blk) - f0_sw, c_sw_aud)
                e_or = rel_err(forward_native(q_sw_aud, w_or, blk) - f0_sw, c_sw_aud)
            sweep_rows.append(
                {
                    "n_cal_imgs": n_cal,
                    "n_tokens": int(len(h_sub)),
                    "hidden_erank": erank_h,
                    "gram_cond": cond_h,
                    "e_edit_gd": e_gd,
                    "e_edit_oracle": e_or,
                }
            )
        report["calibration_sweep"][f"B{block}_Cars"] = sweep_rows
        print(f"CAL_SWEEP B{block}:", [(r["n_cal_imgs"], round(r["hidden_erank"], 1), round(r["e_edit_gd"], 4), round(r["e_edit_oracle"], 4)) for r in sweep_rows], flush=True)

    atomic_json(report, ARTIFACTS_DIR / "stage3_interface_audit.json")
    print("STAGE3_INTERFACE_AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
