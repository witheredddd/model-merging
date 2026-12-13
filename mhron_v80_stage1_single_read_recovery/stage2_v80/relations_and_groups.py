"""Identity-sign separated dual-view relations and verified multi-primitive Capability Groups."""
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
    WIDTH,
    atomic_json,
    atomic_save,
    get_split_hb4,
    load_experts,
    load_v71_probe,
)
from stage2_v80.stage1_freeze import load_frozen_block_theta


def activate(q: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    pre = F.linear(q, theta[:, :768], theta[:, 768])
    return pre * (pre > theta[:, 769])


def execute(q: torch.Tensor, theta: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
    out = activate(q, theta) @ theta[:, 770:]
    if bias is not None:
        out = out + bias
    return out


@torch.no_grad()
def forward_hidden(wrapper, hb4: torch.Tensor, experts: dict, task_idx, block: int) -> torch.Tensor:
    layer = block - 5
    return torch.cat(
        [sup.forward_to_block_ln2_fp32(wrapper, x.to(DEVICE), experts, task_idx, layer) for x in hb4.split(16, 1)],
        dim=0,
    )


@torch.no_grad()
def compute_responses_and_support(h_imgs: torch.Tensor, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute token-normalized activation matrix [N_prim, N_tok], token counts, and image counts."""
    n_img, n_tok, _ = h_imgs.shape
    q = h_imgs.flatten(0, 1)
    n_prim = len(theta)
    act_normed = torch.empty((n_prim, n_img * n_tok), device=DEVICE, dtype=torch.float32)
    tok_count = torch.empty(n_prim, device=DEVICE, dtype=torch.long)
    img_count = torch.empty(n_prim, device=DEVICE, dtype=torch.long)
    for i0 in range(0, n_prim, 1024):
        i1 = min(n_prim, i0 + 1024)
        a = activate(q, theta[i0:i1]).T  # [chunk, n_img*n_tok]
        tok_count[i0:i1] = (a > 0).sum(1)
        img_count[i0:i1] = (a.view(-1, n_img, n_tok) > 0).any(dim=2).sum(1)
        act_normed[i0:i1] = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return act_normed, tok_count, img_count


@torch.no_grad()
def compute_own_stats(h_own: torch.Tensor, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute own-task activation norm matrix, token/image counts, and energy on own images."""
    n_img, n_tok, _ = h_own.shape
    q = h_own.flatten(0, 1)
    a = activate(q, theta).T  # [WIDTH, N_tok]
    tok_cnt = (a > 0).sum(1)
    img_cnt = (a.view(WIDTH, n_img, n_tok) > 0).any(dim=2).sum(1)
    w_sq = theta[:, 770:].square().sum(1)
    energy = a.square().sum(1) * w_sq
    a_bin = (a > 0).float()
    return a / a.norm(dim=1, keepdim=True).clamp_min(1e-12), a_bin, tok_cnt, energy


@torch.no_grad()
def build_unsigned_relations(
    a_A: torch.Tensor,
    a_B: torch.Tensor,
    w: torch.Tensor,
    supported: torch.Tensor,
) -> dict:
    """Build 64-slot dual-view candidates using unsigned identity |cos(a)cos(w)| while saving signed s_ij & w_cos."""
    n = len(w)
    ids = torch.where(supported)[0]
    edges = torch.zeros((n, 64), device=DEVICE, dtype=torch.long)
    valid = torch.zeros((n, 64), device=DEVICE, dtype=torch.bool)
    u_views = torch.zeros((n, 2, 64), device=DEVICE, dtype=torch.float32)
    s_views = torch.zeros((n, 2, 64), device=DEVICE, dtype=torch.float32)
    rho_views = torch.zeros((n, 2, 64), device=DEVICE, dtype=torch.float32)
    w_cos_out = torch.zeros((n, 64), device=DEVICE, dtype=torch.float32)

    all_ids = torch.arange(n, device=DEVICE)
    for ix in ids.split(384):
        avail = supported[None] & (ix[:, None] != all_ids[None, :])
        wc = w[ix] @ w.T
        wc_abs = wc.abs()
        ra = a_A[ix] @ a_A.T
        rb = a_B[ix] @ a_B.T
        sa = ra * wc
        sb = rb * wc
        ua = ra * wc_abs
        ub = rb * wc_abs
        u_min = torch.minimum(ua, ub)
        u_max = torch.maximum(ua, ub)
        r_max = torch.maximum(ra, rb)

        def take(slot_idx: int, score: torch.Tensor, cond: torch.Tensor):
            m = cond & avail
            chosen = score.masked_fill(~m, -torch.inf).topk(16, dim=1).indices
            keep = m.gather(1, chosen)
            sl = slice(slot_idx * 16, slot_idx * 16 + 16)
            edges[ix, sl] = chosen
            valid[ix, sl] = keep
            u_views[ix, 0, sl] = ua.gather(1, chosen)
            u_views[ix, 1, sl] = ub.gather(1, chosen)
            s_views[ix, 0, sl] = sa.gather(1, chosen)
            s_views[ix, 1, sl] = sb.gather(1, chosen)
            rho_views[ix, 0, sl] = ra.gather(1, chosen)
            rho_views[ix, 1, sl] = rb.gather(1, chosen)
            w_cos_out[ix, sl] = wc.gather(1, chosen)
            avail.scatter_(1, chosen, avail.gather(1, chosen) & ~keep)

        # Slot 0: stable strong unsigned identity (INCLUDES anti-correlated homologous pairs!)
        take(0, u_min, u_min > 0.05)
        # Slot 1: medium unsigned identity
        take(1, u_min, u_min > 0.01)
        # Slot 2-3: truly unrelated far negatives (both unsigned identity AND activation overlap low)
        far_cond = (u_max < 0.01) & (r_max < 0.05)
        take(2, torch.rand_like(ua), far_cond)
        take(3, torch.rand_like(ua), far_cond)

    has_pos = valid[:, :16].any(1) & (valid.sum(1) >= 24)
    return {
        "edges": edges.cpu(),
        "valid": valid.cpu(),
        "u_views": u_views.cpu(),
        "s_views": s_views.cpu(),
        "rho_views": rho_views.cpu(),
        "w_cos": w_cos_out.cpu(),
        "usable": has_pos.cpu(),
    }


@torch.no_grad()
def build_retrieval_and_anticorr_benchmark(
    a_eval: torch.Tensor,
    w: torch.Tensor,
    valid_mask: torch.Tensor,
    seed: int,
) -> dict:
    """Build held-out unsigned retrieval ground truth and anti-correlated homologous pair benchmark."""
    valid_ids = torch.where(valid_mask)[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Stratified 2048 queries across the 3 tasks
    q_parts = []
    for t in range(3):
        t_valid = valid_ids[(valid_ids >= t * WIDTH) & (valid_ids < (t + 1) * WIDTH)]
        perm = torch.randperm(len(t_valid), generator=gen)[:683]
        q_parts.append(t_valid[perm])
    queries = torch.cat(q_parts)[:2048]

    truth = []
    anti_src, anti_pos, anti_neg = [], [], []
    for src in queries.split(128):
        wc = w[src] @ w.T
        rho = a_eval[src] @ a_eval.T
        u = rho * wc.abs()
        u_masked = u.clone()
        u_masked.scatter_(1, src[:, None], -torch.inf)
        truth.append(valid_ids[u_masked[:, valid_ids].topk(16, dim=1).indices])

        # Anti-correlated homologous positives: high activation support overlap, strongly opposite write sign
        pos_mask = (rho >= 0.20) & (wc <= -0.25) & valid_mask[None]
        pos_mask.scatter_(1, src[:, None], False)
        neg_mask = (rho < 0.05) & (u < 0.01) & valid_mask[None]
        neg_mask.scatter_(1, src[:, None], False)
        has_both = pos_mask.any(1) & neg_mask.any(1)
        if has_both.any():
            rows = torch.where(has_both)[0]
            for r in rows.tolist():
                p_idx = torch.where(pos_mask[r])[0]
                n_idx = torch.where(neg_mask[r])[0]
                p_pick = p_idx[torch.argmax(rho[r, p_idx])]
                n_pick = n_idx[torch.randint(len(n_idx), (1,), device=DEVICE)[0]]
                anti_src.append(src[r])
                anti_pos.append(p_pick)
                anti_neg.append(n_pick)

    # Relax slightly if fewer than 64 pairs found at strict threshold
    anti_thresh = "rho>=0.20,w_cos<=-0.25"
    if len(anti_src) < 64:
        anti_src, anti_pos, anti_neg = [], [], []
        anti_thresh = "rho>=0.15,w_cos<=-0.18"
        for src in queries.split(128):
            wc = w[src] @ w.T
            rho = a_eval[src] @ a_eval.T
            u = rho * wc.abs()
            pos_mask = (rho >= 0.15) & (wc <= -0.18) & valid_mask[None]
            pos_mask.scatter_(1, src[:, None], False)
            neg_mask = (rho < 0.05) & (u < 0.01) & valid_mask[None]
            neg_mask.scatter_(1, src[:, None], False)
            has_both = pos_mask.any(1) & neg_mask.any(1)
            if has_both.any():
                for r in torch.where(has_both)[0].tolist():
                    p_idx = torch.where(pos_mask[r])[0]
                    n_idx = torch.where(neg_mask[r])[0]
                    anti_src.append(src[r])
                    anti_pos.append(p_idx[torch.argmax(rho[r, p_idx])])
                    anti_neg.append(n_idx[torch.randint(len(n_idx), (1,), device=DEVICE)[0]])

    return {
        "queries": queries.cpu(),
        "truth": torch.cat(truth, dim=0).cpu(),
        "valid": valid_ids.cpu(),
        "anti_src": torch.stack(anti_src).cpu() if anti_src else torch.empty(0, dtype=torch.long),
        "anti_pos": torch.stack(anti_pos).cpu() if anti_pos else torch.empty(0, dtype=torch.long),
        "anti_neg": torch.stack(anti_neg).cpu() if anti_neg else torch.empty(0, dtype=torch.long),
        "anti_thresh": anti_thresh,
    }


@torch.no_grad()
def effective_rank(mat: torch.Tensor) -> float:
    """Spectral entropy effective rank exp(H(s_k^2 / sum s_j^2)) of [N, D] output matrix."""
    s = torch.linalg.svdvals(mat.float())
    p = s.square()
    tot = p.sum()
    if tot <= 1e-12:
        return 0.0
    p = (p / tot).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def clip_logits_with_layer(wrapper, head_t, experts, task_idx: int, layer: int, hb4: torch.Tensor, theta: torch.Tensor, bias: torch.Tensor, keep_mask: torch.Tensor = None) -> torch.Tensor:
    """Strict FP32 end-to-end CLIP logits with a single Stage I transcoder layer (optionally ablated)."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    x = hb4.to(DEVICE).float()
    for l in range(layer):
        blk = v.transformer.resblocks[blocks[l]]
        mlp = blk.mlp
        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        h_l = blk.ln_2(x)
        w1 = mlp.c_fc.weight.float() + experts["dW1"][task_idx, l].float()
        b1 = mlp.c_fc.bias.float() + experts["db1"][task_idx, l].float()
        w2 = mlp.c_proj.weight.float() + experts["dW2"][task_idx, l].float()
        b2 = mlp.c_proj.bias.float() + experts["db2"][task_idx, l].float()
        x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()

    blk_t = v.transformer.resblocks[blocks[layer]]
    mlp_t = blk_t.mlp
    x_mid = x + blk_t.ls_1(blk_t.attention(blk_t.ln_1(x)))
    h_t = blk_t.ln_2(x_mid).permute(1, 0, 2).contiguous()  # [B, 197, 768]
    q = h_t.flatten(0, 1)
    y_base = blk_t.ls_2(mlp_t(h_t.permute(1, 0, 2)))
    if keep_mask is None:
        df = execute(q, theta, bias).view_as(h_t).permute(1, 0, 2)
    else:
        df = execute(q, theta[keep_mask], bias).view_as(h_t).permute(1, 0, 2)
    x = x_mid + y_base + df

    for l in range(layer + 1, len(blocks)):
        blk = v.transformer.resblocks[blocks[l]]
        mlp = blk.mlp
        x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
        h_l = blk.ln_2(x)
        w1 = mlp.c_fc.weight.float() + experts["dW1"][task_idx, l].float()
        b1 = mlp.c_fc.bias.float() + experts["db1"][task_idx, l].float()
        w2 = mlp.c_proj.weight.float() + experts["dW2"][task_idx, l].float()
        b2 = mlp.c_proj.bias.float() + experts["db2"][task_idx, l].float()
        x = x + blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2)).float()

    xf = x.permute(1, 0, 2)
    xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
    xf = v.ln_post(xf)
    if v.proj is not None:
        xf = xf @ v.proj.float()
    return head_t(xf)


@torch.no_grad()
def discover_and_verify_groups(
    block: int,
    theta: torch.Tensor,
    bias: torch.Tensor,
    supported: torch.Tensor,
    a_A: torch.Tensor,
    a_B: torch.Tensor,
    w: torch.Tensor,
    wrapper,
    heads: dict,
    experts: dict,
    probe: dict,
) -> Tuple[List[dict], dict]:
    """Discover Type A (coherent) & Type B (complementary) groups on View A/B, verify on val_b_fp & audit on audit3_int."""
    layer = block - 5
    certified: List[dict] = []
    task_stats: Dict[str, dict] = {}
    torch.manual_seed(3100 + block)

    for t_idx, task in enumerate(TASKS):
        sl = slice(t_idx * WIDTH, (t_idx + 1) * WIDTH)
        th_t = theta[sl]
        bias_t = bias[t_idx]
        supp_local = torch.where(supported[sl])[0]
        w_t = w[sl]

        # Own-context inputs for View A (discovery), Val (verification), Audit (re-audit)
        hb4_A = get_split_hb4(probe, "train_fp_a", t_idx, n_imgs=64)
        hb4_val = get_split_hb4(probe, "val_b_fp", t_idx, n_imgs=64)
        hb4_aud = get_split_hb4(probe, "audit3_int", t_idx, n_imgs=64)

        h_own_A = forward_hidden(wrapper, hb4_A, experts, t_idx, block)
        h_own_val = forward_hidden(wrapper, hb4_val, experts, t_idx, block)
        h_own_aud = forward_hidden(wrapper, hb4_aud, experts, t_idx, block)

        a_own_norm, a_own_bin, tok_own, en_own = compute_own_stats(h_own_A, th_t)
        q_val = h_own_val.flatten(0, 1)
        q_aud = h_own_aud.flatten(0, 1)
        full_val_norm = execute(q_val, th_t, bias_t).norm()
        full_aud_norm = execute(q_aud, th_t, bias_t).norm()

        # Select anchors across energy/frequency strata
        live_own = supp_local[tok_own[supp_local] >= 10]
        e_order = live_own[en_own[live_own].argsort(descending=True)]
        f_order = live_own[tok_own[live_own].argsort()]
        stride = max(1, len(e_order) // 120)
        anchors_A = torch.unique(torch.cat((e_order[:80], e_order[::stride][:80], f_order[len(f_order)//3::max(1, len(f_order)//60)][:40])), sorted=False)

        candidates: List[Tuple[str, torch.Tensor]] = []
        used_anchors = set()
        # Type A: Coherent functional-identity groups (unsigned identity across View A & B within task)
        a_A_t = a_A[sl]
        a_B_t = a_B[sl]
        for anc in anchors_A.tolist():
            if anc in used_anchors:
                continue
            ua = (a_A_t[anc : anc + 1] @ a_A_t.T).flatten() * (w_t[anc : anc + 1] @ w_t.T).flatten().abs()
            ub = (a_B_t[anc : anc + 1] @ a_B_t.T).flatten() * (w_t[anc : anc + 1] @ w_t.T).flatten().abs()
            u_min = torch.minimum(ua, ub)
            u_min[~supported[sl]] = -1.0
            u_min[anc] = 1.0
            top = u_min.topk(12).indices
            keep = top[u_min[top] >= 0.04]
            if len(keep) >= 4:
                candidates.append(("coherent", keep))
                used_anchors.add(anc)
            if len(candidates) >= 90:
                break

        # Type B: Complementary piecewise-nonlinear groups (aligned write subspace, low token IoU)
        comp_anchors = e_order[:200]
        comp_count = 0
        for anc in comp_anchors.tolist():
            wc_abs = (w_t[anc : anc + 1] @ w_t.T).flatten().abs()
            inter = (a_own_bin[anc : anc + 1] @ a_own_bin.T).flatten()
            union = tok_own[anc] + tok_own - inter
            iou = inter / union.clamp_min(1.0)
            score = wc_abs.clone()
            invalid = (~supported[sl]) | (tok_own < 10) | (iou > 0.20) | (wc_abs < 0.22)
            score[invalid] = -1.0
            score[anc] = 1.0
            top = score.topk(10).indices
            keep = top[score[top] >= 0.22]
            if len(keep) >= 4:
                candidates.append(("complementary", keep))
                comp_count += 1
            if comp_count >= 50:
                break

        # Verify on val_b_fp
        head_t = heads[task]
        logits_val_full = clip_logits_with_layer(wrapper, head_t, experts, t_idx, layer, hb4_val, th_t, bias_t, None)
        p_val_full = logits_val_full.softmax(dim=-1).clamp_min(1e-8)
        logits_aud_full = clip_logits_with_layer(wrapper, head_t, experts, t_idx, layer, hb4_aud, th_t, bias_t, None)
        p_aud_full = logits_aud_full.softmax(dim=-1).clamp_min(1e-8)

        # Cross-task neighbor lookup (from View A & View B only!) for sign-aware substitution test
        other_mask = torch.ones(3 * WIDTH, device=DEVICE, dtype=torch.bool)
        other_mask[sl] = False
        other_mask &= supported
        other_ids = torch.where(other_mask)[0]

        def kl_of_keep(hb4_in, p_ref, keep_mask):
            lg = clip_logits_with_layer(wrapper, head_t, experts, t_idx, layer, hb4_in, th_t, bias_t, keep_mask)
            return float(F.kl_div(lg.log_softmax(dim=-1), p_ref, reduction="batchmean"))

        # Precompute 8 random matched-size ablation baselines (size=10) on val & audit
        rand_val_kls, rand_aud_kls = [], []
        for _ in range(8):
            r_idx = supp_local[torch.randperm(len(supp_local), device=DEVICE)[:10]]
            km = torch.ones(WIDTH, device=DEVICE, dtype=torch.bool)
            km[r_idx] = False
            rand_val_kls.append(kl_of_keep(hb4_val, p_val_full, km))
            rand_aud_kls.append(kl_of_keep(hb4_aud, p_aud_full, km))
        rand_val_mean = sum(rand_val_kls) / len(rand_val_kls)
        rand_aud_mean = sum(rand_aud_kls) / len(rand_aud_kls)

        task_groups: List[dict] = []
        seen_sets = set()
        for gtype, local_ids in candidates:
            key = tuple(sorted(local_ids.tolist()))
            if key in seen_sets:
                continue
            seen_sets.add(key)
            g_th = th_t[local_ids]
            # 1. Val energy share & effective rank
            out_val = execute(q_val, g_th)
            e_share_val = float(out_val.norm() / full_val_norm.clamp_min(1e-9))
            erank_val = effective_rank(out_val[:4096])
            if e_share_val < 0.001 or erank_val <= 1.05:
                continue

            # 2. Val joint ablation causal KL vs sum of singles
            km = torch.ones(WIDTH, device=DEVICE, dtype=torch.bool)
            km[local_ids] = False
            kl_val = kl_of_keep(hb4_val, p_val_full, km)
            if kl_val <= 1e-5 or kl_val <= 2.0 * rand_val_mean:
                continue

            single_sum_val = 0.0
            for m_id in local_ids.tolist():
                km_s = torch.ones(WIDTH, device=DEVICE, dtype=torch.bool)
                km_s[m_id] = False
                single_sum_val += kl_of_keep(hb4_val, p_val_full, km_s)
            interaction_val = kl_val / max(single_sum_val, 1e-12)

            # 3. Audit (held-out audit3_int) re-verification
            out_aud = execute(q_aud, g_th)
            e_share_aud = float(out_aud.norm() / full_aud_norm.clamp_min(1e-9))
            erank_aud = effective_rank(out_aud[:4096])
            kl_aud = kl_of_keep(hb4_aud, p_aud_full, km)

            # 4. Cross-task sign-aware substitutability check (with val-calibrated positive scale alpha_val)
            global_ids = local_ids + t_idx * WIDTH
            wc_other = w[global_ids] @ w[other_ids].T
            u_other = torch.minimum(
                (a_A[global_ids] @ a_A[other_ids].T) * wc_other.abs(),
                (a_B[global_ids] @ a_B[other_ids].T) * wc_other.abs(),
            )
            best_pos = u_other.argmax(dim=1)
            best_u = u_other.gather(1, best_pos[:, None]).squeeze(1)
            best_other = other_ids[best_pos]
            best_sign = torch.where(wc_other.gather(1, best_pos[:, None]).squeeze(1) >= 0, 1.0, -1.0)
            sub_th = theta[best_other].clone()
            sub_th[:, 770:] *= best_sign[:, None]
            out_sub_val = execute(q_val, sub_th)
            alpha_val = float(
                ((out_sub_val * out_val).sum() / out_sub_val.square().sum().clamp_min(1e-10)).clamp_min(0.0)
            )
            out_sub = execute(q_aud, sub_th)
            sub_cos = float(F.cosine_similarity(out_sub.flatten(), out_aud.flatten(), dim=0))
            sub_rel_err = float((alpha_val * out_sub - out_aud).square().sum() / out_aud.square().sum().clamp_min(1e-10))

            # Random cross-task substitution baseline (similarly val-calibrated)
            rand_other = other_ids[torch.randperm(len(other_ids), device=DEVICE)[: len(local_ids)]]
            out_rand_val = execute(q_val, theta[rand_other])
            alpha_rand = float(
                ((out_rand_val * out_val).sum() / out_rand_val.square().sum().clamp_min(1e-10)).clamp_min(0.0)
            )
            out_rand_sub = execute(q_aud, theta[rand_other])
            rand_sub_cos = float(F.cosine_similarity(out_rand_sub.flatten(), out_aud.flatten(), dim=0))
            rand_sub_err = float((alpha_rand * out_rand_sub - out_aud).square().sum() / out_aud.square().sum().clamp_min(1e-10))

            # Count opposite-sign pairs inside group
            wc_in = w_t[local_ids] @ w_t[local_ids].T
            has_opp_sign = bool((wc_in < -0.1).any())

            grp = {
                "group_id": f"B{block}_{task}_{len(task_groups):03d}",
                "block": block,
                "task": task,
                "task_idx": t_idx,
                "type": gtype,
                "local_ids": local_ids.cpu(),
                "global_ids": global_ids.cpu(),
                "size": int(len(local_ids)),
                "has_opposite_sign_members": has_opp_sign,
                "val_energy_share": e_share_val,
                "val_erank": erank_val,
                "val_joint_kl": kl_val,
                "val_single_kl_sum": single_sum_val,
                "val_interaction_ratio": interaction_val,
                "val_kl_vs_random": kl_val / max(rand_val_mean, 1e-12),
                "aud_energy_share": e_share_aud,
                "aud_erank": erank_aud,
                "aud_joint_kl": kl_aud,
                "aud_kl_vs_random": kl_aud / max(rand_aud_mean, 1e-12),
                "mean_cross_task_u": float(best_u.mean()),
                "cross_task_sub_cos": sub_cos,
                "random_cross_task_sub_cos": rand_sub_cos,
                "cross_task_sub_err": sub_rel_err,
                "random_cross_task_sub_err": rand_sub_err,
            }
            task_groups.append(grp)
            if len(task_groups) >= 56:
                break

        certified.extend(task_groups)
        n_coh = sum(1 for g in task_groups if g["type"] == "coherent")
        n_comp = sum(1 for g in task_groups if g["type"] == "complementary")
        task_stats[task] = {
            "certified_total": len(task_groups),
            "coherent_count": n_coh,
            "complementary_count": n_comp,
            "median_val_erank": float(torch.tensor([g["val_erank"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_aud_erank": float(torch.tensor([g["aud_erank"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_val_joint_kl": float(torch.tensor([g["val_joint_kl"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_aud_joint_kl": float(torch.tensor([g["aud_joint_kl"] for g in task_groups]).median()) if task_groups else 0.0,
            "rand_val_kl_mean": rand_val_mean,
            "rand_aud_kl_mean": rand_aud_mean,
            "median_aud_kl_ratio": float(torch.tensor([g["aud_kl_vs_random"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_interaction_ratio": float(torch.tensor([g["val_interaction_ratio"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_cross_sub_cos": float(torch.tensor([g["cross_task_sub_cos"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_rand_sub_cos": float(torch.tensor([g["random_cross_task_sub_cos"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_cross_sub_err": float(torch.tensor([g["cross_task_sub_err"] for g in task_groups]).median()) if task_groups else 0.0,
            "median_rand_sub_err": float(torch.tensor([g["random_cross_task_sub_err"] for g in task_groups]).median()) if task_groups else 0.0,
        }
        print(
            f"GROUPS B{block} {task}: total={len(task_groups)} (coh={n_coh}, comp={n_comp}) "
            f"med_erank={task_stats[task]['median_aud_erank']:.2f} "
            f"med_kl/rand={task_stats[task]['median_aud_kl_ratio']:.2f}x",
            flush=True,
        )
    return certified, task_stats


@torch.no_grad()
def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    enc, heads = sup.load_clip_and_heads(TASKS, device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)
    manifest = json.loads((ARTIFACTS_DIR / "stage1_manifest.json").read_text())
    m_sha = manifest["manifest_sha256"]

    # Public contexts across all 3 tasks (base CLIP)
    hb4_pub_A = torch.cat([get_split_hb4(probe, "train_fp_a", t, n_imgs=128) for t in range(3)], dim=1)
    hb4_pub_B = torch.cat([get_split_hb4(probe, "train_fp_b", t, n_imgs=128) for t in range(3)], dim=1)
    hb4_pub_val = torch.cat([get_split_hb4(probe, "val_b_fp", t, n_imgs=128) for t in range(3)], dim=1)
    hb4_pub_aud = torch.cat([get_split_hb4(probe, "audit3_int", t, n_imgs=64) for t in range(3)], dim=1)

    for block in BLOCKS:
        out_path = ARTIFACTS_DIR / f"B{block}_relations_groups.pt"
        if out_path.exists() and "--force" not in sys.argv:
            cached = torch.load(out_path, map_location="cpu", weights_only=False)
            if cached.get("manifest_sha256") == m_sha:
                print(f"SKIP B{block} (matching manifest_sha256)", flush=True)
                continue

        theta, bias, hashes, _ = load_frozen_block_theta(block, DEVICE)
        w = F.normalize(theta[:, 770:], dim=1)

        h_A = forward_hidden(wrapper, hb4_pub_A, experts, None, block)
        h_B = forward_hidden(wrapper, hb4_pub_B, experts, None, block)
        a_A, tok_A, img_A = compute_responses_and_support(h_A, theta)
        a_B, tok_B, img_B = compute_responses_and_support(h_B, theta)
        del h_A, h_B

        # Token + image support gate (P1 fix)
        supported = (tok_A >= 10) & (img_A >= 3) & (tok_B >= 10) & (img_B >= 3)
        rel = build_unsigned_relations(a_A, a_B, w, supported)

        # Validation retrieval (val_b_fp)
        h_val = forward_hidden(wrapper, hb4_pub_val, experts, None, block)
        a_val, tok_val, img_val = compute_responses_and_support(h_val, theta)
        del h_val
        val_mask = (tok_val >= 10) & (img_val >= 3)
        val_bench = build_retrieval_and_anticorr_benchmark(a_val, w, val_mask, seed=1900 + block)
        del a_val

        # Held-out audit retrieval & anti-correlated benchmark (audit3_int)
        h_aud = forward_hidden(wrapper, hb4_pub_aud, experts, None, block)
        a_aud, tok_aud, img_aud = compute_responses_and_support(h_aud, theta)
        del h_aud
        aud_mask = (tok_aud >= 5) & (img_aud >= 2)
        aud_bench = build_retrieval_and_anticorr_benchmark(a_aud, w, aud_mask, seed=2900 + block)
        del a_aud

        # Capability group discovery & verification
        groups, group_stats = discover_and_verify_groups(
            block, theta, bias, supported, a_A, a_B, w, wrapper, heads, experts, probe
        )
        del a_A, a_B

        payload = {
            "manifest_sha256": m_sha,
            "block": block,
            "theta": theta.cpu(),
            "bias": bias.cpu(),
            "hashes": hashes,
            "supported": supported.cpu(),
            "tok_A": tok_A.cpu(),
            "img_A": img_A.cpu(),
            "tok_B": tok_B.cpu(),
            "img_B": img_B.cpu(),
            "relations": rel,
            "val_bench": val_bench,
            "aud_bench": aud_bench,
            "groups": groups,
            "group_stats": group_stats,
        }
        atomic_save(payload, out_path)
        summary = {
            "manifest_sha256": m_sha,
            "block": block,
            "supported_count": int(supported.sum()),
            "supported_per_task": {t: int(supported[i * WIDTH : (i + 1) * WIDTH].sum()) for i, t in enumerate(TASKS)},
            "usable_for_graph": int(rel["usable"].sum()),
            "val_anticorr_pairs": int(len(val_bench["anti_src"])),
            "val_anticorr_thresh": val_bench["anti_thresh"],
            "aud_anticorr_pairs": int(len(aud_bench["anti_src"])),
            "aud_anticorr_thresh": aud_bench["anti_thresh"],
            "group_stats": group_stats,
        }
        atomic_json(summary, ARTIFACTS_DIR / f"B{block}_relations_summary.json")
        print(f"SAVED B{block} supported={summary['supported_count']} aud_anticorr={summary['aud_anticorr_pairs']}", flush=True)


if __name__ == "__main__":
    main()
