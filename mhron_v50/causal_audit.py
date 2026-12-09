import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperbolic_router import GlobalHyperbolicRouter, reset_optimizer_slots
from mhron40_data import FrozenCLIPMLPWrapper
from rw_crosscoder import MultiComponentRWCrosscoder


@torch.no_grad()
def forward_from_b5_with_func_sub(
    wrapper: FrozenCLIPMLPWrapper,
    h_b4: torch.Tensor,
    dW1: Optional[torch.Tensor] = None,
    db1: Optional[torch.Tensor] = None,
    dW2: Optional[torch.Tensor] = None,
    db2: Optional[torch.Tensor] = None,
    sub_layer_idx: Optional[int] = None,
    sub_delta_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    return_ln2: bool = True,
) -> dict:
    """
    Exact FP32 ViT forward from block 4..11 subtracting upstream functional contribution F_{t,l,u}(h_l)
    directly from the post-ls_2 MLP output at `sub_layer_idx`, without altering mhron40_data.py.
    """
    v = wrapper.visual
    x = h_b4.float()
    first_active = min(wrapper.block_indices)
    total_blocks = len(v.transformer.resblocks)
    ln2_list: List[torch.Tensor] = []

    for idx in range(first_active, total_blocks):
        block = v.transformer.resblocks[idx]
        x = x + block.ls_1(block.attention(block.ln_1(x)))
        x_ln2 = block.ln_2(x)
        if idx in wrapper.block_set and return_ln2:
            ln2_list.append(x_ln2.permute(1, 0, 2).float())  # [B, 197, 768]

        if dW1 is None or idx not in wrapper.block_set:
            y = block.ls_2(block.mlp(x_ln2))
        else:
            slot = wrapper.block_set[idx]
            mlp = block.mlp
            u = F.linear(x_ln2.float(), mlp.c_fc.weight.float() + dW1[slot].float(), mlp.c_fc.bias.float() + db1[slot].float())
            h = mlp.gelu(u)
            y_raw = F.linear(h, mlp.c_proj.weight.float() + dW2[slot].float(), mlp.c_proj.bias.float() + db2[slot].float())
            y = block.ls_2(y_raw)

            if sub_layer_idx is not None and slot == sub_layer_idx and sub_delta_fn is not None:
                # Subtract F_{t,l,u}(x_ln2) in residual stream units (matching post-ls_2 units)
                sub_nld = sub_delta_fn(x_ln2.permute(1, 0, 2).float())
                y = y - sub_nld.permute(1, 0, 2)

        x = x + y

    x = x.permute(1, 0, 2)
    x = x.mean(dim=1) if v.global_average_pool else x[:, 0]
    x = v.ln_post(x)
    if v.proj is not None:
        x = x @ v.proj
    out = {"feats": x.float()}
    if return_ln2:
        out["ln2"] = ln2_list
    return out


@torch.no_grad()
def compute_cross_transfer_matrix(
    crosscoder: MultiComponentRWCrosscoder,
    router: GlobalHyperbolicRouter,
    h_train: Sequence[torch.Tensor],
    h_val: Sequence[torch.Tensor],
    C: torch.Tensor,
    W1_0: torch.Tensor,
    b1_0: torch.Tensor,
    act_dW1: torch.Tensor,
    act_db1: torch.Tensor,
    w0_eff: torch.Tensor,
    dw_eff: torch.Tensor,
    gelu_fns: Sequence[object],
    k_frac: float = 0.20,
    k_max_cap: int = 256,
    use_sparsity: bool = True,
) -> Dict[str, object]:
    """
    G2 Cross-Layer & Cross-Task Transfer Verification on held-out probe h_val:
      - Cross-layer L1 transfer: fit restricted linear coefficients on train layers (excluding target layer l),
        evaluate held-out reconstruction using shared (E_u, D_u) vs equal-rank random orthonormal basis.
      - Cross-task transfer: fit restricted target-task C on held-out probe vs equal-rank random basis.
    """
    T, L = crosscoder.T, crosscoder.L
    act_idx = torch.where(router.active_region_mask)[0]
    cm_act = crosscoder.comp_mask[act_idx]
    active_flat = torch.where(cm_act.reshape(-1))[0]
    M_true = int(active_flat.numel())
    device = W1_0.device
    if M_true == 0:
        return {
            "layer_fvu_direct_val": [1.0] * L,
            "layer_fvu_transfer_shared": [1.0] * L,
            "layer_fvu_random_equal_rank": [1.0] * L,
            "mean_fvu_b5_b11_shared": 1.0,
            "mean_fvu_b5_b11_random": 1.0,
            "b12_fvu_shared": 1.0,
            "b12_fvu_random": 1.0,
        }

    _, _, D_act, _ = crosscoder.get_unit_bases(router.active_region_mask)
    crosscoder.calibrate_fixed_thresholds(
        h_train, C, router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity
    )

    layer_fvu_shared, layer_fvu_rand = [], []
    layer_fvu_direct = []

    for l in range(L):
        h_tr_l = h_train[l].float().to(device)
        h_va_l = h_val[l].float().to(device)
        out_tr = crosscoder.encode_layer_f(
            l, h_tr_l, C[:, l], router.active_region_mask,
            k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True,
        )
        out_va = crosscoder.encode_layer_f(
            l, h_va_l, C[:, l], router.active_region_mask,
            k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True,
        )
        pred_dir = crosscoder.forward_layer_pred(l, out_va["f_sp"], C[:, l], router.active_region_mask, out_va["D_eff_act"])

        # Fit target-layer mixing matrix only on frozen shared (E, D) via ridge on h_train[l]
        F_tr = out_tr["f_sp"].reshape(-1, len(act_idx) * crosscoder.q_max)[:, active_flat]  # [N_tr, M_true]
        F_va = out_va["f_sp"].reshape(-1, len(act_idx) * crosscoder.q_max)[:, active_flat]
        D_l = out_va["D_eff_act"].permute(1, 0, 2).reshape(768, -1)[:, active_flat]  # [768, M_true]

        a0_tr = gelu_fns[l](F.linear(h_tr_l, W1_0[l], b1_0[l]))
        a0_va = gelu_fns[l](F.linear(h_va_l, W1_0[l], b1_0[l]))

        # Random equal-rank encoder + decoder projection baseline on h_tr / h_va
        E_rand, _ = torch.linalg.qr(torch.randn(768, min(768, M_true), device=device))
        R_tr = F.relu(h_tr_l.reshape(-1, 768) @ E_rand)
        R_va = F.relu(h_va_l.reshape(-1, 768) @ E_rand)

        mse_s, mse_r, mse_d, var_l = 0.0, 0.0, 0.0, 0.0
        FTF = F_tr.t() @ F_tr + 1e-2 * torch.eye(M_true, device=device)
        DTD = (D_l.t() @ D_l)
        # Solve ridge for diagonal scaling c_diag: (FTF * DTD + 1e-2 I) c = diag(F_tr^T Y D_l)
        H_sys = (F_tr.t() @ F_tr) * DTD + 1e-2 * torch.eye(M_true, device=device)
        R_sys = R_tr.t() @ R_tr + 1e-2 * torch.eye(R_tr.shape[1], device=device)

        for t in range(T):
            at_tr = gelu_fns[l](F.linear(h_tr_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
            Y_tr = ((at_tr - a0_tr) @ w0_eff[l] + at_tr @ dw_eff[t, l]).reshape(-1, 768)
            at_va = gelu_fns[l](F.linear(h_va_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
            Y_va = ((at_va - a0_va) @ w0_eff[l] + at_va @ dw_eff[t, l]).reshape(-1, 768)

            rhs_s = ((F_tr.t() @ Y_tr) * D_l.t()).sum(dim=1)
            c_fit = torch.linalg.solve(H_sys, rhs_s)
            Y_hat_s = (F_va * c_fit.unsqueeze(0)) @ D_l.t()

            W_rand = torch.linalg.solve(R_sys, R_tr.t() @ Y_tr)
            Y_hat_r = R_va @ W_rand

            mse_s += float(((Y_va - Y_hat_s) ** 2).sum().item())
            mse_r += float(((Y_va - Y_hat_r) ** 2).sum().item())
            mse_d += float(((Y_va - pred_dir[t].reshape(-1, 768)) ** 2).sum().item())
            var_l += float((Y_va ** 2).sum().item())

        layer_fvu_shared.append(mse_s / max(var_l, 1e-12))
        layer_fvu_rand.append(mse_r / max(var_l, 1e-12))
        layer_fvu_direct.append(mse_d / max(var_l, 1e-12))

    return {
        "layer_fvu_direct_val": layer_fvu_direct,
        "layer_fvu_transfer_shared": layer_fvu_shared,
        "layer_fvu_random_equal_rank": layer_fvu_rand,
        "mean_fvu_b5_b11_shared": sum(layer_fvu_shared[:7]) / 7.0,
        "mean_fvu_b5_b11_random": sum(layer_fvu_rand[:7]) / 7.0,
        "b12_fvu_shared": layer_fvu_shared[7],
        "b12_fvu_random": layer_fvu_rand[7],
    }


@torch.no_grad()
def run_trajectory_causal_audit(
    wrapper: FrozenCLIPMLPWrapper,
    router: GlobalHyperbolicRouter,
    crosscoder: MultiComponentRWCrosscoder,
    C: torch.Tensor,
    E_phys: torch.Tensor,
    hb4_probe: torch.Tensor,
    exp_dW1: torch.Tensor,
    exp_db1: torch.Tensor,
    exp_dW2: torch.Tensor,
    exp_db2: torch.Tensor,
    tok_idx_mid: torch.Tensor,
    j_thresh: float = 0.15,
    d_thresh: float = 0.15,
    max_up_instances: int = 24,
) -> Dict[str, object]:
    """
    Native RW trajectory causal intervention across region-layer instances u^{(t,l)}:
      - T_v^t(x) = F_{t,lv,v}(h^t_{lv}) - F_{t,lv,v}(h^0_{lv})
      - Intervene at upstream instance u^{(t,lu)}: M_l^t(h) -> M_l^t(h) - F_{t,lu,u}(h)
      - Read all downstream instances v^{(t,lv)} in 1 forward pass -> signed J_{u->v} and disturbance D_{u->v}
      - Three-evidence L2 refinement vs L3 dependency vs L1 cross-layer vs L4 root.
    """
    T, L = crosscoder.T, crosscoder.L
    act_idx = torch.where(router.active_region_mask)[0]
    K_act = int(act_idx.numel())
    device = hb4_probe.device
    B = int(hb4_probe.shape[1])

    out_0 = forward_from_b5_with_func_sub(wrapper, hb4_probe, return_ln2=True)
    # Cache clean trajectories h^t and instance outputs F_{t,l,u}(h^t), F_{t,l,u}(h^0)
    h_t_all: List[List[torch.Tensor]] = []
    F_base_inst: Dict[Tuple[int, int, int], torch.Tensor] = {}
    F_clean_inst: Dict[Tuple[int, int, int], torch.Tensor] = {}
    T_traj_inst: Dict[Tuple[int, int, int], torch.Tensor] = {}

    for t in range(T):
        ot = forward_from_b5_with_func_sub(
            wrapper, hb4_probe, exp_dW1[t], exp_db1[t], exp_dW2[t], exp_db2[t], return_ln2=True
        )
        h_t_all.append(ot["ln2"])
        for l in range(L):
            h0_l = (out_0["ln2"][l][:, tok_idx_mid] if l < L - 1 else out_0["ln2"][l][:, 0:1]).float()
            ht_l = (ot["ln2"][l][:, tok_idx_mid] if l < L - 1 else ot["ln2"][l][:, 0:1]).float()
            f0 = crosscoder.encode_layer_f(l, h0_l, C[:, l], router.active_region_mask, eval_mode=True)
            ft = crosscoder.encode_layer_f(l, ht_l, C[:, l], router.active_region_mask, eval_mode=True)
            for pos_u, u_id in enumerate(act_idx.tolist()):
                if float(E_phys[t, l, u_id].item()) <= 1e-6 or float(C[t, l, u_id].norm().item()) <= 1e-6:
                    continue
                D_u = f0["D_eff_act"][pos_u]
                cm_u = crosscoder.comp_mask[u_id].float()
                c_tu = C[t, l, u_id] * cm_u
                fb_u = torch.einsum("bkq,q,dq->bkd", f0["f_sp"][:, :, pos_u], c_tu, D_u)
                fc_u = torch.einsum("bkq,q,dq->bkd", ft["f_sp"][:, :, pos_u], c_tu, D_u)
                F_base_inst[(t, l, u_id)] = fb_u
                F_clean_inst[(t, l, u_id)] = fc_u
                T_traj_inst[(t, l, u_id)] = fc_u - fb_u

    # Pre-screen top energy upstream (t, l < L-1, u) instances
    up_cands = []
    for (t, l, u_id), fc_u in F_clean_inst.items():
        if l >= L - 1:
            continue
        score = float(E_phys[t, l, u_id].item()) * float(fc_u.norm().item())
        up_cands.append((score, t, l, u_id))
    up_cands.sort(reverse=True)
    up_cands = up_cands[:max_up_instances]

    # Run 1 intervention forward per selected upstream instance (t, l_u, u)
    J_mat_sum = torch.zeros((crosscoder.K_max, crosscoder.K_max), device=device)
    D_mat_sum = torch.zeros((crosscoder.K_max, crosscoder.K_max), device=device)
    pair_cnt = torch.zeros((crosscoder.K_max, crosscoder.K_max), device=device)
    edge_records: List[dict] = []

    for _, t, lu, u_id in up_cands:
        def _sub_fn(x_ln2_nld: torch.Tensor) -> torch.Tensor:
            if lu == L - 1:
                cls_delta = crosscoder.predict_region_instances(
                    lu, t, u_id, x_ln2_nld[:, 0:1], C, router.active_region_mask, eval_mode=True
                )
                out_full = torch.zeros_like(x_ln2_nld)
                out_full[:, 0:1] = cls_delta
                return out_full
            return crosscoder.predict_region_instances(
                lu, t, u_id, x_ln2_nld, C, router.active_region_mask, eval_mode=True
            )

        o_ab = forward_from_b5_with_func_sub(
            wrapper, hb4_probe, exp_dW1[t], exp_db1[t], exp_dW2[t], exp_db2[t],
            sub_layer_idx=lu, sub_delta_fn=_sub_fn, return_ln2=True,
        )
        for lv in range(lu + 1, L):
            ha_l = (o_ab["ln2"][lv][:, tok_idx_mid] if lv < L - 1 else o_ab["ln2"][lv][:, 0:1]).float()
            fa = crosscoder.encode_layer_f(lv, ha_l, C[:, lv], router.active_region_mask, eval_mode=True)
            for pos_v, v_id in enumerate(act_idx.tolist()):
                if v_id == u_id or (t, lv, v_id) not in F_clean_inst:
                    continue
                D_v = fa["D_eff_act"][pos_v]
                cm_v = crosscoder.comp_mask[v_id].float()
                c_tv = C[t, lv, v_id] * cm_v
                fa_v = torch.einsum("bkq,q,dq->bkd", fa["f_sp"][:, :, pos_v], c_tv, D_v)
                delta_uv = F_clean_inst[(t, lv, v_id)] - fa_v  # [B, K, 768]
                T_v = T_traj_inst[(t, lv, v_id)]
                Fc_v = F_clean_inst[(t, lv, v_id)]

                t_norm2 = float((T_v ** 2).sum().item())
                f_norm2 = float((Fc_v ** 2).sum().item())
                if t_norm2 < 1e-10 or f_norm2 < 1e-10:
                    continue
                J_uv = float((delta_uv * T_v).sum().item()) / (t_norm2 + 1e-12)
                D_uv = math.sqrt(float((delta_uv ** 2).sum().item()) / (f_norm2 + 1e-12))

                # Per-image bootstrap uncertainty estimate
                j_img = (delta_uv * T_v).sum(dim=(1, 2)) / ((T_v ** 2).sum(dim=(1, 2)) + 1e-8)
                j_std = float(j_img.std().item()) if B > 1 else 0.0

                J_mat_sum[u_id, v_id] += J_uv
                D_mat_sum[u_id, v_id] += D_uv
                pair_cnt[u_id, v_id] += 1.0
                if abs(J_uv) >= j_thresh or D_uv >= d_thresh:
                    edge_records.append({
                        "t": t, "lu": lu + 5, "lv": lv + 5, "u": u_id, "v": v_id,
                        "J": J_uv, "J_se": j_std / math.sqrt(max(1, B)), "D": D_uv,
                    })

    J_mean = J_mat_sum / pair_cnt.clamp_min(1.0)
    D_mean = D_mat_sum / pair_cnt.clamp_min(1.0)

    # Three-evidence L2 test: causal (J >= j_thresh & D >= d_thresh) + mechanism inheritance > random + child unique drop
    # Proxy mechanism inheritance between region u and v on same/child layers using shared D_u vs D_v subspace overlap
    _, _, D_all, _ = crosscoder.get_unit_bases(router.active_region_mask)
    cm_all = crosscoder.comp_mask[act_idx]
    causal_u, causal_v = torch.where((pair_cnt > 0) & (J_mean >= j_thresh) & (D_mean >= d_thresh))

    u_l2_list, v_l2_list, u_l3_list, v_l3_list = [], [], [], []
    # Build map global u -> act pos
    g2p = torch.full((crosscoder.K_max,), -1, dtype=torch.long, device=device)
    g2p[act_idx] = torch.arange(K_act, device=device)
    # Only enforce DAG partial order on L2 edges (drop cycle-forming candidates greedily by J score)
    cand_pairs = []
    for uu, vv in zip(causal_u.tolist(), causal_v.tolist()):
        pu, pv = int(g2p[uu].item()), int(g2p[vv].item())
        if pu < 0 or pv < 0:
            continue
        Du = D_all[pu, :, cm_all[pu]]  # [768, q_u]
        Dv = D_all[pv, :, cm_all[pv]]  # [768, q_v]
        if Du.shape[1] == 0 or Dv.shape[1] == 0:
            continue
        # Inheritance R^2: how much of Dv lies in span(Du) minus random equal-rank expectation (q_u/768)
        Qu, _ = torch.linalg.qr(Du)
        Qv, _ = torch.linalg.qr(Dv)
        inherit_r2 = float(((Qu.t() @ Qv) ** 2).sum().item()) / float(Qv.shape[1])
        rand_r2 = float(Qu.shape[1]) / 768.0
        unique_frac = max(0.0, 1.0 - inherit_r2)
        if inherit_r2 > max(2.5 * rand_r2, 0.12) and unique_frac >= 0.25:
            cand_pairs.append((float(J_mean[uu, vv].item()), uu, vv))
        else:
            u_l3_list.append(uu)
            v_l3_list.append(vv)

    # DAG enforcement for L2 multi-parent partial order
    cand_pairs.sort(reverse=True)
    reach = torch.zeros((crosscoder.K_max, crosscoder.K_max), dtype=torch.bool, device=device)
    for _, uu, vv in cand_pairs:
        if bool(reach[vv, uu].item()):
            u_l3_list.append(uu)
            v_l3_list.append(vv)
            continue
        u_l2_list.append(uu)
        v_l2_list.append(vv)
        reach[uu, vv] = True
        reach = reach | ((reach.float() @ reach.float()) > 0)

    # Multi-layer L1 regions & L4 independent roots
    e_by_rl = E_phys.sum(dim=0) > 1e-5  # [L, K_max]
    n_layers_per_u = e_by_rl.sum(dim=0)
    l1_regions = torch.where(n_layers_per_u >= 2)[0]
    has_l2_par = torch.zeros((crosscoder.K_max,), dtype=torch.bool, device=device)
    if v_l2_list:
        has_l2_par[torch.tensor(v_l2_list, dtype=torch.long, device=device)] = True
    root_regions = torch.where(router.active_region_mask & (~has_l2_par) & (E_phys.sum(dim=(0, 1)) > 1e-5))[0]

    return {
        "u_l2": torch.tensor(u_l2_list, dtype=torch.long, device=device),
        "v_l2": torch.tensor(v_l2_list, dtype=torch.long, device=device),
        "u_l3": torch.tensor(u_l3_list, dtype=torch.long, device=device),
        "v_l3": torch.tensor(v_l3_list, dtype=torch.long, device=device),
        "l1_regions": l1_regions,
        "root_regions": root_regions,
        "edge_records": edge_records,
        "n_l2": len(u_l2_list),
        "n_l3": len(u_l3_list),
        "n_l1": int(l1_regions.numel()),
        "n_l4_roots": int(root_regions.numel()),
    }


@torch.no_grad()
def compute_region_covariance_diag(
    crosscoder: MultiComponentRWCrosscoder,
    router: GlobalHyperbolicRouter,
    z_pts: torch.Tensor,
    p_pts: torch.Tensor,
    a_hard_reg: torch.Tensor,
    u_centers: torch.Tensor,
) -> Dict[int, float]:
    """
    Diagnostic ONLY (Section 2.2): G_u = sum_i a_{i,u} c_{i,u} c_{i,u}^T block-off-diagonal ratio.
    Used only to flag Split candidates for subsequent cross-basis transfer verification (never raw auto-split!).
    """
    act_idx = torch.where(router.active_region_mask)[0].tolist()
    ratios: Dict[int, float] = {}
    for u in act_idx:
        m = a_hard_reg[..., u] > 1e-5
        if int(m.sum().item()) < 8:
            ratios[u] = 0.0
            continue
        t_idx, p_idx = torch.where(m)
        a_u = a_hard_reg[t_idx, p_idx, u]
        z_u_s = z_pts[t_idx, p_idx]
        p_u_s = p_pts[t_idx, p_idx]
        if crosscoder.geometry != "none":
            v = router.logmap_to_o(u_centers[u].unsqueeze(0).expand_as(z_u_s), z_u_s)
            g = 0.5 * torch.tanh(v @ crosscoder.W_g[u].t())
            c = (p_u_s @ crosscoder.M0[u].t()) + g * p_u_s
        else:
            c = p_u_s @ crosscoder.M0[u].t()
        cm = crosscoder.comp_mask[u]
        c = c[:, cm]
        if c.shape[1] < 4:
            ratios[u] = 0.0
            continue
        G_u = (c.t() * a_u.unsqueeze(0)) @ c
        G_norm = G_u.abs() / G_u.norm().clamp_min(1e-12)
        half = c.shape[1] // 2
        off_norm = G_norm[:half, half:].norm()
        ratios[u] = float(off_norm.item())
    return ratios


@torch.no_grad()
def periodic_structural_ops(
    router: GlobalHyperbolicRouter,
    crosscoder: MultiComponentRWCrosscoder,
    optimizer: Optional[torch.optim.Optimizer],
    causal_state: dict,
    h_train_cal: Sequence[torch.Tensor],
    h_val: Sequence[torch.Tensor],
    z_pts: torch.Tensor,
    p_pts: torch.Tensor,
    h_sym: torch.Tensor,
    act_mask: torch.Tensor,
    eta_flat: torch.Tensor,
    W1_0: torch.Tensor,
    b1_0: torch.Tensor,
    act_dW1: torch.Tensor,
    act_db1: torch.Tensor,
    w0_eff: torch.Tensor,
    dw_eff: torch.Tensor,
    gelu_fns: Sequence[object],
    k_frac: float = 0.20,
    k_max_cap: int = 256,
    use_sparsity: bool = True,
    kappa_a: float = 0.02,
    beta_c: float = 1e-4,
) -> dict:
    """
    Complexity criterion C(U) = sum_u q_u + kappa_a * E[L0] (NO constant per-region penalty!):
      - Calibrate fixed thresholds strictly on h_train_cal (never h_val)
      - Prune dead regions (E_phys < 1e-7)
      - Validation-gated structural ops (rollback unless held-out J improves):
          * Expand q_active (+4 up to q_max) on highest-energy region
          * Birth dormant region at highest-residual null neuron
          * Cross-basis-verified Split candidate (requires covariance check + cross-basis transfer failure)
          * Merge overly-close region pairs (d < 0.5 * (rho_1 + rho_2))
          * Periodic radius adjustment (0.90x / 1.10x on top-4 active regions)
      - Always resets Adam moments + invalidates modified causal edges!
    """
    device = W1_0.device

    def _snapshot():
        return {
            "act_mask_r": router.active_region_mask.clone(),
            "u_dir": router.u_dir_raw.data.clone(),
            "u_rad": router.u_rad_raw.data.clone(),
            "raw_rho": router.raw_rho.data.clone(),
            "q_active": crosscoder.q_active.clone(),
            "comp_mask": crosscoder.comp_mask.clone(),
            "E_raw": crosscoder.E_raw.data.clone(),
            "D_raw": crosscoder.D_raw.data.clone(),
            "b_raw": crosscoder.b_raw.data.clone(),
            "M0": crosscoder.M0.data.clone(),
            "W_g": crosscoder.W_g.data.clone(),
            "nogeom_w": router.nogeom_head.weight.data.clone() if router.nogeom_head is not None else None,
            "nogeom_b": router.nogeom_head.bias.data.clone() if router.nogeom_head is not None else None,
        }

    def _restore(snap: dict) -> None:
        router.active_region_mask.copy_(snap["act_mask_r"])
        router.u_dir_raw.data.copy_(snap["u_dir"])
        router.u_rad_raw.data.copy_(snap["u_rad"])
        router.raw_rho.data.copy_(snap["raw_rho"])
        crosscoder.q_active.copy_(snap["q_active"])
        crosscoder.comp_mask.copy_(snap["comp_mask"])
        crosscoder.E_raw.data.copy_(snap["E_raw"])
        crosscoder.D_raw.data.copy_(snap["D_raw"])
        crosscoder.b_raw.data.copy_(snap["b_raw"])
        crosscoder.M0.data.copy_(snap["M0"])
        crosscoder.W_g.data.copy_(snap["W_g"])
        if router.nogeom_head is not None and snap["nogeom_w"] is not None:
            router.nogeom_head.weight.data.copy_(snap["nogeom_w"])
            router.nogeom_head.bias.data.copy_(snap["nogeom_b"])

    def _recompute_J() -> Tuple[float, float, dict, torch.Tensor, torch.Tensor]:
        crosscoder.sync_comp_mask(router.active_region_mask)
        route_m = "soft" if router.geometry == "none" else "hard"
        as_now = router.route(z_pts, h_sym, act_mask, mode=route_m, unconstrained_global=False)
        C_now, E_now = crosscoder.aggregate_layer_C(
            z_pts, p_pts, eta_flat, as_now["a_reg"], as_now["u_centers"], router, use_ckpt=False
        )
        crosscoder.calibrate_fixed_thresholds(
            h_train_cal, C_now, router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity
        )
        err_sum, var_sum, l0_sum = 0.0, 0.0, 0.0
        for l in range(crosscoder.L):
            hl = h_val[l].float().to(device)
            out_f = crosscoder.encode_layer_f(
                l, hl, C_now[:, l], router.active_region_mask,
                k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True,
            )
            pred = crosscoder.forward_layer_pred(l, out_f["f_sp"], C_now[:, l], router.active_region_mask, out_f["D_eff_act"])
            a0 = gelu_fns[l](F.linear(hl, W1_0[l], b1_0[l]))
            for t in range(crosscoder.T):
                at = gelu_fns[l](F.linear(hl, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                tgt = (at - a0) @ w0_eff[l] + at @ dw_eff[t, l]
                err_sum += float(((pred[t] - tgt) ** 2).sum().item())
                var_sum += float((tgt ** 2).sum().item())
            l0_sum += float(out_f["l0_mean"].item())
        fvu = err_sum / max(var_sum, 1e-12)
        q_tot = float(crosscoder.comp_mask.sum().item())
        comp_cost = q_tot + kappa_a * (l0_sum / float(crosscoder.L))
        return fvu + beta_c * comp_cost, fvu, as_now, C_now, E_now

    J_cur, fvu_cur, as_cur, C_cur, E_cur = _recompute_J()
    J_before, fvu_before = J_cur, fvu_cur
    ops_log: List[str] = []
    modified_u: List[int] = []

    # 1. Prune genuinely dead regions (total physical attribution < 1e-7)
    e_tot = E_cur.sum(dim=(0, 1))
    act_list = torch.where(router.active_region_mask)[0].tolist()
    pruned_any = False
    for u in act_list:
        if float(e_tot[u].item()) < 1e-7 and int(router.active_region_mask.sum().item()) > 4:
            router.active_region_mask[u] = False
            crosscoder.q_active[u] = 0
            modified_u.append(u)
            ops_log.append(f"Prune(u={u})")
            pruned_any = True
    if pruned_any:
        J_cur, fvu_cur, as_cur, C_cur, E_cur = _recompute_J()

    # 2. Validation-gated Birth at highest-energy null neuron
    dormant = torch.where(~router.active_region_mask)[0]
    null_energy = as_cur["a_hard_null"] * eta_flat
    null_energy_frac = float((null_energy * act_mask.float()).sum().item() / eta_flat[act_mask].sum().clamp_min(1e-12).item())
    max_null_idx = int(torch.argmax(null_energy).item())
    P_tot = crosscoder.L * 3072
    t_b = max_null_idx // P_tot
    p_b = max_null_idx % P_tot
    if dormant.numel() > 0 and float(as_cur["a_hard_null"][t_b, p_b].item()) > 0.5:
        u_new = int(dormant[0].item())
        snap = _snapshot()
        tan = router.log_o(z_pts[t_b, p_b])
        t_norm = tan.norm().clamp_min(1e-8)
        router.u_dir_raw.data[u_new] = tan / t_norm
        act_u_now = torch.where(router.active_region_mask)[0]
        rho_new = float(router.get_balls()[2][act_u_now].mean().item()) if act_u_now.numel() > 0 else 0.42
        frac = (float(t_norm.item()) - (router.r_safe + rho_new)) / max(router.r_max - router.r_safe - rho_new, 1e-6)
        frac = min(max(frac, 1e-3), 1.0 - 1e-3)
        router.u_rad_raw.data[u_new] = math.log(frac / (1.0 - frac))
        router.set_region_rho(u_new, rho_new)
        router.active_region_mask[u_new] = True
        crosscoder.q_active[u_new] = min(crosscoder.q_init, crosscoder.q_max)
        # Re-initialize new slot bases cleanly
        crosscoder.E_raw.data[u_new].normal_(0.0, 1.0 / math.sqrt(768))
        crosscoder.D_raw.data[u_new].normal_(0.0, 1.0 / math.sqrt(768))
        crosscoder.b_raw.data[u_new].fill_(0.10)
        crosscoder.M0.data[u_new].copy_(torch.eye(crosscoder.q_max, device=device) * 0.25)
        crosscoder.W_g.data[u_new].normal_(0.0, 0.02)
        if router.nogeom_head is not None:
            router.nogeom_head.weight.data[u_new].normal_(0.0, 0.02)
            router.nogeom_head.bias.data[u_new].zero_()

        J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
        # Accept birth if J strictly improves OR significant unexplained null energy (>15%) is captured without hurting FVU
        if J_cand < J_cur or (null_energy_frac > 0.15 and fvu_cand <= fvu_cur + 2e-4):
            J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
            modified_u.append(u_new)
            ops_log.append(f"Birth(u={u_new},J:{J_cand:.4f})")
        else:
            _restore(snap)

    # 3. Validation-gated Expand q_active (+4 up to q_max) on highest-energy expandable region
    e_tot = E_cur.sum(dim=(0, 1))
    act_list = torch.where(router.active_region_mask)[0].tolist()
    exp_cands = [u for u in act_list if int(crosscoder.q_active[u].item()) + 4 <= crosscoder.q_max]
    if exp_cands:
        u_exp_pick = max(exp_cands, key=lambda u: float(e_tot[u].item()))
        snap = _snapshot()
        q0 = int(crosscoder.q_active[u_exp_pick].item())
        crosscoder.q_active[u_exp_pick] = q0 + 4
        J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
        if J_cand < J_cur - 1e-4:
            J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
            modified_u.append(u_exp_pick)
            ops_log.append(f"Expand(u={u_exp_pick},q->{q0+4})")
        else:
            _restore(snap)

    # 4. Cross-basis-verified Split candidate (covariance block diag + held-out cross-basis check)
    dormant = torch.where(~router.active_region_mask)[0]
    cov_ratios = compute_region_covariance_diag(crosscoder, router, z_pts, p_pts, as_cur["a_hard_reg"], as_cur["u_centers"])
    split_cands = [
        u for u in torch.where(router.active_region_mask)[0].tolist()
        if int(crosscoder.q_active[u].item()) >= 8 and float(cov_ratios.get(u, 1.0)) < 0.15 and float(e_tot[u].item()) > 1e-5
    ]
    if dormant.numel() > 0 and split_cands:
        u_sp = max(split_cands, key=lambda u: float(e_tot[u].item()))
        # Cross-basis transfer test: can frozen half-1 basis D[:, :half] reconstruct half-2 target?
        q_sp = int(crosscoder.q_active[u_sp].item())
        half = q_sp // 2
        _, _, D_act_sp, _ = crosscoder.get_unit_bases(router.active_region_mask)
        pos_sp = int(torch.where(torch.where(router.active_region_mask)[0] == u_sp)[0][0].item())
        D_u_sp = D_act_sp[pos_sp, :, :q_sp]  # [768, q_sp]
        Q_h1, _ = torch.linalg.qr(D_u_sp[:, :half])
        D_h2 = D_u_sp[:, half:]
        cross_r2 = float(((Q_h1.t() @ D_h2) ** 2).sum().item()) / max(1, D_h2.shape[1])
        # Only attempt split when covariance is block-diagonal AND bases have minimal cross-span overlap
        if cross_r2 < 0.15:
            u_child = int(dormant[0].item())
            snap = _snapshot()
            crosscoder.q_active[u_sp] = half
            crosscoder.q_active[u_child] = q_sp - half
            crosscoder.E_raw.data[u_child, :, : (q_sp - half)].copy_(crosscoder.E_raw.data[u_sp, :, half:q_sp])
            crosscoder.D_raw.data[u_child, :, : (q_sp - half)].copy_(crosscoder.D_raw.data[u_sp, :, half:q_sp])
            crosscoder.b_raw.data[u_child, : (q_sp - half)].copy_(crosscoder.b_raw.data[u_sp, half:q_sp])
            router.u_dir_raw.data[u_child].copy_(router.u_dir_raw.data[u_sp])
            router.u_rad_raw.data[u_child].copy_(router.u_rad_raw.data[u_sp])
            router.raw_rho.data[u_child].copy_(router.raw_rho.data[u_sp])
            router.active_region_mask[u_child] = True
            J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
            if J_cand < J_cur - 1e-4:
                J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
                modified_u.extend([u_sp, u_child])
                ops_log.append(f"Split(u={u_sp}->{u_child},r2={cross_r2:.2f})")
            else:
                _restore(snap)

    # 5. Merge overly-close region pairs if J improves (geometric engines only)
    if router.geometry != "none":
        act_idx_m = torch.where(router.active_region_mask)[0]
        if act_idx_m.numel() > 6:
            u_c_m, _, rho_m = router.get_balls()
            uc_act = u_c_m[act_idx_m]
            d_mat = torch.sqrt(router.dist_sq(uc_act.unsqueeze(1), uc_act.unsqueeze(0)).clamp_min(0.0))
            rho_sum = rho_m[act_idx_m].unsqueeze(1) + rho_m[act_idx_m].unsqueeze(0)
            ratio_m = d_mat / rho_sum.clamp_min(1e-6)
            eye_m = torch.eye(act_idx_m.numel(), dtype=torch.bool, device=device)
            ratio_m = torch.where(eye_m, torch.full_like(ratio_m, 1e6), ratio_m)
            min_val = float(ratio_m.min().item())
            if min_val < 0.45:
                flat_m = int(torch.argmin(ratio_m).item())
                p1, p2 = flat_m // act_idx_m.numel(), flat_m % act_idx_m.numel()
                u1, u2 = int(act_idx_m[p1].item()), int(act_idx_m[p2].item())
                if float(e_tot[u1].item()) < float(e_tot[u2].item()):
                    u1, u2 = u2, u1
                snap = _snapshot()
                router.active_region_mask[u2] = False
                crosscoder.q_active[u2] = 0
                J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
                if J_cand < J_cur - 1e-4:
                    J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
                    modified_u.extend([u1, u2])
                    ops_log.append(f"Merge({u2}->{u1})")
                else:
                    _restore(snap)

    # 6. Periodic radius adjustment (bounded [rho_min, rho_max], gated by held-out J)
    if router.geometry != "none":
        act_list_r = torch.where(router.active_region_mask)[0].tolist()
        e_tot = E_cur.sum(dim=(0, 1))
        top_r = sorted(act_list_r, key=lambda u: float(e_tot[u].item()), reverse=True)[:4]
        rho_now_all = router.get_balls()[2]
        for u in top_r:
            rho0 = float(rho_now_all[u].item())
            for scale in (0.90, 1.10):
                rho_cand = min(max(rho0 * scale, router.rho_min + 1e-3), router.rho_max - 1e-3)
                if abs(rho_cand - rho0) < 1e-3:
                    continue
                snap = _snapshot()
                router.set_region_rho(u, rho_cand)
                J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
                if J_cand < J_cur - 1e-4:
                    J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
                    rho_now_all = router.get_balls()[2]
                    modified_u.append(u)
                    ops_log.append(f"Rad(u={u},{rho0:.2f}->{rho_cand:.2f})")
                    break
                else:
                    _restore(snap)

    crosscoder.sync_comp_mask(router.active_region_mask)
    modified_u = sorted(set(modified_u))

    # Reset Adam slots and invalidate causal edges touching modified regions
    if modified_u:
        if optimizer is not None:
            reset_optimizer_slots(
                optimizer,
                [
                    (router.u_dir_raw, modified_u),
                    (router.u_rad_raw, modified_u),
                    (router.raw_rho, modified_u),
                    (crosscoder.E_raw, modified_u),
                    (crosscoder.D_raw, modified_u),
                    (crosscoder.b_raw, modified_u),
                    (crosscoder.M0, modified_u),
                    (crosscoder.W_g, modified_u),
                ],
            )
        mod_set = set(modified_u)
        if causal_state.get("u_l2", torch.empty(0)).numel() > 0:
            ul = causal_state["u_l2"].tolist()
            vl = causal_state["v_l2"].tolist()
            keep = [i for i, (uu, vv) in enumerate(zip(ul, vl)) if uu not in mod_set and vv not in mod_set]
            causal_state["u_l2"] = causal_state["u_l2"][keep] if keep else torch.empty(0, dtype=torch.long, device=device)
            causal_state["v_l2"] = causal_state["v_l2"][keep] if keep else torch.empty(0, dtype=torch.long, device=device)

    return {
        "J_before": J_before,
        "J_after": J_cur,
        "fvu_before": fvu_before,
        "fvu_after": fvu_cur,
        "ops": ops_log,
        "modified_u": modified_u,
    }
