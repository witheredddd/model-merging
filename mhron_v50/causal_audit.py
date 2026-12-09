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
    E_phys: torch.Tensor,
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
    Honest G2 Cross-Layer & Cross-Task Transfer Verification on held-out probe h_val:
      - Uses IDENTICAL apply_read_calib(l, h) and IDENTICAL diagonal c_fit parameterization
        for BOTH learned shared bases (E_u, D_u) and equal-rank random orthonormal (E_rand, D_rand).
      1) Cross-Layer Leave-One-Layer-Out (LOLO): fit c_fit on train layers {l != l_tgt} ONLY,
         evaluate zero-shot on held-out target layer l_tgt (for B5..B11; B12 fits on B5..B11).
      2) 7x7 Cross-Layer Pairwise Transfer: fit on source layer l_s train, evaluate on l_t val (off-diagonal mean).
      3) Cross-Task Subset Transfer: select region subset active in source task t_s, fit ONLY diagonal
         c_fit on target task t_t train (same-subset equal-rank random baseline), evaluate on t_t val.
      4) Same-Layer Dict Fit (explicitly labeled as in-layer generalization, NOT cross-layer transfer).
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
            "in_layer_dict_fit_shared": [1.0] * L,
            "in_layer_dict_fit_random": [1.0] * L,
            "cross_layer_lolo_shared": [1.0] * L,
            "cross_layer_lolo_random": [1.0] * L,
            "mean_fvu_b5_b11_shared": 1.0,
            "mean_fvu_b5_b11_random": 1.0,
            "b12_fvu_shared": 1.0,
            "b12_fvu_random": 1.0,
            "cross_layer_offdiag_b5_b11_shared": 1.0,
            "cross_layer_offdiag_b5_b11_random": 1.0,
            "cross_task_fvu_shared": 1.0,
            "cross_task_fvu_random": 1.0,
            "cross_task_pairs": {},
        }

    crosscoder.calibrate_fixed_thresholds(
        h_train, C, router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity
    )

    # Same-dimension equal-rank random orthonormal (E_rand, D_rand) evaluated after the exact same apply_read_calib!
    E_rand_full, _ = torch.linalg.qr(torch.randn(768, min(768, M_true), device=device))
    D_rand_full, _ = torch.linalg.qr(torch.randn(768, min(768, M_true), device=device))
    if M_true > 768:
        extra_e = F.normalize(torch.randn(768, M_true - 768, device=device), dim=0)
        extra_d = F.normalize(torch.randn(768, M_true - 768, device=device), dim=0)
        E_rand_full = torch.cat([E_rand_full, extra_e], dim=1)
        D_rand_full = torch.cat([D_rand_full, extra_d], dim=1)

    layer_fvu_direct: List[float] = []
    in_layer_shared: List[float] = []
    in_layer_rand: List[float] = []

    H_s_list, rhs_s_list = [], []
    H_r_list, rhs_r_list = [], []
    F_tr_s_list, F_va_s_list, D_s_list = [], [], []
    F_tr_r_list, F_va_r_list, D_r_list = [], [], []
    Y_tr_all, Y_va_all = [], []

    reg_s = 1e-2 * torch.eye(M_true, device=device)
    reg_r = 1e-2 * torch.eye(M_true, device=device)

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

        F_tr_s = out_tr["f_sp"].reshape(-1, len(act_idx) * crosscoder.q_max)[:, active_flat]
        F_va_s = out_va["f_sp"].reshape(-1, len(act_idx) * crosscoder.q_max)[:, active_flat]
        D_l_s = out_va["D_eff_act"].permute(1, 0, 2).reshape(768, -1)[:, active_flat]

        # Random baseline uses EXACT SAME apply_read_calib & apply_write_calib & BatchTopK L0 budget!
        h_cal_tr = crosscoder.apply_read_calib(l, h_tr_l).reshape(-1, 768)
        h_cal_va = crosscoder.apply_read_calib(l, h_va_l).reshape(-1, 768)
        R_tr_raw = F.relu(h_cal_tr @ E_rand_full)
        R_va_raw = F.relu(h_cal_va @ E_rand_full)
        k_tok = min(M_true, max(1, int(round(k_frac * M_true))))
        if use_sparsity and k_tok < M_true:
            _, tr_i = torch.topk(R_tr_raw, k=k_tok, dim=-1)
            _, va_i = torch.topk(R_va_raw, k=k_tok, dim=-1)
            m_tr = torch.zeros_like(R_tr_raw).scatter_(1, tr_i, 1.0)
            m_va = torch.zeros_like(R_va_raw).scatter_(1, va_i, 1.0)
            F_tr_r = R_tr_raw * m_tr
            F_va_r = R_va_raw * m_va
        else:
            F_tr_r, F_va_r = R_tr_raw, R_va_raw
        D_l_r = crosscoder.apply_write_calib(l, D_rand_full)

        a0_tr = gelu_fns[l](F.linear(h_tr_l, W1_0[l], b1_0[l]))
        a0_va = gelu_fns[l](F.linear(h_va_l, W1_0[l], b1_0[l]))
        Y_tr_t, Y_va_t = [], []
        rhs_s_t, rhs_r_t = [], []
        mse_s, mse_r, mse_d, var_l = 0.0, 0.0, 0.0, 0.0

        H_s = (F_tr_s.t() @ F_tr_s) * (D_l_s.t() @ D_l_s)
        H_r = (F_tr_r.t() @ F_tr_r) * (D_l_r.t() @ D_l_r)

        for t in range(T):
            at_tr = gelu_fns[l](F.linear(h_tr_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
            Y_tr = ((at_tr - a0_tr) @ w0_eff[l] + at_tr @ dw_eff[t, l]).reshape(-1, 768)
            at_va = gelu_fns[l](F.linear(h_va_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
            Y_va = ((at_va - a0_va) @ w0_eff[l] + at_va @ dw_eff[t, l]).reshape(-1, 768)
            Y_tr_t.append(Y_tr); Y_va_t.append(Y_va)

            rs = ((F_tr_s.t() @ Y_tr) * D_l_s.t()).sum(dim=1)
            rr = ((F_tr_r.t() @ Y_tr) * D_l_r.t()).sum(dim=1)
            rhs_s_t.append(rs); rhs_r_t.append(rr)

            # Same-layer in-layer dict fit (using identical diagonal c_fit parameterization for BOTH)
            cs = torch.linalg.solve(H_s + reg_s, rs)
            cr = torch.linalg.solve(H_r + reg_r, rr)
            Yh_s = (F_va_s * cs.unsqueeze(0)) @ D_l_s.t()
            Yh_r = (F_va_r * cr.unsqueeze(0)) @ D_l_r.t()

            mse_s += float(((Y_va - Yh_s) ** 2).sum().item())
            mse_r += float(((Y_va - Yh_r) ** 2).sum().item())
            mse_d += float(((Y_va - pred_dir[t].reshape(-1, 768)) ** 2).sum().item())
            var_l += float((Y_va ** 2).sum().item())

        in_layer_shared.append(mse_s / max(var_l, 1e-12))
        in_layer_rand.append(mse_r / max(var_l, 1e-12))
        layer_fvu_direct.append(mse_d / max(var_l, 1e-12))

        H_s_list.append(H_s); H_r_list.append(H_r)
        rhs_s_list.append(rhs_s_t); rhs_r_list.append(rhs_r_t)
        F_tr_s_list.append(F_tr_s); F_va_s_list.append(F_va_s); D_s_list.append(D_l_s)
        F_tr_r_list.append(F_tr_r); F_va_r_list.append(F_va_r); D_r_list.append(D_l_r)
        Y_tr_all.append(Y_tr_t); Y_va_all.append(Y_va_t)

    # 1. TRUE Leave-One-Layer-Out (LOLO) Cross-Layer Transfer
    lolo_shared: List[float] = []
    lolo_rand: List[float] = []
    for lt in range(L):
        src_layers = [l for l in range(7) if l != lt] if lt < 7 else list(range(7))
        H_src_s = sum(H_s_list[l] for l in src_layers) + reg_s
        H_src_r = sum(H_r_list[l] for l in src_layers) + reg_r
        ms_l, mr_l, vl_l = 0.0, 0.0, 0.0
        for t in range(T):
            rs_src = sum(rhs_s_list[l][t] for l in src_layers)
            rr_src = sum(rhs_r_list[l][t] for l in src_layers)
            cs = torch.linalg.solve(H_src_s, rs_src)
            cr = torch.linalg.solve(H_src_r, rr_src)
            Yh_s = (F_va_s_list[lt] * cs.unsqueeze(0)) @ D_s_list[lt].t()
            Yh_r = (F_va_r_list[lt] * cr.unsqueeze(0)) @ D_r_list[lt].t()
            Yv = Y_va_all[lt][t]
            ms_l += float(((Yv - Yh_s) ** 2).sum().item())
            mr_l += float(((Yv - Yh_r) ** 2).sum().item())
            vl_l += float((Yv ** 2).sum().item())
        lolo_shared.append(ms_l / max(vl_l, 1e-12))
        lolo_rand.append(mr_l / max(vl_l, 1e-12))

    # 2. 7x7 Off-Diagonal Pairwise Cross-Layer Transfer (fit strictly on B_{ls+5}, eval on B_{lt+5}, ls != lt)
    offdiag_s, offdiag_r = [], []
    for ls in range(7):
        Hs_ls = H_s_list[ls] + reg_s
        Hr_ls = H_r_list[ls] + reg_r
        c_s_t = [torch.linalg.solve(Hs_ls, rhs_s_list[ls][t]) for t in range(T)]
        c_r_t = [torch.linalg.solve(Hr_ls, rhs_r_list[ls][t]) for t in range(T)]
        for lt in range(7):
            if ls == lt:
                continue
            ms_p, mr_p, vl_p = 0.0, 0.0, 0.0
            for t in range(T):
                Yh_s = (F_va_s_list[lt] * c_s_t[t].unsqueeze(0)) @ D_s_list[lt].t()
                Yh_r = (F_va_r_list[lt] * c_r_t[t].unsqueeze(0)) @ D_r_list[lt].t()
                Yv = Y_va_all[lt][t]
                ms_p += float(((Yv - Yh_s) ** 2).sum().item())
                mr_p += float(((Yv - Yh_r) ** 2).sum().item())
                vl_p += float((Yv ** 2).sum().item())
            offdiag_s.append(ms_p / max(vl_p, 1e-12))
            offdiag_r.append(mr_p / max(vl_p, 1e-12))

    # 3. TRUE Cross-Task Transfer: restrict to regions active in t_src, fit diagonal c_fit on t_tgt train, eval t_tgt val
    e_task_u = E_phys.sum(dim=1)  # [T, K_max]
    comp_to_active_pos = torch.full((crosscoder.K_max, crosscoder.q_max), -1, dtype=torch.long, device=device)
    flat_act_idx_global = act_idx.unsqueeze(1) * crosscoder.q_max + torch.arange(crosscoder.q_max, device=device).unsqueeze(0)
    flat_cm_positions = flat_act_idx_global.reshape(-1)[cm_act.reshape(-1)]
    comp_to_active_pos[flat_cm_positions // crosscoder.q_max, flat_cm_positions % crosscoder.q_max] = torch.arange(M_true, device=device)

    cross_task_pairs = {}
    ct_s_list, ct_r_list = [], []
    for ts in range(T):
        et_s = e_task_u[ts]
        u_src = torch.where(router.active_region_mask & (et_s > 0.05 * et_s.max().clamp_min(1e-12)))[0]
        if u_src.numel() == 0:
            sub_cols = torch.arange(M_true, device=device)
        else:
            pos_sub = comp_to_active_pos[u_src].reshape(-1)
            sub_cols = pos_sub[pos_sub >= 0]
        m_sub = int(sub_cols.numel())
        if m_sub == 0:
            sub_cols = torch.arange(M_true, device=device)
            m_sub = M_true
        reg_sub = 1e-2 * torch.eye(m_sub, device=device)

        for tt in range(T):
            if ts == tt:
                continue
            ms_ct, mr_ct, vl_ct = 0.0, 0.0, 0.0
            for l in range(7):  # B5..B11
                Fs_tr = F_tr_s_list[l][:, sub_cols]; Fs_va = F_va_s_list[l][:, sub_cols]; Ds = D_s_list[l][:, sub_cols]
                Fr_tr = F_tr_r_list[l][:, sub_cols]; Fr_va = F_va_r_list[l][:, sub_cols]; Dr = D_r_list[l][:, sub_cols]
                Hs = (Fs_tr.t() @ Fs_tr) * (Ds.t() @ Ds) + reg_sub
                Hr = (Fr_tr.t() @ Fr_tr) * (Dr.t() @ Dr) + reg_sub
                rs = ((Fs_tr.t() @ Y_tr_all[l][tt]) * Ds.t()).sum(dim=1)
                rr = ((Fr_tr.t() @ Y_tr_all[l][tt]) * Dr.t()).sum(dim=1)
                cs = torch.linalg.solve(Hs, rs)
                cr = torch.linalg.solve(Hr, rr)
                Yv = Y_va_all[l][tt]
                ms_ct += float(((Yv - (Fs_va * cs.unsqueeze(0)) @ Ds.t()) ** 2).sum().item())
                mr_ct += float(((Yv - (Fr_va * cr.unsqueeze(0)) @ Dr.t()) ** 2).sum().item())
                vl_ct += float((Yv ** 2).sum().item())
            f_s = ms_ct / max(vl_ct, 1e-12)
            f_r = mr_ct / max(vl_ct, 1e-12)
            cross_task_pairs[f"{ts}->{tt}"] = {"shared": f_s, "random": f_r, "n_src_comps": m_sub}
            ct_s_list.append(f_s); ct_r_list.append(f_r)

    return {
        "layer_fvu_direct_val": layer_fvu_direct,
        "in_layer_dict_fit_shared": in_layer_shared,
        "in_layer_dict_fit_random": in_layer_rand,
        "cross_layer_lolo_shared": lolo_shared,
        "cross_layer_lolo_random": lolo_rand,
        "mean_fvu_b5_b11_shared": sum(lolo_shared[:7]) / 7.0,
        "mean_fvu_b5_b11_random": sum(lolo_rand[:7]) / 7.0,
        "b12_fvu_shared": lolo_shared[7],
        "b12_fvu_random": lolo_rand[7],
        "cross_layer_offdiag_b5_b11_shared": sum(offdiag_s) / max(1, len(offdiag_s)),
        "cross_layer_offdiag_b5_b11_random": sum(offdiag_r) / max(1, len(offdiag_r)),
        "cross_task_fvu_shared": sum(ct_s_list) / max(1, len(ct_s_list)),
        "cross_task_fvu_random": sum(ct_r_list) / max(1, len(ct_r_list)),
        "cross_task_pairs": cross_task_pairs,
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
    k_frac: float = 0.20,
    k_max_cap: int = 256,
    use_sparsity: bool = True,
) -> Dict[str, object]:
    """
    Context-aware Native RW trajectory causal intervention across region-layer instances u^{(t,l)}:
      - Evaluates statistical significance (J >= j_thresh, D >= d_thresh, J - 1.96*J_se > 0) PER CONTEXT (t, lu, lv, u, v) FIRST!
      - Checks cross-context sign contradictions (n_neg_sig > 0) before promoting (u -> v) to global L2 refinement DAG!
    """
    T, L = crosscoder.T, crosscoder.L
    act_idx = torch.where(router.active_region_mask)[0]
    K_act = int(act_idx.numel())
    device = hb4_probe.device
    B = int(hb4_probe.shape[1])

    out_0 = forward_from_b5_with_func_sub(wrapper, hb4_probe, return_ln2=True)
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
            f0 = crosscoder.encode_layer_f(l, h0_l, C[:, l], router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True)
            ft = crosscoder.encode_layer_f(l, ht_l, C[:, l], router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True)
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

    # Run 1 intervention forward per selected upstream instance (t, lu, u), keeping exact (t, lu, lv, u, v) context!
    pair_contexts: Dict[Tuple[int, int], List[dict]] = {}
    edge_records: List[dict] = []
    n_pos_sig_ctx = 0
    n_neg_sig_ctx = 0

    for _, t, lu, u_id in up_cands:
        def _sub_fn(x_ln2_nld: torch.Tensor) -> torch.Tensor:
            if lu == L - 1:
                cls_delta = crosscoder.predict_region_instances(
                    lu, t, u_id, x_ln2_nld[:, 0:1], C, router.active_region_mask, use_sparsity=use_sparsity, eval_mode=True
                )
                out_full = torch.zeros_like(x_ln2_nld)
                out_full[:, 0:1] = cls_delta
                return out_full
            return crosscoder.predict_region_instances(
                lu, t, u_id, x_ln2_nld, C, router.active_region_mask, use_sparsity=use_sparsity, eval_mode=True
            )

        o_ab = forward_from_b5_with_func_sub(
            wrapper, hb4_probe, exp_dW1[t], exp_db1[t], exp_dW2[t], exp_db2[t],
            sub_layer_idx=lu, sub_delta_fn=_sub_fn, return_ln2=True,
        )
        for lv in range(lu + 1, L):
            ha_l = (o_ab["ln2"][lv][:, tok_idx_mid] if lv < L - 1 else o_ab["ln2"][lv][:, 0:1]).float()
            fa = crosscoder.encode_layer_f(lv, ha_l, C[:, lv], router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity, eval_mode=True)
            for pos_v, v_id in enumerate(act_idx.tolist()):
                if v_id == u_id or (t, lv, v_id) not in F_clean_inst:
                    continue
                D_v = fa["D_eff_act"][pos_v]
                cm_v = crosscoder.comp_mask[v_id].float()
                c_tv = C[t, lv, v_id] * cm_v
                fa_v = torch.einsum("bkq,q,dq->bkd", fa["f_sp"][:, :, pos_v], c_tv, D_v)
                delta_uv = F_clean_inst[(t, lv, v_id)] - fa_v
                T_v = T_traj_inst[(t, lv, v_id)]
                Fc_v = F_clean_inst[(t, lv, v_id)]

                t_norm2 = float((T_v ** 2).sum().item())
                f_norm2 = float((Fc_v ** 2).sum().item())
                if t_norm2 < 1e-10 or f_norm2 < 1e-10:
                    continue
                J_uv = float((delta_uv * T_v).sum().item()) / (t_norm2 + 1e-12)
                D_uv = math.sqrt(float((delta_uv ** 2).sum().item()) / (f_norm2 + 1e-12))

                j_img = (delta_uv * T_v).sum(dim=(1, 2)) / ((T_v ** 2).sum(dim=(1, 2)) + 1e-8)
                j_se = (float(j_img.std().item()) / math.sqrt(max(1, B))) if B > 1 else 0.0

                pos_sig = (J_uv >= j_thresh) and (D_uv >= d_thresh) and ((J_uv - 1.96 * j_se) > 0.0)
                neg_sig = (J_uv <= -j_thresh) and (D_uv >= d_thresh) and ((J_uv + 1.96 * j_se) < 0.0)
                rec = {
                    "t": t, "lu": lu + 5, "lv": lv + 5, "u": u_id, "v": v_id,
                    "J": J_uv, "J_se": j_se, "D": D_uv, "pos_sig": pos_sig, "neg_sig": neg_sig,
                }
                pair_contexts.setdefault((u_id, v_id), []).append(rec)
                if pos_sig:
                    n_pos_sig_ctx += 1
                    edge_records.append(rec)
                elif neg_sig:
                    n_neg_sig_ctx += 1
                    edge_records.append(rec)
                elif abs(J_uv) >= j_thresh or D_uv >= d_thresh:
                    edge_records.append(rec)

    # Aggregate context-verified pairs: reject pairs with ANY contradictory negative context!
    _, _, D_all, _ = crosscoder.get_unit_bases(router.active_region_mask)
    cm_all = crosscoder.comp_mask[act_idx]
    u_l2_list, v_l2_list, u_l3_list, v_l3_list = [], [], [], []
    g2p = torch.full((crosscoder.K_max,), -1, dtype=torch.long, device=device)
    g2p[act_idx] = torch.arange(K_act, device=device)
    cand_pairs = []
    n_sign_contradictions = 0

    for (uu, vv), ctxs in pair_contexts.items():
        pos_ctxs = [c for c in ctxs if c["pos_sig"]]
        neg_ctxs = [c for c in ctxs if c["neg_sig"]]
        if pos_ctxs and neg_ctxs:
            n_sign_contradictions += 1
        if not pos_ctxs or neg_ctxs:
            if neg_ctxs and len(neg_ctxs) > 0:
                u_l3_list.append(uu); v_l3_list.append(vv)
            continue

        pu, pv = int(g2p[uu].item()), int(g2p[vv].item())
        if pu < 0 or pv < 0:
            continue
        Du = D_all[pu, :, cm_all[pu]]
        Dv = D_all[pv, :, cm_all[pv]]
        if Du.shape[1] == 0 or Dv.shape[1] == 0:
            continue
        Qu, _ = torch.linalg.qr(Du)
        Qv, _ = torch.linalg.qr(Dv)
        inherit_r2 = float(((Qu.t() @ Qv) ** 2).sum().item()) / float(Qv.shape[1])
        rand_r2 = float(Qu.shape[1]) / 768.0
        unique_frac = max(0.0, 1.0 - inherit_r2)
        mean_j_pos = sum(c["J"] for c in pos_ctxs) / float(len(pos_ctxs))
        if inherit_r2 > max(2.5 * rand_r2, 0.12) and unique_frac >= 0.25:
            cand_pairs.append((mean_j_pos, uu, vv))
        else:
            u_l3_list.append(uu); v_l3_list.append(vv)

    # DAG enforcement for global L2 multi-parent partial order
    cand_pairs.sort(reverse=True)
    reach = torch.zeros((crosscoder.K_max, crosscoder.K_max), dtype=torch.bool, device=device)
    for _, uu, vv in cand_pairs:
        if bool(reach[vv, uu].item()):
            u_l3_list.append(uu); v_l3_list.append(vv)
            continue
        u_l2_list.append(uu); v_l2_list.append(vv)
        reach[uu, vv] = True
        reach = reach | ((reach.float() @ reach.float()) > 0)

    e_by_rl = E_phys.sum(dim=0) > 1e-5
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
        "n_pos_sig_contexts": n_pos_sig_ctx,
        "n_neg_sig_contexts": n_neg_sig_ctx,
        "n_sign_contradictions": n_sign_contradictions,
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

    if router.geometry == "random_partition":
        crosscoder.sync_comp_mask(router.active_region_mask)
        crosscoder.calibrate_fixed_thresholds(
            h_train_cal, C_zeros := torch.zeros(crosscoder.T, crosscoder.L, crosscoder.K_max, crosscoder.q_max, device=device),
            router.active_region_mask, k_frac=k_frac, k_max_cap=k_max_cap, use_sparsity=use_sparsity,
        )
        return {"J_before": 0.0, "J_after": 0.0, "fvu_before": 0.0, "fvu_after": 0.0, "ops": [], "modified_u": []}

    def _recompute_J() -> Tuple[float, float, dict, torch.Tensor, torch.Tensor]:
        crosscoder.sync_comp_mask(router.active_region_mask)
        # Unified competition evaluation across all 3 learned geometries: hard Entmax-1.5
        as_now = router.route(z_pts, h_sym, act_mask, mode="hard", unconstrained_global=False)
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
        crosscoder.b_raw.data[u_new].fill_(0.0)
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

    # 4. True Geometric Split (spatially separate centers along tangent principal axis + full M0/W_g slicing)
    dormant = torch.where(~router.active_region_mask)[0]
    cov_ratios = compute_region_covariance_diag(crosscoder, router, z_pts, p_pts, as_cur["a_hard_reg"], as_cur["u_centers"])
    split_cands = [
        u for u in torch.where(router.active_region_mask)[0].tolist()
        if int(crosscoder.q_active[u].item()) >= 8 and float(cov_ratios.get(u, 1.0)) < 0.15 and float(e_tot[u].item()) > 1e-5
    ]
    if dormant.numel() > 0 and split_cands:
        u_sp = max(split_cands, key=lambda u: float(e_tot[u].item()))
        q_sp = int(crosscoder.q_active[u_sp].item())
        half = q_sp // 2
        _, _, D_act_sp, _ = crosscoder.get_unit_bases(router.active_region_mask)
        pos_sp = int(torch.where(torch.where(router.active_region_mask)[0] == u_sp)[0][0].item())
        D_u_sp = D_act_sp[pos_sp, :, :q_sp]
        Q_h1, _ = torch.linalg.qr(D_u_sp[:, :half])
        D_h2 = D_u_sp[:, half:]
        cross_r2 = float(((Q_h1.t() @ D_h2) ** 2).sum().item()) / max(1, D_h2.shape[1])
        m_u = as_cur["a_hard_reg"][..., u_sp] > 1e-5
        if cross_r2 < 0.15 and int(m_u.sum().item()) >= 4:
            u_child = int(dormant[0].item())
            snap = _snapshot()
            q_rem = q_sp - half

            # Compute spatially separated centers when geometric engine is active
            ti_s, pi_s = torch.where(m_u)
            w_s = (as_cur["a_hard_reg"][ti_s, pi_s, u_sp] * eta_flat[ti_s, pi_s]).clamp_min(1e-8)
            if router.geometry != "none":
                u_c_sp = as_cur["u_centers"][u_sp]
                v_s = router.logmap_to_o(u_c_sp.unsqueeze(0).expand(ti_s.numel(), -1), z_pts[ti_s, pi_s])
                v_cen = v_s - (w_s.unsqueeze(-1) * v_s).sum(dim=0, keepdim=True) / w_s.sum()
                if float(v_cen.norm().item()) > 1e-5:
                    _, _, vt_v = torch.linalg.svd(v_cen, full_matrices=False)
                    proj_1d = v_cen @ vt_v[0]
                    mask_g1 = proj_1d >= 0.0
                    if mask_g1.sum() < 2 or (~mask_g1).sum() < 2:
                        med = torch.median(proj_1d)
                        mask_g1 = proj_1d >= med
                else:
                    mask_g1 = torch.arange(ti_s.numel(), device=device) < (ti_s.numel() // 2)
                m1 = (w_s[mask_g1].unsqueeze(-1) * v_s[mask_g1]).sum(dim=0) / w_s[mask_g1].sum().clamp_min(1e-8)
                m2 = (w_s[~mask_g1].unsqueeze(-1) * v_s[~mask_g1]).sum(dim=0) / w_s[~mask_g1].sum().clamp_min(1e-8)
                if float((m1 - m2).norm().item()) < 0.08:
                    # Enforce minimum tangent separation 0.10
                    e_dir = torch.zeros_like(m1); e_dir[0] = 1.0
                    m1 = m1 + 0.05 * e_dir; m2 = m2 - 0.05 * e_dir
                rho_old = float(as_cur["rho_u"][u_sp].item())
                rho_sp_new = max(router.rho_min + 1e-3, 0.80 * rho_old)
                u_tan0 = router.log_o(u_c_sp)
                for u_target, m_off in ((u_sp, m1), (u_child, m2)):
                    tan_tgt = u_tan0 + m_off
                    t_norm = tan_tgt.norm().clamp_min(1e-8)
                    router.u_dir_raw.data[u_target] = tan_tgt / t_norm
                    r_tgt = float(t_norm.clamp(min=router.r_safe + rho_sp_new + 0.02, max=router.r_max - 0.05).item())
                    frac = (r_tgt - (router.r_safe + rho_sp_new)) / max(router.r_max - router.r_safe - rho_sp_new, 1e-6)
                    frac = min(max(frac, 1e-3), 1.0 - 1e-3)
                    router.u_rad_raw.data[u_target] = math.log(frac / (1.0 - frac))
                    router.set_region_rho(u_target, rho_sp_new)
            else:
                router.nogeom_head.weight.data[u_child].copy_(router.nogeom_head.weight.data[u_sp] + 0.02 * torch.randn_like(router.nogeom_head.weight.data[u_sp]))
                router.nogeom_head.bias.data[u_child].copy_(router.nogeom_head.bias.data[u_sp])

            # Slice ALL component params: E_raw, D_raw, b_raw, M0 rows/cols, and W_g!
            crosscoder.q_active[u_sp] = half
            crosscoder.q_active[u_child] = q_rem
            crosscoder.E_raw.data[u_child, :, :q_rem].copy_(crosscoder.E_raw.data[u_sp, :, half:q_sp])
            crosscoder.D_raw.data[u_child, :, :q_rem].copy_(crosscoder.D_raw.data[u_sp, :, half:q_sp])
            crosscoder.b_raw.data[u_child, :q_rem].copy_(crosscoder.b_raw.data[u_sp, half:q_sp])
            crosscoder.M0.data[u_child].zero_()
            crosscoder.M0.data[u_child, :q_rem, :].copy_(crosscoder.M0.data[u_sp, half:q_sp, :])
            crosscoder.W_g.data[u_child].zero_()
            crosscoder.W_g.data[u_child, :q_rem, :].copy_(crosscoder.W_g.data[u_sp, half:q_sp, :])
            router.active_region_mask[u_child] = True

            J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
            if J_cand < J_cur - 1e-4:
                J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
                modified_u.extend([u_sp, u_child])
                ops_log.append(f"Split(u={u_sp}->{u_child},r2={cross_r2:.2f})")
            else:
                _restore(snap)

    # 5. True Component + Geometry Merge for overly-close region pairs (geometric engines only)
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

                # Merge center to energy-weighted tangent midpoint + union radius
                e1, e2 = max(1e-8, float(e_tot[u1].item())), max(1e-8, float(e_tot[u2].item()))
                w1m = e1 / (e1 + e2)
                w2m = e2 / (e1 + e2)
                t_mid = w1m * router.log_o(u_c_m[u1]) + w2m * router.log_o(u_c_m[u2])
                d_pair = float(d_mat[p1, p2].item())
                rho_merged = min(router.rho_max - 1e-3, max(float(rho_m[u1].item()), float(rho_m[u2].item())) + 0.5 * d_pair)
                t_norm = t_mid.norm().clamp_min(1e-8)
                router.u_dir_raw.data[u1] = t_mid / t_norm
                r_tgt = float(t_norm.clamp(min=router.r_safe + rho_merged + 0.02, max=router.r_max - 0.05).item())
                frac = (r_tgt - (router.r_safe + rho_merged)) / max(router.r_max - router.r_safe - rho_merged, 1e-6)
                frac = min(max(frac, 1e-3), 1.0 - 1e-3)
                router.u_rad_raw.data[u1] = math.log(frac / (1.0 - frac))
                router.set_region_rho(u1, rho_merged)

                # Merge active bases (E, D, b, M0, W_g) from u1 and u2, truncating by ||C||_2 if q1 + q2 > q_max
                q1, q2 = int(crosscoder.q_active[u1].item()), int(crosscoder.q_active[u2].item())
                E_cat = torch.cat([crosscoder.E_raw.data[u1, :, :q1], crosscoder.E_raw.data[u2, :, :q2]], dim=1)
                D_cat = torch.cat([crosscoder.D_raw.data[u1, :, :q1], crosscoder.D_raw.data[u2, :, :q2]], dim=1)
                b_cat = torch.cat([crosscoder.b_raw.data[u1, :q1], crosscoder.b_raw.data[u2, :q2]], dim=0)
                M0_cat = torch.cat([crosscoder.M0.data[u1, :q1, :], crosscoder.M0.data[u2, :q2, :]], dim=0)
                Wg_cat = torch.cat([crosscoder.W_g.data[u1, :q1, :], crosscoder.W_g.data[u2, :q2, :]], dim=0)
                if q1 + q2 > crosscoder.q_max:
                    score_cat = torch.cat([
                        C_cur[:, :, u1, :q1].norm(dim=(0, 1)),
                        C_cur[:, :, u2, :q2].norm(dim=(0, 1)),
                    ], dim=0)
                    keep_idx = torch.topk(score_cat, k=crosscoder.q_max, sorted=False).indices
                    E_cat, D_cat, b_cat = E_cat[:, keep_idx], D_cat[:, keep_idx], b_cat[keep_idx]
                    M0_cat, Wg_cat = M0_cat[keep_idx], Wg_cat[keep_idx]
                    q_new = crosscoder.q_max
                else:
                    q_new = q1 + q2
                crosscoder.q_active[u1] = q_new
                crosscoder.E_raw.data[u1, :, :q_new].copy_(E_cat)
                crosscoder.D_raw.data[u1, :, :q_new].copy_(D_cat)
                crosscoder.b_raw.data[u1, :q_new].copy_(b_cat)
                crosscoder.M0.data[u1, :q_new, :].copy_(M0_cat)
                crosscoder.W_g.data[u1, :q_new, :].copy_(Wg_cat)
                router.active_region_mask[u2] = False
                crosscoder.q_active[u2] = 0

                J_cand, fvu_cand, as_cand, C_cand, E_cand = _recompute_J()
                if J_cand < J_cur - 1e-4:
                    J_cur, fvu_cur, as_cur, C_cur, E_cur = J_cand, fvu_cand, as_cand, C_cand, E_cand
                    modified_u.extend([u1, u2])
                    ops_log.append(f"Merge({u2}->{u1},q={q_new})")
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
