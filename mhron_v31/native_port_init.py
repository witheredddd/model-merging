import math
import os
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _qr_svd_sign_fixed(
    U_tilde: torch.Tensor,
    V_tilde: torch.Tensor,
    k_out: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact thin SVD of U_tilde @ V_tilde.T via reduced QR + small core SVD in float64,
    with deterministic sign convention so singular vectors never flip across runs.
    """
    Qu, Ru = torch.linalg.qr(U_tilde.double(), mode="reduced")
    Qv, Rv = torch.linalg.qr(V_tilde.double(), mode="reduced")
    core = Ru @ Rv.t()
    Ub, S, Vbt = torch.linalg.svd(core, full_matrices=False)
    k = min(int(k_out), int(S.shape[0]))
    Phi_R = Qu @ Ub[:, :k]
    Phi_W = Qv @ Vbt[:k, :].t()

    # Deterministic sign convention: largest-magnitude component of Phi_R[:, a] is positive
    idx_max = torch.argmax(Phi_R.abs(), dim=0)
    signs = torch.where(Phi_R[idx_max, torch.arange(k)] >= 0.0, 1.0, -1.0)
    Phi_R = Phi_R * signs.unsqueeze(0)
    Phi_W = Phi_W * signs.unsqueeze(0)

    sqrt_s = torch.sqrt(S[:k].clamp_min(0.0)).unsqueeze(0)
    Z_R = (Phi_R * sqrt_s).float()
    Z_W = (Phi_W * sqrt_s).float()
    return Z_R, Z_W, Phi_R.float(), Phi_W.float(), S[:k].float()


def build_or_load_native_port_features(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
    k_circuit: int = 64,
    cache_path: Optional[str] = "/root/autodl-tmp/mhron_v31/cache/native_port_feats_seed42.pt",
) -> Dict[str, torch.Tensor]:
    """
    Build common task-free native R/W + circuit representations (960 dims) from frozen CLIP + NativeCircuitCalibrator:
      - Block 1 (768d): native residual Read/Write directions (W1*ln2_gamma, W2*ls2_gamma) + Head I/O descriptors
      - Block 2 (64d): calibrated Residual coupled modes (rank_res=16, 28 causal pairs)
      - Block 3 (64d): calibrated OV content coupled modes (rank_ov=8, 84 heads) + ov_in/ov_out head projections
      - Block 4 (64d): calibrated QK routing coupled modes (rank_qk=8, 84 heads) + qk_in/qk_out head projections
    Each modality is equal-energy standardized (25% variance per block across all 2*N R/W ports),
    and the top-256 right singular basis of [e_R; e_W] is stored deterministically.
    """
    if cache_path and os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "e_R" in payload and "V_E" in payload:
            return payload

    L = len(block_indices)
    M = 3072
    N = L * M
    H = int(calib.H)
    r_res = int(calib.rank_res)
    r_ov = min(8, int(calib.rank_ov))
    r_qk = min(8, int(calib.rank_qk))

    # Block 1: Native 768-D Read/Write directions + Head I/O descriptors
    r_list, w_list = [], []
    with torch.no_grad():
        for blk_idx in block_indices:
            blk = clip_visual.transformer.resblocks[blk_idx]
            w1 = blk.mlp.c_fc.weight.detach().float().cpu()
            w2 = blk.mlp.c_proj.weight.detach().float().cpu()
            g_ln2 = blk.ln_2.weight.detach().float().cpu() if blk.ln_2.weight is not None else torch.ones(768)
            g_ls2 = blk.ls_2.gamma.detach().float().cpu() if hasattr(blk.ls_2, "gamma") else torch.ones(768)
            r_list.append(F.normalize(w1 * g_ln2.unsqueeze(0), p=2, dim=-1, eps=1e-12))
            w_list.append(F.normalize((w2 * g_ls2.unsqueeze(1)).t(), p=2, dim=-1, eps=1e-12))
    Z_R_rw = torch.cat(r_list, dim=0)
    Z_W_rw = torch.cat(w_list, dim=0)

    Z_head_rw = torch.stack(
        [
            calib.head_ov_in_desc.detach().float().cpu(),
            calib.head_ov_out_desc.detach().float().cpu(),
            calib.head_qk_in_desc.detach().float().cpu(),
            calib.head_qk_out_desc.detach().float().cpu(),
        ],
        dim=0,
    )
    Z_head_rw[:, 0] = 0.0
    Z_head_rw[:, 1:] = F.normalize(Z_head_rw[:, 1:], p=2, dim=-1, eps=1e-12)

    # Block 2: Calibrated Residual coupled modes
    n_res_pairs = L * (L - 1) // 2
    U_res_tilde = torch.zeros((N, n_res_pairs * r_res), dtype=torch.float32)
    V_res_tilde = torch.zeros((N, n_res_pairs * r_res), dtype=torch.float32)
    U_res_cpu = calib.U_res.detach().float().cpu()
    V_res_cpu = calib.V_res.detach().float().cpu()
    col = 0
    for l_dst in range(1, L):
        for k_src in range(l_dst):
            U_res_tilde[l_dst * M : (l_dst + 1) * M, col : col + r_res] = U_res_cpu[l_dst, k_src, :, :r_res]
            V_res_tilde[k_src * M : (k_src + 1) * M, col : col + r_res] = V_res_cpu[l_dst, k_src, :, :r_res]
            col += r_res
    Z_R_res, Z_W_res, _, _, _ = _qr_svd_sign_fixed(U_res_tilde, V_res_tilde, k_out=k_circuit)
    Z_head_res = torch.zeros((4, L, H, k_circuit), dtype=torch.float32)

    # Block 3: Calibrated OV content coupled modes
    n_attn = (L - 1) * H
    U_ov_tilde = torch.zeros((N, n_attn * r_ov), dtype=torch.float32)
    V_ov_tilde = torch.zeros((N, n_attn * r_ov), dtype=torch.float32)
    U_ov_cpu = calib.U_ov[:, :, :, :r_ov].detach().float().cpu()
    V_ov_cpu = calib.V_ov[:, :, :, :r_ov].detach().float().cpu()
    col = 0
    for m_blk in range(1, L):
        for h_idx in range(H):
            U_ov_tilde[:, col : col + r_ov] = U_ov_cpu[m_blk, h_idx]
            V_ov_tilde[:, col : col + r_ov] = V_ov_cpu[m_blk, h_idx]
            col += r_ov
    Z_R_ov, Z_W_ov, Phi_R_ov, Phi_W_ov, _ = _qr_svd_sign_fixed(U_ov_tilde, V_ov_tilde, k_out=k_circuit)
    Z_head_ov = torch.zeros((4, L, H, k_circuit), dtype=torch.float32)
    for m_blk in range(1, L):
        for h_idx in range(H):
            Z_head_ov[0, m_blk, h_idx] = Phi_W_ov.t() @ V_ov_cpu[m_blk, h_idx, :, 0]
            Z_head_ov[1, m_blk, h_idx] = Phi_R_ov.t() @ U_ov_cpu[m_blk, h_idx, :, 0]

    # Block 4: Calibrated QK routing coupled modes
    U_qk_tilde = torch.zeros((N, n_attn * r_qk), dtype=torch.float32)
    V_qk_tilde = torch.zeros((N, n_attn * r_qk), dtype=torch.float32)
    U_qk_cpu = calib.U_qk[:, :, :, :r_qk].detach().float().cpu()
    V_qk_cpu = calib.V_qk[:, :, :, :r_qk].detach().float().cpu()
    col = 0
    for m_blk in range(1, L):
        for h_idx in range(H):
            U_qk_tilde[:, col : col + r_qk] = U_qk_cpu[m_blk, h_idx]
            V_qk_tilde[:, col : col + r_qk] = V_qk_cpu[m_blk, h_idx]
            col += r_qk
    Z_R_qk, Z_W_qk, Phi_R_qk, Phi_W_qk, _ = _qr_svd_sign_fixed(U_qk_tilde, V_qk_tilde, k_out=k_circuit)
    Z_head_qk = torch.zeros((4, L, H, k_circuit), dtype=torch.float32)
    for m_blk in range(1, L):
        for h_idx in range(H):
            Z_head_qk[2, m_blk, h_idx] = Phi_W_qk.t() @ V_qk_cpu[m_blk, h_idx, :, 0]
            Z_head_qk[3, m_blk, h_idx] = Phi_R_qk.t() @ U_qk_cpu[m_blk, h_idx, :, 0]

    # Equal-energy block standardization (each block contributes 25% total variance)
    eR_blocks, eW_blocks, eH_blocks = [], [], []
    blocks = [
        (Z_R_rw, Z_W_rw, Z_head_rw, True),
        (Z_R_res, Z_W_res, Z_head_res, False),
        (Z_R_ov, Z_W_ov, Z_head_ov, False),
        (Z_R_qk, Z_W_qk, Z_head_qk, False),
    ]
    for zR, zW, zH, center_head in blocks:
        z_all = torch.cat([zR, zW], dim=0).double()
        mu = z_all.mean(dim=0, keepdim=True)
        xc = z_all - mu
        rms = torch.sqrt((xc * xc).sum(dim=-1).mean().clamp_min(1e-24))
        eR_blocks.append((0.5 * (zR.double() - mu) / rms).float())
        eW_blocks.append((0.5 * (zW.double() - mu) / rms).float())

        h_out = torch.zeros_like(zH, dtype=torch.float32)
        if center_head:
            h_act = (0.5 * (zH[:, 1:].double() - mu.view(1, 1, 1, -1)) / rms).float()
        else:
            h_act = (0.5 * zH[:, 1:].double() / rms).float()
        h_out[:, 1:] = h_act
        eH_blocks.append(h_out)

    e_R = torch.cat(eR_blocks, dim=-1)
    e_W = torch.cat(eW_blocks, dim=-1)
    e_head = torch.cat(eH_blocks, dim=-1)

    # Normalize active head rows (m >= 1) to unit RMS norm to match port feature scale E[||e||^2] = 1
    act_h = e_head[:, 1:]
    rms_h = torch.sqrt((act_h * act_h).sum(dim=-1).mean().clamp_min(1e-24))
    e_head[:, 1:] = act_h / rms_h
    # Copy block 1 into unused block 0 so m=0 heads remain finite nonzero if ever passed through projection
    e_head[:, 0] = e_head[:, 1]

    # Global spectral SVD of E = [e_R; e_W] in float64
    E_all = torch.cat([e_R, e_W], dim=0).double()
    _, S_E, Vt_E = torch.linalg.svd(E_all, full_matrices=False)
    V_E = Vt_E.t()  # [960, 960]
    idx_v = torch.argmax(V_E.abs(), dim=0)
    signs_v = torch.where(V_E[idx_v, torch.arange(V_E.shape[1])] >= 0.0, 1.0, -1.0)
    V_E = V_E * signs_v.unsqueeze(0)

    payload = {
        "e_R": e_R.float(),
        "e_W": e_W.float(),
        "e_head": e_head.float(),
        "S_E": S_E.float(),
        "V_E": V_E[:, :256].float(),
        "explained_var_cum": (torch.cumsum(S_E * S_E, dim=0) / (S_E * S_E).sum().clamp_min(1e-24)).float(),
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(payload, cache_path)
    return payload


def _sym_khatri_rao(X: torch.Tensor) -> torch.Tensor:
    """
    Symmetric Khatri-Rao (outer square) feature map in R^{r(r+1)/2}:
      phi_sq(x) = [x_a^2 (a=c), sqrt(2) * x_a * x_c (a < c)]
    so <phi_sq(x), phi_sq(y)> = (<x, y>)^2 >= 0 for both excitatory (+) and inhibitory (-) couplings.
    """
    r = X.shape[-1]
    diag = X * X
    idx_i, idx_j = torch.triu_indices(r, r, offset=1, device=X.device)
    cross = math.sqrt(2.0) * X[..., idx_i] * X[..., idx_j]
    return torch.cat([diag, cross], dim=-1)


def _extract_rw_and_circuit_tilde(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    L = len(block_indices)
    M = 3072
    N = L * M
    H = int(calib.H)
    r_res = int(calib.rank_res)
    r_ov = min(8, int(calib.rank_ov))
    r_qk = min(8, int(calib.rank_qk))

    r_list, w_list = [], []
    with torch.no_grad():
        for blk_idx in block_indices:
            blk = clip_visual.transformer.resblocks[blk_idx]
            w1 = blk.mlp.c_fc.weight.detach().float().cpu()
            w2 = blk.mlp.c_proj.weight.detach().float().cpu()
            g_ln2 = blk.ln_2.weight.detach().float().cpu() if blk.ln_2.weight is not None else torch.ones(768)
            g_ls2 = blk.ls_2.gamma.detach().float().cpu() if hasattr(blk.ls_2, "gamma") else torch.ones(768)
            r_list.append(F.normalize(w1 * g_ln2.unsqueeze(0), p=2, dim=-1, eps=1e-12))
            w_list.append(F.normalize((w2 * g_ls2.unsqueeze(1)).t(), p=2, dim=-1, eps=1e-12))
    Z_R_rw = torch.cat(r_list, dim=0)
    Z_W_rw = torch.cat(w_list, dim=0)

    Z_head_rw = torch.stack(
        [
            calib.head_ov_in_desc.detach().float().cpu(),
            calib.head_ov_out_desc.detach().float().cpu(),
            calib.head_qk_in_desc.detach().float().cpu(),
            calib.head_qk_out_desc.detach().float().cpu(),
        ],
        dim=0,
    )
    Z_head_rw[:, 0] = 0.0
    Z_head_rw[:, 1:] = F.normalize(Z_head_rw[:, 1:], p=2, dim=-1, eps=1e-12)

    n_res_pairs = L * (L - 1) // 2
    U_res_tilde = torch.zeros((N, n_res_pairs * r_res), dtype=torch.float32)
    V_res_tilde = torch.zeros((N, n_res_pairs * r_res), dtype=torch.float32)
    U_res_cpu = calib.U_res.detach().float().cpu()
    V_res_cpu = calib.V_res.detach().float().cpu()
    col = 0
    for l_dst in range(1, L):
        for k_src in range(l_dst):
            U_res_tilde[l_dst * M : (l_dst + 1) * M, col : col + r_res] = U_res_cpu[l_dst, k_src, :, :r_res]
            V_res_tilde[k_src * M : (k_src + 1) * M, col : col + r_res] = V_res_cpu[l_dst, k_src, :, :r_res]
            col += r_res

    n_attn = (L - 1) * H
    U_ov_tilde = torch.zeros((N, n_attn * r_ov), dtype=torch.float32)
    V_ov_tilde = torch.zeros((N, n_attn * r_ov), dtype=torch.float32)
    U_ov_cpu = calib.U_ov[:, :, :, :r_ov].detach().float().cpu()
    V_ov_cpu = calib.V_ov[:, :, :, :r_ov].detach().float().cpu()
    U_qk_tilde = torch.zeros((N, n_attn * r_qk), dtype=torch.float32)
    V_qk_tilde = torch.zeros((N, n_attn * r_qk), dtype=torch.float32)
    U_qk_cpu = calib.U_qk[:, :, :, :r_qk].detach().float().cpu()
    V_qk_cpu = calib.V_qk[:, :, :, :r_qk].detach().float().cpu()
    col_ov, col_qk = 0, 0
    for m_blk in range(1, L):
        for h_idx in range(H):
            U_ov_tilde[:, col_ov : col_ov + r_ov] = U_ov_cpu[m_blk, h_idx]
            V_ov_tilde[:, col_ov : col_ov + r_ov] = V_ov_cpu[m_blk, h_idx]
            col_ov += r_ov
            U_qk_tilde[:, col_qk : col_qk + r_qk] = U_qk_cpu[m_blk, h_idx]
            V_qk_tilde[:, col_qk : col_qk + r_qk] = V_qk_cpu[m_blk, h_idx]
            col_qk += r_qk

    return Z_R_rw, Z_W_rw, Z_head_rw, U_res_tilde, V_res_tilde, U_ov_tilde, V_ov_tilde, U_qk_tilde, V_qk_tilde, (U_ov_cpu, V_ov_cpu, U_qk_cpu, V_qk_cpu)


def _compute_role_centered_kr_blocks(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...],
    r_top: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute role-centered equal-energy 544-D symmetric Khatri-Rao coupling features (Psi_R, Psi_W, Psi_H)."""
    L = len(block_indices)
    M = 3072
    H = int(calib.H)
    d_blk = r_top * (r_top + 1) // 2

    (
        Z_R_rw, Z_W_rw, Z_head_rw,
        U_res_tilde, V_res_tilde,
        U_ov_tilde, V_ov_tilde,
        U_qk_tilde, V_qk_tilde,
        (U_ov_cpu, V_ov_cpu, U_qk_cpu, V_qk_cpu),
    ) = _extract_rw_and_circuit_tilde(clip_visual, calib, block_indices)

    xR_rw, xW_rw, Phi_R_rw, Phi_W_rw, S_rw = _qr_svd_sign_fixed(Z_R_rw, Z_W_rw, k_out=r_top)
    psiR_rw = _sym_khatri_rao(xR_rw)
    psiW_rw = _sym_khatri_rao(xW_rw)
    B_in_rw = (Z_W_rw.double().t() @ Phi_W_rw.double()) / torch.sqrt(S_rw.double().clamp_min(1e-12)).unsqueeze(0)
    B_out_rw = (Z_R_rw.double().t() @ Phi_R_rw.double()) / torch.sqrt(S_rw.double().clamp_min(1e-12)).unsqueeze(0)
    psiH_rw = torch.zeros((4, L, H, d_blk), dtype=torch.float32)
    for role_id in (0, 2):
        xin = (Z_head_rw[role_id, 1:].double() @ B_in_rw).float()
        psiH_rw[role_id, 1:] = _sym_khatri_rao(xin)
    for role_id in (1, 3):
        xout = (Z_head_rw[role_id, 1:].double() @ B_out_rw).float()
        psiH_rw[role_id, 1:] = _sym_khatri_rao(xout)

    xR_res, xW_res, _, _, _ = _qr_svd_sign_fixed(U_res_tilde, V_res_tilde, k_out=r_top)
    psiR_res = _sym_khatri_rao(xR_res)
    psiW_res = _sym_khatri_rao(xW_res)
    psiH_res = torch.zeros((4, L, H, d_blk), dtype=torch.float32)

    xR_ov, xW_ov, Phi_R_ov, Phi_W_ov, _ = _qr_svd_sign_fixed(U_ov_tilde, V_ov_tilde, k_out=r_top)
    psiR_ov = _sym_khatri_rao(xR_ov)
    psiW_ov = _sym_khatri_rao(xW_ov)
    psiH_ov = torch.zeros((4, L, H, d_blk), dtype=torch.float32)
    for m_blk in range(1, L):
        for h_idx in range(H):
            psiH_ov[0, m_blk, h_idx] = _sym_khatri_rao(Phi_W_ov.t() @ V_ov_cpu[m_blk, h_idx, :, 0])
            psiH_ov[1, m_blk, h_idx] = _sym_khatri_rao(Phi_R_ov.t() @ U_ov_cpu[m_blk, h_idx, :, 0])

    xR_qk, xW_qk, Phi_R_qk, Phi_W_qk, _ = _qr_svd_sign_fixed(U_qk_tilde, V_qk_tilde, k_out=r_top)
    psiR_qk = _sym_khatri_rao(xR_qk)
    psiW_qk = _sym_khatri_rao(xW_qk)
    psiH_qk = torch.zeros((4, L, H, d_blk), dtype=torch.float32)
    for m_blk in range(1, L):
        for h_idx in range(H):
            psiH_qk[2, m_blk, h_idx] = _sym_khatri_rao(Phi_W_qk.t() @ V_qk_cpu[m_blk, h_idx, :, 0])
            psiH_qk[3, m_blk, h_idx] = _sym_khatri_rao(Phi_R_qk.t() @ U_qk_cpu[m_blk, h_idx, :, 0])

    bR_list, bW_list, bH_list = [], [], []
    blk_specs = [
        (psiR_rw, psiW_rw, psiH_rw, (0, 1, 2, 3)),
        (psiR_res, psiW_res, psiH_res, ()),
        (psiR_ov, psiW_ov, psiH_ov, (0, 1)),
        (psiR_qk, psiW_qk, psiH_qk, (2, 3)),
    ]
    for pR_b, pW_b, pH_b, active_roles in blk_specs:
        muR = pR_b.double().mean(dim=0, keepdim=True)
        muW = pW_b.double().mean(dim=0, keepdim=True)
        dR = pR_b.double() - muR
        dW = pW_b.double() - muW
        rms = torch.sqrt(0.5 * ((dR * dR).sum(dim=-1).mean() + (dW * dW).sum(dim=-1).mean())).clamp_min(1e-24)
        bR_list.append((0.5 * dR / rms).float())
        bW_list.append((0.5 * dW / rms).float())

        h_out = torch.zeros_like(pH_b, dtype=torch.float32)
        for rid in active_roles:
            mu_use = muW if rid in (0, 2) else muR
            h_out[rid, 1:] = (0.5 * (pH_b[rid, 1:].double() - mu_use.view(1, 1, -1)) / rms).float()
        bH_list.append(h_out)

    return torch.cat(bR_list, dim=-1), torch.cat(bW_list, dim=-1), torch.cat(bH_list, dim=-1)


def _extract_raw_and_per_layer_centered_kr_blocks(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...],
    r_top: int,
    row_l2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute uncentered equal-energy 544-D symmetric Khatri-Rao blocks (Psi_R_raw, Psi_W_raw)
    AND per-(layer, role) centered blocks (Psi_R_c, Psi_W_c, Psi_H_c) without cross-layer offset leakage.
    When row_l2=True, normalize each active neuron/head KR vector to unit L2 norm before per-layer centering
    so heavy-tailed singular factors do not collapse weak neurons into -mu_l.
    """
    L = len(block_indices)
    M = 3072
    H = int(calib.H)
    d_blk = r_top * (r_top + 1) // 2

    (
        Z_R_rw, Z_W_rw, Z_head_rw,
        U_res_tilde, V_res_tilde,
        U_ov_tilde, V_ov_tilde,
        U_qk_tilde, V_qk_tilde,
        (U_ov_cpu, V_ov_cpu, U_qk_cpu, V_qk_cpu),
    ) = _extract_rw_and_circuit_tilde(clip_visual, calib, block_indices)

    xR_rw, xW_rw, Phi_R_rw, Phi_W_rw, S_rw = _qr_svd_sign_fixed(Z_R_rw, Z_W_rw, k_out=r_top)
    psiR_rw = _sym_khatri_rao(xR_rw)
    psiW_rw = _sym_khatri_rao(xW_rw)
    B_in_rw = (Z_W_rw.double().t() @ Phi_W_rw.double()) / torch.sqrt(S_rw.double().clamp_min(1e-12)).unsqueeze(0)
    B_out_rw = (Z_R_rw.double().t() @ Phi_R_rw.double()) / torch.sqrt(S_rw.double().clamp_min(1e-12)).unsqueeze(0)
    psiH_rw = torch.zeros((4, L, H, d_blk), dtype=torch.float32)
    for role_id in (0, 2):
        xin = (Z_head_rw[role_id, 1:].double() @ B_in_rw).float()
        psiH_rw[role_id, 1:] = _sym_khatri_rao(xin)
    for role_id in (1, 3):
        xout = (Z_head_rw[role_id, 1:].double() @ B_out_rw).float()
        psiH_rw[role_id, 1:] = _sym_khatri_rao(xout)

    xR_res, xW_res, _, _, _ = _qr_svd_sign_fixed(U_res_tilde, V_res_tilde, k_out=r_top)
    psiR_res = _sym_khatri_rao(xR_res)
    psiW_res = _sym_khatri_rao(xW_res)
    psiH_res = torch.zeros((4, L, H, d_blk), dtype=torch.float32)

    xR_ov, xW_ov, Phi_R_ov, Phi_W_ov, _ = _qr_svd_sign_fixed(U_ov_tilde, V_ov_tilde, k_out=r_top)
    psiR_ov = _sym_khatri_rao(xR_ov)
    psiW_ov = _sym_khatri_rao(xW_ov)
    psiH_ov = torch.zeros((4, L, H, d_blk), dtype=torch.float32)
    for m_blk in range(1, L):
        for h_idx in range(H):
            psiH_ov[0, m_blk, h_idx] = _sym_khatri_rao(Phi_W_ov.t() @ V_ov_cpu[m_blk, h_idx, :, 0])
            psiH_ov[1, m_blk, h_idx] = _sym_khatri_rao(Phi_R_ov.t() @ U_ov_cpu[m_blk, h_idx, :, 0])

    xR_qk, xW_qk, Phi_R_qk, Phi_W_qk, _ = _qr_svd_sign_fixed(U_qk_tilde, V_qk_tilde, k_out=r_top)
    psiR_qk = _sym_khatri_rao(xR_qk)
    psiW_qk = _sym_khatri_rao(xW_qk)
    psiH_qk = torch.zeros((4, L, H, d_blk), dtype=torch.float32)
    for m_blk in range(1, L):
        for h_idx in range(H):
            psiH_qk[2, m_blk, h_idx] = _sym_khatri_rao(Phi_W_qk.t() @ V_qk_cpu[m_blk, h_idx, :, 0])
            psiH_qk[3, m_blk, h_idx] = _sym_khatri_rao(Phi_R_qk.t() @ U_qk_cpu[m_blk, h_idx, :, 0])

    def _unit_nonzero(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nrm = torch.linalg.norm(t, dim=-1, keepdim=True)
        act = nrm.squeeze(-1) > 1e-12
        return torch.where(nrm > 1e-12, t / nrm.clamp_min(1e-12), torch.zeros_like(t)), act

    rawR_list, rawW_list, cR_list, cW_list, cH_list = [], [], [], [], []
    blk_specs = [
        (psiR_rw, psiW_rw, psiH_rw, (0, 1, 2, 3)),
        (psiR_res, psiW_res, psiH_res, ()),
        (psiR_ov, psiW_ov, psiH_ov, (0, 1)),
        (psiR_qk, psiW_qk, psiH_qk, (2, 3)),
    ]
    for pR_b, pW_b, pH_b, active_roles in blk_specs:
        r_v = pR_b.double().view(L, M, d_blk)
        w_v = pW_b.double().view(L, M, d_blk)
        if row_l2:
            r_u, act_r = _unit_nonzero(r_v)
            w_u, act_w = _unit_nonzero(w_v)
            mu_R_l = r_u.mean(dim=1, keepdim=True)
            mu_W_l = w_u.mean(dim=1, keepdim=True)
            r_c = r_u - mu_R_l
            w_c = w_u - mu_W_l
            r_c2 = (r_c * r_c).sum(dim=-1)
            w_c2 = (w_c * w_c).sum(dim=-1)
            r_mean2 = r_c2[act_r].mean() if act_r.any() else r_c2.mean()
            w_mean2 = w_c2[act_w].mean() if act_w.any() else w_c2.mean()
            rms_c = torch.sqrt(0.5 * (r_mean2 + w_mean2)).clamp_min(1e-24)
            sc_c = 0.5 / rms_c
            rawR_list.append((0.5 * r_u).float())
            rawW_list.append((0.5 * w_u).float())
            cR_list.append((r_c * sc_c).float())
            cW_list.append((w_c * sc_c).float())

            h_out = torch.zeros_like(pH_b, dtype=torch.float32)
            for rid in active_roles:
                mu_use = mu_W_l if rid in (0, 2) else mu_R_l
                h_u, act_h = _unit_nonzero(pH_b[rid, 1:].double())
                h_centered = torch.where(act_h.unsqueeze(-1), (h_u - mu_use[1:]) * sc_c, torch.zeros_like(h_u))
                h_out[rid, 1:] = h_centered.float()
            cH_list.append(h_out)
        else:
            rms_raw = torch.sqrt(0.5 * ((r_v * r_v).sum(dim=-1).mean() + (w_v * w_v).sum(dim=-1).mean())).clamp_min(1e-24)
            sc = 0.5 / rms_raw
            r_sc = r_v * sc
            w_sc = w_v * sc
            mu_R_l = r_sc.mean(dim=1, keepdim=True)  # [L, 1, d_blk]
            mu_W_l = w_sc.mean(dim=1, keepdim=True)  # [L, 1, d_blk]

            rawR_list.append(r_sc.float())
            rawW_list.append(w_sc.float())
            cR_list.append((r_sc - mu_R_l).float())
            cW_list.append((w_sc - mu_W_l).float())

            h_out = torch.zeros_like(pH_b, dtype=torch.float32)
            for rid in active_roles:
                mu_use = mu_W_l if rid in (0, 2) else mu_R_l  # [L, 1, d_blk]
                h_sc = pH_b[rid, 1:].double() * sc
                h_out[rid, 1:] = (h_sc - mu_use[1:]).float()
            cH_list.append(h_out)

    return (
        torch.cat(rawR_list, dim=-1),
        torch.cat(rawW_list, dim=-1),
        torch.cat(cR_list, dim=-1),
        torch.cat(cW_list, dim=-1),
        torch.cat(cH_list, dim=-1),
    )


def _build_or_load_native_kr_impl(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...],
    r_top: int,
    row_l2: bool,
    cache_path: Optional[str],
) -> Dict[str, torch.Tensor]:
    """Shared causal Rayleigh eigenspace builder for native_kr and native_kr_l2."""
    if cache_path and os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "e_R" in payload and "V_E" in payload:
            return payload

    Psi_R_raw, Psi_W_raw, Psi_R_c, Psi_W_c, Psi_H_c = _extract_raw_and_per_layer_centered_kr_blocks(
        clip_visual, calib, block_indices, r_top, row_l2=row_l2
    )
    L, M, D_kr = Psi_R_raw.shape
    N = L * M

    S_causal = torch.zeros((D_kr, D_kr), dtype=torch.float64)
    for l_dst in range(1, L):
        Al = Psi_R_c[l_dst].double()
        Al0 = Psi_R_raw[l_dst].double()
        C_dst = Al.t() @ Al0
        for k_src in range(l_dst):
            Bk = Psi_W_c[k_src].double()
            Bk0 = Psi_W_raw[k_src].double()
            C_src = Bk0.t() @ Bk
            M_lk = (C_dst @ C_src) / float(M * M)
            nrm = torch.linalg.norm(M_lk).clamp_min(1e-12)
            S_causal.add_(0.5 * (M_lk + M_lk.t()) / nrm)

    evals, evecs = torch.linalg.eigh(S_causal)
    evals = evals.flip(0)
    evecs = evecs.flip(1)
    idx_v = torch.argmax(evecs.abs(), dim=0)
    signs_v = torch.where(evecs[idx_v, torch.arange(D_kr)] >= 0.0, 1.0, -1.0)
    evecs = evecs * signs_v.unsqueeze(0)

    pos_mask = evals > 1e-10
    n_pos = int(pos_mask.sum().item())
    assert n_pos >= 32, f"Expected >= 32 positive eigenvalues in S_causal, got {n_pos}"
    k_keep = min(160, n_pos)

    e_R_flat = Psi_R_c.view(N, D_kr)
    e_W_flat = Psi_W_c.view(N, D_kr)
    E_cat = torch.cat([e_R_flat, e_W_flat], dim=0).double()
    V_top = evecs[:, :k_keep]
    proj_rms = torch.sqrt(((E_cat @ V_top) ** 2).mean(dim=0)).clamp_min(1e-6)

    e_head = Psi_H_c.clone()
    act_h = e_head[:, 1:]
    rms_h = torch.sqrt((act_h * act_h).sum(dim=-1).mean().clamp_min(1e-24))
    e_head[:, 1:] = act_h / rms_h
    e_head[:, 0] = e_head[:, 1]

    pos_evals = evals[:k_keep].clamp_min(0.0)
    payload = {
        "e_R": e_R_flat.float(),
        "e_W": e_W_flat.float(),
        "e_head": e_head.float(),
        "S_E": proj_rms.float(),
        "V_E": V_top.float(),
        "explained_var_cum": (torch.cumsum(pos_evals, dim=0) / pos_evals.sum().clamp_min(1e-24)).float(),
        "n_pos_evals": n_pos,
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(payload, cache_path)
    return payload


def build_or_load_native_kr_features(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
    r_top: int = 16,
    cache_path: Optional[str] = "/root/autodl-tmp/mhron_v31/cache/native_kr_v2_feats_seed42.pt",
) -> Dict[str, torch.Tensor]:
    """
    Shared causal Rayleigh eigenspace over per-(layer, role) centered 544-D symmetric Khatri-Rao features:
      - Uncentered raw KR blocks preserve exact positive sum_b omega_b (Gamma_ij)^2
      - Per-(layer, role) centering avoids artificial negative offsets on inactive causal blocks
      - Closed-form causal Rayleigh matrix S_causal = sum_{k<l} sym(A_l^T A_l0 B_k0^T B_k) / ||M_lk||_F
    """
    return _build_or_load_native_kr_impl(clip_visual, calib, block_indices, r_top, row_l2=False, cache_path=cache_path)


def build_or_load_native_kr_l2_features(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
    r_top: int = 16,
    cache_path: Optional[str] = "/root/autodl-tmp/mhron_v31/cache/native_kr_l2_feats_seed42.pt",
) -> Dict[str, torch.Tensor]:
    """Row-L2-normalized symmetric Khatri-Rao causal Rayleigh eigenspace (eliminates norm-skew centering bias)."""
    return _build_or_load_native_kr_impl(clip_visual, calib, block_indices, r_top, row_l2=True, cache_path=cache_path)


def build_or_load_native_co_features(
    clip_visual: nn.Module,
    calib,
    block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
    r_top: int = 16,
    cache_path: Optional[str] = "/root/autodl-tmp/mhron_v31/cache/native_co_feats_seed42.pt",
) -> Dict[str, torch.Tensor]:
    """
    Role-centered non-negative coupling-energy common representation via C_RW = Psi_R^T Psi_W / N.
    """
    if cache_path and os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "e_R" in payload and "V_E" in payload:
            return payload

    Psi_R, Psi_W, Psi_H = _compute_role_centered_kr_blocks(clip_visual, calib, block_indices, r_top)
    L = len(block_indices)
    H = int(calib.H)
    N = Psi_R.shape[0]

    C_RW = (Psi_R.double().t() @ Psi_W.double()) / float(N)
    P_R, Lambda, P_Wt = torch.linalg.svd(C_RW, full_matrices=False)
    P_W = P_Wt.t()
    n_tot = P_R.shape[1]
    idx_m = torch.argmax(P_R.abs(), dim=0)
    sgn = torch.where(P_R[idx_m, torch.arange(n_tot)] >= 0.0, 1.0, -1.0)
    P_R = P_R * sgn.unsqueeze(0)
    P_W = P_W * sgn.unsqueeze(0)

    k_keep = min(256, n_tot)
    e_R = (Psi_R.double() @ P_R[:, :k_keep]).float()
    e_W = (Psi_W.double() @ P_W[:, :k_keep]).float()
    e_head = torch.zeros((4, L, H, k_keep), dtype=torch.float32)
    e_head[[0, 2], 1:] = (Psi_H[[0, 2], 1:].double() @ P_W[:, :k_keep]).float()
    e_head[[1, 3], 1:] = (Psi_H[[1, 3], 1:].double() @ P_R[:, :k_keep]).float()

    act_h = e_head[:, 1:]
    rms_h = torch.sqrt((act_h * act_h).sum(dim=-1).mean().clamp_min(1e-24))
    e_head[:, 1:] = act_h / rms_h
    e_head[:, 0] = e_head[:, 1]

    col_rms = torch.sqrt(0.5 * ((e_R.double() ** 2).mean(dim=0) + (e_W.double() ** 2).mean(dim=0))).clamp_min(1e-6)
    payload = {
        "e_R": e_R.float(),
        "e_W": e_W.float(),
        "e_head": e_head.float(),
        "S_E": col_rms.float(),
        "V_E": torch.eye(k_keep, dtype=torch.float32),
        "explained_var_cum": (torch.cumsum(Lambda[:k_keep], dim=0) / Lambda.sum().clamp_min(1e-24)).float(),
    }
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(payload, cache_path)
    return payload


def make_native_projection_weights(
    e_R: torch.Tensor,
    e_W: torch.Tensor,
    S_E: torch.Tensor,
    V_E: torch.Tensor,
    d_g: int,
    M_ch: int = 4,
    mode: str = "native_pca",
    alpha_ch: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build shared spectral linear projection weights W_port [M_ch*d_g, D_feat] and W_head [d_g, D_feat].
    - mode ending in "_pca": variance-preserving orthogonal projection V_E[:, :5*d_g].T
    - mode ending in "_bal": variance-balanced eigenmap V_E[:, :5*d_g].T / S_E[:5*d_g]
    Each channel combines shared base subspace (sqrt(1-alpha^2)) + channel-specific detail (alpha).
    """
    assert mode in (
        "native_pca", "native_bal",
        "native_co_pca", "native_co_bal",
        "native_kr_pca", "native_kr_bal",
        "native_kr_l2_pca", "native_kr_l2_bal",
    )
    n_modes = (M_ch + 1) * d_g
    assert n_modes <= V_E.shape[1], f"Need {n_modes} modes, cached V_E only has {V_E.shape[1]}"

    E = torch.cat([e_R, e_W], dim=0).double()
    V_sub = V_E[:, :n_modes].double()
    if mode.endswith("_pca"):
        W_raw = V_sub.t()  # [n_modes, D_feat]
    else:
        W_raw = (V_sub / S_E[:n_modes].double().clamp_min(1e-6).unsqueeze(0)).t()

    def _rms_unit(W_blk: torch.Tensor) -> torch.Tensor:
        proj = E @ W_blk.t()
        rms = torch.sqrt((proj * proj).sum(dim=-1).mean().clamp_min(1e-24))
        return W_blk / rms

    W_base = _rms_unit(W_raw[:d_g])
    w_ports = []
    c_main = math.sqrt(max(0.0, 1.0 - alpha_ch * alpha_ch))
    for m in range(M_ch):
        W_det_m = _rms_unit(W_raw[(m + 1) * d_g : (m + 2) * d_g])
        w_ports.append((c_main * W_base + alpha_ch * W_det_m).float())
    W_port = torch.cat(w_ports, dim=0)  # [M_ch * d_g, 960]
    W_head = W_base.float()  # [d_g, 960]
    return W_port, W_head
