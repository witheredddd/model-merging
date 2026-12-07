import math
import os
import time
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _precompute_ln_stats(x: torch.Tensor, ln_mod: nn.LayerNorm) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact LayerNorm inv_std, normalized n_hat, and weight on GPU once per block."""
    mu = x.mean(dim=-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(var + float(ln_mod.eps))
    n_hat = xc * inv_std
    g = ln_mod.weight.detach().float()
    return inv_std, n_hat, g


def _ln_jvp_cached(inv_std: torch.Tensor, n_hat: torch.Tensor, g: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    dx_c = dx - dx.mean(dim=-1, keepdim=True)
    proj = (dx * n_hat.unsqueeze(0)).mean(dim=-1, keepdim=True)
    return g * (inv_std.unsqueeze(0) * (dx_c - n_hat.unsqueeze(0) * proj))


def _ln_vjp_cached(inv_std: torch.Tensor, n_hat: torch.Tensor, g: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    z = g * dy
    z_c = z - z.mean(dim=-1, keepdim=True)
    proj = (z * n_hat.unsqueeze(0)).mean(dim=-1, keepdim=True)
    return inv_std.unsqueeze(0) * (z_c - n_hat.unsqueeze(0) * proj)


def _ln_jvp(x: torch.Tensor, ln_mod: nn.LayerNorm, dx: torch.Tensor) -> torch.Tensor:
    inv_std, n_hat, g = _precompute_ln_stats(x, ln_mod)
    return _ln_jvp_cached(inv_std, n_hat, g, dx)


def _gelu_act_and_deriv(gelu_mod: nn.Module, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute MLP activation and exact elementwise derivative sigma'(u) for any GELU variant."""
    with torch.enable_grad():
        u_req = u.detach().requires_grad_(True)
        y = gelu_mod(u_req)
        d = torch.autograd.grad(y.sum(), u_req)[0]
    return y.detach(), d.detach()


class NativeCircuitCalibrator(nn.Module):
    """
    Calibrates frozen CLIP ViT-B/16 B5-B12 signed, token-preserving, causal native couplings
    strictly on training-split calibration images (no val/test leakage):
      - Residual (k < l, 28 pairs): R_{l,i}[W_{k,j}] via LN2 Jacobian & post-activation GELU'
      - OV (k < m <= l, 84 heads): A_{m,h} (dV W_O^T) with native biases & LN1/LN2 Jacobians
      - QK (k < m <= l, 84 heads): Dsoftmax(E)[(dQ K^T + Q dK^T)/sqrt(d_h)] V W_O^T
    Compresses via 2-pass Halko signed RSVD (keeping signs & directions) and records
    independent random-probe relative errors and residual-space Head I/O descriptors.
    """

    def __init__(
        self,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        rank_res: int = 16,
        rank_ov: int = 16,
        rank_qk: int = 16,
    ):
        super().__init__()
        self.block_indices = tuple(block_indices)
        self.L = len(self.block_indices)
        self.M = 3072
        self.D = 768
        self.H = 12
        self.d_h = 64
        self.rank_res = int(rank_res)
        self.rank_ov = int(rank_ov)
        self.rank_qk = int(rank_qk)

        # Residual: [L, L, M, rank_res] (nonzero only for l > k)
        self.register_buffer("U_res", torch.zeros(self.L, self.L, self.M, self.rank_res))
        self.register_buffer("V_res", torch.zeros(self.L, self.L, self.M, self.rank_res))

        # Attention OV & QK: keyed as buffers for m = 1..L-1 (7 active blocks)
        # U_ov[m_off, h] padded to [L*M, rank_ov] (zero for l < m), V_ov padded to [L*M, rank_ov] (zero for k >= m)
        self.register_buffer("U_ov", torch.zeros(self.L, self.H, self.L * self.M, self.rank_ov))
        self.register_buffer("V_ov", torch.zeros(self.L, self.H, self.L * self.M, self.rank_ov))
        self.register_buffer("U_qk", torch.zeros(self.L, self.H, self.L * self.M, self.rank_qk))
        self.register_buffer("V_qk", torch.zeros(self.L, self.H, self.L * self.M, self.rank_qk))

        # Frozen residual-space Head I/O descriptors [L, H, 768] from native sensitivity (no free head coords)
        self.register_buffer("head_ov_in_desc", torch.zeros(self.L, self.H, self.D))
        self.register_buffer("head_ov_out_desc", torch.zeros(self.L, self.H, self.D))
        self.register_buffer("head_qk_in_desc", torch.zeros(self.L, self.H, self.D))
        self.register_buffer("head_qk_out_desc", torch.zeros(self.L, self.H, self.D))

        self.calib_meta: Dict[str, object] = {}

    @torch.no_grad()
    def calibrate(
        self,
        clip_visual: nn.Module,
        calib_images: torch.Tensor,
        calib_meta: Dict[str, object],
        cache_path: Optional[str] = None,
        oversample: int = 4,
        img_chunk: int = 32,
        seed: int = 2026,
    ) -> Dict[str, object]:
        t_start = time.perf_counter()
        dev = next(clip_visual.parameters()).device
        clip_visual.eval()

        n_img = calib_images.shape[0]
        # 1. Capture exact block inputs and intermediate states directly on GPU (~3.5 GB VRAM)
        x_in_all: List[torch.Tensor] = []
        ln1_stats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        ln2_stats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        a_mlp_all: List[torch.Tensor] = []
        d_act_all: List[torch.Tensor] = []
        W1_list: List[torch.Tensor] = []
        W2_list: List[torch.Tensor] = []
        ls1_scales: List[Optional[torch.Tensor]] = []
        ls2_scales: List[Optional[torch.Tensor]] = []
        Wq_list, Wk_list, Wv_list, Wo_list = [], [], [], []
        qb_list, kb_list, vb_list = [], [], []

        # Stem + B1..B4
        x_chunks = []
        for s in range(0, n_img, img_chunk):
            im = calib_images[s : s + img_chunk].to(dev).float()
            x = clip_visual.conv1(im)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = clip_visual.class_embedding.float() + torch.zeros(x.shape[0], 1, self.D, device=dev)
            x = torch.cat([cls, x], dim=1) + clip_visual.positional_embedding.float()
            x = clip_visual.ln_pre(clip_visual.patch_dropout(x)).permute(1, 0, 2)  # [T, B, D]
            for b_idx in range(min(self.block_indices)):
                x = clip_visual.transformer.resblocks[b_idx](x)
            x_chunks.append(x.permute(1, 0, 2))  # [B, T, D] on GPU
        x_cur = torch.cat(x_chunks, dim=0)

        for slot, blk_idx in enumerate(self.block_indices):
            blk = clip_visual.transformer.resblocks[blk_idx]
            in_w = blk.attn.in_proj_weight.detach().float()
            out_w = blk.attn.out_proj.weight.detach().float()
            Wq_list.append(in_w[: self.D].view(self.H, self.d_h, self.D))
            Wk_list.append(in_w[self.D : 2 * self.D].view(self.H, self.d_h, self.D))
            Wv_list.append(in_w[2 * self.D :].view(self.H, self.d_h, self.D))
            Wo_list.append(out_w.view(self.D, self.H, self.d_h).permute(1, 0, 2).contiguous())

            ib = blk.attn.in_proj_bias.detach().float() if blk.attn.in_proj_bias is not None else torch.zeros(3 * self.D, device=dev)
            qb_list.append(ib[: self.D].view(self.H, self.d_h))
            kb_list.append(ib[self.D : 2 * self.D].view(self.H, self.d_h))
            vb_list.append(ib[2 * self.D :].view(self.H, self.d_h))

            ls1_scales.append(blk.ls_1.gamma.detach().float() if hasattr(blk.ls_1, "gamma") else None)
            ls2_scales.append(blk.ls_2.gamma.detach().float() if hasattr(blk.ls_2, "gamma") else None)
            W1_list.append(blk.mlp.c_fc.weight.detach().float())
            W2_list.append(blk.mlp.c_proj.weight.detach().float())

            x_post_chunks, a_chunks, d_chunks, x_next_chunks = [], [], [], []
            for s in range(0, n_img, img_chunk):
                xb = x_cur[s : s + img_chunk]
                x_lnd = xb.permute(1, 0, 2)
                attn_out = blk.ls_1(blk.attention(blk.ln_1(x_lnd))).permute(1, 0, 2)
                x_post = xb + attn_out
                x_ln2 = blk.ln_2(x_post)
                u_mlp = F.linear(x_ln2, blk.mlp.c_fc.weight.float(), blk.mlp.c_fc.bias.float())
                a_mlp, d_act = _gelu_act_and_deriv(blk.mlp.gelu, u_mlp)
                y_mlp = F.linear(a_mlp, blk.mlp.c_proj.weight.float(), blk.mlp.c_proj.bias.float())
                x_next = x_post + blk.ls_2(y_mlp)

                x_post_chunks.append(x_post)
                a_chunks.append(a_mlp.to(torch.float16))
                d_chunks.append(d_act.to(torch.float16))
                x_next_chunks.append(x_next)

            x_post_cat = torch.cat(x_post_chunks, dim=0)
            x_in_all.append(x_cur)
            ln1_stats.append(_precompute_ln_stats(x_cur, blk.ln_1))
            ln2_stats.append(_precompute_ln_stats(x_post_cat, blk.ln_2))
            a_mlp_all.append(torch.cat(a_chunks, dim=0))
            d_act_all.append(torch.cat(d_chunks, dim=0))
            x_cur = torch.cat(x_next_chunks, dim=0)

        T_tok = x_in_all[0].shape[1]
        norm_mean = 1.0 / float(n_img * T_tok)
        gen = torch.Generator(device=dev).manual_seed(seed)
        print(f"[Calib] Captured {n_img}x{T_tok} GPU-resident block states in {time.perf_counter()-t_start:.1f}s", flush=True)

        def _src_write_chunk(k: int, V_k: torch.Tensor, s: int, e: int) -> torch.Tensor:
            a_k = a_mlp_all[k][s:e].float()  # [B, T, M] on GPU
            P = V_k.shape[1]
            w2_t = W2_list[k].t()
            if ls2_scales[k] is not None:
                w2_t = w2_t * ls2_scales[k].unsqueeze(0)
            # Batch 4 probes at once to avoid Python loop overhead while keeping VRAM low
            out = torch.empty((P, e - s, T_tok, self.D), dtype=torch.float32, device=dev)
            for p0 in range(0, P, 4):
                p1 = min(p0 + 4, P)
                out[p0:p1] = torch.matmul(a_k.unsqueeze(0) * V_k[:, p0:p1].t().view(p1 - p0, 1, 1, self.M), w2_t)
            return out

        def _src_write_adj_chunk(k: int, dX_adj: torch.Tensor, s: int, e: int) -> torch.Tensor:
            a_k = a_mlp_all[k][s:e].float()
            dx_w = dX_adj if ls2_scales[k] is None else (dX_adj * ls2_scales[k].view(1, 1, 1, self.D))
            g_a = torch.matmul(dx_w, W2_list[k])
            return torch.einsum("pbtm,btm->mp", g_a, a_k)

        def _dst_read_chunk(l: int, dX_in: torch.Tensor, s: int, e: int) -> torch.Tensor:
            inv_s, n_h, g_l = ln2_stats[l]
            d_l = d_act_all[l][s:e].float()
            dx_ln2 = _ln_jvp_cached(inv_s[s:e], n_h[s:e], g_l, dX_in)
            pre = torch.matmul(dx_ln2, W1_list[l].t())
            return torch.einsum("pbtm,btm->mp", pre, d_l)

        def _dst_read_adj_chunk(l: int, Q_l: torch.Tensor, s: int, e: int) -> torch.Tensor:
            inv_s, n_h, g_l = ln2_stats[l]
            d_l = d_act_all[l][s:e].float()
            P = Q_l.shape[1]
            dy_ln2 = torch.empty((P, e - s, T_tok, self.D), dtype=torch.float32, device=dev)
            w1 = W1_list[l]
            for p0 in range(0, P, 4):
                p1 = min(p0 + 4, P)
                dy_ln2[p0:p1] = torch.matmul(d_l.unsqueeze(0) * Q_l[:, p0:p1].t().view(p1 - p0, 1, 1, self.M), w1)
            return _ln_vjp_cached(inv_s[s:e], n_h[s:e], g_l, dy_ln2)

        # 2. Signed RSVD for Residual pairs (k < l)
        P_res = self.rank_res + oversample
        res_probe_errs = []
        for k in range(self.L - 1):
            Omega = torch.randn(self.M, P_res, generator=gen, device=dev)
            # Compute Y_l = Gamma_res(k -> l) @ Omega for all l > k simultaneously
            Y_res: Dict[int, torch.Tensor] = {l: torch.zeros(self.M, P_res, device=dev) for l in range(k + 1, self.L)}
            for s in range(0, n_img, img_chunk):
                e = min(s + img_chunk, n_img)
                dX_k = _src_write_chunk(k, Omega, s, e)
                for l in range(k + 1, self.L):
                    Y_res[l] += _dst_read_chunk(l, dX_k, s, e)
            for l in range(k + 1, self.L):
                Yl = Y_res[l] * norm_mean
                Q_orth, _ = torch.linalg.qr(Yl, mode="reduced")  # [M, P_res]
                B_mat = torch.zeros(self.M, P_res, device=dev)
                for s in range(0, n_img, img_chunk):
                    e = min(s + img_chunk, n_img)
                    dX_adj = _dst_read_adj_chunk(l, Q_orth, s, e)
                    B_mat += _src_write_adj_chunk(k, dX_adj, s, e)
                B_mat = (B_mat * norm_mean).t()  # [P_res, M]
                Ub, S_sv, Vht = torch.linalg.svd(B_mat, full_matrices=False)
                r = self.rank_res
                sqrt_s = torch.sqrt(S_sv[:r].clamp_min(0.0))
                U_f = (Q_orth @ Ub[:, :r]) * sqrt_s.unsqueeze(0)
                V_f = Vht[:r, :].t() * sqrt_s.unsqueeze(0)
                self.U_res[l, k].copy_(U_f.cpu())
                self.V_res[l, k].copy_(V_f.cpu())

            # Independent random probe error check on (l = L-1, k) and (l = k+1, k)
            v_test = torch.randn(self.M, 4, generator=gen, device=dev)
            ref_list = {l: torch.zeros(self.M, 4, device=dev) for l in (k + 1, self.L - 1)}
            for s in range(0, n_img, img_chunk):
                e = min(s + img_chunk, n_img)
                dX_t = _src_write_chunk(k, v_test, s, e)
                for l_chk in set(ref_list.keys()):
                    ref_list[l_chk] += _dst_read_chunk(l_chk, dX_t, s, e)
            for l_chk, y_ref in ref_list.items():
                y_ref = y_ref * norm_mean
                U_f = self.U_res[l_chk, k].to(dev)
                V_f = self.V_res[l_chk, k].to(dev)
                y_app = U_f @ (V_f.t() @ v_test)
                rel = float(((y_ref - y_app).norm() / y_ref.norm().clamp_min(1e-12)).item())
                res_probe_errs.append(rel)

        print(f"[Calib] Residual RSVD finished ({len(res_probe_errs)} checks, mean_err={sum(res_probe_errs)/len(res_probe_errs):.4f}) at {time.perf_counter()-t_start:.1f}s", flush=True)

        # 3. Signed RSVD for Attention OV and QK (k < m <= l, m = 1..L-1)
        P_ov = self.rank_ov + oversample
        P_qk = self.rank_qk + oversample
        ov_probe_errs, qk_probe_errs = [], []

        for m in range(1, self.L):
            n_src_m = m * self.M
            n_dst_m = (self.L - m) * self.M
            blk_m = clip_visual.transformer.resblocks[self.block_indices[m]]
            inv1_m, nh1_m, g1_m = ln1_stats[m]
            Q_m_list, K_m_list, V_m_list, A_m_list = [], [], [], []
            for s in range(0, n_img, img_chunk):
                e = min(s + img_chunk, n_img)
                xln1 = blk_m.ln_1(x_in_all[m][s:e])
                qm = torch.einsum("hdk,btk->bhtd", Wq_list[m], xln1) + qb_list[m].view(1, self.H, 1, self.d_h)
                km = torch.einsum("hdk,btk->bhtd", Wk_list[m], xln1) + kb_list[m].view(1, self.H, 1, self.d_h)
                vm = torch.einsum("hdk,btk->bhtd", Wv_list[m], xln1) + vb_list[m].view(1, self.H, 1, self.d_h)
                am = F.softmax(torch.matmul(qm, km.transpose(-1, -2)) / math.sqrt(float(self.d_h)), dim=-1)
                Q_m_list.append(qm)
                K_m_list.append(km)
                V_m_list.append(vm)
                A_m_list.append(am)

            for h in range(self.H):
                wq_h = Wq_list[m][h]
                wk_h = Wk_list[m][h]
                wv_h = Wv_list[m][h]
                wo_h = Wo_list[m][h]
                ls1_s = ls1_scales[m]

                def _head_op_fwd(mode: str, V_src: torch.Tensor) -> torch.Tensor:
                    P = V_src.shape[1]
                    V_blk = V_src.view(m, self.M, P)
                    Y_dst = torch.zeros(self.L - m, self.M, P, device=dev)
                    for c_idx, s in enumerate(range(0, n_img, img_chunk)):
                        e = min(s + img_chunk, n_img)
                        dX_up = torch.zeros((P, e - s, T_tok, self.D), dtype=torch.float32, device=dev)
                        for k in range(m):
                            dX_up += _src_write_chunk(k, V_blk[k], s, e)
                        dx_ln1 = _ln_jvp_cached(inv1_m[s:e], nh1_m[s:e], g1_m, dX_up)
                        Ah = A_m_list[c_idx][:, h]
                        if mode == "ov":
                            dV = torch.matmul(dx_ln1, wv_h.t())
                            dH = torch.einsum("bqs,pbsk->pbqk", Ah, dV)
                        else:
                            Qh = Q_m_list[c_idx][:, h]
                            Kh = K_m_list[c_idx][:, h]
                            Vh = V_m_list[c_idx][:, h]
                            dQ = torch.matmul(dx_ln1, wq_h.t())
                            dK = torch.matmul(dx_ln1, wk_h.t())
                            dE = (torch.einsum("pbqd,bsd->pbqs", dQ, Kh) + torch.einsum("bqd,pbsd->pbqs", Qh, dK)) / math.sqrt(float(self.d_h))
                            row_mean = (Ah.unsqueeze(0) * dE).sum(dim=-1, keepdim=True)
                            dA = Ah.unsqueeze(0) * (dE - row_mean)
                            dH = torch.einsum("pbqs,bsd->pbqd", dA, Vh)

                        dY = torch.matmul(dH, wo_h.t())
                        if ls1_s is not None:
                            dY = dY * ls1_s.view(1, 1, 1, self.D)
                        for l_off in range(self.L - m):
                            Y_dst[l_off] += _dst_read_chunk(m + l_off, dY, s, e)
                    return (Y_dst * norm_mean).reshape(n_dst_m, P)

                def _head_op_adj(mode: str, Q_dst: torch.Tensor) -> torch.Tensor:
                    P = Q_dst.shape[1]
                    Q_blk = Q_dst.view(self.L - m, self.M, P)
                    V_adj = torch.zeros(m, self.M, P, device=dev)
                    for c_idx, s in enumerate(range(0, n_img, img_chunk)):
                        e = min(s + img_chunk, n_img)
                        dY_adj = torch.zeros((P, e - s, T_tok, self.D), dtype=torch.float32, device=dev)
                        for l_off in range(self.L - m):
                            dY_adj += _dst_read_adj_chunk(m + l_off, Q_blk[l_off], s, e)
                        if ls1_s is not None:
                            dY_adj = dY_adj * ls1_s.view(1, 1, 1, self.D)
                        dH_adj = torch.matmul(dY_adj, wo_h)
                        Ah = A_m_list[c_idx][:, h]
                        if mode == "ov":
                            dV_adj = torch.einsum("bsq,pbsk->pbqk", Ah, dH_adj)
                            dX_ln1_adj = torch.matmul(dV_adj, wv_h)
                        else:
                            Qh = Q_m_list[c_idx][:, h]
                            Kh = K_m_list[c_idx][:, h]
                            Vh = V_m_list[c_idx][:, h]
                            dA_adj = torch.einsum("pbqd,bsd->pbqs", dH_adj, Vh)
                            row_mean = (Ah.unsqueeze(0) * dA_adj).sum(dim=-1, keepdim=True)
                            dE_adj = Ah.unsqueeze(0) * (dA_adj - row_mean) / math.sqrt(float(self.d_h))
                            dQ_adj = torch.einsum("pbqs,bsd->pbqd", dE_adj, Kh)
                            dK_adj = torch.einsum("pbqs,bqd->pbsd", dE_adj, Qh)
                            dX_ln1_adj = torch.matmul(dQ_adj, wq_h) + torch.matmul(dK_adj, wk_h)
                        dX_up_adj = _ln_vjp_cached(inv1_m[s:e], nh1_m[s:e], g1_m, dX_ln1_adj)
                        for k in range(m):
                            V_adj[k] += _src_write_adj_chunk(k, dX_up_adj, s, e)
                    return (V_adj * norm_mean).reshape(n_src_m, P)

                # Factor OV
                Om_ov = torch.randn(n_src_m, P_ov, generator=gen, device=dev)
                Y_ov = _head_op_fwd("ov", Om_ov)
                Q_ov, _ = torch.linalg.qr(Y_ov, mode="reduced")
                B_ov = _head_op_adj("ov", Q_ov).t()
                Ub, S_ov, Vht = torch.linalg.svd(B_ov, full_matrices=False)
                r = self.rank_ov
                sq_s = torch.sqrt(S_ov[:r].clamp_min(0.0))
                U_ov_mh = (Q_ov @ Ub[:, :r]) * sq_s.unsqueeze(0)
                V_ov_mh = Vht[:r, :].t() * sq_s.unsqueeze(0)
                self.U_ov[m, h, m * self.M :].copy_(U_ov_mh.cpu())
                self.V_ov[m, h, : m * self.M].copy_(V_ov_mh.cpu())

                # Residual-space Head I/O descriptors from top signed RSVD singular patterns
                desc_in_ov = torch.zeros(self.D, device=dev)
                desc_out_ov = torch.zeros(self.D, device=dev)
                for k in range(m):
                    mean_ak = a_mlp_all[k].float().mean(dim=(0, 1)).to(dev)
                    w_up = V_ov_mh[k * self.M : (k + 1) * self.M, 0] * mean_ak
                    desc_in_ov += W2_list[k] @ w_up
                for l_off in range(self.L - m):
                    mean_dl = d_act_all[m + l_off].float().mean(dim=(0, 1)).to(dev)
                    w_dn = U_ov_mh[l_off * self.M : (l_off + 1) * self.M, 0] * mean_dl
                    desc_out_ov += W1_list[m + l_off].t() @ w_dn
                self.head_ov_in_desc[m, h].copy_(F.normalize(desc_in_ov, p=2, dim=-1).cpu())
                self.head_ov_out_desc[m, h].copy_(F.normalize(desc_out_ov, p=2, dim=-1).cpu())

                # Factor QK
                Om_qk = torch.randn(n_src_m, P_qk, generator=gen, device=dev)
                Y_qk = _head_op_fwd("qk", Om_qk)
                Q_qk, _ = torch.linalg.qr(Y_qk, mode="reduced")
                B_qk = _head_op_adj("qk", Q_qk).t()
                Ub_q, S_qk, Vht_q = torch.linalg.svd(B_qk, full_matrices=False)
                rq = self.rank_qk
                sq_q = torch.sqrt(S_qk[:rq].clamp_min(0.0))
                U_qk_mh = (Q_qk @ Ub_q[:, :rq]) * sq_q.unsqueeze(0)
                V_qk_mh = Vht_q[:rq, :].t() * sq_q.unsqueeze(0)
                self.U_qk[m, h, m * self.M :].copy_(U_qk_mh.cpu())
                self.V_qk[m, h, : m * self.M].copy_(V_qk_mh.cpu())

                desc_in_qk = torch.zeros(self.D, device=dev)
                desc_out_qk = torch.zeros(self.D, device=dev)
                for k in range(m):
                    mean_ak = a_mlp_all[k].float().mean(dim=(0, 1)).to(dev)
                    w_up = V_qk_mh[k * self.M : (k + 1) * self.M, 0] * mean_ak
                    desc_in_qk += W2_list[k] @ w_up
                for l_off in range(self.L - m):
                    mean_dl = d_act_all[m + l_off].float().mean(dim=(0, 1)).to(dev)
                    w_dn = U_qk_mh[l_off * self.M : (l_off + 1) * self.M, 0] * mean_dl
                    desc_out_qk += W1_list[m + l_off].t() @ w_dn
                self.head_qk_in_desc[m, h].copy_(F.normalize(desc_in_qk, p=2, dim=-1).cpu())
                self.head_qk_out_desc[m, h].copy_(F.normalize(desc_out_qk, p=2, dim=-1).cpu())

                # Independent random probe error check on subset of heads (all m, h in {0, 5, 11})
                if h in (0, 5, 11):
                    v_t = torch.randn(n_src_m, 4, generator=gen, device=dev)
                    y_ref_ov = _head_op_fwd("ov", v_t)
                    y_app_ov = U_ov_mh @ (V_ov_mh.t() @ v_t)
                    ov_probe_errs.append(float(((y_ref_ov - y_app_ov).norm() / y_ref_ov.norm().clamp_min(1e-12)).item()))

                    y_ref_qk = _head_op_fwd("qk", v_t)
                    y_app_qk = U_qk_mh @ (V_qk_mh.t() @ v_t)
                    qk_probe_errs.append(float(((y_ref_qk - y_app_qk).norm() / y_ref_qk.norm().clamp_min(1e-12)).item()))

            del Q_m_list, K_m_list, V_m_list, A_m_list
            torch.cuda.empty_cache()
            print(f"[Calib] Attn block m={m}/{self.L-1} (12 heads OV+QK) done at {time.perf_counter()-t_start:.1f}s", flush=True)

        del x_in_all, ln1_stats, ln2_stats, a_mlp_all, d_act_all
        torch.cuda.empty_cache()
        elapsed = time.perf_counter() - t_start
        self.calib_meta = {
            **calib_meta,
            "rank_res": self.rank_res,
            "rank_ov": self.rank_ov,
            "rank_qk": self.rank_qk,
            "res_probe_rel_err_mean": round(sum(res_probe_errs) / max(len(res_probe_errs), 1), 4),
            "res_probe_rel_err_max": round(max(res_probe_errs), 4) if res_probe_errs else 0.0,
            "ov_probe_rel_err_mean": round(sum(ov_probe_errs) / max(len(ov_probe_errs), 1), 4),
            "ov_probe_rel_err_max": round(max(ov_probe_errs), 4) if ov_probe_errs else 0.0,
            "qk_probe_rel_err_mean": round(sum(qk_probe_errs) / max(len(qk_probe_errs), 1), 4),
            "qk_probe_rel_err_max": round(max(qk_probe_errs), 4) if qk_probe_errs else 0.0,
            "calib_seconds": round(elapsed, 2),
        }

        if cache_path is not None:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save({"state_dict": self.state_dict(), "meta": self.calib_meta}, cache_path)
        return self.calib_meta

    @classmethod
    def load_or_build(
        cls,
        clip_visual: nn.Module,
        calib_images: torch.Tensor,
        calib_meta: Dict[str, object],
        cache_path: str = "/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res: int = 16,
        rank_ov: int = 16,
        rank_qk: int = 16,
    ) -> "NativeCircuitCalibrator":
        obj = cls(rank_res=rank_res, rank_ov=rank_ov, rank_qk=rank_qk)
        if cache_path and os.path.exists(cache_path):
            ckpt = torch.load(cache_path, map_location="cpu", weights_only=False)
            obj.load_state_dict(ckpt["state_dict"])
            obj.calib_meta = ckpt["meta"]
            return obj
        obj.calibrate(clip_visual, calib_images, calib_meta, cache_path=cache_path)
        return obj
