import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPNativeAttnOps(nn.Module):
    """
    Frozen CLIP ViT-B/16 B5-B12 Attention operator extractor with mean local LayerNorm Jacobian J_ln1.

    Provides:
      - Native QK-Induced Parameter Compatibility:
          psi_QK_{l,h}(r <- r') = (1 / sqrt(d_h)) * (W_Q_eff pR_{r,l})^T (W_K_eff pW_{r',l})
      - Scalar OV Compatibility (diagnostic):
          chi_OV_{l,h}(r <- r') = <pR_{r,l}, W_O_{l,h} W_V_eff pW_{r',l}>
      - Head-wise OV content transform on 768d region vectors:
          y_{r,l} = sum_h g_{l,h} * W_O_{l,h} W_V_eff (sum_{r'} A_{l,h}(r, r') x_{r',l})
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        calib_images: Optional[torch.Tensor] = None,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
    ):
        super().__init__()
        self.block_indices = block_indices
        self.L = len(block_indices)
        self.D = 768
        self.H = 12
        self.d_h = self.D // self.H  # 64
        self.inv_sqrt_dh = 1.0 / math.sqrt(float(self.d_h))  # 1/8

        dev = next(clip_visual.parameters()).device
        J_ln1 = self._estimate_mean_ln1_jacobian(clip_visual, calib_images, block_indices, dev)

        Wq_eff, Wk_eff, Wv_eff, Wo_list = [], [], [], []
        Wq_raw, Wk_raw, Wv_raw = [], [], []
        q_bias, k_bias, v_bias, o_bias, ln1_bias = [], [], [], [], []
        bias_audit = {}

        with torch.no_grad():
            for slot, idx in enumerate(block_indices):
                blk = clip_visual.transformer.resblocks[idx]
                attn = blk.attn
                assert hasattr(attn, "in_proj_weight") and hasattr(attn, "out_proj"), (
                    f"Unsupported attention module type in block {idx}: {type(attn)}"
                )
                in_w = attn.in_proj_weight.detach().float()
                out_w = attn.out_proj.weight.detach().float()
                assert in_w.shape == (3 * self.D, self.D) and out_w.shape == (self.D, self.D)

                wq = in_w[: self.D].view(self.H, self.d_h, self.D)
                wk = in_w[self.D : 2 * self.D].view(self.H, self.d_h, self.D)
                wv = in_w[2 * self.D :].view(self.H, self.d_h, self.D)
                wo = out_w.view(self.D, self.H, self.d_h).permute(1, 0, 2).contiguous()  # [H, D, d_h]

                J = J_ln1[slot]
                Wq_raw.append(wq)
                Wk_raw.append(wk)
                Wv_raw.append(wv)
                Wq_eff.append(torch.einsum("hdk,kj->hdj", wq, J))
                Wk_eff.append(torch.einsum("hdk,kj->hdj", wk, J))
                Wv_eff.append(torch.einsum("hdk,kj->hdj", wv, J))
                Wo_list.append(wo)

                if attn.in_proj_bias is not None:
                    ib = attn.in_proj_bias.detach().float()
                    qb, kb, vb = ib[: self.D], ib[self.D : 2 * self.D], ib[2 * self.D :]
                else:
                    qb = torch.zeros(self.D, device=dev)
                    kb = torch.zeros(self.D, device=dev)
                    vb = torch.zeros(self.D, device=dev)
                ob = attn.out_proj.bias.detach().float() if attn.out_proj.bias is not None else torch.zeros(self.D, device=dev)
                lb = blk.ln_1.bias.detach().float() if blk.ln_1.bias is not None else torch.zeros(self.D, device=dev)

                q_bias.append(qb.view(self.H, self.d_h))
                k_bias.append(kb.view(self.H, self.d_h))
                v_bias.append(vb.view(self.H, self.d_h))
                o_bias.append(ob)
                ln1_bias.append(lb)
                bias_audit[f"B{idx + 1}"] = {
                    "qkv_bias_norm": round(float(torch.cat([qb, kb, vb]).norm().item()), 4),
                    "out_bias_norm": round(float(ob.norm().item()), 4),
                    "ln1_bias_norm": round(float(lb.norm().item()), 4),
                }

        self.bias_audit: Dict[str, Dict[str, float]] = bias_audit
        self.register_buffer("J_ln1", J_ln1.cpu())
        self.register_buffer("Wq_raw", torch.stack(Wq_raw, dim=0).cpu())
        self.register_buffer("Wk_raw", torch.stack(Wk_raw, dim=0).cpu())
        self.register_buffer("Wv_raw", torch.stack(Wv_raw, dim=0).cpu())
        self.register_buffer("Wq_eff", torch.stack(Wq_eff, dim=0).cpu())   # [L, H, d_h, D]
        self.register_buffer("Wk_eff", torch.stack(Wk_eff, dim=0).cpu())   # [L, H, d_h, D]
        self.register_buffer("Wv_eff", torch.stack(Wv_eff, dim=0).cpu())   # [L, H, d_h, D]
        self.register_buffer("Wo", torch.stack(Wo_list, dim=0).cpu())      # [L, H, D, d_h]
        self.register_buffer("q_bias", torch.stack(q_bias, dim=0).cpu())
        self.register_buffer("k_bias", torch.stack(k_bias, dim=0).cpu())
        self.register_buffer("v_bias", torch.stack(v_bias, dim=0).cpu())
        self.register_buffer("o_bias", torch.stack(o_bias, dim=0).cpu())
        self.register_buffer("ln1_bias", torch.stack(ln1_bias, dim=0).cpu())

    @torch.no_grad()
    def _estimate_mean_ln1_jacobian(
        self,
        clip_visual: nn.Module,
        calib_images: Optional[torch.Tensor],
        block_indices: Tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        L = len(block_indices)
        D = self.D
        if calib_images is None:
            eyes = torch.eye(D, dtype=torch.float32, device=device).unsqueeze(0).expand(L, -1, -1).clone()
            for slot, idx in enumerate(block_indices):
                g = clip_visual.transformer.resblocks[idx].ln_1.weight.detach().float().to(device)
                eyes[slot] = torch.diag(g)
            return eyes

        was_train = clip_visual.training
        clip_visual.eval()
        inv_std_sum = torch.zeros(L, dtype=torch.float64, device=device)
        nn_inv_std_sum = torch.zeros((L, D, D), dtype=torch.float64, device=device)
        count = 0

        bs = 64
        n_imgs = calib_images.shape[0]
        blk_map = {idx: slot for slot, idx in enumerate(block_indices)}
        for start in range(0, n_imgs, bs):
            imgs = calib_images[start : start + bs].to(device).float()
            x = clip_visual.conv1(imgs)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = clip_visual.class_embedding.float() + torch.zeros(
                x.shape[0], 1, x.shape[-1], dtype=torch.float32, device=device
            )
            x = torch.cat([cls, x], dim=1) + clip_visual.positional_embedding.float()
            x = clip_visual.ln_pre(clip_visual.patch_dropout(x)).permute(1, 0, 2)

            for idx, blk in enumerate(clip_visual.transformer.resblocks):
                if idx in blk_map:
                    slot = blk_map[idx]
                    xf = x.reshape(-1, D).double()
                    mu = xf.mean(dim=-1, keepdim=True)
                    xc = xf - mu
                    var = (xc * xc).mean(dim=-1, keepdim=True)
                    inv_std = torch.rsqrt(var + float(blk.ln_1.eps))  # [M, 1]
                    n_norm = xc * inv_std
                    inv_std_sum[slot] += inv_std.sum()
                    n_w = n_norm * inv_std
                    nn_inv_std_sum[slot] += n_w.t() @ n_norm
                    if slot == 0:
                        count += xf.shape[0]
                x = blk(x)

        clip_visual.train(was_train)
        eye = torch.eye(D, dtype=torch.float64, device=device)
        ones_mat = torch.full((D, D), 1.0 / float(D), dtype=torch.float64, device=device)
        J_out = torch.empty((L, D, D), dtype=torch.float32, device=device)
        for slot, idx in enumerate(block_indices):
            g = clip_visual.transformer.resblocks[idx].ln_1.weight.detach().double().to(device)
            mean_inv_std = inv_std_sum[slot] / float(max(count, 1))
            mean_nn = nn_inv_std_sum[slot] / float(max(count, 1))
            jac = g.unsqueeze(1) * (mean_inv_std * (eye - ones_mat) - mean_nn / float(D))
            J_out[slot] = jac.float()
        return J_out

    def compute_qk_compat(self, pR: torch.Tensor, pW: torch.Tensor) -> torch.Tensor:
        """
        Native QK-Induced Parameter Compatibility:
          pR: [L, R, D], pW: [L, R, D]
        Returns psi_QK: [L, H, R, R] = (1/sqrt(d_h)) (W_Q_eff pR)^T (W_K_eff pW)
        """
        q_proj = torch.einsum("lhdk,lrk->lhrd", self.Wq_eff, pR)  # [L, H, R, d_h]
        k_proj = torch.einsum("lhdk,lrk->lhrd", self.Wk_eff, pW)  # [L, H, R, d_h]
        return torch.einsum("lhrd,lhsd->lhrs", q_proj, k_proj) * self.inv_sqrt_dh

    def compute_ov_compat(self, pR: torch.Tensor, pW: torch.Tensor) -> torch.Tensor:
        """Scalar OV Compatibility: <pR, W_O W_V_eff pW> returning [L, H, R, R]."""
        v_src = torch.einsum("lhdk,lsk->lhsd", self.Wv_eff, pW)   # [L, H, R, d_h]
        o_dst = torch.einsum("lhkd,lrk->lhrd", self.Wo, pR)       # [L, H, R, d_h]
        return torch.einsum("lhrd,lhsd->lhrs", o_dst, v_src)

    def apply_ov_per_head(self, x_in: torch.Tensor, A_lh: torch.Tensor, g_ov: torch.Tensor) -> torch.Tensor:
        """
        Apply per-head OV transformation over aggregated regional vectors:
          x_in: [L, R, D], A_lh: [L, H, R, R], g_ov: [L, H]
        Returns y_out: [L, R, D] = sum_h g_ov[l,h] * W_O_{l,h} W_V_eff (A_{l,h} @ x_in)
        """
        v_src = torch.einsum("lhdk,lsk->lhsd", self.Wv_eff, x_in)       # [L, H, R, d_h]
        v_agg = torch.einsum("lhrs,lhsd->lhrd", A_lh, v_src)            # [L, H, R, d_h]
        v_scaled = v_agg * g_ov.unsqueeze(-1).unsqueeze(-1)             # [L, H, R, d_h]
        return torch.einsum("lhkd,lhrd->lrk", self.Wo, v_scaled)        # [L, R, D]

    @torch.no_grad()
    def forward_mha_reference(self, slot: int, x_lnd: torch.Tensor, ln1_module: nn.Module) -> torch.Tensor:
        """Reconstructed exact OpenCLIP MHA forward on real tokens x_lnd [T, B, D] for Gate 4c."""
        x_ln = ln1_module(x_lnd)  # [T, B, D]
        T_tok, B_sz, _ = x_ln.shape
        q = torch.einsum("hdk,tbk->bhdt", self.Wq_raw[slot], x_ln) + self.q_bias[slot].view(1, self.H, self.d_h, 1)
        k = torch.einsum("hdk,tbk->bhdt", self.Wk_raw[slot], x_ln) + self.k_bias[slot].view(1, self.H, self.d_h, 1)
        v = torch.einsum("hdk,tbk->bhdt", self.Wv_raw[slot], x_ln) + self.v_bias[slot].view(1, self.H, self.d_h, 1)
        q = q.permute(0, 1, 3, 2)  # [B, H, T, d_h]
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        attn_logits = torch.matmul(q, k.transpose(-1, -2)) * self.inv_sqrt_dh
        attn_probs = F.softmax(attn_logits, dim=-1)
        ctx = torch.matmul(attn_probs, v)  # [B, H, T, d_h]
        out = torch.einsum("hkd,bhtd->tbk", self.Wo[slot], ctx) + self.o_bias[slot].view(1, 1, self.D)
        return out
