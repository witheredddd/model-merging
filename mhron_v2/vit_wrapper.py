from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenCLIPViTWithDelta(nn.Module):
    """
    Wraps OpenCLIP VisionTransformer (ViT-B/16) with:
      - All base parameters strictly frozen (requires_grad=False)
      - conv1 .. resblocks[3] (B1-B4) executed under torch.no_grad()
      - resblocks[4..11] (B5-B12) MLP executed in differentiable split-branch form
        so tiny dW1, dW2 are never swallowed by BF16 weight rounding
      - Returns unnormalized 512-dim visual features (same interface as clip_visual(images))
    """

    def __init__(self, clip_visual: nn.Module, block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11)):
        super().__init__()
        self.visual = clip_visual
        self.block_indices = block_indices
        self.block_set = {idx: slot for slot, idx in enumerate(block_indices)}
        for p in self.visual.parameters():
            p.requires_grad_(False)

    def extract_b4(self, images: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        """Run stem + B1..B4 under torch.no_grad(). Output shape [L_tok, B, D]."""
        v = self.visual
        device_type = images.device.type
        with torch.no_grad():
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
                x = v.conv1(images)
                x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
                cls = v.class_embedding.to(x.dtype) + torch.zeros(
                    x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
                )
                x = torch.cat([cls, x], dim=1)
                x = x + v.positional_embedding.to(x.dtype)
                x = v.patch_dropout(x)
                x = v.ln_pre(x)
                x = x.permute(1, 0, 2)  # NLD -> LND
                first_active = min(self.block_indices)
                for idx in range(first_active):
                    x = v.transformer.resblocks[idx](x)
        return x

    def forward_from_b5(
        self,
        h_b4: torch.Tensor,
        dW1: Optional[torch.Tensor],
        dW2: Optional[torch.Tensor],
        use_bf16: bool = False,
    ) -> torch.Tensor:
        """
        Differentiable forward from B5 (resblocks[4]) through ln_post + proj.
        dW1: [L, 3072, 768] or None
        dW2: [L, 768, 3072] or None
        """
        v = self.visual
        device_type = h_b4.device.type
        x = h_b4
        first_active = min(self.block_indices)
        total_blocks = len(v.transformer.resblocks)

        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
            for idx in range(first_active, total_blocks):
                block = v.transformer.resblocks[idx]
                x = x + block.ls_1(block.attention(block.ln_1(x)))
                if dW1 is None or idx not in self.block_set:
                    x = x + block.ls_2(block.mlp(block.ln_2(x)))
                else:
                    slot = self.block_set[idx]
                    mlp = block.mlp
                    x_ln2 = block.ln_2(x)
                    # Split-branch computation: keep delta branch in FP32 so small updates are preserved
                    base_u = F.linear(x_ln2, mlp.c_fc.weight, mlp.c_fc.bias)
                    with torch.amp.autocast(device_type=device_type, enabled=False):
                        delta_u = F.linear(x_ln2.float(), dW1[slot].float())
                        u = base_u.float() + delta_u
                    h = mlp.gelu(u.to(x_ln2.dtype))
                    base_y = F.linear(h, mlp.c_proj.weight, mlp.c_proj.bias)
                    with torch.amp.autocast(device_type=device_type, enabled=False):
                        delta_y = F.linear(h.float(), dW2[slot].float())
                        y = base_y.float() + delta_y
                    x = x + block.ls_2(y.to(x.dtype))

            x = x.permute(1, 0, 2)  # LND -> NLD
            if v.global_average_pool:
                x = x.mean(dim=1)
            else:
                x = x[:, 0]
            x = v.ln_post(x)
            if v.proj is not None:
                x = x @ v.proj
        return x.float()

    def forward(
        self,
        images: torch.Tensor,
        dW1: Optional[torch.Tensor] = None,
        dW2: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
    ) -> torch.Tensor:
        h_b4 = self.extract_b4(images, use_bf16=use_bf16)
        return self.forward_from_b5(h_b4, dW1, dW2, use_bf16=use_bf16)

    @torch.no_grad()
    def forward_merged_fp32(
        self, images: torch.Tensor, dW1: torch.Tensor, dW2: torch.Tensor
    ) -> torch.Tensor:
        """Reference FP32 forward using explicitly added weights (W0 + dW) without mutating base weights."""
        v = self.visual
        x = v.conv1(images.float())
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.float() + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=torch.float32, device=x.device
        )
        x = torch.cat([cls, x], dim=1)
        x = x + v.positional_embedding.float()
        x = v.patch_dropout(x)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)
        for idx, block in enumerate(v.transformer.resblocks):
            x = x + block.ls_1(block.attention(block.ln_1(x)))
            if idx in self.block_set:
                slot = self.block_set[idx]
                mlp = block.mlp
                x_ln2 = block.ln_2(x)
                u = F.linear(x_ln2, mlp.c_fc.weight.float() + dW1[slot].float(), mlp.c_fc.bias.float())
                h = mlp.gelu(u)
                y = F.linear(h, mlp.c_proj.weight.float() + dW2[slot].float(), mlp.c_proj.bias.float())
                x = x + block.ls_2(y)
            else:
                x = x + block.ls_2(block.mlp(block.ln_2(x)))
        x = x.permute(1, 0, 2)
        x = x.mean(dim=1) if v.global_average_pool else x[:, 0]
        x = v.ln_post(x)
        if v.proj is not None:
            x = x @ v.proj.float()
        return x
