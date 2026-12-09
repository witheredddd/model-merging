import os
import sys
import types
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import datasets as _hf_datasets
    if not hasattr(_hf_datasets, "load_dataset"):
        raise ImportError("datasets missing load_dataset")
except ImportError:
    _stub_datasets = types.ModuleType("datasets")
    _stub_datasets.load_dataset = lambda *args, **kwargs: (_ for _ in ()).throw(
        ImportError("HuggingFace datasets is not installed on this machine")
    )
    sys.modules["datasets"] = _stub_datasets

MERGING_FR_ROOT = "/root/autodl-tmp/merging-fr"
if MERGING_FR_ROOT not in sys.path:
    sys.path.insert(0, MERGING_FR_ROOT)

from src.datasets.registry import get_dataset  # noqa: E402
from src.datasets.templates import get_templates  # noqa: E402
from src.models.heads import build_classification_head  # noqa: E402
from src.models.modeling import ClassificationHead, ImageEncoder  # noqa: E402

TASKS_3 = ("DTD", "Cars", "MNIST")
DEFAULT_BLOCKS = (4, 5, 6, 7, 8, 9, 10, 11)  # 0-indexed B5..B12


def disable_tf32() -> Dict[str, bool]:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return {
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        }
    return {"matmul_allow_tf32": False, "cudnn_allow_tf32": False}


def load_clip_and_heads(
    tasks: Sequence[str] = TASKS_3,
    cache_dir: str = "/root/autodl-tmp/mhron_v40/cache/heads",
    fallback_dir: str = "/root/autodl-tmp/hbnn_clip_v2/cache/heads",
    device: torch.device = torch.device("cuda"),
) -> Tuple[ImageEncoder, Dict[str, ClassificationHead]]:
    os.makedirs(cache_dir, exist_ok=True)
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    enc = ImageEncoder("ViT-B-16", keep_lang=True)
    enc.model.eval()
    enc.model.to(device)

    heads: Dict[str, ClassificationHead] = {}
    for task in tasks:
        val_name = f"{task}Val"
        head_path = os.path.join(cache_dir, f"head_{val_name}.pt")
        fb_path = os.path.join(fallback_dir, f"head_{val_name}.pt")
        if os.path.exists(head_path):
            head = torch.load(head_path, map_location=device, weights_only=False)
        elif os.path.exists(fb_path):
            head = torch.load(fb_path, map_location=device, weights_only=False)
            torch.save(head, head_path)
        else:
            head = build_classification_head(
                enc.model, val_name, get_templates(val_name), data_loc, device
            )
            torch.save(head, head_path)
        for p in head.parameters():
            p.requires_grad_(False)
        head.eval()
        head.to(device)
        heads[task] = head

    if hasattr(enc.model, "transformer"):
        delattr(enc.model, "transformer")
    return enc, heads


def load_val_datasets(
    preprocess,
    tasks: Sequence[str] = TASKS_3,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Dict[str, object]:
    """Load *Val datasets (train_loader = train split, test_loader = val split)."""
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    out = {}
    for task in tasks:
        val_name = f"{task}Val"
        out[task] = get_dataset(
            val_name, preprocess, location=data_loc, batch_size=batch_size, num_workers=num_workers
        )
    return out


class FrozenCLIPMLPWrapper(nn.Module):
    """
    Wraps OpenCLIP ViT-B/16 visual encoder with:
      - All base parameters frozen
      - Full 197-token attention preserved across all blocks
      - Differentiable split-branch FP32 MLP delta forward (dW1, db1, dW2, db2)
      - LayerScale (block.ls_2) wrapped faithfully on every active block
    """

    def __init__(self, clip_visual: nn.Module, block_indices: Tuple[int, ...] = DEFAULT_BLOCKS):
        super().__init__()
        self.visual = clip_visual
        self.block_indices = tuple(block_indices)
        self.block_set = {idx: slot for slot, idx in enumerate(self.block_indices)}
        for p in self.visual.parameters():
            p.requires_grad_(False)

    def get_ls2_vec(self, slot: int, device: Optional[torch.device] = None) -> torch.Tensor:
        blk = self.visual.transformer.resblocks[self.block_indices[slot]]
        if hasattr(blk.ls_2, "gamma"):
            vec = blk.ls_2.gamma.detach().float()
        else:
            vec = torch.ones(768, dtype=torch.float32)
        return vec.to(device) if device is not None else vec

    def get_base_mlp_params(self, device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        """Extract frozen base parameters W1 [L,3072,768], b1 [L,3072], W2 [L,768,3072], b2 [L,768], ls2 [L,768]."""
        w1s, b1s, w2s, b2s, ls2s = [], [], [], [], []
        for slot, idx in enumerate(self.block_indices):
            mlp = self.visual.transformer.resblocks[idx].mlp
            w1s.append(mlp.c_fc.weight.detach().float())
            b1s.append(mlp.c_fc.bias.detach().float())
            w2s.append(mlp.c_proj.weight.detach().float())
            b2s.append(mlp.c_proj.bias.detach().float())
            ls2s.append(self.get_ls2_vec(slot))
        out = {
            "W1": torch.stack(w1s, dim=0),
            "b1": torch.stack(b1s, dim=0),
            "W2": torch.stack(w2s, dim=0),
            "b2": torch.stack(b2s, dim=0),
            "ls2": torch.stack(ls2s, dim=0),
        }
        if device is not None:
            out = {k: v.to(device) for k, v in out.items()}
        return out

    def extract_b4(self, images: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        """Run stem + frozen pre-active blocks under no_grad(). Output shape [197, B, 768]."""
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
        dW1: Optional[torch.Tensor] = None,
        db1: Optional[torch.Tensor] = None,
        dW2: Optional[torch.Tensor] = None,
        db2: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
        return_ln2: bool = False,
        return_y_handles: bool = False,
    ):
        """
        Differentiable forward from first active block through ln_post + proj,
        always passing all 197 tokens through Self-Attention.
        """
        v = self.visual
        device_type = h_b4.device.type
        x = h_b4
        first_active = min(self.block_indices)
        total_blocks = len(v.transformer.resblocks)
        ln2_list: List[torch.Tensor] = []
        y_hooks: List[torch.Tensor] = []

        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
            for idx in range(first_active, total_blocks):
                block = v.transformer.resblocks[idx]
                x = x + block.ls_1(block.attention(block.ln_1(x)))
                x_ln2 = block.ln_2(x)
                if idx in self.block_set and return_ln2:
                    ln2_list.append(x_ln2.permute(1, 0, 2))  # [B, 197, 768]

                if dW1 is None or idx not in self.block_set:
                    y = block.ls_2(block.mlp(x_ln2))
                else:
                    slot = self.block_set[idx]
                    mlp = block.mlp
                    base_u = F.linear(x_ln2, mlp.c_fc.weight, mlp.c_fc.bias)
                    with torch.amp.autocast(device_type=device_type, enabled=False):
                        db1_s = db1[slot].float() if db1 is not None else None
                        delta_u = F.linear(x_ln2.float(), dW1[slot].float(), db1_s)
                        u = base_u.float() + delta_u
                    h = mlp.gelu(u.to(x_ln2.dtype))
                    base_y = F.linear(h, mlp.c_proj.weight, mlp.c_proj.bias)
                    with torch.amp.autocast(device_type=device_type, enabled=False):
                        db2_s = db2[slot].float() if db2 is not None else None
                        delta_y = F.linear(h.float(), dW2[slot].float(), db2_s)
                        y_raw = (base_y.float() + delta_y).to(x.dtype)
                    y = block.ls_2(y_raw)

                if idx in self.block_set and return_y_handles:
                    y_pert = torch.zeros_like(y, requires_grad=True)
                    y_hooks.append(y_pert)
                    x = x + y + y_pert
                else:
                    x = x + y

            x = x.permute(1, 0, 2)  # LND -> NLD
            if v.global_average_pool:
                x = x.mean(dim=1)
            else:
                x = x[:, 0]
            x = v.ln_post(x)
            if v.proj is not None:
                x = x @ v.proj

        feats = x.float()
        if not return_ln2 and not return_y_handles:
            return feats
        out = {"feats": feats}
        if return_ln2:
            out["ln2"] = ln2_list
        if return_y_handles:
            out["y_hooks"] = y_hooks
        return out

    def forward(
        self,
        images: torch.Tensor,
        dW1: Optional[torch.Tensor] = None,
        db1: Optional[torch.Tensor] = None,
        dW2: Optional[torch.Tensor] = None,
        db2: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
    ) -> torch.Tensor:
        hb4 = self.extract_b4(images, use_bf16=use_bf16)
        return self.forward_from_b5(hb4, dW1, db1, dW2, db2, use_bf16=use_bf16)

    @torch.no_grad()
    def forward_merged_fp32(
        self,
        images: torch.Tensor,
        dW1: torch.Tensor,
        db1: torch.Tensor,
        dW2: torch.Tensor,
        db2: torch.Tensor,
    ) -> torch.Tensor:
        """Reference FP32 forward with W0 + dW explicitly summed (exact static inference)."""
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
                u = F.linear(x_ln2, mlp.c_fc.weight.float() + dW1[slot].float(), mlp.c_fc.bias.float() + db1[slot].float())
                h = mlp.gelu(u)
                y = F.linear(h, mlp.c_proj.weight.float() + dW2[slot].float(), mlp.c_proj.bias.float() + db2[slot].float())
                x = x + block.ls_2(y)
            else:
                x = x + block.ls_2(block.mlp(block.ln_2(x)))
        x = x.permute(1, 0, 2)
        x = x.mean(dim=1) if v.global_average_pool else x[:, 0]
        x = v.ln_post(x)
        if v.proj is not None:
            x = x @ v.proj.float()
        return x

    def local_rw_delta_layer(
        self,
        slot: int,
        h_ln2: torch.Tensor,
        dW1_l: torch.Tensor,
        db1_l: torch.Tensor,
        dW2_l: torch.Tensor,
        db2_l: torch.Tensor,
    ) -> torch.Tensor:
        """Exact local MLP output delta F_{t,l}(h) = ls2(MLP(h; W0+dW) - MLP(h; W0)) in FP32."""
        blk = self.visual.transformer.resblocks[self.block_indices[slot]]
        mlp = blk.mlp
        h32 = h_ln2.float()
        u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
        ut = F.linear(h32, mlp.c_fc.weight.float() + dW1_l.float(), mlp.c_fc.bias.float() + db1_l.float())
        a0 = mlp.gelu(u0)
        at = mlp.gelu(ut)
        y0 = F.linear(a0, mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
        yt = F.linear(at, mlp.c_proj.weight.float() + dW2_l.float(), mlp.c_proj.bias.float() + db2_l.float())
        return blk.ls_2(yt - y0)


@torch.no_grad()
def evaluate_task(
    wrapper: FrozenCLIPMLPWrapper,
    head: ClassificationHead,
    loader,
    device: torch.device,
    dW1: Optional[torch.Tensor] = None,
    db1: Optional[torch.Tensor] = None,
    dW2: Optional[torch.Tensor] = None,
    db2: Optional[torch.Tensor] = None,
    use_bf16: bool = False,
) -> Dict[str, float]:
    wrapper.eval()
    total_correct = 0
    total_loss = 0.0
    total_n = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        feats = wrapper(imgs, dW1, db1, dW2, db2, use_bf16=use_bf16)
        logits = head(feats)
        loss = F.cross_entropy(logits.float(), labels, reduction="sum")
        preds = logits.argmax(dim=-1)
        total_correct += int((preds == labels).sum().item())
        total_loss += float(loss.item())
        total_n += int(labels.numel())
    return {
        "acc": 100.0 * total_correct / max(total_n, 1),
        "ce": total_loss / max(total_n, 1),
        "n": total_n,
    }
