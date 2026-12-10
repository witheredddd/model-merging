import hashlib
import math
import os
import subprocess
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

MERGING_FR_ROOT = os.environ.get("MHRON_MERGING_FR_ROOT", "/root/autodl-tmp/merging-fr")
if MERGING_FR_ROOT not in sys.path:
    sys.path.insert(0, MERGING_FR_ROOT)

from src.datasets.registry import get_dataset  # noqa: E402
from src.datasets.templates import get_templates  # noqa: E402
from src.models.heads import build_classification_head  # noqa: E402
from src.models.modeling import ClassificationHead, ImageEncoder  # noqa: E402

TASKS_3 = ("DTD", "Cars", "MNIST")
DEFAULT_BLOCKS = (4, 5, 6, 7, 8, 9, 10, 11)  # 0-indexed B5..B12


# ---------------------------------------------------------------------------
# Provenance & Hashing Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def file_md5(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_state_dict(state_dict: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        v = state_dict[k]
        if isinstance(v, torch.Tensor):
            t_cpu = v.detach().cpu().contiguous()
            h.update(str(t_cpu.dtype).encode("utf-8"))
            h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
            h.update(t_cpu.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def get_git_commit(cwd: Optional[str] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Self-Contained Lorentz Manifold Operations (Curvature c = 1, Unconstrained)
# ---------------------------------------------------------------------------

def _sinhc_sq(r_sq: torch.Tensor) -> torch.Tensor:
    """Compute sinh(sqrt(r_sq)) / sqrt(r_sq) safely near r_sq == 0."""
    small = r_sq < 1e-6
    r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
    taylor = 1.0 + r_sq / 6.0 + (r_sq * r_sq) / 120.0
    exact = torch.sinh(r_safe) / r_safe
    return torch.where(small, taylor, exact)


def lorentz_exp_o(v: torch.Tensor) -> torch.Tensor:
    """Map tangent vector v at origin o to spatial coordinates p_s on L_1^d without radial clamping."""
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    return _sinhc_sq(v_sq) * v


def lorentz_radius(p_s: torch.Tensor) -> torch.Tensor:
    """Exact geodesic distance from origin o: arsinh(||p_s||)."""
    p_sq = (p_s * p_s).sum(dim=-1)
    return torch.arcsinh(torch.sqrt(p_sq.clamp_min(0.0)))


def lorentz_chi2_quarter(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Cancellation-free x = sinh^2(d(p, q) / 2) >= 0 on L_1^d."""
    rp_sq = (p_s * p_s).sum(dim=-1)
    rq_sq = (q_s * q_s).sum(dim=-1)
    thresh_sq = math.sinh(0.25) ** 2
    both_far = (rp_sq >= thresh_sq) & (rq_sq >= thresh_sq)

    sp_safe = torch.sqrt(torch.where(both_far, rp_sq, torch.ones_like(rp_sq)))
    sq_safe = torch.sqrt(torch.where(both_far, rq_sq, torch.ones_like(rq_sq)))
    r_p = torch.arcsinh(sp_safe)
    r_q = torch.arcsinh(sq_safe)
    nu_p = p_s / sp_safe.unsqueeze(-1)
    nu_q = q_s / sq_safe.unsqueeze(-1)
    nu_diff_sq = ((nu_p - nu_q) ** 2).sum(dim=-1)
    x_far = (torch.sinh(0.5 * (r_p - r_q)) ** 2) + 0.25 * sp_safe * sq_safe * nu_diff_sq

    p0 = torch.sqrt(1.0 + rp_sq)
    q0 = torch.sqrt(1.0 + rq_sq)
    delta_0 = (rp_sq - rq_sq) / (p0 + q0)
    diff_s_sq = ((p_s - q_s) ** 2).sum(dim=-1)
    x_near = 0.25 * (diff_s_sq - delta_0 * delta_0).clamp_min(0.0)

    return torch.where(both_far, x_far, x_near)


def lorentz_dist_sq(p_s: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    """Smooth C^infinity squared geodesic distance d_H(p, q)^2 on L_1^d; zero at coincidence."""
    x = lorentz_chi2_quarter(p_s, q_s)
    small = x < 1e-6
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = 4.0 * x * (1.0 - x / 3.0 + (8.0 / 45.0) * x * x)
    exact = 4.0 * (torch.arcsinh(torch.sqrt(x_safe)) ** 2)
    return torch.where(small, taylor, exact)


# ---------------------------------------------------------------------------
# Frozen CLIP ViT-B/16 Wrapper & Dataset Loaders
# ---------------------------------------------------------------------------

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
      - LayerScale (block.ls_2) preserved on every active block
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
        """Run stem + frozen pre-active blocks (B1..B4) under no_grad(). Output shape [197, B, 768]."""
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


@torch.no_grad()
def build_full_dev_hb4(wrapper: FrozenCLIPMLPWrapper, heads: dict, val_preprocess, device: torch.device) -> dict:
    """
    Load Full Dev excluding the 1 DTD Dev/Test MD5 duplicate image:
      DTDVal: 375 (376 minus 1 dup), CarsVal: 814, MNISTVal: 5000 -> 6,189 images.
    """
    data_loc = os.path.join(MERGING_FR_ROOT, "datasets")
    dtd_full = get_dataset("DTD", None, location=data_loc, batch_size=64, num_workers=0)
    dtd_test_md5 = {file_md5(p) for p, _ in dtd_full.test_dataset.samples}
    dtd_train_samples = dtd_full.train_dataset.samples

    val_ds = load_val_datasets(val_preprocess, TASKS_3, batch_size=128, num_workers=2)
    hb4_parts, lbl_list, slices = [], [], []
    dtd_excluded_dups = []
    offset = 0
    for task in TASKS_3:
        ds = val_ds[task].test_dataset
        n_tot = len(ds)
        keep_indices = []
        for ii in range(n_tot):
            if task == "DTD":
                orig_idx = ds.indices[ii]
                src_path = dtd_train_samples[orig_idx][0]
                md5 = file_md5(src_path)
                if md5 in dtd_test_md5:
                    dtd_excluded_dups.append({"dev_pos": ii, "orig_train_idx": int(orig_idx), "file": os.path.basename(src_path), "md5": md5})
                    continue
            keep_indices.append(ii)

        if task == "DTD":
            assert len(dtd_excluded_dups) == 1, f"Expected 1 DTD Dev/Test dup, found {len(dtd_excluded_dups)}"
            assert len(keep_indices) == 375, f"Expected 375 DTD Dev images, got {len(keep_indices)}"

        sub_ds = torch.utils.data.Subset(ds, keep_indices)
        loader = torch.utils.data.DataLoader(sub_ds, batch_size=256, shuffle=False, num_workers=4)
        lbls, hb4s = [], []
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                b_img, b_lbl = batch[0].to(device), batch[1].long().to(device)
            else:
                b_img, b_lbl = batch["images"].to(device), batch["labels"].long().to(device)
            hb4s.append(wrapper.extract_b4(b_img, use_bf16=True))
            lbls.append(b_lbl)
        hb4_t = torch.cat(hb4s, dim=1).to(torch.bfloat16)
        hb4_parts.append(hb4_t)
        lbl_list.append(torch.cat(lbls, dim=0))
        slices.append((offset, offset + len(keep_indices)))
        offset += len(keep_indices)
    hb4_all = torch.cat(hb4_parts, dim=1)  # [197, 6189, 768] BF16
    return {
        "heads": [heads[t] for t in TASKS_3],
        "hb4_all": hb4_all,
        "lbl_list": lbl_list,
        "slices": slices,
        "n_per_task": [s1 - s0 for s0, s1 in slices],
        "dtd_excluded_dups": dtd_excluded_dups,
    }
