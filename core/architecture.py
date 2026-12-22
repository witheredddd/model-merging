"""CLIP ViT-B/16 Architecture, MLP-Only Freeze Guarantees, Native RW Operators & Evaluation (`core/architecture.py`).

Consolidates model I/O, exact QuickGELU / Read-Write (RW) primitive math, 48-tensor MLP-only
parameter freezing, 151-tensor bit-exact non-MLP verification, and task evaluation into one
cohesive architecture module.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import ImageFile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import (
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    CLIPTextConfig,
    CLIPTokenizer,
    CLIPVisionConfig,
    CLIPVisionModel,
)

from .config import ProjectConfig, layer_label

ImageFile.LOAD_TRUNCATED_IMAGES = True

CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


TASK_PROMPT_TEMPLATES: Dict[str, Tuple[Callable[[str], str], ...]] = {
    "cars": (
        lambda c: f"a photo of a {c}.",
        lambda c: f"a photo of the {c}.",
        lambda c: f"a photo of my {c}.",
        lambda c: f"i love my {c}!",
        lambda c: f"a photo of my dirty {c}.",
        lambda c: f"a photo of my clean {c}.",
        lambda c: f"a photo of my new {c}.",
        lambda c: f"a photo of my old {c}.",
    ),
    "mnist": (lambda c: f'a photo of the number: "{c}".',),
    "dtd": (
        lambda c: f"a photo of a {c} texture.",
        lambda c: f"a photo of a {c} pattern.",
        lambda c: f"a photo of a {c} thing.",
        lambda c: f"a photo of a {c} object.",
        lambda c: f"a photo of the {c} texture.",
        lambda c: f"a photo of the {c} pattern.",
        lambda c: f"a photo of the {c} thing.",
        lambda c: f"a photo of the {c} object.",
    ),
    "eurosat": (
        lambda c: f"a centered satellite photo of {c}.",
        lambda c: f"a centered satellite photo of a {c}.",
        lambda c: f"a centered satellite photo of the {c}.",
    ),
    "gtsrb": (
        lambda c: f'a zoomed in photo of a "{c}" traffic sign.',
        lambda c: f'a centered photo of a "{c}" traffic sign.',
        lambda c: f'a close up photo of a "{c}" traffic sign.',
    ),
    "resisc45": (
        lambda c: f"satellite imagery of {c}.",
        lambda c: f"aerial imagery of {c}.",
        lambda c: f"satellite photo of {c}.",
        lambda c: f"aerial photo of {c}.",
        lambda c: f"satellite view of {c}.",
        lambda c: f"aerial view of {c}.",
        lambda c: f"satellite imagery of a {c}.",
        lambda c: f"aerial imagery of a {c}.",
        lambda c: f"satellite photo of a {c}.",
        lambda c: f"aerial photo of a {c}.",
        lambda c: f"satellite view of a {c}.",
        lambda c: f"aerial view of a {c}.",
        lambda c: f"satellite imagery of the {c}.",
        lambda c: f"aerial imagery of the {c}.",
        lambda c: f"satellite photo of the {c}.",
        lambda c: f"aerial photo of the {c}.",
        lambda c: f"satellite view of the {c}.",
        lambda c: f"aerial view of the {c}.",
    ),
    "sun397": (
        lambda c: f"a photo of a {c}.",
        lambda c: f"a photo of the {c}.",
    ),
    "svhn": (lambda c: f'a photo of the number: "{c}".',),
}


# --- 1. Precision, Atomic I/O & Exact QuickGELU ---

def configure_precision(disable_tf32: bool = True, seed: int = 42) -> None:
    """Sets deterministic RNG seeds and disables TF32 matmul rounding when requested."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")


def atomic_write_json(path: Path | str, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp.replace(p)


def atomic_torch_save(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def quick_gelu_exact(x: torch.Tensor) -> torch.Tensor:
    """Exact OpenAI CLIP QuickGELU: x * sigmoid(1.702 * x)."""
    return x * torch.sigmoid(1.702 * x)


def get_vision_encoder_layers(model: Any) -> Any:
    """Returns encoder layer list for both `CLIPVisionModel` and `CLIPVisionTransformer`."""
    inner = getattr(model, "vision_model", None)
    if inner is not None and hasattr(inner, "encoder"):
        return inner.encoder.layers
    return model.encoder.layers


def unwrap_hf_pooled_tensor(output: Any) -> torch.Tensor:
    """Safely extracts pooled feature tensor across HuggingFace `transformers` versions."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("text_embeds", "image_embeds", "pooler_output"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(output, (tuple, list)) and len(output) > 0:
        if len(output) > 1 and isinstance(output[1], torch.Tensor):
            return output[1]
        if isinstance(output[0], torch.Tensor):
            return output[0]
    raise TypeError(f"Cannot extract feature tensor from HuggingFace output type: {type(output)}")


@torch.no_grad()
def check_quick_gelu_vision_model(vision_model: CLIPVisionModel) -> Dict[str, Any]:
    """Measures activation deviation against QuickGELU(x) = x * sigmoid(1.702 * x) across all layers."""
    cfg_act = str(getattr(vision_model.config, "hidden_act", None))
    probe = torch.linspace(-3.0, 3.0, steps=33, dtype=torch.float32)
    expected = quick_gelu_exact(probe)
    per_layer_max_diff: Dict[str, float] = {}
    overall_max_diff = 0.0
    for ell, layer in enumerate(get_vision_encoder_layers(vision_model)):
        act_fn = layer.mlp.activation_fn
        probe_dev = probe.to(next(layer.parameters()).device)
        actual = act_fn(probe_dev).detach().float().cpu()
        max_diff = float((actual - expected).abs().max().item())
        per_layer_max_diff[layer_label(ell)] = max_diff
        overall_max_diff = max(overall_max_diff, max_diff)
    return {
        "config_hidden_act": cfg_act,
        "overall_max_abs_diff_vs_quick_gelu": overall_max_diff,
        "per_layer_max_abs_diff": per_layer_max_diff,
    }


# --- 2. Classifier Architecture & Strict 48-Tensor MLP-Only Freezing ---

class UnifiedCLIPClassifier(nn.Module):
    """CLIPVisionModel + frozen visual projection + frozen L2-normalized zero-shot classification head."""

    def __init__(
        self,
        vision_model: CLIPVisionModel,
        visual_projection_weight: torch.Tensor,
        zeroshot_head_weight: torch.Tensor,
        logit_scale: float = 100.0,
    ) -> None:
        super().__init__()
        self.vision_model = vision_model
        self.register_buffer(
            "visual_projection_weight",
            visual_projection_weight.detach().float().contiguous().clone(),
        )
        head_norm = F.normalize(zeroshot_head_weight.detach().float(), p=2, dim=-1).contiguous().clone()
        self.register_buffer("zeroshot_head_weight", head_norm)
        self.logit_scale = float(logit_scale)

    def forward_image_embeds(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.vision_model(pixel_values=pixel_values)
        pooled = unwrap_hf_pooled_tensor(outputs).float()
        projected = F.linear(pooled, self.visual_projection_weight)
        return F.normalize(projected, p=2, dim=-1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeds = self.forward_image_embeds(pixel_values)
        return self.logit_scale * F.linear(embeds, self.zeroshot_head_weight)


def configure_mlp_only_trainable_(classifier: UnifiedCLIPClassifier) -> Dict[str, Any]:
    """Freezes all parameters except B1..B12 MLP `{fc1.weight, fc1.bias, fc2.weight, fc2.bias}`."""
    for p in classifier.parameters():
        p.requires_grad_(False)

    for layer in get_vision_encoder_layers(classifier.vision_model):
        for _sub_name, p in layer.mlp.named_parameters():
            p.requires_grad_(True)

    trainable_names = [n for n, p in classifier.named_parameters() if p.requires_grad]
    frozen_names = [n for n, p in classifier.named_parameters() if not p.requires_grad]
    non_mlp_trainable = [n for n in trainable_names if (".mlp.fc1." not in n and ".mlp.fc2." not in n)]

    trainable_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in classifier.parameters())
    return {
        "trainable_tensor_count": len(trainable_names),
        "frozen_tensor_count": len(frozen_names),
        "trainable_param_count": trainable_params,
        "frozen_param_count": total_params - trainable_params,
        "total_vision_param_count": total_params,
        "trainable_fraction": round(trainable_params / max(total_params, 1), 6),
        "non_mlp_leaked_tensors": non_mlp_trainable,
    }


def build_mlp_param_groups(
    classifier: UnifiedCLIPClassifier,
    weight_decay_2d: float = 0.1,
    weight_decay_bias: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Splits trainable MLP tensors into 2D weights (`wd_2d`) and 1D biases (`wd_bias`)."""
    w_params: List[torch.nn.Parameter] = []
    b_params: List[torch.nn.Parameter] = []
    for name, p in classifier.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and name.endswith(".weight"):
            w_params.append(p)
        else:
            b_params.append(p)
    groups = [
        {"params": w_params, "weight_decay": float(weight_decay_2d)},
        {"params": b_params, "weight_decay": float(weight_decay_bias)},
    ]
    return groups, {"weight_tensors_wd": len(w_params), "bias_tensors_wd": len(b_params)}


@torch.no_grad()
def check_non_mlp_identical_to_base(
    expert_vision: CLIPVisionModel,
    base_vision: CLIPVisionModel,
) -> Dict[str, Any]:
    """Verifies bit-for-bit identity (`diff == 0.0`) on all 151 non-MLP parameters vs `base_vision`."""
    base_sd = dict(base_vision.named_parameters())
    exp_sd = dict(expert_vision.named_parameters())

    non_mlp_changed: Dict[str, float] = {}
    mlp_changed_count = 0
    non_mlp_total_count = 0

    for name, p0 in base_sd.items():
        pt = exp_sd[name]
        is_mlp = (".mlp.fc1." in name) or (".mlp.fc2." in name)
        diff = float((pt.detach().double().cpu() - p0.detach().double().cpu()).abs().max().item())
        if is_mlp:
            if diff > 0.0:
                mlp_changed_count += 1
        else:
            non_mlp_total_count += 1
            if diff > 0.0:
                non_mlp_changed[name] = diff

    return {
        "all_non_mlp_bit_identical": len(non_mlp_changed) == 0,
        "non_mlp_tensors_checked": non_mlp_total_count,
        "non_mlp_modified_tensors": non_mlp_changed,
        "mlp_modified_tensor_count": mlp_changed_count,
    }


# --- 3. Native Read-Write (RW) Primitive Operators & Student Model Conversion ---

@dataclass
class LayerRW:
    """Slot-major Read-Write (RW) snapshot of a single CLIP MLP block."""

    layer_idx: int
    r: torch.Tensor            # [K, 768]
    b1: torch.Tensor           # [K]
    w: torch.Tensor            # [K, 768] (columns of fc2.weight stored row-major)
    b2: torch.Tensor           # [768]
    w_norm_sq64: torch.Tensor  # [K] float64

    @property
    def label(self) -> str:
        return layer_label(self.layer_idx)

    @property
    def num_slots(self) -> int:
        return int(self.r.shape[0])

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "LayerRW":
        dt = dtype or self.r.dtype
        r_new = self.r.to(device=device, dtype=dt).clone()
        b1_new = self.b1.to(device=device, dtype=dt).clone()
        w_new = self.w.to(device=device, dtype=dt).clone()
        b2_new = self.b2.to(device=device, dtype=dt).clone()
        wn64 = (
            (w_new.double() * w_new.double()).sum(dim=-1)
            if self.w.dtype == torch.float64
            else self.w_norm_sq64.to(device=device, dtype=torch.float64).clone()
        )
        return LayerRW(self.layer_idx, r_new, b1_new, w_new, b2_new, wn64)


def assemble_mlp_output(
    h: torch.Tensor,
    r_sel: torch.Tensor,
    b1_sel: torch.Tensor,
    w_sel: torch.Tensor,
    c_ell: torch.Tensor,
) -> torch.Tensor:
    """Canonical RW forward pass: sum_i w_i * QuickGELU(r_i^T h + b_i) + c_l."""
    if r_sel.dtype != h.dtype and not torch.is_autocast_enabled():
        r_sel = r_sel.to(dtype=h.dtype)
        b1_sel = b1_sel.to(dtype=h.dtype)
        w_sel = w_sel.to(dtype=h.dtype)
        c_ell = c_ell.to(dtype=h.dtype)
    act = quick_gelu_exact(F.linear(h, r_sel, b1_sel))
    return F.linear(act, w_sel.t(), c_ell)


@torch.no_grad()
def writeback_rw_to_mlp_module_(
    mlp_module: nn.Module,
    r_sel: torch.Tensor,
    b1_sel: torch.Tensor,
    w_sel: torch.Tensor,
    c_ell: torch.Tensor,
) -> None:
    """Writes K selected RW primitives + output bias c_l directly into a native `CLIPMLP` module."""
    fc1, fc2 = mlp_module.fc1, mlp_module.fc2
    if r_sel.shape != fc1.weight.shape:
        raise ValueError(f"r_sel shape {r_sel.shape} != fc1.weight shape {fc1.weight.shape}")
    if w_sel.shape != (fc2.weight.shape[1], fc2.weight.shape[0]):
        raise ValueError(f"w_sel shape {w_sel.shape} incompatible with fc2.weight {fc2.weight.shape}")
    fc1.weight.copy_(r_sel.to(device=fc1.weight.device, dtype=fc1.weight.dtype))
    fc1.bias.copy_(b1_sel.to(device=fc1.bias.device, dtype=fc1.bias.dtype))
    fc2.weight.copy_(w_sel.t().contiguous().to(device=fc2.weight.device, dtype=fc2.weight.dtype))
    fc2.bias.copy_(c_ell.to(device=fc2.bias.device, dtype=fc2.bias.dtype))


@torch.no_grad()
def measure_assembled_vs_writeback_error(
    mlp_module: nn.Module,
    h_sample: torch.Tensor,
    r_sel: torch.Tensor,
    b1_sel: torch.Tensor,
    w_sel: torch.Tensor,
    c_ell: torch.Tensor,
) -> Dict[str, float]:
    """Measures exact numerical discrepancy between `assemble_mlp_output` and physical `CLIPMLP` forward."""
    mlp_copy = deepcopy(mlp_module).to(device=h_sample.device, dtype=h_sample.dtype).eval()
    writeback_rw_to_mlp_module_(mlp_copy, r_sel, b1_sel, w_sel, c_ell)
    y_assembled = assemble_mlp_output(
        h_sample,
        r_sel.to(device=h_sample.device, dtype=h_sample.dtype),
        b1_sel.to(device=h_sample.device, dtype=h_sample.dtype),
        w_sel.to(device=h_sample.device, dtype=h_sample.dtype),
        c_ell.to(device=h_sample.device, dtype=h_sample.dtype),
    )
    y_native = mlp_copy(h_sample)
    diff = y_assembled.double() - y_native.double()
    rel_l2 = float(diff.norm().item()) / max(float(y_native.double().norm().item()), 1e-15)
    max_abs = float(diff.abs().max().item())
    return {"rel_l2_err": rel_l2, "max_abs_err": max_abs}


@torch.no_grad()
def extract_rw_bank(
    vision_model: CLIPVisionModel,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> List[LayerRW]:
    """Extracts all layers' MLP weights into independent `.clone()`d slot-major `LayerRW` objects."""
    bank: List[LayerRW] = []
    for ell, layer in enumerate(get_vision_encoder_layers(vision_model)):
        fc1, fc2 = layer.mlp.fc1, layer.mlp.fc2
        dev = torch.device(device) if device is not None else fc1.weight.device
        w_orig64 = fc2.weight.detach().T.to(device=dev, dtype=torch.float64).contiguous()
        w_norm_sq64 = (w_orig64 * w_orig64).sum(dim=-1).clone()
        r = fc1.weight.detach().to(device=dev, dtype=dtype).contiguous().clone()
        b1 = fc1.bias.detach().to(device=dev, dtype=dtype).contiguous().clone()
        w = w_orig64.to(dtype=dtype).contiguous().clone()
        b2 = fc2.bias.detach().to(device=dev, dtype=dtype).contiguous().clone()
        bank.append(LayerRW(ell, r, b1, w, b2, w_norm_sq64))
    return bank


@torch.no_grad()
def stream_mlp_inputs(
    vision_model: CLIPVisionModel,
    pixel_values: torch.Tensor,
    on_layer_input: Callable[[int, torch.Tensor], None],
) -> torch.Tensor:
    """Streams each layer's post-LN2 MLP input h_l [B, 197, 768] during forward execution."""
    handles = []
    try:
        for ell, layer in enumerate(get_vision_encoder_layers(vision_model)):
            handles.append(
                layer.layer_norm2.register_forward_hook(
                    lambda _m, _inp, out, idx=ell: on_layer_input(idx, out.detach())
                )
            )
        outputs = vision_model(pixel_values=pixel_values)
        return unwrap_hf_pooled_tensor(outputs).detach()
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def compute_functional_distance_stats(
    h_probe: torch.Tensor,
    r_left: torch.Tensor,
    b1_left: torch.Tensor,
    w_left: torch.Tensor,
    r_right: torch.Tensor,
    b1_right: torch.Tensor,
    w_right: torch.Tensor,
    compute_dtype: torch.dtype = torch.float32,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Computes [M_left, M_right] single-primitive functional distance without [N_tok, M_L, M_R, 768] outer products."""
    h_flat = h_probe.reshape(-1, h_probe.shape[-1]).to(dtype=compute_dtype)
    n_tok = max(int(h_flat.shape[0]), 1)

    rl = r_left.to(device=h_flat.device, dtype=compute_dtype)
    bl = b1_left.to(device=h_flat.device, dtype=compute_dtype)
    wl = w_left.to(device=h_flat.device, dtype=compute_dtype)
    rr = r_right.to(device=h_flat.device, dtype=compute_dtype)
    br = b1_right.to(device=h_flat.device, dtype=compute_dtype)
    wr = w_right.to(device=h_flat.device, dtype=compute_dtype)

    a_left = quick_gelu_exact(F.linear(h_flat, rl, bl))
    a_right = quick_gelu_exact(F.linear(h_flat, rr, br))

    e_left = (wl * wl).sum(dim=-1) * (a_left * a_left).mean(dim=0)
    e_right = (wr * wr).sum(dim=-1) * (a_right * a_right).mean(dim=0)

    cross_phi = (wl @ wr.t()) * ((a_left.t() @ a_right) / float(n_tok))
    mse_dist = (e_left[:, None] + e_right[None, :] - 2.0 * cross_phi).clamp_min(0.0)
    rel_dist = mse_dist / torch.maximum(e_left[:, None], e_right[None, :]).clamp_min(eps)
    func_cos = (cross_phi / torch.sqrt((e_left[:, None] * e_right[None, :]).clamp_min(eps * eps))).clamp(-1.0, 1.0)

    return {
        "energy_left": e_left.float(),
        "energy_right": e_right.float(),
        "mse_dist": mse_dist.float(),
        "rel_dist": rel_dist.float(),
        "func_cos": func_cos.float(),
    }


def build_student_vision_from_params(
    base_vision: CLIPVisionModel,
    layer_params: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> CLIPVisionModel:
    """Builds routing-free student `CLIPVisionModel` (`intermediate_size=K_l`, shared frozen `fc2.bias`)."""
    student = deepcopy(base_vision).to(device).float()
    for p in student.parameters():
        p.requires_grad_(False)
    s_layers = get_vision_encoder_layers(student)
    for ell, lp in enumerate(layer_params):
        k_l, d_m = int(lp["r"].shape[0]), int(lp["r"].shape[1])
        fc1 = nn.Linear(d_m, k_l, bias=True, device=device, dtype=torch.float32)
        fc2 = nn.Linear(k_l, d_m, bias=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            fc1.weight.copy_(lp["r"].to(device=device, dtype=torch.float32))
            fc1.bias.copy_(lp["b1"].to(device=device, dtype=torch.float32))
            fc2.weight.copy_(lp["w"].T.contiguous().to(device=device, dtype=torch.float32))
            fc2.bias.copy_(lp["b2"].to(device=device, dtype=torch.float32))
        fc2.bias.requires_grad_(False)
        s_layers[ell].mlp.fc1 = fc1
        s_layers[ell].mlp.fc2 = fc2
    return student


def extract_student_rw_cpu(student: CLIPVisionModel) -> List[Dict[str, torch.Tensor]]:
    out: List[Dict[str, torch.Tensor]] = []
    for layer in get_vision_encoder_layers(student):
        mlp = layer.mlp
        out.append({
            "r": mlp.fc1.weight.detach().cpu().clone(),
            "b1": mlp.fc1.bias.detach().cpu().clone(),
            "w": mlp.fc2.weight.detach().T.contiguous().cpu().clone(),
            "b2": mlp.fc2.bias.detach().cpu().clone(),
        })
    return out


# --- 4. Base Bundle, OpenAI CLIP Conversion & Zero-Shot Head Construction ---

@dataclass
class FrozenBaseBundle:
    """Loaded unified base vision model, frozen projection, image processor, and per-task zero-shot heads."""

    base_vision: CLIPVisionModel
    visual_projection_weight: torch.Tensor
    logit_scale: float
    image_processor: CLIPImageProcessor
    heads: Dict[str, torch.Tensor]
    class_names: Dict[str, List[str]]


def build_openai_clip_image_processor() -> CLIPImageProcessor:
    """Builds exact OpenAI CLIP ViT-B/16 deterministic processor without network access."""
    return CLIPImageProcessor(
        do_resize=True,
        size={"shortest_edge": 224},
        resample=3,
        do_center_crop=True,
        crop_size={"height": 224, "width": 224},
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=list(CLIP_MEAN),
        image_std=list(CLIP_STD),
        do_convert_rgb=True,
    )


def load_local_openai_clip_as_hf(ckpt_path: str | Path) -> CLIPModel:
    """Converts an OpenAI CLIP ViT-B/16 checkpoint (JIT or state_dict) 1-to-1 into HF `CLIPModel` (FP32)."""
    p = Path(ckpt_path)
    try:
        src_sd = torch.jit.load(str(p), map_location="cpu").state_dict()
    except Exception:
        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        src_sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw

    vis_cfg = CLIPVisionConfig(
        hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
        image_size=224, patch_size=16, num_channels=3, hidden_act="quick_gelu",
        layer_norm_eps=1e-5, projection_dim=512,
    )
    txt_cfg = CLIPTextConfig(
        vocab_size=int(src_sd["token_embedding.weight"].shape[0]),
        hidden_size=512, intermediate_size=2048, num_hidden_layers=12, num_attention_heads=8,
        max_position_embeddings=int(src_sd["positional_embedding"].shape[0]),
        hidden_act="quick_gelu", layer_norm_eps=1e-5, projection_dim=512, eos_token_id=49407,
    )
    clip_model = CLIPModel(CLIPConfig.from_text_vision_configs(txt_cfg, vis_cfg, projection_dim=512))

    hf_sd: Dict[str, torch.Tensor] = {
        "logit_scale": src_sd["logit_scale"].detach().float().clone(),
        "visual_projection.weight": src_sd["visual.proj"].detach().float().t().contiguous().clone(),
        "text_projection.weight": src_sd["text_projection"].detach().float().t().contiguous().clone(),
        "vision_model.embeddings.class_embedding": src_sd["visual.class_embedding"].detach().float().clone(),
        "vision_model.embeddings.position_embedding.weight": src_sd["visual.positional_embedding"].detach().float().clone(),
        "vision_model.embeddings.patch_embedding.weight": src_sd["visual.conv1.weight"].detach().float().clone(),
        "vision_model.pre_layrnorm.weight": src_sd["visual.ln_pre.weight"].detach().float().clone(),
        "vision_model.pre_layrnorm.bias": src_sd["visual.ln_pre.bias"].detach().float().clone(),
        "vision_model.post_layernorm.weight": src_sd["visual.ln_post.weight"].detach().float().clone(),
        "vision_model.post_layernorm.bias": src_sd["visual.ln_post.bias"].detach().float().clone(),
        "text_model.embeddings.token_embedding.weight": src_sd["token_embedding.weight"].detach().float().clone(),
        "text_model.embeddings.position_embedding.weight": src_sd["positional_embedding"].detach().float().clone(),
        "text_model.final_layer_norm.weight": src_sd["ln_final.weight"].detach().float().clone(),
        "text_model.final_layer_norm.bias": src_sd["ln_final.bias"].detach().float().clone(),
    }

    for i in range(12):
        for vp, hv in (
            (f"visual.transformer.resblocks.{i}.", f"vision_model.encoder.layers.{i}."),
            (f"transformer.resblocks.{i}.", f"text_model.encoder.layers.{i}."),
        ):
            hf_sd[hv + "layer_norm1.weight"] = src_sd[vp + "ln_1.weight"].detach().float().clone()
            hf_sd[hv + "layer_norm1.bias"] = src_sd[vp + "ln_1.bias"].detach().float().clone()
            hf_sd[hv + "layer_norm2.weight"] = src_sd[vp + "ln_2.weight"].detach().float().clone()
            hf_sd[hv + "layer_norm2.bias"] = src_sd[vp + "ln_2.bias"].detach().float().clone()
            qw, kw, vw = src_sd[vp + "attn.in_proj_weight"].detach().float().chunk(3, dim=0)
            qb, kb, vb = src_sd[vp + "attn.in_proj_bias"].detach().float().chunk(3, dim=0)
            hf_sd[hv + "self_attn.q_proj.weight"] = qw.contiguous().clone()
            hf_sd[hv + "self_attn.k_proj.weight"] = kw.contiguous().clone()
            hf_sd[hv + "self_attn.v_proj.weight"] = vw.contiguous().clone()
            hf_sd[hv + "self_attn.q_proj.bias"] = qb.contiguous().clone()
            hf_sd[hv + "self_attn.k_proj.bias"] = kb.contiguous().clone()
            hf_sd[hv + "self_attn.v_proj.bias"] = vb.contiguous().clone()
            hf_sd[hv + "self_attn.out_proj.weight"] = src_sd[vp + "attn.out_proj.weight"].detach().float().clone()
            hf_sd[hv + "self_attn.out_proj.bias"] = src_sd[vp + "attn.out_proj.bias"].detach().float().clone()
            hf_sd[hv + "mlp.fc1.weight"] = src_sd[vp + "mlp.c_fc.weight"].detach().float().clone()
            hf_sd[hv + "mlp.fc1.bias"] = src_sd[vp + "mlp.c_fc.bias"].detach().float().clone()
            hf_sd[hv + "mlp.fc2.weight"] = src_sd[vp + "mlp.c_proj.weight"].detach().float().clone()
            hf_sd[hv + "mlp.fc2.bias"] = src_sd[vp + "mlp.c_proj.bias"].detach().float().clone()

    cur_sd = clip_model.state_dict()
    for buf_key in ("vision_model.embeddings.position_ids", "text_model.embeddings.position_ids"):
        if buf_key in cur_sd and buf_key not in hf_sd:
            hf_sd[buf_key] = cur_sd[buf_key].clone()

    clip_model.load_state_dict(hf_sd, strict=True)
    return clip_model.float().eval()


@torch.no_grad()
def build_zeroshot_head(
    clip_model: CLIPModel,
    tokenizer: Any,
    class_names: Sequence[str],
    templates: Sequence[Callable[[str], str]],
    device: torch.device,
) -> torch.Tensor:
    """Constructs `[num_classes, 512]` L2-normalized zero-shot classification weights."""
    clip_model.eval().to(device)
    weights = []
    for cname in class_names:
        texts = [tmpl(cname) for tmpl in templates]
        tok = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
        raw_out = clip_model.get_text_features(**tok)
        text_embeds = F.normalize(unwrap_hf_pooled_tensor(raw_out).float(), p=2, dim=-1)
        mean_embed = F.normalize(text_embeds.mean(dim=0), p=2, dim=-1)
        weights.append(mean_embed.cpu())
    return torch.stack(weights, dim=0)


def load_trained_vision_checkpoint(
    path_or_repo: str | Path,
    base_vision_template: Optional[CLIPVisionModel] = None,
    cache_dir: str = "./hf_cache",
    device: str | torch.device = "cpu",
) -> CLIPVisionModel:
    """Loads a saved `CLIPVisionModel` directory, `.pt`/`.safetensors` file, or HF repo."""
    p = Path(path_or_repo)
    if p.exists() and p.is_file():
        if base_vision_template is None:
            raise ValueError(f"base_vision_template is required when loading raw state_dict file {p}")
        model = deepcopy(base_vision_template)
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(p))
        else:
            raw = torch.load(p, map_location="cpu", weights_only=True)
            sd = raw.get("vision_state_dict", raw.get("state_dict", raw))
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()

    src = str(p) if p.exists() else str(path_or_repo)
    return CLIPVisionModel.from_pretrained(src, cache_dir=cache_dir).to(device).eval()


def load_frozen_base_bundle(
    cfg: ProjectConfig,
    tasks: Sequence[str],
    device: str | torch.device = "cpu",
) -> FrozenBaseBundle:
    """Loads prepared `base_vision`, `frozen_projection.pt`, processor, and task zero-shot heads."""
    base_dir = cfg.base_vision_dir()
    proj_path = cfg.projection_path()
    proc_dir = cfg.image_processor_dir()

    if not base_dir.exists() or not proj_path.exists():
        raise FileNotFoundError(
            f"Base assets not found at {base_dir} / {proj_path}. Run `python main.py prepare-base` first."
        )

    base_vision = CLIPVisionModel.from_pretrained(str(base_dir)).to(device).eval()
    image_processor = (
        CLIPImageProcessor.from_pretrained(str(proc_dir))
        if proc_dir.exists()
        else build_openai_clip_image_processor()
    )
    proj_ck = torch.load(proj_path, map_location="cpu", weights_only=True)
    visual_proj_w = proj_ck["visual_projection_weight"].float()
    logit_scale = float(proj_ck["logit_scale"])

    heads: Dict[str, torch.Tensor] = {}
    class_names: Dict[str, List[str]] = {}
    for task in tasks:
        head_file = cfg.heads_path / f"{task}_zeroshot_head.pt"
        if not head_file.exists():
            raise FileNotFoundError(f"Zero-shot head missing for '{task}': {head_file}")
        h_ck = torch.load(head_file, map_location="cpu", weights_only=False)
        heads[task] = h_ck["zeroshot_head_weight"].float()
        class_names[task] = list(h_ck["class_names"])

    return FrozenBaseBundle(
        base_vision=base_vision,
        visual_projection_weight=visual_proj_w,
        logit_scale=logit_scale,
        image_processor=image_processor,
        heads=heads,
        class_names=class_names,
    )


# --- 5. Task Accuracy, Tensor Val Evaluation & Teacher Fidelity Metrics ---

@torch.no_grad()
def eval_tensor_dataset(
    classifier: UnifiedCLIPClassifier,
    pixels: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Fast in-RAM validation tensor evaluation returning exact sample count, accuracy, and CE."""
    classifier.eval()
    n = int(pixels.shape[0])
    total_correct = 0
    ce_sum = 0.0
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        x = pixels[i0:i1].to(device=device, dtype=torch.float32, non_blocking=True)
        y = labels[i0:i1].to(device=device, dtype=torch.long, non_blocking=True)
        logits = classifier(x)
        ce_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
        total_correct += int((logits.argmax(dim=-1) == y).sum().item())
    return {
        "num_samples": n,
        "num_correct": total_correct,
        "accuracy": round(total_correct / max(n, 1), 5),
        "cross_entropy": round(ce_sum / max(n, 1), 6),
    }


@torch.no_grad()
def evaluate_classifier_accuracy(
    classifier: UnifiedCLIPClassifier,
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device = torch.device("cpu"),
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates top-1 task accuracy and cross-entropy loss on any PyTorch `Dataset`."""
    classifier.eval().to(device)
    ds = Subset(dataset, list(range(max_samples))) if (max_samples and max_samples < len(dataset)) else dataset
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    correct, total, loss_sum = 0, 0, 0.0
    for pixels, labels in loader:
        pixels = pixels.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.long)
        logits = classifier(pixels)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total += int(labels.numel())

    return {
        "num_samples": total,
        "num_correct": correct,
        "accuracy": round(correct / max(total, 1), 5),
        "cross_entropy": round(loss_sum / max(total, 1), 6),
    }


@torch.no_grad()
def evaluate_teacher_fidelity(
    student_clf: UnifiedCLIPClassifier,
    teacher_clf: UnifiedCLIPClassifier,
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device = torch.device("cpu"),
    temperature: float = 1.0,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates student top-1 accuracy, teacher agreement, cosine alignment, and KL(teacher || student)."""
    student_clf.eval().to(device)
    teacher_clf.eval().to(device)
    ds = Subset(dataset, list(range(max_samples))) if (max_samples and max_samples < len(dataset)) else dataset
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    kl_sum, cos_sum = 0.0, 0.0
    agree_sum, stu_correct, tea_correct, total = 0, 0, 0, 0

    for pixels, labels in loader:
        pixels = pixels.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.long)
        stu_emb = student_clf.forward_image_embeds(pixels)
        tea_emb = teacher_clf.forward_image_embeds(pixels)

        stu_logits = student_clf.logit_scale * F.linear(stu_emb, student_clf.zeroshot_head_weight)
        tea_logits = teacher_clf.logit_scale * F.linear(tea_emb, teacher_clf.zeroshot_head_weight)

        p_tea = F.softmax(tea_logits / temperature, dim=-1)
        log_p_stu = F.log_softmax(stu_logits / temperature, dim=-1)
        kl_sum += float((F.kl_div(log_p_stu, p_tea, reduction="sum") * (temperature ** 2)).item())
        cos_sum += float((stu_emb * tea_emb).sum(dim=-1).sum().item())

        stu_pred = stu_logits.argmax(dim=-1)
        tea_pred = tea_logits.argmax(dim=-1)
        agree_sum += int((stu_pred == tea_pred).sum().item())
        stu_correct += int((stu_pred == labels).sum().item())
        tea_correct += int((tea_pred == labels).sum().item())
        total += int(labels.numel())

    denom = max(total, 1)
    return {
        "num_samples": total,
        "kl_teacher_to_student": round(kl_sum / denom, 6),
        "top1_agreement": round(agree_sum / denom, 5),
        "embed_cosine_mean": round(cos_sum / denom, 6),
        "student_accuracy": round(stu_correct / denom, 5),
        "teacher_accuracy": round(tea_correct / denom, 5),
        "accuracy_retention_diff": round((stu_correct - tea_correct) / denom, 5),
    }
