"""Unified CLIP Checkpoint I/O, Trained Expert Loading & Non-MLP Freeze Verification (`common/model_io.py`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
from transformers import (
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    CLIPTextConfig,
    CLIPTokenizer,
    CLIPVisionConfig,
    CLIPVisionModel,
)

from ..config import UnifiedExperimentConfig, layer_label
from .native_ops import quick_gelu_exact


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
    "mnist": (
        lambda c: f'a photo of the number: "{c}".',
    ),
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
    "svhn": (
        lambda c: f'a photo of the number: "{c}".',
    ),
}


def get_vision_encoder_layers(model: Any) -> Any:
    """Returns encoder layer list for both `CLIPVisionModel` and `CLIPVisionTransformer`."""
    inner = getattr(model, "vision_model", None)
    if inner is not None and hasattr(inner, "encoder"):
        return inner.encoder.layers
    return model.encoder.layers


def unwrap_hf_pooled_tensor(output: Any) -> torch.Tensor:
    """Safely extracts pooled tensor feature across older & newer `transformers` versions."""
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
    """Measures activation deviation against QuickGELU(x) = x * sigmoid(1.702 * x) across all 12 layers."""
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


class UnifiedCLIPClassifier(nn.Module):
    """Unified CLIP Vision Classifier combining CLIPVisionModel + frozen projection + zero-shot head."""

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
            "visual_projection_weight", visual_projection_weight.detach().float().contiguous().clone()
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
    """Freezes all parameters except B1-B12 MLP weights `{fc1.weight, fc1.bias, fc2.weight, fc2.bias}`."""
    for p in classifier.parameters():
        p.requires_grad_(False)

    for _ell, layer in enumerate(get_vision_encoder_layers(classifier.vision_model)):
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


@torch.no_grad()
def check_non_mlp_identical_to_base(
    expert_vision: CLIPVisionModel,
    base_vision: CLIPVisionModel,
) -> Dict[str, Any]:
    """Checks whether every non-MLP parameter (Embeddings, LNs, Self-Attention) is bit-for-bit
    identical to the unified base checkpoint.
    """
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


@dataclass
class FrozenBaseBundle:
    """Loaded unified base vision model, frozen projection, image processor, and per-task heads."""

    base_vision: CLIPVisionModel
    visual_projection_weight: torch.Tensor
    logit_scale: float
    image_processor: CLIPImageProcessor
    heads: Dict[str, torch.Tensor]
    class_names: Dict[str, List[str]]


def load_trained_vision_checkpoint(
    path_or_repo: str | Path,
    base_vision_template: CLIPVisionModel | None = None,
    cache_dir: str = "./hf_cache",
    device: str | torch.device = "cpu",
) -> CLIPVisionModel:
    """Loads an already-trained expert `CLIPVisionModel` from a directory, `.pt`/`.safetensors` file, or HF repo."""
    p = Path(path_or_repo)
    if p.exists() and p.is_file():
        if base_vision_template is None:
            raise ValueError(f"base_vision_template is required when loading raw state_dict file {p}")
        from copy import deepcopy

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
    cfg: UnifiedExperimentConfig,
    tasks: Sequence[str],
    device: str | torch.device = "cpu",
) -> FrozenBaseBundle:
    """Loads already-prepared base checkpoint, frozen visual projection, processor, and task zero-shot heads."""
    base_dir = cfg.resolve_base_vision_dir()
    proj_path = cfg.resolve_projection_path()
    proc_dir = cfg.checkpoints_path / "image_processor"

    if not base_dir.exists() or not proj_path.exists():
        raise FileNotFoundError(
            f"Prepared base assets not found at {base_dir} / {proj_path}. "
            "Run `python -m native_mlp.main prepare` first or pass `--base-ckpt` and `--proj-ckpt`."
        )

    base_vision = CLIPVisionModel.from_pretrained(str(base_dir)).to(device).eval()
    image_processor = CLIPImageProcessor.from_pretrained(
        str(proc_dir) if proc_dir.exists() else cfg.registry.base_model_id,
        cache_dir=cfg.registry.cache_dir,
    )
    proj_ck = torch.load(proj_path, map_location="cpu", weights_only=True)
    visual_proj_w = proj_ck["visual_projection_weight"].float()
    logit_scale = float(proj_ck["logit_scale"])

    heads: Dict[str, torch.Tensor] = {}
    class_names: Dict[str, List[str]] = {}
    for task in tasks:
        head_file = cfg.heads_path / f"{task}_zeroshot_head.pt"
        if not head_file.exists():
            raise FileNotFoundError(f"Zero-shot head missing for task '{task}': {head_file}")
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


@torch.no_grad()
def build_zeroshot_head(
    clip_model: CLIPModel,
    tokenizer: CLIPTokenizer,
    class_names: Sequence[str],
    templates: Sequence[Callable[[str], str]],
    device: torch.device,
) -> torch.Tensor:
    """Constructs [num_classes, 512] L2-normalized zero-shot classification weights."""
    clip_model.eval().to(device)
    weights = []
    for cname in class_names:
        texts = [tmpl(cname) for tmpl in templates]
        tok = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
        raw_out = clip_model.get_text_features(**tok)
        text_embeds = unwrap_hf_pooled_tensor(raw_out).float()
        text_embeds = F.normalize(text_embeds, p=2, dim=-1)
        mean_embed = F.normalize(text_embeds.mean(dim=0), p=2, dim=-1)
        weights.append(mean_embed.cpu())
    return torch.stack(weights, dim=0)


class HFImageClassificationDataset(Dataset):
    """Wraps a Hugging Face `datasets.Dataset` applying `CLIPImageProcessor` and RGB conversion."""

    def __init__(self, hf_split: Any, image_processor: CLIPImageProcessor) -> None:
        self.hf_split = hf_split
        self.image_processor = image_processor
        cols = set(hf_split.column_names)
        self.img_col = "image" if "image" in cols else ("img" if "img" in cols else next(iter(cols)))
        self.lbl_col = "label" if "label" in cols else "labels"

    def __len__(self) -> int:
        return len(self.hf_split)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        item = self.hf_split[int(idx)]
        pil_img = item[self.img_col]
        if hasattr(pil_img, "convert"):
            pil_img = pil_img.convert("RGB")
        pixel_values = self.image_processor(images=pil_img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel_values, int(item[self.lbl_col])


LOCAL_OPENAI_CLIP_PATH = Path("/root/autodl-tmp/merging-fr/models/pretrained/ViT-B-16.pt")
LOCAL_DATASETS_ROOT = Path("/root/autodl-tmp/merging-fr/datasets")


def build_openai_clip_image_processor() -> CLIPImageProcessor:
    """Builds exact OpenAI CLIP ViT-B/16 image processor without network download."""
    return CLIPImageProcessor(
        do_resize=True,
        size={"shortest_edge": 224},
        resample=3,
        do_center_crop=True,
        crop_size={"height": 224, "width": 224},
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
        do_convert_rgb=True,
    )


def load_local_openai_clip_as_hf(ckpt_path: str | Path = LOCAL_OPENAI_CLIP_PATH) -> CLIPModel:
    """Converts an OpenAI CLIP ViT-B/16 checkpoint (JIT or state_dict) 1-to-1 into HF `CLIPModel` (FP32)."""
    p = Path(ckpt_path)
    try:
        src_sd = torch.jit.load(str(p), map_location="cpu").state_dict()
    except Exception:
        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        src_sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw

    vis_cfg = CLIPVisionConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        image_size=224,
        patch_size=16,
        num_channels=3,
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        projection_dim=512,
    )
    txt_cfg = CLIPTextConfig(
        vocab_size=int(src_sd["token_embedding.weight"].shape[0]),
        hidden_size=512,
        intermediate_size=2048,
        num_hidden_layers=12,
        num_attention_heads=8,
        max_position_embeddings=int(src_sd["positional_embedding"].shape[0]),
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        projection_dim=512,
        eos_token_id=49407,
    )
    clip_cfg = CLIPConfig.from_text_vision_configs(txt_cfg, vis_cfg, projection_dim=512)
    clip_model = CLIPModel(clip_cfg)

    hf_sd: Dict[str, torch.Tensor] = {}
    hf_sd["logit_scale"] = src_sd["logit_scale"].detach().float().clone()
    hf_sd["visual_projection.weight"] = src_sd["visual.proj"].detach().float().t().contiguous().clone()
    hf_sd["text_projection.weight"] = src_sd["text_projection"].detach().float().t().contiguous().clone()

    hf_sd["vision_model.embeddings.class_embedding"] = src_sd["visual.class_embedding"].detach().float().clone()
    hf_sd["vision_model.embeddings.position_embedding.weight"] = src_sd["visual.positional_embedding"].detach().float().clone()
    hf_sd["vision_model.embeddings.patch_embedding.weight"] = src_sd["visual.conv1.weight"].detach().float().clone()
    hf_sd["vision_model.pre_layrnorm.weight"] = src_sd["visual.ln_pre.weight"].detach().float().clone()
    hf_sd["vision_model.pre_layrnorm.bias"] = src_sd["visual.ln_pre.bias"].detach().float().clone()
    hf_sd["vision_model.post_layernorm.weight"] = src_sd["visual.ln_post.weight"].detach().float().clone()
    hf_sd["vision_model.post_layernorm.bias"] = src_sd["visual.ln_post.bias"].detach().float().clone()

    hf_sd["text_model.embeddings.token_embedding.weight"] = src_sd["token_embedding.weight"].detach().float().clone()
    hf_sd["text_model.embeddings.position_embedding.weight"] = src_sd["positional_embedding"].detach().float().clone()
    hf_sd["text_model.final_layer_norm.weight"] = src_sd["ln_final.weight"].detach().float().clone()
    hf_sd["text_model.final_layer_norm.bias"] = src_sd["ln_final.bias"].detach().float().clone()

    for i in range(12):
        # Vision block
        vp = f"visual.transformer.resblocks.{i}."
        hv = f"vision_model.encoder.layers.{i}."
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

        # Text block
        tp = f"transformer.resblocks.{i}."
        ht = f"text_model.encoder.layers.{i}."
        hf_sd[ht + "layer_norm1.weight"] = src_sd[tp + "ln_1.weight"].detach().float().clone()
        hf_sd[ht + "layer_norm1.bias"] = src_sd[tp + "ln_1.bias"].detach().float().clone()
        hf_sd[ht + "layer_norm2.weight"] = src_sd[tp + "ln_2.weight"].detach().float().clone()
        hf_sd[ht + "layer_norm2.bias"] = src_sd[tp + "ln_2.bias"].detach().float().clone()
        tqw, tkw, tvw = src_sd[tp + "attn.in_proj_weight"].detach().float().chunk(3, dim=0)
        tqb, tkb, tvb = src_sd[tp + "attn.in_proj_bias"].detach().float().chunk(3, dim=0)
        hf_sd[ht + "self_attn.q_proj.weight"] = tqw.contiguous().clone()
        hf_sd[ht + "self_attn.k_proj.weight"] = tkw.contiguous().clone()
        hf_sd[ht + "self_attn.v_proj.weight"] = tvw.contiguous().clone()
        hf_sd[ht + "self_attn.q_proj.bias"] = tqb.contiguous().clone()
        hf_sd[ht + "self_attn.k_proj.bias"] = tkb.contiguous().clone()
        hf_sd[ht + "self_attn.v_proj.bias"] = tvb.contiguous().clone()
        hf_sd[ht + "self_attn.out_proj.weight"] = src_sd[tp + "attn.out_proj.weight"].detach().float().clone()
        hf_sd[ht + "self_attn.out_proj.bias"] = src_sd[tp + "attn.out_proj.bias"].detach().float().clone()
        hf_sd[ht + "mlp.fc1.weight"] = src_sd[tp + "mlp.c_fc.weight"].detach().float().clone()
        hf_sd[ht + "mlp.fc1.bias"] = src_sd[tp + "mlp.c_fc.bias"].detach().float().clone()
        hf_sd[ht + "mlp.fc2.weight"] = src_sd[tp + "mlp.c_proj.weight"].detach().float().clone()
        hf_sd[ht + "mlp.fc2.bias"] = src_sd[tp + "mlp.c_proj.bias"].detach().float().clone()

    # Handle non-persistent or registered position_ids buffers if present in model state_dict
    cur_sd = clip_model.state_dict()
    for buf_key in ("vision_model.embeddings.position_ids", "text_model.embeddings.position_ids"):
        if buf_key in cur_sd and buf_key not in hf_sd:
            hf_sd[buf_key] = cur_sd[buf_key].clone()

    clip_model.load_state_dict(hf_sd, strict=True)
    return clip_model.float().eval()


class TorchvisionCLIPDataset(Dataset):
    """Wraps a `torchvision` dataset applying `CLIPImageProcessor` and RGB conversion."""

    def __init__(self, tv_ds: Any, image_processor: CLIPImageProcessor) -> None:
        self.tv_ds = tv_ds
        self.image_processor = image_processor

    def __len__(self) -> int:
        return len(self.tv_ds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        from PIL import ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        pil_img, label = self.tv_ds[int(idx)]
        if hasattr(pil_img, "convert"):
            pil_img = pil_img.convert("RGB")
        pixel_values = self.image_processor(images=pil_img, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel_values, int(label)


GTSRB_CLASS_NAMES: List[str] = [
    "red and white circle 20 kph speed limit",
    "red and white circle 30 kph speed limit",
    "red and white circle 50 kph speed limit",
    "red and white circle 60 kph speed limit",
    "red and white circle 70 kph speed limit",
    "red and white circle 80 kph speed limit",
    "end / de-restriction of 80 kph speed limit",
    "red and white circle 100 kph speed limit",
    "red and white circle 120 kph speed limit",
    "red and white circle red car and black car no passing",
    "red and white circle red truck and black car no passing",
    "red and white triangle road intersection warning",
    "white and yellow diamond priority road",
    "red and white upside down triangle yield right-of-way",
    "stop",
    "empty red and white circle",
    "red and white circle no truck entry",
    "red circle with white horizonal stripe no entry",
    "red and white triangle with exclamation mark warning",
    "red and white triangle with black left curve approaching warning",
    "red and white triangle with black right curve approaching warning",
    "red and white triangle with black double curve approaching warning",
    "red and white triangle rough / bumpy road warning",
    "red and white triangle car skidding / slipping warning",
    "red and white triangle with merging / narrow lanes warning",
    "red and white triangle with person digging / construction / road work warning",
    "red and white triangle with traffic light approaching warning",
    "red and white triangle with person walking warning",
    "red and white triangle with child and person walking warning",
    "red and white triangle with bicyle warning",
    "red and white triangle with snowflake / ice warning",
    "red and white triangle with deer warning",
    "white circle with gray strike bar no speed limit",
    "blue circle with white right turn arrow mandatory",
    "blue circle with white left turn arrow mandatory",
    "blue circle with white forward arrow mandatory",
    "blue circle with white forward or right turn arrow mandatory",
    "blue circle with white forward or left turn arrow mandatory",
    "blue circle with white keep right arrow mandatory",
    "blue circle with white keep left arrow mandatory",
    "blue circle with white arrows indicating a traffic circle",
    "white circle with gray strike bar indicating no passing for cars has ended",
    "white circle with gray strike bar indicating no passing for trucks has ended",
]


class SampleListDataset(Dataset):
    """Lightweight (image_path, label) dataset returning `(PIL.Image, int)` when `image_processor` is None."""

    def __init__(self, samples: Sequence[Tuple[str, int]], image_processor: CLIPImageProcessor | None = None) -> None:
        self.samples = list(samples)
        self.image_processor = image_processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        path, label = self.samples[int(idx)]
        img = Image.open(path).convert("RGB")
        if self.image_processor is None:
            return img, int(label)
        px = self.image_processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        return px, int(label)


def load_gtsrb_raw_samples(split: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    import csv
    import os
    from torchvision.datasets.folder import make_dataset

    base = LOCAL_DATASETS_ROOT / "gtsrb"
    if split == "train":
        tr_dir = base / "GTSRB" / "Training"
        cls_dirs = sorted(e.name for e in os.scandir(tr_dir) if e.is_dir())
        samples = make_dataset(str(tr_dir), extensions=(".ppm",), class_to_idx={c: i for i, c in enumerate(cls_dirs)})
    else:
        te_dir = base / "GTSRB" / "Final_Test" / "Images"
        with open(base / "GT-final_test.csv", encoding="utf-8") as f:
            samples = [
                (str(te_dir / row["Filename"]), int(row["ClassId"]))
                for row in csv.DictReader(f, delimiter=";", skipinitialspace=True)
            ]
    return samples, list(GTSRB_CLASS_NAMES)


def load_resisc45_raw_samples(split: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    import os
    from torchvision.datasets import ImageFolder

    base = LOCAL_DATASETS_ROOT / "resisc45"
    full = ImageFolder(root=str(base / "NWPU-RESISC45"))
    with open(base / f"resisc45-{split}.txt", encoding="utf-8") as f:
        valid_fns = {ln.strip() for ln in f if ln.strip()}
    samples = [(p, int(lbl)) for p, lbl in full.samples if os.path.basename(p) in valid_fns]
    class_names = [c.replace("_", " ") for c in full.classes]
    return samples, class_names


def load_resisc45_val_split(image_processor: CLIPImageProcessor) -> TorchvisionCLIPDataset:
    """Loads official RESISC45 validation split (6,300 images, zero overlap with train or test)."""
    samples, _ = load_resisc45_raw_samples("val")
    return TorchvisionCLIPDataset(SampleListDataset(samples, None), image_processor)


def load_hf_task_splits(
    task: str,
    cfg: UnifiedExperimentConfig,
    image_processor: CLIPImageProcessor,
) -> Tuple[Dataset, Dataset, List[str]]:
    """Loads train & test splits and canonical class names for all 8 tasks (local datasets first)."""
    if task == "cars" and (LOCAL_DATASETS_ROOT / "stanford_cars").exists():
        from torchvision.datasets import StanfordCars

        train_tv = StanfordCars(root=str(LOCAL_DATASETS_ROOT), split="train", download=False)
        test_tv = StanfordCars(root=str(LOCAL_DATASETS_ROOT), split="test", download=False)
        class_names = [str(n) for n in train_tv.classes]
        return (
            TorchvisionCLIPDataset(train_tv, image_processor),
            TorchvisionCLIPDataset(test_tv, image_processor),
            class_names,
        )

    if task == "mnist" and (LOCAL_DATASETS_ROOT / "MNIST").exists():
        from torchvision.datasets import MNIST

        train_tv = MNIST(root=str(LOCAL_DATASETS_ROOT), train=True, download=False)
        test_tv = MNIST(root=str(LOCAL_DATASETS_ROOT), train=False, download=False)
        class_names = [str(i) for i in range(10)]
        return (
            TorchvisionCLIPDataset(train_tv, image_processor),
            TorchvisionCLIPDataset(test_tv, image_processor),
            class_names,
        )

    if task == "dtd" and (LOCAL_DATASETS_ROOT / "dtd" / "train").exists():
        from torchvision.datasets import ImageFolder

        train_tv = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "dtd" / "train"))
        test_tv = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "dtd" / "val"))
        idx_to_class = {v: k for k, v in train_tv.class_to_idx.items()}
        class_names = [idx_to_class[i].replace("_", " ") for i in range(len(idx_to_class))]
        return (
            TorchvisionCLIPDataset(train_tv, image_processor),
            TorchvisionCLIPDataset(test_tv, image_processor),
            class_names,
        )

    if task == "eurosat" and (LOCAL_DATASETS_ROOT / "EuroSAT_splits" / "train").exists():
        import re
        from torchvision.datasets import ImageFolder

        def _prettify_eurosat(cname: str) -> str:
            parts = re.findall(r"[A-Z](?:[a-z]+|[A-Z]*(?=[A-Z]|$))", cname)
            out = " ".join(p.lower() for p in parts)
            return out + " area" if out.endswith("al") else out

        ours_to_openai = {
            "annual crop": "annual crop land",
            "forest": "forest",
            "herbaceous vegetation": "brushland or shrubland",
            "highway": "highway or road",
            "industrial area": "industrial buildings or commercial buildings",
            "pasture": "pasture land",
            "permanent crop": "permanent crop land",
            "residential area": "residential buildings or homes or apartments",
            "river": "river",
            "sea lake": "lake or sea",
        }
        train_tv = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "EuroSAT_splits" / "train"))
        test_tv = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "EuroSAT_splits" / "test"))
        idx_to_class = {v: k for k, v in train_tv.class_to_idx.items()}
        class_names = [
            ours_to_openai[_prettify_eurosat(idx_to_class[i].replace("_", " "))]
            for i in range(len(idx_to_class))
        ]
        return (
            TorchvisionCLIPDataset(train_tv, image_processor),
            TorchvisionCLIPDataset(test_tv, image_processor),
            class_names,
        )

    if task == "gtsrb" and (LOCAL_DATASETS_ROOT / "gtsrb" / "GTSRB" / "Training").exists():
        tr_s, cnames = load_gtsrb_raw_samples("train")
        te_s, _ = load_gtsrb_raw_samples("test")
        return (
            SampleListDataset(tr_s, image_processor),
            SampleListDataset(te_s, image_processor),
            cnames,
        )

    if task == "resisc45" and (LOCAL_DATASETS_ROOT / "resisc45" / "NWPU-RESISC45").exists():
        tr_s, cnames = load_resisc45_raw_samples("train")
        te_s, _ = load_resisc45_raw_samples("test")
        return (
            SampleListDataset(tr_s, image_processor),
            SampleListDataset(te_s, image_processor),
            cnames,
        )

    if task == "sun397" and (LOCAL_DATASETS_ROOT / "sun397" / "train").exists():
        from torchvision.datasets import ImageFolder

        train_tv = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "sun397" / "train"))
        test_tv = ImageFolder(root=str(LOCAL_DATASETS_ROOT / "sun397" / "val"))
        idx_to_class = {v: k for k, v in train_tv.class_to_idx.items()}
        class_names = [idx_to_class[i][2:].replace("_", " ") for i in range(len(idx_to_class))]
        return (
            TorchvisionCLIPDataset(train_tv, image_processor),
            TorchvisionCLIPDataset(test_tv, image_processor),
            class_names,
        )

    if task == "svhn" and (LOCAL_DATASETS_ROOT / "svhn" / "train_32x32.mat").exists():
        from torchvision.datasets import SVHN

        train_tv = SVHN(root=str(LOCAL_DATASETS_ROOT / "svhn"), split="train", download=False)
        test_tv = SVHN(root=str(LOCAL_DATASETS_ROOT / "svhn"), split="test", download=False)
        class_names = [str(i) for i in range(10)]
        return (
            TorchvisionCLIPDataset(train_tv, image_processor),
            TorchvisionCLIPDataset(test_tv, image_processor),
            class_names,
        )

    from datasets import load_dataset

    ds_id = cfg.registry.hf_dataset_ids[task]
    ds = load_dataset(ds_id, cache_dir=cfg.registry.cache_dir)
    train_raw, test_raw = ds["train"], ds["test"]

    lbl_feat = train_raw.features["label"]
    if hasattr(lbl_feat, "names") and lbl_feat.names:
        class_names = [str(n) for n in lbl_feat.names]
    elif task == "mnist":
        class_names = [str(i) for i in range(10)]
    else:
        raise RuntimeError(f"Could not extract class names from dataset {ds_id}")

    return (
        HFImageClassificationDataset(train_raw, image_processor),
        HFImageClassificationDataset(test_raw, image_processor),
        class_names,
    )
