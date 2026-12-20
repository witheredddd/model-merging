"""Trainable Progressive Native RW Dictionary & Binary Selection Masks (`stage1_dictionary/dictionary.py`).

Implements the simplified 3-step native shared dictionary representation:
    D_l = {(r_{l, i}, b_{l, i}, w_{l, i})}_{i=1}^{M_l}
    F_{l, t}(h) = sum_{i=1}^{M_l} m_{l, t, i} * w_{l, i} * QuickGELU(r_{l, i}^T h + b_{l, i}) + c_{l, t}

Key guarantees:
1. Differentiable Forward Binding (`bind_to_vision_model` + `_BoundDictionaryMLP`):
   Temporarily swaps `CLIPEncoderLayer.mlp` with a differentiable module calling `forward_task`
   (out-of-place `index_copy` + `index_select` + `F.linear`), NEVER using `copy_()` or `.data` during
   training so gradients flow cleanly back to `LayerParamOverride(r_sub, b1_sub, w_sub)`. Physical
   `fc1 / fc2` parameter writeback occurs strictly after training (`writeback_task_to_vision_model_`).
2. Strict No-Conflict Mask Construction (`build_trial_mask_row`):
   Verifies upfront that (a) all released slots are unique and currently active in `task_name`,
   (b) target slots are unique and disjoint from the released slots, and (c) the resulting mask fits
   the native MLP. A shared group may have a different cardinality from the group it replaces.
3. Scoped Trial Overrides & Complete Dynamic-Shape Checkpoint I/O (`save_checkpoint` / `load_checkpoint`).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
from transformers import CLIPVisionModel

from ..common.model_io import get_vision_encoder_layers
from ..common.native_ops import (
    LayerRW,
    assemble_mlp_output,
    atomic_torch_save,
    extract_rw_bank,
    writeback_rw_to_mlp_module_,
)


@dataclass
class LayerParamOverride:
    """Scoped trainable RW slice for ONLY the primitives involved in a sharing trial."""

    involved_ids: torch.Tensor  # [K_l] int64 indices in [0, M_l)
    r_sub: nn.Parameter         # [K_l, 768]
    b1_sub: nn.Parameter        # [K_l]
    w_sub: nn.Parameter         # [K_l, 768]


class LayerSharedRWDictionary(nn.Module):
    """Single-layer native RW dictionary D_l with binary masks m_{l, t} and per-expert biases c_{l, t}."""

    def __init__(
        self,
        layer_idx: int,
        r: torch.Tensor,
        b1: torch.Tensor,
        w: torch.Tensor,
        c_matrix: torch.Tensor,
        mask_matrix: torch.Tensor,
        task_names: Sequence[str],
        origin_meta: Optional[Sequence[Dict[str, Any]]] = None,
        native_width: int = 3072,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.native_width = int(native_width)
        self.d_model = int(r.shape[1])

        self.r = nn.Parameter(r.float().contiguous().clone())                # [M_l, 768]
        self.b1 = nn.Parameter(b1.float().contiguous().clone())              # [M_l]
        self.w = nn.Parameter(w.float().contiguous().clone())                # [M_l, 768]
        self.c_matrix = nn.Parameter(c_matrix.float().contiguous().clone())  # [T_reg, 768]
        self.register_buffer("mask_matrix", mask_matrix.bool().contiguous().clone())  # [T_reg, M_l]

        self.task_names: List[str] = list(task_names)
        if origin_meta is not None:
            self.origin_meta: List[Dict[str, Any]] = [dict(x) for x in origin_meta]
        else:
            t0 = self.task_names[0] if self.task_names else "unknown"
            self.origin_meta = [{"source_task": t0, "orig_slot": i} for i in range(int(r.shape[0]))]

    @classmethod
    def from_first_expert(
        cls, init_rw: LayerRW, init_task_name: str, native_width: int = 3072
    ) -> "LayerSharedRWDictionary":
        cap = int(init_rw.num_slots)
        if cap > native_width:
            raise ValueError(f"Expert '{init_task_name}' selects {cap} > {native_width} native MLP slots")
        init_mask = torch.ones((1, cap), dtype=torch.bool, device=init_rw.r.device)
        meta = [{"source_task": init_task_name, "orig_slot": i} for i in range(cap)]
        return cls(
            layer_idx=init_rw.layer_idx,
            r=init_rw.r,
            b1=init_rw.b1,
            w=init_rw.w,
            c_matrix=init_rw.b2.unsqueeze(0),
            mask_matrix=init_mask,
            task_names=[init_task_name],
            origin_meta=meta,
            native_width=native_width,
        )

    def get_extra_state(self) -> Dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "native_width": self.native_width,
            "task_names": list(self.task_names),
            "origin_meta": list(self.origin_meta),
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        self.layer_idx = int(state["layer_idx"])
        self.native_width = int(state["native_width"])
        self.task_names = list(state["task_names"])
        self.origin_meta = list(state["origin_meta"])

    @property
    def capacity(self) -> int:
        return int(self.r.shape[0])

    @property
    def active_capacity(self) -> int:
        return int(self.mask_matrix.any(dim=0).sum().item())

    def task_id(self, task_name: str) -> int:
        if task_name not in self.task_names:
            raise KeyError(f"Task '{task_name}' not registered (have {self.task_names})")
        return self.task_names.index(task_name)

    def active_indices_for_task(self, task_name: str) -> torch.Tensor:
        tid = self.task_id(task_name)
        return torch.nonzero(self.mask_matrix[tid], as_tuple=False).squeeze(-1)

    @torch.no_grad()
    def append_expert_(self, expert_rw: LayerRW, task_name: str) -> Tuple[int, int]:
        """Step 1 (Entry): Appends all 3,072 native RW primitives + output bias c_{l, t} of `task_name`."""
        if task_name in self.task_names:
            raise ValueError(f"Expert '{task_name}' is already registered!")

        dev, dt = self.r.device, self.r.dtype
        old_cap = self.capacity
        k_new = expert_rw.num_slots
        new_cap = old_cap + k_new
        t_old = len(self.task_names)

        self.r = nn.Parameter(torch.cat([self.r.data, expert_rw.r.to(dev, dt).clone()], dim=0))
        self.b1 = nn.Parameter(torch.cat([self.b1.data, expert_rw.b1.to(dev, dt).clone()], dim=0))
        self.w = nn.Parameter(torch.cat([self.w.data, expert_rw.w.to(dev, dt).clone()], dim=0))
        self.c_matrix = nn.Parameter(
            torch.cat([self.c_matrix.data, expert_rw.b2.to(dev, dt).clone().unsqueeze(0)], dim=0)
        )

        new_mask = torch.zeros((t_old + 1, new_cap), dtype=torch.bool, device=dev)
        new_mask[:t_old, :old_cap] = self.mask_matrix
        new_mask[t_old, old_cap:new_cap] = True
        self.register_buffer("mask_matrix", new_mask)

        self.task_names.append(task_name)
        for s in range(k_new):
            self.origin_meta.append({"source_task": task_name, "orig_slot": s})
        return old_cap, new_cap

    def build_trial_mask_row(
        self,
        task_name: str,
        target_shared_ids: Sequence[int],
        source_private_ids: Sequence[int],
    ) -> torch.Tensor:
        """Builds a trial mask by removing one group and taking the union with another."""
        sh_list = [int(i) for i in target_shared_ids]
        pr_list = [int(j) for j in source_private_ids]
        if len(set(sh_list)) != len(sh_list):
            raise ValueError(f"Layer B{self.layer_idx + 1}: duplicate target_shared_ids collision detected!")
        if len(set(pr_list)) != len(pr_list):
            raise ValueError(f"Layer B{self.layer_idx + 1}: duplicate source_private_ids detected!")
        if not set(sh_list).isdisjoint(set(pr_list)):
            raise ValueError(f"Layer B{self.layer_idx + 1}: target_shared_ids overlaps with source_private_ids!")
        if any(i < 0 or i >= self.capacity for i in sh_list + pr_list):
            raise IndexError(f"Layer B{self.layer_idx + 1}: trial primitive index outside the dictionary")

        tid = self.task_id(task_name)
        orig_row = self.mask_matrix[tid]
        if not bool(orig_row[pr_list].all().item()):
            raise ValueError(f"Layer B{self.layer_idx + 1}: released group contains an inactive slot")

        trial_row = orig_row.clone()
        trial_row[pr_list] = False
        trial_row[sh_list] = True

        new_count = int(trial_row.sum().item())
        if new_count > self.native_width:
            raise ValueError(f"Layer B{self.layer_idx + 1}: trial selects {new_count} > {self.native_width} primitives")
        return trial_row

    def make_param_override(self, involved_ids: Sequence[int]) -> LayerParamOverride:
        """Creates isolated trainable RW leaf tensors ONLY for `involved_ids`."""
        uniq = sorted(set(int(i) for i in involved_ids))
        idx = torch.tensor(uniq, dtype=torch.long, device=self.r.device)
        return LayerParamOverride(
            involved_ids=idx,
            r_sub=nn.Parameter(self.r.detach().index_select(0, idx).clone()),
            b1_sub=nn.Parameter(self.b1.detach().index_select(0, idx).clone()),
            w_sub=nn.Parameter(self.w.detach().index_select(0, idx).clone()),
        )

    @torch.no_grad()
    def commit_trial_(
        self,
        task_name: str,
        trial_mask_row: torch.Tensor,
        param_override: Optional[LayerParamOverride] = None,
    ) -> None:
        """Step 3 (Accept): Commits validated mask switch and locally tuned RW slice into the dictionary."""
        tid = self.task_id(task_name)
        if int(trial_mask_row.sum().item()) > self.native_width:
            raise RuntimeError(f"Cannot commit mask > {self.native_width} primitives")
        if param_override is not None:
            idx = param_override.involved_ids
            self.r.data.index_copy_(0, idx, param_override.r_sub.detach())
            self.b1.data.index_copy_(0, idx, param_override.b1_sub.detach())
            self.w.data.index_copy_(0, idx, param_override.w_sub.detach())
        self.mask_matrix[tid].copy_(trial_mask_row.bool())

    @torch.no_grad()
    def prune_unreferenced_slots_(self) -> int:
        """Drops only zero-reference temporary copies (`sum_t m_{l, t, i} == 0`) replaced by accepted shares."""
        used = self.mask_matrix.any(dim=0)
        keep_ids = torch.nonzero(used, as_tuple=False).squeeze(-1)
        removed = self.capacity - int(keep_ids.numel())
        if removed == 0:
            return 0

        self.r = nn.Parameter(self.r.data.index_select(0, keep_ids).clone())
        self.b1 = nn.Parameter(self.b1.data.index_select(0, keep_ids).clone())
        self.w = nn.Parameter(self.w.data.index_select(0, keep_ids).clone())
        self.register_buffer("mask_matrix", self.mask_matrix.index_select(1, keep_ids).clone())
        self.origin_meta = [self.origin_meta[int(i)] for i in keep_ids.cpu().tolist()]
        return removed

    def forward_task(
        self,
        h: torch.Tensor,
        task_name: str,
        trial_mask_row: Optional[torch.Tensor] = None,
        param_override: Optional[LayerParamOverride] = None,
    ) -> torch.Tensor:
        """Differentiable forward pass assembling selected RW primitives without writing `.data` / `copy_()`."""
        tid = self.task_id(task_name)
        mask_row = self.mask_matrix[tid] if trial_mask_row is None else trial_mask_row
        idx = torch.nonzero(mask_row, as_tuple=False).squeeze(-1)

        r_eff = self.r.detach()
        b1_eff = self.b1.detach()
        w_eff = self.w.detach()
        if param_override is not None:
            inv = param_override.involved_ids
            # Out-of-place `index_copy` preserves autograd graph back to `(r_sub, b1_sub, w_sub)`!
            r_eff = r_eff.index_copy(0, inv, param_override.r_sub)
            b1_eff = b1_eff.index_copy(0, inv, param_override.b1_sub)
            w_eff = w_eff.index_copy(0, inv, param_override.w_sub)

        return assemble_mlp_output(
            h=h,
            r_sel=r_eff.index_select(0, idx),
            b1_sel=b1_eff.index_select(0, idx),
            w_sel=w_eff.index_select(0, idx),
            c_ell=self.c_matrix[tid].detach(),
        )

    def _gather_padded_for_task(
        self, task_name: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tid = self.task_id(task_name)
        idx = self.active_indices_for_task(task_name)
        k = int(idx.numel())
        if k > self.native_width:
            raise RuntimeError(f"Layer B{self.layer_idx + 1} task '{task_name}' selects {k} > {self.native_width}!")

        r_act = self.r.detach().index_select(0, idx)
        b1_act = self.b1.detach().index_select(0, idx)
        w_act = self.w.detach().index_select(0, idx)
        c_t = self.c_matrix[tid].detach()

        if k == self.native_width:
            return r_act, b1_act, w_act, c_t

        pad = self.native_width - k
        z_r = torch.zeros((pad, self.d_model), dtype=r_act.dtype, device=r_act.device)
        z_b = torch.zeros((pad,), dtype=b1_act.dtype, device=b1_act.device)
        z_w = torch.zeros((pad, self.d_model), dtype=w_act.dtype, device=w_act.device)
        return (
            torch.cat([r_act, z_r], dim=0),
            torch.cat([b1_act, z_b], dim=0),
            torch.cat([w_act, z_w], dim=0),
            c_t,
        )

    @torch.no_grad()
    def writeback_task_to_mlp_(self, mlp_module: nn.Module, task_name: str) -> None:
        """Post-training physical parameter writeback into a standard 3,072-wide `CLIPMLP`."""
        r, b1, w, c_t = self._gather_padded_for_task(task_name)
        writeback_rw_to_mlp_module_(mlp_module, r, b1, w, c_t)


    @property
    def reference_output_bias(self) -> torch.Tensor:
        """Task-agnostic fixed output bias c_l^{ref} = mean_t c_{l, t} for unified Stage 2/3 combinations."""
        return self.c_matrix.detach().mean(dim=0)

    def forward_weighted_combination(self, h: torch.Tensor, gamma_row: torch.Tensor) -> torch.Tensor:
        """Evaluates weighted combination sum_{i: gamma_i > 0} (gamma_i * w_i) * QuickGELU(r_i^T h + b_i) + c_l^{ref}."""
        g_dev = gamma_row.to(device=self.r.device, dtype=torch.float32)
        idx = torch.nonzero(g_dev > 0.0, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        c_ref = self.reference_output_bias
        if k == 0:
            return c_ref.to(dtype=h.dtype).view(1, 1, -1).expand(h.shape[0], h.shape[1], -1)
        g_sel = g_dev.index_select(0, idx)
        r_sel = self.r.detach().index_select(0, idx)
        b1_sel = self.b1.detach().index_select(0, idx)
        w_scaled = g_sel.unsqueeze(-1) * self.w.detach().index_select(0, idx)
        return assemble_mlp_output(h=h, r_sel=r_sel, b1_sel=b1_sel, w_sel=w_scaled, c_ell=c_ref)

    @torch.no_grad()
    def writeback_weighted_combination_to_mlp_(self, mlp_module: nn.Module, gamma_row: torch.Tensor) -> None:
        """Physically writes <=3,072 strength-scaled primitives (w_i^{wb} = gamma_i * w_i) + c_l^{ref} into CLIPMLP."""
        g_dev = gamma_row.to(device=self.r.device, dtype=torch.float32)
        idx = torch.nonzero(g_dev > 0.0, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k > self.native_width:
            raise RuntimeError(f"Layer B{self.layer_idx + 1} weighted writeback has {k} > {self.native_width} primitives!")
        c_ref = self.reference_output_bias
        if k > 0:
            g_sel = g_dev.index_select(0, idx)
            r_act = self.r.detach().index_select(0, idx)
            b1_act = self.b1.detach().index_select(0, idx)
            w_act = g_sel.unsqueeze(-1) * self.w.detach().index_select(0, idx)
        else:
            r_act = torch.zeros((0, self.d_model), dtype=self.r.dtype, device=self.r.device)
            b1_act = torch.zeros((0,), dtype=self.b1.dtype, device=self.b1.device)
            w_act = torch.zeros((0, self.d_model), dtype=self.w.dtype, device=self.w.device)

        if k < self.native_width:
            pad = self.native_width - k
            r_act = torch.cat([r_act, torch.zeros((pad, self.d_model), dtype=r_act.dtype, device=r_act.device)], dim=0)
            b1_act = torch.cat([b1_act, torch.zeros((pad,), dtype=b1_act.dtype, device=b1_act.device)], dim=0)
            w_act = torch.cat([w_act, torch.zeros((pad, self.d_model), dtype=w_act.dtype, device=w_act.device)], dim=0)
        writeback_rw_to_mlp_module_(mlp_module, r_act, b1_act, w_act, c_ref)


class _BoundWeightedMLP(nn.Module):
    """MLP proxy for Stage 2/3 consistent reference skeleton with continuous strengths Gamma_S."""

    def __init__(self, dict_layer: LayerSharedRWDictionary, gamma_row: torch.Tensor) -> None:
        super().__init__()
        self.dict_layer = dict_layer
        self.gamma_row = gamma_row

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.dict_layer.forward_weighted_combination(hidden_states, self.gamma_row)


class _BoundDictionaryMLP(nn.Module):
    """Differentiable `nn.Module` proxy attached temporarily to `CLIPEncoderLayer.mlp` during forward/backward."""

    def __init__(
        self,
        dict_layer: LayerSharedRWDictionary,
        task_name: str,
        trial_mask_row: Optional[torch.Tensor] = None,
        param_override: Optional[LayerParamOverride] = None,
    ) -> None:
        super().__init__()
        self.dict_layer = dict_layer
        self.task_name = task_name
        self.trial_mask_row = trial_mask_row
        self.param_override = param_override

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.dict_layer.forward_task(
            hidden_states,
            self.task_name,
            trial_mask_row=self.trial_mask_row,
            param_override=self.param_override,
        )


class ProgressiveSharedDictionary(nn.Module):
    """12-layer Progressive Shared Native RW Dictionary with complete dynamic-shape checkpoint I/O."""

    CHECKPOINT_FORMAT_VERSION: int = 2

    def __init__(
        self,
        layers: Sequence[LayerSharedRWDictionary],
        registered_tasks: Sequence[str],
        native_width: int = 3072,
    ) -> None:
        super().__init__()
        self.native_width = int(native_width)
        self.registered_tasks: List[str] = list(registered_tasks)
        self.layers = nn.ModuleList(list(layers))

    @classmethod
    def from_first_expert(
        cls,
        first_expert_vision: CLIPVisionModel,
        first_task_name: str,
        native_width: int = 3072,
        device: Optional[torch.device | str] = None,
    ) -> "ProgressiveSharedDictionary":
        init_bank = extract_rw_bank(first_expert_vision, device=device, dtype=torch.float32)
        layers = [
            LayerSharedRWDictionary.from_first_expert(rw, first_task_name, native_width=native_width)
            for rw in init_bank
        ]
        return cls(layers=layers, registered_tasks=[first_task_name], native_width=native_width)

    def get_extra_state(self) -> Dict[str, Any]:
        return {
            "native_width": self.native_width,
            "registered_tasks": list(self.registered_tasks),
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        self.native_width = int(state["native_width"])
        self.registered_tasks = list(state["registered_tasks"])

    def save_checkpoint(self, path: Path | str, extra_info: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "format_version": self.CHECKPOINT_FORMAT_VERSION,
            "native_width": self.native_width,
            "registered_tasks": list(self.registered_tasks),
            "extra_info": extra_info or {},
            "layers": [],
        }
        for layer in self.layers:
            payload["layers"].append(
                {
                    "layer_idx": layer.layer_idx,
                    "r": layer.r.detach().cpu(),
                    "b1": layer.b1.detach().cpu(),
                    "w": layer.w.detach().cpu(),
                    "c_matrix": layer.c_matrix.detach().cpu(),
                    "mask_matrix": layer.mask_matrix.detach().cpu(),
                    "task_names": list(layer.task_names),
                    "origin_meta": list(layer.origin_meta),
                }
            )
        atomic_torch_save(path, payload)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        map_location: str | torch.device = "cpu",
    ) -> "ProgressiveSharedDictionary":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dictionary checkpoint not found: {p}")
        raw = torch.load(p, map_location="cpu", weights_only=False)
        if int(raw.get("format_version", 0)) != cls.CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"Unsupported dictionary checkpoint format_version in {p}")

        native_width = int(raw["native_width"])
        registered_tasks = list(raw["registered_tasks"])
        layers: List[LayerSharedRWDictionary] = []
        for l_data in raw["layers"]:
            layers.append(
                LayerSharedRWDictionary(
                    layer_idx=int(l_data["layer_idx"]),
                    r=l_data["r"],
                    b1=l_data["b1"],
                    w=l_data["w"],
                    c_matrix=l_data["c_matrix"],
                    mask_matrix=l_data["mask_matrix"],
                    task_names=list(l_data["task_names"]),
                    origin_meta=list(l_data["origin_meta"]),
                    native_width=native_width,
                )
            )
        obj = cls(layers=layers, registered_tasks=registered_tasks, native_width=native_width)
        return obj.to(map_location)

    @contextlib.contextmanager
    def bind_to_vision_model(
        self,
        vision_model: CLIPVisionModel,
        task_name: str,
        trial_masks: Optional[Dict[int, torch.Tensor]] = None,
        param_overrides: Optional[Dict[int, LayerParamOverride]] = None,
    ) -> Iterator[CLIPVisionModel]:
        """Temporarily attaches differentiable `_BoundDictionaryMLP` proxies to `vision_model` layers.

        Does NOT call `.copy_()` or mutate `.data` on `vision_model`; PyTorch autograd flows through
        all 12 encoder blocks directly back to `param_overrides[ell].{r_sub, b1_sub, w_sub}`, and the
        original `CLIPMLP` modules are restored cleanly on exit.
        """
        orig_mlps = [enc_layer.mlp for enc_layer in get_vision_encoder_layers(vision_model)]
        try:
            for ell, enc_layer in enumerate(get_vision_encoder_layers(vision_model)):
                enc_layer.mlp = _BoundDictionaryMLP(
                    dict_layer=self.layers[ell],
                    task_name=task_name,
                    trial_mask_row=None if trial_masks is None else trial_masks.get(ell),
                    param_override=None if param_overrides is None else param_overrides.get(ell),
                )
            yield vision_model
        finally:
            for ell, enc_layer in enumerate(get_vision_encoder_layers(vision_model)):
                enc_layer.mlp = orig_mlps[ell]

    @contextlib.contextmanager
    def bind_weighted_reference_skeleton(
        self,
        base_vision_model: CLIPVisionModel,
        weighted_rows_by_layer: Dict[int, torch.Tensor],
    ) -> Iterator[CLIPVisionModel]:
        """Consistent Reference Skeleton for Stage 2 & Stage 3:
        - Non-active layers (not in `weighted_rows_by_layer`) remain fixed to `base_vision_model`'s MLP.
        - Active layers use continuous strengths `gamma_row` (nonnegative strengths) and fixed `c_l^{ref}`.
        """
        orig_mlps = {ell: get_vision_encoder_layers(base_vision_model)[ell].mlp for ell in weighted_rows_by_layer}
        try:
            for ell, g_row in weighted_rows_by_layer.items():
                get_vision_encoder_layers(base_vision_model)[ell].mlp = _BoundWeightedMLP(self.layers[ell], g_row)
            yield base_vision_model
        finally:
            for ell, orig_m in orig_mlps.items():
                get_vision_encoder_layers(base_vision_model)[ell].mlp = orig_m

    @torch.no_grad()
    def writeback_weighted_reference_skeleton_(
        self,
        target_base_vision: CLIPVisionModel,
        weighted_rows_by_layer: Dict[int, torch.Tensor],
    ) -> CLIPVisionModel:
        """Physically writes strength-scaled primitives (w_i^{wb} = gamma_i * w_i) into native `CLIPMLP`."""
        for ell, g_row in weighted_rows_by_layer.items():
            self.layers[ell].writeback_weighted_combination_to_mlp_(
                get_vision_encoder_layers(target_base_vision)[ell].mlp, g_row
            )
        return target_base_vision

    def affected_tasks_for_overrides(
        self,
        new_task: str,
        trial_masks: Dict[int, torch.Tensor],
        param_overrides: Dict[int, LayerParamOverride],
    ) -> List[str]:
        affected = set()
        for t in self.registered_tasks:
            for ell, ov in param_overrides.items():
                layer = self.layers[ell]
                tid = layer.task_id(t)
                m_row = trial_masks[ell] if (t == new_task and ell in trial_masks) else layer.mask_matrix[tid]
                if bool(m_row.index_select(0, ov.involved_ids).any().item()):
                    affected.add(t)
                    break
        affected.add(new_task)
        return [t for t in self.registered_tasks if t in affected]

    @torch.no_grad()
    def append_expert_(self, expert_vision: CLIPVisionModel, task_name: str) -> List[Tuple[int, int]]:
        if task_name in self.registered_tasks:
            raise ValueError(f"Task '{task_name}' is already registered")
        dev = self.layers[0].r.device
        bank = extract_rw_bank(expert_vision, device=dev, dtype=torch.float32)
        if len(bank) != len(self.layers):
            raise ValueError(f"Expert '{task_name}' has {len(bank)} MLP layers, expected {len(self.layers)}")
        for layer, rw in zip(self.layers, bank):
            if rw.r.shape[1] != layer.d_model or rw.num_slots > layer.native_width:
                raise ValueError(f"Expert '{task_name}' layer B{layer.layer_idx + 1} does not fit the native MLP")
        ranges = [layer.append_expert_(rw, task_name) for layer, rw in zip(self.layers, bank)]
        self.registered_tasks.append(task_name)
        return ranges

    @torch.no_grad()
    def commit_trial_(
        self,
        task_name: str,
        trial_masks: Dict[int, torch.Tensor],
        param_overrides: Optional[Dict[int, LayerParamOverride]] = None,
    ) -> None:
        for ell, mask_row in trial_masks.items():
            ov = None if param_overrides is None else param_overrides.get(ell)
            self.layers[ell].commit_trial_(task_name, mask_row, ov)

    @torch.no_grad()
    def prune_all_unreferenced_slots_(self) -> Dict[str, int]:
        return {f"B{ell + 1}": layer.prune_unreferenced_slots_() for ell, layer in enumerate(self.layers)}

    @torch.no_grad()
    def writeback_task_to_vision_model_(self, target_vision: CLIPVisionModel, task_name: str) -> CLIPVisionModel:
        for ell, dict_layer in enumerate(self.layers):
            dict_layer.writeback_task_to_mlp_(get_vision_encoder_layers(target_vision)[ell].mlp, task_name)
        return target_vision

    def total_active_primitives(self) -> int:
        return sum(layer.active_capacity for layer in self.layers)

    def per_layer_active_capacities(self) -> Dict[str, int]:
        return {f"B{ell + 1}": layer.active_capacity for ell, layer in enumerate(self.layers)}

    def cross_task_reuse_summary(self) -> Dict[str, Any]:
        per_layer: Dict[str, Any] = {}
        for ell, layer in enumerate(self.layers):
            usage_counts = layer.mask_matrix.long().sum(dim=0)
            active_total = int((usage_counts >= 1).sum().item())
            shared_2plus = int((usage_counts >= 2).sum().item())
            shared_all = int((usage_counts == len(self.registered_tasks)).sum().item())
            per_layer[f"B{ell + 1}"] = {
                "active_dictionary_capacity_M_l": active_total,
                "shared_by_2_or_more_experts": shared_2plus,
                "shared_across_all_experts": shared_all,
                "shared_fraction_of_dictionary": round(shared_2plus / max(active_total, 1), 5),
                "per_expert_selected_counts": {
                    t: int(layer.mask_matrix[tid].sum().item()) for tid, t in enumerate(layer.task_names)
                },
            }
        return {
            "registered_tasks": list(self.registered_tasks),
            "total_dictionary_primitives_sum_M_l": self.total_active_primitives(),
            "per_layer": per_layer,
        }
