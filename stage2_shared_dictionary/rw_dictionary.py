"""Progressive Shared Native RW Dictionary & Binary Expert Masks (`stage2_shared_dictionary/rw_dictionary.py`).

Represents the multi-expert shared MLP primitive pool across B1..B12:
    D_l = {(r_{l,i}, b_{l,i}, w_{l,i})}_{i=1}^{M_l}
    F_{l,t}(h) = sum_{i=1}^{M_l} m_{l,t,i} * w_{l,i} * QuickGELU(r_{l,i}^T h + b_{l,i}) + c_{l,t}

Checkpoint format (`format_version = 2`) stores `271,725` active primitives across 8 tasks
in `shared_dictionary_8tasks.pt`.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import CLIPVisionModel

from core.architecture import (
    LayerRW,
    assemble_mlp_output,
    atomic_torch_save,
    extract_rw_bank,
    get_vision_encoder_layers,
    writeback_rw_to_mlp_module_,
)


@dataclass
class LayerParamOverride:
    """Scoped trainable RW slice for ONLY the primitives involved in an optional `joint_rw` trial."""

    involved_ids: torch.Tensor  # [K_l] int64 indices in [0, M_l)
    r_sub: nn.Parameter         # [K_l, 768]
    b1_sub: nn.Parameter        # [K_l]
    w_sub: nn.Parameter         # [K_l, 768]


class LayerSharedRWDictionary(nn.Module):
    """Single-layer native RW dictionary `D_l` with binary task masks `m_{l,t}` and biases `c_{l,t}`."""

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
        cls,
        init_rw: LayerRW,
        init_task_name: str,
        native_width: int = 3072,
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

    @property
    def capacity(self) -> int:
        return int(self.r.shape[0])

    @property
    def active_capacity(self) -> int:
        return int(self.mask_matrix.any(dim=0).sum().item())

    @property
    def reference_output_bias(self) -> torch.Tensor:
        """Task-free shared output bias `c_l^{ref} = mean_t c_{l,t}`."""
        return self.c_matrix.detach().mean(dim=0)

    def task_id(self, task_name: str) -> int:
        if task_name not in self.task_names:
            raise KeyError(f"Task '{task_name}' not registered (have {self.task_names})")
        return self.task_names.index(task_name)

    def active_indices_for_task(self, task_name: str) -> torch.Tensor:
        tid = self.task_id(task_name)
        return torch.nonzero(self.mask_matrix[tid], as_tuple=False).squeeze(-1)

    @torch.no_grad()
    def append_expert_(self, expert_rw: LayerRW, task_name: str) -> Tuple[int, int]:
        """Step 1 (Entry): Appends all 3,072 native RW primitives + output bias `c_{l,t}` of `task_name`."""
        if task_name in self.task_names:
            raise ValueError(f"Expert '{task_name}' is already registered")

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
        """Constructs a conflict-free trial mask releasing `source_private_ids` and activating `target_shared_ids`."""
        sh_list = [int(i) for i in target_shared_ids]
        pr_list = [int(j) for j in source_private_ids]
        if len(set(sh_list)) != len(sh_list):
            raise ValueError(f"Layer B{self.layer_idx + 1}: duplicate target_shared_ids collision detected")
        if len(set(pr_list)) != len(pr_list):
            raise ValueError(f"Layer B{self.layer_idx + 1}: duplicate source_private_ids detected")
        if not set(sh_list).isdisjoint(set(pr_list)):
            raise ValueError(f"Layer B{self.layer_idx + 1}: target_shared_ids overlaps with source_private_ids")
        if any(i < 0 or i >= self.capacity for i in sh_list + pr_list):
            raise IndexError(f"Layer B{self.layer_idx + 1}: trial primitive index out of bounds [0, {self.capacity})")

        tid = self.task_id(task_name)
        orig_row = self.mask_matrix[tid]
        if not bool(orig_row[pr_list].all().item()):
            raise ValueError(f"Layer B{self.layer_idx + 1}: released source group contains an inactive slot")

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
        """Commits an accepted sharing trial (mask switch + optional scoped RW update)."""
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
        """Removes temporary private slots whose reference count across all registered tasks dropped to 0."""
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
        """Differentiable forward pass assembling selected RW primitives (preserves autograd via out-of-place `index_copy`)."""
        tid = self.task_id(task_name)
        mask_row = self.mask_matrix[tid] if trial_mask_row is None else trial_mask_row
        idx = torch.nonzero(mask_row, as_tuple=False).squeeze(-1)

        r_eff = self.r.detach()
        b1_eff = self.b1.detach()
        w_eff = self.w.detach()
        if param_override is not None:
            inv = param_override.involved_ids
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
        self,
        task_name: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tid = self.task_id(task_name)
        idx = self.active_indices_for_task(task_name)
        k = int(idx.numel())
        if k > self.native_width:
            raise RuntimeError(f"Layer B{self.layer_idx + 1} task '{task_name}' selects {k} > {self.native_width}")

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
        """Writes task's active RW primitives (zero-padded if `< 3,072` due to multi-to-one collapse) into `CLIPMLP`."""
        r, b1, w, c_t = self._gather_padded_for_task(task_name)
        writeback_rw_to_mlp_module_(mlp_module, r, b1, w, c_t)


class _BoundDictionaryMLP(nn.Module):
    """Temporary differentiable proxy module bound onto `CLIPEncoderLayer.mlp`."""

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
    """12-layer Progressive Shared Native RW Dictionary (`format_version = 2` compatible)."""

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

    def save_checkpoint(self, path: Path | str, extra_info: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "format_version": self.CHECKPOINT_FORMAT_VERSION,
            "native_width": self.native_width,
            "registered_tasks": list(self.registered_tasks),
            "extra_info": extra_info or {},
            "layers": [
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
                for layer in self.layers
            ],
        }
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
        layers = [
            LayerSharedRWDictionary(
                layer_idx=int(ld["layer_idx"]),
                r=ld["r"],
                b1=ld["b1"],
                w=ld["w"],
                c_matrix=ld["c_matrix"],
                mask_matrix=ld["mask_matrix"],
                task_names=list(ld["task_names"]),
                origin_meta=list(ld["origin_meta"]),
                native_width=native_width,
            )
            for ld in raw["layers"]
        ]
        return cls(layers=layers, registered_tasks=list(raw["registered_tasks"]), native_width=native_width).to(map_location)

    @contextlib.contextmanager
    def bind_to_vision_model(
        self,
        vision_model: CLIPVisionModel,
        task_name: str,
        trial_masks: Optional[Dict[int, torch.Tensor]] = None,
        param_overrides: Optional[Dict[int, LayerParamOverride]] = None,
    ) -> Iterator[CLIPVisionModel]:
        """Temporarily attaches differentiable `_BoundDictionaryMLP` proxies to all encoder layers."""
        enc_layers = get_vision_encoder_layers(vision_model)
        orig_mlps = [enc.mlp for enc in enc_layers]
        try:
            for ell, enc in enumerate(enc_layers):
                enc.mlp = _BoundDictionaryMLP(
                    dict_layer=self.layers[ell],
                    task_name=task_name,
                    trial_mask_row=None if trial_masks is None else trial_masks.get(ell),
                    param_override=None if param_overrides is None else param_overrides.get(ell),
                )
            yield vision_model
        finally:
            for ell, enc in enumerate(enc_layers):
                enc.mlp = orig_mlps[ell]

    def affected_tasks_for_overrides(
        self,
        new_task: str,
        trial_masks: Dict[int, torch.Tensor],
        param_overrides: Dict[int, LayerParamOverride],
    ) -> List[str]:
        affected = {new_task}
        for t in self.registered_tasks:
            for ell, ov in param_overrides.items():
                layer = self.layers[ell]
                tid = layer.task_id(t)
                m_row = trial_masks[ell] if (t == new_task and ell in trial_masks) else layer.mask_matrix[tid]
                if bool(m_row.index_select(0, ov.involved_ids).any().item()):
                    affected.add(t)
                    break
        return [t for t in self.registered_tasks if t in affected]

    @torch.no_grad()
    def append_expert_(self, expert_vision: CLIPVisionModel, task_name: str) -> List[Tuple[int, int]]:
        if task_name in self.registered_tasks:
            raise ValueError(f"Task '{task_name}' is already registered")
        dev = self.layers[0].r.device
        bank = extract_rw_bank(expert_vision, device=dev, dtype=torch.float32)
        if len(bank) != len(self.layers):
            raise ValueError(f"Expert '{task_name}' has {len(bank)} MLP layers, expected {len(self.layers)}")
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
