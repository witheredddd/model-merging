"""Shared Stage I CLIP execution and evaluation routines from the v1.1 trainer."""

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

parent = Path(__file__).resolve().parent.parent
for name in ("mhron_v60", "mhron_v70"):
    path = str(parent / name)
    if Path(path).is_dir() and path not in sys.path:
        sys.path.insert(0, path)

from mhron60_common import (
    DEFAULT_BLOCKS, TASKS_3, FrozenCLIPMLPWrapper, disable_tf32,
    load_clip_and_heads, load_val_datasets, sha256_file,
)
from data_pipeline_v71 import build_or_load_probe_b4_v71
from phase0_probe_ops import load_phase0_experts


def _cars_per_class_stats(logits_cars: torch.Tensor, labels_cars: torch.Tensor) -> dict:
    preds = logits_cars.argmax(dim=-1).cpu().numpy()
    lbls = labels_cars.cpu().numpy()
    cls_ids = np.unique(lbls)
    accs = np.array([100.0 * float((preds[lbls == c] == c).mean()) for c in cls_ids], dtype=np.float64)
    return {
        "n_classes": int(cls_ids.size),
        "mean_class_acc_pp": round(float(accs.mean()), 3),
        "std_class_acc_pp": round(float(accs.std()), 3),
        "median_class_acc_pp": round(float(np.median(accs)), 3),
        "p10_class_acc_pp": round(float(np.percentile(accs, 10)), 3),
        "p90_class_acc_pp": round(float(np.percentile(accs, 90)), 3),
        "min_class_acc_pp": round(float(accs.min()), 3),
        "frac_classes_ge_80": round(float((accs >= 80.0).mean()), 4),
        "n_classes_zero_acc": int((accs < 1e-6).sum()),
    }



@torch.no_grad()
def forward_to_block_ln2_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    hb4: torch.Tensor,
    experts: Dict[str, object],
    ctx_task_idx: Optional[int],
    target_glob_l: int,
) -> torch.Tensor:
    """Propagate hb4 [197, B, 768] in strict FP32 through CLIP blocks 0..(target_glob_l-1) and return target ln_2 [B, 197, 768]."""
    dev = hb4.device
    v = wrapper.visual
    blocks = wrapper.block_indices
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x = hb4.float()
        for l in range(target_glob_l):
            blk = v.transformer.resblocks[blocks[l]]
            mlp = blk.mlp
            x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
            h_l = blk.ln_2(x)
            if ctx_task_idx is None:
                y_l = blk.ls_2(mlp(h_l))
            else:
                w1 = mlp.c_fc.weight.float() + experts["dW1"][ctx_task_idx, l].float()
                b1 = mlp.c_fc.bias.float() + experts["db1"][ctx_task_idx, l].float()
                w2 = mlp.c_proj.weight.float() + experts["dW2"][ctx_task_idx, l].float()
                b2 = mlp.c_proj.bias.float() + experts["db2"][ctx_task_idx, l].float()
                y_l = blk.ls_2(F.linear(mlp.gelu(F.linear(h_l, w1, b1)), w2, b2))
            x = x + y_l
        blk_tgt = v.transformer.resblocks[blocks[target_glob_l]]
        x_mid = x + blk_tgt.ls_1(blk_tgt.attention(blk_tgt.ln_1(x)))
        h_ln2_tgt = blk_tgt.ln_2(x_mid)
        return h_ln2_tgt.permute(1, 0, 2).contiguous().float()



@torch.no_grad()
def compute_target_diff_fp32(
    wrapper: FrozenCLIPMLPWrapper,
    h_ln2: torch.Tensor,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
) -> torch.Tensor:
    """Exact FP32 differential MLP output delta_F = ls2 * (F_expert(h_ln2) - F_base(h_ln2))."""
    dev = h_ln2.device
    blk = wrapper.visual.transformer.resblocks[wrapper.block_indices[target_glob_l]]
    mlp = blk.mlp
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        h32 = h_ln2.float()
        u0 = F.linear(h32, mlp.c_fc.weight.float(), mlp.c_fc.bias.float())
        ut = F.linear(
            h32,
            mlp.c_fc.weight.float() + experts["dW1"][target_task_idx, target_glob_l].float(),
            mlp.c_fc.bias.float() + experts["db1"][target_task_idx, target_glob_l].float(),
        )
        y0 = F.linear(mlp.gelu(u0), mlp.c_proj.weight.float(), mlp.c_proj.bias.float())
        yt = F.linear(
            mlp.gelu(ut),
            mlp.c_proj.weight.float() + experts["dW2"][target_task_idx, target_glob_l].float(),
            mlp.c_proj.bias.float() + experts["db2"][target_task_idx, target_glob_l].float(),
        )
        return blk.ls_2(yt - y0).float()



@torch.no_grad()
def build_dev_fp32_cache(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    val_preprocess,
    experts: Dict[str, object],
    target_task_idx: int,
    target_glob_l: int,
    device: torch.device,
    bs: int = 32,
    max_imgs: Optional[int] = None,
) -> Dict[str, object]:
    """
    Extract pure end-to-end FP32 (use_bf16=False even for B1..B4) Real CLIP Dev caches up to target_glob_l,
    plus Native Expert reference logits. Enables fast exact canonical eval AND single-primitive intervention audit.
    """
    task = TASKS_3[target_task_idx]
    val_ds = load_val_datasets(val_preprocess, [task], batch_size=128, num_workers=2)
    ds = val_ds[task].test_dataset
    if max_imgs is not None and int(max_imgs) < len(ds):
        ds = torch.utils.data.Subset(ds, list(range(int(max_imgs))))
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)

    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    head_t = heads[task]

    x_mid_list, h_ln2_list, y_base_list, lg_nat_list, lbl_list = [], [], [], [], []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            if isinstance(batch, (tuple, list)):
                b_img, b_lbl = batch[0].to(device), batch[1].long().to(device)
            else:
                b_img, b_lbl = batch["images"].to(device), batch["labels"].long().to(device)
            lbl_list.append(b_lbl.cpu())
            x = wrapper.extract_b4(b_img.float(), use_bf16=False).float()

            for l in range(target_glob_l):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x)
                ut = F.linear(
                    h_l,
                    mlp.c_fc.weight.float() + dW1[target_task_idx, l].float(),
                    mlp.c_fc.bias.float() + db1[target_task_idx, l].float(),
                )
                yt = F.linear(
                    mlp.gelu(ut),
                    mlp.c_proj.weight.float() + dW2[target_task_idx, l].float(),
                    mlp.c_proj.bias.float() + db2[target_task_idx, l].float(),
                )
                x = x + blk.ls_2(yt).float()

            blk_t = v.transformer.resblocks[blocks[target_glob_l]]
            mlp_t = blk_t.mlp
            x_mid = x + blk_t.ls_1(blk_t.attention(blk_t.ln_1(x)))
            h_t = blk_t.ln_2(x_mid)
            u0 = F.linear(h_t, mlp_t.c_fc.weight.float(), mlp_t.c_fc.bias.float())
            y_base = blk_t.ls_2(F.linear(mlp_t.gelu(u0), mlp_t.c_proj.weight.float(), mlp_t.c_proj.bias.float())).float()

            x_mid_list.append(x_mid.permute(1, 0, 2).cpu())
            h_ln2_list.append(h_t.permute(1, 0, 2).cpu())
            y_base_list.append(y_base.permute(1, 0, 2).cpu())

            # Continue native expert through remaining blocks
            ut = F.linear(
                h_t,
                mlp_t.c_fc.weight.float() + dW1[target_task_idx, target_glob_l].float(),
                mlp_t.c_fc.bias.float() + db1[target_task_idx, target_glob_l].float(),
            )
            yt = F.linear(
                mlp_t.gelu(ut),
                mlp_t.c_proj.weight.float() + dW2[target_task_idx, target_glob_l].float(),
                mlp_t.c_proj.bias.float() + db2[target_task_idx, target_glob_l].float(),
            )
            x = x_mid + blk_t.ls_2(yt).float()
            for l in range(target_glob_l + 1, len(blocks)):
                blk = v.transformer.resblocks[blocks[l]]
                mlp = blk.mlp
                x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                h_l = blk.ln_2(x)
                ut = F.linear(
                    h_l,
                    mlp.c_fc.weight.float() + dW1[target_task_idx, l].float(),
                    mlp.c_fc.bias.float() + db1[target_task_idx, l].float(),
                )
                yt = F.linear(
                    mlp.gelu(ut),
                    mlp.c_proj.weight.float() + dW2[target_task_idx, l].float(),
                    mlp.c_proj.bias.float() + db2[target_task_idx, l].float(),
                )
                x = x + blk.ls_2(yt).float()
            xf = x.permute(1, 0, 2)
            xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
            xf = v.ln_post(xf)
            if v.proj is not None:
                xf = xf @ v.proj.float()
            lg_nat_list.append(head_t(xf).cpu())

    lnat = torch.cat(lg_nat_list, dim=0)
    lbl = torch.cat(lbl_list, dim=0)
    return {
        "task": task,
        "block": f"B{blocks[target_glob_l] + 1}",
        "target_task_idx": target_task_idx,
        "target_glob_l": target_glob_l,
        "n_images": int(lbl.numel()),
        "x_mid": torch.cat(x_mid_list, dim=0),      # [N, 197, 768]
        "h_ln2": torch.cat(h_ln2_list, dim=0),      # [N, 197, 768]
        "y_base": torch.cat(y_base_list, dim=0),    # [N, 197, 768]
        "logits_native": lnat,
        "labels": lbl,
        "native_acc_pp": round(100.0 * float((lnat.argmax(dim=-1) == lbl).float().mean().item()), 3),
    }



@torch.no_grad()
def eval_clip_from_dev_cache(
    wrapper: FrozenCLIPMLPWrapper,
    heads: dict,
    experts: Dict[str, object],
    dev_cache: dict,
    model: torch.nn.Module,
    device: torch.device,
    bs: int = 32,
) -> Dict[str, object]:
    """Run strict FP32 Real CLIP evaluation from cached target-block states."""
    v = wrapper.visual
    blocks = wrapper.block_indices
    dW1, db1, dW2, db2 = experts["dW1"], experts["db1"], experts["dW2"], experts["db2"]
    t_idx = dev_cache["target_task_idx"]
    g_l = dev_cache["target_glob_l"]
    head_t = heads[dev_cache["task"]]
    N = int(dev_cache["labels"].numel())

    logits_tc = []
    model.eval()

    with torch.amp.autocast(device_type=device.type, enabled=False):
        for p0 in range(0, N, bs):
            p1 = min(N, p0 + bs)
            xm = dev_cache["x_mid"][p0:p1].to(device).permute(1, 0, 2).float()
            ht = dev_cache["h_ln2"][p0:p1].to(device).float()
            yb = dev_cache["y_base"][p0:p1].to(device).permute(1, 0, 2).float()

            df_t = model.forward(ht, include_bias=True)

            def _tail_logits(df_in: torch.Tensor) -> torch.Tensor:
                x = xm + yb + df_in.permute(1, 0, 2)
                for l in range(g_l + 1, len(blocks)):
                    blk = v.transformer.resblocks[blocks[l]]
                    mlp = blk.mlp
                    x = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x)
                    ut = F.linear(
                        h_l,
                        mlp.c_fc.weight.float() + dW1[t_idx, l].float(),
                        mlp.c_fc.bias.float() + db1[t_idx, l].float(),
                    )
                    yt = F.linear(
                        mlp.gelu(ut),
                        mlp.c_proj.weight.float() + dW2[t_idx, l].float(),
                        mlp.c_proj.bias.float() + db2[t_idx, l].float(),
                    )
                    x = x + blk.ls_2(yt).float()
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj.float()
                return head_t(xf).cpu()

            logits_tc.append(_tail_logits(df_t))
    ltc = torch.cat(logits_tc, dim=0)
    lnat = dev_cache["logits_native"]
    lbl = dev_cache["labels"]
    p_nat = F.softmax(lnat, dim=-1).clamp_min(1e-8)
    log_p_tc = F.log_softmax(ltc, dim=-1)
    kl_nat_tc = float((p_nat * (torch.log(p_nat) - log_p_tc)).sum(dim=-1).mean().item())
    agree_pct = 100.0 * float((ltc.argmax(dim=-1) == lnat.argmax(dim=-1)).float().mean().item())
    acc_nat = dev_cache["native_acc_pp"]
    acc_tc = round(100.0 * float((ltc.argmax(dim=-1) == lbl).float().mean().item()), 3)

    out = {
        "task": dev_cache["task"],
        "block": dev_cache["block"],
        "n_images": N,
        "strict_fp32_end_to_end": True,
        "native_acc_pp": acc_nat,
        "transcoder_acc_pp": acc_tc,
        "delta_pp": round(acc_tc - acc_nat, 4),
        "expert_prediction_agreement_pct": round(agree_pct, 3),
        "kl_native_to_transcoder": round(kl_nat_tc, 6),
    }
    if dev_cache["task"] == "Cars":
        out["cars196_native"] = _cars_per_class_stats(lnat, lbl)
        out["cars196_transcoder"] = _cars_per_class_stats(ltc, lbl)
    out["_logits_tc"] = ltc
    return out

