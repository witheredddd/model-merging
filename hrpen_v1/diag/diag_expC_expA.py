import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hrpen_net import HRPENNetwork
from vit_wrapper import FrozenCLIPViTWithDelta


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def eval_svhn_visual(visual: nn.Module, head: nn.Module, loader, device: torch.device, use_bf16: bool) -> Dict[str, float]:
    visual.eval()
    total_correct = 0
    total_loss = 0.0
    total_n = 0
    dtype_ctx = torch.bfloat16 if use_bf16 else torch.float32
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype_ctx, enabled=use_bf16):
                feats = visual(imgs if use_bf16 else imgs.float())
            logits = head(feats.float())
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


def run_adamw_scope(
    scope_name: str,
    block_indices: Tuple[int, ...],
    include_attn: bool,
    steps: int,
    base_visual: nn.Module,
    svhn_ds,
    head: nn.Module,
    device: torch.device,
    save_delta_path: Optional[str] = None,
) -> Dict:
    print(f"\n--- [Exp C] Running {scope_name} (blocks={block_indices}, attn={include_attn}, steps={steps}) ---")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    enc_t, _ = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    vis = enc_t.model.visual.to(device).float()
    for p in vis.parameters():
        p.requires_grad_(False)

    trainable = []
    for idx in block_indices:
        blk = vis.transformer.resblocks[idx]
        for p in [blk.mlp.c_fc.weight, blk.mlp.c_proj.weight]:
            p.requires_grad_(True)
            trainable.append(p)
        if include_attn:
            for p in [blk.attn.in_proj_weight, blk.attn.out_proj.weight]:
                p.requires_grad_(True)
                trainable.append(p)

    n_params = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    it = infinite_loader(svhn_ds.train_loader)

    history = []
    best_fp32_acc = -1.0
    t0 = time.time()

    for step in range(1, steps + 1):
        vis.train()
        imgs, labels = next(it)
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            feats = vis(imgs)
        logits = head(feats.float())
        loss = F.cross_entropy(logits.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
            ev_fp32 = eval_svhn_visual(vis, head, svhn_ds.test_loader, device, use_bf16=False)
            best_fp32_acc = max(best_fp32_acc, ev_fp32["acc"])
            history.append({"step": step, **ev_fp32})
            print(f"  [{scope_name}] step {step:4d}/{steps}: FP32 Val Acc={ev_fp32['acc']:.2f}%, CE={ev_fp32['ce']:.4f}")

    elapsed = time.time() - t0
    final_fp32 = history[-1]
    final_bf16 = eval_svhn_visual(vis, head, svhn_ds.test_loader, device, use_bf16=True)
    print(f"  [{scope_name}] Final BF16 Acc={final_bf16['acc']:.2f}%, CE={final_bf16['ce']:.4f} (elapsed={elapsed:.1f}s)")

    eta_mlp_b1_b12 = []
    eta_attn_b1_b12 = []
    dw1_list, dw2_list = [], []
    with torch.no_grad():
        for idx in range(12):
            orig_blk = base_visual.transformer.resblocks[idx]
            new_blk = vis.transformer.resblocks[idx]
            dw1 = new_blk.mlp.c_fc.weight.float() - orig_blk.mlp.c_fc.weight.float()
            dw2 = new_blk.mlp.c_proj.weight.float() - orig_blk.mlp.c_proj.weight.float()
            num = torch.sqrt((dw1 ** 2).sum() + (dw2 ** 2).sum())
            den = torch.sqrt((orig_blk.mlp.c_fc.weight.float() ** 2).sum() + (orig_blk.mlp.c_proj.weight.float() ** 2).sum())
            eta_mlp_b1_b12.append(round(float((num / den).item()), 5))
            if idx in block_indices:
                dw1_list.append(dw1.cpu())
                dw2_list.append(dw2.cpu())

            da_in = new_blk.attn.in_proj_weight.float() - orig_blk.attn.in_proj_weight.float()
            da_out = new_blk.attn.out_proj.weight.float() - orig_blk.attn.out_proj.weight.float()
            anum = torch.sqrt((da_in ** 2).sum() + (da_out ** 2).sum())
            aden = torch.sqrt((orig_blk.attn.in_proj_weight.float() ** 2).sum() + (orig_blk.attn.out_proj.weight.float() ** 2).sum())
            eta_attn_b1_b12.append(round(float((anum / aden).item()), 5))

    if save_delta_path is not None:
        torch.save(
            {
                "block_indices": block_indices,
                "dW1": torch.stack(dw1_list, dim=0),
                "dW2": torch.stack(dw2_list, dim=0),
            },
            save_delta_path,
        )

    del enc_t, vis, opt
    torch.cuda.empty_cache()

    return {
        "scope": scope_name,
        "block_indices": list(block_indices),
        "include_attn": include_attn,
        "steps": steps,
        "trainable_params": n_params,
        "elapsed_sec": elapsed,
        "best_fp32_acc": best_fp32_acc,
        "final_fp32": final_fp32,
        "final_bf16": final_bf16,
        "eta_mlp_b1_b12": eta_mlp_b1_b12,
        "eta_attn_b1_b12": eta_attn_b1_b12 if include_attn else None,
        "history_fp32": history,
    }


def make_12block_deltas(block_indices: Tuple[int, ...], dW1: torch.Tensor, dW2: torch.Tensor, device: torch.device):
    out1 = torch.zeros((12, 3072, 768), dtype=torch.float32, device=device)
    out2 = torch.zeros((12, 768, 3072), dtype=torch.float32, device=device)
    for slot, b_idx in enumerate(block_indices):
        out1[b_idx] = dW1[slot].to(device).float()
        out2[b_idx] = dW2[slot].to(device).float()
    return out1, out2


@torch.no_grad()
def run_causal_restoration(
    model_name: str,
    block_indices: Tuple[int, ...],
    dW1_12: torch.Tensor,
    dW2_12: torch.Tensor,
    wrapper12: FrozenCLIPViTWithDelta,
    head: nn.Module,
    val_loader,
    device: torch.device,
) -> Dict:
    print(f"\n--- [Exp A1] Causal Restoration on {model_name} ---")
    full_ev = evaluate_task(wrapper12, head, val_loader, device, dW1_12, dW2_12, use_bf16=False)
    print(f"  full          : Acc={full_ev['acc']:.2f}%, CE={full_ev['ce']:.4f}")

    def _eval_mask(keep_slots: List[int]) -> Dict[str, float]:
        m1 = torch.zeros_like(dW1_12)
        m2 = torch.zeros_like(dW2_12)
        for s in keep_slots:
            m1[s] = dW1_12[s]
            m2[s] = dW2_12[s]
        return evaluate_task(wrapper12, head, val_loader, device, m1, m2, use_bf16=False)

    segments = {}
    has_b1_b4 = any(b < 4 for b in block_indices)
    if has_b1_b4:
        segs = {
            "restore_B1_B4": [b for b in block_indices if b >= 4],
            "restore_B5_B8": [b for b in block_indices if not (4 <= b <= 7)],
            "restore_B9_B12": [b for b in block_indices if not (8 <= b <= 11)],
            "keep_only_B1_B4": [b for b in block_indices if b < 4],
            "keep_only_B5_B8": [b for b in block_indices if 4 <= b <= 7],
            "keep_only_B9_B12": [b for b in block_indices if 8 <= b <= 11],
        }
    else:
        segs = {
            "restore_B5_B8_keep_B9_B12": [b for b in block_indices if b >= 8],
            "restore_B9_B12_keep_B5_B8": [b for b in block_indices if b < 8],
        }

    for k, keep in segs.items():
        ev = _eval_mask(keep)
        ev["delta_acc"] = round(ev["acc"] - full_ev["acc"], 4)
        ev["delta_ce"] = round(ev["ce"] - full_ev["ce"], 4)
        segments[k] = ev
        print(f"  {k:28s}: Acc={ev['acc']:.2f}% ({ev['delta_acc']:+.2f} pp), CE={ev['ce']:.4f} ({ev['delta_ce']:+.4f})")

    single_restore = {}
    for b in block_indices:
        keep = [x for x in block_indices if x != b]
        ev = _eval_mask(keep)
        ev["delta_acc"] = round(ev["acc"] - full_ev["acc"], 4)
        ev["delta_ce"] = round(ev["ce"] - full_ev["ce"], 4)
        single_restore[f"B{b+1}"] = ev
        print(f"  restore_B{b+1:<2d}                  : Acc={ev['acc']:.2f}% ({ev['delta_acc']:+.2f} pp), CE={ev['ce']:.4f}")

    return {"full": full_ev, "segments": segments, "single_block_restore": single_restore}


@torch.no_grad()
def extract_block_features(
    visual: nn.Module,
    dW1_12: Optional[torch.Tensor],
    dW2_12: Optional[torch.Tensor],
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    n_tot = len(loader.dataset)
    cls_buf = torch.empty((n_tot, 12, 768), dtype=torch.float16)
    patch_buf = torch.empty((n_tot, 12, 768), dtype=torch.float16)
    final_buf = torch.empty((n_tot, 512), dtype=torch.float16)
    labels_buf = torch.empty((n_tot,), dtype=torch.long)

    offset = 0
    for imgs, labels in loader:
        bs = imgs.shape[0]
        x_in = imgs.to(device, non_blocking=True).float()
        x = visual.conv1(x_in)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.float() + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=torch.float32, device=device
        )
        x = torch.cat([cls_tok, x], dim=1)
        x = x + visual.positional_embedding.float()
        x = visual.patch_dropout(x)
        x = visual.ln_pre(x)
        x = x.permute(1, 0, 2)  # [L_tok, B, 768]

        for idx, block in enumerate(visual.transformer.resblocks):
            x = x + block.ls_1(block.attention(block.ln_1(x)))
            if dW1_12 is None:
                x = x + block.ls_2(block.mlp(block.ln_2(x)))
            else:
                mlp = block.mlp
                x_ln2 = block.ln_2(x)
                u = F.linear(x_ln2, mlp.c_fc.weight.float() + dW1_12[idx], mlp.c_fc.bias.float())
                h = mlp.gelu(u)
                y = F.linear(h, mlp.c_proj.weight.float() + dW2_12[idx], mlp.c_proj.bias.float())
                x = x + block.ls_2(y)

            cls_buf[offset : offset + bs, idx] = x[0].half().cpu()
            patch_buf[offset : offset + bs, idx] = x[1:].mean(dim=0).half().cpu()

        x_out = x.permute(1, 0, 2)
        pooled = x_out.mean(dim=1) if visual.global_average_pool else x_out[:, 0]
        pooled = visual.ln_post(pooled)
        if visual.proj is not None:
            pooled = pooled @ visual.proj.float()
        final_buf[offset : offset + bs] = pooled.half().cpu()
        labels_buf[offset : offset + bs] = labels.long()
        offset += bs

    return {"cls": cls_buf, "patch": patch_buf, "final_512": final_buf, "labels": labels_buf}


def train_linear_probe(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(42)
    x_tr_g = x_tr.to(device).float()
    x_va_g = x_va.to(device).float()
    y_tr_g = y_tr.to(device)
    y_va_g = y_va.to(device)

    mean = x_tr_g.mean(dim=0, keepdim=True)
    std = x_tr_g.std(dim=0, keepdim=True).clamp_min(1e-5)
    x_tr_n = (x_tr_g - mean) / std
    x_va_n = (x_va_g - mean) / std

    clf = nn.Linear(x_tr_n.shape[1], 10).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400)
    for _ in range(400):
        opt.zero_grad(set_to_none=True)
        logits = clf(x_tr_n)
        loss = F.cross_entropy(logits, y_tr_g)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        val_logits = clf(x_va_n)
        val_ce = float(F.cross_entropy(val_logits, y_va_g).item())
        val_acc = float((val_logits.argmax(dim=-1) == y_va_g).float().mean().item() * 100.0)
    return {"acc": round(val_acc, 4), "ce": round(val_ce, 4)}


def run_layer_probes(
    model_name: str,
    visual: nn.Module,
    dW1_12: Optional[torch.Tensor],
    dW2_12: Optional[torch.Tensor],
    probe_tr_loader: DataLoader,
    probe_va_loader: DataLoader,
    device: torch.device,
) -> Dict:
    print(f"\n--- [Exp A2] Linear Probe Spectrum for {model_name} ---")
    tr = extract_block_features(visual, dW1_12, dW2_12, probe_tr_loader, device)
    va = extract_block_features(visual, dW1_12, dW2_12, probe_va_loader, device)

    cls_res, patch_res = {}, {}
    for idx in range(12):
        bname = f"B{idx+1}"
        cls_res[bname] = train_linear_probe(tr["cls"][:, idx], tr["labels"], va["cls"][:, idx], va["labels"], device)
        patch_res[bname] = train_linear_probe(tr["patch"][:, idx], tr["labels"], va["patch"][:, idx], va["labels"], device)
    final_res = train_linear_probe(tr["final_512"], tr["labels"], va["final_512"], va["labels"], device)

    cls_str = " ".join(f"B{i+1}:{cls_res[f'B{i+1}']['acc']:.1f}" for i in range(12))
    pat_str = " ".join(f"B{i+1}:{patch_res[f'B{i+1}']['acc']:.1f}" for i in range(12))
    print(f"  CLS       : {cls_str} | final512:{final_res['acc']:.2f}%")
    print(f"  MeanPatch : {pat_str}")
    return {"cls": cls_res, "mean_patch": patch_res, "final_512": final_res}


def load_hrpen_svhn_deltas12(ckpt_path: str, visual: nn.Module, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    hrpen = HRPENNetwork(
        visual, num_tasks=len(TASKS_4), geometry=args["geometry"], init_scale_s=args.get("init_scale_s", 0.30)
    ).to(device)
    hrpen.load_state_dict(ckpt["hrpen_state"])
    hrpen.eval()
    with torch.no_grad():
        dw1, dw2, _ = hrpen.forward_task_deltas(TASKS_4.index("SVHN"))
    return make_12block_deltas(tuple(range(4, 12)), dw1, dw2, device)


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    device = torch.device("cuda")

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    base_visual = enc.model.visual.to(device).float()
    base_visual.eval()
    for p in base_visual.parameters():
        p.requires_grad_(False)

    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    svhn_ds = datasets_dict["SVHN"]
    svhn_head = heads["SVHN"]

    # Exp C: Freezing-Range Sweep
    expC = {}
    scopes = [
        ("B5_B8_MLP", (4, 5, 6, 7), False, 1000, None),
        ("B9_B12_MLP", (8, 9, 10, 11), False, 1000, None),
        ("B5_B12_MLP_1000", tuple(range(4, 12)), False, 1000, "checkpoints/diag_svhn_b5_12.pt"),
        ("B5_B12_MLP_1500", tuple(range(4, 12)), False, 1500, None),
        ("B1_B12_MLP", tuple(range(0, 12)), False, 1000, "checkpoints/diag_svhn_b1_12.pt"),
        ("B1_B12_MLP_ATTN", tuple(range(0, 12)), True, 1000, None),
    ]
    for sname, blocks, attn, steps, save_p in scopes:
        expC[sname] = run_adamw_scope(sname, blocks, attn, steps, base_visual, svhn_ds, svhn_head, device, save_p)

    # Load deltas for Exp A1 & A2
    b5_12_ckpt = torch.load("checkpoints/diag_svhn_b5_12.pt", map_location="cpu", weights_only=False)
    b1_12_ckpt = torch.load("checkpoints/diag_svhn_b1_12.pt", map_location="cpu", weights_only=False)
    dw_b5_12 = make_12block_deltas(tuple(range(4, 12)), b5_12_ckpt["dW1"], b5_12_ckpt["dW2"], device)
    dw_b1_12 = make_12block_deltas(tuple(range(0, 12)), b1_12_ckpt["dW1"], b1_12_ckpt["dW2"], device)
    dw_lor = load_hrpen_svhn_deltas12("checkpoints/joint4_hrpen_lor_final.pt", base_visual, device)
    dw_euc = load_hrpen_svhn_deltas12("checkpoints/joint4_hrpen_euc_final.pt", base_visual, device)

    wrapper12 = FrozenCLIPViTWithDelta(base_visual, block_indices=tuple(range(12))).to(device)
    wrapper12.eval()

    # Exp A1: Causal Block Restoration
    expA_causal = {
        "AdamW_B5_B12_1000": run_causal_restoration("AdamW_B5_B12_1000", tuple(range(4, 12)), dw_b5_12[0], dw_b5_12[1], wrapper12, svhn_head, svhn_ds.test_loader, device),
        "AdamW_B1_B12_1000": run_causal_restoration("AdamW_B1_B12_1000", tuple(range(0, 12)), dw_b1_12[0], dw_b1_12[1], wrapper12, svhn_head, svhn_ds.test_loader, device),
        "HRPEN_Lorentz": run_causal_restoration("HRPEN_Lorentz", tuple(range(4, 12)), dw_lor[0], dw_lor[1], wrapper12, svhn_head, svhn_ds.test_loader, device),
        "HRPEN_Euclidean": run_causal_restoration("HRPEN_Euclidean", tuple(range(4, 12)), dw_euc[0], dw_euc[1], wrapper12, svhn_head, svhn_ds.test_loader, device),
    }

    # Exp A2: Per-Block Linear Representation Spectrum (10,000 train, 5,000 val)
    tr_dataset = svhn_ds.train_loader.dataset
    va_dataset = svhn_ds.test_loader.dataset
    g_tr = torch.Generator().manual_seed(42)
    tr_perm = torch.randperm(len(tr_dataset), generator=g_tr)[:10000].tolist()
    probe_tr_loader = DataLoader(Subset(tr_dataset, tr_perm), batch_size=128, shuffle=False, num_workers=4)
    probe_va_loader = DataLoader(va_dataset, batch_size=128, shuffle=False, num_workers=4)

    expA_probes = {
        "ZeroShot": run_layer_probes("ZeroShot", base_visual, None, None, probe_tr_loader, probe_va_loader, device),
        "AdamW_B5_B12_1000": run_layer_probes("AdamW_B5_B12_1000", base_visual, dw_b5_12[0], dw_b5_12[1], probe_tr_loader, probe_va_loader, device),
        "AdamW_B1_B12_1000": run_layer_probes("AdamW_B1_B12_1000", base_visual, dw_b1_12[0], dw_b1_12[1], probe_tr_loader, probe_va_loader, device),
        "HRPEN_Lorentz": run_layer_probes("HRPEN_Lorentz", base_visual, dw_lor[0], dw_lor[1], probe_tr_loader, probe_va_loader, device),
        "HRPEN_Euclidean": run_layer_probes("HRPEN_Euclidean", base_visual, dw_euc[0], dw_euc[1], probe_tr_loader, probe_va_loader, device),
    }

    out = {"expC_freezing_sweep": expC, "expA1_causal_restoration": expA_causal, "expA2_layer_probes": expA_probes}
    with open("results/diag_expC_expA.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/diag_expC_expA.json")


if __name__ == "__main__":
    main()
