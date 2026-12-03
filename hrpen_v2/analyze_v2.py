import argparse
import json
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from data_and_heads import TASKS_4, evaluate_task, load_clip_and_heads, load_4task_datasets
from hcf_net import HyperbolicCapabilityField
from lorentz_ops import euc_dist_sq, lorentz_dist_sq, lorentz_exp_o, lorentz_radius
from vit_wrapper import FrozenCLIPViTWithDelta


def load_hcf(ckpt_path: str, clip_visual, device: torch.device) -> HyperbolicCapabilityField:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    num_tasks = 1 if args["mode"] == "single_svhn" else len(TASKS_4)
    hcf = HyperbolicCapabilityField(
        clip_visual,
        num_tasks=num_tasks,
        geometry=args["geometry"],
        use_native_stream=bool(args.get("use_native_stream", 1)),
        nat_init_scale=float(args.get("nat_init_scale", 1.0)),
    ).to(device)
    hcf.load_state_dict(ckpt["hcf_state"])
    hcf.eval()
    return hcf


def make_12block_deltas(dW1: torch.Tensor, dW2: torch.Tensor, device: torch.device):
    out1 = torch.zeros((12, 3072, 768), dtype=torch.float32, device=device)
    out2 = torch.zeros((12, 768, 3072), dtype=torch.float32, device=device)
    out1[4:12] = dW1.float().to(device)
    out2[4:12] = dW2.float().to(device)
    return out1, out2


@torch.no_grad()
def svhn_causal_restoration(
    wrapper12: FrozenCLIPViTWithDelta,
    svhn_head,
    val_loader,
    dW1_8: torch.Tensor,
    dW2_8: torch.Tensor,
    device: torch.device,
) -> Dict:
    dW1_12, dW2_12 = make_12block_deltas(dW1_8, dW2_8, device)
    full = evaluate_task(wrapper12, svhn_head, val_loader, device, dW1_12, dW2_12, use_bf16=False)

    def _eval_keep(keep_blocks: List[int]) -> Dict:
        m1 = torch.zeros_like(dW1_12)
        m2 = torch.zeros_like(dW2_12)
        for b in keep_blocks:
            m1[b] = dW1_12[b]
            m2[b] = dW2_12[b]
        ev = evaluate_task(wrapper12, svhn_head, val_loader, device, m1, m2, use_bf16=False)
        ev["delta_acc"] = round(ev["acc"] - full["acc"], 4)
        ev["delta_ce"] = round(ev["ce"] - full["ce"], 4)
        return ev

    segs = {
        "restore_B5_B8_keep_B9_B12": _eval_keep([8, 9, 10, 11]),
        "restore_B9_B12_keep_B5_B8": _eval_keep([4, 5, 6, 7]),
    }
    singles = {f"B{b+1}": _eval_keep([x for x in range(4, 12) if x != b]) for b in range(4, 12)}
    return {"full": full, "segments": segs, "single_block_restore": singles}


@torch.no_grad()
def extract_svhn_features(visual, dW1_8: torch.Tensor, dW2_8: torch.Tensor, loader: DataLoader, device: torch.device) -> Dict:
    dW1_12, dW2_12 = make_12block_deltas(dW1_8, dW2_8, device)
    n_tot = len(loader.dataset)
    cls_buf = torch.empty((n_tot, 12, 768), dtype=torch.float16)
    patch_buf = torch.empty((n_tot, 12, 768), dtype=torch.float16)
    final_buf = torch.empty((n_tot, 512), dtype=torch.float16)
    labels_buf = torch.empty((n_tot,), dtype=torch.long)

    offset = 0
    for imgs, labels in loader:
        bs = imgs.shape[0]
        x = visual.conv1(imgs.to(device, non_blocking=True).float())
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.float() + torch.zeros(bs, 1, x.shape[-1], dtype=torch.float32, device=device)
        x = torch.cat([cls_tok, x], dim=1) + visual.positional_embedding.float()
        x = visual.ln_pre(visual.patch_dropout(x)).permute(1, 0, 2)

        for idx, block in enumerate(visual.transformer.resblocks):
            x = x + block.ls_1(block.attention(block.ln_1(x)))
            mlp = block.mlp
            x_ln2 = block.ln_2(x)
            u = F.linear(x_ln2, mlp.c_fc.weight.float() + dW1_12[idx], mlp.c_fc.bias.float())
            y = F.linear(mlp.gelu(u), mlp.c_proj.weight.float() + dW2_12[idx], mlp.c_proj.bias.float())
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


def train_probe(x_tr, y_tr, x_va, y_va, device):
    with torch.enable_grad():
        torch.manual_seed(42)
        xt = x_tr.to(device).float()
        xv = x_va.to(device).float()
        yt, yv = y_tr.to(device), y_va.to(device)
        mean = xt.mean(dim=0, keepdim=True)
        std = xt.std(dim=0, keepdim=True).clamp_min(1e-5)
        xt_n, xv_n = (xt - mean) / std, (xv - mean) / std
        clf = nn.Linear(xt_n.shape[1], 10).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(clf(xt_n), yt)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        vl = clf(xv_n)
        return {
            "acc": round(float((vl.argmax(dim=-1) == yv).float().mean().item() * 100.0), 4),
            "ce": round(float(F.cross_entropy(vl, yv).item()), 4),
        }


def run_svhn_probe_spectrum(visual, dW1_8, dW2_8, probe_tr_loader, probe_va_loader, device):
    tr = extract_svhn_features(visual, dW1_8, dW2_8, probe_tr_loader, device)
    va = extract_svhn_features(visual, dW1_8, dW2_8, probe_va_loader, device)
    cls_res = {f"B{i+1}": train_probe(tr["cls"][:, i], tr["labels"], va["cls"][:, i], va["labels"], device) for i in range(12)}
    pat_res = {f"B{i+1}": train_probe(tr["patch"][:, i], tr["labels"], va["patch"][:, i], va["labels"], device) for i in range(12)}
    fin_res = train_probe(tr["final_512"], tr["labels"], va["final_512"], va["labels"], device)
    return {"cls": cls_res, "mean_patch": pat_res, "final_512": fin_res}


def run_stage1_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device):
    svhn_ds = datasets_dict["SVHN"]
    svhn_head = heads["SVHN"]
    out = {}
    for name in ["stage1_svhn_lor_full", "stage1_svhn_lor_nonative", "stage1_svhn_lor_natbal"]:
        ckpt_p = f"checkpoints/{name}_final.pt"
        if not os.path.exists(ckpt_p):
            continue
        print(f"\n=== Analyzing Stage 1: {name} ===")
        hcf = load_hcf(ckpt_p, wrapper.visual, device)
        run_json = json.load(open(f"results/{name}.json", encoding="utf-8"))

        depth = {}
        for s in [1, 2, 3]:
            d1, d2 = hcf.forward_task_deltas_at_step(0, s)
            ev = evaluate_task(wrapper, svhn_head, svhn_ds.test_loader, device, d1, d2, use_bf16=False)
            depth[f"S={s}"] = ev
            print(f"  [Depth S={s}] Acc={ev['acc']:.2f}%, CE={ev['ce']:.4f}")

        with torch.no_grad():
            d1_full, d2_full, _ = hcf.forward_task_deltas(0)
        causal = svhn_causal_restoration(wrapper12, svhn_head, svhn_ds.test_loader, d1_full, d2_full, device)
        print("  [Causal]", {k: (v["acc"], v["delta_acc"]) for k, v in causal["segments"].items()})
        print("  [Single]", {k: v["delta_acc"] for k, v in causal["single_block_restore"].items()})

        probes = run_svhn_probe_spectrum(wrapper.visual, d1_full, d2_full, probe_tr_loader, probe_va_loader, device)
        print(f"  [Probes] B6_Patch={probes['mean_patch']['B6']['acc']:.2f}%, B7_CLS={probes['cls']['B7']['acc']:.2f}%, final512={probes['final_512']['acc']:.2f}%")

        diag = hcf.collect_field_diagnostics(0)
        out[name] = {
            "final_fp32_eval": run_json["final_fp32_eval"],
            "best_mean_acc": run_json["best_mean_acc"],
            "elapsed_sec": run_json["elapsed_sec"],
            "peak_vram_gb": run_json["peak_vram_gb"],
            "depth_ablation": depth,
            "causal_restoration": causal,
            "svhn_probes": probes,
            "final_diag": diag,
            "diag_history": run_json["diag_history"],
        }
    with open("results/stage1_v2_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/stage1_v2_analysis.json")


def run_stage2_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device):
    with torch.no_grad():
        ref_list = []
        for task in TASKS_4:
            imgs, _ = next(iter(datasets_dict[task].train_loader))
            ref_list.append(imgs[:32])
        ref_images = torch.cat(ref_list, dim=0).to(device)
        ref_base_psi = F.normalize(wrapper(ref_images, None, None, use_bf16=False), p=2, dim=-1)

    def _named_mat(mat):
        return {TASKS_4[i]: {TASKS_4[j]: round(float(mat[i][j]), 4) for j in range(4)} for i in range(4)}

    out = {}
    for name in ["joint4_v2_lor", "joint4_v2_euc"]:
        ckpt_p = f"checkpoints/{name}_final.pt"
        if not os.path.exists(ckpt_p):
            continue
        print(f"\n=== Analyzing Stage 2: {name} ===")
        hcf = load_hcf(ckpt_p, wrapper.visual, device)
        run_json = json.load(open(f"results/{name}.json", encoding="utf-8"))

        # 1. Step-depth ablation S=1..3
        depth = {}
        for s in [1, 2, 3]:
            depth[f"S={s}"] = {}
            for t_idx, task in enumerate(TASKS_4):
                d1, d2 = hcf.forward_task_deltas_at_step(t_idx, s)
                depth[f"S={s}"][task] = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, d1, d2, use_bf16=False)
            m = sum(depth[f"S={s}"][t]["acc"] for t in TASKS_4) / 4.0
            print(f"  [Depth S={s}] mean={m:.2f}% | " + " ".join(f"{t}:{depth[f'S={s}'][t]['acc']:.2f}%" for t in TASKS_4))

        # 2. Capability space geometry & 3. Cross-task g_0, h^(S), dW, and functional Psi alignment
        with torch.no_grad():
            v_mat = torch.stack([p.detach().float() for p in hcf.task_v], dim=0)  # [4, 32]
            z_mat = torch.stack([hcf._exp_o(v_mat[i]) for i in range(4)], dim=0)
            z_radii = {
                TASKS_4[i]: round(float((lorentz_radius(z_mat[i]) if hcf.geometry == "lorentz" else torch.linalg.norm(z_mat[i])).item()), 4)
                for i in range(4)
            }
            v_normed = F.normalize(v_mat, p=2, dim=-1)
            v_cos = (v_normed @ v_normed.t()).cpu().tolist()
            dist_fn = lorentz_dist_sq if hcf.geometry == "lorentz" else euc_dist_sq
            z_dists = torch.sqrt(dist_fn(z_mat.unsqueeze(1), z_mat.unsqueeze(0)).clamp_min(0.0)).cpu().tolist()

            f, aR, aW = hcf.encode_neurons()
            gR_vecs, gW_vecs, hS_vecs, dw_vecs, psi_vecs = [], [], [], [], []
            svhn_d1 = svhn_d2 = None
            for t_idx, task in enumerate(TASKS_4):
                z = z_mat[t_idx]
                h = torch.zeros_like(f)
                gR0, gW0, _, _ = hcf.compute_field_responses(f, h, aR, aW, [z], [1.0])
                gR_vecs.append(F.normalize(gR0.reshape(-1), p=2, dim=0).cpu())
                gW_vecs.append(F.normalize(gW0.reshape(-1), p=2, dim=0).cpu())
                for _ in range(hcf.S):
                    h, _ = hcf._evolve_one_step(f, h, aR, aW, [z], [1.0])
                hS_vecs.append(F.normalize(h.reshape(-1), p=2, dim=0).cpu())
                dw1, dw2 = hcf.decode_deltas(f, h)
                if task == "SVHN":
                    svhn_d1, svhn_d2 = dw1, dw2
                dw_vecs.append(F.normalize(torch.cat([dw1.reshape(-1), dw2.reshape(-1)], dim=0).float(), p=2, dim=0).cpu())
                feats_t = wrapper(ref_images, dw1, dw2, use_bf16=False)
                psi_t = F.normalize(feats_t, p=2, dim=-1) - ref_base_psi
                psi_vecs.append(F.normalize(psi_t.reshape(-1), p=2, dim=0).cpu())

            def _cos_mat(vecs):
                m = torch.stack(vecs, dim=0)
                return (m @ m.t()).tolist()

            gR_cos = _cos_mat(gR_vecs)
            gW_cos = _cos_mat(gW_vecs)
            hS_cos = _cos_mat(hS_vecs)
            dw_cos = _cos_mat(dw_vecs)
            psi_cos = _cos_mat(psi_vecs)

        # 4. SVHN probes & causal restoration
        svhn_causal = svhn_causal_restoration(wrapper12, heads["SVHN"], datasets_dict["SVHN"].test_loader, svhn_d1, svhn_d2, device)
        svhn_probes = run_svhn_probe_spectrum(wrapper.visual, svhn_d1, svhn_d2, probe_tr_loader, probe_va_loader, device)
        print(f"  [SVHN Probes] B6_Patch={svhn_probes['mean_patch']['B6']['acc']:.2f}%, B7_CLS={svhn_probes['cls']['B7']['acc']:.2f}%")
        print(f"  [Align MNIST-SVHN] gR={gR_cos[1][2]:.4f}, hS={hS_cos[1][2]:.4f}, dW={dw_cos[1][2]:.4f}, Psi={psi_cos[1][2]:.4f}")
        print(f"  [Align DTD-SVHN  ] gR={gR_cos[0][2]:.4f}, hS={hS_cos[0][2]:.4f}, dW={dw_cos[0][2]:.4f}, Psi={psi_cos[0][2]:.4f}")

        # 5. 2-point EC composition probe: MNIST (1) + SVHN (2) with alpha=[1.0, 1.0]
        with torch.no_grad():
            dw1_m, dw2_m, _ = hcf.forward_task_deltas(1)
            dw1_s, dw2_s, _ = hcf.forward_task_deltas(2)
            dw1_c, dw2_c, _ = hcf.forward_capability_field([hcf.task_v[1], hcf.task_v[2]], [1.0, 1.0])
            nonadd_rel = float(
                (torch.linalg.norm(dw1_c - (dw1_m + dw1_s)) + torch.linalg.norm(dw2_c - (dw2_m + dw2_s)))
                / (torch.linalg.norm(dw1_m + dw1_s) + torch.linalg.norm(dw2_m + dw2_s) + 1e-8)
            )
        ev_c_mnist = evaluate_task(wrapper, heads["MNIST"], datasets_dict["MNIST"].test_loader, device, dw1_c, dw2_c, use_bf16=False)
        ev_c_svhn = evaluate_task(wrapper, heads["SVHN"], datasets_dict["SVHN"].test_loader, device, dw1_c, dw2_c, use_bf16=False)
        print(f"  [EC 2pt MNIST+SVHN] rel_nonadd={nonadd_rel:.4f} | MNIST={ev_c_mnist['acc']:.2f}%, SVHN={ev_c_svhn['acc']:.2f}%")

        task_diags = {task: hcf.collect_field_diagnostics(t_idx) for t_idx, task in enumerate(TASKS_4)}

        out[name] = {
            "final_fp32_eval": run_json["final_fp32_eval"],
            "best_mean_acc": run_json["best_mean_acc"],
            "elapsed_sec": run_json["elapsed_sec"],
            "peak_vram_gb": run_json["peak_vram_gb"],
            "depth_ablation": depth,
            "z_radii": z_radii,
            "z_dists": _named_mat(z_dists),
            "v_cos": _named_mat(v_cos),
            "gR_cos": _named_mat(gR_cos),
            "gW_cos": _named_mat(gW_cos),
            "hS_cos": _named_mat(hS_cos),
            "dw_cos": _named_mat(dw_cos),
            "func_psi_cos": _named_mat(psi_cos),
            "svhn_causal": svhn_causal,
            "svhn_probes": svhn_probes,
            "ec_2pt_mnist_svhn": {
                "rel_nonadditivity": round(nonadd_rel, 4),
                "MNIST": ev_c_mnist,
                "SVHN": ev_c_svhn,
            },
            "final_task_diags": task_diags,
            "diag_history": run_json["diag_history"],
        }

    with open("results/stage2_v2_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/stage2_v2_analysis.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)
    enc, heads = load_clip_and_heads(
        cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device
    )
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    wrapper12 = FrozenCLIPViTWithDelta(enc.model.visual, block_indices=tuple(range(12))).to(device)
    wrapper12.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    svhn_ds = datasets_dict["SVHN"]
    g_tr = torch.Generator().manual_seed(42)
    tr_perm = torch.randperm(len(svhn_ds.train_loader.dataset), generator=g_tr)[:10000].tolist()
    probe_tr_loader = DataLoader(Subset(svhn_ds.train_loader.dataset, tr_perm), batch_size=128, shuffle=False, num_workers=4)
    probe_va_loader = DataLoader(svhn_ds.test_loader.dataset, batch_size=128, shuffle=False, num_workers=4)

    if args.stage == "stage1":
        run_stage1_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device)
    else:
        run_stage2_analysis(wrapper, wrapper12, heads, datasets_dict, probe_tr_loader, probe_va_loader, device)


if __name__ == "__main__":
    main()
