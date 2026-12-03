import json
import math
import os
import sys
import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class SoftplusOracle(nn.Module):
    def __init__(
        self,
        b_R: torch.Tensor,
        b_W: torch.Tensor,
        dim: int,
        per_layer_proj: bool,
        init_P_R: torch.Tensor = None,
        init_P_W: torch.Tensor = None,
        init_s_R: torch.Tensor = None,
        init_s_W: torch.Tensor = None,
        freeze_proj: bool = False,
        scale_s_max: float = 2.0,
    ):
        super().__init__()
        self.L, self.M, self.D_in = b_R.shape
        self.dim = dim
        self.per_layer_proj = per_layer_proj
        self.scale_s_max = scale_s_max

        self.register_buffer("b_R", b_R.detach().clone())
        self.register_buffer("b_W", b_W.detach().clone())

        self.delta_R = nn.Parameter(torch.zeros(self.L, self.M, dim))
        self.delta_W = nn.Parameter(torch.zeros(self.L, self.M, dim))

        if per_layer_proj:
            p_r = torch.empty(self.L, self.D_in, dim)
            p_w = torch.empty(self.L, self.D_in, dim)
            for l in range(self.L):
                nn.init.normal_(p_r[l], std=1.0 / math.sqrt(dim))
                nn.init.normal_(p_w[l], std=1.0 / math.sqrt(dim))
        else:
            if init_P_R is not None:
                p_r = init_P_R.detach().clone()
                p_w = init_P_W.detach().clone()
            else:
                p_r = torch.empty(self.D_in, dim)
                p_w = torch.empty(self.D_in, dim)
                nn.init.normal_(p_r, std=1.0 / math.sqrt(dim))
                nn.init.normal_(p_w, std=1.0 / math.sqrt(dim))

        s_r = init_s_R.detach().clone() if init_s_R is not None else torch.full((self.L,), 0.30)
        s_w = init_s_W.detach().clone() if init_s_W is not None else torch.full((self.L,), 0.30)

        if freeze_proj:
            self.register_buffer("P_R", p_r)
            self.register_buffer("P_W", p_w)
            self.register_buffer("s_R", s_r)
            self.register_buffer("s_W", s_w)
        else:
            self.P_R = nn.Parameter(p_r)
            self.P_W = nn.Parameter(p_w)
            self.s_R = nn.Parameter(s_r)
            self.s_W = nn.Parameter(s_w)
        self.freeze_proj = freeze_proj

    def forward(self):
        sR = self.s_R.clamp(min=1e-4, max=self.scale_s_max)
        sW = self.s_W.clamp(min=1e-4, max=self.scale_s_max)
        dw1_layers, dw2_layers = [], []
        for l in range(self.L):
            p_r_l = self.P_R[l] if self.per_layer_proj else self.P_R
            p_w_l = self.P_W[l] if self.per_layer_proj else self.P_W
            proj_r = F.linear(self.delta_R[l], p_r_l)
            dw1_l = sR[l] * (F.softplus(self.b_R[l] + proj_r) - F.softplus(self.b_R[l]))
            dw1_layers.append(dw1_l)

            proj_w = F.linear(self.delta_W[l], p_w_l)
            dw2_l = sW[l] * (F.softplus(self.b_W[l] + proj_w) - F.softplus(self.b_W[l]))
            dw2_layers.append(dw2_l.t().contiguous())
        return torch.stack(dw1_layers, dim=0), torch.stack(dw2_layers, dim=0)


def extract_frozen_decoder_state(ckpt_path: str, clip_visual: nn.Module, device: torch.device) -> Dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    hrpen = HRPENNetwork(
        clip_visual, num_tasks=len(TASKS_4), geometry=args["geometry"], init_scale_s=args.get("init_scale_s", 0.30)
    ).to(device)
    hrpen.load_state_dict(ckpt["hrpen_state"])
    hrpen.eval()
    with torch.no_grad():
        f, _, _ = hrpen.encode_initial_state()
        b_R = hrpen.cond_R(f).view(hrpen.L, hrpen.M, 768).float().cpu()
        b_W = hrpen.cond_W(f).view(hrpen.L, hrpen.M, 768).float().cpu()
        P_R = hrpen.P_R.detach().float().cpu()
        P_W = hrpen.P_W.detach().float().cpu()
        s_R = hrpen.s_R.detach().float().cpu()
        s_W = hrpen.s_W.detach().float().cpu()
        w1_norms = hrpen.w1_base_norms.detach().float().cpu()
        w2_norms = hrpen.w2_base_norms.detach().float().cpu()
    return {
        "b_R": b_R, "b_W": b_W, "P_R": P_R, "P_W": P_W,
        "s_R": s_R, "s_W": s_W, "w1_norms": w1_norms, "w2_norms": w2_norms,
    }


def run_oracle(
    name: str,
    oracle: SoftplusOracle,
    w1_base_norms: torch.Tensor,
    w2_base_norms: torch.Tensor,
    wrapper: FrozenCLIPViTWithDelta,
    svhn_ds,
    svhn_head: nn.Module,
    device: torch.device,
    steps: int = 1000,
    lr_delta: float = 3e-3,
    lr_proj: float = 1e-3,
) -> Dict:
    print(f"\n--- [Exp B] Running {name} (params={sum(p.numel() for p in oracle.parameters() if p.requires_grad):,}, lr_delta={lr_delta}) ---")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    oracle = oracle.to(device)
    w1_bn = w1_base_norms.to(device)
    w2_bn = w2_base_norms.to(device)

    param_groups = [{"params": [oracle.delta_R, oracle.delta_W], "lr": lr_delta, "weight_decay": 0.0}]
    if not oracle.freeze_proj:
        param_groups.append({"params": [oracle.P_R, oracle.P_W, oracle.s_R, oracle.s_W], "lr": lr_proj, "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    it = infinite_loader(svhn_ds.train_loader)

    history = []
    best_acc = -1.0
    t0 = time.time()

    for step in range(1, steps + 1):
        oracle.train()
        wrapper.eval()
        imgs, labels = next(it)
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        h_b4 = wrapper.extract_b4(imgs, use_bf16=True)
        dW1, dW2 = oracle()
        feats = wrapper.forward_from_b5(h_b4, dW1, dW2, use_bf16=True)
        logits = svhn_head(feats)
        loss = F.cross_entropy(logits.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(oracle.parameters(), 1.0)
        opt.step()
        sched.step()
        if not oracle.freeze_proj:
            with torch.no_grad():
                oracle.s_R.data.clamp_(min=1e-4, max=oracle.scale_s_max)
                oracle.s_W.data.clamp_(min=1e-4, max=oracle.scale_s_max)

        if step % 200 == 0 or step == steps:
            oracle.eval()
            with torch.no_grad():
                dw1_e, dw2_e = oracle()
                ev = evaluate_task(wrapper, svhn_head, svhn_ds.test_loader, device, dw1_e, dw2_e, use_bf16=False)
                dR_n = float(torch.linalg.norm(oracle.delta_R, dim=-1).mean().item())
                dW_n = float(torch.linalg.norm(oracle.delta_W, dim=-1).mean().item())
                dw1_n = torch.linalg.norm(dw1_e.reshape(8, -1), dim=-1)
                dw2_n = torch.linalg.norm(dw2_e.reshape(8, -1), dim=-1)
                eta = [
                    round(float(x), 5)
                    for x in (torch.sqrt(dw1_n ** 2 + dw2_n ** 2) / torch.sqrt(w1_bn ** 2 + w2_bn ** 2)).tolist()
                ]
            best_acc = max(best_acc, ev["acc"])
            history.append({
                "step": step, **ev, "train_ce": float(loss.item()),
                "delta_R_norm_mean": round(dR_n, 4), "delta_W_norm_mean": round(dW_n, 4),
            })
            print(
                f"  [{name}] step {step:4d}/{steps}: FP32 Val Acc={ev['acc']:.2f}%, CE={ev['ce']:.4f} "
                f"(trainCE={loss.item():.3f}, |dR|={dR_n:.3f}, |dW|={dW_n:.3f})"
            )

    elapsed = time.time() - t0
    return {
        "name": name,
        "dim": oracle.dim,
        "per_layer_proj": oracle.per_layer_proj,
        "freeze_proj": oracle.freeze_proj,
        "trainable_params": sum(p.numel() for p in oracle.parameters() if p.requires_grad),
        "elapsed_sec": elapsed,
        "best_fp32_acc": best_acc,
        "final_fp32": history[-1],
        "final_eta_b5_b12": eta,
        "final_s_R": [round(float(x), 4) for x in oracle.s_R.detach().tolist()],
        "final_s_W": [round(float(x), 4) for x in oracle.s_W.detach().tolist()],
        "history": history,
    }


def main():
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda")
    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    wrapper.eval()
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    svhn_ds = datasets_dict["SVHN"]
    svhn_head = heads["SVHN"]

    lor_dec = extract_frozen_decoder_state("checkpoints/joint4_hrpen_lor_final.pt", enc.model.visual, device)
    euc_dec = extract_frozen_decoder_state("checkpoints/joint4_hrpen_euc_final.pt", enc.model.visual, device)

    configs = [
        (
            "frozen_lor_d32_lr3e3",
            SoftplusOracle(lor_dec["b_R"], lor_dec["b_W"], 32, False, lor_dec["P_R"], lor_dec["P_W"], lor_dec["s_R"], lor_dec["s_W"], freeze_proj=True),
            3e-3, 1e-3,
        ),
        (
            "frozen_lor_d32_lr1e2",
            SoftplusOracle(lor_dec["b_R"], lor_dec["b_W"], 32, False, lor_dec["P_R"], lor_dec["P_W"], lor_dec["s_R"], lor_dec["s_W"], freeze_proj=True),
            1e-2, 1e-3,
        ),
        (
            "frozen_euc_d32_lr3e3",
            SoftplusOracle(euc_dec["b_R"], euc_dec["b_W"], 32, False, euc_dec["P_R"], euc_dec["P_W"], euc_dec["s_R"], euc_dec["s_W"], freeze_proj=True),
            3e-3, 1e-3,
        ),
        (
            "train_shared_d32",
            SoftplusOracle(lor_dec["b_R"], lor_dec["b_W"], 32, False, freeze_proj=False),
            3e-3, 1e-3,
        ),
        (
            "train_shared_d64",
            SoftplusOracle(lor_dec["b_R"], lor_dec["b_W"], 64, False, freeze_proj=False),
            3e-3, 1e-3,
        ),
        (
            "train_shared_d128",
            SoftplusOracle(lor_dec["b_R"], lor_dec["b_W"], 128, False, freeze_proj=False),
            3e-3, 1e-3,
        ),
        (
            "train_perlayer_d32",
            SoftplusOracle(lor_dec["b_R"], lor_dec["b_W"], 32, True, freeze_proj=False),
            3e-3, 1e-3,
        ),
    ]

    results = {}
    for name, oracle, lrd, lrp in configs:
        results[name] = run_oracle(
            name, oracle, lor_dec["w1_norms"], lor_dec["w2_norms"], wrapper, svhn_ds, svhn_head, device,
            steps=1000, lr_delta=lrd, lr_proj=lrp,
        )
        del oracle
        torch.cuda.empty_cache()

    with open("results/diag_expB_oracle.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results/diag_expB_oracle.json")


if __name__ == "__main__":
    main()
