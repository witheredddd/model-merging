import json
import os
import time
import torch
import torch.nn.functional as F

from data_and_heads import TASKS_4, load_clip_and_heads, load_4task_datasets, evaluate_task
from vit_wrapper import FrozenCLIPViTWithDelta


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def main():
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)

    enc, heads = load_clip_and_heads(device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device)
    datasets_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    results = {"zeroshot": {}, "b5_12_mlp_adamw": {}}

    print("=== Zero-Shot Baselines ===")
    for task in TASKS_4:
        res = evaluate_task(wrapper, heads[task], datasets_dict[task].test_loader, device, use_bf16=True)
        results["zeroshot"][task] = res
        print(f"  [ZeroShot] {task:8s}: Val Acc={res['acc']:.2f}%, Val CE={res['ce']:.4f} (n={res['n']})")

    steps = 1000
    eval_every = 200
    lr = 1e-4
    block_indices = (4, 5, 6, 7, 8, 9, 10, 11)

    print("\n=== Single-Task B5-B12 MLP AdamW Baselines (1000 steps, bs=64, lr=1e-4) ===")
    for task in TASKS_4:
        # Fresh frozen visual copy per task so tasks are completely independent
        enc_t, _ = load_clip_and_heads(device=device)
        wrap_t = FrozenCLIPViTWithDelta(enc_t.model.visual, block_indices=block_indices).to(device)
        trainable = []
        for idx in block_indices:
            mlp = wrap_t.visual.transformer.resblocks[idx].mlp
            for p in [mlp.c_fc.weight, mlp.c_proj.weight]:
                p.requires_grad_(True)
                trainable.append(p)

        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        it = infinite_loader(datasets_dict[task].train_loader)
        head = heads[task]

        best_acc = -1.0
        best_ce = 1e9
        history = []
        t0 = time.time()

        for step in range(1, steps + 1):
            wrap_t.train()
            imgs, labels = next(it)
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            feats = wrap_t(imgs, None, None, use_bf16=True)
            logits = head(feats)
            loss = F.cross_entropy(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()

            if step % eval_every == 0 or step == steps:
                ev = evaluate_task(wrap_t, head, datasets_dict[task].test_loader, device, use_bf16=True)
                history.append({"step": step, **ev})
                if ev["acc"] > best_acc:
                    best_acc = ev["acc"]
                    best_ce = ev["ce"]
                print(
                    f"  [{task:8s}] step {step:4d}/{steps}: Val Acc={ev['acc']:.2f}%, Val CE={ev['ce']:.4f}"
                )

        # Measure relative parameter change eta_l
        eta_layers = []
        with torch.no_grad():
            for idx, b_idx in enumerate(block_indices):
                orig_mlp = wrapper.visual.transformer.resblocks[b_idx].mlp
                new_mlp = wrap_t.visual.transformer.resblocks[b_idx].mlp
                dw1 = new_mlp.c_fc.weight.float() - orig_mlp.c_fc.weight.float()
                dw2 = new_mlp.c_proj.weight.float() - orig_mlp.c_proj.weight.float()
                num = torch.sqrt((dw1 ** 2).sum() + (dw2 ** 2).sum())
                den = torch.sqrt((orig_mlp.c_fc.weight.float() ** 2).sum() + (orig_mlp.c_proj.weight.float() ** 2).sum())
                eta_layers.append(float((num / den).item()))

        results["b5_12_mlp_adamw"][task] = {
            "final": history[-1],
            "best_acc": best_acc,
            "best_ce": best_ce,
            "eta_layers": eta_layers,
            "elapsed_sec": time.time() - t0,
            "history": history,
        }
        del enc_t, wrap_t, opt
        torch.cuda.empty_cache()

    with open("results/baselines.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved baselines to results/baselines.json")


if __name__ == "__main__":
    main()
