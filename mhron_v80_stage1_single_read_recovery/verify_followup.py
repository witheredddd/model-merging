"""Recompute B10 metrics independently from stored checkpoints."""
import sys
import json
import torch
from train_followup import ROOT, abc, Transcoder


def verify(task):
    abc.disable_tf32()
    device = torch.device("cuda")
    abc.TASK = abc.TASKS_3.index(task)
    enc, heads = abc.load_clip_and_heads(abc.TASKS_3, device=device)
    wrapper = abc.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=abc.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = abc.load_phase0_experts(device=device)
    probe = abc.build_or_load_probe_b4_v71(wrapper, enc.val_preprocess, experts, device,
                                           cache_path="/root/autodl-tmp/mhron_v70/cache/probe_b4_v71_stratified.pt")
    val, ids = abc.collect(wrapper, experts, probe, "val_b_fp")
    assert len(ids) == 196
    cache = abc.build_dev_fp32_cache(wrapper, heads, enc.val_preprocess, experts, abc.TASK, abc.LAYER, device, bs=24)
    paths = sorted(ROOT.glob(f"{task}_*/*.json"))
    assert len(paths) == (3 if task == "Cars" else 1)
    for path in paths:
        report = json.loads(path.read_text())
        ckpt = path.with_suffix(".pt")
        assert abc.sha256_file(str(ckpt)) == report["sha256"]
        saved = torch.load(ckpt, weights_only=True, map_location="cpu")
        state = saved["state_dict"]
        model = Transcoder(report["width"], state["x_scale"].cuda(), state["y_scale"].cuda())
        model.load_state_dict(state)
        assert torch.equal(saved["theta"], model.export().detach().cpu())
        assert all(int(s["step"]) == report["total_steps"] for s in saved["optimizer"]["state"].values())
        metrics = abc.evaluate(model.eval(), val[0], val[2], (wrapper, heads, experts, cache))
        assert metrics == report["metrics"]
        clip = metrics["clip"]
        passed = metrics["fvu"] <= .05 and abs(clip["delta_pp"]) <= .3
        assert saved["m1_gate_passed"] == report["m1_gate_passed"] == passed
        print("VERIFIED", path, metrics["fvu"], metrics["mean_l0"], metrics["active"],
              clip["delta_pp"], clip["expert_prediction_agreement_pct"], clip["kl_native_to_transcoder"], passed, flush=True)


if __name__ == "__main__":
    verify(sys.argv[1])
