"""Audit Cars B10 checkpoints and collect the six evaluation reports."""
import hashlib
import json
import tarfile

import torch

from train_cars_abc import ROOT, Jump, Transcoder, execute_canonical

pre = torch.tensor([[-.6, -.1, .02, .2, .8]], requires_grad=True)
tau = torch.full((5,), .03, requires_grad=True)
Jump.apply(pre, tau).sum().backward()
torch.testing.assert_close(pre.grad, torch.tensor([[0., .03, .03, 1.03, 1.]]))
torch.testing.assert_close(tau.grad, torch.tensor([0., -.03, -.03, -.03, 0.]))

for name in ("A", "B", "C"):
    for phase in ("dense", "ramp"):
        path = ROOT / f"{name}_{phase}.pt"
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            assert report["sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = saved["state_dict"]
        assert all(torch.isfinite(t).all() for t in state.values())
        read, bias, tau, write = saved["theta"].split((768, 1, 1, 768), 1)
        assert torch.equal(read, state["read"]) and torch.equal(write, state["write"])
        assert torch.equal(bias[:, 0], state["bias"])
        torch.testing.assert_close(tau[:, 0], state["log_tau"].exp())
        model = Transcoder(len(read), state["x_scale"].cuda(), state["y_scale"].cuda())
        model.load_state_dict(state)
        with torch.no_grad():
            x = torch.randn(1576, 768, device="cuda")
            expected, act, _ = model.compute(x)
            actual, exported = execute_canonical(x, saved["theta"].cuda(), model.out_bias)
            assert torch.equal(act, exported)
            torch.testing.assert_close(actual, expected)
        assert report["history"][-1]["step"] == 6000
        assert report["history"][-1]["phase"] == phase
        assert report["history"][-1]["inactive_ste_fraction"] > 0
        m = report["metrics"]
        clip = m["clip"]
        assert m["tokens"] == 196 * 197 and clip["n_images"] == 814
        assert m["canonical_gate_match"] and m["canonical_max_abs_error"] < 1e-4
        assert report["m1_gate_passed"] == (name != "A" and m["fvu"] <= .05 and abs(clip["delta_pp"]) <= .3)
        print(name, phase, *(round(m[k], 6) for k in ("fvu", "centered_fvu", "mean_l0", "active")),
              clip["delta_pp"], clip["kl_native_to_transcoder"], clip["expert_prediction_agreement_pct"])
with tarfile.open(ROOT / "abc_reports.tar.gz", "w:gz") as archive:
    for path in sorted(ROOT.glob("*.json")):
        archive.add(path, arcname=path.name)
    archive.add("cars_abc.log")
