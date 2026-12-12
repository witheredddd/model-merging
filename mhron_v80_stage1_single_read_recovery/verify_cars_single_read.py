import json
from pathlib import Path
import hashlib

import torch

root = Path("stage1_lib/Cars_B10")
report_file = root / "stage1_Cars_B10_report.json"
model_file = root / "stage1_primitives_Cars_B10.pt"
report = json.loads(report_file.read_text())
state = torch.load(model_file, map_location="cpu", weights_only=True)
assert report["train_steps"] == 2400
assert report["training_history"][-1]["step"] == 2400
assert report["canonical_dim"] == 1538
assert report["format"] == state["format"] == "single_read_jumprelu_v1"
theta = state["canonical_theta"]
assert list(theta.shape) == [4096, 1538]
assert torch.isfinite(theta).all() and (theta[:,769] > 0).all()
assert float((theta[:,770:].norm(dim=-1)-1).abs().max()) < 1e-5
assert report["val_b_own"]["canonical_gate_match"]
assert report["val_b_own"]["canonical_max_abs_error"] < 1e-4
assert report["m1_gate_passed"] == state["m1_gate_passed"]
hist = report["training_visits"]
assert [hist[key] for key in ("own@own","own@base","other@other")] == [9600,4800,4800]
assert report["ckpt_sha256"] == hashlib.file_digest(model_file.open("rb"), "sha256").hexdigest()
print("VERIFIED", model_file, list(theta.shape), {key:hist[key] for key in ("own@own","own@base","other@other")})
print(json.dumps({"own":report["val_b_own"], "own_base":report["val_b_own_base"]["fvu"], "other":{k:v["fvu"] for k,v in report["val_b_other"].items()}, "weighted_multi":report["val_b_weighted_multicontext_fvu"], "m1":report["m1_gate_passed"], "clip":{k:v for k,v in report["real_clip_single_layer"].items() if not k.startswith("cars196")}, "seconds":report["elapsed_sec"]}))
