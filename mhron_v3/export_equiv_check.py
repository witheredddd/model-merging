import argparse
import json
import os
import torch

from data_and_heads import load_4task_test_datasets, load_clip_and_heads
from eval_and_ec_mhron3 import _export_equiv
from vit_wrapper import FrozenCLIPViTWithDelta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deltas", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    payload = torch.load(args.deltas, map_location=device, weights_only=False)
    d1 = payload["dW1"].to(device)
    d2 = payload["dW2"].to(device)

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    test_dict = load_4task_test_datasets(enc.val_preprocess, batch_size=64, num_workers=4)

    equiv = _export_equiv(wrapper, heads, test_dict, d1, d2, device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(equiv, fp, indent=2)
    print(
        f"EXPORT_EQUIV_DONE | max_abs={equiv['export_fp32_max_feat_diff']:.2e} | "
        f"rel_l2={equiv['export_fp32_rel_l2_diff']:.2e} | agree={equiv['export_pred_agreement']:.4f} | "
        f"tf32_entry={equiv['export_tf32_flags_at_entry']}"
    )


if __name__ == "__main__":
    main()
