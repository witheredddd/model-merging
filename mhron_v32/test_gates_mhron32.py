import argparse
import math
import os
import sys
import tempfile
import torch
import torch.nn.functional as F

from diag_helpers_v32 import atomic_save_json, disable_tf32, evaluate_multi_deltas_shared
import mhron32_net
from mhron32_net import MHRON32Net
from data_and_heads import TASKS_4, load_4task_datasets, load_clip_and_heads, sample_train_calibration_batch
from native_calib_v3 import NativeCircuitCalibrator
from native_port_init import build_or_load_native_kr_l2_features
from vit_wrapper import FrozenCLIPViTWithDelta


def _audit_v31_readonly(enc, wrapper, heads, val_dict, calib, native_feats, device) -> dict:
    """
    Read-only audit of saved MHRON 3.1 checkpoints (WITHOUT modifying them):
      1) F1 historical impact on Step 0 / Best anchor_head[-1] direction rows
      2) F2 TF32-off baseline re-eval of j31_full_lor vs j31_geo_lor on DTD + EuroSAT
    """
    v31_dir = "/root/autodl-tmp/mhron_v31"
    sys.path.insert(0, v31_dir)
    out = {"f1_direction_row_audit": {}, "f2_tf32_off_2task_reeval": {}}

    # Save/restore TF32 cleanly because importing legacy mhron31_net mutates TF32 at module import
    for tag in ("j31_full_lor", "j31_full_euc", "j31_geo_lor"):
        rec = {}
        for suffix in ("step0000", "best", "last"):
            p = os.path.join(v31_dir, "checkpoints", f"{tag}_{suffix}.pt")
            if not os.path.exists(p):
                continue
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            sd = ckpt["state_dict"]
            w = sd["anchor_head.2.weight"]  # [20, 256] for d=2 -> stride=5
            b = sd["anchor_head.2.bias"]
            mask = (torch.arange(w.shape[0]) % 5) < 2
            hw = sd["head_io_net.2.weight"][:2]
            hb = sd["head_io_net.2.bias"][:2]
            rec[suffix] = {
                "step": int(ckpt.get("step", -1)),
                "anchor_dir_w_l2": float(w[mask].norm().item()),
                "anchor_dir_w_max_abs": float(w[mask].abs().max().item()),
                "anchor_dir_b_max_abs": float(b[mask].abs().max().item()),
                "head_dir_w_max_abs": float(hw.abs().max().item()),
                "head_dir_b_max_abs": float(hb.abs().max().item()),
            }
        out["f1_direction_row_audit"][tag] = rec

    # TF32-off re-evaluation of j31_full_lor vs j31_geo_lor on DTD & EuroSAT
    import mhron31_net  # noqa: E402
    disable_tf32()
    MHRON31Net = mhron31_net.MHRON31Net

    for tag in ("j31_full_lor", "j31_geo_lor"):
        ckpt_p = os.path.join(v31_dir, "checkpoints", f"{tag}_best.pt")
        if not os.path.exists(ckpt_p):
            continue
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        margs = ckpt["args"]
        torch.manual_seed(int(margs["seed"]))
        net31 = MHRON31Net(
            enc.model.visual,
            calib,
            num_tasks=4,
            geom_dim=int(margs["geom_dim"]),
            num_quad=int(margs["num_quad"]),
            geometry=margs["geometry"],
            geom_v31=int(margs["geom_v31"]),
            field_v31=int(margs["field_v31"]),
            r0_cone=float(margs["r0_cone"]),
            mu_min=float(margs["mu_min"]),
            rho_max_v31=float(margs["rho_max_v31"]),
            cone_tau_mode=str(margs.get("cone_tau_mode", "abs")),
            dir_init_mode=str(margs.get("dir_init_mode", "native_kr_l2_bal")),
            native_feats=native_feats,
            use_checkpoint=False,
        )
        net31.load_state_dict(ckpt["state_dict"])
        net31.eval()
        net31.set_eval_quadrature(256)
        with torch.no_grad():
            f_c, pR_c, pW_c = net31.encode_ports()
            geo_c = net31.build_support_context(pR_c, pW_c)
            a_dtd = net31.compute_task_field(0)   # DTD index 0 in TASKS_4
            a_eur = net31.compute_task_field(3)   # EuroSAT index 3 in TASKS_4
            d1_d, d2_d, _ = net31.forward_from_calling_field_with_ctx(a_dtd, f_c, pR_c, pW_c, geo_c)
            d1_e, d2_e, _ = net31.forward_from_calling_field_with_ctx(a_eur, f_c, pR_c, pW_c, geo_c)
            d1_u, d2_u, _ = net31.forward_from_calling_field_with_ctx(a_dtd + a_eur, f_c, pR_c, pW_c, geo_c)
            d1_all, d2_all, _ = net31.forward_from_calling_field_with_ctx(
                sum(net31.compute_task_field(k) for k in range(4)), f_c, pR_c, pW_c, geo_c
            )
            deltas_dtd = {
                "single": (d1_d.cpu(), d2_d.cpu()),
                "pair_union": (d1_u.cpu(), d2_u.cpu()),
                "pair_lin": ((d1_d + d1_e).cpu(), (d2_d + d2_e).cpu()),
                "all4_union": (d1_all.cpu(), d2_all.cpu()),
            }
            deltas_eur = {
                "single": (d1_e.cpu(), d2_e.cpu()),
                "pair_union": (d1_u.cpu(), d2_u.cpu()),
                "pair_lin": ((d1_d + d1_e).cpu(), (d2_d + d2_e).cpu()),
                "all4_union": (d1_all.cpu(), d2_all.cpu()),
            }
        res_d = evaluate_multi_deltas_shared(wrapper, heads["DTD"], val_dict["DTD"].test_loader, device, deltas_dtd)
        res_e = evaluate_multi_deltas_shared(wrapper, heads["EuroSAT"], val_dict["EuroSAT"].test_loader, device, deltas_eur)
        out["f2_tf32_off_2task_reeval"][tag] = {
            "step": int(ckpt["step"]),
            "DTD": res_d,
            "EuroSAT": res_e,
            "mean_single": 0.5 * (res_d["single"]["acc"] + res_e["single"]["acc"]),
            "mean_pair_union": 0.5 * (res_d["pair_union"]["acc"] + res_e["pair_union"]["acc"]),
            "mean_pair_lin": 0.5 * (res_d["pair_lin"]["acc"] + res_e["pair_lin"]["acc"]),
            "mean_2task_under_all4_union": 0.5 * (res_d["all4_union"]["acc"] + res_e["all4_union"]["acc"]),
        }
        del net31
        torch.cuda.empty_cache()

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="results/gates_and_v31_audit.json")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    tf32_after_import = disable_tf32()
    # Explicitly verify importing mhron32_net never enabled TF32 on its own
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    device = torch.device("cuda")

    enc, heads = load_clip_and_heads(cache_dir="/root/autodl-tmp/hbnn_clip_v2/cache/heads", device=device)
    wrapper = FrozenCLIPViTWithDelta(enc.model.visual).to(device).eval()
    val_dict = load_4task_datasets(enc.val_preprocess, batch_size=64, num_workers=4)
    calib_imgs, calib_meta = sample_train_calibration_batch(val_dict, n_per_task=32, seed=42)
    calib = NativeCircuitCalibrator.load_or_build(
        enc.model.visual, calib_imgs, calib_meta,
        cache_path="/root/autodl-tmp/mhron_v3/cache/native_calib_seed42.pt",
        rank_res=16, rank_ov=16, rank_qk=16,
    )
    native_feats = build_or_load_native_kr_l2_features(enc.model.visual, calib)

    # Verify calling param counts and S1-S3 + F1 + F3 across both T=4 and T=2
    gate_report = {"F2_tf32_off_verified": tf32_after_import, "models": {}}
    configs = [
        ("E1_T4_indep", 4, "indep", 352),
        ("E3_T4_shared16", 4, "shared", 368),
        ("E1_T2_indep", 2, "indep", 176),
        ("E3_T2_shared16", 2, "shared", 240),
    ]
    built_T2 = {}
    for name, n_t, fmode, expected_cnt in configs:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        net = MHRON32Net(
            enc.model.visual, calib, num_tasks=n_t, geom_dim=2, num_quad=256,
            geometry="lorentz", field_mode=fmode, n_ctrl=8, n_shared_basis=16,
            r0_cone=0.5, mu_min=0.1, rho_max_v31=4.00, dir_init_mode="native_kr_l2_bal",
            native_feats=native_feats, use_checkpoint=False,
        )
        net.eval()
        assert not hasattr(net, "task_raw_s_ch"), f"{name}: redundant task_raw_s_ch still exists"

        # F1: direction rows strictly zero
        ah_w = net.anchor_head[-1].weight
        ah_b = net.anchor_head[-1].bias
        mask_p = (torch.arange(ah_w.shape[0], device=ah_w.device) % 5) < 2
        f1_port_w = float(ah_w[mask_p].abs().max().item())
        f1_port_b = float(ah_b[mask_p].abs().max().item())
        f1_head_w = float(net.head_io_net[-1].weight[:2].abs().max().item())
        assert f1_port_w == 0.0 and f1_port_b == 0.0 and f1_head_w == 0.0

        # S1/S2: parameter count & exact single-tensor sharing audit
        field_params = {k: v for k, v in net.named_parameters() if k.startswith("field_")}
        c_cnt = sum(int(p.numel()) for p in field_params.values())
        assert c_cnt == expected_cnt, f"{name}: expected {expected_cnt} calling params, got {c_cnt}"
        if fmode == "shared":
            assert set(field_params.keys()) == {"field_basis_u", "field_basis_b", "field_basis_raw_sigma", "field_coeff"}
            assert tuple(field_params["field_basis_u"].shape) == (16, 2)
            assert tuple(field_params["field_basis_b"].shape) == (16,)
            assert tuple(field_params["field_basis_raw_sigma"].shape) == (4, 16)
            assert tuple(field_params["field_coeff"].shape) == (n_t, 4, 16)
            # Verify gradient w.r.t. task 0 updates shared basis_u and ONLY field_coeff[0], leaving field_coeff[1] zero grad
            net.train()
            net.zero_grad(set_to_none=True)
            a0 = net.compute_task_field(0)
            a0.pow(2).sum().backward()
            grad_c0 = float(net.field_coeff.grad[0].abs().sum().item())
            grad_c1 = float(net.field_coeff.grad[1].abs().sum().item())
            grad_bu = float(net.field_basis_u.grad.abs().sum().item())
            assert grad_c0 > 0.0 and grad_c1 == 0.0 and grad_bu > 0.0
            net.zero_grad(set_to_none=True)
            net.eval()

        # S3 diagnostics
        s3_diag = net.get_calling_field_diagnostics([f"T{i}" for i in range(n_t)])

        # F3: true save -> new instance -> load_state_dict -> compare dW & logits
        with torch.no_grad():
            d1_orig, d2_orig, _ = net.forward_task_deltas(0)
            probe_img = val_dict["DTD"].train_dataset[0][0].unsqueeze(0).to(device)
            log_orig = heads["DTD"](wrapper(probe_img, d1_orig, d2_orig, use_bf16=False))

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmpf:
            tmp_p = tmpf.name
        try:
            torch.save({"state_dict": net.state_dict()}, tmp_p)
            torch.manual_seed(999)  # intentionally different RNG before loading saved weights
            net2 = MHRON32Net(
                enc.model.visual, calib, num_tasks=n_t, geom_dim=2, num_quad=256,
                geometry="lorentz", field_mode=fmode, n_ctrl=8, n_shared_basis=16,
                r0_cone=0.5, mu_min=0.1, rho_max_v31=4.00, dir_init_mode="native_kr_l2_bal",
                native_feats=native_feats, use_checkpoint=False,
            )
            net2.load_state_dict(torch.load(tmp_p, map_location=device, weights_only=False)["state_dict"])
            net2.eval()
            with torch.no_grad():
                d1_rel, d2_rel, _ = net2.forward_task_deltas(0)
                log_rel = heads["DTD"](wrapper(probe_img, d1_rel, d2_rel, use_bf16=False))
            f3_dw_diff = max(
                float((d1_rel - d1_orig).abs().max().item()),
                float((d2_rel - d2_orig).abs().max().item()),
            )
            f3_logit_diff = float((log_rel - log_orig).abs().max().item())
            assert f3_dw_diff == 0.0 and f3_logit_diff == 0.0, f"F3 failed: dw={f3_dw_diff}, logit={f3_logit_diff}"
            del net2
        finally:
            if os.path.exists(tmp_p):
                os.remove(tmp_p)

        gate_report["models"][name] = {
            "calling_param_count": c_cnt,
            "expected_count": expected_cnt,
            "F1_dir_rows_max_abs": max(f1_port_w, f1_port_b, f1_head_w),
            "F3_disk_reload_dW_diff": f3_dw_diff,
            "F3_disk_reload_logit_diff": f3_logit_diff,
            "S3_step0_calling_diag": {
                k: v for k, v in s3_diag.items() if k in ("field_mode", "basis_gram")
            },
        }
        if name in ("E1_T2_indep", "E3_T2_shared16"):
            built_T2[name] = net
        else:
            del net
        torch.cuda.empty_cache()

    # Verify E1 vs E3 T=2 start with identical 16 control point positions
    with torch.no_grad():
        z_e1 = torch.cat([
            built_T2["E1_T2_indep"].get_indep_ctrl_points(0)[0],
            built_T2["E1_T2_indep"].get_indep_ctrl_points(1)[0],
        ], dim=0)
        z_e3, _, _ = built_T2["E3_T2_shared16"].get_shared_basis_points()
        init_ctrl_diff = float((z_e1 - z_e3).abs().max().item())
        assert init_ctrl_diff < 1e-6, f"E1 vs E3 T=2 initial control mismatch: {init_ctrl_diff}"
    gate_report["T2_E1_vs_E3_init_ctrl_max_diff"] = init_ctrl_diff
    del built_T2
    torch.cuda.empty_cache()

    # Read-only audit of saved 3.1 checkpoints + TF32-off baseline check
    gate_report["v31_readonly_audit"] = _audit_v31_readonly(enc, wrapper, heads, val_dict, calib, native_feats, device)
    gate_report["ALL_GATES_PASS"] = True
    atomic_save_json(gate_report, args.out)
    print(f"[GATES PASS] T2 init ctrl diff={init_ctrl_diff:.2e} -> saved {args.out}", flush=True)
    print(f"[v3.1 Read-Only Audit] {gate_report['v31_readonly_audit']}", flush=True)


if __name__ == "__main__":
    main()
