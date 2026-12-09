import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from causal_audit import compute_cross_transfer_matrix
from hyperbolic_router import GlobalHyperbolicRouter, ParitySeparatedEncoder
from mhron40_data import FrozenCLIPMLPWrapper, TASKS_3, disable_tf32, load_clip_and_heads
from rw_crosscoder import MultiComponentRWCrosscoder, TARGET_BLOCKS, zero_dormant_and_sync


def load_phase0_bundle(device: torch.device, phase0_dir: str = "/root/autodl-tmp/mhron_v40/phase0"):
    cache = torch.load(os.path.join(phase0_dir, "offline_cache.pt"), map_location="cpu", weights_only=False)
    enc, _ = load_clip_and_heads(TASKS_3, device=device)
    wrapper = FrozenCLIPMLPWrapper(enc.model.visual, TARGET_BLOCKS).to(device)
    base = wrapper.get_base_mlp_params(device=device)
    W1_0, b1_0, W2_0, b2_0, ls2 = base["W1"], base["b1"], base["W2"], base["b2"], base["ls2"]
    w0_eff = W2_0.permute(0, 2, 1) * ls2.unsqueeze(1)

    ln2_w = torch.stack([wrapper.visual.transformer.resblocks[idx].ln_2.weight.detach().float() for idx in TARGET_BLOCKS]).to(device)
    ln2_b = torch.stack([wrapper.visual.transformer.resblocks[idx].ln_2.bias.detach().float() for idx in TARGET_BLOCKS]).to(device)
    gelu_fns = [wrapper.visual.transformer.resblocks[idx].mlp.gelu for idx in TARGET_BLOCKS]

    exp_dW1, exp_db1, exp_dW2, exp_db2 = [], [], [], []
    for task in TASKS_3:
        d = torch.load(os.path.join(phase0_dir, "experts", f"{task}_mlp_b5_b12.pt"), map_location=device, weights_only=False)["deltas"]
        exp_dW1.append(d["dW1"].float().to(device))
        exp_db1.append(d["db1"].float().to(device))
        exp_dW2.append(d["dW2"].float().to(device))
        exp_db2.append(d["db2"].float().to(device))
    exp_dW1 = torch.stack(exp_dW1)
    exp_db1 = torch.stack(exp_db1)
    exp_dW2 = torch.stack(exp_dW2)
    exp_db2 = torch.stack(exp_db2)

    res_dW1 = cache["res_dW1"].float().to(device)
    res_db1 = cache["res_db1"].float().to(device)
    res_dW2 = cache["res_dW2"].float().to(device)
    act_dW1 = exp_dW1 - res_dW1
    act_db1 = exp_db1 - res_db1
    act_dW2 = exp_dW2 - res_dW2
    dw_eff = act_dW2.permute(0, 1, 3, 2) * ls2.unsqueeze(0).unsqueeze(2)

    A_fp = cache["A_fp"][..., :128].float().to(device)
    B_fp_bf16 = cache["B_fp"].to(device)
    act_mask = cache["act_mask"].to(device)
    eta_flat = cache["eta_flat"].float().to(device)
    A_rms = torch.sqrt((A_fp[act_mask] ** 2).mean(dim=0)).clamp_min(1e-3)
    A_fp = A_fp / A_rms

    dom_sh = cache["dom_sh"]
    train_idx_by_dom, val_idx_by_dom = [], []
    for t in range(len(TASKS_3)):
        idx_t = torch.where(dom_sh == t)[0]
        # 853 train / 171 strictly held-out val per domain -> 2559 train, 513 val
        train_idx_by_dom.append(idx_t[:853])
        val_idx_by_dom.append(idx_t[853:])
    val_all_idx = torch.cat(val_idx_by_dom, dim=0)

    return {
        "cache": cache,
        "wrapper": wrapper,
        "val_preprocess": enc.val_preprocess,
        "W1_0": W1_0, "b1_0": b1_0, "w0_eff": w0_eff, "dw_eff": dw_eff, "ls2": ls2,
        "act_dW1": act_dW1, "act_db1": act_db1,
        "ln2_w": ln2_w, "ln2_b": ln2_b, "gelu_fns": gelu_fns,
        "A_fp": A_fp, "B_fp_bf16": B_fp_bf16, "act_mask": act_mask, "eta_flat": eta_flat,
        "train_idx_by_dom": train_idx_by_dom, "val_all_idx": val_all_idx,
        "H0_mid": cache["H0_mid"], "H0_last": cache["H0_last"],
    }


def project_chunked(encoder: ParitySeparatedEncoder, A_fp: torch.Tensor, B_fp_bf16: torch.Tensor, chunk_p: int = 4096):
    _, P, _ = A_fp.shape
    zs, ps, hs = [], [], []
    use_ckpt = torch.is_grad_enabled() and any(p.requires_grad for p in encoder.parameters())
    for p0 in range(0, P, chunk_p):
        p1 = min(P, p0 + chunk_p)
        a_c, b_c = A_fp[:, p0:p1], B_fp_bf16[:, p0:p1]
        if use_ckpt:
            z_c, p_c, h_c = torch.utils.checkpoint.checkpoint(
                lambda x, y: encoder(x, y.float()), a_c, b_c, use_reentrant=False
            )
        else:
            z_c, p_c, h_c = encoder(a_c, b_c.float())
        zs.append(z_c); ps.append(p_c); hs.append(h_c)
    return torch.cat(zs, dim=1), torch.cat(ps, dim=1), torch.cat(hs, dim=1)


def run_short_trial(
    bundle: dict,
    tag: str,
    read_mode: str = "C_inv_ln2_ortho",
    write_mode: str = "identity",
    K_init: int = 32,
    q_init: int = 16,
    use_sparsity: bool = True,
    k_frac: float = 0.20,
    unconstrained_global: bool = True,
    use_ste: bool = False,
    steps: int = 250,
    bs_train: int = 24,
    lambda_local: float = 0.25,
) -> dict:
    device = bundle["A_fp"].device
    T, L = len(TASKS_3), len(TARGET_BLOCKS)
    q_max = max(32, q_init)
    K_max = max(128, K_init)

    enc = ParitySeparatedEncoder(dim_A=128, dim_B=6144, dim_B_comp=256, pol_dim=q_max, geom_dim=16, geometry="lorentz").to(device)
    router = GlobalHyperbolicRouter(
        K_max=K_max, K_init=K_init, geom_dim=16, geometry="lorentz", freeze_rho=True,
    ).to(device)
    cc = MultiComponentRWCrosscoder(
        num_tasks=T, num_layers=L, K_max=K_max, K_init=K_init, q_max=q_max, q_init=q_init,
        geom_dim=16, pol_dim=q_max, geometry="lorentz", read_mode=read_mode, write_mode=write_mode,
        ln2_weight=bundle["ln2_w"], ln2_bias=bundle["ln2_b"],
    ).to(device)

    with torch.no_grad():
        z0, _, _ = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        rho_eff = router.init_centers_global(z0, bundle["act_mask"], bundle["eta_flat"])

    enc_params = list(enc.parameters()) + ([cc.S_read] if cc.S_read is not None else []) + ([cc.S_write] if cc.S_write is not None else [])
    base_params = [cc.E_raw, cc.D_raw]
    mod_params = [router.u_dir_raw, router.u_rad_raw, router.raw_rho, cc.b_raw, cc.M0, cc.W_g]
    all_opt_params = enc_params + base_params + mod_params
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": 1e-3, "weight_decay": 1e-4},
        {"params": base_params, "lr": 2e-3, "weight_decay": 0.0},
        {"params": mod_params, "lr": 5e-3, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    train_dom = bundle["train_idx_by_dom"]
    H0_mid, H0_last = bundle["H0_mid"], bundle["H0_last"]
    W1_0, b1_0, w0_eff, dw_eff = bundle["W1_0"], bundle["b1_0"], bundle["w0_eff"], bundle["dw_eff"]
    act_dW1, act_db1, gelu_fns = bundle["act_dW1"], bundle["act_db1"], bundle["gelu_fns"]

    t0 = time.time()
    n_per_d = max(1, bs_train // T)
    soft_hard_l1 = 0.0
    a_null_mean = 0.0

    for step in range(steps):
        opt.zero_grad()
        mode_now = ("ste" if (use_ste and step >= steps // 3) else "soft")
        sh_idx = torch.cat([td[torch.randint(0, int(td.numel()), (n_per_d,))] for td in train_dom])
        h_b = [H0_mid[l][sh_idx].float().to(device) for l in range(L - 1)] + [H0_last[sh_idx].float().to(device)]

        z_pts, p_pts, h_sym = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        assign = router.route(z_pts, h_sym, bundle["act_mask"], mode=mode_now, unconstrained_global=unconstrained_global)
        C, _ = cc.aggregate_layer_C(z_pts, p_pts, bundle["eta_flat"], assign["a_reg"], assign["u_centers"], router)

        l_layer = z_pts.sum() * 0.0
        l_local = z_pts.sum() * 0.0
        k_cap = max(256, K_init * q_init // 2)
        for l in range(L):
            h_l = h_b[l]
            out_f = cc.encode_layer_f(l, h_l, C[:, l], router.active_region_mask, k_frac=k_frac, k_max_cap=k_cap, use_sparsity=use_sparsity, eval_mode=False)
            pred_l = cc.forward_layer_pred(l, out_f["f_sp"], C[:, l], router.active_region_mask, out_f["D_eff_act"])

            with torch.no_grad():
                a0 = gelu_fns[l](F.linear(h_l, W1_0[l], b1_0[l]))
                tgts = []
                for t in range(T):
                    at = gelu_fns[l](F.linear(h_l, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                    tgts.append((at - a0) @ w0_eff[l] + at @ dw_eff[t, l])
                tgt_l = torch.stack(tgts, dim=0)

            for t in range(T):
                ve = (tgt_l[t] ** 2).mean().clamp_min(1e-5)
                l_layer = l_layer + F.mse_loss(pred_l[t], tgt_l[t]) / (ve * float(T * L))

            s0, s1 = l * 3072, (l + 1) * 3072
            ll = cc.compute_local_loss_gram(
                l, h_l, out_f["f_sp"], out_f["D_eff_act"], z_pts[:, s0:s1], p_pts[:, s0:s1],
                bundle["eta_flat"][:, s0:s1], bundle["act_mask"][:, s0:s1],
                assign["a_hard_reg"][:, s0:s1], assign["scores_u"][:, s0:s1],
                assign["u_centers"], router, W1_0[l], b1_0[l], act_dW1[:, l], act_db1[:, l],
                w0_eff[l], dw_eff[:, l], gelu_fns[l], n_samp_per_task=12, k_cand=8,
                mode=mode_now, unconstrained_global=unconstrained_global,
            )
            l_local = l_local + ll / float(L)

        loss = lambda_local * l_local + l_layer
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_opt_params, 5.0)
        opt.step()
        sched.step()
        zero_dormant_and_sync(router, cc, opt)

        if (step + 1) % 50 == 0 or step == steps - 1:
            print(
                f"  [{tag}] step {step+1}/{steps} | L_loc={float(l_local.item()):.4f} "
                f"L_lay={float(l_layer.item()):.4f} | {time.time() - t0:.1f}s",
                flush=True,
            )

        if step == steps - 1:
            with torch.no_grad():
                m_a = bundle["act_mask"]
                soft_hard_l1 = float((assign["a_hard_reg"][m_a] - assign["a_soft_reg"][m_a]).abs().sum(dim=-1).mean().item())
                a_null_mean = float(assign["a_hard_null"][m_a].mean().item())

    # Evaluate cleanly on strictly held-out 3-domain balanced validation probe (eval_mode=True)
    with torch.no_grad():
        val_idx = bundle["val_all_idx"]
        tr_cal_idx = torch.cat([td[:128] for td in train_dom])  # 384 balanced images (128 DTD + 128 Cars + 128 MNIST)
        h_tr_cal = [H0_mid[l][tr_cal_idx].float().to(device) for l in range(L - 1)] + [H0_last[tr_cal_idx].float().to(device)]
        h_val = [H0_mid[l][val_idx].float().to(device) for l in range(L - 1)] + [H0_last[val_idx].float().to(device)]

        z_ev, p_ev, hs_ev = project_chunked(enc, bundle["A_fp"], bundle["B_fp_bf16"])
        eval_mode_route = "hard" if (use_ste or not unconstrained_global) else "soft"
        as_ev = router.route(z_ev, hs_ev, bundle["act_mask"], mode=eval_mode_route, unconstrained_global=unconstrained_global)
        C_ev, E_ev = cc.aggregate_layer_C(z_ev, p_ev, bundle["eta_flat"], as_ev["a_reg"], as_ev["u_centers"], router, use_ckpt=False)

        k_cap = max(256, K_init * q_init // 2)
        cc.calibrate_fixed_thresholds(h_tr_cal, C_ev, router.active_region_mask, k_frac=k_frac, k_max_cap=k_cap, use_sparsity=use_sparsity)

        per_l_fvu, per_l_l0 = [], []
        ms_mid, vs_mid, ms_b12, vs_b12 = 0.0, 0.0, 0.0, 0.0
        for l in range(L):
            hl = h_val[l]
            out_f = cc.encode_layer_f(l, hl, C_ev[:, l], router.active_region_mask, k_frac=k_frac, k_max_cap=k_cap, use_sparsity=use_sparsity, eval_mode=True)
            pred = cc.forward_layer_pred(l, out_f["f_sp"], C_ev[:, l], router.active_region_mask, out_f["D_eff_act"])
            a0 = gelu_fns[l](F.linear(hl, W1_0[l], b1_0[l]))
            ml, vl = 0.0, 0.0
            for t in range(T):
                at = gelu_fns[l](F.linear(hl, W1_0[l] + act_dW1[t, l], b1_0[l] + act_db1[t, l]))
                tgt = (at - a0) @ w0_eff[l] + at @ dw_eff[t, l]
                ml += float(((pred[t] - tgt) ** 2).sum().item())
                vl += float((tgt ** 2).sum().item())
            per_l_fvu.append(round(ml / max(vl, 1e-12), 4))
            per_l_l0.append(round(float(out_f["l0_mean"].item()), 1))
            if l < 7:
                ms_mid += ml; vs_mid += vl
            else:
                ms_b12 += ml; vs_b12 += vl

        fvu_b5_b11 = ms_mid / max(vs_mid, 1e-12)
        fvu_b12 = ms_b12 / max(vs_b12, 1e-12)
        fvu_all = (ms_mid + ms_b12) / max(vs_mid + vs_b12, 1e-12)
        mean_l0 = sum(per_l_l0) / float(L)

        # Also run G2 cross-transfer check on held-out val for Read-mode comparison
        tr_res = compute_cross_transfer_matrix(
            cc, router, h_tr_cal, h_val, C_ev, E_ev, W1_0, b1_0, act_dW1, act_db1, w0_eff, dw_eff, gelu_fns,
            k_frac=k_frac, k_max_cap=k_cap, use_sparsity=use_sparsity,
        )

    dt = time.time() - t0
    print(
        f"[{tag:20s}] B5-11={fvu_b5_b11:.4f} | B12={fvu_b12:.4f} | All={fvu_all:.4f} | L0={mean_l0:5.1f} | "
        f"null={a_null_mean:.3f} shL1={soft_hard_l1:.3f} | trans={tr_res['mean_fvu_b5_b11_shared']:.4f}(rand={tr_res['mean_fvu_b5_b11_random']:.4f}) | {dt:.1f}s",
        flush=True,
    )
    print(f"    per_layer_fvu={per_l_fvu} | per_layer_L0={per_l_l0}", flush=True)
    return {
        "tag": tag,
        "read_mode": read_mode,
        "write_mode": write_mode,
        "M_total": K_init * q_init,
        "k_frac": k_frac if use_sparsity else 1.0,
        "use_sparsity": use_sparsity,
        "unconstrained_global": unconstrained_global,
        "use_ste": use_ste,
        "fvu_b5_b11": fvu_b5_b11,
        "fvu_b12": fvu_b12,
        "fvu_all_b5_b12": fvu_all,
        "per_layer_fvu": per_l_fvu,
        "mean_l0": mean_l0,
        "per_layer_l0": per_l_l0,
        "a_null_mean": a_null_mean,
        "soft_hard_l1": soft_hard_l1,
        "rho_init": rho_eff,
        "transfer_b5_b11_shared": tr_res["mean_fvu_b5_b11_shared"],
        "transfer_b5_b11_random": tr_res["mean_fvu_b5_b11_random"],
        "sec": dt,
    }


def main():
    disable_tf32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Loading Phase 0 Bundle for MHRON 5.0 Read/Write & Oracle Capacity Diagnostics ===", flush=True)
    bundle = load_phase0_bundle(device=device)

    best_rm = "C_inv_ln2_ortho"
    # Part 1: Write Calibration Comparison (identity vs ortho under C_inv_ln2_ortho)
    print("=== PART 1: WRITE CALIBRATION COMPARISON (identity vs ortho under C_inv_ln2_ortho) ===", flush=True)
    rw_results = {}
    for wm in ("identity", "ortho"):
        rw_results[wm] = run_short_trial(
            bundle, tag=f"RW_C_{wm}", read_mode=best_rm, write_mode=wm, K_init=32, q_init=16,
            use_sparsity=True, k_frac=0.20, unconstrained_global=True, use_ste=False, steps=250,
        )

    best_wm = min(rw_results.keys(), key=lambda k: rw_results[k]["fvu_b5_b11"])
    print(f"--> Best Read/Write Mode: read={best_rm}, write={best_wm}", flush=True)

    # Part 2: Oracle Capacity Test + Full Lorentz STE
    print("=== PART 2: ORACLE CAPACITY TEST (Oracle A / Oracle B [20%,40%] / Full) ===", flush=True)
    oracle_results = {}
    oracle_results["Oracle_A_M512"] = run_short_trial(
        bundle, tag="Oracle_A_M512", read_mode=best_rm, write_mode=best_wm, K_init=32, q_init=16,
        use_sparsity=False, k_frac=1.0, unconstrained_global=True, use_ste=False, steps=300,
    )
    oracle_results["Oracle_A_M1024"] = run_short_trial(
        bundle, tag="Oracle_A_M1024", read_mode=best_rm, write_mode=best_wm, K_init=32, q_init=32,
        use_sparsity=False, k_frac=1.0, unconstrained_global=True, use_ste=False, steps=300,
    )
    for kf in (0.20, 0.40):
        oracle_results[f"Oracle_B_M512_k{int(kf*100)}"] = run_short_trial(
            bundle, tag=f"Oracle_B_k{int(kf*100)}", read_mode=best_rm, write_mode=best_wm, K_init=32, q_init=16,
            use_sparsity=True, k_frac=kf, unconstrained_global=True, use_ste=False, steps=300,
        )
    oracle_results["Full_Lorentz_M512_k20"] = run_short_trial(
        bundle, tag="Full_Lor_M512_k20", read_mode=best_rm, write_mode=best_wm, K_init=32, q_init=16,
        use_sparsity=True, k_frac=0.20, unconstrained_global=False, use_ste=True, steps=350,
    )

    out_path = "/root/autodl-tmp/mhron_v50/results/g0_and_oracle_report.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "best_read_mode": best_rm,
            "best_write_mode": best_wm,
            "read_write_calibration": rw_results,
            "oracle_capacity": oracle_results,
            "vram_peak_gb": float(torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0,
        }, f, indent=2)
    print(f"=== Saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
