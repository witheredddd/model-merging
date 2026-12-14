"""MHRON V8.3 Step 2: Bottleneck-Free Direct Reconstruction Upper Bound (Phi -> alpha_hat).
Tests whether the current functional fingerprint (x_even [5155], s_hat [128x768]) retains
sufficient information to recover non-negative executable RW micro-basis coefficients BEFORE
any 32D/64D hyperbolic compression, comparing:
  - `Direct-Signed`: x_even + signed op_branch(s_hat)  [NO P_odd network]
  - `Direct-Even`:   x_even + even-symmetrized 0.5*(op_branch(s_hat) + op_branch(-s_hat))
Evaluated on blind `audit3_int` across Anchor, Cross-View Re-encoded, Unseen Synthetic, and
Blind Synthetic RW Execution FVU.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import ARTIFACTS_DIR as B512_ARTIFACTS_DIR
from stage2_b5_b12 import BLOCKS_8, REPORTS_DIR as B512_REPORTS_DIR
from stage2_b5_b12.p4_region_jacobian_native_audit import gram_fvu
from stage2_final.g1_factor_discovery import Entmax15Fn
from stage2_pre_ec.provenance_v82 import (
    assert_upstream_provenance,
    check_disk_budget,
    compute_transitive_stage_provenance,
)
from stage2_slim.gate1b_train_space import activate_phys
from stage2_slim.models import ResBlock
from stage2_v80.data_splits import (
    DEVICE,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    load_experts,
    load_v71_probe,
)
from stage2_v83 import ARTIFACTS_DIR, B512_CACHE_DIR, REPORTS_DIR, V83_CACHE_DIR
from stage2_v83.step1_v83_microbasis_and_dataset import (
    collapse_alpha_to_unique_rw_slots,
    eval_unique_slots,
)


class Entmax15STEFn(torch.autograd.Function):
    """Exact Entmax15 forward with Softmax wakeup gradient floor so off-support logits do not die under quadratic loss."""

    @staticmethod
    def forward(ctx, z: torch.Tensor) -> torch.Tensor:
        p_ent = Entmax15Fn.apply(z)
        p_sm = F.softmax(z.detach().float(), dim=-1).to(z.dtype)
        ctx.save_for_backward(p_ent, p_sm)
        return p_ent

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        p_ent, p_sm = ctx.saved_tensors
        work_dtype = torch.float64 if grad_out.dtype == torch.float64 else torch.float32
        g_w = grad_out.to(work_dtype)
        s = torch.sqrt(p_ent.to(work_dtype).clamp_min(0.0)) + 0.15 * torch.sqrt(p_sm.to(work_dtype).clamp_min(1e-12))
        dot = (s * g_w).sum(dim=-1, keepdim=True)
        denom = s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return (s * (g_w - dot / denom)).to(grad_out.dtype)


class NonNegativeBlockHeads(nn.Module):
    """Sparse non-negative micro-basis decoder heads: alpha_hat = Softplus(g_l(h)) * Entmax15(W_l(h))."""

    def __init__(self, hidden_dim: int, m_l_by_block: Dict[int, int]):
        super().__init__()
        self.gain_heads = nn.ModuleDict({str(b): nn.Linear(hidden_dim, 1) for b in BLOCKS_8})
        self.logit_heads = nn.ModuleDict({str(b): nn.Linear(hidden_dim, m_l_by_block[b]) for b in BLOCKS_8})
        for b in BLOCKS_8:
            nn.init.zeros_(self.gain_heads[str(b)].weight)
            nn.init.constant_(self.gain_heads[str(b)].bias, math.log(math.e - 1.0))
            nn.init.normal_(self.logit_heads[str(b)].weight, std=0.02)
            nn.init.zeros_(self.logit_heads[str(b)].bias)

    def forward(self, h: torch.Tensor, block: int) -> torch.Tensor:
        scale = F.softplus(self.gain_heads[str(block)](h))
        probs = Entmax15STEFn.apply(self.logit_heads[str(block)](h))
        return scale * probs


class DirectUpperBoundModel(nn.Module):
    """Bottleneck-free 512D direct Phi -> NonNegative micro-basis decoder (Signed vs Even op branch)."""

    def __init__(
        self,
        op_mode: str,
        m_l_by_block: Dict[int, int],
        even_dim: int = 5155,
        n_phi: int = 128,
        d_model: int = 768,
        hidden_dim: int = 512,
    ):
        super().__init__()
        assert op_mode in ("signed", "even")
        self.op_mode = op_mode
        self.register_buffer("even_mean", torch.zeros(even_dim))
        self.register_buffer("even_std", torch.ones(even_dim))
        self.op_scale = math.sqrt(float(n_phi * d_model))

        self.even_tower = nn.Sequential(
            nn.Linear(even_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            nn.Linear(512, 256),
        )
        self.op_col = nn.Linear(d_model, 128, bias=False)
        self.op_row = nn.Linear(n_phi, 32, bias=False)
        self.op_mlp = nn.Sequential(
            nn.Linear(32 * 128, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            ResBlock(512),
            nn.Linear(512, 256),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, hidden_dim),
            nn.SiLU(),
            ResBlock(hidden_dim),
            ResBlock(hidden_dim),
        )
        self.dec_heads = NonNegativeBlockHeads(hidden_dim, m_l_by_block)

    def set_even_stats(self, x_even: torch.Tensor) -> None:
        self.even_mean.copy_(x_even.mean(dim=0).to(self.even_mean.device))
        self.even_std.copy_(x_even.std(dim=0).clamp_min(1e-4).to(self.even_std.device))

    def _op_branch(self, s_hat: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.op_col(s_hat * self.op_scale))
        h = F.silu(self.op_row(h.transpose(1, 2)))
        return self.op_mlp(h.flatten(1))

    def encode_hidden(self, x_even: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        xn = (x_even - self.even_mean) / self.even_std
        h_e = self.even_tower(xn)
        if self.op_mode == "signed":
            h_op = self._op_branch(s_hat)
        else:
            h_op = 0.5 * (self._op_branch(s_hat) + self._op_branch(-s_hat))
        return self.fusion(torch.cat((h_e, h_op), dim=-1))

    def decode_block_from_hidden(self, h: torch.Tensor, block: int) -> torch.Tensor:
        return self.dec_heads(h, block)


@torch.no_grad()
def evaluate_physical_rw_fvu(
    pred_alpha_by_b: Dict[int, torch.Tensor],
    true_alpha_by_b: Dict[int, torch.Tensor],
    micro: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    eps0_rms: float,
) -> dict:
    """Execute predicted and true micro-basis coefficients through R_l^(0) on blind audit3_int hidden states."""
    fvus, cos_c, l0_preds, l0_trues, min_alphas = [], [], [], [], []
    for b in BLOCKS_8:
        bas = micro["basis_by_block"][b]
        r_mat = bas["R_mat"].to(DEVICE)
        h_b = h_aud_by_b[b].to(DEVICE)
        eps_tot = (eps0_rms ** 2) * float(len(h_b))

        r_u = bas["prim_r"].to(DEVICE)
        b_u = bas["prim_b"].to(DEVICE)
        tau_u = bas["prim_tau"].to(DEVICE)
        w_u = bas["prim_w"].to(DEVICE)
        a_u = torch.empty((len(h_b), bas["p_l_unique"]), device=DEVICE, dtype=torch.float32)
        for p0 in range(0, len(h_b), 4096):
            p1 = min(len(h_b), p0 + 4096)
            pre_c = F.linear(h_b[p0:p1], r_u, b_u)
            a_u[p0:p1] = pre_c * (pre_c > tau_u)
        del r_u, b_u, tau_u

        pa = pred_alpha_by_b[b].to(DEVICE)
        ta = true_alpha_by_b[b].to(DEVICE)
        min_alphas.append(float(pa.min()))
        for idx in range(len(pa)):
            cp = r_mat @ pa[idx]
            ct = r_mat @ ta[idx]
            kp = cp.abs() > 1e-12
            kt = ct.abs() > 1e-12
            n_kp = int(kp.sum().item())
            n_kt = int(kt.sum().item())
            l0_preds.append(n_kp)
            l0_trues.append(n_kt)
            yp = (a_u[:, kp] @ (w_u[kp] * cp[kp][:, None])) if n_kp > 0 else torch.zeros_like(h_b)
            yt = (a_u[:, kt] @ (w_u[kt] * ct[kt][:, None])) if n_kt > 0 else torch.zeros_like(h_b)
            fvu = float((yp - yt).square().sum(dtype=torch.float64)) / max(float(yt.square().sum(dtype=torch.float64)) + eps_tot, 1e-12)
            fvus.append(fvu)
            cos_c.append(float(F.cosine_similarity(cp.unsqueeze(0), ct.unsqueeze(0)).item()))

        del a_u, w_u, r_mat
        torch.cuda.empty_cache()

    arr = np.array(fvus, dtype=np.float64)
    return {
        "n_evaluated": int(len(arr)),
        "rw_exec_fvu_mean": round(float(arr.mean()), 5),
        "rw_exec_fvu_median": round(float(np.median(arr)), 5),
        "rw_exec_fvu_p90": round(float(np.quantile(arr, 0.90)), 5),
        "rw_exec_pass_le_005": round(float((arr <= 0.05).mean()), 4),
        "rw_exec_pass_le_010": round(float((arr <= 0.10).mean()), 4),
        "rw_exec_pass_le_015": round(float((arr <= 0.15).mean()), 4),
        "prim_coeff_cos_mean": round(float(np.mean(cos_c)), 4),
        "pred_unique_prim_l0_mean": round(float(np.mean(l0_preds)), 1),
        "true_unique_prim_l0_mean": round(float(np.mean(l0_trues)), 1),
        "min_pred_alpha_global": float(min(min_alphas)),
    }


def train_and_eval_direct(
    op_mode: str,
    fp_ab: dict,
    ds_pack: dict,
    mb_pack: dict,
    h_aud_by_b: Dict[int, torch.Tensor],
    epochs: int = 320,
    seed: int = 2026,
) -> Tuple[dict, dict]:
    torch.manual_seed(seed)
    t0 = time.time()
    micro = mb_pack["micro"]
    grams_gpu = {k: v.to(DEVICE) for k, v in mb_pack["grams"].items()}
    eps0_rms = float(mb_pack["eps0_rms"])
    m_l_by_blk = {b: micro["basis_by_block"][b]["m_l"] for b in BLOCKS_8}

    model = DirectUpperBoundModel(op_mode=op_mode, m_l_by_block=m_l_by_blk).to(DEVICE)
    xA, sA = fp_ab["x_even_A"].to(DEVICE), fp_ab["s_hat_A"].to(DEVICE)
    xB, sB = fp_ab["x_even_B"].to(DEVICE), fp_ab["s_hat_B"].to(DEVICE)
    model.set_even_stats(torch.cat((xA, xB), dim=0))

    real_subviews = ds_pack["real_subviews"]
    sub_keys = [k for k in real_subviews.keys() if k.startswith("A_sub") or k.startswith("B_sub")]
    synth_tr = ds_pack["synth_train"]
    synth_ho = ds_pack["synth_holdout"]

    xVal, sVal = fp_ab["x_even_val"].to(DEVICE), fp_ab["s_hat_val"].to(DEVICE)
    xVal64, sVal64 = real_subviews["val_64"]["x_even"].to(DEVICE), real_subviews["val_64"]["s_hat"].to(DEVICE)
    xAud, sAud = fp_ab["x_even_aud"].to(DEVICE), fp_ab["s_hat_aud"].to(DEVICE)
    xHoVal, sHoVal = synth_ho["x_even_val"].to(DEVICE), synth_ho["s_hat_val"].to(DEVICE)
    xHoAud, sHoAud = synth_ho["x_even_aud"].to(DEVICE), synth_ho["s_hat_aud"].to(DEVICE)

    xSynA, sSynA = synth_tr["x_even_A"].to(DEVICE), synth_tr["s_hat_A"].to(DEVICE)
    xSynB, sSynB = synth_tr["x_even_B"].to(DEVICE), synth_tr["s_hat_B"].to(DEVICE)

    fids_gpu = {b: torch.tensor(micro["fids_by_block"][b], device=DEVICE, dtype=torch.long) for b in BLOCKS_8}
    alpha_true_gpu = {b: micro["alpha_true_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    syn_tr_a_gpu = {b: synth_tr["alphas_by_block"][b].to(DEVICE) for b in BLOCKS_8}
    syn_ho_a_gpu = {b: synth_ho["alphas_by_block"][b].to(DEVICE) for b in BLOCKS_8}

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-5)

    best_val = float("inf")
    best_state = None
    best_ep = -1

    n_syn_b = len(synth_tr["alphas_by_block"][5])
    n_ho_b = len(synth_ho["alphas_by_block"][5])

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # Cycle across real views + 1 rotated real subview + both synthetic training views
        sk = sub_keys[(ep - 1) % len(sub_keys)]
        xSub = real_subviews[sk]["x_even"].to(DEVICE)
        sSub = real_subviews[sk]["s_hat"].to(DEVICE)
        g_sub = "train_fp_a" if sk.startswith("A_") else "train_fp_b"

        if ep % 2 == 1:
            xReal, sReal, gReal = xA, sA, "train_fp_a"
            xSyn, sSyn, gSyn = xSynA, sSynA, "train_fp_a"
        else:
            xReal, sReal, gReal = xB, sB, "train_fp_b"
            xSyn, sSyn, gSyn = xSynB, sSynB, "train_fp_b"

        hReal = model.encode_hidden(xReal, sReal)
        hSub = model.encode_hidden(xSub, sSub)
        hSyn = model.encode_hidden(xSyn, sSyn)

        loss = xReal.new_zeros(())
        for b_idx, b in enumerate(BLOCKS_8):
            fids = fids_gpu[b]
            a_t = alpha_true_gpu[b]
            pReal = model.decode_block_from_hidden(hReal[fids], b)
            pSub = model.decode_block_from_hidden(hSub[fids], b)
            s_off, s_end = b_idx * n_syn_b, (b_idx + 1) * n_syn_b
            pSyn = model.decode_block_from_hidden(hSyn[s_off:s_end], b)

            l_r = gram_fvu(pReal, a_t, grams_gpu[(gReal, b)], eps0_rms).mean()
            l_sb = gram_fvu(pSub, a_t, grams_gpu[(g_sub, b)], eps0_rms).mean()
            l_sy = gram_fvu(pSyn, syn_tr_a_gpu[b], grams_gpu[(gSyn, b)], eps0_rms).mean()
            loss = loss + (l_r + 0.85 * l_sb + 1.0 * l_sy) / float(len(BLOCKS_8))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 20 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                hv, hv64, hho = model.encode_hidden(xVal, sVal), model.encode_hidden(xVal64, sVal64), model.encode_hidden(xHoVal, sHoVal)
                fv_r, fv_64, fv_sy = [], [], []
                for b_idx, b in enumerate(BLOCKS_8):
                    fids = fids_gpu[b]
                    mV = grams_gpu[("val_b_fp", b)]
                    fv_r.append(float(gram_fvu(model.decode_block_from_hidden(hv[fids], b), alpha_true_gpu[b], mV, eps0_rms).mean()))
                    fv_64.append(float(gram_fvu(model.decode_block_from_hidden(hv64[fids], b), alpha_true_gpu[b], mV, eps0_rms).mean()))
                    s0, s1 = b_idx * n_ho_b, (b_idx + 1) * n_ho_b
                    fv_sy.append(float(gram_fvu(model.decode_block_from_hidden(hho[s0:s1], b), syn_ho_a_gpu[b], mV, eps0_rms).mean()))
                sc = 0.4 * float(np.mean(fv_r)) + 0.3 * float(np.mean(fv_64)) + 0.3 * float(np.mean(fv_sy))
                if sc < best_val:
                    best_val = sc
                    best_state = copy.deepcopy(model.state_dict())
                    best_ep = ep

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        h_anc = model.encode_hidden(xA, sA)
        h_aud = model.encode_hidden(xAud, sAud)
        h_ho_val = model.encode_hidden(xHoVal, sHoVal)
        h_ho_aud = model.encode_hidden(xHoAud, sHoAud)

        anc_fvu_l, cv_fvu_l, ho_val_fvu_l, ho_aud_fvu_l = [], [], [], []
        pred_cv_by_b, pred_ho_aud_by_b = {}, {}
        ho_aud_intra_fvu, ho_aud_cross_fvu = [], []
        for b_idx, b in enumerate(BLOCKS_8):
            fids = fids_gpu[b]
            mA = grams_gpu[("audit3_int", b)]
            mV = grams_gpu[("val_b_fp", b)]
            p_anc = model.decode_block_from_hidden(h_anc[fids], b)
            p_cv = model.decode_block_from_hidden(h_aud[fids], b)
            pred_cv_by_b[b] = p_cv.cpu()
            anc_fvu_l.extend(gram_fvu(p_anc, alpha_true_gpu[b], mA, eps0_rms).cpu().tolist())
            cv_fvu_l.extend(gram_fvu(p_cv, alpha_true_gpu[b], mA, eps0_rms).cpu().tolist())

            s0, s1 = b_idx * n_ho_b, (b_idx + 1) * n_ho_b
            p_hv = model.decode_block_from_hidden(h_ho_val[s0:s1], b)
            p_ha = model.decode_block_from_hidden(h_ho_aud[s0:s1], b)
            pred_ho_aud_by_b[b] = p_ha.cpu()
            ho_val_fvu_l.extend(gram_fvu(p_hv, syn_ho_a_gpu[b], mV, eps0_rms).cpu().tolist())
            fv_ha = gram_fvu(p_ha, syn_ho_a_gpu[b], mA, eps0_rms).cpu().tolist()
            ho_aud_fvu_l.extend(fv_ha)
            flags_b = synth_ho["is_cross_task"][s0:s1]
            for val, flg in zip(fv_ha, flags_b):
                if flg:
                    ho_aud_cross_fvu.append(val)
                else:
                    ho_aud_intra_fvu.append(val)

    rw_cv = evaluate_physical_rw_fvu(pred_cv_by_b, micro["alpha_true_by_block"], micro, h_aud_by_b, eps0_rms)
    rw_syn = evaluate_physical_rw_fvu(pred_ho_aud_by_b, synth_ho["alphas_by_block"], micro, h_aud_by_b, eps0_rms)

    rep = {
        "op_mode": op_mode,
        "best_val_epoch": best_ep,
        "best_val_composite_fvu": round(best_val, 5),
        "test1_anchor_gram_fvu_mean": round(float(np.mean(anc_fvu_l)), 5),
        "test2_cross_view_audit_gram_fvu_mean": round(float(np.mean(cv_fvu_l)), 5),
        "test2_cross_view_audit_gram_fvu_median": round(float(np.median(cv_fvu_l)), 5),
        "test2_cross_view_audit_gram_fvu_p90": round(float(np.quantile(cv_fvu_l, 0.90)), 5),
        "test2_cross_view_physical_rw": rw_cv,
        "test3_unseen_synth_val_gram_fvu_mean": round(float(np.mean(ho_val_fvu_l)), 5),
        "test4_blind_synth_audit_gram_fvu_mean": round(float(np.mean(ho_aud_fvu_l)), 5),
        "test4_blind_synth_intra_gram_fvu_mean": round(float(np.mean(ho_aud_intra_fvu)), 5),
        "test4_blind_synth_cross_gram_fvu_mean": round(float(np.mean(ho_aud_cross_fvu)), 5),
        "test4_blind_synth_physical_rw": rw_syn,
        "runtime_sec": round(time.time() - t0, 2),
    }
    print(
        f"  [Direct-{op_mode:6s}] ep={best_ep:03d} | val={best_val:.4f} | "
        f"T1_anc={rep['test1_anchor_gram_fvu_mean']:.4f} | T2_cv_gram={rep['test2_cross_view_audit_gram_fvu_mean']:.4f} "
        f"T2_rw={rw_cv['rw_exec_fvu_mean']:.4f} | T3_synVal={rep['test3_unseen_synth_val_gram_fvu_mean']:.4f} | "
        f"T4_synAud={rep['test4_blind_synth_audit_gram_fvu_mean']:.4f} (rw={rw_syn['rw_exec_fvu_mean']:.4f}) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return rep, {k: v.cpu() for k, v in best_state.items()}


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t0 = time.time()

    check_disk_budget("/root/autodl-tmp")
    manifest = json.loads((B512_REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    step1_rep = json.loads((REPORTS_DIR / "step1_v83_microbasis_dataset_report.json").read_text())
    v71_sha = sup.sha256_file(V71_CACHE_PATH)

    probes = torch.load(B512_CACHE_DIR / "probes_base_B5_B12.pt", map_location="cpu", weights_only=False)
    fp_ab = torch.load(B512_CACHE_DIR / "g2_fingerprints_ab_b5_b12.pt", map_location="cpu", weights_only=False)
    mb_pack = torch.load(V83_CACHE_DIR / "v83_micro_and_grams.pt", map_location="cpu", weights_only=False)
    ds_pack = torch.load(V83_CACHE_DIR / "v83_paired_dataset.pt", map_location="cpu", weights_only=False)

    tok_sub_42 = probes["tok_sub_indices"]
    h_aud_by_b = {
        b: probes["splits"]["audit3_int"]["h"][b][:, tok_sub_42, :].reshape(-1, 768).float()
        for b in BLOCKS_8
    }

    rep_signed, st_signed = train_and_eval_direct("signed", fp_ab, ds_pack, mb_pack, h_aud_by_b)
    rep_even, st_even = train_and_eval_direct("even", fp_ab, ds_pack, mb_pack, h_aud_by_b)

    winning_mode = "signed" if rep_signed["best_val_composite_fvu"] <= rep_even["best_val_composite_fvu"] else "even"
    print(f"[V8.3 Step 2] Bottleneck-free Direct Upper Bound COMPLETE | Winner on val_b_fp: {winning_mode}", flush=True)

    atomic_save({"signed_state": st_signed, "even_state": st_even, "winning_op_mode": winning_mode}, ARTIFACTS_DIR / "v83_direct_upper_bound.pt")

    prov = compute_transitive_stage_provenance(
        "Step2_V83_Direct_Upper_Bound",
        Path(__file__),
        data_hashes={"v71_probe_sha256": v71_sha, "step1_upstream_H_unified": step1_rep["provenance"]["H_unified"]},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        config_obj={"epochs": 320, "modes": ["signed", "even"], "winning_op_mode": winning_mode},
    )
    out = {
        "purpose": "Verify whether current functional fingerprint (x_even, s_hat) preserves sufficient information to recover executable non-negative RW micro-basis coefficients without a hyperbolic bottleneck.",
        "winning_op_mode_on_val_b_fp": winning_mode,
        "direct_signed": rep_signed,
        "direct_even": rep_even,
        "provenance": prov,
        "runtime_sec": round(time.time() - t0, 2),
    }
    atomic_json(out, REPORTS_DIR / "step2_v83_direct_upper_bound_report.json")


if __name__ == "__main__":
    main()
