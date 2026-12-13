"""MHRON V8.0 Full B5-B12 Stage II — Step 2: 8-Block Base Probe Extraction & Gate G1 Factor Discovery.

Fixes incorporated from static audit:
  1) Strict out-of-sample S_M2M protocol: select top-3 partners and fit 3x3 ridge weights strictly on
     val_b_fp, freeze those maps/coefficients, and evaluate out-of-sample R^2_M2M on audit3_int (with
     500 row-permuted View-B null tests running the identical val_b_fp->audit3_int protocol).
  2) Dual bootstrap 95% CIs on audit3_int: both 24-module cluster bootstrap and 192-image task-stratified
     bootstrap (including 16 paired null permutations for stratified image excess CI).
  3) Explicit note clarifying image-level context gates g_m(x) are training-only auxiliary regularizers.
  4) Unified cryptographic provenance H = SHA256(H_data, H_weights, H_code, H_config).
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import stage1_single_read_support as sup
from stage2_b5_b12 import ARTIFACTS_DIR, BLOCKS_8, CACHE_TMP_DIR, PKG_DIR, REPORTS_DIR
from stage2_b5_b12.provenance import compute_stage_provenance
from stage2_final.g1_factor_discovery import (
    collect_own_expert_eval,
    compute_many_to_many_coverage,
    evaluate_module_fvu,
    fit_module_factors,
    prepare_module_view_data,
)
from stage2_slim.gate1b_train_space import activate_phys
from stage2_v80.data_splits import (
    DEVICE,
    TASKS,
    V71_CACHE_PATH,
    atomic_json,
    atomic_save,
    get_split_indices,
    load_experts,
    load_v71_probe,
)


@torch.no_grad()
def build_or_load_probes_b5_b12(wrapper, probe: dict, manifest_sha: str, v71_sha: str) -> dict:
    """
    Extract strict FP32 base-stream h_ln2 across B5-B12 for all 5 Stage-II splits,
    saving 84 deterministic tokens/img to /tmp (~3.1 GB) to protect /root/autodl-tmp disk quota.
    """
    cache_path = CACHE_TMP_DIR / "probes_base_B5_B12.pt"
    if cache_path.exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        prov = obj.get("_provenance", {})
        if prov.get("v71_probe_sha256") == v71_sha:
            print(f"[G1 B5-B12] Loaded cached 8-block base probes: {cache_path}", flush=True)
            return obj

    print("[G1 B5-B12] Extracting strict FP32 base-stream h_ln2 for B5..B12...", flush=True)
    split_cfg = {
        "train_fp_a": 128,
        "train_fp_b": 128,
        "val_b_fp": 128,
        "audit3_sel": 64,
        "audit3_int": 64,
    }
    tok_84_orig = torch.tensor([0] + list(range(1, 197, 2))[:83], dtype=torch.long)
    tok_sub_indices = torch.arange(0, 84, 2, dtype=torch.long)  # 42/img inside [N_img, 84, 768]

    payload: Dict[str, object] = {
        "tok_84_orig_indices": tok_84_orig,
        "tok_sub_indices": tok_sub_indices,
        "blocks": list(BLOCKS_8),
        "splits": {},
        "_provenance": {"stage1_manifest_sha256": manifest_sha, "v71_probe_sha256": v71_sha},
    }
    v = wrapper.visual
    blocks = wrapper.block_indices

    for sname, n_per_task in split_cfg.items():
        idx_parts, dom_parts, lbl_parts, hb4_parts = [], [], [], []
        for t_idx in range(3):
            g_idx = get_split_indices(probe, sname, t_idx, n_imgs=n_per_task, seed=2026)
            idx_parts.append(g_idx)
            dom_parts.append(torch.full((len(g_idx),), t_idx, dtype=torch.long))
            lbl_parts.append(probe["labels"][g_idx].long())
            hb4_parts.append(probe["hb4"][:, g_idx].float())
        hb4_cat = torch.cat(hb4_parts, dim=1)
        n_img = hb4_cat.shape[1]

        h_by_block = {b: torch.empty((n_img, 84, 768), dtype=torch.float32) for b in BLOCKS_8}
        with torch.amp.autocast(device_type="cuda", enabled=False):
            for p0 in range(0, n_img, 32):
                p1 = min(n_img, p0 + 32)
                x = hb4_cat[:, p0:p1].to(DEVICE).float()
                for l_idx, blk_num in enumerate(BLOCKS_8):
                    blk = v.transformer.resblocks[blocks[l_idx]]
                    mlp = blk.mlp
                    x_mid = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    h_l = blk.ln_2(x_mid)
                    h_by_block[blk_num][p0:p1] = h_l[tok_84_orig].permute(1, 0, 2).cpu()
                    if l_idx < len(BLOCKS_8) - 1:
                        x = x_mid + blk.ls_2(mlp(h_l)).float()

        payload["splits"][sname] = {
            "global_indices": torch.cat(idx_parts, dim=0),
            "task_ids": torch.cat(dom_parts, dim=0),
            "labels": torch.cat(lbl_parts, dim=0),
            "h": h_by_block,
        }
        print(f"  extracted {sname}: {n_img} imgs x 84 tokens x 8 blocks", flush=True)

    CACHE_TMP_DIR.mkdir(parents=True, exist_ok=True)
    atomic_save(payload, cache_path)
    return payload


def _fit_ridge_maps_on_gram(
    g_aa: torch.Tensor,
    g_bb: torch.Tensor,
    g_ab: torch.Tensor,
    eps_tot: float,
    top_r: int,
    ridge_lam: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit top-r unsigned partner indices and ridge coefficients on Q_map."""
    k_a, k_b = g_ab.shape
    en_a = g_aa.diagonal().clamp_min(0.0)
    en_b = g_bb.diagonal().clamp_min(0.0)
    rms_a = (en_a + eps_tot).sqrt()
    rms_b = (en_b + eps_tot).sqrt()
    sim_ab = g_ab.abs() / (rms_a[:, None] * rms_b[None, :] + 1e-12)

    r_b = min(top_r, k_b)
    top_b = sim_ab.topk(r_b, dim=1).indices  # [K_a, r_b]
    coef_ab = torch.empty((k_a, r_b), device=g_aa.device, dtype=torch.float32)
    eye_rb = torch.eye(r_b, device=g_aa.device, dtype=torch.float32)
    for ai in range(k_a):
        cols = top_b[ai]
        sub_g = g_bb[cols][:, cols]
        rhs = g_ab[ai, cols]
        reg = ridge_lam * sub_g.diagonal().mean().clamp_min(1e-6)
        coef_ab[ai] = torch.linalg.solve(sub_g + reg * eye_rb, rhs)

    r_a = min(top_r, k_a)
    top_a = sim_ab.T.topk(r_a, dim=1).indices  # [K_b, r_a]
    coef_ba = torch.empty((k_b, r_a), device=g_aa.device, dtype=torch.float32)
    eye_ra = torch.eye(r_a, device=g_aa.device, dtype=torch.float32)
    for bi in range(k_b):
        cols = top_a[bi]
        sub_g = g_aa[cols][:, cols]
        rhs = g_ab[cols, bi]
        reg = ridge_lam * sub_g.diagonal().mean().clamp_min(1e-6)
        coef_ba[bi] = torch.linalg.solve(sub_g + reg * eye_ra, rhs)

    return top_b, coef_ab, top_a, coef_ba


def _eval_frozen_maps_on_gram(
    g_aa: torch.Tensor,
    g_bb: torch.Tensor,
    g_ab: torch.Tensor,
    top_b: torch.Tensor,
    coef_ab: torch.Tensor,
    top_a: torch.Tensor,
    coef_ba: torch.Tensor,
    eps_tot: float,
) -> Tuple[float, float, float, float]:
    """
    Evaluate frozen out-of-sample (top_b, coef_ab) and (top_a, coef_ba) on test Gram (g_aa, g_bb, g_ab).
    Returns: (s_m2m_unclamped, s_m2m_clamped01, res_sum_tot, en_sum_tot) where R^2_unclamped = 1 - res_sum / en_sum.
    """
    en_a = g_aa.diagonal().clamp_min(0.0)
    en_b = g_bb.diagonal().clamp_min(0.0)

    # A -> B vectorized
    sub_b = g_bb[top_b[:, :, None], top_b[:, None, :]]                 # [K_a, r_b, r_b]
    rhs_ab = torch.gather(g_ab, 1, top_b)                              # [K_a, r_b]
    quad_ab = torch.einsum("kr,krs,ks->k", coef_ab, sub_b, coef_ab)
    res_a = (en_a - 2.0 * (coef_ab * rhs_ab).sum(dim=1) + quad_ab).clamp_min(0.0)

    # B -> A vectorized
    sub_a = g_aa[top_a[:, :, None], top_a[:, None, :]]                 # [K_b, r_a, r_a]
    rhs_ba = torch.gather(g_ab.T, 1, top_a)                            # [K_b, r_a]
    quad_ba = torch.einsum("kr,krs,ks->k", coef_ba, sub_a, coef_ba)
    res_b = (en_b - 2.0 * (coef_ba * rhs_ba).sum(dim=1) + quad_ba).clamp_min(0.0)

    en_sum_a = en_a.sum().clamp_min(1e-12)
    en_sum_b = en_b.sum().clamp_min(1e-12)
    r2_ab_un = 1.0 - float(res_a.sum() / (en_sum_a + eps_tot))
    r2_ba_un = 1.0 - float(res_b.sum() / (en_sum_b + eps_tot))
    s_unclamped = 0.5 * (r2_ab_un + r2_ba_un)

    r2_ab_cl = (1.0 - res_a / (en_a + eps_tot)).clamp(0.0, 1.0)
    r2_ba_cl = (1.0 - res_b / (en_b + eps_tot)).clamp(0.0, 1.0)
    s_clamped = 0.5 * (float((r2_ab_cl * en_a).sum() / en_sum_a) + float((r2_ba_cl * en_b).sum() / en_sum_b))
    res_tot = float(res_a.sum() + res_b.sum())
    en_tot = float(en_sum_a + en_sum_b)
    return s_unclamped, s_clamped, res_tot, en_tot


@torch.no_grad()
def compute_oos_many_to_many_coverage(
    fit_a: dict,
    fit_b: dict,
    q_map_val_3d: torch.Tensor,
    q_test_aud_3d: torch.Tensor,
    th: torch.Tensor,
    eps0_rms: float,
    top_r: int = 3,
    ridge_lam: float = 1e-2,
    n_perm_rows: int = 500,
    n_img_boot_perms: int = 16,
    perm_seed: int = 2026,
) -> dict:
    """
    Strict out-of-sample Many-to-Many Sparse Functional Coverage:
      1) Fit top-3 partner indices & 3x3 ridge weights strictly on Q_map = val_b_fp.
      2) Freeze maps/coefficients and evaluate out-of-sample R^2_M2M on Q_test = audit3_int.
      3) Run 500 row-permuted View-B null tests through the EXACT same val_b_fp-fit -> audit3_int-eval pipeline.
      4) Return exact per-image (res_img, en_img) arrays for stratified 192-image bootstrap CIs.
    """
    idx_a = fit_a["act_idx"].to(DEVICE)
    pi_a_full = fit_a["pi"].to(DEVICE)[:, fit_a["p_bar"].to(DEVICE) >= 1e-3]
    idx_b = fit_b["act_idx"].to(DEVICE)
    pi_b_full = fit_b["pi"].to(DEVICE)[:, fit_b["p_bar"].to(DEVICE) >= 1e-3]

    all_idx = torch.unique(torch.cat((idx_a, idx_b), dim=0))
    pos_map = torch.full((th.shape[0],), -1, device=DEVICE, dtype=torch.long)
    pos_map[all_idx] = torch.arange(len(all_idx), device=DEVICE)

    pi_a = torch.zeros((len(all_idx), pi_a_full.shape[1]), device=DEVICE, dtype=torch.float32)
    pi_a[pos_map[idx_a]] = pi_a_full
    pi_b = torch.zeros((len(all_idx), pi_b_full.shape[1]), device=DEVICE, dtype=torch.float32)
    pi_b[pos_map[idx_b]] = pi_b_full

    k_a = pi_a.shape[1]
    k_b = pi_b.shape[1]
    th_u = th[all_idx]
    w_u = th_u[:, 770:]
    ww_u = w_u @ w_u.T

    # 1) Q_map (val_b_fp) total Gram [|U|, |U|]
    qv = q_map_val_3d.reshape(-1, 768).to(DEVICE)
    n_tok_val = float(len(qv))
    eps_val = (eps0_rms ** 2) * n_tok_val
    m_val = torch.zeros((len(all_idx), len(all_idx)), device=DEVICE, dtype=torch.float32)
    for qc in qv.split(2048):
        ac = activate_phys(qc, th_u)
        m_val.addmm_(ac.T, ac)
    m_val.mul_(ww_u)
    m_val_pia = m_val @ pi_a
    g_aa_val = pi_a.T @ m_val_pia

    # 2) Pre-generate n_perm_rows permuted pi_b matrices; compute per-image Grams on audit3_int for obs + n_img_boot_perms
    n_img_aud = int(q_test_aud_3d.shape[0])
    n_sub_aud = int(q_test_aud_3d.shape[1])
    eps_img = (eps0_rms ** 2) * float(n_sub_aud)
    eps_aud = (eps0_rms ** 2) * float(n_img_aud * n_sub_aud)

    gen_p = torch.Generator(device=DEVICE).manual_seed(perm_seed)
    b_rows = pos_map[idx_b]
    n_b = len(idx_b)
    perm_mats: List[torch.Tensor] = [pi_b]
    for _ in range(n_perm_rows):
        pb = torch.zeros_like(pi_b)
        pb[b_rows[torch.randperm(n_b, generator=gen_p, device=DEVICE)]] = pi_b_full
        perm_mats.append(pb)

    n_boot_models = 1 + min(n_img_boot_perms, n_perm_rows)
    pi_boot_stack = torch.cat([pi_a] + perm_mats[:n_boot_models], dim=1)  # [|U|, K_a + n_boot_models * K_b]

    # Fit val_b_fp maps first for obs + n_img_boot_perms (and all n_perm_rows after m_aud is accumulated)
    m_aud = torch.zeros_like(m_val)
    img_en_a = np.zeros(n_img_aud, dtype=np.float64)
    img_en_b = np.zeros((n_boot_models, n_img_aud), dtype=np.float64)
    img_res_ab = np.zeros((n_boot_models, n_img_aud), dtype=np.float64)
    img_res_ba = np.zeros((n_boot_models, n_img_aud), dtype=np.float64)

    # Fit val_b_fp maps for the n_boot_models (idx 0 = obs, 1.. = first n_img_boot_perms nulls)
    boot_maps = []
    for mi in range(n_boot_models):
        pb = perm_mats[mi]
        m_v_b = m_val @ pb
        g_bb_v = pb.T @ m_v_b
        g_ab_v = pi_a.T @ m_v_b
        boot_maps.append(_fit_ridge_maps_on_gram(g_aa_val, g_bb_v, g_ab_v, eps_val, top_r, ridge_lam))

    for i_img in range(n_img_aud):
        hi = q_test_aud_3d[i_img].to(DEVICE)
        ai = activate_phys(hi, th_u)
        m_i = (ai.T @ ai) * ww_u
        m_aud.add_(m_i)

        proj_i = pi_boot_stack.T @ (m_i @ pi_boot_stack)
        g_aa_i = proj_i[:k_a, :k_a]
        en_a_i = g_aa_i.diagonal().clamp_min(0.0)
        img_en_a[i_img] = float(en_a_i.sum())

        for mi in range(n_boot_models):
            s0 = k_a + mi * k_b
            s1 = s0 + k_b
            g_bb_i = proj_i[s0:s1, s0:s1]
            g_ab_i = proj_i[:k_a, s0:s1]
            en_b_i = g_bb_i.diagonal().clamp_min(0.0)
            top_b, coef_ab, top_a, coef_ba = boot_maps[mi]

            sub_b = g_bb_i[top_b[:, :, None], top_b[:, None, :]]
            rhs_ab = torch.gather(g_ab_i, 1, top_b)
            res_a_i = (en_a_i - 2.0 * (coef_ab * rhs_ab).sum(dim=1) + torch.einsum("kr,krs,ks->k", coef_ab, sub_b, coef_ab)).clamp_min(0.0)

            sub_a = g_aa_i[top_a[:, :, None], top_a[:, None, :]]
            rhs_ba = torch.gather(g_ab_i.T, 1, top_a)
            res_b_i = (en_b_i - 2.0 * (coef_ba * rhs_ba).sum(dim=1) + torch.einsum("kr,krs,ks->k", coef_ba, sub_a, coef_ba)).clamp_min(0.0)

            img_en_b[mi, i_img] = float(en_b_i.sum())
            img_res_ab[mi, i_img] = float(res_a_i.sum())
            img_res_ba[mi, i_img] = float(res_b_i.sum())

    # Full-audit3_int evaluation for obs + all n_perm_rows
    m_aud_pia = m_aud @ pi_a
    g_aa_aud = pi_a.T @ m_aud_pia

    def run_single_oos(pb_mat: torch.Tensor) -> Tuple[float, float, float, float]:
        m_v_b = m_val @ pb_mat
        g_bb_v = pb_mat.T @ m_v_b
        g_ab_v = pi_a.T @ m_v_b
        tb, cab, ta, cba = _fit_ridge_maps_on_gram(g_aa_val, g_bb_v, g_ab_v, eps_val, top_r, ridge_lam)

        m_a_b = m_aud @ pb_mat
        g_bb_t = pb_mat.T @ m_a_b
        g_ab_t = pi_a.T @ m_a_b
        return _eval_frozen_maps_on_gram(g_aa_aud, g_bb_t, g_ab_t, tb, cab, ta, cba, eps_aud)

    obs_un, obs_cl, _, _ = run_single_oos(pi_b)
    null_un = np.empty(n_perm_rows, dtype=np.float64)
    null_cl = np.empty(n_perm_rows, dtype=np.float64)
    for pi_idx in range(n_perm_rows):
        nu, nc, _, _ = run_single_oos(perm_mats[1 + pi_idx])
        null_un[pi_idx] = nu
        null_cl[pi_idx] = nc

    return {
        "s_m2m_oos_obs": float(obs_un),
        "s_m2m_oos_clamped01_obs": float(obs_cl),
        "null_vals_oos": null_un,
        "s_m2m_oos_null_mean": float(null_un.mean()) if n_perm_rows > 0 else 0.0,
        "s_m2m_oos_null_std": float(null_un.std()) if n_perm_rows > 0 else 0.0,
        "s_m2m_oos_clamped01_null_mean": float(null_cl.mean()) if n_perm_rows > 0 else 0.0,
        "perm_p_one_sided": (1.0 + float(np.sum(null_un >= obs_un))) / float(n_perm_rows + 1),
        "eps_img": eps_img,
        "img_en_a": img_en_a,
        "img_en_b": img_en_b,
        "img_res_ab": img_res_ab,
        "img_res_ba": img_res_ba,
    }


def main() -> None:
    sup.disable_tf32()
    torch.manual_seed(2026)
    t_start = time.time()

    manifest = json.loads((REPORTS_DIR / "s1_b5_b12_manifest.json").read_text())
    phys = torch.load(CACHE_TMP_DIR / "stage1_b5_b12_phys.pt", map_location="cpu", weights_only=False)
    v71_sha = sup.sha256_file(V71_CACHE_PATH)
    assert phys["manifest_sha256"] == manifest["manifest_sha256"]
    assert phys["v71_probe_sha256"] == v71_sha

    enc, _ = sup.load_clip_and_heads((), device=DEVICE)
    wrapper = sup.FrozenCLIPMLPWrapper(enc.model.visual, block_indices=sup.DEFAULT_BLOCKS).cuda().eval().requires_grad_(False)
    experts = load_experts(DEVICE)
    probe = load_v71_probe(wrapper, enc.val_preprocess, experts)

    probes = build_or_load_probes_b5_b12(wrapper, probe, manifest["manifest_sha256"], v71_sha)
    tok_sub = probes["tok_sub_indices"]

    mod_rms_list = []
    with torch.no_grad():
        for b in BLOCKS_8:
            hb = probes["splits"]["train_fp_a"]["h"][b][:, tok_sub, :].reshape(-1, 768).float().to(DEVICE)
            for t_idx in range(3):
                th = phys["thetas"][(b, t_idx)].to(DEVICE)
                y = activate_phys(hb, th) @ th[:, 770:]
                mod_rms_list.append(float(y.square().sum(dim=1).mean().sqrt()))
    eps0_rms = float(1e-3 * np.median(mod_rms_list))
    eps0_rms = max(eps0_rms, 1e-6)
    print(f"[G1 B5-B12] Global eps0_rms across 24 modules = {eps0_rms:.6e}", flush=True)

    k_cap, beta_coh, ridge_lam = 64, 0.05, 1e-2
    fits_a, fits_b = {}, {}
    val_own_fvus, val_base_fvus, val_m2m_insample = [], [], []
    n_perm = 500
    n_img_boot_perms = 16
    n_boot = 2000
    n_mods = len(BLOCKS_8) * len(TASKS)

    audit_modules = {}
    null_mat = np.empty((n_mods, n_perm), dtype=np.float64)
    obs_m2m_list, obs_m2m_clamped_list = [], []
    aud_own_fvu_list, aud_own_rw_fvu_list, aud_base_fvu_list = [], [], []
    depth_profile: Dict[str, dict] = {}

    # For 192-image task-stratified bootstrap on audit3_int
    aud_task_ids = probes["splits"]["audit3_int"]["task_ids"].numpy()
    n_img_aud = len(aud_task_ids)
    n_bm = 1 + n_img_boot_perms
    img_en_a_all = np.zeros((n_mods, n_img_aud), dtype=np.float64)
    img_en_b_all = np.zeros((n_mods, n_bm, n_img_aud), dtype=np.float64)
    img_res_ab_all = np.zeros((n_mods, n_bm, n_img_aud), dtype=np.float64)
    img_res_ba_all = np.zeros((n_mods, n_bm, n_img_aud), dtype=np.float64)
    eps_img_ref = 0.0

    row_i = 0
    for b in BLOCKS_8:
        q_val_3d = probes["splits"]["val_b_fp"]["h"][b][:, tok_sub, :].float()
        q_aud_3d = probes["splits"]["audit3_int"]["h"][b][:, tok_sub, :].float()
        q_val_b = q_val_3d.reshape(-1, 768)
        q_aud_b = q_aud_3d.reshape(-1, 768)
        blk_own_fvu, blk_own_rw_fvu, blk_neff, blk_obs_m2m, blk_null_m2m = [], [], [], [], []

        for t_idx, task in enumerate(TASKS):
            th = phys["thetas"][(b, t_idx)].to(DEVICE)
            ob = phys["biases"][(b, t_idx)].to(DEVICE)

            va = prepare_module_view_data(probes, phys, "train_fp_a", b, t_idx)
            vb = prepare_module_view_data(probes, phys, "train_fp_b", b, t_idx)
            fa = fit_module_factors(va, k_cap, beta_coh, eps0_rms, seed=1000 + b * 10 + t_idx)
            fb = fit_module_factors(vb, k_cap, beta_coh, eps0_rms, seed=2000 + b * 10 + t_idx)
            fits_a[(b, t_idx)] = fa
            fits_b[(b, t_idx)] = fb

            h_own_v, tgt_own_v = collect_own_expert_eval(wrapper, experts, probe, probes, "val_b_fp", b, t_idx)
            ev_base_v = evaluate_module_fvu(fa, q_val_b, th, ob, eps0_rms)
            ev_own_v = evaluate_module_fvu(fa, h_own_v, th, ob, eps0_rms, y_true_override=tgt_own_v)
            m2m_v_in = compute_many_to_many_coverage(fa, fb, q_val_b, th, eps0_rms, ridge_lam=ridge_lam)
            val_base_fvus.append(ev_base_v["fvu_vs_stage1_rw"])
            val_own_fvus.append(ev_own_v["fvu_vs_true_expert"])
            val_m2m_insample.append(m2m_v_in["s_m2m_obs"])

            h_own_a, tgt_own_a = collect_own_expert_eval(wrapper, experts, probe, probes, "audit3_int", b, t_idx)
            ev_base_a = evaluate_module_fvu(fa, q_aud_b, th, ob, eps0_rms)
            ev_own_a = evaluate_module_fvu(fa, h_own_a, th, ob, eps0_rms, y_true_override=tgt_own_a)
            m2m_oos = compute_oos_many_to_many_coverage(
                fa, fb, q_val_3d, q_aud_3d, th, eps0_rms,
                top_r=3, ridge_lam=ridge_lam, n_perm_rows=n_perm, n_img_boot_perms=n_img_boot_perms,
                perm_seed=4000 + b * 10 + t_idx,
            )
            eps_img_ref = m2m_oos["eps_img"]

            aud_base_fvu_list.append(ev_base_a["fvu_vs_stage1_rw"])
            aud_own_rw_fvu_list.append(ev_own_a["fvu_vs_stage1_rw"])
            aud_own_fvu_list.append(ev_own_a["fvu_vs_true_expert"])
            obs_m2m_list.append(m2m_oos["s_m2m_oos_obs"])
            obs_m2m_clamped_list.append(m2m_oos["s_m2m_oos_clamped01_obs"])
            null_mat[row_i] = m2m_oos["null_vals_oos"]

            img_en_a_all[row_i] = m2m_oos["img_en_a"]
            img_en_b_all[row_i] = m2m_oos["img_en_b"]
            img_res_ab_all[row_i] = m2m_oos["img_res_ab"]
            img_res_ba_all[row_i] = m2m_oos["img_res_ba"]
            row_i += 1

            blk_own_fvu.append(ev_own_a["fvu_vs_true_expert"])
            blk_own_rw_fvu.append(ev_own_a["fvu_vs_stage1_rw"])
            blk_neff.append(fa["n_eff"])
            blk_obs_m2m.append(m2m_oos["s_m2m_oos_obs"])
            blk_null_m2m.append(m2m_oos["s_m2m_oos_null_mean"])

            mkey = f"B{b}_{task}"
            audit_modules[mkey] = {
                "n_active_prims_A": int(len(fa["act_idx"])),
                "n_active_prims_B": int(len(fb["act_idx"])),
                "n_eff_A": fa["n_eff"],
                "n_eff_B": fb["n_eff"],
                "max_energy_share_A": fa["max_energy_share"],
                "overlap_prim_frac_A": fa["overlap_prim_frac"],
                "mean_active_factors_per_prim_A": fa["mean_active_factors_per_prim"],
                "near_duplicate_rate_A": fa["near_duplicate_rate"],
                "val_own_fvu_vs_true_expert": round(ev_own_v["fvu_vs_true_expert"], 6),
                "val_s_m2m_insample": round(m2m_v_in["s_m2m_obs"], 4),
                "audit_base_fvu_vs_rw": round(ev_base_a["fvu_vs_stage1_rw"], 6),
                "audit_own_fvu_vs_rw": round(ev_own_a["fvu_vs_stage1_rw"], 6),
                "audit_own_fvu_vs_true_expert": round(ev_own_a["fvu_vs_true_expert"], 6),
                "audit_s_m2m_oos_obs": round(m2m_oos["s_m2m_oos_obs"], 4),
                "audit_s_m2m_oos_clamped01_obs": round(m2m_oos["s_m2m_oos_clamped01_obs"], 4),
                "audit_s_m2m_oos_null_mean": round(m2m_oos["s_m2m_oos_null_mean"], 4),
                "audit_s_m2m_oos_excess": round(m2m_oos["s_m2m_oos_obs"] - m2m_oos["s_m2m_oos_null_mean"], 4),
                "perm_p_one_sided": round(m2m_oos["perm_p_one_sided"], 6),
            }
            print(
                f"  [G1 B{b:02d} {task:5s}] n_eff={fa['n_eff']} own_FVU_rw={ev_own_a['fvu_vs_stage1_rw']:.5f} "
                f"own_FVU_tru={ev_own_a['fvu_vs_true_expert']:.5f} OOS_M2M={m2m_oos['s_m2m_oos_obs']:.4f} "
                f"(null={m2m_oos['s_m2m_oos_null_mean']:.4f}, p={m2m_oos['perm_p_one_sided']:.5f})",
                flush=True,
            )

        depth_profile[f"B{b}"] = {
            "mean_n_eff": round(float(np.mean(blk_neff)), 2),
            "own_fvu_vs_rw_mean": round(float(np.mean(blk_own_rw_fvu)), 6),
            "own_fvu_vs_true_expert_mean": round(float(np.mean(blk_own_fvu)), 6),
            "s_m2m_oos_obs_mean": round(float(np.mean(blk_obs_m2m)), 4),
            "s_m2m_oos_null_mean": round(float(np.mean(blk_null_m2m)), 4),
            "s_m2m_oos_excess_mean": round(float(np.mean(blk_obs_m2m) - np.mean(blk_null_m2m)), 4),
        }

    obs_macro = float(np.mean(obs_m2m_list))
    obs_clamped_macro = float(np.mean(obs_m2m_clamped_list))
    null_macro = null_mat.mean(axis=0)
    macro_perm_p = (1.0 + float(np.sum(null_macro >= obs_macro))) / float(n_perm + 1)
    mod_excess = np.array(obs_m2m_list) - null_mat.mean(axis=1)

    # Bootstrap 1: 24-module cluster bootstrap (sampling_unit = 24 modules)
    rng_b = np.random.default_rng(2026)
    boot_mod_obs, boot_mod_exc = [], []
    obs_arr = np.array(obs_m2m_list)
    for _ in range(n_boot):
        draw = rng_b.integers(0, n_mods, size=n_mods)
        boot_mod_obs.append(float(np.mean(obs_arr[draw])))
        boot_mod_exc.append(float(np.mean(mod_excess[draw])))

    # Bootstrap 2: 192-image task-stratified bootstrap on audit3_int
    task_img_pools = [np.where(aud_task_ids == t)[0] for t in range(3)]
    eps_tot_aud = eps_img_ref * float(n_img_aud)
    boot_img_obs, boot_img_exc = [], []
    for _ in range(n_boot):
        img_draw = np.concatenate([rng_b.choice(pool, size=len(pool), replace=True) for pool in task_img_pools])
        ea = np.maximum(img_en_a_all[:, img_draw].sum(axis=1), 1e-12)              # [24]
        eb = np.maximum(img_en_b_all[:, :, img_draw].sum(axis=2), 1e-12)           # [24, n_bm]
        rab = img_res_ab_all[:, :, img_draw].sum(axis=2)                           # [24, n_bm]
        rba = img_res_ba_all[:, :, img_draw].sum(axis=2)                           # [24, n_bm]
        r2_mat = 0.5 * ((1.0 - rab / (ea[:, None] + eps_tot_aud)) + (1.0 - rba / (eb + eps_tot_aud)))
        s_obs_b = float(r2_mat[:, 0].mean())
        s_null_b = float(r2_mat[:, 1:].mean())
        boot_img_obs.append(s_obs_b)
        boot_img_exc.append(s_obs_b - s_null_b)

    g1_passed = (
        max(aud_own_rw_fvu_list) <= 0.010
        and obs_macro > float(null_macro.mean())
        and macro_perm_p < 0.01
        and all(audit_modules[k]["max_energy_share_A"] <= 0.25 for k in audit_modules)
        and float(np.percentile(boot_img_exc, 2.5)) > 0.0
    )

    cfg = {"k_cap": k_cap, "beta_coh": beta_coh, "top_r": 3, "ridge_lam": ridge_lam, "n_perm": n_perm, "n_boot": n_boot}
    prov = compute_stage_provenance(
        "G1_factor_discovery_B5_B12",
        data_hashes={"v71_probe_sha256": v71_sha, "splits_role": "fit=train_fp_a/b, map=val_b_fp, test=audit3_int"},
        weight_hashes={"stage1_manifest_sha256": manifest["manifest_sha256"]},
        code_files=[PKG_DIR / "g1_factors_b5_b12.py", PKG_DIR / "provenance.py"],
        config_obj=cfg,
    )

    atomic_save(
        {
            "config": cfg,
            "eps0_rms": eps0_rms,
            "factors_A": fits_a,
            "factors_B": fits_b,
            "provenance": prov,
        },
        ARTIFACTS_DIR / "g1_factors_b5_b12.pt",
    )

    report = {
        "blocks_covered": list(BLOCKS_8),
        "n_modules": n_mods,
        "config": cfg,
        "eps0_rms": eps0_rms,
        "methodological_notes": {
            "m2m_out_of_sample_protocol": "Partner indices and ridge weights are fit strictly on Q_map=val_b_fp, frozen, and evaluated out-of-sample on Q_test=audit3_int (500 row-permuted View-B nulls follow the same fit->test protocol).",
            "context_gate_auxiliary_only": "Image-level context gate g_m(x) and alpha_ctx act strictly as training-only auxiliary sparsity regularizers; all downstream operators and audits evaluate static unconditional factors C_m(h) = gamma_m * sum_i pi_{i,m} C_i(h).",
        },
        "val_b_fp_summary": {
            "base_fvu_vs_rw_mean": round(float(np.mean(val_base_fvus)), 6),
            "own_fvu_vs_true_expert_mean": round(float(np.mean(val_own_fvus)), 6),
            "own_fvu_vs_true_expert_max": round(float(np.max(val_own_fvus)), 6),
            "s_m2m_insample_mean": round(float(np.mean(val_m2m_insample)), 4),
        },
        "audit3_int_summary": {
            "base_fvu_vs_rw_mean": round(float(np.mean(aud_base_fvu_list)), 6),
            "own_fvu_vs_rw_mean": round(float(np.mean(aud_own_rw_fvu_list)), 6),
            "own_fvu_vs_rw_max": round(float(np.max(aud_own_rw_fvu_list)), 6),
            "own_fvu_vs_true_expert_mean": round(float(np.mean(aud_own_fvu_list)), 6),
            "own_fvu_vs_true_expert_max": round(float(np.max(aud_own_fvu_list)), 6),
            "s_m2m_oos_macro_obs": round(obs_macro, 4),
            "s_m2m_oos_clamped01_macro_obs": round(obs_clamped_macro, 4),
            "s_m2m_oos_macro_null_mean": round(float(null_macro.mean()), 4),
            "s_m2m_oos_excess_mean": round(float(mod_excess.mean()), 4),
            "module_cluster_bootstrap_95ci": {
                "sampling_unit": "24_task_block_modules",
                "obs_95ci": [round(float(np.percentile(boot_mod_obs, 2.5)), 4), round(float(np.percentile(boot_mod_obs, 97.5)), 4)],
                "excess_vs_null_95ci": [round(float(np.percentile(boot_mod_exc, 2.5)), 4), round(float(np.percentile(boot_mod_exc, 97.5)), 4)],
            },
            "image_stratified_bootstrap_95ci": {
                "sampling_unit": "192_audit3_int_images_stratified_by_task",
                "n_paired_null_perms": n_img_boot_perms,
                "obs_95ci": [round(float(np.percentile(boot_img_obs, 2.5)), 4), round(float(np.percentile(boot_img_obs, 97.5)), 4)],
                "excess_vs_null_95ci": [round(float(np.percentile(boot_img_exc, 2.5)), 4), round(float(np.percentile(boot_img_exc, 97.5)), 4)],
            },
            "macro_perm_p_one_sided": round(macro_perm_p, 6),
            "modules_beating_null_out_of_24": int(np.sum(mod_excess > 0)),
        },
        "depth_profile_by_block": depth_profile,
        "audit3_int_per_module": audit_modules,
        "g1_passed": bool(g1_passed),
        "provenance": prov,
        "runtime_sec": round(time.time() - t_start, 2),
    }
    atomic_json(report, REPORTS_DIR / "g1_factor_discovery_b5_b12_report.json")
    print(f"[G1 B5-B12] COMPLETE (g1_passed={g1_passed}) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
