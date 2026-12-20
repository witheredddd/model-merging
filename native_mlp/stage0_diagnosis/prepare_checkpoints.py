"""Stage 0 — Step 1: Base & Public Expert Preparation and Numerical Identity Measurement."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import torch
from transformers import (
    CLIPImageProcessor,
    CLIPModel,
    CLIPTokenizer,
    CLIPVisionConfig,
    CLIPVisionModel,
)

from ..common.evaluation import evaluate_classifier_accuracy
from ..common.model_io import (
    LOCAL_OPENAI_CLIP_PATH,
    TASK_PROMPT_TEMPLATES,
    UnifiedCLIPClassifier,
    build_openai_clip_image_processor,
    build_zeroshot_head,
    check_non_mlp_identical_to_base,
    check_quick_gelu_vision_model,
    configure_mlp_only_trainable_,
    load_hf_task_splits,
    get_vision_encoder_layers,
    load_local_openai_clip_as_hf,
)
from ..common.native_ops import (
    LayerPairDeltaCache,
    LayerRW,
    atomic_torch_save,
    atomic_write_json,
    compute_first_order_swap_scores,
    compute_layer_observables_closed_form,
    compute_param_modification_stats,
    configure_precision,
    extract_rw_bank,
    measure_assembled_vs_writeback_error,
    measure_mlp_identity_12layers,
    measure_writeback_boundaries,
)
from ..config import UnifiedExperimentConfig, layer_label


def _resolve_hub_path(repo_id: str, cfg: UnifiedExperimentConfig) -> str:
    if cfg.registry.hub_source == "modelscope":
        from modelscope import snapshot_download

        ms_id = (
            cfg.registry.modelscope_base_model_id
            if repo_id == cfg.registry.base_model_id
            else repo_id
        )
        return snapshot_download(ms_id, cache_dir=cfg.registry.cache_dir)
    return repo_id


@torch.no_grad()
def audit_architecture_and_module_deltas(
    expert_vision: CLIPVisionModel,
    base_vision: CLIPVisionModel,
) -> Dict[str, Any]:
    """Measures architecture parity, QuickGELU deviation, module-wise Frobenius changes, and neuron p_i stats."""
    base_qgelu = check_quick_gelu_vision_model(base_vision)
    exp_qgelu = check_quick_gelu_vision_model(expert_vision)

    base_sd = dict(base_vision.named_parameters())
    exp_sd = dict(expert_vision.named_parameters())
    missing_keys = sorted(set(base_sd.keys()) - set(exp_sd.keys()))
    extra_keys = sorted(set(exp_sd.keys()) - set(base_sd.keys()))
    common_keys = [k for k in base_sd if k in exp_sd and base_sd[k].shape == exp_sd[k].shape]
    shape_mismatches = [k for k in base_sd if k in exp_sd and base_sd[k].shape != exp_sd[k].shape]

    def _group_stats(keys: Sequence[str]) -> Dict[str, float]:
        base_sq, delta_sq, n_params = 0.0, 0.0, 0
        for k in keys:
            p0 = base_sd[k].detach().double().cpu()
            pt = exp_sd[k].detach().double().cpu()
            base_sq += float((p0 * p0).sum().item())
            delta_sq += float(((pt - p0) ** 2).sum().item())
            n_params += p0.numel()
        base_frob = base_sq ** 0.5
        delta_frob = delta_sq ** 0.5
        return {
            "num_params": n_params,
            "base_frob_norm": round(base_frob, 6),
            "delta_frob_norm": round(delta_frob, 6),
            "rel_frob_change": round(delta_frob / max(base_frob, 1e-12), 6),
        }

    embed_keys = [k for k in common_keys if "embeddings." in k]
    pre_ln_keys = [k for k in common_keys if "pre_layrnorm." in k]
    post_ln_keys = [k for k in common_keys if "post_layernorm." in k]

    per_layer_modules: Dict[str, Any] = {}
    for ell in range(base_vision.config.num_hidden_layers):
        pfx = f"vision_model.encoder.layers.{ell}." if any(k.startswith("vision_model.") for k in common_keys) else f"encoder.layers.{ell}."
        per_layer_modules[layer_label(ell)] = {
            "self_attn": _group_stats([k for k in common_keys if k.startswith(pfx + "self_attn.")]),
            "layer_norm1": _group_stats([k for k in common_keys if k.startswith(pfx + "layer_norm1.")]),
            "layer_norm2": _group_stats([k for k in common_keys if k.startswith(pfx + "layer_norm2.")]),
            "mlp_rw_slots": _group_stats(
                [k for k in common_keys if k in (pfx + "mlp.fc1.weight", pfx + "mlp.fc1.bias", pfx + "mlp.fc2.weight")]
            ),
            "mlp_b2_bias": _group_stats([k for k in common_keys if k == pfx + "mlp.fc2.bias"]),
        }

    bank_0 = extract_rw_bank(base_vision, device="cpu", dtype=torch.float64)
    bank_t = extract_rw_bank(expert_vision, device="cpu", dtype=torch.float64)
    param_mod = compute_param_modification_stats(bank_t, bank_0)

    return {
        "keys_identical": (len(missing_keys) == 0 and len(extra_keys) == 0 and len(shape_mismatches) == 0),
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "shape_mismatches": shape_mismatches,
        "base_layer_norm_eps": float(base_vision.config.layer_norm_eps),
        "expert_layer_norm_eps": float(expert_vision.config.layer_norm_eps),
        "base_quick_gelu_check": base_qgelu,
        "expert_quick_gelu_check": exp_qgelu,
        "non_mlp_vs_base_check": check_non_mlp_identical_to_base(expert_vision, base_vision),
        "total_vision_params": sum(p.numel() for p in base_vision.parameters()),
        "global_summary": _group_stats(common_keys),
        "embeddings": _group_stats(embed_keys),
        "pre_layrnorm": _group_stats(pre_ln_keys),
        "post_layernorm": _group_stats(post_ln_keys),
        "per_layer_modules": per_layer_modules,
        "per_layer_neuron_param_sparsity": param_mod["per_layer"],
    }


@torch.no_grad()
def measure_micro_perturbation_cancellation(device: torch.device) -> Dict[str, Any]:
    """Reports FP64 truth vs old naive FP32 vs new incremental FP32 at 1e-8 modification energy."""
    s_star = 1.0507059898448358
    d = 768
    h = torch.zeros((1, 1, d), dtype=torch.float32, device=device)
    h[0, 0, 0] = 1.0

    r0 = torch.zeros((1, d), dtype=torch.float64, device=device)
    r0[0, 0] = s_star
    b1_0 = torch.zeros((1,), dtype=torch.float64, device=device)

    w0 = torch.zeros((1, d), dtype=torch.float64, device=device)
    w0[0, 0] = 1.0
    wt = w0 * 1.0001
    dw = wt - w0

    a_32 = torch.tensor(1.0, dtype=torch.float32, device=device)
    old_naive_fp32 = float(
        ((a_32 ** 2) * (wt.float() * wt.float()).sum()
         + (a_32 ** 2) * (w0.float() * w0.float()).sum()
         - 2.0 * a_32 * a_32 * (wt.float() * w0.float()).sum()).clamp_min(0.0).item()
    )

    rw0_32 = LayerRW(0, r0.float(), b1_0.float(), w0.float(), torch.zeros(d, device=device), (w0 * w0).sum(-1))
    pair_32 = LayerPairDeltaCache(
        0, torch.zeros_like(r0).float(), torch.zeros_like(b1_0).float(), dw.float(),
        torch.zeros(d, device=device), (wt * wt).sum(-1), (w0 * w0).sum(-1), (dw * dw).sum(-1), (w0 * dw).sum(-1),
    )

    obs = compute_layer_observables_closed_form(h, rw0_32, pair_32, compute_dtype=torch.float32)
    measured_new = float(obs["ft_mod_sq"].item())
    a_exact = s_star / (1.0 + float(torch.exp(torch.tensor(-1.702 * s_star, dtype=torch.float64)).item()))
    true_val = (a_exact ** 2) * (1e-4 ** 2)
    return {
        "true_energy_fp64": true_val,
        "old_naive_formula_fp32": old_naive_fp32,
        "new_incremental_formula_fp32": measured_new,
        "new_formula_relative_error": abs(measured_new - true_val) / max(true_val, 1e-30),
    }


def run_smoke_test(cfg: UnifiedExperimentConfig) -> Dict[str, Any]:
    """Offline diagnostic check across `common/native_ops.py` & `common/model_io.py`."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage0.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    micro_check = measure_micro_perturbation_cancellation(device)
    vision_cfg = CLIPVisionConfig(
        hidden_size=cfg.d_model,
        intermediate_size=cfg.mlp_width,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=12,
        image_size=224,
        patch_size=16,
        hidden_act="quick_gelu",
    )
    base_vision = CLIPVisionModel(vision_cfg).to(device).eval()
    expert_vision = deepcopy(base_vision).to(device).eval()

    g = torch.Generator(device="cpu").manual_seed(cfg.stage0.seed + 7)
    with torch.no_grad():
        for layer in get_vision_encoder_layers(expert_vision):
            slot_scale = torch.zeros(cfg.mlp_width)
            slot_scale[:300] = 1.0
            slot_scale[300:] = 1e-4 + 1e-3 * torch.rand(cfg.mlp_width - 300, generator=g)
            slot_scale = slot_scale.to(device)
            layer.mlp.fc1.weight.add_(torch.randn(layer.mlp.fc1.weight.shape, generator=g).to(device) * 0.08 * slot_scale[:, None])
            layer.mlp.fc1.bias.add_(torch.randn(layer.mlp.fc1.bias.shape, generator=g).to(device) * 0.05 * slot_scale)
            layer.mlp.fc2.weight.add_(torch.randn(layer.mlp.fc2.weight.shape, generator=g).to(device) * 0.08 * slot_scale[None, :])
            layer.mlp.fc2.bias.add_(torch.randn(layer.mlp.fc2.bias.shape, generator=g).to(device) * 0.02)

    pixels = torch.randn(4, 3, 224, 224, generator=g).to(device)
    identity_meas = measure_mlp_identity_12layers(
        expert_vision, base_vision, pixels, sampled_slots=cfg.stage0.identity_sampled_slots
    )
    writeback_meas = measure_writeback_boundaries(expert_vision, base_vision, pixels)

    # Verify Stage 1 `assemble_mlp_output` == `writeback_rw_to_mlp_module_` & Rank-1 swap gain B_{l, i->p}
    bank_t = extract_rw_bank(expert_vision, device=device)
    bank_0 = extract_rw_bank(base_vision, device=device)
    h_test = torch.randn(2, cfg.num_tokens, cfg.d_model, device=device)
    grad_y = torch.randn_like(h_test)
    asm_vs_wb = measure_assembled_vs_writeback_error(
        get_vision_encoder_layers(base_vision)[0].mlp, h_test, bank_t[0].r, bank_t[0].b1, bank_t[0].w, bank_t[0].b2
    )
    swap_scores = compute_first_order_swap_scores(
        h_test, grad_y, bank_0[0].r, bank_0[0].b1, bank_0[0].w, bank_t[0].r, bank_t[0].b1, bank_t[0].w
    )

    proj_w = torch.randn(cfg.d_proj, cfg.d_model, device=device) * (cfg.d_model ** -0.5)
    head_w = torch.randn(10, cfg.d_proj, device=device)
    clf = UnifiedCLIPClassifier(deepcopy(base_vision), proj_w, head_w, logit_scale=100.0).to(device)
    freeze_meas = configure_mlp_only_trainable_(clf)
    non_mlp_check = check_non_mlp_identical_to_base(expert_vision, base_vision)

    # Verify Stage 1 3-step dictionary mechanics: dynamic save/load, zero-leak local override, & dead-primitive filter
    import tempfile
    from ..common.native_ops import compute_functional_distance_stats
    from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary

    dict_m = ProgressiveSharedDictionary.from_first_expert(base_vision, "cars", native_width=cfg.mlp_width, device=device)
    dict_m.append_expert_(expert_vision, "mnist")
    r0_before = dict_m.layers[0].r.detach().clone()
    t_mask = dict_m.layers[0].build_trial_mask_row("mnist", [0, 1], [cfg.mlp_width, cfg.mlp_width + 1])
    ov0 = dict_m.layers[0].make_param_override([0, 1])
    opt = torch.optim.Adam([ov0.r_sub, ov0.b1_sub, ov0.w_sub], lr=1e-3, weight_decay=0.0)
    with dict_m.bind_to_vision_model(base_vision, "mnist", trial_masks={0: t_mask}, param_overrides={0: ov0}) as bv:
        loss_mock = bv(pixel_values=pixels[:2]).pooler_output.pow(2).mean()
    loss_mock.backward()
    grad_norms = {
        "r_sub_grad_l2": float(ov0.r_sub.grad.norm().item()) if ov0.r_sub.grad is not None else 0.0,
        "b1_sub_grad_l2": float(ov0.b1_sub.grad.norm().item()) if ov0.b1_sub.grad is not None else 0.0,
        "w_sub_grad_l2": float(ov0.w_sub.grad.norm().item()) if ov0.w_sub.grad is not None else 0.0,
    }
    opt.step()
    collision_blocked = False
    try:
        dict_m.layers[0].build_trial_mask_row("mnist", [5, 5], [cfg.mlp_width + 2, cfg.mlp_width + 3])
    except ValueError:
        collision_blocked = True
    # Discard trial -> verify zero mutation on dictionary parameters!
    uncommitted_drift = float((dict_m.layers[0].r.detach() - r0_before).abs().max().item())
    # Commit trial -> verify untouched rows [2:] have exact 0.0 drift!
    dict_m.commit_trial_("mnist", {0: t_mask}, {0: ov0})
    untouched_drift = float((dict_m.layers[0].r.detach()[2:] - r0_before[2:]).abs().max().item())
    dict_m.prune_all_unreferenced_slots_()

    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "dict_test.pt"
        dict_m.save_checkpoint(ck_p)
        dict_reloaded = ProgressiveSharedDictionary.load_checkpoint(ck_p, map_location=device)
        reload_tasks_match = (dict_reloaded.registered_tasks == ["cars", "mnist"])
        reload_cap_match = (dict_reloaded.layers[0].capacity == dict_m.layers[0].capacity)

    f_stats = compute_functional_distance_stats(
        h_test, bank_0[0].r[:8], bank_0[0].b1[:8], bank_0[0].w[:8], bank_t[0].r[:8], bank_t[0].b1[:8], bank_t[0].w[:8]
    )

    from ..stage2_jepa.model import InterventionHyperbolicJEPA, lorentz_inner
    jepa_mock = InterventionHyperbolicJEPA(
        d_model=cfg.d_model, num_tokens=cfg.num_tokens, num_layers=cfg.num_layers,
        hidden_dim=cfg.stage2.hidden_dim, lorentz_dim=cfg.stage2.lorentz_dim,
        num_queries=cfg.stage2.num_queries, fixed_tau=cfg.stage2.fixed_tau,
        max_total_value_norm=cfg.stage2.max_total_value_norm,
    ).to(device)
    z_enc = jepa_mock.encoder.forward_single_layer_primitives(
        h_test, bank_0[0].r[:6], bank_0[0].b1[:6], bank_0[0].w[:6], layer_idx=8
    )
    lor_residual = float((lorentz_inner(z_enc, z_enc) + 1.0 / cfg.stage2.curvature).abs().max().item())
    p_out = jepa_mock.predictor(
        h0_tokens=h_test[:1],
        z_context_set=z_enc[:4].unsqueeze(0),
        gamma_context_set=torch.tensor([[1.0, 0.75, 1.25, 0.5]], dtype=torch.float32, device=device),
        ctx_layer_ids=torch.full((1, 4), 8, dtype=torch.long, device=device),
        ctx_valid_mask=torch.ones((1, 4), dtype=torch.bool, device=device),
        cand_layer_ids=torch.tensor([8], dtype=torch.long, device=device),
        cand_gamma=torch.tensor([0.85], dtype=torch.float32, device=device),
        z_candidates=z_enc[4:6].unsqueeze(0),
        probe_type="final_embed",
    )
    with torch.no_grad():
        p_zero = jepa_mock.predictor(
            h0_tokens=h_test[:1],
            z_context_set=z_enc[:4].unsqueeze(0),
            gamma_context_set=torch.ones((1, 4), dtype=torch.float32, device=device),
            ctx_layer_ids=torch.full((1, 4), 8, dtype=torch.long, device=device),
            ctx_valid_mask=torch.ones((1, 4), dtype=torch.bool, device=device),
            cand_layer_ids=torch.tensor([8], dtype=torch.long, device=device),
            cand_gamma=torch.tensor([0.0], dtype=torch.float32, device=device),
            z_candidates=z_enc[4:6].unsqueeze(0),
            probe_type="final_embed",
        )["pred_delta"]
        zero_gamma_max_abs = float(p_zero.abs().max().item())
    val_norm_sum = float(p_out["v_bounded"].norm(dim=-1).sum(dim=-1).max().item())
    (p_out["pred_delta"].pow(2).mean()).backward()
    enc_grad_ok = any((p.grad is not None and float(p.grad.norm().item()) > 0.0) for p in jepa_mock.encoder.parameters())

    return {
        "stage2_lorentz_jepa_mechanics": {
            "z_u_shape": list(z_enc.shape),
            "lorentz_hyperboloid_constraint_max_err": lor_residual,
            "pred_delta_shape": list(p_out["pred_delta"].shape),
            "bounded_value_total_norm": val_norm_sum,
            "max_allowed_value_norm": cfg.stage2.max_total_value_norm,
            "effective_tau_floor_checked": float(jepa_mock.predictor.effective_tau.item()),
            "zero_gamma_exact_zero_delta_max_abs": zero_gamma_max_abs,
            "encoder_grad_flows_strictly_via_fermi_dirac_z_u": enc_grad_ok,
        },
        "stage1_dictionary_mechanics": {
            "bind_to_vision_model_grad_norms": grad_norms,
            "duplicate_target_collision_blocked": collision_blocked,
            "discarded_trial_param_drift": uncommitted_drift,
            "committed_trial_untouched_rows_drift": untouched_drift,
            "checkpoint_reload_tasks_match": reload_tasks_match,
            "checkpoint_reload_dynamic_shape_match": reload_cap_match,
            "layer0_post_prune_capacity": dict_reloaded.layers[0].capacity,
            "fp32_rel_dist_shape": list(f_stats["rel_dist"].shape),
        },
        "mode": "selftest",
        "device": str(device),
        "micro_perturbation_comparison": micro_check,
        "assembled_vs_physical_writeback": asm_vs_wb,
        "first_order_swap_score_shape": list(swap_scores["same_slot_gain"].shape),
        "non_mlp_identical_on_mlp_only_mock": non_mlp_check["all_non_mlp_bit_identical"],
        "identity_12layers_summary": {
            "expert_traj_fp64_max_rel_l2": identity_meas["expert_trajectory"]["max_vector_identity_fp64_rel_l2"],
            "expert_traj_fp32_max_rel_l2": identity_meas["expert_trajectory"]["max_vector_identity_fp32_rel_l2"],
            "closed_form_fp32_max_rel_l2": identity_meas["expert_trajectory"]["max_closed_form_fp32_rel_l2"],
        },
        "writeback_boundary_errors": writeback_meas,
        "mlp_only_freeze_scope": freeze_meas,
    }


def run_prepare_checkpoints(
    cfg: UnifiedExperimentConfig, max_eval_samples: Optional[int] = None
) -> Dict[str, Any]:
    """Prepares unified base, frozen zero-shot heads, and public experts, outputting full measurements."""
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage0.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg.work_path.mkdir(parents=True, exist_ok=True)
    cfg.checkpoints_path.mkdir(parents=True, exist_ok=True)
    cfg.heads_path.mkdir(parents=True, exist_ok=True)
    cfg.reports_path.mkdir(parents=True, exist_ok=True)
    cfg.save_json(cfg.work_path / "config_snapshot.json")

    micro_check = measure_micro_perturbation_cancellation(device)

    if LOCAL_OPENAI_CLIP_PATH.exists():
        print(f"[prepare] Loading local OpenAI CLIP ViT-B/16 from {LOCAL_OPENAI_CLIP_PATH}", flush=True)
        clip_full = load_local_openai_clip_as_hf(LOCAL_OPENAI_CLIP_PATH)
        image_processor = build_openai_clip_image_processor()
        base_src = str(LOCAL_OPENAI_CLIP_PATH)
        try:
            tokenizer = CLIPTokenizer.from_pretrained(
                cfg.registry.base_model_id, cache_dir=cfg.registry.cache_dir
            )
        except Exception as exc:
            print(f"[prepare] HF tokenizer download failed ({exc}), using open_clip tokenizer wrapper", flush=True)
            import open_clip

            oc_tok = open_clip.get_tokenizer("ViT-B-16")

            def _tok_wrapper(texts, padding=True, truncation=True, return_tensors="pt"):
                from transformers import BatchEncoding
                return BatchEncoding({"input_ids": oc_tok(texts)})

            tokenizer = _tok_wrapper
    else:
        base_src = _resolve_hub_path(cfg.registry.base_model_id, cfg)
        clip_full = CLIPModel.from_pretrained(base_src, cache_dir=cfg.registry.cache_dir)
        image_processor = CLIPImageProcessor.from_pretrained(base_src, cache_dir=cfg.registry.cache_dir)
        tokenizer = CLIPTokenizer.from_pretrained(base_src, cache_dir=cfg.registry.cache_dir)

    base_vision = CLIPVisionModel(clip_full.vision_model.config)
    base_vision.vision_model.load_state_dict(deepcopy(clip_full.vision_model.state_dict()), strict=True)
    base_vision = base_vision.to(device).eval()
    visual_proj_w = clip_full.visual_projection.weight.detach().float().cpu().clone()
    logit_scale = float(clip_full.logit_scale.detach().exp().item())

    base_vision.save_pretrained(cfg.checkpoints_path / "base_vision")
    image_processor.save_pretrained(cfg.checkpoints_path / "image_processor")
    atomic_torch_save(
        cfg.checkpoints_path / "frozen_projection.pt",
        {"visual_projection_weight": visual_proj_w, "logit_scale": logit_scale},
    )

    report: Dict[str, Any] = {
        "base_model_id": cfg.registry.base_model_id,
        "logit_scale": logit_scale,
        "device": str(device),
        "micro_perturbation_cancellation_check": micro_check,
        "tasks": {},
    }

    for task in cfg.stage0.tasks:
        _, test_ds, class_names = load_hf_task_splits(task, cfg, image_processor)
        head_w = build_zeroshot_head(
            clip_model=clip_full,
            tokenizer=tokenizer,
            class_names=class_names,
            templates=TASK_PROMPT_TEMPLATES[task],
            device=device,
        )
        atomic_torch_save(
            cfg.heads_path / f"{task}_zeroshot_head.pt",
            {
                "task": task,
                "class_names": class_names,
                "zeroshot_head_weight": head_w,
                "visual_projection_weight": visual_proj_w,
                "logit_scale": logit_scale,
            },
        )

        base_clf = UnifiedCLIPClassifier(base_vision, visual_proj_w, head_w, logit_scale=logit_scale)
        freeze_audit = configure_mlp_only_trainable_(
            UnifiedCLIPClassifier(deepcopy(base_vision), visual_proj_w, head_w, logit_scale=logit_scale)
        )
        print(f"[prepare] Evaluating base zero-shot accuracy on '{task}' ({len(class_names)} classes)...", flush=True)
        base_eval = evaluate_classifier_accuracy(
            base_clf, test_ds, cfg.stage0.eval_batch_size, 4, device, max_samples=max_eval_samples
        )
        print(f"[prepare] base_eval[{task}]: acc={base_eval['accuracy']:.5f}, ce={base_eval['cross_entropy']:.4f}", flush=True)

        ref = cfg.registry.reference_accuracies.get(task, {})
        try:
            import os
            if os.environ.get('SKIP_PUBLIC_EXPERTS') == '1':
                raise RuntimeError('SKIP_PUBLIC_EXPERTS=1')
            exp_repo = _resolve_hub_path(cfg.registry.public_expert_ids[task], cfg)
            print(f"[prepare] Attempting optional public expert download: {exp_repo}", flush=True)
            expert_vision = CLIPVisionModel.from_pretrained(exp_repo, cache_dir=cfg.registry.cache_dir).to(device).eval()
            expert_vision.save_pretrained(cfg.checkpoints_path / f"public_{task}_vision")
            pub_status = "loaded"
        except Exception as exc:
            print(f"[prepare] Optional public expert '{task}' unavailable ({exc}); skipping public comparison.", flush=True)
            expert_vision = None
            pub_status = "unavailable_skipped"

        if expert_vision is not None:
            module_audit = audit_architecture_and_module_deltas(expert_vision, base_vision)
            bank_0 = extract_rw_bank(base_vision, device="cpu", dtype=torch.float64)
            bank_t = extract_rw_bank(expert_vision, device="cpu", dtype=torch.float64)
            param_stats = compute_param_modification_stats(bank_t, bank_0)
            atomic_torch_save(
                cfg.reports_path / f"public_{task}_param_deltas.pt",
                {"task": task, "p_matrix_12x3072": param_stats["p_matrix"], "per_layer_summary": param_stats["per_layer"]},
            )
            exp_clf = UnifiedCLIPClassifier(expert_vision, visual_proj_w, head_w, logit_scale=logit_scale)
            exp_eval = evaluate_classifier_accuracy(
                exp_clf, test_ds, cfg.stage0.eval_batch_size, 4, device, max_samples=max_eval_samples
            )
            n_id = min(cfg.stage0.identity_num_images_per_task, len(test_ds))
            real_pixels = torch.stack([test_ds[i][0] for i in range(n_id)], dim=0).to(device)
            identity_meas = measure_mlp_identity_12layers(
                expert_vision, base_vision, real_pixels, sampled_slots=cfg.stage0.identity_sampled_slots
            )
            writeback_meas = measure_writeback_boundaries(expert_vision, base_vision, real_pixels)
        else:
            module_audit = None
            exp_eval = {"accuracy": None, "cross_entropy": None, "num_samples": 0}
            identity_meas = {"expert_trajectory": {"max_vector_identity_fp64_rel_l2": None, "max_closed_form_fp32_rel_l2": None}}
            writeback_meas = None

        report["tasks"][task] = {
            "public_expert_id": cfg.registry.public_expert_ids[task],
            "public_expert_status": pub_status,
            "num_classes": len(class_names),
            "reference_accuracies": ref,
            "measured_base_eval": base_eval,
            "measured_public_expert_eval": exp_eval,
            "accuracy_diff_vs_reference": {
                "base_minus_ref": round(base_eval["accuracy"] - ref.get("base", 0.0), 5) if ref else None,
                "public_minus_ref": (
                    round(exp_eval["accuracy"] - ref.get("public", 0.0), 5)
                    if (ref and exp_eval["accuracy"] is not None)
                    else None
                ),
            },
            "module_parameter_audit": module_audit,
            "identity_12layer_measurements": identity_meas,
            "writeback_boundary_measurements": writeback_meas,
            "mlp_only_freeze_scope_measurements": freeze_audit,
        }

    atomic_write_json(cfg.reports_path / "phase1_checkpoint_and_identity_audit.json", report)
    return report
