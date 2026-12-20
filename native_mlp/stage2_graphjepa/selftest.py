"""CPU tests: shared-basis dual-role Lorentz invariance, antipodal contrast & full CLIP export."""
from __future__ import annotations
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel
from ..config import native_mlp_default_config
from ..stage1_dictionary.dictionary import LayerSharedRWDictionary, ProgressiveSharedDictionary
from ..stage2_jepa.model import lorentz_inner
from .model import (GraphJEPA, lorentz_antipode,
                    specific_connection_target, specific_connection_loss)
from .graph import (ln_jacobian_apply, exact_attn_probs, attn_ov_apply,
                    compute_enabled_global_lift, extract_directed_structural_role_features,
                    pack_csr_layer_pair, filter_csr_layer_pair, extract_and_audit_native_graph,
                    ROLE_FEATURE_NAMES)
from .regions import region, bind_capability_regions
from .geometry import lorentz_centroid, smooth_exp, tangent_sigreg_loss, tangent_vicreg_loss


def run_selftest():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(42)
    D, M, K, N, L = 24, 4, 4, 9, 8
    model = GraphJEPA(d_model=D, lorentz_dim=L, curvature=1.0, max_norm=5.5, temperature=0.2)

    # Single bias-free shared projection P and no extra predictor role matrices.
    assert model.encoder.proj.bias is None
    assert model.encoder.proj.weight.shape == (L, D)
    assert list(dict(model.encoder.named_parameters()).keys()) == ['proj.weight']
    assert list(dict(model.predictor.named_parameters()).keys()) == ['log_tau']

    # Lorentz constraint on both Read and Write role coordinates.
    r = torch.randn(K + N, D) * .3
    w = torch.randn(K + N, D) * .3
    z_r, z_w = model.encoder(r, w)
    assert z_r.shape == (K + N, L + 1) and z_w.shape == (K + N, L + 1)
    assert torch.allclose(lorentz_inner(z_r, z_r), -torch.ones(K + N), atol=2e-4)
    assert torch.allclose(lorentz_inner(z_w, z_w), -torch.ones(K + N), atol=2e-4)

    # Exact sign-flip equivariance & score sign-flip/scale invariance.
    assert torch.allclose(model.encoder.encode_write(-w), lorentz_antipode(z_w), atol=1e-6)
    assert torch.allclose(model.encoder.encode_read(-r), lorentz_antipode(z_r), atol=1e-6)
    out_p = model.predictor(z_w[:K], z_r[K:], .7, .25)
    scores = out_p['scores']
    assert scores.shape == (K, N)
    assert torch.allclose(scores.softmax(dim=0).sum(dim=0), torch.ones(N), atol=1e-6)

    zr_flip = model.encoder.encode_read(-r[K:] * 0.19)
    zw_flip = model.encoder.encode_write(-w[:K] * 3.7)
    out_flip = model.predictor(zw_flip, zr_flip, .7, .25)
    sign_inv_diff = float((scores - out_flip['scores']).abs().max())
    assert sign_inv_diff < 1e-5, f'Sign/scale invariance violation: {sign_inv_diff}'

    # Antipodal vs signed-only contrast when w_u = -r_v (orthogonal off-diagonal).
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    r_ortho = Q[:K]
    w_anti = -r_ortho
    zr_o, zw_a = model.encoder(r_ortho, w_anti)
    out_anti = model.predictor(zw_a, zr_o)
    s_anti = out_anti['scores']
    s_signed = -out_anti['d_pos'] / out_anti['tau']
    anti_diag = float(s_anti.diag().mean())
    anti_off = float(s_anti[~torch.eye(K, dtype=torch.bool)].mean())
    signed_diag = float(s_signed.diag().mean())
    signed_off = float(s_signed[~torch.eye(K, dtype=torch.bool)].mean())
    assert anti_diag > anti_off + 1.0, f'Antipodal failed to match w=-r: {anti_diag} vs {anti_off}'
    assert signed_diag < signed_off - 1.0, f'Signed should penalize w=-r: {signed_diag} vs {signed_off}'

    # Exact decomposition on 3D [M, K, N] with random positive edges.
    e_full = torch.rand(M, K, N) + 0.05
    t_full = specific_connection_target(e_full)
    assert t_full['usable'] and t_full['M'] == M and t_full['K'] == K
    assert abs(float(t_full['i_stable'] + t_full['i_dynamic'] - t_full['i_source'])) < 1e-12

    # Exact decomposition with one zero source row and one zero receiver col.
    e_mask = e_full.clone()
    e_mask[:, 0, :] = 0.0
    e_mask[:, :, 2] = 0.0
    t_mask = specific_connection_target(e_mask)
    assert t_mask['usable'] and t_mask['K'] == K - 1 and int(t_mask['valid_cols'].sum().item()) == N - 1
    assert abs(float(t_mask['i_stable'] + t_mask['i_dynamic'] - t_mask['i_source'])) < 1e-12

    # Purely static limit: all M contexts identical => I_dynamic == 0, I_stable == I_source.
    e_static = e_full[0:1].expand(M, K, N).clone()
    t_stat = specific_connection_target(e_static)
    assert float(t_stat['i_dynamic']) < 1e-12
    assert abs(float(t_stat['i_stable'] - t_stat['i_source'])) < 1e-12

    # Purely dynamic limit: cyclic source permutations over M == K => I_stable == 0, I_dynamic == I_source.
    base_mat = torch.rand(K, N) + 0.05
    base_mat = base_mat / base_mat.sum(dim=-1, keepdim=True)
    e_dyn = torch.stack([base_mat[[(i + s) % K for i in range(K)]] for s in range(K)], dim=0)
    t_dyn = specific_connection_target(e_dyn)
    assert float(t_dyn['i_stable']) < 1e-12
    assert abs(float(t_dyn['i_dynamic'] - t_dyn['i_source'])) < 1e-12

    # Loss identities on 3D stable target.
    loss_val = specific_connection_loss(scores, e_mask)
    bias_v = torch.randn(1, N) * 5.0
    assert abs(float(specific_connection_loss(scores + bias_v, e_mask) - loss_val)) < 1e-6
    assert abs(float(specific_connection_loss(bias_v.expand(K, N), e_mask).double() - t_mask['i_stable'])) < 1e-6
    sc_ora = torch.zeros(K, N, dtype=torch.float64)
    cols_idx = torch.nonzero(t_mask['valid_cols'], as_tuple=True)[0]
    rows_idx = torch.nonzero(t_mask['valid_rows'], as_tuple=True)[0]
    sc_ora[rows_idx[:, None], cols_idx[None, :]] = t_mask['T_pos'].clamp_min(1e-30).log()
    assert abs(float(specific_connection_loss(sc_ora, e_mask))) < 1e-6

    loss_val.backward()
    for param in (model.encoder.proj.weight, model.predictor.log_tau):
        grad = param.grad
        assert grad is not None and torch.isfinite(grad).all() and float(grad.norm()) > 0

    # End-to-end 3-layer miniature CLIP: M=3 train/val + M_rep=2 replicate, gap_1 & gap_2.
    cfg = native_mlp_default_config(work_dir='unused')
    cfg.num_layers = 3; cfg.d_model = 24; cfg.num_tokens = 17; cfg.mlp_width = 8
    cfg.stage2.hidden_dim = 32; cfg.stage2.lorentz_dim = 8; cfg.stage2.encoder_heads = 4; cfg.stage2.ref_images_total = 4
    cfg.stage2.active_layers = ('all',); cfg.stage2.train_trajectories = 4; cfg.stage2.val_unseen_trajectories = 3
    cfg.stage2.rollout_group_steps = 2; cfg.stage2.candidates_per_context = 3; cfg.stage2.epochs = 2
    cfg.stage2.removal_min_k = 1; cfg.stage2.removal_max_k = 2; cfg.stage2.heldout_primitive_fraction = .15
    vision = CLIPVisionModel(CLIPVisionConfig(
        hidden_size=24, intermediate_size=8, num_hidden_layers=3,
        num_attention_heads=4, image_size=16, patch_size=4, hidden_act='quick_gelu')).eval()
    masks = torch.tensor([[1] * 8 + [0] * 4, [0] * 4 + [1] * 8], dtype=torch.bool)
    dictionary = ProgressiveSharedDictionary(
        [LayerSharedRWDictionary(i, torch.randn(12, 24) * .1, torch.randn(12) * .1,
                                 torch.randn(12, 24) * .1, torch.zeros(2, 24), masks,
                                 ['cars', 'mnist'], native_width=8) for i in range(3)],
        ['cars', 'mnist'], native_width=8)
    dictionary.requires_grad_(False)
    vision.requires_grad_(False)

    toy_bundle = SimpleNamespace(base_vision=vision, image_processor=SimpleNamespace(to_dict=lambda: {'toy': True}))
    images = {t: [(torch.randn(3, 16, 16), 0) for _ in range(64)] for t in ('cars', 'mnist')}
    from . import train, data
    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir = td
        cp = Path(td) / 'dict.pt'
        dictionary.save_checkpoint(cp)
        cfg.stage2.dictionary_ckpt = str(cp)
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(train, 'load_frozen_base_bundle', return_value=toy_bundle), \
             patch.object(data, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             contextlib.redirect_stdout(io.StringIO()):
            result = train.run(cfg, target_nodes=4, eval_target_nodes=6,
                               contexts_per_group=3, eval_replicate_contexts=2,
                               temperature=0.2, batch_contexts=2, encode_chunk=6,
                               run_tag='selftest', train_gaps=(1,), extra_eval_gaps=(2,))
            report = json.loads(Path(result['report']).read_text())
            ds = data.load_or_build(cfg, dictionary, toy_bundle, torch.device('cpu'), 4, 6,
                                    contexts_per_group=3, eval_replicate_contexts=2,
                                    train_gaps=(1,), extra_eval_gaps=(2,))
        assert report['epochs'][0]['epoch'] == 0 and len(report['epochs']) == 3
        assert report['split_isolation']['heldout_receivers_in_train'] == 0
        assert all(r['edge_strength'].shape == (3, 3, 4) for r in ds['train'])
        assert all(r['edge_strength'].shape == (3, 3, 6) and r['replicate_edge_strength'].shape == (2, 3, 6) for r in ds['val'])
        va = report['best_validation']['all']
        for key in ('stable_kl', 'i_stable', 'i_source', 'i_dynamic', 'stable_info_fraction',
                    'R_stable', 'shuffle_kl_gap', 'signed_only_R_stable', 'source_top1_acc'):
            assert key in va, f'Missing {key}'
        assert 'physical_rw_reference' in report and 'train_calibrated' in report['physical_rw_reference']['rw_ln2_cos_sq']
        assert 'native_write_neighbors_768d' in report['physical_rw_reference']
        assert 'untrained_64d_calibrated' in report and 'train_calibrated_tau' in report['untrained_64d_calibrated']
        assert 'gap_2' in report['best_extra_validation']
        bank = torch.load(result['coordinates'], map_location='cpu', weights_only=False)['bank']
        assert sum(len(v['dict_ids']) for v in bank.values()) == 36
        assert all('write_coords' in v and 'read_coords' in v and torch.equal(v['coords'], v['write_coords']) for v in bank.values())
        for role_name in ('write', 'read', 'write_to_read'):
            for ap in (False, True):
                out = region(result['coordinates'], 0, 0, top_k=4, role=role_name, antipodal=ap)
                assert len(out) == 4 and all((p['layer'], p['dict_id']) != ('B1', 0) for p in out)
                if ap:
                    assert all(p.get('sign_branch') in ('+1', '-1') for p in out)
    return {
        'single_shared_bias_free_proj': True,
        'lorentz_dual_role_constraint': True,
        'sign_flip_and_scale_invariance_max_diff': sign_inv_diff,
        'antipodal_beats_signed_on_negated_pair': True,
        'info_decomp_random_masked_static_dynamic': True,
        'receiver_bias_source_blind_oracle_loss_identities': True,
        'proj_and_tau_gradients_nonzero': True,
        'train_calibrated_768d_and_untrained_64d_baselines': True,
        'tiny_clip_dual_role_export_and_region_lookup': True,
        ** _run_native_graph_selftests(D),
        ** _run_stage2b_selftests(D),
        ** _run_masked_jepa_selftests(D),
        ** _run_v7_directed_selftests(D),
    }


def _run_stage2b_selftests(D=24):
    import numpy as np
    from .encoder import DirectedGraphJEPAEncoder, SubgraphSampler, collate_subgraphs
    from . import graph as g_mod, data as data_mod, subgraph_data as sd_mod, subgraph_train as st_mod

    torch.manual_seed(77)
    L = 8
    # 1. Lorentz centroid validity & SIGReg repulsion from collapsed inputs
    pts = smooth_exp(torch.randn(5, 6, L) * 0.5)
    wt = torch.rand(5, 6)
    msk = torch.tensor([[1, 1, 1, 0, 0, 0]] * 5, dtype=torch.bool)
    cen = lorentz_centroid(pts, weights=wt, mask=msk)
    assert cen.shape == (5, L + 1) and torch.allclose(lorentz_inner(cen, cen), -torch.ones(5), atol=2e-4)

    z_col = smooth_exp(torch.zeros(32, L))
    z_iso = smooth_exp(torch.randn(128, L) * 0.45)
    sig_col = float(tangent_sigreg_loss(z_col, target_std=0.45))
    sig_iso = float(tangent_sigreg_loss(z_iso, target_std=0.45))
    assert sig_col > sig_iso * 3.0, f'SIGReg failed to penalize collapse: {sig_col} vs {sig_iso}'

    # 1b. VICReg variance + covariance repulsion & finite nonzero gradient on online inputs
    u_col = torch.zeros(32, L, requires_grad=True)
    v_col = tangent_vicreg_loss(smooth_exp(u_col), std_target=0.35, within_std_target=0.20, group_size=8)
    u_iso = (torch.randn(128, L) * 0.45).detach().requires_grad_(True)
    v_iso = tangent_vicreg_loss(smooth_exp(u_iso), std_target=0.35, within_std_target=0.20, group_size=8)
    assert float(v_col['loss']) > float(v_iso['loss']) * 3.0, f'VICReg failed to penalize collapse: {v_col} vs {v_iso}'
    v_col['loss'].backward()
    assert u_col.grad is not None and torch.isfinite(u_col.grad).all()

    # 2. End-to-end tiny 3-layer CLIP: save_dense -> train-subgraph -> bind_capability_regions
    cfg = native_mlp_default_config(work_dir='unused')
    cfg.num_layers = 3; cfg.d_model = D; cfg.num_tokens = 17; cfg.mlp_width = 8
    cfg.stage2.ref_images_total = 4; cfg.stage2.active_layers = ('all',)
    cfg.stage2.train_trajectories = 4; cfg.stage2.val_unseen_trajectories = 3
    cfg.stage2.rollout_group_steps = 2; cfg.stage2.candidates_per_context = 3
    cfg.stage2.lorentz_dim = L; cfg.stage2.removal_min_k = 1; cfg.stage2.removal_max_k = 2
    cfg.stage2.heldout_primitive_fraction = .15
    vision = CLIPVisionModel(CLIPVisionConfig(
        hidden_size=D, intermediate_size=8, num_hidden_layers=3,
        num_attention_heads=4, image_size=16, patch_size=4, hidden_act='quick_gelu')).eval()
    masks = torch.tensor([[1] * 8 + [0] * 4, [0] * 4 + [1] * 8], dtype=torch.bool)
    dictionary = ProgressiveSharedDictionary(
        [LayerSharedRWDictionary(i, torch.randn(12, D) * .1, torch.randn(12) * .1,
                                 torch.randn(12, D) * .1, torch.zeros(2, D), masks,
                                 ['cars', 'mnist'], native_width=8) for i in range(3)],
        ['cars', 'mnist'], native_width=8)
    dictionary.requires_grad_(False); vision.requires_grad_(False)
    toy_bundle = SimpleNamespace(base_vision=vision, image_processor=SimpleNamespace(to_dict=lambda: {'toy': True}))
    images = {t: [(torch.randn(3, 16, 16), 0) for _ in range(64)] for t in ('cars', 'mnist')}

    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir = td
        cp = Path(td) / 'dict.pt'
        dictionary.save_checkpoint(cp)
        cfg.stage2.dictionary_ckpt = str(cp)
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(g_mod, 'load_frozen_base_bundle', return_value=toy_bundle), \
             patch.object(g_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             patch.object(data_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             patch.object(sd_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             patch.object(st_mod, 'load_frozen_base_bundle', return_value=toy_bundle), \
             contextlib.redirect_stdout(io.StringIO()):
            g_res = extract_and_audit_native_graph(
                cfg, target_nodes=4, eval_target_nodes=6,
                contexts_per_group=2, eval_replicate_contexts=2,
                train_gaps=(1,), extra_eval_gaps=(2,),
                min_lift=0.8, role_lift_thr=1.1, chunk_u=6,
                save_dense=True, run_tag='gdense',
            )
            g_art = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            assert g_art['format'] == 'native_rw_twera_attn_dense_graph_v2' and 'edges_dense' in g_art

            # Strict heldout leakage check under +999 corruption of heldout nodes
            ds_ac = sd_mod.load_or_build_subgraph_ac(
                cfg, dictionary, toy_bundle, torch.device('cpu'),
                target_nodes=4, eval_target_nodes=6, contexts_per_group=2, eval_replicate_contexts=2,
            )
            s1 = SubgraphSampler(g_art, dictionary, ds_ac['reference'], max_nodes=16, device='cpu')
            g_pert = deepcopy(g_art) if False else torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            for ell in g_pert['active_layers']:
                hm = g_pert['nodes'][ell]['heldout_mask']
                g_pert['nodes'][ell]['role_features_z'][hm] += 999.0
            for pk, ed in g_pert['edges_dense'].items():
                u_l, v_l = int(pk.split('->')[0][1:]) - 1, int(pk.split('->')[1][1:]) - 1
                hu, hv = g_pert['nodes'][u_l]['heldout_mask'], g_pert['nodes'][v_l]['heldout_mask']
                ed['log_lift'][hu, :] = 6.0; ed['log_lift'][:, hv] = 6.0
            s2 = SubgraphSampler(g_pert, dictionary, ds_ac['reference'], max_nodes=16, device='cpu')
            rec0 = ds_ac['train'][0]
            gc1, gs1, gt1, m1 = s1.sample_context_action_target(rec0, 0, np.random.default_rng(5), 'cpu', training=True)
            gc2, gs2, gt2, m2 = s2.sample_context_action_target(rec0, 0, np.random.default_rng(5), 'cpu', training=True)
            assert not ((set(gc1['node_keys']) | set(gs1['node_keys'])) & set(gt1['node_keys']))
            # Verify background nodes get zero readout weight omega when focal nodes exist
            for sg_chk in (gs1, gt1, s1.sample_ego_subgraph(0, 0, 'cpu', allowed_only=True)):
                is_f = sg_chk['node_meta'][:, 1] > 0.5
                is_bg = sg_chk['node_mask'] & (~is_f)
                assert torch.allclose(sg_chk['focal_w'][is_f].sum(), torch.tensor(1.0), atol=1e-5)
                if bool(is_bg.any()):
                    assert float(sg_chk['focal_w'][is_bg].abs().max()) == 0.0
            enc = DirectedGraphJEPAEncoder(num_tokens=17, hidden_dim=32, lorentz_dim=L, num_gnn_layers=2, heads=4).eval()
            with torch.no_grad():
                z_a = enc(collate_subgraphs([gc1, gs1, gt1]))
                z_b = enc(collate_subgraphs([gc2, gs2, gt2]))
            assert torch.allclose(z_a, z_b, atol=1e-5), f'Heldout leakage in Stage 2B encoder: {(z_a-z_b).abs().max()}'

            # Verify zero target-weight leakage into Predictor (gc, gs, meta)
            from .predictor import ActionConditionedSubgraphPredictor
            rec_leak = dict(rec0)
            rec_leak['edge_strength_1'] = torch.full_like(rec0['edge_strength_1'], 9999.0)
            if rec0.get('edge_strength_2') is not None:
                rec_leak['edge_strength_2'] = torch.full_like(rec0['edge_strength_2'], 9999.0)
            gcl, gsl, _, ml = s1.sample_context_action_target(rec_leak, 0, np.random.default_rng(5), 'cpu', training=True)
            pred = ActionConditionedSubgraphPredictor(lorentz_dim=L, hidden_dim=64).eval()
            with torch.no_grad():
                zh1 = pred(enc(collate_subgraphs([gc1])), enc(collate_subgraphs([gs1])), m1[None])
                zh2 = pred(enc(collate_subgraphs([gcl])), enc(collate_subgraphs([gsl])), ml[None])
            assert float((zh1 - zh2).abs().max()) == 0.0, 'Target weight leaked into Predictor!'

            res_b = st_mod.run_subgraph(
                cfg, graph_ckpt=g_res['graph_artifact'],
                target_nodes=4, eval_target_nodes=6, contexts_per_group=2, eval_replicate_contexts=2,
                max_nodes=16, hidden_dim=32, pred_hidden_dim=64,
                epochs=2, lr=3e-4, vicreg_weight=1.0, batch_groups=2,
                run_tag='sbtest', export_full=True,
            )
            cb = torch.load(res_b['coordinates'], map_location='cpu', weights_only=False)['bank']
            assert sum(len(v['dict_ids']) for v in cb.values()) == 36
            specs = [{'z': cb[0]['coords'][0], 'alpha': 0.8, 'radius': 1.2, 'tau': 0.25},
                     {'z': cb[1]['coords'][0], 'alpha': 0.6, 'radius': 1.2, 'tau': 0.25}]
            with bind_capability_regions(vision, dictionary, cb, specs) as (bound, rows):
                out_v = bound(pixel_values=torch.randn(1, 3, 16, 16))
                assert out_v.pooler_output.shape == (1, D)
                assert all(bool((rows[e] >= 0).all()) for e in rows)
    return {
        'stage2b_lorentz_centroid_sigreg_and_vicreg': True,
        'stage2b_bg_non_dilution_omega_readout': True,
        'stage2b_zero_target_leakage_to_predictor': True,
        'stage2b_zero_heldout_leakage_under_999_corruption': True,
        'stage2b_node_disjoint_subgraphs': True,
        'stage2b_tiny_clip_dense_train_export_bind_regions': True,
    }


def _run_masked_jepa_selftests(D=24):
    import numpy as np
    from . import graph as g_mod, data as data_mod
    from .masked_jepa import (
        FullVisibleGraphStore,
        MaskedGraphJEPAPredictor,
        VisibleLayerGraphEncoder,
        run_masked_subgraph,
    )

    torch.manual_seed(99)
    L = 8
    cfg = native_mlp_default_config(work_dir='unused')
    cfg.num_layers = 3; cfg.d_model = D; cfg.num_tokens = 17; cfg.mlp_width = 8
    cfg.stage2.ref_images_total = 4; cfg.stage2.active_layers = ('all',)
    cfg.stage2.train_trajectories = 4; cfg.stage2.val_unseen_trajectories = 3
    cfg.stage2.rollout_group_steps = 2; cfg.stage2.candidates_per_context = 3
    cfg.stage2.lorentz_dim = L; cfg.stage2.removal_min_k = 1; cfg.stage2.removal_max_k = 2
    cfg.stage2.heldout_primitive_fraction = .15
    vision = CLIPVisionModel(CLIPVisionConfig(
        hidden_size=D, intermediate_size=8, num_hidden_layers=3,
        num_attention_heads=4, image_size=16, patch_size=4, hidden_act='quick_gelu')).eval()
    masks = torch.tensor([[1] * 8 + [0] * 4, [0] * 4 + [1] * 8], dtype=torch.bool)
    dictionary = ProgressiveSharedDictionary(
        [LayerSharedRWDictionary(i, torch.randn(12, D) * .1, torch.randn(12) * .1,
                                 torch.randn(12, D) * .1, torch.zeros(2, D), masks,
                                 ['cars', 'mnist'], native_width=8) for i in range(3)],
        ['cars', 'mnist'], native_width=8)
    dictionary.requires_grad_(False); vision.requires_grad_(False)
    toy_bundle = SimpleNamespace(base_vision=vision, image_processor=SimpleNamespace(to_dict=lambda: {'toy': True}))
    images = {t: [(torch.randn(3, 16, 16), 0) for _ in range(64)] for t in ('cars', 'mnist')}

    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir = td
        cp = Path(td) / 'dict.pt'
        dictionary.save_checkpoint(cp)
        cfg.stage2.dictionary_ckpt = str(cp)
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(g_mod, 'load_frozen_base_bundle', return_value=toy_bundle), \
             patch.object(g_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             patch.object(data_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             contextlib.redirect_stdout(io.StringIO()):
            g_res = extract_and_audit_native_graph(
                cfg, target_nodes=4, eval_target_nodes=6,
                contexts_per_group=2, eval_replicate_contexts=2,
                train_gaps=(1,), extra_eval_gaps=(2,),
                min_lift=0.8, role_lift_thr=1.1, chunk_u=6,
                save_dense=True, run_tag='mgtest',
            )
            ds_g = data_mod.load_or_build(
                cfg, dictionary, toy_bundle, torch.device('cpu'),
                4, 6, contexts_per_group=2, eval_replicate_contexts=2,
                train_gaps=(1,), extra_eval_gaps=(2,),
            )
            g_art = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            g_pert = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            for ell in g_pert['active_layers']:
                g_pert['nodes'][ell]['role_features_z'][:, 11:] += 9999.0
            s1 = FullVisibleGraphStore(g_art, dictionary, ds_g['reference'], device='cpu')
            u_locs = [0, 1, 2]; v_locs = [3, 4, 5, 6]
            u_mask, v_mask = s1.make_bipartite_mask(0, u_locs, v_locs, np.random.default_rng(7), extra_u_frac=0.2, extra_v_frac=0.3, training=False)
            um_t = torch.from_numpy(u_mask); vm_t = torch.from_numpy(v_mask)
            for k in ('log_lift', 'log_twera', 'signed_consistency', 'vw_ln2'):
                g_pert['edges_dense']['B1->B2'][k][um_t[:, None] & vm_t[None, :]] = 9999.0
            s2 = FullVisibleGraphStore(g_pert, dictionary, ds_g['reference'], device='cpu')

            enc = VisibleLayerGraphEncoder(
                d_model=s1.d_model, intrinsic_feat_dim=s1.intrinsic_feat_dim,
                hidden_dim=32, lorentz_dim=L, num_hops=2, dropout=0.20, init_anchor=s1.P_anchor_full,
            ).eval()
            pred = MaskedGraphJEPAPredictor(lorentz_dim=L, hidden_dim=64, meta_dim=3, dropout=0.20).eval()
            with torch.no_grad():
                hb1 = enc.encode_base_layers(s1, [0, 1, 2])
                hb2 = enc.encode_base_layers(s2, [0, 1, 2])
                o1, wf1 = s1.build_window_ops([0, 1, 2], mask_pair=(0, 1), u_mask_np=u_mask, v_mask_np=v_mask, training=False, lorentz_dim=L)
                o2, wf2 = s2.build_window_ops([0, 1, 2], mask_pair=(0, 1), u_mask_np=u_mask, v_mask_np=v_mask, training=False, lorentz_dim=L)
                H1 = enc.encode_window(hb1, [0, 1, 2], o1, wf1)
                H2 = enc.encode_window(hb2, [0, 1, 2], o2, wf2)
                ui = torch.tensor(u_locs); vi = torch.tensor(v_locs)
                vm_f = torch.tensor([[1.0, 0.5, 0.0]] * len(u_locs))
                zv1 = enc.project_nodes(H1[0], ui)
                zv2 = enc.project_nodes(H2[0], ui)
                zh1 = pred(zv1, H1[0], ui, vm_f)
                zh2 = pred(zv2, H2[0], ui, vm_f)
                mu1 = enc.project_nodes(H1[1], vi)
                mu2 = enc.project_nodes(H2[1], vi)
                sc1 = pred.score_relations(zh1, mu1)
                sc2 = pred.score_relations(zh2, mu2)
            assert float((zh1 - zh2).abs().max()) == 0.0, f'role_z/masked edge leak into z_hat: {(zh1-zh2).abs().max()}'
            assert float((mu1 - mu2).abs().max()) == 0.0, f'role_z/masked edge leak into mu_v: {(mu1-mu2).abs().max()}'
            assert float((sc1 - sc2).abs().max()) == 0.0, f'role_z/masked edge leak into s_uv: {(sc1-sc2).abs().max()}'

            # Bit-exact 0.0 heldout isolation during training under +9999 corruption of ALL heldout edges!
            g_ho = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            for pk, ed in g_ho['edges_dense'].items():
                ul_i, vl_i = int(pk.split('->')[0][1:]) - 1, int(pk.split('->')[1][1:]) - 1
                hu, hv = g_ho['nodes'][ul_i]['heldout_mask'], g_ho['nodes'][vl_i]['heldout_mask']
                for k in ('log_lift', 'log_twera', 'signed_consistency', 'vw_ln2'):
                    ed[k][hu, :] = 9999.0; ed[k][:, hv] = 9999.0
            s_ho = FullVisibleGraphStore(g_ho, dictionary, ds_g['reference'], device='cpu')
            with torch.no_grad():
                o_a, wf_a = s1.build_window_ops([0, 1, 2], training=True, lorentz_dim=L)
                o_b, wf_b = s_ho.build_window_ops([0, 1, 2], training=True, lorentz_dim=L)
                Ha = enc.encode_window(hb1, [0, 1, 2], o_a, wf_a)
                Hb = enc.encode_window(enc.encode_base_layers(s_ho, [0, 1, 2]), [0, 1, 2], o_b, wf_b)
                for m in (0, 1, 2):
                    tr = ~s1.heldout_mask[m]
                    for fk in ('H', 'spec_in', 'spec_out', 'peer_in', 'peer_out', 'hop2_out'):
                        assert float((Ha[m][fk][tr] - Hb[m][fk][tr]).abs().max()) == 0.0, f'Heldout {fk} leak layer {m}'

            res_m = run_masked_subgraph(
                cfg, graph_ckpt=g_res['graph_artifact'], gap1_cache_path=ds_g['cache_path'],
                hidden_dim=32, pred_hidden_dim=64, num_hops=2,
                epochs=2, dict_groups_per_epoch=4, batch_groups=2, recv_subsample=6,
                lr=2e-4, jepa_weight=0.15, vicreg_weight=0.05, run_tag='mktest', export_full=True,
            )
            ckpt_m = torch.load(res_m['checkpoint'], map_location='cpu', weights_only=False)
            assert 'last_state' in ckpt_m and 'optimizer' in ckpt_m['last_state']
            rep_m = json.loads(Path(res_m['report']).read_text())
            for bk in ('random', 'fair_visible_50pct', 'fair_visible_uv_only', 'rw_768d', 'full_res_attn'):
                assert bk in rep_m['baselines'], f'Missing baseline {bk}'
            bank_m = torch.load(res_m['coordinates'], map_location='cpu', weights_only=False)['bank']
            assert sum(len(v['dict_ids']) for v in bank_m.values()) == 36
    return {
        'masked_bit_exact_zero_role_z_and_masked_edge_leakage': True,
        'masked_bit_exact_zero_heldout_leakage_training': True,
        'masked_tiny_clip_baselines_best_last_export': True,
    }


def _run_v7_directed_selftests(D=24):
    import numpy as np
    from . import graph as g_mod, data as data_mod
    from .geometry import project_role_subspace
    from .v7_directed import (
        V7DirectedGraphJEPA,
        V7GraphOperatorStore,
        run_v7_ablation_and_final,
    )

    torch.manual_seed(177)
    L = 8
    cfg = native_mlp_default_config(work_dir='unused')
    cfg.num_layers = 3; cfg.d_model = D; cfg.num_tokens = 17; cfg.mlp_width = 8
    cfg.stage2.ref_images_total = 4; cfg.stage2.active_layers = ('all',)
    cfg.stage2.train_trajectories = 4; cfg.stage2.val_unseen_trajectories = 3
    cfg.stage2.rollout_group_steps = 2; cfg.stage2.candidates_per_context = 3
    cfg.stage2.lorentz_dim = L; cfg.stage2.removal_min_k = 1; cfg.stage2.removal_max_k = 2
    cfg.stage2.heldout_primitive_fraction = .15
    vision = CLIPVisionModel(CLIPVisionConfig(
        hidden_size=D, intermediate_size=8, num_hidden_layers=3,
        num_attention_heads=4, image_size=16, patch_size=4, hidden_act='quick_gelu')).eval()
    masks = torch.tensor([[1] * 8 + [0] * 4, [0] * 4 + [1] * 8], dtype=torch.bool)
    dictionary = ProgressiveSharedDictionary(
        [LayerSharedRWDictionary(i, torch.randn(12, D) * .1, torch.randn(12) * .1,
                                 torch.randn(12, D) * .1, torch.zeros(2, D), masks,
                                 ['cars', 'mnist'], native_width=8) for i in range(3)],
        ['cars', 'mnist'], native_width=8)
    dictionary.requires_grad_(False); vision.requires_grad_(False)
    toy_bundle = SimpleNamespace(base_vision=vision, image_processor=SimpleNamespace(to_dict=lambda: {'toy': True}))
    images = {t: [(torch.randn(3, 16, 16), 0) for _ in range(64)] for t in ('cars', 'mnist')}

    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir = td
        cp = Path(td) / 'dict.pt'
        dictionary.save_checkpoint(cp)
        cfg.stage2.dictionary_ckpt = str(cp)
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(g_mod, 'load_frozen_base_bundle', return_value=toy_bundle), \
             patch.object(g_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             patch.object(data_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             contextlib.redirect_stdout(io.StringIO()):
            g_res = extract_and_audit_native_graph(
                cfg, target_nodes=4, eval_target_nodes=6,
                contexts_per_group=2, eval_replicate_contexts=2,
                train_gaps=(1,), extra_eval_gaps=(2,),
                min_lift=0.8, role_lift_thr=1.1, chunk_u=6,
                save_dense=True, run_tag='v7gtest',
            )
            ds_g = data_mod.load_or_build(
                cfg, dictionary, toy_bundle, torch.device('cpu'),
                4, 6, contexts_per_group=2, eval_replicate_contexts=2,
                train_gaps=(1,), extra_eval_gaps=(2,),
            )
            g_art = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            g_pert = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            for ell in g_pert['active_layers']:
                g_pert['nodes'][ell]['role_features_z'][:, 11:] += 9999.0
            s1 = V7GraphOperatorStore(g_art, dictionary, ds_g['reference'], device='cpu', lorentz_dim=L)
            u_locs = [0, 1, 2]; v_locs = [3, 4, 5, 6]
            um, vm = s1.make_bipartite_mask(0, u_locs, v_locs, np.random.default_rng(7), extra_u_frac=0.2, extra_v_frac=0.3, training=False)
            um_t = torch.from_numpy(um); vm_t = torch.from_numpy(vm)
            for k in ('log_lift', 'log_twera', 'signed_consistency', 'vw_ln2'):
                g_pert['edges_dense']['B1->B2'][k][um_t[:, None] & vm_t[None, :]] = 9999.0
            s2 = V7GraphOperatorStore(g_pert, dictionary, ds_g['reference'], device='cpu', lorentz_dim=L)

            mdl = V7DirectedGraphJEPA(
                d_model=s1.d_model, intrinsic_feat_dim=s1.intrinsic_feat_dim, q_spec=s1.q_spec,
                hidden_dim=32, lorentz_dim=L, num_hops=2, dropout=0.10,
                use_graph_attn=True, shell_locked=False, antipodal_signed=False,
            ).eval()
            with torch.no_grad():
                anc1 = mdl.get_rw_anchors(s1)
                anc2 = mdl.get_rw_anchors(s2)
                o1, wf1 = s1.build_window_ops([0, 1, 2], mask_pair=(0, 1), um_np=um, vm_np=vm, anchor_rw=anc1, q_half=mdl.q_half, training=False, include_svd=True)
                o2, wf2 = s2.build_window_ops([0, 1, 2], mask_pair=(0, 1), um_np=um, vm_np=vm, anchor_rw=anc2, q_half=mdl.q_half, training=False, include_svd=True)
                Z1, _ = mdl.encode_window(s1, [0, 1, 2], ops=o1, win_feats=wf1, training_peers=False)
                Z2, _ = mdl.encode_window(s2, [0, 1, 2], ops=o2, win_feats=wf2, training_peers=False)
                ui = torch.tensor(u_locs); vi = torch.tensor(v_locs)
                zu1, zv1 = Z1[0][ui], Z1[1][vi]
                zu2, zv2 = Z2[0][ui], Z2[1][vi]
                assert zu1.shape == (len(u_locs), L + 1)
                assert torch.allclose(lorentz_inner(zu1, zu1), -torch.ones(len(u_locs)), atol=2e-4)
                pi_out = project_role_subspace(zu1, 'write', curvature=1.0)
                pi_in = project_role_subspace(zv1, 'read', curvature=1.0)
                assert torch.allclose(lorentz_inner(pi_out, pi_out), -torch.ones(len(u_locs)), atol=2e-4)
                assert torch.allclose(lorentz_inner(pi_in, pi_in), -torch.ones(len(v_locs)), atol=2e-4)
                sc1 = mdl.score_relations(zu1, zv1, align_specificity=True)
                sc2 = mdl.score_relations(zu2, zv2, align_specificity=True)
                s_uv = mdl.score_relations(zu1[:3], zu1[:3], align_specificity=False)
                assert float((s_uv - s_uv.T).abs().max()) > 1e-4, 'Directed score should be asymmetric!'
            assert float((zu1 - zu2).abs().max()) == 0.0, f'role_z/masked edge leak into z_u: {(zu1-zu2).abs().max()}'
            assert float((zv1 - zv2).abs().max()) == 0.0, f'role_z/masked edge leak into z_v: {(zv1-zv2).abs().max()}'
            assert float((sc1 - sc2).abs().max()) == 0.0, f'role_z/masked edge leak into s_uv: {(sc1-sc2).abs().max()}'

            # Bit-exact 0.0 heldout isolation during training under +9999 corruption of heldout edges & heldout RW vectors!
            g_ho = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
            for pk, ed in g_ho['edges_dense'].items():
                ul_i, vl_i = int(pk.split('->')[0][1:]) - 1, int(pk.split('->')[1][1:]) - 1
                hu, hv = g_ho['nodes'][ul_i]['heldout_mask'], g_ho['nodes'][vl_i]['heldout_mask']
                for k in ('log_lift', 'log_twera', 'signed_consistency', 'vw_ln2'):
                    ed[k][hu, :] = 9999.0; ed[k][:, hv] = 9999.0
            from copy import deepcopy
            dict_ho = deepcopy(dictionary)
            for ell in (0, 1, 2):
                hm = g_ho['nodes'][ell]['heldout_mask']
                dids = g_ho['nodes'][ell]['dict_ids'][hm]
                if dids.numel() > 0:
                    dict_ho.layers[ell].r[dids] += 9999.0
                    dict_ho.layers[ell].w[dids] += 9999.0
            s_ho = V7GraphOperatorStore(g_ho, dict_ho, ds_g['reference'], device='cpu', lorentz_dim=L)
            with torch.no_grad():
                anc_ho = mdl.get_rw_anchors(s_ho)
                oa, wfa = s1.build_window_ops([0, 1, 2], anchor_rw=anc1, q_half=mdl.q_half, training=True, include_svd=True)
                ob, wfb = s_ho.build_window_ops([0, 1, 2], anchor_rw=anc_ho, q_half=mdl.q_half, training=True, include_svd=True)
                Za, _ = mdl.encode_window(s1, [0, 1, 2], ops=oa, win_feats=wfa, training_peers=True)
                Zb, _ = mdl.encode_window(s_ho, [0, 1, 2], ops=ob, win_feats=wfb, training_peers=True)
                for m in (0, 1, 2):
                    tr = ~s1.heldout_mask[m]
                    diff_ho = float((Za[m][tr] - Zb[m][tr]).abs().max())
                    assert diff_ho == 0.0, f'Heldout leak in v7 layer {m}: {diff_ho}'

            # End-to-end miniature train-v7 final export, single-coord region lookup & bind_capability_regions
            res_v7 = run_v7_ablation_and_final(
                cfg, graph_ckpt=g_res['graph_artifact'], gap1_cache_path=ds_g['cache_path'],
                stage='final', final_epochs=2, hidden_dim=32, lr=5e-4,
                sim_steps=2, dict_window_groups=4, batch_groups=2, run_tag='v7test',
            )
            cb = torch.load(res_v7['coordinates'], map_location='cpu', weights_only=False)['bank']
            assert sum(len(v['dict_ids']) for v in cb.values()) == 36
            assert all(set(v.keys()) == {'dict_ids', 'coords'} and v['coords'].shape[1] == L + 1 for v in cb.values())
            for rname in ('full', 'write', 'read', 'write_to_read'):
                out_r = region(res_v7['coordinates'], 0, 0, top_k=4, role=rname)
                assert len(out_r) == 4 and all((p['layer'], p['dict_id']) != ('B1', 0) for p in out_r)
            specs = [{'z': cb[0]['coords'][0], 'alpha': 0.8, 'radius': 1.2, 'tau': 0.25},
                     {'z': cb[1]['coords'][0], 'alpha': 0.6, 'radius': 1.2, 'tau': 0.25}]
            with bind_capability_regions(vision, dictionary, cb, specs) as (bound, rows):
                out_v = bound(pixel_values=torch.randn(1, 3, 16, 16))
                assert out_v.pooler_output.shape == (1, D)
                assert all(bool((rows[e] >= 0).all()) for e in rows)
    return {
        'v7_single_coord_directed_subspace_asymmetry': True,
        'v7_bit_exact_zero_role_z_and_masked_edge_leakage': True,
        'v7_bit_exact_zero_heldout_rw_and_edge_leakage': True,
        'v7_tiny_clip_export_region_subspaces_and_bind': True,
    }


def _run_native_graph_selftests(D=24):
    torch.manual_seed(123)
    # 1. Exact finite-difference Jacobian check for LN1 + 12-head Attn OV + LN2 against real CLIPVisionLayer
    vis_cfg = CLIPVisionConfig(
        hidden_size=D, intermediate_size=8, num_hidden_layers=3,
        num_attention_heads=4, image_size=16, patch_size=4, hidden_act='quick_gelu')
    vision = CLIPVisionModel(vis_cfg).eval()
    layer1 = vision.vision_model.encoder.layers[1]
    x_pre1 = torch.randn(2, 17, D) * 0.5
    dx_res = torch.randn(2, 17, D) * 0.3
    eps = 1e-3

    def _run_up_to_post_ln2(x_in):
        h1 = layer1.layer_norm1(x_in)
        attn_out, _ = layer1.self_attn(h1)
        x_pre2 = x_in + attn_out
        return layer1.layer_norm2(x_pre2)

    with torch.no_grad():
        h1 = layer1.layer_norm1(x_pre1)
        ap = exact_attn_probs(h1, layer1.self_attn)
        x_pre2 = x_pre1 + layer1.self_attn(h1)[0]
        # Linearized prediction (holding attention probs fixed, exact OV + LN1 + LN2 Jacobians)
        dh2_res = ln_jacobian_apply(dx_res, x_pre2, layer1.layer_norm2)
        dh1 = ln_jacobian_apply(dx_res, x_pre1, layer1.layer_norm1)
        dx_attn = attn_ov_apply(dh1, ap, layer1.self_attn)
        dh2_attn = ln_jacobian_apply(dx_attn, x_pre2, layer1.layer_norm2)
        dh2_lin = dh2_res + dh2_attn

        # Central finite difference holding attn probs fixed at x_pre1
        def _run_frozen_attn(x_in):
            h1_ = layer1.layer_norm1(x_in)
            sa = layer1.self_attn
            H, dh = sa.num_heads, sa.head_dim
            v_ = sa.v_proj(h1_).reshape(2, 17, H, dh).permute(0, 2, 1, 3)
            routed_ = torch.matmul(ap, v_).permute(0, 2, 1, 3).reshape(2, 17, D)
            return layer1.layer_norm2(x_in + sa.out_proj(routed_))

        fd = (_run_frozen_attn(x_pre1 + eps * dx_res) - _run_frozen_attn(x_pre1 - eps * dx_res)) / (2.0 * eps)
        jac_rel_err = float((dh2_lin - fd).abs().max() / fd.abs().max())
        assert jac_rel_err < 2e-3, f'Res+Attn_OV Jacobian error too high: {jac_rel_err}'

    # 2. Zero heldout leakage in BOTH compute_enabled_global_lift AND extract_directed_structural_role_features
    active = [0, 1, 2]
    n_u = 8
    ho_masks = {ell: torch.tensor([True, False, False, False, False, False, False, False]) for ell in active}
    pair_data_1 = {}
    pair_data_2 = {}
    base_1, base_2 = {}, {}
    for ell in active:
        b = {
            'log1p_act_rms': torch.rand(n_u) + 0.1, 'act_mean_over_rms': torch.randn(n_u) * 0.2,
            'neg_lobe_frac': torch.rand(n_u) * 0.3, 'pos_gate_frac': torch.rand(n_u),
            'gate_rms': torch.rand(n_u) + 0.1, 'gate_std': torch.rand(n_u) * 0.2,
            'cls_vs_total_rms_ratio': torch.rand(n_u) + 0.5, 'patch_spatial_entropy': torch.rand(n_u),
            'image_selectivity_ipr': torch.rand(n_u), 'log1p_write_norm': torch.rand(n_u) + 0.2,
            'log1p_read_norm': torch.rand(n_u) + 0.2,
        }
        base_1[ell] = b
        base_2[ell] = {k: v.clone() for k, v in b.items()}
        for k in base_2[ell]:
            base_2[ell][k][0] += 99.0  # drastically perturb heldout node 0!
    for ell in (0, 1):
        M1 = torch.rand(n_u, n_u) + 0.1
        M2 = M1.clone()
        M2[0, :] *= 50.0
        M2[:, 0] *= 50.0
        l1 = compute_enabled_global_lift(M1, ho_masks[ell], ho_masks[ell + 1])
        l2 = compute_enabled_global_lift(M2, ho_masks[ell], ho_masks[ell + 1])
        assert torch.allclose(l1[1:, 1:].mean(dim=0), torch.ones(n_u - 1), atol=1e-5)
        assert torch.allclose(l1[1:, 1:], l2[1:, 1:], atol=1e-5)
        sc = torch.randn(n_u, n_u).clamp(-1.0, 1.0)
        sc2 = sc.clone(); sc2[0, :] = -sc2[0, :]; sc2[:, 0] = -sc2[:, 0]
        ar = torch.rand(n_u)
        ar2 = ar.clone(); ar2[0] = 0.99
        pair_data_1[(ell, ell + 1)] = {'lift': l1, 'twera': M1, 'signed_consistency': sc, 'attn_routing_ratio': ar}
        pair_data_2[(ell, ell + 1)] = {'lift': l2, 'twera': M2, 'signed_consistency': sc2, 'attn_routing_ratio': ar2}

    _, z1, _ = extract_directed_structural_role_features(active, base_1, pair_data_1, ho_masks, role_lift_thr=1.1, min_lift_fallback=0.8, device=torch.device('cpu'))
    _, z2, _ = extract_directed_structural_role_features(active, base_2, pair_data_2, ho_masks, role_lift_thr=1.1, min_lift_fallback=0.8, device=torch.device('cpu'))
    for ell in active:
        assert z1[ell].shape == (n_u, 64) and torch.isfinite(z1[ell]).all()
        diff_ho = float((z1[ell][1:] - z2[ell][1:]).abs().max())
        assert diff_ho < 1e-4, f'Heldout leakage into role_features_z at layer {ell}: {diff_ho}'

    # 3. CSR pack + lossless filter_csr_layer_pair
    l_t = pair_data_1[(0, 1)]['lift']
    csr = pack_csr_layer_pair(torch.arange(n_u), torch.arange(n_u), l_t,
                              pair_data_1[(0, 1)]['twera'], pair_data_1[(0, 1)]['signed_consistency'],
                              torch.randn(n_u, n_u), min_lift=0.8)
    csr_f = filter_csr_layer_pair(csr, 1.1)
    mask_ref = l_t >= 1.1
    assert csr_f['nnz'] == int(mask_ref.sum().item())
    assert 'vw_ln2' in csr_f and 'log_twera' in csr_f

    # 4. Tiny 3-layer CLIP end-to-end graph + 64D role extraction
    cfg = native_mlp_default_config(work_dir='unused')
    cfg.num_layers = 3; cfg.d_model = D; cfg.num_tokens = 17; cfg.mlp_width = 8
    cfg.stage2.ref_images_total = 4; cfg.stage2.active_layers = ('all',)
    cfg.stage2.train_trajectories = 4; cfg.stage2.val_unseen_trajectories = 3
    cfg.stage2.rollout_group_steps = 2; cfg.stage2.candidates_per_context = 3
    cfg.stage2.removal_min_k = 1; cfg.stage2.removal_max_k = 2; cfg.stage2.heldout_primitive_fraction = .15
    masks = torch.tensor([[1] * 8 + [0] * 4, [0] * 4 + [1] * 8], dtype=torch.bool)
    dictionary = ProgressiveSharedDictionary(
        [LayerSharedRWDictionary(i, torch.randn(12, D) * .1, torch.randn(12) * .1,
                                 torch.randn(12, D) * .1, torch.zeros(2, D), masks,
                                 ['cars', 'mnist'], native_width=8) for i in range(3)],
        ['cars', 'mnist'], native_width=8)
    dictionary.requires_grad_(False)
    vision.requires_grad_(False)
    toy_bundle = SimpleNamespace(base_vision=vision, image_processor=SimpleNamespace(to_dict=lambda: {'toy': True}))
    images = {t: [(torch.randn(3, 16, 16), 0) for _ in range(64)] for t in ('cars', 'mnist')}
    from . import graph as g_mod, data as data_mod
    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir = td
        cp = Path(td) / 'dict.pt'
        dictionary.save_checkpoint(cp)
        cfg.stage2.dictionary_ckpt = str(cp)
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(g_mod, 'load_frozen_base_bundle', return_value=toy_bundle), \
             patch.object(g_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             patch.object(data_mod, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)), \
             contextlib.redirect_stdout(io.StringIO()):
            g_res = extract_and_audit_native_graph(
                cfg, target_nodes=4, eval_target_nodes=6,
                contexts_per_group=3, eval_replicate_contexts=2,
                train_gaps=(1,), extra_eval_gaps=(2,),
                min_lift=0.8, role_lift_thr=1.1, chunk_u=6, run_tag='gtest',
            )
        g_art = torch.load(g_res['graph_artifact'], map_location='cpu', weights_only=False)
        assert g_art['format'] == 'native_rw_twera_attn_graph_v1'
        assert set(g_art['edges_csr'].keys()) == {'B1->B2', 'B2->B3'}
        assert len(g_art['nodes']) == 3 and g_art['total_atoms'] == 36
        assert len(g_art['role_feature_names']) == 64
        assert all(g_art['nodes'][e]['role_features_z'].shape[1] == 64 for e in (0, 1, 2))
        assert all(bool(torch.isfinite(g_art['nodes'][e]['role_features_z']).all()) for e in (0, 1, 2))
    return {
        'graph_res_attn_ov_jacobian_rel_err': jac_rel_err,
        'graph_lift_and_64d_roles_zero_heldout_leakage': True,
        'graph_csr_pack_filter_lossless': True,
        'graph_tiny_clip_twera_attn_and_64d_roles': True,
    }
