"""CPU tests: I_source = I_stable + I_dynamic decomposition, multi-context CLIP cache & export."""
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
from .model import (GraphJEPA, specific_connection_target, specific_connection_loss)
from .regions import region


def run_selftest():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(42)
    T, D, M, K, N, L, H = 197, 24, 4, 4, 9, 8, 32
    model = GraphJEPA(D, T, H, L, 4)
    h = torch.randn(5, T, D)
    r = torch.randn(K + N, D) * .2
    b = torch.randn(K + N) * .1
    w = torch.randn(K + N, D) * .2
    z = model.encoder(h, r, b, w)
    assert z.shape == (K + N, L + 1) and torch.allclose(lorentz_inner(z, z), -torch.ones(K + N), atol=2e-4)

    out_p = model.predictor(z[:K], z[K:], .7, .25)
    scores = out_p['scores']
    assert scores.shape == (K, N)
    assert torch.allclose(scores.softmax(dim=0).sum(dim=0), torch.ones(N), atol=1e-6)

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
    for mod in (model.encoder.read_pattern, model.encoder.write_direction,
                model.predictor.source_role, model.predictor.receiver_role):
        grad = mod.weight.grad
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
                               batch_contexts=2, encode_chunk=3, run_tag='selftest',
                               train_gaps=(1,), extra_eval_gaps=(2,))
            report = json.loads(Path(result['report']).read_text())
            ds = data.load_or_build(cfg, dictionary, toy_bundle, torch.device('cpu'), 4, 6,
                                    contexts_per_group=3, eval_replicate_contexts=2,
                                    train_gaps=(1,), extra_eval_gaps=(2,))
        assert report['epochs'][0]['epoch'] == 0 and len(report['epochs']) == 3
        assert report['split_isolation']['heldout_receivers_in_train'] == 0
        assert all(r['edge_strength'].shape == (3, 3, 4) for r in ds['train'])
        assert all(r['edge_strength'].shape == (3, 3, 6) and r['replicate_edge_strength'].shape == (2, 3, 6) for r in ds['val'])
        assert all(bool((r['receiver_weight'] > 0).all()) for r in ds['train'] + ds['val'])
        assert all((r['target_layer'] - r['source_layer']) == 1 for r in ds['train'] + ds['val'])
        assert all((r['target_layer'] - r['source_layer']) == 2 for r in ds['extra_val']['gap_2'])
        assert all(not r['source_heldout'].any() and not r['target_heldout'].any() for r in ds['train'])
        va = report['best_validation']['all']
        for key in ('stable_kl', 'i_stable', 'i_source', 'i_dynamic', 'stable_info_fraction',
                    'R_stable', 'shuffle_kl_gap', 'static_R_stable', 'source_top1_acc'):
            assert key in va, f'Missing {key}'
        assert 'cross_context_stability' in report['best_validation']
        assert 'physical_rw_reference' in report and 'rw_ln2_cos_sq' in report['physical_rw_reference']
        assert 'gap_2' in report['best_extra_validation']
        bank = torch.load(result['coordinates'], map_location='cpu', weights_only=False)['bank']
        assert sum(len(v['dict_ids']) for v in bank.values()) == 36
        out = region(result['coordinates'], 0, 0, top_k=4)
        assert len(out) == 4 and all((p['layer'], p['dict_id']) != ('B1', 0) for p in out)
    return {
        'info_decomp_random_and_masked': True,
        'info_decomp_pure_static_zero_dynamic': True,
        'info_decomp_pure_dynamic_zero_stable': True,
        'receiver_bias_hubness_invariant': True,
        'source_blind_equals_i_stable': True,
        'oracle_loss_zero': True,
        'encoder_and_directed_geometry_gradients': True,
        'physical_rw_reference_present': True,
        'cross_context_stability_replicates': True,
        'tiny_clip_multi_context_cache_train_export_region': True,
    }
