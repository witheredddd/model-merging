"""CPU tests: source-axis KL invariants, hubness invariance, tiny CLIP teacher, train/export."""
from __future__ import annotations
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.nn import functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel
from ..config import native_mlp_default_config
from ..common.native_ops import quick_gelu_exact
from ..stage1_dictionary.dictionary import LayerSharedRWDictionary, ProgressiveSharedDictionary
from ..stage2_jepa.model import lorentz_inner
from .model import (GraphJEPA, raw_edge_strength, connection_target,
                    specific_connection_target, specific_connection_loss)
from .data import bind_nodes, capture_inputs, encoder_layers
from .regions import region


def run_selftest():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(42)
    T, D, K, N, L, H = 197, 24, 4, 9, 8, 32
    model = GraphJEPA(D, T, H, L, 4)
    h = torch.randn(5, T, D)
    r = torch.randn(K + N, D) * .2
    b = torch.randn(K + N) * .1
    w = torch.randn(K + N, D) * .2
    z = model.encoder(h, r, b, w)
    assert z.shape == (K + N, L + 1) and torch.allclose(lorentz_inner(z, z), -torch.ones(K + N), atol=2e-4)
    assert model.predictor.source_role.in_features == L + 2
    assert model.predictor.receiver_role.in_features == L
    assert not any('energy_proj' in n or 'query_seeds' in n for n in model.state_dict())

    out_p = model.predictor(z[:K], z[K:], .7, .25)
    scores = out_p['scores']
    assert scores.shape == (K, N)
    assert torch.allclose(scores.softmax(dim=0).sum(dim=0), torch.ones(N), atol=1e-6)

    # Permutation equivariance along both source and receiver axes.
    perm_s, perm_t = torch.randperm(K), torch.randperm(N)
    permuted = model.predictor(z[:K][perm_s], z[K:][perm_t], .7, .25)['scores']
    assert torch.allclose(permuted, scores[perm_s][:, perm_t], atol=2e-5, rtol=2e-5)

    # Test edge matrix with one zero-mass source row and one zero receiver column.
    e = torch.rand(K, N) + 0.05
    e[0] = 0.0
    e[:, 2] = 0.0
    p, mask = connection_target(e)
    assert not mask[0] and not p[0].any() and torch.allclose(p[mask].sum(-1), torch.ones(K - 1))

    # Fewer than 2 valid rows -> None.
    e_one = torch.zeros_like(e)
    e_one[1] = 1.0
    assert specific_connection_loss(scores, e_one) is None
    assert specific_connection_loss(scores, torch.zeros_like(e)) is None

    # Exact formula check.
    tgt = specific_connection_target(e)
    assert tgt['usable'] and tgt['K'] == K - 1 and int(tgt['valid_cols'].sum().item()) == N - 1
    p_valid = e[1:].double()
    p_valid = p_valid / p_valid.sum(dim=-1, keepdim=True)
    p_bar = p_valid.mean(dim=0)
    cols = p_bar > 0
    T_exp = p_valid[:, cols] / ((K - 1) * p_bar[cols][None, :])
    log_q_exp = scores[1:][:, cols].double().log_softmax(dim=0)
    kl_exp = (p_bar[cols] * (torch.xlogy(T_exp, T_exp) - T_exp * log_q_exp).sum(dim=0)).sum()
    loss_val = specific_connection_loss(scores, e)
    assert abs(float(loss_val.double() - kl_exp)) < 1e-6

    # Hubness / receiver-bias invariance.
    bias_v = torch.randn(1, N) * 5.0
    assert torch.allclose((scores + bias_v).log_softmax(dim=0), scores.log_softmax(dim=0), atol=1e-6)
    loss_biased = specific_connection_loss(scores + bias_v, e)
    assert abs(float(loss_biased - loss_val)) < 1e-6

    # Source-blind identity: constant across sources => loss == I_source (R_specific == 0).
    scores_blind = bias_v.expand(K, N)
    loss_blind = specific_connection_loss(scores_blind, e)
    assert abs(float(loss_blind.double() - tgt['i_source'])) < 1e-6

    # Oracle identity: scores = log(T_pos) => loss == 0.
    scores_oracle = torch.zeros(K, N, dtype=torch.float64)
    scores_oracle[1:, cols] = T_exp.clamp_min(1e-30).log()
    assert abs(float(specific_connection_loss(scores_oracle, e))) < 1e-6

    # Finite nonzero gradients on encoder and predictor role maps.
    loss_val.backward()
    for mod in (model.encoder.read_pattern, model.encoder.write_direction,
                model.predictor.source_role, model.predictor.receiver_role):
        grad = mod.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and float(grad.norm()) > 0

    # Raw native write RMS formula check.
    beta = torch.rand(N) + .2
    a = torch.randn(T, D)
    aa = a + torch.randn_like(a) * .002
    e_rms = raw_edge_strength(a, aa, r[K:], b[K:], w[K:], beta)
    exact = ((quick_gelu_exact(F.linear(aa, r[K:], b[K:])) - quick_gelu_exact(F.linear(a, r[K:], b[K:])))[:, :, None]
             * w[K:][None, :, :] * beta[None, :, None]).square().sum(-1).mean(0).sqrt()
    assert torch.allclose(e_rms, exact, atol=1e-6, rtol=3e-4)
    assert not raw_edge_strength(a, a, r[K:], b[K:], w[K:], beta).any()

    # End-to-end 3-layer miniature CLIP: gap_1 train/val + gap_2 extra_val, export & region lookup.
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

    layers = encoder_layers(vision)
    originals = [l.mlp for l in layers]
    rows = {i: masks[0].float().clone() for i in range(3)}
    rows[0][0] = 0
    pixel = torch.randn(1, 3, 16, 16)
    with bind_nodes(vision, dictionary, rows=rows) as bound:
        base = capture_inputs(bound, pixel, [0, 1])
    changed = dict(rows)
    changed[0] = rows[0].clone()
    changed[0][0] = .9
    with bind_nodes(vision, dictionary, rows=changed) as bound:
        after = capture_inputs(bound, pixel, [0, 1])
    assert torch.equal(base[0], after[0]) and not torch.equal(base[1], after[1])
    assert all(l.mlp is orig for l, orig in zip(layers, originals))

    toy_bundle = SimpleNamespace(base_vision=vision, image_processor=SimpleNamespace(to_dict=lambda: {'toy': True}))
    images = {t: [(torch.randn(3, 16, 16), 0) for _ in range(48)] for t in ('cars', 'mnist')}
    from . import train, data
    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir = td
        cp = Path(td) / 'dict.pt'
        dictionary.save_checkpoint(cp)
        cfg.stage2.dictionary_ckpt = str(cp)
        with patch.object(torch.cuda, 'is_available', return_value=False),              patch.object(train, 'load_frozen_base_bundle', return_value=toy_bundle),              patch.object(data, 'load_hf_task_splits', side_effect=lambda t, *a: (images[t], None, None)),              contextlib.redirect_stdout(io.StringIO()):
            result = train.run(cfg, target_nodes=4, eval_target_nodes=6, batch_contexts=2,
                               encode_chunk=3, run_tag='selftest', train_gaps=(1,), extra_eval_gaps=(2,))
            report = json.loads(Path(result['report']).read_text())
            ds = data.load_or_build(cfg, dictionary, toy_bundle, torch.device('cpu'), 4, 6,
                                    train_gaps=(1,), extra_eval_gaps=(2,))
        assert report['epochs'][0]['epoch'] == 0 and len(report['epochs']) == 3
        assert report['split_isolation']['heldout_receivers_in_train'] == 0
        assert report['best_validation']['coverage']['nonzero_sources'] > 0
        va = report['best_validation']['all']
        for key in ('specific_kl', 'i_source', 'R_specific', 'shuffled_specific_kl',
                    'shuffle_kl_gap', 'static_R_specific', 'source_top1_acc'):
            assert key in va, f'Missing {key}'
        assert 'gap_2' in report['best_extra_validation']
        assert report['ec_status'] == 'not_run'
        assert all((r['target_layer'] - r['source_layer']) == 1 for r in ds['train'] + ds['val'])
        assert all((r['target_layer'] - r['source_layer']) == 2 for r in ds['extra_val']['gap_2'])
        assert all(r['receiver_pre'].shape[-1] == 17 and r['source_activation'].shape[-1] == 17 for r in ds['train'])
        assert all(not r['source_heldout'].any() and not r['target_heldout'].any() for r in ds['train'])
        bank = torch.load(result['coordinates'], map_location='cpu', weights_only=False)['bank']
        assert sum(len(v['dict_ids']) for v in bank.values()) == 36
        out = region(result['coordinates'], 0, 0, top_k=4)
        assert len(out) == 4 and all((p['layer'], p['dict_id']) != ('B1', 0) for p in out)
    return {
        'no_activation_bypass': True,
        'no_receiver_magnitude_prior': True,
        'receiver_bias_hubness_invariant': True,
        'source_blind_equals_i_source': True,
        'oracle_loss_zero': True,
        'exact_source_axis_kl_formula': True,
        'lorentz_coordinates': True,
        'real_node_permutation_equivariance': True,
        'zero_edge_rows_excluded': True,
        'encoder_and_directed_geometry_gradients': True,
        'native_write_rms_formula': True,
        'strictly_downstream_real_clip_hooks': True,
        'gap1_train_val_and_gap2_extra_val': True,
        'tiny_clip_cache_train_export_region': True,
    }
