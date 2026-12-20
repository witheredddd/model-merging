"""Stage 2B trainer: Subgraph-to-Subgraph Action-Conditioned Graph-JEPA in Lorentz-64D."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import random
import re
import time
import numpy as np
import torch
from torch.nn import functional as F
from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from .encoder import DirectedGraphJEPAEncoder, SubgraphSampler, collate_subgraphs
from .geometry import (
    lorentz_log_origin,
    lorentz_pairwise_distance,
    lorentz_squared_distance,
    tangent_vicreg_loss,
)
from .model import specific_connection_target
from .predictor import ActionConditionedSubgraphPredictor
from .subgraph_data import load_or_build_subgraph_ac


@torch.no_grad()
def _ema_update(target, online, momentum):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.data.mul_(momentum).add_(po.data, alpha=1.0 - momentum)


@torch.no_grad()
def _tangent_stats(z, curvature):
    u = lorentz_log_origin(z.float(), curvature=curvature)
    rad = u.norm(dim=-1)
    uc = u - u.mean(dim=0, keepdim=True)
    if uc.shape[0] < 2:
        eff_rank = 1.0
    else:
        sv2 = torch.linalg.svdvals(uc.double()).square()
        eff_rank = float(sv2.sum().square() / sv2.square().sum().clamp_min(1e-24))
    return {
        'radius_mean': float(rad.mean()),
        'radius_max': float(rad.max()),
        'radius_std': float(rad.std(unbiased=False)),
        'tangent_eff_rank': eff_rank,
    }


@torch.no_grad()
def _sample_group_batch(sampler, rec, rng, device, training=True, use_replicate=False):
    cs, ss, ts, ms = [], [], [], []
    n_act = len(rec['action_ids'])
    for k in range(n_act):
        gc, gs, gt, meta = sampler.sample_context_action_target(
            rec, k, rng, device, training=training, use_replicate=use_replicate
        )
        cs.append(gc); ss.append(gs); ts.append(gt); ms.append(meta)
    return collate_subgraphs(cs), collate_subgraphs(ss), collate_subgraphs(ts), torch.stack(ms, dim=0)


@torch.no_grad()
def _evaluate(encoder, target_encoder, predictor, sampler, val_recs, device, curvature, seed=101):
    encoder.eval(); target_encoder.eval(); predictor.eval()
    rng = np.random.default_rng(seed)
    all_zt, all_zs = [], []
    sums = {'dL2': 0.0, 'sh_dL2': 0.0, 'rep_dL2': 0.0, 'rep_sh_dL2': 0.0,
            't1': 0.0, 't2': 0.0, 's1_t1': 0.0, 's1_n': 0,
            'm_t1': 0.0, 'm_n': 0, 'ho_t1': 0.0, 'ho_n': 0, 'n': 0, 'rep_n': 0}

    for rec in val_recs:
        gc, gs, gt, meta = _sample_group_batch(sampler, rec, rng, device, training=False, use_replicate=False)
        zc = encoder(gc)
        zs = encoder(gs)
        zh = predictor(zc, zs, meta)
        zt = target_encoder(gt)
        all_zt.append(zt.cpu()); all_zs.append(zs.cpu())

        K = zh.shape[0]
        pw = lorentz_pairwise_distance(zh, zt, curvature=curvature).square()  # [K, K]
        diag = pw.diag()
        off = pw[~torch.eye(K, dtype=torch.bool, device=pw.device)]
        order = torch.argsort(pw, dim=1)
        ar = torch.arange(K, device=pw.device)
        hit1 = (order[:, 0] == ar).float()
        hit2 = ((order[:, 0] == ar) | (order[:, 1] == ar)).float() if K >= 2 else hit1

        sums['dL2'] += float(diag.sum())
        sums['sh_dL2'] += float(off.mean()) * K
        sums['t1'] += float(hit1.sum())
        sums['t2'] += float(hit2.sum())
        sums['n'] += K

        cards = [len(a) for a in rec['action_ids']]
        ho_flags = rec['action_heldout'].tolist()
        for k in range(K):
            if cards[k] == 1:
                sums['s1_t1'] += float(hit1[k]); sums['s1_n'] += 1
            else:
                sums['m_t1'] += float(hit1[k]); sums['m_n'] += 1
            if ho_flags[k]:
                sums['ho_t1'] += float(hit1[k]); sums['ho_n'] += 1

        if rec.get('rep_edge_strength_1') is not None:
            _, _, gt_b, _ = _sample_group_batch(sampler, rec, rng, device, training=False, use_replicate=True)
            zt_b = target_encoder(gt_b)
            pwb = lorentz_pairwise_distance(zt, zt_b, curvature=curvature).square()
            sums['rep_dL2'] += float(pwb.diag().sum())
            sums['rep_sh_dL2'] += float(pwb[~torch.eye(K, dtype=torch.bool, device=pwb.device)].mean()) * K
            sums['rep_n'] += K

    n = max(sums['n'], 1)
    rep_n = max(sums['rep_n'], 1)
    zt_cat = torch.cat(all_zt, dim=0)
    zs_cat = torch.cat(all_zs, dim=0)
    return {
        'jepa_dL2': sums['dL2'] / n,
        'shuffled_dL2': sums['sh_dL2'] / n,
        'shuffle_dL2_gap': (sums['sh_dL2'] - sums['dL2']) / n,
        'retrieval_top1': sums['t1'] / n,
        'retrieval_top2': sums['t2'] / n,
        'single_top1': sums['s1_t1'] / max(sums['s1_n'], 1) if sums['s1_n'] else None,
        'multi_top1': sums['m_t1'] / max(sums['m_n'], 1) if sums['m_n'] else None,
        'heldout_top1': sums['ho_t1'] / max(sums['ho_n'], 1) if sums['ho_n'] else None,
        'rep_target_dL2': sums['rep_dL2'] / rep_n if sums['rep_n'] else None,
        'rep_shuffled_dL2': sums['rep_sh_dL2'] / rep_n if sums['rep_n'] else None,
        'z_target_stats': _tangent_stats(zt_cat, curvature),
        'z_action_stats': _tangent_stats(zs_cat, curvature),
        'eval_actions': sums['n'],
    }


@torch.no_grad()
def _export_ego_coords(encoder, sampler, device, curvature, batch_size=64, full=True):
    encoder.eval()
    bank, geom = {}, {}
    for ell in sampler.active_layers:
        ids = sampler.nodes[ell]
        n_total = len(ids)
        idxs = range(n_total) if full else range(min(256, n_total))
        coords_parts = []
        buf = []
        for li in idxs:
            buf.append(sampler.sample_ego_subgraph(ell, li, device, allowed_only=False))
            if len(buf) >= batch_size:
                coords_parts.append(encoder(collate_subgraphs(buf)).cpu())
                buf = []
        if buf:
            coords_parts.append(encoder(collate_subgraphs(buf)).cpu())
        coords = torch.cat(coords_parts, dim=0)
        sel_ids = ids if full else ids[:len(coords)]
        bank[ell] = {'dict_ids': sel_ids.to(torch.long), 'coords': coords}
        geom[f'B{ell + 1}'] = {'total_atoms': n_total, **_tangent_stats(coords, curvature)}
    return bank, geom


@torch.no_grad()
def _eval_coords_functional_neighbors(bank, gap1_cache_path, curvature):
    if not gap1_cache_path or not Path(gap1_cache_path).exists():
        return None
    ds = torch.load(gap1_cache_path, map_location='cpu', weights_only=False)
    mu_nn = mu_rd = sp_nn = sp_rd = 0.0
    rows = 0
    for rec in ds['val']:
        tgt = specific_connection_target(rec['edge_strength'].float())
        if not tgt['usable']:
            continue
        ell = rec['source_layer']
        if ell not in bank:
            continue
        known = bank[ell]['dict_ids']
        coords = bank[ell]['coords']
        su = rec['source_ids'][tgt['valid_rows']]
        pos = torch.searchsorted(known, su)
        if not torch.equal(known[pos], su):
            continue
        z = coords[pos]
        d = lorentz_pairwise_distance(z, z, curvature=curvature)
        d.fill_diagonal_(torch.inf)
        nn_idx = d.argmin(-1)
        K = tgt['K']
        ak = torch.arange(K)
        mu = tgt['mu']
        fraw = (mu[:, None] - mu[None, :]).square().mean(-1)
        mu_nn += float(fraw[ak, nn_idx].sum())
        mu_rd += float(fraw.sum() / (K - 1))
        Tp, wc = tgt['T_pos'], tgt['p_bar_pos']
        fsp = ((Tp[:, None, :] - Tp[None, :, :]).square() * wc[None, None, :]).sum(-1)
        sp_nn += float(fsp[ak, nn_idx].sum())
        sp_rd += float(fsp.sum() / (K - 1))
        rows += K
    return {
        'n': rows,
        'mu_nn_over_rand': mu_nn / max(mu_rd, 1e-12),
        'Tstar_nn_over_rand': sp_nn / max(sp_rd, 1e-12),
    }


def _save_curves(history, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ep = [h['epoch'] for h in history]
        tr_ep = [h['epoch'] for h in history if 'train_dL2' in h]
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f'Stage 2B Subgraph-to-Subgraph AC Graph-JEPA — {out_path.stem}', fontsize=13)

        ax = axes[0, 0]
        if tr_ep:
            ax.plot(tr_ep, [h['train_dL2'] for h in history if 'train_dL2' in h], marker='o', ms=3, label='train dL^2')
        ax.plot(ep, [h['val']['jepa_dL2'] for h in history], marker='s', ms=3, label='val dL^2')
        ax.plot(ep, [h['val']['shuffled_dL2'] for h in history], linestyle='--', color='tab:red', label='val shuffled dL^2')
        ax.set_title('Subgraph Prediction Distance dL^2')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.axhline(0.125, linestyle=':', color='gray', label='random top-1 (1/8)')
        ax.plot(ep, [h['val']['retrieval_top1'] for h in history], marker='o', ms=3, label='all top-1')
        ax.plot(ep, [h['val']['single_top1'] or float('nan') for h in history], marker='^', ms=3, label='single |S|=1')
        ax.plot(ep, [h['val']['multi_top1'] or float('nan') for h in history], marker='s', ms=3, label='multi |S|>=2')
        ax.plot(ep, [h['val']['heldout_top1'] or float('nan') for h in history], linestyle='-.', label='heldout actions')
        ax.set_title('Within-Context 8-Way Action Retrieval Top-1')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 0]
        ax.plot(ep, [h['val']['shuffle_dL2_gap'] for h in history], marker='o', ms=3, color='tab:green', label='shuffle dL^2 gap')
        ax.axhline(0.0, linestyle=':', color='gray')
        ax.set_title('Shuffled - Matched dL^2 Gap (higher is better)')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 1]
        ax.plot(ep, [h['val']['z_target_stats']['tangent_eff_rank'] for h in history], marker='o', ms=3, label='z_T eff rank')
        ax.plot(ep, [h['val']['z_action_stats']['tangent_eff_rank'] for h in history], marker='s', ms=3, label='z_S eff rank')
        ax.set_title('Tangent Effective Rank (anti-collapse check)')
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[subgraph plot] warning: {exc}', flush=True)


def run_subgraph(
    cfg, *, graph_ckpt, target_nodes=128, eval_target_nodes=256,
    contexts_per_group=4, eval_replicate_contexts=4,
    max_nodes=48, hidden_dim=256, pred_hidden_dim=512,
    epochs=25, lr=3e-4, vicreg_weight=None, sigreg_weight=None, batch_groups=8,
    ema_start=0.980, ema_end=0.995, run_tag='ac_subgraph_v2',
    gap1_cache_path=None, export_full=True,
):
    if vicreg_weight is None:
        vicreg_weight = 0.40 if sigreg_weight is None else float(sigreg_weight)
    else:
        vicreg_weight = float(vicreg_weight)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag):
        raise ValueError('Safe run_tag required')
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    dictionary.requires_grad_(False).eval()
    bundle = load_frozen_base_bundle(cfg, tasks=dictionary.registered_tasks, device=device)
    bundle.base_vision.requires_grad_(False).eval()

    ds = load_or_build_subgraph_ac(
        cfg, dictionary, bundle, device,
        target_nodes=target_nodes, eval_target_nodes=eval_target_nodes,
        contexts_per_group=contexts_per_group, eval_replicate_contexts=eval_replicate_contexts,
    )
    graph_payload = torch.load(graph_ckpt, map_location='cpu', weights_only=False)
    sampler = SubgraphSampler(graph_payload, dictionary, ds['reference'], max_nodes=max_nodes, device=device)

    curvature = float(cfg.stage2.curvature)
    lorentz_dim = int(cfg.stage2.lorentz_dim)
    max_norm = float(cfg.stage2.max_tangent_norm)
    encoder = DirectedGraphJEPAEncoder(
        num_tokens=cfg.num_tokens, hidden_dim=hidden_dim, lorentz_dim=lorentz_dim,
        num_gnn_layers=3, heads=4, curvature=curvature, max_norm=max_norm, role_dim=64,
    ).to(device)
    target_encoder = deepcopy(encoder).requires_grad_(False).eval()
    predictor = ActionConditionedSubgraphPredictor(
        lorentz_dim=lorentz_dim, hidden_dim=pred_hidden_dim, curvature=curvature, max_norm=max_norm,
    ).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(predictor.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    train_recs, val_recs = ds['train'], ds['val']
    rng_py = random.Random(cfg.stage2.seed)
    rng_np = np.random.default_rng(cfg.stage2.seed + 7)
    curve_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}_training_curves.png'

    val0 = _evaluate(encoder, target_encoder, predictor, sampler, val_recs, device, curvature)
    history = [{'epoch': 0, 'val': val0}]
    print(json.dumps(history[0], ensure_ascii=False), flush=True)
    best_score = -1e9
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        encoder.train(); predictor.train(); target_encoder.eval()
        order = list(range(len(train_recs)))
        rng_py.shuffle(order)
        m_ema = ema_start + (ema_end - ema_start) * ((epoch - 1) / max(epochs - 1, 1))
        sum_dl2 = sum_vic = sum_var = sum_cov = sum_cen = 0.0
        n_steps = 0

        for s0 in range(0, len(order), batch_groups):
            grp = order[s0:s0 + batch_groups]
            gcs, gss, gts, metas = [], [], [], []
            group_sizes = []
            for gi in grp:
                rec = train_recs[gi]
                group_sizes.append(len(rec['action_ids']))
                for k in range(len(rec['action_ids'])):
                    gc, gs, gt, meta = sampler.sample_context_action_target(rec, k, rng_np, device, training=True)
                    gcs.append(gc); gss.append(gs); gts.append(gt); metas.append(meta)
            gsz = group_sizes[0] if (group_sizes and len(set(group_sizes)) == 1) else 1
            bc = collate_subgraphs(gcs)
            bs = collate_subgraphs(gss)
            bt = collate_subgraphs(gts)
            bm = torch.stack(metas, dim=0)

            opt.zero_grad(set_to_none=True)
            zc = encoder(bc)
            zs = encoder(bs)
            zt_online = encoder(bt)
            zh = predictor(zc, zs, bm)
            with torch.no_grad():
                zt = target_encoder(bt)
            pred_loss = lorentz_squared_distance(zh, zt, curvature=curvature).mean()
            vic_s = tangent_vicreg_loss(zs, curvature=curvature, group_size=gsz)
            vic_t = tangent_vicreg_loss(zt_online, curvature=curvature, group_size=gsz)
            vic_loss = 0.75 * vic_s['loss'] + 0.25 * vic_t['loss']
            var_loss = 0.75 * vic_s['var_loss'] + 0.25 * vic_t['var_loss']
            cov_loss = 0.75 * vic_s['cov_loss'] + 0.25 * vic_t['cov_loss']
            cen_loss = 0.75 * vic_s['center_loss'] + 0.25 * vic_t['center_loss']
            loss = pred_loss + vicreg_weight * vic_loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite Stage 2B Graph-JEPA loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 2.0, error_if_nonfinite=True)
            opt.step()
            _ema_update(target_encoder, encoder, m_ema)
            sum_dl2 += float(pred_loss.detach())
            sum_vic += float(vic_loss.detach())
            sum_var += float(var_loss.detach())
            sum_cov += float(cov_loss.detach())
            sum_cen += float(cen_loss.detach())
            n_steps += 1

        sched.step()
        val_m = _evaluate(encoder, target_encoder, predictor, sampler, val_recs, device, curvature)
        entry = {
            'epoch': epoch, 'elapsed_sec': round(time.time() - t0, 2),
            'ema_m': round(m_ema, 5),
            'train_dL2': sum_dl2 / max(n_steps, 1),
            'train_vicreg': sum_vic / max(n_steps, 1),
            'train_var_loss': sum_var / max(n_steps, 1),
            'train_cov_loss': sum_cov / max(n_steps, 1),
            'train_center_loss': sum_cen / max(n_steps, 1),
            'val': val_m,
        }
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        _save_curves(history, curve_path)
        score = float(val_m['retrieval_top1']) + 0.1 * float(val_m['shuffle_dL2_gap'])
        if math.isfinite(score) and score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {
                'encoder': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                'target_encoder': {k: v.detach().cpu().clone() for k, v in target_encoder.state_dict().items()},
                'predictor': {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
            }

    encoder.load_state_dict(best_state['encoder'])
    target_encoder.load_state_dict(best_state['target_encoder'])
    predictor.load_state_dict(best_state['predictor'])
    best_val = _evaluate(encoder, target_encoder, predictor, sampler, val_recs, device, curvature)
    bank, geom = _export_ego_coords(target_encoder, sampler, device, curvature, batch_size=64, full=export_full)
    if gap1_cache_path is None:
        cands = sorted(cfg.work_path.glob('stage2_graphjepa_caches/graphjepa_*.pt'))
        if cands:
            gap1_cache_path = str(cands[-1])
    nn_audit = _eval_coords_functional_neighbors(bank, gap1_cache_path, curvature)

    tasks_slug = '_'.join(dictionary.registered_tasks)
    layers_slug = '_'.join(f'B{i + 1}' for i in sampler.active_layers)
    stem = f'stage2_graphjepa_{tasks_slug}_{layers_slug}_{run_tag}'
    ckpt_path = cfg.checkpoints_path / f'{stem}.pt'
    coords_path = cfg.checkpoints_path / f'{stem}_coords.pt'
    report_path = cfg.reports_path / f'{stem}.json'
    atomic_torch_save(ckpt_path, {
        'format': 'native_rw_subgraph_ac_graphjepa_v1',
        'state_dict': best_state,
        'graph_ckpt': str(graph_ckpt),
        'config': {'hidden_dim': hidden_dim, 'pred_hidden_dim': pred_hidden_dim,
                   'lorentz_dim': lorentz_dim, 'max_nodes': max_nodes,
                   'curvature': curvature, 'max_norm': max_norm,
                   'vicreg_weight': vicreg_weight, 'num_tokens': cfg.num_tokens,
                   'readout': 'functional_weight_tangent', 'regularizer': 'tangent_vicreg'},
        'best_epoch': best_epoch,
    })
    atomic_torch_save(coords_path, {
        'format': 'native_rw_graphjepa_coords_v1',
        'bank': bank,
        'curvature': curvature,
        'region_definition': 'Stage 2B EMA Directed Edge-GAT ego-subgraph coordinates in L^64',
        'dictionary_checkpoint': str(ckpt),
        'model_checkpoint': str(ckpt_path),
    })
    report = {
        'architecture': 'stage2b_subgraph_ac_directed_edge_gat_lorentz64_graphjepa',
        'graph_ckpt': str(graph_ckpt),
        'cache_path': ds['cache_path'],
        'checkpoint': str(ckpt_path),
        'coordinates': str(coords_path),
        'training_curves_png': str(curve_path),
        'best_epoch': best_epoch,
        'best_val': best_val,
        'ego_functional_neighbors': nn_audit,
        'geometry': geom,
        'split_isolation': {k: v for k, v in ds['isolation'].items() if k != 'heldout_ids'},
        'epochs': history,
        'ec_status': 'not_run',
    }
    _save_curves(history, curve_path)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'checkpoint': str(ckpt_path),
        'coordinates': str(coords_path),
        'training_curves_png': str(curve_path),
        'best_epoch': best_epoch,
        'best_val': best_val,
        'ego_functional_neighbors': nn_audit,
        'ec_status': 'not_run',
    }
