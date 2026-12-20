"""Train hubness-invariant source-axis conditional KL (L_specific); export real regions."""
from __future__ import annotations
from collections import defaultdict
import json
import math
import random
import re
import time
import torch
from torch.nn import functional as F
from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_jepa.model import lorentz_log_origin, lorentz_origin_radius
from .data import load_or_build, native_arrays
from .model import (GraphJEPA, specific_connection_target,
                    specific_connection_loss, distance)


def encode_nodes(model, dictionary, reference, ell, ids, chunk_size=32):
    pieces = []
    for c in ids.split(chunk_size):
        r, b, w = native_arrays(dictionary, ell, c)
        pieces.append(model.encoder(reference[ell], r, b, w))
    return torch.cat(pieces, dim=0)


@torch.no_grad()
def eval_bank(model, dictionary, reference, records, chunk_size):
    needed = defaultdict(set)
    for r in records:
        needed[r['source_layer']].update(r['source_ids'].tolist())
        needed[r['target_layer']].update(r['target_ids'].tolist())
    bank = {}
    for ell, ids in needed.items():
        ids = torch.tensor(sorted(ids), dtype=torch.long)
        bank[ell] = (ids, encode_nodes(model, dictionary, reference, ell, ids, chunk_size))
    return bank


def predict_record(model, dictionary, reference, record, device, num_layers, chunk_size=32, bank=None):
    ell, obs = record['source_layer'], record['target_layer']

    def get_z(layer, ids):
        if bank is None:
            return encode_nodes(model, dictionary, reference, layer, ids, chunk_size)
        known, z = bank[layer]
        pos = torch.searchsorted(known, ids)
        if not torch.equal(known[pos], ids):
            raise ValueError('Missing evaluation coordinate')
        return z[pos.to(z.device)]

    zu, zv = get_z(ell, record['source_ids']), get_z(obs, record['target_ids'])
    out = model.predictor(zu, zv, record['gamma'], (obs - ell) / max(num_layers - 1, 1))
    return out['scores'], record['edge_strength'].to(device=device, dtype=torch.float32), zu, zv, out['query']


class Metrics:
    def __init__(self):
        self.sum = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, key, value, n=1):
        self.sum[key] += float(value) * n
        self.count[key] += n

    def report(self):
        return {k: self.sum[k] / n for k, n in self.count.items() if n}


def _eval_score_matrix(sc_valid, T_pos, w_col, K):
    """Evaluate [K, N_pos] source-axis logits against T_pos weighted by w_col."""
    log_q = sc_valid.double().log_softmax(dim=0)
    q = log_q.exp()
    kl = float((w_col * (torch.xlogy(T_pos, T_pos) - T_pos * log_q).sum(dim=0)).sum())
    ccos = float((w_col * F.cosine_similarity(T_pos - 1.0 / K, q - 1.0 / K, dim=0, eps=1e-12)).sum())
    true_top1 = T_pos.argmax(dim=0)
    pred_top1 = q.argmax(dim=0)
    top1_acc = float((w_col * (true_top1 == pred_top1).double()).sum())
    cap_mass1 = float((w_col * T_pos.gather(0, pred_top1[None, :]).squeeze(0)).sum())
    ora_mass1 = float((w_col * T_pos.max(dim=0).values).sum())
    return kl, ccos, top1_acc, cap_mass1, ora_mass1


@torch.no_grad()
def add_specific_metrics(m, scores, strength, static_scores):
    tgt = specific_connection_target(strength)
    m.add('nonzero_row_fraction', tgt['valid_rows'].float().mean(), len(tgt['valid_rows']))
    m.add('usable_context', 1.0 if tgt['usable'] else 0.0, 1)
    if not tgt['usable']:
        return
    K = tgt['K']
    valid_rows = tgt['valid_rows']
    valid_cols = tgt['valid_cols']
    T_pos = tgt['T_pos']
    w_col = tgt['p_bar_pos']
    i_source = float(tgt['i_source'])
    s_pos = scores[valid_rows][:, valid_cols]
    st_pos = static_scores[valid_rows][:, valid_cols]

    kl, ccos, top1, cap1, ora1 = _eval_score_matrix(s_pos, T_pos, w_col, K)
    st_kl, st_ccos, st_top1, _, _ = _eval_score_matrix(st_pos, T_pos, w_col, K)

    # Exact derangement expectation over all cyclic shifts s = 1..K-1.
    sh_kl = sh_ccos = sh_top1 = sh_cap1 = 0.0
    st_sh_kl = st_sh_top1 = 0.0
    for s in range(1, K):
        idx = [(i + s) % K for i in range(K)]
        a = _eval_score_matrix(s_pos[idx], T_pos, w_col, K)
        b = _eval_score_matrix(st_pos[idx], T_pos, w_col, K)
        sh_kl += a[0] / (K - 1)
        sh_ccos += a[1] / (K - 1)
        sh_top1 += a[2] / (K - 1)
        sh_cap1 += a[3] / (K - 1)
        st_sh_kl += b[0] / (K - 1)
        st_sh_top1 += b[2] / (K - 1)

    m.add('specific_kl', kl, K)
    m.add('i_source', i_source, K)
    m.add('shuffled_specific_kl', sh_kl, K)
    m.add('specific_direction_cosine', ccos, K)
    m.add('shuffled_specific_direction_cosine', sh_ccos, K)
    m.add('source_top1_acc', top1, K)
    m.add('shuffled_source_top1_acc', sh_top1, K)
    m.add('random_source_top1_acc', 1.0 / K, K)
    m.add('captured_source_mass@1', cap1, K)
    m.add('shuffled_captured_source_mass@1', sh_cap1, K)
    m.add('oracle_source_mass@1', ora1, K)
    m.add('static_specific_kl', st_kl, K)
    m.add('static_shuffled_specific_kl', st_sh_kl, K)
    m.add('static_source_top1_acc', st_top1, K)
    m.add('static_shuffled_source_top1_acc', st_sh_top1, K)
    m.add('static_specific_direction_cosine', st_ccos, K)
    m.add('active_receiver_cols', int(valid_cols.sum().item()), K)
    m.add('receiver_pool_size', strength.shape[1], K)
    m.add('source_pool_size', K, K)


def _finalize_group_metrics(rep):
    i_src = rep.get('i_source', 0.0)
    if i_src > 1e-12:
        if 'specific_kl' in rep:
            rep['R_specific'] = 1.0 - rep['specific_kl'] / i_src
        if 'shuffled_specific_kl' in rep:
            rep['shuffled_R_specific'] = 1.0 - rep['shuffled_specific_kl'] / i_src
        if 'specific_kl' in rep and 'shuffled_specific_kl' in rep:
            rep['shuffle_kl_gap'] = rep['shuffled_specific_kl'] - rep['specific_kl']
            rep['shuffle_R_specific_drop'] = rep['R_specific'] - rep['shuffled_R_specific']
        if 'source_top1_acc' in rep and 'shuffled_source_top1_acc' in rep:
            rep['shuffle_top1_acc_drop'] = rep['source_top1_acc'] - rep['shuffled_source_top1_acc']
        if 'static_specific_kl' in rep:
            rep['static_R_specific'] = 1.0 - rep['static_specific_kl'] / i_src
        if 'static_shuffled_specific_kl' in rep:
            rep['static_shuffled_R_specific'] = 1.0 - rep['static_shuffled_specific_kl'] / i_src
        if 'static_specific_kl' in rep and 'static_shuffled_specific_kl' in rep:
            rep['static_shuffle_kl_gap'] = rep['static_shuffled_specific_kl'] - rep['static_specific_kl']


@torch.no_grad()
def evaluate(model, dictionary, reference, records, device, num_layers, chunk_size, bank=None):
    model.eval()
    if bank is None:
        bank = eval_bank(model, dictionary, reference, records, chunk_size)
    groups = defaultdict(Metrics)
    nn_raw_sum = rand_raw_sum = 0.0
    nn_spec_sum = rand_spec_sum = 0.0
    nn_q_sum = rand_q_sum = 0.0
    nearest_rows = 0
    total_sources = nonzero_sources = 0
    for rec in records:
        scores, e, zu, zv, qu = predict_record(model, dictionary, reference, rec, device, num_layers, chunk_size, bank)
        static = -distance(zu, zv, model.encoder.curvature) / model.predictor.temperature
        tgt = specific_connection_target(e)
        valid = tgt['valid_rows']
        total_sources += len(valid)
        nonzero_sources += int(valid.sum().item())
        a, b = rec['source_layer'], rec['target_layer']
        for g in ('all', f'source_B{a + 1}', f'target_B{b + 1}', f'gap_{b - a}'):
            add_specific_metrics(groups[g], scores, e, static)
        h = rec['source_heldout'].to(device)
        if int(h.sum().item()) >= 2:
            add_specific_metrics(groups['heldout_source'], scores[h], e[h], static[h])
        # Held-out source attribution inside the full 8-source competition.
        if tgt['usable'] and bool(h[valid].any()):
            K = tgt['K']
            h_v = h[valid]
            p_pos = tgt['p'][:, tgt['valid_cols']]              # [K, N_pos]
            T_pos = tgt['T_pos']                                # [K, N_pos]
            s_pos = scores[valid][:, tgt['valid_cols']].double()
            st_pos = static[valid][:, tgt['valid_cols']].double()
            log_T = torch.where(T_pos > 0, T_pos.log(), torch.zeros_like(T_pos))
            log_KT = torch.where(T_pos > 0, (K * T_pos).log(), torch.zeros_like(T_pos))
            i_src_row = (p_pos * log_KT).sum(dim=-1)            # [K]
            log_q = s_pos.log_softmax(dim=0)
            log_qs = st_pos.log_softmax(dim=0)
            ell_row = (p_pos * (log_T - log_q)).sum(dim=-1)     # [K]
            ell_st_row = (p_pos * (log_T - log_qs)).sum(dim=-1)
            sh_row = torch.zeros_like(ell_row)
            for s in range(1, K):
                idx = [(i + s) % K for i in range(K)]
                sh_row += (p_pos * (log_T - s_pos[idx].log_softmax(dim=0))).sum(dim=-1) / (K - 1)
            nh = int(h_v.sum().item())
            groups['heldout_in_full_pool'].add('specific_kl', ell_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('i_source', i_src_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('shuffled_specific_kl', sh_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('static_specific_kl', ell_st_row[h_v].mean(), nh)
        # Functional neighbor quality over same-source-layer, same-context sources.
        if tgt['usable']:
            K = tgt['K']
            p = tgt['p'].to(device=device, dtype=torch.float32)
            z = zu[valid]
            q = qu[valid]
            d_z = distance(z, z, model.encoder.curvature)
            d_z.fill_diagonal_(torch.inf)
            nn_z = d_z.argmin(-1)
            d_q = distance(q, q, model.encoder.curvature)
            d_q.fill_diagonal_(torch.inf)
            nn_q = d_q.argmin(-1)
            fun_raw = (p[:, None] - p[None, :]).square().mean(-1)
            arange_k = torch.arange(K, device=device)
            nn_raw_sum += float(fun_raw[arange_k, nn_z].sum())
            rand_raw_sum += float(fun_raw.sum() / (K - 1))
            nn_q_sum += float(fun_raw[arange_k, nn_q].sum())
            rand_q_sum += float(fun_raw.sum() / (K - 1))
            T_pos = tgt['T_pos']
            w_col = tgt['p_bar_pos']
            diff_T_sq = (T_pos[:, None, :] - T_pos[None, :, :]).square()
            fun_spec = (diff_T_sq * w_col[None, None, :]).sum(-1).to(device=device)
            nn_spec_sum += float(fun_spec[arange_k, nn_z].sum())
            rand_spec_sum += float(fun_spec.sum() / (K - 1))
            nearest_rows += K
    report = {g: m.report() for g, m in groups.items()}
    for m in report.values():
        _finalize_group_metrics(m)
    report['connection_profile_neighbors'] = {
        'n': nearest_rows,
        'nearest_over_random': nn_raw_sum / rand_raw_sum if rand_raw_sum > 0 else None,
        'specific_lift_nearest_over_random': nn_spec_sum / rand_spec_sum if rand_spec_sum > 0 else None,
        'query_nearest_over_random': nn_q_sum / rand_q_sum if rand_q_sum > 0 else None,
        'scope': 'same-source-layer, same-context, same sampled receiver pool',
    }
    report['coverage'] = {
        'total_sources': total_sources,
        'nonzero_sources': nonzero_sources,
        'zero_mass_sources': total_sources - nonzero_sources,
    }
    return report


@torch.no_grad()
def geometry_summary(z, curvature):
    z = z[:min(512, len(z))].double()
    radius = lorentz_origin_radius(z, c=curvature)
    tan = lorentz_log_origin(z, c=curvature)
    eig = torch.linalg.svdvals(tan - tan.mean(0)).square()
    ds = distance(z, z, curvature)
    pair = ds[torch.triu(torch.ones_like(ds, dtype=torch.bool), diagonal=1)]
    return {
        'audited_atoms': len(z),
        'radius_mean': float(radius.mean()),
        'radius_max': float(radius.max()),
        'radius_std': float(radius.std(unbiased=False)),
        'pair_distance_mean': float(pair.mean()) if pair.numel() else None,
        'tangent_participation_rank': float(eig.sum().square() / eig.square().sum().clamp_min(1e-20)),
    }


@torch.no_grad()
def coordinate_bank(model, dictionary, reference, active, chunk_size, full=True):
    model.eval()
    bank, geometry = {}, {}
    for ell in active:
        layer = dictionary.layers[ell]
        all_ids = layer.mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].cpu()
        if len(all_ids) == 0:
            continue
        ids = all_ids if full else all_ids[:512]
        z = encode_nodes(model, dictionary, reference, ell, ids, chunk_size).cpu()
        bank[ell] = {'dict_ids': ids, 'coords': z}
        geometry[f'B{ell + 1}'] = {'total_atoms': len(all_ids), **geometry_summary(z, model.encoder.curvature)}
    return bank, geometry


def _save_graphjepa_curves(history, out_path):
    """Pure observability plotting; never raises to disrupt training."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ep = [h['epoch'] for h in history]
        tr_ep = [h['epoch'] for h in history if h.get('train_specific_kl') is not None]
        tr_kl = [h['train_specific_kl'] for h in history if h.get('train_specific_kl') is not None]

        def _g(root_key, path):
            vals = []
            for h in history:
                cur = h.get(root_key)
                for k in path:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                vals.append(float('nan') if cur is None else float(cur))
            return vals

        va_kl = _g('validation', ['all', 'specific_kl'])
        sh_kl = _g('validation', ['all', 'shuffled_specific_kl'])
        isrc = _g('validation', ['all', 'i_source'])
        r_spec = _g('validation', ['all', 'R_specific'])
        st_r_spec = _g('validation', ['all', 'static_R_specific'])
        h_r_spec = _g('validation', ['heldout_in_full_pool', 'R_specific'])
        g2_r_spec = _g('extra_validation', ['gap_2', 'all', 'R_specific'])
        top1 = _g('validation', ['all', 'source_top1_acc'])
        sh_top1 = _g('validation', ['all', 'shuffled_source_top1_acc'])
        dcos = _g('validation', ['all', 'specific_direction_cosine'])
        nn_raw = _g('validation', ['connection_profile_neighbors', 'nearest_over_random'])
        nn_spec = _g('validation', ['connection_profile_neighbors', 'specific_lift_nearest_over_random'])
        g2_nn_raw = _g('extra_validation', ['gap_2', 'connection_profile_neighbors', 'nearest_over_random'])

        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f'Stage 2 Source-Axis Specific Graph-JEPA — {out_path.stem}', fontsize=13)

        ax = axes[0, 0]
        if tr_kl:
            ax.plot(tr_ep, tr_kl, marker='o', ms=3.5, label='train_specific_kl')
        ax.plot(ep, va_kl, marker='s', ms=3.5, label='val_gap1 specific_kl')
        ax.plot(ep, sh_kl, linestyle='--', color='tab:red', alpha=0.8, label='val_gap1 shuffled_kl')
        if isrc and not math.isnan(isrc[0]):
            ax.axhline(isrc[0], linestyle=':', color='gray', label=f'I_source ({isrc[0]:.4f})')
        ax.set_title('Weighted Source-Axis KL (lower is better)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('L_specific (nats)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.axhline(0.0, linestyle=':', color='gray', linewidth=1.0, label='source-blind (0.0)')
        ax.plot(ep, r_spec, marker='o', ms=3.5, label='val_gap1 R_specific')
        ax.plot(ep, st_r_spec, marker='^', ms=3.0, linestyle='--', label='val_gap1 static R_specific')
        ax.plot(ep, h_r_spec, marker='x', ms=4.0, linestyle='-.', label='val_gap1 heldout_in_full R_spec')
        if any(not math.isnan(v) for v in g2_r_spec):
            ax.plot(ep, g2_r_spec, marker='s', ms=3.0, label='val_gap2 R_specific (zero-shot)')
        ax.set_title('R_specific = 1 - L_specific / I_source')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('R_specific')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        ax.axhline(0.125, linestyle=':', color='gray', linewidth=1.0, label='random top1 (1/8)')
        ax.plot(ep, top1, marker='o', ms=3.5, color='tab:blue', label='source_top1_acc')
        ax.plot(ep, sh_top1, linestyle='--', color='tab:red', alpha=0.8, label='shuffled_top1_acc')
        ax.set_title('Source Attribution Top-1 Acc & Direction Cosine')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Top-1 Acc', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(ep, dcos, marker='s', ms=3.0, color='tab:green', label='specific_dir_cos')
        ax2.set_ylabel('Direction Cosine', color='tab:green')
        ax2.tick_params(axis='y', labelcolor='tab:green')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='best', fontsize=8)

        ax = axes[1, 1]
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.0, label='random (1.0)')
        ax.plot(ep, nn_raw, marker='o', ms=3.5, label='gap1 raw p_u nn/rand')
        ax.plot(ep, nn_spec, marker='s', ms=3.5, label='gap1 specific T_uv nn/rand')
        if any(not math.isnan(v) for v in g2_nn_raw):
            ax.plot(ep, g2_nn_raw, marker='^', ms=3.0, linestyle='--', label='gap2 raw p_u nn/rand')
        ax.set_title('Functional Neighbor Quality (lower is better)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Nearest / Random Profile MSE')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[graphjepa plot] warning: {exc}', flush=True)


def run(cfg, *, target_nodes=128, eval_target_nodes=256, temperature=1., batch_contexts=4,
        encode_chunk=32, run_tag='v1', train_gaps=(1,), extra_eval_gaps=(2,)):
    if min(cfg.stage2.epochs, batch_contexts, encode_chunk) < 1 or not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag):
        raise ValueError('Positive budgets and a safe run tag required')
    configure_precision(disable_tf32=cfg.stage0.disable_tf32, seed=cfg.stage2.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt, map_location=device)
    if tuple(dictionary.registered_tasks) != tuple(cfg.stage1.task_order):
        raise ValueError('Stage 1 dictionary does not match --task-order')
    dictionary.requires_grad_(False).eval()
    bundle = load_frozen_base_bundle(cfg, tasks=dictionary.registered_tasks, device=device)
    bundle.base_vision.requires_grad_(False).eval()
    ds = load_or_build(cfg, dictionary, bundle, device, target_nodes, eval_target_nodes,
                       train_gaps=train_gaps, extra_eval_gaps=extra_eval_gaps)
    train, val = ds['train'], ds['val']
    extra_val = ds.get('extra_val', {})
    reference = {ell: h.to(device=device, dtype=torch.float32) for ell, h in ds['reference'].items()}
    model_config = dict(
        d_model=cfg.d_model, num_tokens=cfg.num_tokens, hidden_dim=cfg.stage2.hidden_dim,
        lorentz_dim=cfg.stage2.lorentz_dim, heads=cfg.stage2.encoder_heads,
        curvature=cfg.stage2.curvature, max_norm=cfg.stage2.max_tangent_norm,
        temperature=temperature,
    )
    model = GraphJEPA(**model_config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.stage2.lr, weight_decay=cfg.stage2.weight_decay)
    rng = random.Random(cfg.stage2.seed)

    all_eval_records = list(val)
    for recs in extra_val.values():
        all_eval_records.extend(recs)

    def _eval_all():
        model.eval()
        eb = eval_bank(model, dictionary, reference, all_eval_records, encode_chunk)
        primary = evaluate(model, dictionary, reference, val, device, cfg.num_layers, encode_chunk, bank=eb)
        extras = {
            name: evaluate(model, dictionary, reference, recs, device, cfg.num_layers, encode_chunk, bank=eb)
            for name, recs in extra_val.items()
        }
        return primary, extras

    initial, initial_extra = _eval_all()
    _, initial_geometry = coordinate_bank(model, dictionary, reference, ds['active_layers'], encode_chunk, full=False)
    if 'specific_kl' not in initial.get('all', {}):
        raise RuntimeError('No usable source-axis contexts in primary validation')
    history = [{'epoch': 0, 'validation': initial, 'extra_validation': initial_extra, 'geometry': initial_geometry}]
    print(json.dumps(history[0], ensure_ascii=False), flush=True)
    best_loss = float('inf')
    best = None
    best_epoch = None
    usable = [i for i, r in enumerate(train) if specific_connection_target(r['edge_strength'])['usable']]
    if not usable:
        raise RuntimeError('No usable source-axis contexts in training')
    curve_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}_training_curves.png'
    for epoch in range(1, cfg.stage2.epochs + 1):
        t0 = time.time()
        model.train()
        order = usable.copy()
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), batch_contexts):
            group = order[start:start + batch_contexts]
            opt.zero_grad(set_to_none=True)
            for i in group:
                scores, e, _, _, _ = predict_record(model, dictionary, reference, train[i], device, cfg.num_layers, encode_chunk)
                loss = specific_connection_loss(scores, e)
                if loss is None or not bool(torch.isfinite(loss)):
                    raise RuntimeError('Invalid source-axis specific KL loss')
                total += float(loss.detach())
                (loss / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        result, extra_result = _eval_all()
        entry = {
            'epoch': epoch,
            'elapsed_sec': round(time.time() - t0, 2),
            'train_specific_kl': total / len(usable),
            'validation': result,
            'extra_validation': extra_result,
        }
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        _save_graphjepa_curves(history, curve_path)
        score = result['all']['specific_kl']
        if math.isfinite(score) and score < best_loss:
            best_loss, best_epoch = score, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best is None:
        raise RuntimeError('No finite graph checkpoint')
    model.load_state_dict(best)
    final, final_extra = _eval_all()
    bank, geometry = coordinate_bank(model, dictionary, reference, ds['active_layers'], encode_chunk)
    tasks = '_'.join(dictionary.registered_tasks)
    layers = '_'.join(f'B{i + 1}' for i in ds['active_layers'])
    stem = f'stage2_graphjepa_{tasks}_{layers}_{run_tag}'
    path = cfg.checkpoints_path / f'{stem}.pt'
    coords = cfg.checkpoints_path / f'{stem}_coords.pt'
    report_path = cfg.reports_path / f'{stem}.json'
    atomic_torch_save(path, {
        'format': 'native_rw_graphjepa_specific_v2',
        'state_dict': best,
        'model_config': model_config,
        'dictionary_checkpoint': str(ckpt),
        'dataset_meta': ds['meta'],
        'best_epoch': best_epoch,
    })
    atomic_torch_save(coords, {
        'format': 'native_rw_graphjepa_coords_v1',
        'bank': bank,
        'curvature': model.encoder.curvature,
        'region_definition': 'exact Lorentz distance over actual (layer,dict_id) pairs; no predefined groups',
        'dictionary_checkpoint': str(ckpt),
        'model_checkpoint': str(path),
    })
    report = {
        'architecture': 'native_rw_source_axis_specific_graphjepa',
        'predictor_variant': 'pure_hyperbolic_source_axis_kl_no_receiver_prior',
        'objective': 'sum_v p_bar_v * KL(T_{.,v} || softmax_u(-d_L(q_u, k_v) / tau))',
        'checkpoint': str(path),
        'coordinates': str(coords),
        'cache': ds['cache_path'],
        'train_gaps': list(train_gaps),
        'extra_eval_gaps': list(extra_eval_gaps),
        'train_contexts': len(train),
        'usable_train_contexts': len(usable),
        'val_contexts': len(val),
        'extra_val_contexts': {k: len(v) for k, v in extra_val.items()},
        'split_isolation': ds['isolation'],
        'target_nodes': target_nodes,
        'eval_target_nodes': eval_target_nodes,
        'best_epoch': best_epoch,
        'best_validation': final,
        'best_extra_validation': final_extra,
        'geometry': geometry,
        'epochs': history,
        'training_curves_png': str(curve_path),
        'ec_status': 'not_run',
        'legacy_audit_compatible': False,
    }
    _save_graphjepa_curves(history, curve_path)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'checkpoint': str(path),
        'coordinates': str(coords),
        'training_curves_png': str(curve_path),
        'best_epoch': best_epoch,
        'best_validation': final,
        'best_extra_validation': final_extra,
        'ec_status': 'not_run',
    }
