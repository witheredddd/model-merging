"""Train cross-context stable source-axis conditional KL (L_stable); export real regions."""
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
from .data import encoder_layers, load_or_build, native_arrays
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


def _eval_doubly_norm_phys_scores(A_raw):
    """Parameter-free physical alignment -> log doubly-normalized source probabilities."""
    A = A_raw.double().clamp_min(1e-12)
    p_tilde = A / A.sum(dim=1, keepdim=True)
    T_hat = p_tilde / p_tilde.sum(dim=0, keepdim=True)
    return T_hat.clamp_min(1e-30).log()


@torch.no_grad()
def evaluate_physical_rw_reference(dictionary, ln2_weights, records):
    """Zero-training native RW read-write alignment reference (not an upper bound)."""
    out = {}
    for variant in ('rw_cos_sq', 'rw_ln2_cos_sq'):
        m_a = Metrics()
        m_m8 = Metrics()
        for rec in records:
            ell, obs = rec['source_layer'], rec['target_layer']
            _, _, w_u = native_arrays(dictionary, ell, rec['source_ids'])
            r_v, _, _ = native_arrays(dictionary, obs, rec['target_ids'])
            w_u = w_u.detach().cpu().double()
            r_v = r_v.detach().cpu().double()
            if variant == 'rw_ln2_cos_sq':
                gamma_ln = ln2_weights[obs].double()
                w_eff = (w_u - w_u.mean(dim=-1, keepdim=True)) * gamma_ln[None, :]
            else:
                w_eff = w_u
            w_n = F.normalize(w_eff, dim=-1, eps=1e-12)
            r_n = F.normalize(r_v, dim=-1, eps=1e-12)
            A = (w_n @ r_n.T).square() + 1e-12
            log_T = _eval_doubly_norm_phys_scores(A)

            e_a = rec['edge_strength'].float()
            tgt = specific_connection_target(e_a)
            if tgt['usable']:
                K = tgt['K']
                sc = log_T[tgt['valid_rows'].cpu()][:, tgt['valid_cols'].cpu()]
                kl, ccos, top1, cap1, _ = _eval_score_matrix(sc, tgt['T_pos'].cpu(), tgt['p_bar_pos'].cpu(), K)
                m_a.add('stable_kl', kl, K)
                m_a.add('i_stable', float(tgt['i_stable']), K)
                m_a.add('stable_direction_cosine', ccos, K)
                m_a.add('source_top1_acc', top1, K)
                m_a.add('captured_source_mass@1', cap1, K)
            if 'replicate_edge_strength' in rec:
                e_m8 = torch.cat([e_a, rec['replicate_edge_strength'].float()], dim=0)
                t8 = specific_connection_target(e_m8)
                if t8['usable']:
                    K8 = t8['K']
                    sc8 = log_T[t8['valid_rows'].cpu()][:, t8['valid_cols'].cpu()]
                    kl8, ccos8, top1_8, cap1_8, _ = _eval_score_matrix(sc8, t8['T_pos'].cpu(), t8['p_bar_pos'].cpu(), K8)
                    m_m8.add('stable_kl', kl8, K8)
                    m_m8.add('i_stable', float(t8['i_stable']), K8)
                    m_m8.add('stable_direction_cosine', ccos8, K8)
                    m_m8.add('source_top1_acc', top1_8, K8)
                    m_m8.add('captured_source_mass@1', cap1_8, K8)
        ra = m_a.report()
        if ra.get('i_stable', 0.0) > 1e-12:
            ra['R_stable'] = 1.0 - ra['stable_kl'] / ra['i_stable']
        r8 = m_m8.report()
        if r8.get('i_stable', 0.0) > 1e-12:
            r8['R_stable'] = 1.0 - r8['stable_kl'] / r8['i_stable']
        out[variant] = {'set_a_m4': ra, 'pooled_m8': r8}
    return out


@torch.no_grad()
def add_stable_metrics(m, scores, strength, static_scores, prefix=''):
    tgt = specific_connection_target(strength)
    if not prefix:
        m.add('usable_group', 1.0 if tgt['usable'] else 0.0, 1)
    if not tgt['usable']:
        return
    K = tgt['K']
    valid_rows = tgt['valid_rows']
    valid_cols = tgt['valid_cols']
    T_pos = tgt['T_pos']
    w_col = tgt['p_bar_pos']
    i_stable = float(tgt['i_stable'])
    i_source = float(tgt['i_source'])
    i_dynamic = float(tgt['i_dynamic'])
    s_pos = scores[valid_rows][:, valid_cols]
    st_pos = static_scores[valid_rows][:, valid_cols]

    kl, ccos, top1, cap1, ora1 = _eval_score_matrix(s_pos, T_pos, w_col, K)
    st_kl, st_ccos, st_top1, _, _ = _eval_score_matrix(st_pos, T_pos, w_col, K)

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

    m.add(f'{prefix}stable_kl', kl, K)
    m.add(f'{prefix}i_stable', i_stable, K)
    m.add(f'{prefix}i_source', i_source, K)
    m.add(f'{prefix}i_dynamic', i_dynamic, K)
    m.add(f'{prefix}shuffled_stable_kl', sh_kl, K)
    m.add(f'{prefix}stable_direction_cosine', ccos, K)
    m.add(f'{prefix}shuffled_stable_direction_cosine', sh_ccos, K)
    m.add(f'{prefix}source_top1_acc', top1, K)
    m.add(f'{prefix}shuffled_source_top1_acc', sh_top1, K)
    m.add(f'{prefix}random_source_top1_acc', 1.0 / K, K)
    m.add(f'{prefix}captured_source_mass@1', cap1, K)
    m.add(f'{prefix}shuffled_captured_source_mass@1', sh_cap1, K)
    m.add(f'{prefix}oracle_source_mass@1', ora1, K)
    m.add(f'{prefix}static_stable_kl', st_kl, K)
    m.add(f'{prefix}static_shuffled_stable_kl', st_sh_kl, K)
    m.add(f'{prefix}static_source_top1_acc', st_top1, K)
    m.add(f'{prefix}static_shuffled_source_top1_acc', st_sh_top1, K)
    m.add(f'{prefix}static_stable_direction_cosine', st_ccos, K)
    if not prefix:
        m.add('active_receiver_cols', int(valid_cols.sum().item()), K)
        m.add('receiver_pool_size', strength.shape[-1], K)
        m.add('source_pool_size', K, K)
        m.add('contexts_M', tgt['M'], K)


def _finalize_group_metrics(rep, prefix=''):
    i_stb = rep.get(f'{prefix}i_stable', 0.0)
    i_src = rep.get(f'{prefix}i_source', 0.0)
    if i_src > 1e-12:
        rep[f'{prefix}stable_info_fraction'] = i_stb / i_src
    if i_stb > 1e-12:
        if f'{prefix}stable_kl' in rep:
            rep[f'{prefix}R_stable'] = 1.0 - rep[f'{prefix}stable_kl'] / i_stb
        if f'{prefix}shuffled_stable_kl' in rep:
            rep[f'{prefix}shuffled_R_stable'] = 1.0 - rep[f'{prefix}shuffled_stable_kl'] / i_stb
        if f'{prefix}stable_kl' in rep and f'{prefix}shuffled_stable_kl' in rep:
            rep[f'{prefix}shuffle_kl_gap'] = rep[f'{prefix}shuffled_stable_kl'] - rep[f'{prefix}stable_kl']
            rep[f'{prefix}shuffle_R_stable_drop'] = rep[f'{prefix}R_stable'] - rep[f'{prefix}shuffled_R_stable']
        if f'{prefix}source_top1_acc' in rep and f'{prefix}shuffled_source_top1_acc' in rep:
            rep[f'{prefix}shuffle_top1_acc_drop'] = rep[f'{prefix}source_top1_acc'] - rep[f'{prefix}shuffled_source_top1_acc']
        if f'{prefix}static_stable_kl' in rep:
            rep[f'{prefix}static_R_stable'] = 1.0 - rep[f'{prefix}static_stable_kl'] / i_stb
        if f'{prefix}static_shuffled_stable_kl' in rep:
            rep[f'{prefix}static_shuffled_R_stable'] = 1.0 - rep[f'{prefix}static_shuffled_stable_kl'] / i_stb
        if f'{prefix}static_stable_kl' in rep and f'{prefix}static_shuffled_stable_kl' in rep:
            rep[f'{prefix}static_shuffle_kl_gap'] = rep[f'{prefix}static_shuffled_stable_kl'] - rep[f'{prefix}static_stable_kl']


@torch.no_grad()
def evaluate(model, dictionary, reference, records, device, num_layers, chunk_size, bank=None):
    model.eval()
    if bank is None:
        bank = eval_bank(model, dictionary, reference, records, chunk_size)
    groups = defaultdict(Metrics)
    stab = Metrics()
    nn_raw_sum = rand_raw_sum = 0.0
    nn_spec_sum = rand_spec_sum = 0.0
    nn_q_sum = rand_q_sum = 0.0
    nearest_rows = 0
    total_groups = usable_groups = 0
    for rec in records:
        total_groups += 1
        scores, e, zu, zv, qu = predict_record(model, dictionary, reference, rec, device, num_layers, chunk_size, bank)
        static = -distance(zu, zv, model.encoder.curvature) / model.predictor.temperature
        tgt = specific_connection_target(e)
        if tgt['usable']:
            usable_groups += 1
        a, b = rec['source_layer'], rec['target_layer']
        for g in ('all', f'source_B{a + 1}', f'target_B{b + 1}', f'gap_{b - a}'):
            add_stable_metrics(groups[g], scores, e, static)
        h = rec['source_heldout'].to(device)
        if int(h.sum().item()) >= 2:
            add_stable_metrics(groups['heldout_source'], scores[h], e[:, h, :], static[h])
        if tgt['usable'] and bool(h[tgt['valid_rows']].any()):
            valid = tgt['valid_rows']
            K = tgt['K']
            h_v = h[valid]
            mu_pos = tgt['mu'][:, tgt['valid_cols']]
            T_pos = tgt['T_pos']
            s_pos = scores[valid][:, tgt['valid_cols']].double()
            st_pos = static[valid][:, tgt['valid_cols']].double()
            log_T = torch.where(T_pos > 0, T_pos.log(), torch.zeros_like(T_pos))
            log_KT = torch.where(T_pos > 0, (K * T_pos).log(), torch.zeros_like(T_pos))
            i_stb_row = (mu_pos * log_KT).sum(dim=-1)
            ell_row = (mu_pos * (log_T - s_pos.log_softmax(dim=0))).sum(dim=-1)
            ell_st_row = (mu_pos * (log_T - st_pos.log_softmax(dim=0))).sum(dim=-1)
            sh_row = torch.zeros_like(ell_row)
            for s in range(1, K):
                idx = [(i + s) % K for i in range(K)]
                sh_row += (mu_pos * (log_T - s_pos[idx].log_softmax(dim=0))).sum(dim=-1) / (K - 1)
            nh = int(h_v.sum().item())
            groups['heldout_in_full_pool'].add('stable_kl', ell_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('i_stable', i_stb_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('shuffled_stable_kl', sh_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('static_stable_kl', ell_st_row[h_v].mean(), nh)
        if 'replicate_edge_strength' in rec and tgt['usable']:
            e_rep = rec['replicate_edge_strength'].to(device=device, dtype=torch.float32)
            tgt_b = specific_connection_target(e_rep)
            e_m8 = torch.cat([e, e_rep], dim=0)
            tgt_8 = specific_connection_target(e_m8)
            if tgt_b['usable']:
                add_stable_metrics(groups['rep_set_b_m4'], scores, e_rep, static)
                r_ab = tgt['valid_rows'] & tgt_b['valid_rows']
                c_ab = tgt['valid_cols'] & tgt_b['valid_cols']
                K_ab = int(r_ab.sum().item())
                if K_ab >= 2 and bool(c_ab.any()):
                    ma = tgt['mu'][:, c_ab]
                    mb = tgt_b['mu'][:, c_ab]
                    ia = torch.nonzero(tgt['valid_rows'], as_tuple=True)[0]
                    ib = torch.nonzero(tgt_b['valid_rows'], as_tuple=True)[0]
                    keep_a = torch.isin(ia, torch.nonzero(r_ab, as_tuple=True)[0])
                    keep_b = torch.isin(ib, torch.nonzero(r_ab, as_tuple=True)[0])
                    ma, mb = ma[keep_a], mb[keep_b]
                    pba, pbb = ma.mean(dim=0), mb.mean(dim=0)
                    col_ok = (pba > 0) & (pbb > 0)
                    if bool(col_ok.any()):
                        ma, mb = ma[:, col_ok], mb[:, col_ok]
                        pba, pbb = pba[col_ok], pbb[col_ok]
                        Ta = ma / (K_ab * pba[None, :])
                        Tb = mb / (K_ab * pbb[None, :])
                        wb = pbb / pbb.sum()
                        rep_dcos = float((wb * F.cosine_similarity(Tb - 1.0 / K_ab, Ta - 1.0 / K_ab, dim=0, eps=1e-12)).sum())
                        rep_top1 = float((wb * (Tb.argmax(dim=0) == Ta.argmax(dim=0)).double()).sum())
                        res_a = ma - pba[None, :]
                        res_b = mb - pbb[None, :]
                        rep_mu_rcos = float(F.cosine_similarity(res_a, res_b, dim=-1, eps=1e-12).mean())
                        stab.add('teacher_rep_direction_cosine', rep_dcos, K_ab)
                        stab.add('teacher_rep_top1_agreement', rep_top1, K_ab)
                        stab.add('teacher_rep_mu_residual_cosine', rep_mu_rcos, K_ab)
            if tgt_8['usable']:
                add_stable_metrics(groups['pooled_m8'], scores, e_m8, static)
                stab.add('i_source_m8', float(tgt_8['i_source']), tgt_8['K'])
                stab.add('i_stable_m8', float(tgt_8['i_stable']), tgt_8['K'])
                stab.add('i_dynamic_m8', float(tgt_8['i_dynamic']), tgt_8['K'])
                if bool(h[tgt_8['valid_rows']].any()):
                    v8 = tgt_8['valid_rows']
                    K8 = tgt_8['K']
                    hv8 = h[v8]
                    mu8 = tgt_8['mu'][:, tgt_8['valid_cols']]
                    T8 = tgt_8['T_pos']
                    s8 = scores[v8][:, tgt_8['valid_cols']].double()
                    lT8 = torch.where(T8 > 0, T8.log(), torch.zeros_like(T8))
                    lKT8 = torch.where(T8 > 0, (K8 * T8).log(), torch.zeros_like(T8))
                    nh8 = int(hv8.sum().item())
                    groups['heldout_in_full_m8'].add('stable_kl', (mu8 * (lT8 - s8.log_softmax(dim=0))).sum(-1)[hv8].mean(), nh8)
                    groups['heldout_in_full_m8'].add('i_stable', (mu8 * lKT8).sum(-1)[hv8].mean(), nh8)
        if tgt['usable']:
            valid = tgt['valid_rows']
            K = tgt['K']
            mu = tgt['mu'].to(device=device, dtype=torch.float32)
            z = zu[valid]
            q = qu[valid]
            d_z = distance(z, z, model.encoder.curvature)
            d_z.fill_diagonal_(torch.inf)
            nn_z = d_z.argmin(-1)
            d_q = distance(q, q, model.encoder.curvature)
            d_q.fill_diagonal_(torch.inf)
            nn_q = d_q.argmin(-1)
            fun_raw = (mu[:, None] - mu[None, :]).square().mean(-1)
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
    stab_rep = stab.report()
    if stab_rep.get('i_source_m8', 0.0) > 1e-12:
        stab_rep['stable_info_fraction_m8'] = stab_rep['i_stable_m8'] / stab_rep['i_source_m8']
    if stab_rep:
        report['cross_context_stability'] = stab_rep
    report['connection_profile_neighbors'] = {
        'n': nearest_rows,
        'nearest_over_random': nn_raw_sum / rand_raw_sum if rand_raw_sum > 0 else None,
        'specific_lift_nearest_over_random': nn_spec_sum / rand_spec_sum if rand_spec_sum > 0 else None,
        'query_nearest_over_random': nn_q_sum / rand_q_sum if rand_q_sum > 0 else None,
        'scope': 'same-source-layer, same-group stable profile mu_u / T*_uv',
    }
    report['coverage'] = {'total_groups': total_groups, 'usable_groups': usable_groups}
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


def _save_graphjepa_curves(history, out_path, phys_ref=None):
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ep = [h['epoch'] for h in history]
        tr_ep = [h['epoch'] for h in history if h.get('train_stable_kl') is not None]
        tr_kl = [h['train_stable_kl'] for h in history if h.get('train_stable_kl') is not None]

        def _g(root_key, path):
            vals = []
            for h in history:
                cur = h.get(root_key)
                for k in path:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                vals.append(float('nan') if cur is None else float(cur))
            return vals

        va_kl = _g('validation', ['all', 'stable_kl'])
        sh_kl = _g('validation', ['all', 'shuffled_stable_kl'])
        istb = _g('validation', ['all', 'i_stable'])
        r_stb = _g('validation', ['all', 'R_stable'])
        r_m8 = _g('validation', ['pooled_m8', 'R_stable'])
        st_r = _g('validation', ['all', 'static_R_stable'])
        h_r = _g('validation', ['heldout_in_full_pool', 'R_stable'])
        top1 = _g('validation', ['all', 'source_top1_acc'])
        sh_top1 = _g('validation', ['all', 'shuffled_source_top1_acc'])
        dcos = _g('validation', ['all', 'stable_direction_cosine'])
        nn_raw = _g('validation', ['connection_profile_neighbors', 'nearest_over_random'])
        nn_spec = _g('validation', ['connection_profile_neighbors', 'specific_lift_nearest_over_random'])
        nn_q = _g('validation', ['connection_profile_neighbors', 'query_nearest_over_random'])

        phys_r = phys_t1 = None
        if isinstance(phys_ref, dict):
            pr = phys_ref.get('rw_ln2_cos_sq', {}).get('set_a_m4', {})
            phys_r = pr.get('R_stable')
            phys_t1 = pr.get('source_top1_acc')

        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f'Stage 2 Stable Source-Axis Graph-JEPA (M=4) — {out_path.stem}', fontsize=13)

        ax = axes[0, 0]
        if tr_kl:
            ax.plot(tr_ep, tr_kl, marker='o', ms=3.5, label='train_stable_kl')
        ax.plot(ep, va_kl, marker='s', ms=3.5, label='val_gap1 stable_kl (M=4)')
        ax.plot(ep, sh_kl, linestyle='--', color='tab:red', alpha=0.8, label='val_gap1 shuffled_kl')
        if istb and not math.isnan(istb[0]):
            ax.axhline(istb[0], linestyle=':', color='gray', label=f'I_stable M=4 ({istb[0]:.4f})')
        ax.set_title('Cross-Context Stable Source-Axis KL')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('L_stable (nats)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.axhline(0.0, linestyle=':', color='gray', linewidth=1.0, label='source-blind (0.0)')
        if phys_r is not None:
            ax.axhline(phys_r, linestyle='--', color='tab:purple', linewidth=1.2, label=f'rw_ln2_cos_sq ({phys_r:.3f})')
        ax.plot(ep, r_stb, marker='o', ms=3.5, label='val R_stable (M=4 Set A)')
        if any(not math.isnan(v) for v in r_m8):
            ax.plot(ep, r_m8, marker='s', ms=3.0, label='val R_stable (M=8 pooled)')
        ax.plot(ep, st_r, marker='^', ms=3.0, linestyle='--', label='val static R_stable')
        if any(not math.isnan(v) for v in h_r):
            ax.plot(ep, h_r, marker='x', ms=4.0, linestyle='-.', label='heldout_in_full R_stable')
        ax.set_title('R_stable = 1 - L_stable / I_stable')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('R_stable')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        ax.axhline(0.125, linestyle=':', color='gray', linewidth=1.0, label='random top1 (1/8)')
        if phys_t1 is not None:
            ax.axhline(phys_t1, linestyle='--', color='tab:purple', linewidth=1.2, label=f'rw_ln2_cos_sq ({phys_t1:.3f})')
        ax.plot(ep, top1, marker='o', ms=3.5, color='tab:blue', label='source_top1_acc')
        ax.plot(ep, sh_top1, linestyle='--', color='tab:red', alpha=0.8, label='shuffled_top1_acc')
        ax.set_title('Source Attribution Top-1 Acc & Direction Cosine')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Top-1 Acc', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(ep, dcos, marker='s', ms=3.0, color='tab:green', label='stable_dir_cos')
        ax2.set_ylabel('Direction Cosine', color='tab:green')
        ax2.tick_params(axis='y', labelcolor='tab:green')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='best', fontsize=8)

        ax = axes[1, 1]
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.0, label='random (1.0)')
        ax.plot(ep, nn_raw, marker='o', ms=3.5, label='gap1 mu_u nn/rand')
        ax.plot(ep, nn_spec, marker='s', ms=3.5, label='gap1 T*_uv nn/rand')
        ax.plot(ep, nn_q, marker='^', ms=3.0, linestyle='--', label='gap1 query nn/rand')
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


def run(cfg, *, target_nodes=128, eval_target_nodes=256,
        contexts_per_group=4, eval_replicate_contexts=4,
        temperature=1., batch_contexts=4, encode_chunk=32,
        run_tag='v1', train_gaps=(1,), extra_eval_gaps=(2,)):
    if min(cfg.stage2.epochs, batch_contexts, encode_chunk, contexts_per_group) < 1 or not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag):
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
    ln2_weights = {ell: layer.layer_norm2.weight.detach().cpu().float()
                   for ell, layer in enumerate(encoder_layers(bundle.base_vision))}

    ds = load_or_build(cfg, dictionary, bundle, device, target_nodes, eval_target_nodes,
                       contexts_per_group=contexts_per_group,
                       eval_replicate_contexts=eval_replicate_contexts,
                       train_gaps=train_gaps, extra_eval_gaps=extra_eval_gaps)
    train, val = ds['train'], ds['val']
    extra_val = ds.get('extra_val', {})
    reference = {ell: h.to(device=device, dtype=torch.float32) for ell, h in ds['reference'].items()}

    phys_ref_primary = evaluate_physical_rw_reference(dictionary, ln2_weights, val)
    phys_ref_extra = {name: evaluate_physical_rw_reference(dictionary, ln2_weights, recs)
                      for name, recs in extra_val.items()}
    print(json.dumps({'physical_rw_reference_primary': phys_ref_primary,
                      'physical_rw_reference_extra': phys_ref_extra}, ensure_ascii=False), flush=True)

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
    if 'stable_kl' not in initial.get('all', {}):
        raise RuntimeError('No usable stable groups in primary validation')
    history = [{'epoch': 0, 'validation': initial, 'extra_validation': initial_extra, 'geometry': initial_geometry}]
    print(json.dumps(history[0], ensure_ascii=False), flush=True)
    best_loss = float('inf')
    best = None
    best_epoch = None
    usable = [i for i, r in enumerate(train) if specific_connection_target(r['edge_strength'])['usable']]
    if not usable:
        raise RuntimeError('No usable stable groups in training')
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
                    raise RuntimeError('Invalid stable source-axis KL loss')
                total += float(loss.detach())
                (loss / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        result, extra_result = _eval_all()
        entry = {
            'epoch': epoch,
            'elapsed_sec': round(time.time() - t0, 2),
            'train_stable_kl': total / len(usable),
            'validation': result,
            'extra_validation': extra_result,
        }
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        _save_graphjepa_curves(history, curve_path, phys_ref=phys_ref_primary)
        score = result['all']['stable_kl']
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
        'format': 'native_rw_graphjepa_stable_v3',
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
        'architecture': 'native_rw_stable_source_axis_graphjepa',
        'predictor_variant': 'pure_hyperbolic_stable_source_axis_kl_no_receiver_prior',
        'objective': 'sum_v p_bar_v * KL(T*_{.,v} || softmax_u(-d_L(q_u, k_v) / tau))',
        'checkpoint': str(path),
        'coordinates': str(coords),
        'cache': ds['cache_path'],
        'contexts_per_group': contexts_per_group,
        'eval_replicate_contexts': eval_replicate_contexts,
        'train_gaps': list(train_gaps),
        'extra_eval_gaps': list(extra_eval_gaps),
        'train_groups': len(train),
        'usable_train_groups': len(usable),
        'total_train_contexts': len(train) * contexts_per_group,
        'val_groups': len(val),
        'extra_val_groups': {k: len(v) for k, v in extra_val.items()},
        'split_isolation': ds['isolation'],
        'target_nodes': target_nodes,
        'eval_target_nodes': eval_target_nodes,
        'physical_rw_reference': phys_ref_primary,
        'physical_rw_reference_extra': phys_ref_extra,
        'best_epoch': best_epoch,
        'best_validation': final,
        'best_extra_validation': final_extra,
        'geometry': geometry,
        'epochs': history,
        'training_curves_png': str(curve_path),
        'ec_status': 'not_run',
        'legacy_audit_compatible': False,
    }
    _save_graphjepa_curves(history, curve_path, phys_ref=phys_ref_primary)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'checkpoint': str(path),
        'coordinates': str(coords),
        'training_curves_png': str(curve_path),
        'best_epoch': best_epoch,
        'physical_rw_reference': phys_ref_primary,
        'best_validation': final,
        'best_extra_validation': final_extra,
        'ec_status': 'not_run',
    }
