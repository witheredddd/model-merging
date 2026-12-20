"""Train shared-basis 64D dual-role (Read/Write) antipodal Lorentz Graph-JEPA."""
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
                    specific_connection_loss, distance, lorentz_antipode)


CALIBRATION_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)


def encode_layer_roles(model, dictionary, ell, ids, chunk_size=256):
    read_pieces, write_pieces = [], []
    for c in ids.split(chunk_size):
        r, _, w = native_arrays(dictionary, ell, c)
        zr, zw = model.encoder(r, w)
        read_pieces.append(zr)
        write_pieces.append(zw)
    return torch.cat(read_pieces, dim=0), torch.cat(write_pieces, dim=0)


@torch.no_grad()
def eval_bank(model, dictionary, records, chunk_size=256):
    needed = defaultdict(set)
    for r in records:
        needed[r['source_layer']].update(r['source_ids'].tolist())
        needed[r['target_layer']].update(r['target_ids'].tolist())
    bank = {}
    for ell, ids in needed.items():
        ids = torch.tensor(sorted(ids), dtype=torch.long)
        zr, zw = encode_layer_roles(model, dictionary, ell, ids, chunk_size)
        bank[ell] = (ids, zr, zw)
    return bank


def predict_record(model, dictionary, record, device, num_layers, chunk_size=256, bank=None):
    ell, obs = record['source_layer'], record['target_layer']

    def get_roles(layer, ids):
        if bank is None:
            return encode_layer_roles(model, dictionary, layer, ids, chunk_size)
        known, zr, zw = bank[layer]
        pos = torch.searchsorted(known, ids)
        if not torch.equal(known[pos], ids):
            raise ValueError('Missing evaluation coordinate')
        idx = pos.to(zr.device)
        return zr[idx], zw[idx]

    _, zw_u = get_roles(ell, record['source_ids'])
    zr_v, _ = get_roles(obs, record['target_ids'])
    out = model.predictor(zw_u, zr_v, record['gamma'], (obs - ell) / max(num_layers - 1, 1))
    return out, record['edge_strength'].to(device=device, dtype=torch.float32), zw_u, zr_v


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


def _profile_neighbor_mse(mu, T_pos, w_col, nn_idx):
    """Same-group nearest-over-random profile MSE for mu_u and weighted T*_uv."""
    K = len(nn_idx)
    arange_k = torch.arange(K, device=mu.device)
    fun_raw = (mu[:, None] - mu[None, :]).square().mean(-1)
    nn_raw = float(fun_raw[arange_k, nn_idx].sum())
    rand_raw = float(fun_raw.sum() / (K - 1))
    diff_T_sq = (T_pos[:, None, :] - T_pos[None, :, :]).square()
    fun_spec = (diff_T_sq * w_col[None, None, :]).sum(-1).to(device=mu.device)
    nn_spec = float(fun_spec[arange_k, nn_idx].sum())
    rand_spec = float(fun_spec.sum() / (K - 1))
    return nn_raw, rand_raw, nn_spec, rand_spec


def _compute_native_rw_affinity(dictionary, ln2_weights, rec, variant):
    """Return normalized (w_n, r_n, A_sq) on CPU float64 for a record."""
    ell, obs = rec['source_layer'], rec['target_layer']
    _, _, w_u = native_arrays(dictionary, ell, rec['source_ids'])
    r_v, _, _ = native_arrays(dictionary, obs, rec['target_ids'])
    w_u = w_u.detach().cpu().double()
    r_v = r_v.detach().cpu().double()
    if variant == 'rw_ln2_cos_sq':
        gamma_ln = ln2_weights[obs].double()
        w_eff = (w_u - w_u.mean(dim=-1, keepdim=True)) * gamma_ln[None, :]
    elif variant == 'rw_cos_sq':
        w_eff = w_u
    else:
        raise ValueError(f'Unknown physical RW variant: {variant!r}')
    w_n = F.normalize(w_eff, dim=-1, eps=1e-12)
    r_n = F.normalize(r_v, dim=-1, eps=1e-12)
    A = (w_n @ r_n.T).square() + 1e-12
    return w_n, r_n, A


def _score_list_eval(items, score_fn):
    """Evaluate a list of (rec, tgt, aux) dicts using score_fn(aux) -> [K0, N]."""
    m = Metrics()
    for rec, tgt, aux in items:
        if not tgt['usable']:
            continue
        K = tgt['K']
        sc_all = score_fn(aux)
        sc = sc_all[tgt['valid_rows'].cpu()][:, tgt['valid_cols'].cpu()]
        kl, ccos, top1, cap1, ora1 = _eval_score_matrix(sc, tgt['T_pos'].cpu(), tgt['p_bar_pos'].cpu(), K)
        m.add('stable_kl', kl, K)
        m.add('i_stable', float(tgt['i_stable']), K)
        m.add('i_source', float(tgt['i_source']), K)
        m.add('i_dynamic', float(tgt['i_dynamic']), K)
        m.add('stable_direction_cosine', ccos, K)
        m.add('source_top1_acc', top1, K)
        m.add('captured_source_mass@1', cap1, K)
        m.add('oracle_source_mass@1', ora1, K)
    rep = m.report()
    _finalize_group_metrics(rep)
    return rep


def _eval_phys_record_splits(dictionary, ln2_weights, records, variant, score_builder):
    """Evaluate a physical RW scorer across standard validation splits."""
    groups = defaultdict(Metrics)
    for rec in records:
        _, _, A = _compute_native_rw_affinity(dictionary, ln2_weights, rec, variant)
        sc_all = score_builder(A)
        e_a = rec['edge_strength'].float().cpu()
        tgt = specific_connection_target(e_a)
        if tgt['usable']:
            _add_scalar_group(groups['set_a_m4'], sc_all, tgt)
            h = rec['source_heldout'].cpu()
            if int(h.sum().item()) >= 2:
                th = specific_connection_target(e_a[:, h, :])
                if th['usable']:
                    _add_scalar_group(groups['heldout_source'], sc_all[h], th)
            if bool(h[tgt['valid_rows']].any()):
                _add_heldout_in_full(groups['heldout_in_full_pool'], sc_all, tgt, h)
        if 'replicate_edge_strength' in rec:
            e_rep = rec['replicate_edge_strength'].float().cpu()
            tb = specific_connection_target(e_rep)
            if tb['usable']:
                _add_scalar_group(groups['rep_set_b_m4'], sc_all, tb)
            e_m8 = torch.cat([e_a, e_rep], dim=0)
            t8 = specific_connection_target(e_m8)
            if t8['usable']:
                _add_scalar_group(groups['pooled_m8'], sc_all, t8)
                h = rec['source_heldout'].cpu()
                if bool(h[t8['valid_rows']].any()):
                    _add_heldout_in_full(groups['heldout_in_full_m8'], sc_all, t8, h)
    out = {}
    for k, m in groups.items():
        rep = m.report()
        _finalize_group_metrics(rep)
        out[k] = rep
    return out


def _add_scalar_group(m, sc_all, tgt):
    K = tgt['K']
    vr = tgt['valid_rows'].cpu()
    vc = tgt['valid_cols'].cpu()
    sc = sc_all[vr][:, vc]
    T_pos = tgt['T_pos'].cpu()
    w_col = tgt['p_bar_pos'].cpu()
    kl, ccos, top1, cap1, ora1 = _eval_score_matrix(sc, T_pos, w_col, K)
    m.add('stable_kl', kl, K)
    m.add('i_stable', float(tgt['i_stable']), K)
    m.add('i_source', float(tgt['i_source']), K)
    m.add('i_dynamic', float(tgt['i_dynamic']), K)
    m.add('stable_direction_cosine', ccos, K)
    m.add('source_top1_acc', top1, K)
    m.add('captured_source_mass@1', cap1, K)
    m.add('oracle_source_mass@1', ora1, K)


def _add_heldout_in_full(m, sc_all, tgt, h):
    valid = tgt['valid_rows'].cpu()
    cols = tgt['valid_cols'].cpu()
    K = tgt['K']
    h_v = h[valid]
    mu_pos = tgt['mu'][:, cols].cpu()
    T_pos = tgt['T_pos'].cpu()
    s_pos = sc_all[valid][:, cols].double()
    log_T = torch.where(T_pos > 0, T_pos.log(), torch.zeros_like(T_pos))
    log_KT = torch.where(T_pos > 0, (K * T_pos).log(), torch.zeros_like(T_pos))
    i_stb_row = (mu_pos * log_KT).sum(dim=-1)
    ell_row = (mu_pos * (log_T - s_pos.log_softmax(dim=0))).sum(dim=-1)
    nh = int(h_v.sum().item())
    m.add('stable_kl', ell_row[h_v].mean(), nh)
    m.add('i_stable', i_stb_row[h_v].mean(), nh)


@torch.no_grad()
def evaluate_native_write_neighbors_768d(dictionary, records):
    """Same-group functional neighbor quality in raw 768D write vector space."""
    sg_raw = sg_rand_raw = sg_spec = sg_rand_spec = 0.0
    pr_raw = pr_rand_raw = pr_spec = pr_rand_spec = 0.0
    sg_wcos = pr_abscos = 0.0
    rows = 0
    for rec in records:
        tgt = specific_connection_target(rec['edge_strength'].float().cpu())
        if not tgt['usable']:
            continue
        valid = tgt['valid_rows'].cpu()
        K = tgt['K']
        _, _, w_u = native_arrays(dictionary, rec['source_layer'], rec['source_ids'])
        w_n = F.normalize(w_u.detach().cpu().double()[valid], p=2, dim=-1, eps=1e-12)
        cos = w_n @ w_n.T
        d_sg = 1.0 - cos
        d_sg.fill_diagonal_(torch.inf)
        nn_sg = d_sg.argmin(-1)
        d_pr = 1.0 - cos.abs()
        d_pr.fill_diagonal_(torch.inf)
        nn_pr = d_pr.argmin(-1)
        mu = tgt['mu'].cpu().double()
        T_pos = tgt['T_pos'].cpu().double()
        w_col = tgt['p_bar_pos'].cpu().double()
        a, b, c, d = _profile_neighbor_mse(mu, T_pos, w_col, nn_sg)
        sg_raw += a; sg_rand_raw += b; sg_spec += c; sg_rand_spec += d
        a, b, c, d = _profile_neighbor_mse(mu, T_pos, w_col, nn_pr)
        pr_raw += a; pr_rand_raw += b; pr_spec += c; pr_rand_spec += d
        arange_k = torch.arange(K)
        sg_wcos += float(cos[arange_k, nn_sg].sum())
        pr_abscos += float(cos[arange_k, nn_pr].abs().sum())
        rows += K
    return {
        'n': rows,
        'signed_mu_nearest_over_random': sg_raw / sg_rand_raw if sg_rand_raw > 0 else None,
        'signed_lift_nearest_over_random': sg_spec / sg_rand_spec if sg_rand_spec > 0 else None,
        'projective_mu_nearest_over_random': pr_raw / pr_rand_raw if pr_rand_raw > 0 else None,
        'projective_lift_nearest_over_random': pr_spec / pr_rand_spec if pr_rand_spec > 0 else None,
        'signed_nn_native_write_cosine': sg_wcos / rows if rows > 0 else None,
        'projective_nn_native_write_abs_cosine': pr_abscos / rows if rows > 0 else None,
    }


@torch.no_grad()
def evaluate_physical_rw_reference(dictionary, ln2_weights, train_records, val_records, extra_val,
                                   beta_grid=CALIBRATION_GRID):
    """Zero-training native 768D RW alignment (train-calibrated log_A beta + doubly-norm ref)."""
    out = {'calibration_grid': list(beta_grid)}
    for variant in ('rw_cos_sq', 'rw_ln2_cos_sq'):
        train_items = []
        for rec in train_records:
            tgt = specific_connection_target(rec['edge_strength'].float().cpu())
            if not tgt['usable']:
                continue
            _, _, A = _compute_native_rw_affinity(dictionary, ln2_weights, rec, variant)
            train_items.append((rec, tgt, A.log()))
        best_beta, best_train_kl = None, float('inf')
        beta_sweep = {}
        for beta in beta_grid:
            rep = _score_list_eval(train_items, lambda log_A, b=beta: b * log_A)
            kl = rep.get('stable_kl', float('inf'))
            beta_sweep[str(beta)] = kl
            if kl < best_train_kl:
                best_train_kl = kl
                best_beta = beta
        cal_fn = lambda A, b=best_beta: b * A.log()
        val_cal = _eval_phys_record_splits(dictionary, ln2_weights, val_records, variant, cal_fn)
        extra_cal = {
            name: _eval_phys_record_splits(dictionary, ln2_weights, recs, variant, cal_fn)
            for name, recs in extra_val.items()
        }
        val_dn = _eval_phys_record_splits(dictionary, ln2_weights, val_records, variant, _eval_doubly_norm_phys_scores)
        extra_dn = {
            name: _eval_phys_record_splits(dictionary, ln2_weights, recs, variant, _eval_doubly_norm_phys_scores)
            for name, recs in extra_val.items()
        }
        out[variant] = {
            'train_calibrated_beta': best_beta,
            'train_calibrated_kl': best_train_kl,
            'train_beta_sweep_kl': beta_sweep,
            'train_calibrated': val_cal,
            'extra_train_calibrated': extra_cal,
            'doubly_norm': val_dn,
            'extra_doubly_norm': extra_dn,
            # Convenience aliases matching older summary structure.
            'set_a_m4': val_cal.get('set_a_m4', {}),
            'pooled_m8': val_cal.get('pooled_m8', {}),
        }
    out['native_write_neighbors_768d'] = evaluate_native_write_neighbors_768d(dictionary, val_records)
    return out


@torch.no_grad()
def calibrate_untrained_64d(model, dictionary, train_records, val_records, extra_val,
                            device, num_layers, chunk_size=256, tau_grid=CALIBRATION_GRID):
    """Calibrate scalar tau on train strictly for the untrained Epoch 0 64D projection."""
    model.eval()
    tr_bank = eval_bank(model, dictionary, train_records, chunk_size)
    train_items = []
    for rec in train_records:
        tgt = specific_connection_target(rec['edge_strength'].float().cpu())
        if not tgt['usable']:
            continue
        out, _, _, _ = predict_record(model, dictionary, rec, device, num_layers, chunk_size, tr_bank)
        train_items.append((rec, tgt, (out['d_pos'].detach().cpu().double(), out['d_neg'].detach().cpu().double())))
    best_tau, best_train_kl = None, float('inf')
    tau_sweep = {}
    for tau in tau_grid:
        rep = _score_list_eval(
            train_items,
            lambda dn, t=tau: torch.logaddexp(-dn[0] / t, -dn[1] / t),
        )
        kl = rep.get('stable_kl', float('inf'))
        tau_sweep[str(tau)] = kl
        if kl < best_train_kl:
            best_train_kl = kl
            best_tau = tau

    orig_log_tau = model.predictor.log_tau.detach().clone()
    model.predictor.log_tau.fill_(math.log(best_tau))
    all_eval = list(val_records)
    for recs in extra_val.values():
        all_eval.extend(recs)
    eb = eval_bank(model, dictionary, all_eval, chunk_size)
    val_rep = evaluate(model, dictionary, val_records, device, num_layers, chunk_size, bank=eb)
    extra_rep = {
        name: evaluate(model, dictionary, recs, device, num_layers, chunk_size, bank=eb)
        for name, recs in extra_val.items()
    }
    model.predictor.log_tau.copy_(orig_log_tau)
    return {
        'calibration_grid': list(tau_grid),
        'train_calibrated_tau': best_tau,
        'train_calibrated_kl': best_train_kl,
        'train_tau_sweep_kl': tau_sweep,
        'validation': val_rep,
        'extra_validation': extra_rep,
    }


@torch.no_grad()
def add_stable_metrics(m, scores, strength, signed_scores, prefix=''):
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
    sg_pos = signed_scores[valid_rows][:, valid_cols]

    kl, ccos, top1, cap1, ora1 = _eval_score_matrix(s_pos, T_pos, w_col, K)
    sg_kl, sg_ccos, sg_top1, _, _ = _eval_score_matrix(sg_pos, T_pos, w_col, K)

    sh_kl = sh_ccos = sh_top1 = sh_cap1 = 0.0
    sg_sh_kl = sg_sh_top1 = 0.0
    for s in range(1, K):
        idx = [(i + s) % K for i in range(K)]
        a = _eval_score_matrix(s_pos[idx], T_pos, w_col, K)
        b = _eval_score_matrix(sg_pos[idx], T_pos, w_col, K)
        sh_kl += a[0] / (K - 1)
        sh_ccos += a[1] / (K - 1)
        sh_top1 += a[2] / (K - 1)
        sh_cap1 += a[3] / (K - 1)
        sg_sh_kl += b[0] / (K - 1)
        sg_sh_top1 += b[2] / (K - 1)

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
    m.add(f'{prefix}signed_only_stable_kl', sg_kl, K)
    m.add(f'{prefix}signed_only_shuffled_stable_kl', sg_sh_kl, K)
    m.add(f'{prefix}signed_only_top1_acc', sg_top1, K)
    m.add(f'{prefix}signed_only_shuffled_top1_acc', sg_sh_top1, K)
    m.add(f'{prefix}signed_only_direction_cosine', sg_ccos, K)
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
        if f'{prefix}signed_only_stable_kl' in rep:
            rep[f'{prefix}signed_only_R_stable'] = 1.0 - rep[f'{prefix}signed_only_stable_kl'] / i_stb
            rep[f'{prefix}antipodal_gain_R_stable'] = rep[f'{prefix}R_stable'] - rep[f'{prefix}signed_only_R_stable']
        if f'{prefix}signed_only_shuffled_stable_kl' in rep:
            rep[f'{prefix}signed_only_shuffled_R_stable'] = 1.0 - rep[f'{prefix}signed_only_shuffled_stable_kl'] / i_stb
        if f'{prefix}signed_only_top1_acc' in rep and f'{prefix}source_top1_acc' in rep:
            rep[f'{prefix}antipodal_gain_top1_acc'] = rep[f'{prefix}source_top1_acc'] - rep[f'{prefix}signed_only_top1_acc']


@torch.no_grad()
def evaluate(model, dictionary, records, device, num_layers, chunk_size=256, bank=None):
    model.eval()
    if bank is None:
        bank = eval_bank(model, dictionary, records, chunk_size)
    groups = defaultdict(Metrics)
    stab = Metrics()
    pr_raw = pr_rand_raw = pr_spec = pr_rand_spec = 0.0
    sg_raw = sg_rand_raw = sg_spec = sg_rand_spec = 0.0
    sg_wcos = pr_abscos = 0.0
    nearest_rows = 0
    total_groups = usable_groups = 0
    neg_branch_sum = 0.0
    tau_val = model.predictor.temperature

    for rec in records:
        total_groups += 1
        out, e, zw_u, _ = predict_record(model, dictionary, rec, device, num_layers, chunk_size, bank)
        scores = out['scores']
        signed_scores = -out['d_pos'] / out['tau']
        neg_branch_sum += float((out['d_neg'] < out['d_pos']).float().mean())
        tgt = specific_connection_target(e)
        if tgt['usable']:
            usable_groups += 1
        a, b = rec['source_layer'], rec['target_layer']
        for g in ('all', f'source_B{a + 1}', f'target_B{b + 1}', f'gap_{b - a}'):
            add_stable_metrics(groups[g], scores, e, signed_scores)
        h = rec['source_heldout'].to(device)
        if int(h.sum().item()) >= 2:
            add_stable_metrics(groups['heldout_source'], scores[h], e[:, h, :], signed_scores[h])
        if tgt['usable'] and bool(h[tgt['valid_rows']].any()):
            valid = tgt['valid_rows']
            K = tgt['K']
            h_v = h[valid]
            mu_pos = tgt['mu'][:, tgt['valid_cols']]
            T_pos = tgt['T_pos']
            s_pos = scores[valid][:, tgt['valid_cols']].double()
            sg_pos = signed_scores[valid][:, tgt['valid_cols']].double()
            log_T = torch.where(T_pos > 0, T_pos.log(), torch.zeros_like(T_pos))
            log_KT = torch.where(T_pos > 0, (K * T_pos).log(), torch.zeros_like(T_pos))
            i_stb_row = (mu_pos * log_KT).sum(dim=-1)
            ell_row = (mu_pos * (log_T - s_pos.log_softmax(dim=0))).sum(dim=-1)
            ell_sg_row = (mu_pos * (log_T - sg_pos.log_softmax(dim=0))).sum(dim=-1)
            sh_row = torch.zeros_like(ell_row)
            for s in range(1, K):
                idx = [(i + s) % K for i in range(K)]
                sh_row += (mu_pos * (log_T - s_pos[idx].log_softmax(dim=0))).sum(dim=-1) / (K - 1)
            nh = int(h_v.sum().item())
            groups['heldout_in_full_pool'].add('stable_kl', ell_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('i_stable', i_stb_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('shuffled_stable_kl', sh_row[h_v].mean(), nh)
            groups['heldout_in_full_pool'].add('signed_only_stable_kl', ell_sg_row[h_v].mean(), nh)
        if 'replicate_edge_strength' in rec and tgt['usable']:
            e_rep = rec['replicate_edge_strength'].to(device=device, dtype=torch.float32)
            tgt_b = specific_connection_target(e_rep)
            e_m8 = torch.cat([e, e_rep], dim=0)
            tgt_8 = specific_connection_target(e_m8)
            if tgt_b['usable']:
                add_stable_metrics(groups['rep_set_b_m4'], scores, e_rep, signed_scores)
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
                add_stable_metrics(groups['pooled_m8'], scores, e_m8, signed_scores)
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
                    sg8 = signed_scores[v8][:, tgt_8['valid_cols']].double()
                    lT8 = torch.where(T8 > 0, T8.log(), torch.zeros_like(T8))
                    lKT8 = torch.where(T8 > 0, (K8 * T8).log(), torch.zeros_like(T8))
                    nh8 = int(hv8.sum().item())
                    groups['heldout_in_full_m8'].add('stable_kl', (mu8 * (lT8 - s8.log_softmax(dim=0))).sum(-1)[hv8].mean(), nh8)
                    groups['heldout_in_full_m8'].add('signed_only_stable_kl', (mu8 * (lT8 - sg8.log_softmax(dim=0))).sum(-1)[hv8].mean(), nh8)
                    groups['heldout_in_full_m8'].add('i_stable', (mu8 * lKT8).sum(-1)[hv8].mean(), nh8)
        if tgt['usable']:
            valid = tgt['valid_rows']
            K = tgt['K']
            mu = tgt['mu'].to(device=device, dtype=torch.float32)
            T_pos = tgt['T_pos']
            w_col = tgt['p_bar_pos']
            zw = zw_u[valid]
            d_sg = distance(zw, zw, model.encoder.curvature)
            d_pr = torch.minimum(d_sg, distance(zw, lorentz_antipode(zw), model.encoder.curvature))
            d_sg.fill_diagonal_(torch.inf)
            d_pr.fill_diagonal_(torch.inf)
            nn_sg = d_sg.argmin(-1)
            nn_pr = d_pr.argmin(-1)

            a1, b1, c1, d1 = _profile_neighbor_mse(mu, T_pos, w_col, nn_pr)
            pr_raw += a1; pr_rand_raw += b1; pr_spec += c1; pr_rand_spec += d1
            a2, b2, c2, d2 = _profile_neighbor_mse(mu, T_pos, w_col, nn_sg)
            sg_raw += a2; sg_rand_raw += b2; sg_spec += c2; sg_rand_spec += d2

            _, _, w_u = native_arrays(dictionary, rec['source_layer'], rec['source_ids'])
            w_n = F.normalize(w_u.detach().float().to(device)[valid], p=2, dim=-1, eps=1e-12)
            arange_k = torch.arange(K, device=device)
            sg_wcos += float((w_n * w_n[nn_sg]).sum(-1).sum())
            pr_abscos += float((w_n * w_n[nn_pr]).sum(-1).abs().sum())
            nearest_rows += K

    report = {g: m.report() for g, m in groups.items()}
    for m in report.values():
        _finalize_group_metrics(m)
    stab_rep = stab.report()
    if stab_rep.get('i_source_m8', 0.0) > 1e-12:
        stab_rep['stable_info_fraction_m8'] = stab_rep['i_stable_m8'] / stab_rep['i_source_m8']
    if stab_rep:
        report['cross_context_stability'] = stab_rep
    proj_mu_r = pr_raw / pr_rand_raw if pr_rand_raw > 0 else None
    proj_spec_r = pr_spec / pr_rand_spec if pr_rand_spec > 0 else None
    report['connection_profile_neighbors'] = {
        'n': nearest_rows,
        'nearest_over_random': proj_mu_r,
        'specific_lift_nearest_over_random': proj_spec_r,
        'projective_mu_nearest_over_random': proj_mu_r,
        'projective_lift_nearest_over_random': proj_spec_r,
        'signed_mu_nearest_over_random': sg_raw / sg_rand_raw if sg_rand_raw > 0 else None,
        'signed_lift_nearest_over_random': sg_spec / sg_rand_spec if sg_rand_spec > 0 else None,
        'signed_nn_native_write_cosine': sg_wcos / nearest_rows if nearest_rows > 0 else None,
        'projective_nn_native_write_abs_cosine': pr_abscos / nearest_rows if nearest_rows > 0 else None,
        'scope': 'same-source-layer z_u^W neighbors, same-group stable profile mu_u / T*_uv',
    }
    report['predictor_state'] = {
        'tau': tau_val,
        'antipodal_branch_neg_frac': neg_branch_sum / total_groups if total_groups else None,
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
def proj_svd_summary(model):
    W = model.encoder.proj.weight.detach().double()
    s = torch.linalg.svdvals(W)
    s2 = s.square()
    return {
        'shape': list(W.shape),
        'sv_max': float(s.max()),
        'sv_min': float(s.min()),
        'sv_mean': float(s.mean()),
        'sv_std': float(s.std(unbiased=False)),
        'condition_number': float(s.max() / s.min().clamp_min(1e-12)),
        'effective_rank': float(s2.sum().square() / s2.square().sum().clamp_min(1e-20)),
    }


@torch.no_grad()
def coordinate_bank(model, dictionary, active, chunk_size=256, full=True):
    model.eval()
    bank, geometry = {}, {}
    curv = model.encoder.curvature
    for ell in active:
        layer = dictionary.layers[ell]
        all_ids = layer.mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].cpu()
        if len(all_ids) == 0:
            continue
        ids = all_ids if full else all_ids[:512]
        zr, zw = encode_layer_roles(model, dictionary, ell, ids, chunk_size)
        zr_cpu, zw_cpu = zr.cpu(), zw.cpu()
        bank[ell] = {
            'dict_ids': ids,
            'coords': zw_cpu,
            'write_coords': zw_cpu,
            'read_coords': zr_cpu,
        }
        m = min(512, len(ids))
        d_pos_diag = distance(zw_cpu[:m], zr_cpu[:m], curv).diag()
        d_neg_diag = distance(zw_cpu[:m], lorentz_antipode(zr_cpu[:m]), curv).diag()
        d_proj_diag = torch.minimum(d_pos_diag, d_neg_diag)
        geometry[f'B{ell + 1}'] = {
            'total_atoms': len(all_ids),
            'write': geometry_summary(zw_cpu, curv),
            'read': geometry_summary(zr_cpu, curv),
            'within_atom_rw_distance_mean': float(d_pos_diag.mean()),
            'within_atom_rw_distance_std': float(d_pos_diag.std(unbiased=False)),
            'within_atom_rw_proj_distance_mean': float(d_proj_diag.mean()),
        }
    return bank, geometry


def _save_graphjepa_curves(history, out_path, phys_ref=None, untrained_cal=None):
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
        sg_kl = _g('validation', ['all', 'signed_only_stable_kl'])
        sh_kl = _g('validation', ['all', 'shuffled_stable_kl'])
        istb = _g('validation', ['all', 'i_stable'])
        r_stb = _g('validation', ['all', 'R_stable'])
        r_m8 = _g('validation', ['pooled_m8', 'R_stable'])
        sg_r = _g('validation', ['all', 'signed_only_R_stable'])
        h_r = _g('validation', ['heldout_in_full_pool', 'R_stable'])
        top1 = _g('validation', ['all', 'source_top1_acc'])
        sg_top1 = _g('validation', ['all', 'signed_only_top1_acc'])
        sh_top1 = _g('validation', ['all', 'shuffled_source_top1_acc'])
        dcos = _g('validation', ['all', 'stable_direction_cosine'])
        pr_mu = _g('validation', ['connection_profile_neighbors', 'projective_mu_nearest_over_random'])
        pr_sp = _g('validation', ['connection_profile_neighbors', 'projective_lift_nearest_over_random'])
        sg_mu = _g('validation', ['connection_profile_neighbors', 'signed_mu_nearest_over_random'])
        sg_sp = _g('validation', ['connection_profile_neighbors', 'signed_lift_nearest_over_random'])

        phys_kl = phys_r = phys_t1 = phys_nn_mu = phys_nn_sp = None
        if isinstance(phys_ref, dict):
            pr = phys_ref.get('rw_ln2_cos_sq', {}).get('train_calibrated', {}).get('set_a_m4', {})
            phys_kl = pr.get('stable_kl')
            phys_r = pr.get('R_stable')
            phys_t1 = pr.get('source_top1_acc')
            nw = phys_ref.get('native_write_neighbors_768d', {})
            phys_nn_mu = nw.get('projective_mu_nearest_over_random')
            phys_nn_sp = nw.get('projective_lift_nearest_over_random')

        u64_kl = u64_r = u64_t1 = None
        if isinstance(untrained_cal, dict):
            uv = untrained_cal.get('validation', {}).get('all', {})
            u64_kl = uv.get('stable_kl')
            u64_r = uv.get('R_stable')
            u64_t1 = uv.get('source_top1_acc')

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
        fig.suptitle(f'Stage 2 Shared-Basis 64D Dual-Role Lorentz Graph-JEPA — {out_path.stem}', fontsize=13)

        ax = axes[0, 0]
        if tr_kl:
            ax.plot(tr_ep, tr_kl, marker='o', ms=3.5, label='train_stable_kl')
        ax.plot(ep, va_kl, marker='s', ms=3.5, label='val_gap1 antipodal KL (M=4)')
        ax.plot(ep, sg_kl, marker='^', ms=3.0, linestyle='--', label='val_gap1 signed-only KL (no iota)')
        ax.plot(ep, sh_kl, linestyle=':', color='tab:red', alpha=0.8, label='val_gap1 shuffled KL')
        if phys_kl is not None:
            ax.axhline(phys_kl, linestyle='--', color='tab:purple', linewidth=1.2, label=f'768D rw_ln2_cos_sq ({phys_kl:.4f})')
        if u64_kl is not None:
            ax.axhline(u64_kl, linestyle='-.', color='tab:orange', linewidth=1.2, label=f'Untrained 64D ({u64_kl:.4f})')
        if istb and not math.isnan(istb[0]):
            ax.axhline(istb[0], linestyle=':', color='gray', label=f'I_stable M=4 ({istb[0]:.4f})')
        ax.set_title('Cross-Context Stable Source-Axis KL')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('L_stable (nats)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

        ax = axes[0, 1]
        ax.axhline(0.0, linestyle=':', color='gray', linewidth=1.0, label='source-blind (0.0)')
        if phys_r is not None:
            ax.axhline(phys_r, linestyle='--', color='tab:purple', linewidth=1.2, label=f'768D rw_ln2_cos_sq (train-cal, {phys_r:.3f})')
        if u64_r is not None:
            ax.axhline(u64_r, linestyle='-.', color='tab:orange', linewidth=1.2, label=f'Untrained 64D (train-cal, {u64_r:.3f})')
        ax.plot(ep, r_stb, marker='o', ms=3.5, label='val R_stable (M=4 Set A)')
        if any(not math.isnan(v) for v in r_m8):
            ax.plot(ep, r_m8, marker='s', ms=3.0, label='val R_stable (M=8 pooled)')
        ax.plot(ep, sg_r, marker='^', ms=3.0, linestyle='--', label='signed-only (no iota)')
        if any(not math.isnan(v) for v in h_r):
            ax.plot(ep, h_r, marker='x', ms=4.0, linestyle='-.', label='heldout_in_full R_stable')
        ax.set_title('R_stable = 1 - L_stable / I_stable')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('R_stable')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

        ax = axes[1, 0]
        ax.axhline(0.125, linestyle=':', color='gray', linewidth=1.0, label='random top1 (1/8)')
        if phys_t1 is not None:
            ax.axhline(phys_t1, linestyle='--', color='tab:purple', linewidth=1.2, label=f'768D rw_ln2_cos_sq ({phys_t1:.3f})')
        if u64_t1 is not None:
            ax.axhline(u64_t1, linestyle='-.', color='tab:orange', linewidth=1.2, label=f'Untrained 64D ({u64_t1:.3f})')
        ax.plot(ep, top1, marker='o', ms=3.5, color='tab:blue', label='antipodal top1')
        ax.plot(ep, sg_top1, marker='^', ms=3.0, linestyle='--', color='tab:cyan', label='signed-only top1')
        ax.plot(ep, sh_top1, linestyle=':', color='tab:red', alpha=0.8, label='shuffled top1')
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
        ax.legend(h1 + h2, l1 + l2, loc='best', fontsize=7.5)

        ax = axes[1, 1]
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.0, label='random (1.0)')
        if phys_nn_mu is not None:
            ax.axhline(phys_nn_mu, linestyle='--', color='tab:purple', linewidth=1.1, label=f'768D |w·w\'| mu ({phys_nn_mu:.3f})')
        if phys_nn_sp is not None:
            ax.axhline(phys_nn_sp, linestyle='-.', color='tab:brown', linewidth=1.1, label=f'768D |w·w\'| T* ({phys_nn_sp:.3f})')
        ax.plot(ep, pr_mu, marker='o', ms=3.5, label='proj mu_u nn/rand')
        ax.plot(ep, pr_sp, marker='s', ms=3.5, label='proj T*_uv nn/rand')
        ax.plot(ep, sg_mu, marker='^', ms=3.0, linestyle='--', label='signed mu_u nn/rand')
        ax.plot(ep, sg_sp, marker='v', ms=3.0, linestyle='--', label='signed T*_uv nn/rand')
        ax.set_title('Functional Neighbor Quality on z_u^W (lower is better)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Nearest / Random Profile MSE')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[graphjepa plot] warning: {exc}', flush=True)


def run(cfg, *, target_nodes=128, eval_target_nodes=256,
        contexts_per_group=4, eval_replicate_contexts=4,
        temperature=0.2, batch_contexts=4, encode_chunk=256,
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

    phys_ref = evaluate_physical_rw_reference(dictionary, ln2_weights, train, val, extra_val)
    print(json.dumps({
        'physical_rw_reference_summary': {
            k: {
                'train_calibrated_beta': v['train_calibrated_beta'],
                'set_a_m4': v['set_a_m4'],
                'pooled_m8': v['pooled_m8'],
                'extra_train_calibrated': {
                    gn: gv.get('set_a_m4', {}) for gn, gv in v['extra_train_calibrated'].items()
                },
            } for k, v in phys_ref.items() if k in ('rw_cos_sq', 'rw_ln2_cos_sq')
        },
        'native_write_neighbors_768d': phys_ref['native_write_neighbors_768d'],
    }, ensure_ascii=False), flush=True)

    model_config = dict(
        d_model=cfg.d_model,
        lorentz_dim=cfg.stage2.lorentz_dim,
        curvature=cfg.stage2.curvature,
        max_norm=cfg.stage2.max_tangent_norm,
        temperature=temperature,
    )
    model = GraphJEPA(**model_config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.stage2.lr, weight_decay=cfg.stage2.weight_decay)
    rng = random.Random(cfg.stage2.seed)

    untrained_cal = calibrate_untrained_64d(model, dictionary, train, val, extra_val, device, cfg.num_layers, encode_chunk)
    print(json.dumps({
        'untrained_64d_calibrated_summary': {
            'train_calibrated_tau': untrained_cal['train_calibrated_tau'],
            'train_calibrated_kl': untrained_cal['train_calibrated_kl'],
            'all': untrained_cal['validation'].get('all', {}),
            'pooled_m8': untrained_cal['validation'].get('pooled_m8', {}),
            'connection_profile_neighbors': untrained_cal['validation'].get('connection_profile_neighbors', {}),
        }
    }, ensure_ascii=False), flush=True)

    all_eval_records = list(val)
    for recs in extra_val.values():
        all_eval_records.extend(recs)

    def _eval_all():
        model.eval()
        eb = eval_bank(model, dictionary, all_eval_records, encode_chunk)
        primary = evaluate(model, dictionary, val, device, cfg.num_layers, encode_chunk, bank=eb)
        extras = {
            name: evaluate(model, dictionary, recs, device, cfg.num_layers, encode_chunk, bank=eb)
            for name, recs in extra_val.items()
        }
        return primary, extras

    initial, initial_extra = _eval_all()
    _, initial_geometry = coordinate_bank(model, dictionary, ds['active_layers'], encode_chunk, full=False)
    initial_svd = proj_svd_summary(model)
    if 'stable_kl' not in initial.get('all', {}):
        raise RuntimeError('No usable stable groups in primary validation')
    history = [{
        'epoch': 0,
        'validation': initial,
        'extra_validation': initial_extra,
        'geometry': initial_geometry,
        'proj_svd': initial_svd,
    }]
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
                out, e, _, _ = predict_record(model, dictionary, train[i], device, cfg.num_layers, encode_chunk)
                loss = specific_connection_loss(out['scores'], e)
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
            'tau': model.predictor.temperature,
            'validation': result,
            'extra_validation': extra_result,
        }
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        _save_graphjepa_curves(history, curve_path, phys_ref=phys_ref, untrained_cal=untrained_cal)
        score = result['all']['stable_kl']
        if math.isfinite(score) and score < best_loss:
            best_loss, best_epoch = score, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best is None:
        raise RuntimeError('No finite graph checkpoint')
    model.load_state_dict(best)
    final, final_extra = _eval_all()
    best_svd = proj_svd_summary(model)
    bank, geometry = coordinate_bank(model, dictionary, ds['active_layers'], encode_chunk, full=True)
    tasks = '_'.join(dictionary.registered_tasks)
    layers = '_'.join(f'B{i + 1}' for i in ds['active_layers'])
    stem = f'stage2_graphjepa_{tasks}_{layers}_{run_tag}'
    path = cfg.checkpoints_path / f'{stem}.pt'
    coords = cfg.checkpoints_path / f'{stem}_coords.pt'
    report_path = cfg.reports_path / f'{stem}.json'
    atomic_torch_save(path, {
        'format': 'native_rw_graphjepa_dual_rw64_v1',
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
        'roles': ['write', 'read'],
        'region_definition': 'shared-basis dual-role Lorentz coordinates over real (layer, dict_id) pairs',
        'dictionary_checkpoint': str(ckpt),
        'model_checkpoint': str(path),
    })
    report = {
        'architecture': 'native_rw_shared_basis_dual_role_antipodal_lorentz_graphjepa',
        'predictor_variant': 'antipodal_write_to_read_lorentz_stable_source_axis_kl',
        'objective': 'sum_v p_bar_v * KL(T*_{.,v} || softmax_u(logaddexp(-d_L(z_u^W, z_v^R)/tau, -d_L(z_u^W, iota(z_v^R))/tau)))',
        'model_config': model_config,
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
        'physical_rw_reference': phys_ref,
        'untrained_64d_calibrated': untrained_cal,
        'best_epoch': best_epoch,
        'best_tau': model.predictor.temperature,
        'initial_proj_svd': initial_svd,
        'best_proj_svd': best_svd,
        'best_validation': final,
        'best_extra_validation': final_extra,
        'geometry': geometry,
        'epochs': history,
        'training_curves_png': str(curve_path),
        'ec_status': 'not_run',
        'legacy_audit_compatible': False,
    }
    _save_graphjepa_curves(history, curve_path, phys_ref=phys_ref, untrained_cal=untrained_cal)
    atomic_write_json(report_path, report)
    return {
        'report': str(report_path),
        'checkpoint': str(path),
        'coordinates': str(coords),
        'training_curves_png': str(curve_path),
        'best_epoch': best_epoch,
        'best_tau': model.predictor.temperature,
        'best_validation': final,
        'best_extra_validation': final_extra,
        'ec_status': 'not_run',
    }
