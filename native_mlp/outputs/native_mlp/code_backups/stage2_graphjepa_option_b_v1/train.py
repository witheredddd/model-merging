"""Train one native connection prediction objective; export real-dictionary regions."""
from __future__ import annotations
from collections import defaultdict
import json
import math
import random
import re
import time
import torch
from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_jepa.model import lorentz_log_origin, lorentz_origin_radius
from .data import load_or_build, native_arrays
from .model import GraphJEPA, connection_target, connection_loss, distance


def encode_nodes(model,dictionary,reference,ell,ids,chunk_size=32):
    pieces = []
    for c in ids.split(chunk_size):
        r,b,w = native_arrays(dictionary,ell,c)
        pieces.append(model.encoder(reference[ell],r,b,w))
    return torch.cat(pieces,dim=0)


@torch.no_grad()
def eval_bank(model,dictionary,reference,records,chunk_size):
    needed = defaultdict(set)
    for r in records:
        needed[r['source_layer']].update(r['source_ids'].tolist())
        needed[r['target_layer']].update(r['target_ids'].tolist())
    bank = {}
    for ell,ids in needed.items():
        ids = torch.tensor(sorted(ids),dtype=torch.long)
        bank[ell] = (ids,encode_nodes(model,dictionary,reference,ell,ids,chunk_size))
    return bank


def predict_record(model,dictionary,reference,record,device,num_layers,chunk_size=32,bank=None):
    ell,obs = record['source_layer'],record['target_layer']
    def get_z(layer,ids):
        if bank is None:
            return encode_nodes(model,dictionary,reference,layer,ids,chunk_size)
        known,z = bank[layer]
        pos = torch.searchsorted(known,ids)
        if not torch.equal(known[pos],ids): raise ValueError('Missing evaluation coordinate')
        return z[pos.to(z.device)]
    zu,zv = get_z(ell,record['source_ids']),get_z(obs,record['target_ids'])
    def dev(k): return record[k].to(device=device,dtype=torch.float32)
    dl_obs = dictionary.layers[obs]
    tids = record['target_ids'].to(device)
    receiver_write_norm = dl_obs.w.detach().index_select(0, tids).float().norm(dim=-1)
    out = model.predictor(zu, zv, dev('receiver_weight'), receiver_write_norm,
                          record['gamma'], (obs - ell) / max(num_layers - 1, 1))
    return out['logits'], out['physical_prior_logits'], dev('edge_strength'), zu, zv


class Metrics:
    def __init__(self):
        self.sum = defaultdict(float); self.count = defaultdict(int)
    def add(self,key,value,n=1):
        self.sum[key] += float(value)*n; self.count[key] += n
    def report(self):
        return {k:self.sum[k]/n for k,n in self.count.items() if n}


@torch.no_grad()
def add_connection_metrics(m,logits,strength,static_logits,phys_logits):
    p,valid = connection_target(strength)
    m.add('nonzero_row_fraction',valid.float().mean(),len(valid))
    if not bool(valid.any()): return
    p,pred,slog,plog = p[valid],logits[valid].log_softmax(-1),static_logits[valid],phys_logits[valid].log_softmax(-1)
    n,N = p.shape
    q = pred.exp()
    entropy = -torch.xlogy(p,p).sum(-1)
    kl = -entropy-(p*pred).sum(-1)
    phys_kl = -entropy-(p*plog).sum(-1)
    uniform_kl = math.log(N)-entropy
    m.add('kl',kl.mean(),n); m.add('physical_prior_kl',phys_kl.mean(),n); m.add('uniform_kl',uniform_kl.mean(),n)
    # Centering prevents a nearly uniform distribution from scoring high by default.
    c = torch.nn.functional.cosine_similarity(p-1/N,q-1/N,dim=-1,eps=1e-12)
    m.add('centered_direction_cosine',c.mean(),n)
    m.add('teacher_total_edge_rms_mass',strength[valid].sum(-1).mean(),n)
    m.add('receiver_pool_size',N,n)
    for i in range(n):
        positive = int((p[i]>0).sum())
        for k in (1,8,16):
            kk = min(k,positive,N)
            if not kk: continue
            true = p[i].topk(kk).indices
            got = q[i].topk(kk).indices
            static = slog[i].topk(kk).indices
            phys = plog[i].topk(kk).indices
            m.add(f'recall@{k}', (true[:,None]==got[None,:]).any(-1).float().mean())
            m.add(f'static_geometry_recall@{k}',(true[:,None]==static[None,:]).any(-1).float().mean())
            m.add(f'physical_prior_recall@{k}',(true[:,None]==phys[None,:]).any(-1).float().mean())
            m.add(f'random_recall@{k}',kk/N)
            m.add(f'captured_true_mass@{k}',p[i,got].sum())
            m.add(f'physical_prior_captured_mass@{k}',p[i,phys].sum())
            m.add(f'oracle_true_mass@{k}',p[i,true].sum())


@torch.no_grad()
def evaluate(model,dictionary,reference,records,device,num_layers,chunk_size):
    model.eval()
    bank = eval_bank(model,dictionary,reference,records,chunk_size)
    groups = defaultdict(Metrics)
    nearest_sum,random_sum,nearest_rows = 0.,0.,0
    total_sources = nonzero_sources = 0
    for rec in records:
        logits,phys,e,zu,zv = predict_record(model,dictionary,reference,rec,device,num_layers,chunk_size,bank)
        static = -distance(zu,zv,model.encoder.curvature)
        p,valid = connection_target(e)
        total_sources += len(valid); nonzero_sources += int(valid.sum())
        a,b = rec['source_layer'],rec['target_layer']
        for g in ('all',f'source_B{a+1}',f'target_B{b+1}',f'gap_{b-a}'):
            add_connection_metrics(groups[g],logits,e,static,phys)
        h = rec['source_heldout'].to(device)
        if bool(h.any()): add_connection_metrics(groups['heldout_source'],logits[h],e[h],static[h],phys[h])
        # Geometric neighbors should share *downstream response profiles*, not
        # necessarily be the nodes at opposite ends of a directed edge.
        if int(valid.sum())>1:
            p,z = p[valid],zu[valid]
            d = distance(z,z,model.encoder.curvature)
            d.fill_diagonal_(torch.inf)
            nn = d.argmin(-1)
            fun = (p[:,None]-p[None,:]).square().mean(-1)
            nearest_sum += float(fun[torch.arange(len(z),device=device),nn].sum())
            random_sum += float(fun.sum()/(len(z)-1))
            nearest_rows += len(z)
    report = {g:m.report() for g,m in groups.items()}
    for m in report.values():
        if m.get('uniform_kl',0)>1e-12: m['kl_reduction_vs_uniform'] = 1-m['kl']/m['uniform_kl']
        if m.get('physical_prior_kl',0)>1e-12: m['kl_reduction_vs_physical_prior'] = 1-m['kl']/m['physical_prior_kl']
    report['connection_profile_neighbors'] = {'n':nearest_rows,
        'nearest_over_random':nearest_sum/random_sum if random_sum>0 else None,
        'scope':'same-source-layer, same-context, same sampled receiver pool'}
    report['coverage'] = {'total_sources':total_sources,'nonzero_sources':nonzero_sources,
                          'zero_mass_sources':total_sources-nonzero_sources}
    return report


@torch.no_grad()
def geometry_summary(z,curvature):
    # Deterministic sample for scale diagnostics, not a partition or capacity.
    z = z[:min(512,len(z))].double()
    radius = lorentz_origin_radius(z,c=curvature)
    tan = lorentz_log_origin(z,c=curvature)
    eig = torch.linalg.svdvals(tan-tan.mean(0)).square()
    ds = distance(z,z,curvature)
    pair = ds[torch.triu(torch.ones_like(ds,dtype=torch.bool),diagonal=1)]
    return {'audited_atoms':len(z),'radius_mean':float(radius.mean()),'radius_max':float(radius.max()),
        'radius_std':float(radius.std(unbiased=False)), 'pair_distance_mean':float(pair.mean()) if pair.numel() else None,
        'tangent_participation_rank':float(eig.sum().square()/eig.square().sum().clamp_min(1e-20))}


@torch.no_grad()
def coordinate_bank(model,dictionary,reference,active,chunk_size,full=True):
    model.eval(); bank,geometry = {},{}
    for ell in active:
        layer = dictionary.layers[ell]
        all_ids = layer.mask_matrix.any(dim=0).nonzero(as_tuple=True)[0].cpu()
        if len(all_ids)==0: continue
        ids = all_ids if full else all_ids[:512]
        z = encode_nodes(model,dictionary,reference,ell,ids,chunk_size).cpu()
        bank[ell] = {'dict_ids':ids,'coords':z}
        geometry[f'B{ell+1}'] = {'total_atoms':len(all_ids),**geometry_summary(z,model.encoder.curvature)}
    return bank,geometry



def _save_graphjepa_curves(history, out_path):
    """Pure observability plotting; never raises to disrupt training."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        ep = [h['epoch'] for h in history]
        tr_ep = [h['epoch'] for h in history if h.get('train_connection_kl') is not None]
        tr_kl = [h['train_connection_kl'] for h in history if h.get('train_connection_kl') is not None]

        def _g(path):
            vals = []
            for h in history:
                cur = h['validation']
                for k in path:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                vals.append(float('nan') if cur is None else float(cur))
            return vals

        va_kl = _g(['all', 'kl'])
        ph_kl = _g(['all', 'physical_prior_kl'])
        r8 = _g(['all', 'recall@8'])
        r16 = _g(['all', 'recall@16'])
        pr8 = _g(['all', 'physical_prior_recall@8'])
        pr16 = _g(['all', 'physical_prior_recall@16'])
        sr8 = _g(['all', 'static_geometry_recall@8'])
        m8 = _g(['all', 'captured_true_mass@8'])
        m16 = _g(['all', 'captured_true_mass@16'])
        pm8 = _g(['all', 'physical_prior_captured_mass@8'])
        pm16 = _g(['all', 'physical_prior_captured_mass@16'])
        om16 = _g(['all', 'oracle_true_mass@16'])
        nn_r = _g(['connection_profile_neighbors', 'nearest_over_random'])
        ccos = _g(['all', 'centered_direction_cosine'])

        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f'Stage 2 Directed Graph-JEPA (Option B) — {out_path.stem}', fontsize=13)

        ax = axes[0, 0]
        if tr_kl:
            ax.plot(tr_ep, tr_kl, marker='o', ms=3.5, label='train_connection_kl')
        ax.plot(ep, va_kl, marker='s', ms=3.5, label='val_kl (model)')
        ax.plot(ep, ph_kl, linestyle='--', color='gray', label='physical_prior_kl (|beta|*||w||)')
        ax.set_title('Connection KL Divergence')
        ax.set_xlabel('Epoch'); ax.set_ylabel('KL(teacher || pred)')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.plot(ep, r8, marker='o', ms=3.5, label='recall@8 (model)')
        ax.plot(ep, r16, marker='s', ms=3.5, label='recall@16 (model)')
        ax.plot(ep, pr8, linestyle='--', color='tab:blue', alpha=0.7, label='phys_prior_recall@8')
        ax.plot(ep, pr16, linestyle='--', color='tab:orange', alpha=0.7, label='phys_prior_recall@16')
        ax.plot(ep, sr8, linestyle=':', color='tab:green', label='static_geo_recall@8')
        ax.set_title('Downstream Connection Recall@K')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Recall')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 0]
        ax.plot(ep, m8, marker='o', ms=3.5, label='captured_mass@8')
        ax.plot(ep, m16, marker='s', ms=3.5, label='captured_mass@16')
        ax.plot(ep, pm8, linestyle='--', color='tab:blue', alpha=0.7, label='phys_prior_mass@8')
        ax.plot(ep, pm16, linestyle='--', color='tab:orange', alpha=0.7, label='phys_prior_mass@16')
        ax.plot(ep, om16, linestyle=':', color='gray', label='oracle_mass@16')
        ax.set_title('Captured True Connection Mass@K')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Mass Fraction')
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 1]
        ax.axhline(1.0, color='tab:red', linestyle=':', linewidth=1.0, label='random (1.0)')
        ax.plot(ep, nn_r, marker='s', ms=3.5, color='tab:red', label='profile nn / random')
        ax.set_xlabel('Epoch'); ax.set_ylabel('Nearest / Random Profile MSE', color='tab:red')
        ax.tick_params(axis='y', labelcolor='tab:red')
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(ep, ccos, marker='o', ms=3.5, color='tab:blue', label='centered_dir_cos')
        ax2.set_ylabel('Centered Direction Cosine', color='tab:blue')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        ax.set_title('Profile Neighbors & Direction Cosine')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc='best', fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
    except Exception as exc:
        print(f'[graphjepa plot] warning: {exc}', flush=True)


def run(cfg,*,target_nodes=128,eval_target_nodes=256,temperature=1.,batch_contexts=4,
        encode_chunk=32,run_tag='v1'):
    if min(cfg.stage2.epochs,batch_contexts,encode_chunk)<1 or not re.fullmatch(r'[A-Za-z0-9_-]+',run_tag):
        raise ValueError('Positive budgets and a safe run tag required')
    configure_precision(disable_tf32=cfg.stage0.disable_tf32,seed=cfg.stage2.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = cfg.resolve_stage1_dictionary_ckpt()
    dictionary = ProgressiveSharedDictionary.load_checkpoint(ckpt,map_location=device)
    if tuple(dictionary.registered_tasks)!=tuple(cfg.stage1.task_order):
        raise ValueError('Stage 1 dictionary does not match --task-order')
    dictionary.requires_grad_(False).eval()
    bundle = load_frozen_base_bundle(cfg,tasks=dictionary.registered_tasks,device=device)
    bundle.base_vision.requires_grad_(False).eval()
    ds = load_or_build(cfg,dictionary,bundle,device,target_nodes,eval_target_nodes)
    train,val = ds['train'],ds['val']
    reference = {ell:h.to(device=device,dtype=torch.float32) for ell,h in ds['reference'].items()}
    model_config = dict(d_model=cfg.d_model,num_tokens=cfg.num_tokens,hidden_dim=cfg.stage2.hidden_dim,
        lorentz_dim=cfg.stage2.lorentz_dim,heads=cfg.stage2.encoder_heads,curvature=cfg.stage2.curvature,
        max_norm=cfg.stage2.max_tangent_norm,temperature=temperature)
    model = GraphJEPA(**model_config).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg.stage2.lr,weight_decay=cfg.stage2.weight_decay)
    rng = random.Random(cfg.stage2.seed)
    initial = evaluate(model,dictionary,reference,val,device,cfg.num_layers,encode_chunk)
    _,initial_geometry = coordinate_bank(model,dictionary,reference,ds['active_layers'],encode_chunk,full=False)
    if 'kl' not in initial.get('all',{}): raise RuntimeError('No nonzero strict downstream connections in validation')
    history = [{'epoch':0,'validation':initial,'geometry':initial_geometry}]
    print(json.dumps(history[0],ensure_ascii=False),flush=True)
    best_loss = float('inf'); best=None; best_epoch=None
    usable = [i for i,r in enumerate(train) if bool((r['edge_strength'].sum(-1)>0).any())]
    if not usable: raise RuntimeError('No nonzero strict downstream connections in training')
    curve_path = cfg.reports_path / f'stage2_graphjepa_{run_tag}_training_curves.png'
    for epoch in range(1,cfg.stage2.epochs+1):
        t0 = time.time()
        model.train(); order = usable.copy(); rng.shuffle(order); total=0.
        for start in range(0,len(order),batch_contexts):
            group = order[start:start+batch_contexts]; opt.zero_grad(set_to_none=True)
            for i in group:
                logits,_,e,_,_ = predict_record(model,dictionary,reference,train[i],device,cfg.num_layers,encode_chunk)
                loss = connection_loss(logits,e)
                if loss is None or not bool(torch.isfinite(loss)): raise RuntimeError('Invalid graph prediction loss')
                total += float(loss.detach()); (loss/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True); opt.step()
        result = evaluate(model,dictionary,reference,val,device,cfg.num_layers,encode_chunk)
        entry = {'epoch':epoch,'elapsed_sec':round(time.time()-t0,2),'train_connection_kl':total/len(usable),'validation':result}
        history.append(entry); print(json.dumps(entry,ensure_ascii=False),flush=True)
        _save_graphjepa_curves(history, curve_path)
        score = result['all']['kl']
        if math.isfinite(score) and score<best_loss:
            best_loss,best_epoch = score,epoch
            best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best is None: raise RuntimeError('No finite graph checkpoint')
    model.load_state_dict(best)
    final = evaluate(model,dictionary,reference,val,device,cfg.num_layers,encode_chunk)
    bank,geometry = coordinate_bank(model,dictionary,reference,ds['active_layers'],encode_chunk)
    tasks = '_'.join(dictionary.registered_tasks); layers = '_'.join(f'B{i+1}' for i in ds['active_layers'])
    stem = f'stage2_graphjepa_{tasks}_{layers}_{run_tag}'
    path,coords,report_path = (cfg.checkpoints_path/f'{stem}.pt',cfg.checkpoints_path/f'{stem}_coords.pt',cfg.reports_path/f'{stem}.json')
    atomic_torch_save(path,{'format':'native_rw_graphjepa_v1','state_dict':best,'model_config':model_config,
        'dictionary_checkpoint':str(ckpt),'dataset_meta':ds['meta'],'best_epoch':best_epoch})
    atomic_torch_save(coords,{'format':'native_rw_graphjepa_coords_v1','bank':bank,'curvature':model.encoder.curvature,
        'region_definition':'exact Lorentz distance over actual (layer,dict_id) pairs; no predefined groups',
        'dictionary_checkpoint':str(ckpt),'model_checkpoint':str(path)})
    report = {'architecture':'native_rw_directed_connection_graphjepa','checkpoint':str(path),'coordinates':str(coords),
        'cache':ds['cache_path'],'train_contexts':len(train),'usable_train_contexts':len(usable),'val_contexts':len(val),
        'split_isolation':ds['isolation'],'target_nodes':target_nodes,'eval_target_nodes':eval_target_nodes,
        'connection_target':'normalized unsigned total interventional receiver write RMS; not direct attribution, absolute magnitude or edge sign',
        'evaluation_scope':'sampled enabled downstream receiver pool (0 means all enabled eligible receivers)',
        'best_epoch':best_epoch,'best_validation':final,'geometry':geometry,'epochs':history,'ec_status':'not_run','legacy_audit_compatible':False}
    _save_graphjepa_curves(history, curve_path)
    report['predictor_variant'] = 'option_b_pure_hyperbolic_with_deterministic_physical_multiplier'
    report['training_curves_png'] = str(curve_path)
    atomic_write_json(report_path,report)
    return {'report':str(report_path),'checkpoint':str(path),'coordinates':str(coords),'training_curves_png':str(curve_path),'best_epoch':best_epoch,
            'best_validation':final,'ec_status':'not_run'}
