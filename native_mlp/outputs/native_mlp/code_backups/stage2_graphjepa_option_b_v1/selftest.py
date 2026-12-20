"""CPU tests: 197-token math, geometric gradients, real tiny CLIP teacher, train/export."""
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
from .model import GraphJEPA,raw_edge_strength,connection_target,connection_loss
from .data import bind_nodes,capture_inputs,encoder_layers
from .regions import region


def run_selftest():
    torch.set_num_threads(min(torch.get_num_threads(),4)); torch.manual_seed(42)
    T,D,K,N,L,H = 197,24,4,9,8,32
    model = GraphJEPA(D,T,H,L,4)
    h,r,b,w = torch.randn(5,T,D),torch.randn(K+N,D)*.2,torch.randn(K+N)*.1,torch.randn(K+N,D)*.2
    z = model.encoder(h,r,b,w)
    assert z.shape==(K+N,L+1) and torch.allclose(lorentz_inner(z,z),-torch.ones(K+N),atol=2e-4)
    beta,wnorm = torch.rand(N)+.2, torch.rand(N)+.3
    assert model.predictor.source_role.in_features == L + 2
    assert model.predictor.receiver_role.in_features == L
    out_p = model.predictor(z[:K],z[K:],beta,wnorm,.7,.25)
    logits = out_p['logits']
    assert logits.shape==(K,N) and torch.allclose(logits.softmax(-1).sum(-1),torch.ones(K),atol=1e-6)
    scaled_logits = model.predictor(z[:K],z[K:],beta*3.,wnorm*2.,.7,.25)['logits']
    assert torch.allclose(scaled_logits - logits, torch.full_like(logits, float(torch.tensor(6.).log())), atol=1e-5)
    perm_s,perm_t = torch.randperm(K),torch.randperm(N)
    permuted = model.predictor(z[:K][perm_s],z[K:][perm_t],beta[perm_t],wnorm[perm_t],.7,.25)['logits']
    assert torch.allclose(permuted,logits[perm_s][:,perm_t],atol=2e-5,rtol=2e-5)
    e = torch.rand(K,N); e[0]=0
    p,mask = connection_target(e)
    assert not mask[0] and not p[0].any() and torch.allclose(p[mask].sum(-1),torch.ones(K-1))
    assert connection_loss(logits,torch.zeros_like(e)) is None
    assert abs(float(connection_loss(p[mask].log(),e[mask])))<1e-6
    loss = connection_loss(logits,e); loss.backward()
    for mod in (model.encoder.read_pattern,model.encoder.write_direction,model.predictor.source_role,model.predictor.receiver_role):
        grad = mod.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and float(grad.norm())>0
    assert not any('energy_proj' in n or 'query_seeds' in n for n in model.state_dict())
    a = torch.randn(T,D); aa = a+torch.randn_like(a)*.002
    e = raw_edge_strength(a,aa,r[K:],b[K:],w[K:],beta)
    exact = ((quick_gelu_exact(F.linear(aa,r[K:],b[K:]))-quick_gelu_exact(F.linear(a,r[K:],b[K:])))[:,:,None]
             * w[K:][None,:,:]*beta[None,:,None]).square().sum(-1).mean(0).sqrt()
    assert torch.allclose(e,exact,atol=1e-6,rtol=3e-4)
    assert not raw_edge_strength(a,a,r[K:],b[K:],w[K:],beta).any()
    # One real randomly initialized miniature CLIP, original RW dictionary proxies,
    # full cache construction, train loop, coordinate export and neighborhood lookup.
    cfg = native_mlp_default_config(work_dir='unused'); cfg.num_layers=3; cfg.d_model=24; cfg.num_tokens=17; cfg.mlp_width=8
    cfg.stage2.hidden_dim=32; cfg.stage2.lorentz_dim=8; cfg.stage2.encoder_heads=4; cfg.stage2.ref_images_total=4
    cfg.stage2.active_layers=('all',); cfg.stage2.train_trajectories=4; cfg.stage2.val_unseen_trajectories=3
    cfg.stage2.rollout_group_steps=2; cfg.stage2.candidates_per_context=3; cfg.stage2.epochs=2
    cfg.stage2.removal_min_k=1; cfg.stage2.removal_max_k=2; cfg.stage2.heldout_primitive_fraction=.15
    vision = CLIPVisionModel(CLIPVisionConfig(hidden_size=24,intermediate_size=8,num_hidden_layers=3,
                           num_attention_heads=4,image_size=16,patch_size=4,hidden_act='quick_gelu')).eval()
    masks = torch.tensor([[1]*8+[0]*4,[0]*4+[1]*8],dtype=torch.bool)
    dictionary = ProgressiveSharedDictionary([LayerSharedRWDictionary(i,torch.randn(12,24)*.1,torch.randn(12)*.1,
                torch.randn(12,24)*.1,torch.zeros(2,24),masks,['cars','mnist'],native_width=8) for i in range(3)],
                ['cars','mnist'],native_width=8)
    dictionary.requires_grad_(False); vision.requires_grad_(False)
    # Hooks must restore native model, and the source layer read must be causal.
    layers=encoder_layers(vision); originals=[l.mlp for l in layers]
    rows={i:masks[0].float().clone() for i in range(3)}; rows[0][0]=0
    pixel=torch.randn(1,3,16,16)
    with bind_nodes(vision,dictionary,rows=rows) as bound: base=capture_inputs(bound,pixel,[0,1])
    changed=dict(rows); changed[0]=rows[0].clone(); changed[0][0]=.9
    with bind_nodes(vision,dictionary,rows=changed) as bound: after=capture_inputs(bound,pixel,[0,1])
    assert torch.equal(base[0],after[0]) and not torch.equal(base[1],after[1])
    assert all(l.mlp is orig for l,orig in zip(layers,originals))
    toy_bundle=SimpleNamespace(base_vision=vision,image_processor=SimpleNamespace(to_dict=lambda:{'toy':True}))
    images={t:[(torch.randn(3,16,16),0) for _ in range(48)] for t in ('cars','mnist')}
    from . import train,data
    with tempfile.TemporaryDirectory() as td:
        cfg.registry.work_dir=td; cp=Path(td)/'dict.pt'; dictionary.save_checkpoint(cp); cfg.stage2.dictionary_ckpt=str(cp)
        # Native forward and all optimization/export functions are real; only datasets/checkpoint loader are fixtures.
        with patch.object(torch.cuda,'is_available',return_value=False),patch.object(train,'load_frozen_base_bundle',return_value=toy_bundle),patch.object(data,'load_hf_task_splits',side_effect=lambda t,*a:(images[t],None,None)),contextlib.redirect_stdout(io.StringIO()):
            result=train.run(cfg,target_nodes=4,eval_target_nodes=6,batch_contexts=2,encode_chunk=3,run_tag='selftest')
            report=json.loads(Path(result['report']).read_text())
            ds=data.load_or_build(cfg,dictionary,toy_bundle,torch.device('cpu'),4,6)
        assert report['epochs'][0]['epoch']==0 and len(report['epochs'])==3
        assert report['split_isolation']['heldout_receivers_in_train']==0
        assert report['best_validation']['coverage']['nonzero_sources']>0
        assert 'physical_prior_kl' in report['best_validation']['all']
        assert 'kl_reduction_vs_physical_prior' in report['best_validation']['all']
        assert 'physical_prior_recall@1' in report['best_validation']['all']
        assert report['ec_status']=='not_run'
        assert all(r['source_layer']<r['target_layer'] for r in ds['train']+ds['val'])
        assert all(r['receiver_pre'].shape[-1]==17 and r['source_activation'].shape[-1]==17 for r in ds['train'])
        assert all(not r['source_heldout'].any() and not r['target_heldout'].any() for r in ds['train'])
        bank=torch.load(result['coordinates'],map_location='cpu',weights_only=False)['bank']
        assert sum(len(v['dict_ids']) for v in bank.values())==36
        out=region(result['coordinates'],0,0,top_k=4)
        assert len(out)==4 and all((p['layer'],p['dict_id'])!=('B1',0) for p in out)
    return {'no_activation_bypass':True,'deterministic_physical_multiplier':True,'lorentz_coordinates':True,'full_197_token_states':True,'real_node_permutation_equivariance':True,
            'zero_edge_rows_excluded':True,'encoder_and_directed_geometry_gradients':True,
            'native_write_rms_formula':True,'strictly_downstream_real_clip_hooks':True,
            'tiny_clip_cache_train_export_region':True}
