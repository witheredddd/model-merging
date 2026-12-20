"""Synthetic contract tests. Run on CPU without real CLIP or checkpoints."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .core import Observation, FunctionalModel, native_effect, ln_effect, metrics, train_objective
from .data import NativeData, Partition, screen_active, atom_splits, choose_rows, train_episode, eval_plan


def fake_data(*, families=False):
    rng=np.random.default_rng(7)
    gen=torch.Generator().manual_seed(7)
    d,t,k=16,7,(36 if families else 24)
    r=torch.randn(k,d,generator=gen)*0.15
    b=torch.randn(k,generator=gen)*0.1
    w=torch.randn(k,d,generator=gen)*0.15
    kind=np.repeat(np.arange(3),k//3)
    family=np.arange(k)%4
    if families:
        # Known similar-function families; these labels NEVER enter training.
        pr=torch.randn(4,d,generator=gen)*0.15
        pw=torch.randn(4,d,generator=gen)*0.15
        pb=torch.randn(4,generator=gen)*0.1
        r=pr[family]+r*0.14
        w=pw[family]+w*0.14
        b=pb[family]+b*0.14
    membership=np.stack([kind!=2,kind!=1])
    # Negative and zero LayerNorm weights are intentional for the interface test.
    lw=torch.linspace(-0.8,1.2,d); lw[0]=0
    lb=torch.randn(d,generator=gen)*0.1
    parts={}
    for j,s in enumerate(("train","val_ctx","val_qry","test_ctx","test_qry")):
        n=24
        h=torch.randn(2*n,t,d,generator=gen)
        env=np.repeat(np.arange(2),n)
        active_gate=(membership[env]).astype(np.float32)
        a=F.linear(h,r,b)
        eff=(a*torch.sigmoid(1.702*a))*torch.from_numpy(active_gate)[:,None,:]
        full=torch.randn(2*n,t,d,generator=gen)+F.linear(eff,w.T)
        parts[s]=Partition(h,full,env,np.tile(np.arange(j*n,(j+1)*n),2))
    data=NativeData(parts,r,b,w,membership,np.arange(k),kind,lw,lb,1e-5,0.001,{"synthetic":True, "synthetic_family_ids":family.tolist() if families else None})
    for s in parts:
        screen_active(data,s,3,5)
        assert not data.parts[s].active[~membership[data.parts[s].env]].any()
    return data,rng


def run_selftest():
    torch.manual_seed(11)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    data,rng=fake_data()
    splits,_=atom_splits(data,6,13)
    ids=splits["train"][:4]
    a,b,q=train_episode(data,ids,2,2,rng)
    # Same physical image cannot appear twice even if both expert states exist.
    for atom in ids:
        rows=choose_rows(data.parts["train"],atom,6,rng)
        assert len(set(data.parts["train"].image[rows]))==6
    plan=eval_plan(data,splits["unseen"],"test",2,2,9)
    assert len(plan["atoms"])>0 and not plan["skipped_atoms"]
    model=FunctionalModel(data.ln_weight,data.ln_bias,data.ln_eps,tokens=7,width=32,
                          sphere_dim=64,decoder_width=32,heads=4)
    model.eval()
    with torch.no_grad():
        z=model.encoder(a)
        assert z.shape==(4,64)
        assert torch.allclose(z.norm(dim=1),torch.ones(4),atol=1e-6)
        assert torch.allclose(z,model.encoder(a[:,[1,0]]),atol=2e-6)
        assert torch.allclose(z[:1],model.encoder(a[:1]),atol=2e-6)
        idx=torch.tensor(ids)
        eff=native_effect(q.h[:,0],data.r[idx],data.b[idx],data.w[idx])
        oracle=ln_effect(q.background[:,0],eff,data.ln_weight,data.ln_bias,data.ln_eps)
        assert float(metrics(oracle,q.delta[:,0])["rel"].max())<1e-7
        assert float((metrics(torch.zeros_like(q.delta),q.delta)["rel"]-1).abs().max())<1e-6
        # Same read, orthogonal writes: provably exact 2->1 despite orthogonality.
        h=torch.randn(1,7,16)
        rr=data.r[:1]; bb=data.b[:1]
        w1=torch.eye(16)[0:1]; w2=torch.eye(16)[1:2]
        assert float((w1*w2).sum())==0.0
        e1=native_effect(h,rr,bb,w1); e2=native_effect(h,rr,bb,w2)
        merged=native_effect(h,rr,bb,w1+w2)
        assert torch.allclose(e1+e2,merged,atol=1e-7)
        assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    opt.zero_grad(set_to_none=True)
    loss,detail=train_objective(model,a,b,q)
    loss.backward()
    assert torch.isfinite(loss)
    for module in (model.encoder,model.observer):
        grads=[p.grad for p in module.parameters() if p.grad is not None]
        assert len(grads)>0 and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads)>0
    opt.step()
    # Real dimensional token contract, small width to limit CPU work.
    m=FunctionalModel(torch.ones(768),torch.zeros(768),1e-5,tokens=197,width=32,
                      sphere_dim=64,decoder_width=32)
    with torch.no_grad():
        h=torch.randn(1,2,197,768)
        o=Observation(h,torch.randn_like(h),torch.randn_like(h)*.01)
        zz=m.encoder(o)
        dd=m.observer(zz,o.h,o.background)
        assert zz.shape==(1,64) and dd.shape==(1,2,197,768)
    # Full training/evaluation/export smoke test on a tiny native synthetic dictionary.
    # It verifies the plumbing, not the real B10 accuracy or geometry.
    import tempfile, json
    from argparse import Namespace
    from pathlib import Path
    from .train import run
    with tempfile.TemporaryDirectory() as tmp:
        args=Namespace(seed=13,device="cpu",work_dir=tmp,output=str(Path(tmp)/"f1"),
                       layer=10,context=2,query=2,export_context=4,
                       width=32,decoder_width=32,delta_gain=32., lr=3e-4,
                       epochs=2,batch=4,consistency=.05,eval_per_kind=2,eval_every=1,
                       screen_images=4,screen_atoms=8,retrieval_per_kind=1,retrieval_candidates=2)
        data.provenance["dictionary_ckpt"]="synthetic"
        where=run(args,synthetic_data=data)
        report=json.loads((where/"report.json").read_text())
        assert report["functional_coordinate_export"]["exported"]==len(data.atom_ids)
        assert report["test"]["unseen"]["evaluated"]>0
        assert len(report["native_substitution"]["records"])>0
        assert set(report["train_visits"].values())=={2}
        assert (where/"best.pt").exists() and (where/"functional_coordinates.pt").exists()
    print({"status":"PASS", "scope":"synthetic shape, exact LN, membership, physical-image disjointness, "
          "same-read orthogonal-write merge, context permutation, batch invariance, backward, full 197-token shape",
          "one_step_loss":float(loss.detach())})
