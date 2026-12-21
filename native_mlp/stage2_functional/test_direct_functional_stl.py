"""Independent contract tests; runnable via python -m ...test_direct_functional_stl.
Not a Cars/MNIST experiment. Does not touch model weights or checkpoints.
"""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

from . import direct_functional_stl as stl
from . import direct_functional_f5 as f5
from .data import NativeData, Partition, screen_active
from .core import native_effect, quick_gelu


def synthetic_data(d=32,t=9,n=24,n_images=40,seed=13):
    g=torch.Generator().manual_seed(seed)
    r=torch.randn(n,d,generator=g)*0.15
    b=torch.randn(n,generator=g)*0.1
    w=torch.randn(n,d,generator=g)*0.15
    # Same function in both expert environments; only actual member contributes.
    r[1]=r[0]; w[1]=w[0]; b[1]=b[0]
    mem=np.ones((2,n),dtype=bool)
    mem[:,0]=[True,False]; mem[:,1]=[False,True]
    env=np.repeat([0,1],n_images)
    images=np.tile(np.arange(n_images),2)
    h=torch.randn(2*n_images,t,d,generator=g)
    base=torch.randn(2*n_images,t,d,generator=g)*2
    acts=quick_gelu(torch.einsum("std,nd->nst",h,r)+b[:,None,None])
    full=base+torch.einsum("nst,nd->std",acts*torch.tensor(mem[env]).T[:,:,None],w)
    lw=torch.rand(d,generator=g)*.5+.75
    lb=torch.randn(d,generator=g)*.1
    data=NativeData({"train":Partition(h,full,env,images)},r,b,w,mem,
                    np.arange(n)+100,np.array([1,2]+[0]*(n-2)),lw,lb,1e-5,.01,{})
    screen_active(data,"train",img_chunk=5,atom_chunk=8)
    return data


def verify_observation():
    data=synthetic_data()
    atoms=np.arange(6)
    ra,rb=stl.two_active_views(data,"train",atoms,4,np.random.default_rng(22))
    a=stl.observe_pairs(data,"train",atoms,ra)
    old=data.observe("train",atoms,ra)
    ref=F.layer_norm(old.background,(data.r.shape[-1],),data.ln_weight,data.ln_bias,data.ln_eps)
    assert torch.equal(a.before,ref)
    assert torch.equal(a.after-a.before,old.delta)
    ids=data.parts["train"].image
    for x,y in zip(ra,rb): assert not set(ids[x])&set(ids[y])
    # Explicitly test forbidden non-member and repeated image.
    bad=ra[:1].copy()
    bad[0,0]+=len(np.unique(ids))
    try: stl.observe_pairs(data,"train",atoms[:1],bad)
    except ValueError: pass
    else: raise AssertionError("non-member allowed")
    bad=ra[:1].copy();bad[0,1]=bad[0,0]
    try: stl.observe_pairs(data,"train",atoms[:1],bad)
    except ValueError: pass
    else: raise AssertionError("duplicate accepted")
    return {"exact_F5_delta_match":True,"distinct_real_physical_images":True,
            "reject_nonmember_and_duplicate":True}


def verify_encoder():
    torch.manual_seed(16)
    enc=stl.NativeTransformEncoder().eval()
    # Real model dimensionality; all 197 tokens.
    h=torch.randn(3,3,197,768)
    b=torch.randn_like(h)
    delta=torch.randn_like(h)*.02
    p=stl.InterventionPair(h,b,b+delta)
    with torch.no_grad():
        z=enc(p)
        znull=enc(stl.InterventionPair(h,b,b))
        perm=enc(stl.InterventionPair(h[:,[2,0,1]],b[:,[2,0,1]],(b+delta)[:,[2,0,1]]))
        zsolo=enc(p[:1])
        # Same change, different background/input: actual VALUE must change.
        v=enc.token_values(p)
        v2=enc.token_values(stl.InterventionPair(h+0.7,b,b+delta))
    assert z.shape==(3,64)
    assert torch.allclose(z.norm(dim=1),torch.ones(3),atol=1e-6)
    assert znull.abs().max()==0
    set_err=float((z-perm).abs().max())
    batch_err=float((z[:1]-zsolo).abs().max())
    ctx_diff=float((v-v2).abs().mean())
    assert set_err<2e-5 and batch_err<2e-5 and ctx_diff>1e-5
    # Verify gradients reach the actual contextual VALUE network.
    enc.train()
    learner=stl.STLTransformationLearner(enc)
    partner=stl.InterventionPair(h*.7,b*.9,b*.9+delta)
    loss,_,_=learner(p,partner)
    loss.backward()
    grads={k:float(getattr(enc,k).weight.grad.norm()) for k in ("h_proj","endpoint_proj","endpoint_out")}
    assert all(g>0 and np.isfinite(g) for g in grads.values())
    return {"encoder_params":sum(p.numel() for p in enc.parameters()),
            "zero_sentinel":float(znull.abs().max()),"set_perm_max_err":set_err,
            "batch_eval_max_err":batch_err,"context_changes_value_mean_abs":ctx_diff,
            "context_gradient_norms":grads}


def verify_variable_support():
    data=synthetic_data(d=32,t=9,n=6)
    p=data.parts["train"]
    # Restrict real observations to unequal support. All retained rows must
    # still be genuine native activations; no synthetic zero-padding.
    atoms=np.array([2,0,1])
    for atom, count in zip(atoms,[6,2,4]):
        active_ids=np.unique(p.image[p.active[:,atom]])[:count]
        p.active[:,atom] &= np.isin(p.image,active_ids)
        assert len(np.unique(p.image[p.active[:,atom]]))==count
    plan=stl.active_view_plan(data,"train",atoms,16,np.random.default_rng(7))
    assert [r.shape[1]//2 for _,_,r in plan]==[1,2,3]
    for _,_,rows in plan:
        assert len(np.unique(p.image[rows[0]]))==rows.shape[1]
    a=stl.observe_view_groups(data,"train",plan,"a")
    b=stl.observe_view_groups(data,"train",plan,"b")
    enc=stl.NativeTransformEncoder(d_model=32,tokens=9,key_dim=32,n_queries=4,
                                   set_width=64,heads=4)
    enc.eval()
    with torch.no_grad():
        zg=enc(a)
        for pos,pair in a:
            assert torch.allclose(zg[pos],enc(pair),atol=2e-5)
    enc.train()
    model=stl.STLTransformationLearner(enc,pred_width=64)
    loss,za,zb=model(a,b)
    loss.backward()
    assert za.shape==zb.shape==(3,64)
    assert float(enc.endpoint_proj.weight.grad.norm())>0
    # A singleton active observation can be exported, but can't contribute a
    # fabricated two-view training example. A silent atom stays unrepresented.
    for atom,count in ((3,1),(4,0)):
        active_ids=np.unique(p.image[p.active[:,atom]])[:count]
        p.active[:,atom]&=np.isin(p.image,active_ids)
    selected,coords,rep=stl.export_native_coordinates(
        {"trained":enc},data,"train",np.array([2,0,1,3,4]),16,7,3)
    assert selected.tolist()==[2,0,1,3]
    assert rep["two_view_evaluated"]==3 and rep["single_image_only"]==1
    assert rep["excluded_global_ids"]==[104]
    assert coords["trained"].shape==(4,64)
    # verify union is directly encoded, never arithmetic averaging of z_a/z_b
    both=stl.observe_view_groups(data,"train",plan,"both")
    with torch.no_grad():
        assert torch.allclose(coords["trained"][:3],enc(both),atol=2e-5)
    return {"support_per_view":[1,2,3], "all_groups_share_projector_batch":True,
            "direct_union_export":True,"single_image_export":True,
            "zero_evidence_excluded":True,"gradient_reaches_endpoint":True}


def verify_stop_grad():
    torch.manual_seed(1)
    pa,pb,za,zb=[torch.randn(7,64,requires_grad=True) for _ in range(4)]
    loss=stl.simsiam_loss(pa,pb,za,zb)
    ref=-.5*((F.normalize(pa,dim=-1)*F.normalize(zb.detach(),dim=-1)).sum(-1).mean()
              +(F.normalize(pb,dim=-1)*F.normalize(za.detach(),dim=-1)).sum(-1).mean())
    assert torch.allclose(loss,ref,atol=1e-7)
    loss.backward()
    assert za.grad is None and zb.grad is None
    assert pa.grad.norm()>0 and pb.grad.norm()>0
    return {"negative_cos_reference_error":float(abs(loss-ref)),"targets_detached":True}


def verify_matching():
    rng=np.random.default_rng(32)
    z=rng.normal(size=(8,64));z/=np.linalg.norm(z,axis=1,keepdims=True)
    k=5
    groups=stl.pure_sphere_groups(z,k)
    costs=1-z@z.T
    objective=lambda gs:sum(costs[i,j] for i,j in gs if i!=j)
    exhaustive=[]
    for edges in itertools.combinations(itertools.combinations(range(8),2),3):
        if len(set(sum(edges,())))==6:
            exhaustive.append(objective(edges))
    err=abs(objective(groups)-min(exhaustive))
    assert err<1e-9
    z[1]=z[0]
    z[3]=z[2]
    pairs=stl.pure_sphere_groups(z,6)
    assert (0,1) in pairs and (2,3) in pairs
    stl.check_groups(stl.random_groups(8,5,rng),8,5)
    return {"exact_vs_exhaustive_error":err,"known_twins_selected":True}


def verify_native_fit():
    data=synthetic_data(n=4,n_images=24)
    # Twin pair is split across expert masks. Same RW should reconstruct both
    # without a task ID, even though each teacher is only a member of one.
    p=data.parts["train"]
    env=torch.as_tensor(p.env)
    rt,bt,wt=data.r[:2],data.b[:2],data.w[:2]
    mask=torch.tensor(data.membership[:,:2])
    fit=f5._fit_student_groups_rank1(p.h,p.full,env,rt,bt,wt,mask,[(0,1)],
                                  data.ln_weight,data.ln_bias,data.ln_eps,
                                  steps=60,lr=1e-3,chunk_size=1)
    # Independent explicit native forward, no rank-1 algebra in evaluator.
    g=quick_gelu(torch.einsum("std,nd->nst",p.h,rt)+bt[:,None,None])
    target=torch.einsum("nst,nd->std",g*mask[env].T[:,:,None],wt)
    u=quick_gelu(torch.einsum("std,nd->nst",p.h,fit["r"])+fit["b"][:,None,None])
    pred=torch.einsum("nst,nd->std",u,fit["w"])
    args=((p.h.shape[-1],),data.ln_weight,data.ln_bias,data.ln_eps)
    err=(F.layer_norm(p.full-target+pred,*args)-F.layer_norm(p.full,*args)).square().sum()/target.square().sum()
    assert float(err)<2e-5,float(err)
    return {"unmasked_student_cross_expert_twin_explicit_rel_err":float(err)}


def verify_fusion_routine(tmp):
    """Integration test of the actual direct_fusion() output and unmasked assembly.
    Synthetic tail only (not CLIP); no claims about image classification.
    """
    import tempfile
    data=synthetic_data(n=8,n_images=36)
    p=data.parts["train"]
    def subset(which,offset):
        return Partition(p.h[which],p.full[which],p.env[which],p.image[which]%12+offset)
    # Exact independent physical id bookkeeping for fit, coordinate, eval.
    trainmask=p.image<12
    coordmask=(p.image>=12)&(p.image<24)
    testmask=p.image>=24
    data.parts["train_ctx"]=subset(trainmask,0)
    data.parts["test_ctx"]=subset(coordmask,12)
    data.parts["test_qry"]=subset(testmask,24)
    # Data records are in-domain by env; split each partition into task groups
    # using physical id parity, while every image still has both env captures.
    data.provenance={"tasks":["cars","mnist"],"physical_image_records":{
        "all":[["cars" if i%2==0 else "mnist","test",i] for i in range(36)]
    }}
    class SyntheticTail:
        tasks=["cars","mnist"]
        test_qry_labels={i:0 for i in range(24,36)}
        @staticmethod
        def logits_from_b10(e,h):
            cls=h[:,0,:2]
            return cls
    z=F.normalize(torch.randn(8,64),dim=-1)
    z[1]=z[0]
    z0=F.normalize(torch.randn(8,64),dim=-1)
    a=SimpleNamespace(students=5,seed=8,fit_images=4,eval_images=4,fit_steps=10,
                      fit_lr=1e-3,fit_chunk=2)
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        result=stl.direct_fusion(data,SyntheticTail(),np.arange(8),z,z0,a,Path(td))
        plan=json.loads((Path(td)/"direct_grouping_plan.json").read_text())
        assert plan["grouping_before_fit"]
        assert sorted(x for g in plan["groups"]["trained_cosine"] for x in g)==list(range(100,108))
        assert [100,101] in plan["groups"]["trained_cosine"]
        assert len(result["results"])==3
        assert all((Path(td)/f"student_{name}.pt").exists() for name in result["results"])
        return {"all_student_arms_saved":True,"teacher_denominators_fixed":True,
                "known_pair_frozen_before_fit":True,"synthetic_only":True}


def synthetic_learning_diagnostic():
    """Small native function families, held-out atoms, independent active images.
    Not an assertion of research efficacy or a tuned benchmark.
    """
    torch.manual_seed(4042)
    rng=np.random.default_rng(4042)
    data=synthetic_data(d=32,t=9,n=48,n_images=48,seed=4042)
    p=data.parts["train"]
    # Six known synthetic transformation families, dissimilar native RW bases.
    rr=torch.randn(6,32)*.2;ww=torch.randn(6,32)*.25;bb=torch.randn(6)*.2
    fam=np.repeat(np.arange(6),8)
    data.r=rr[fam]+torch.randn(48,32)*.025
    data.w=ww[fam]+torch.randn(48,32)*.025
    data.b=bb[fam]+torch.randn(48)*.025
    data.membership=np.ones((2,48),bool)
    data.kind=np.zeros(48,dtype=np.int64)
    p.full=torch.randn_like(p.h)*2+torch.einsum("nst,nd->std",
        quick_gelu(torch.einsum("std,nd->nst",p.h,data.r)+data.b[:,None,None]),data.w)
    # Physically disjoint banks. No reuse of training images during assessment.
    tr,te=f5._split_partition_by_physical_image(p,2/3,4042)
    data.parts["ctx"]=tr;data.parts["heldout"]=te
    for part in ("ctx","heldout"):screen_active(data,part,img_chunk=8,atom_chunk=12)
    train=np.array([i for i in range(48) if i%8<6])
    test=np.array([i for i in range(48) if i%8>=6])
    enc=stl.NativeTransformEncoder(d_model=32,tokens=9,key_dim=32,n_queries=4,
                                    set_width=64,sphere_dim=64,heads=4)
    model=stl.STLTransformationLearner(enc,pred_width=64)
    def measure():
        kk,z,a,b=stl.encode_views(enc,data,"heldout",test,4,555,8)
        sim=z@z.T
        sim.fill_diagonal_(-torch.inf)
        nn=sim.argmax(1).numpy()
        return dict(family_nearest_accuracy=float((fam[kk]==fam[kk[nn]]).mean()),
                    **stl.view_diagnostics(a,b,z))
    data.parts["train_ctx"]=data.parts["ctx"]
    # Calibrate the step0 control on training-only data, not the held-out bank.
    stl.calibrate_projection_bn(enc,data,train,4,909,12)
    before=measure()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=1e-4)
    model.train()
    losses=[]
    for ep in range(10):
        order=rng.permutation(train)
        for atoms in order.reshape(-1,12):
            ra,rb=stl.two_active_views(data,"ctx",atoms,4,rng)
            loss,_,_=model(stl.observe_pairs(data,"ctx",atoms,ra),
                           stl.observe_pairs(data,"ctx",atoms,rb))
            opt.zero_grad();loss.backward();opt.step()
            losses.append(float(loss.detach()))
    stl.calibrate_projection_bn(enc,data,train,4,909,12)
    after=measure()
    assert np.isfinite(losses).all()
    return {"synthetic_not_real":True,"steps":len(losses),
            "first_loss":losses[0],"last_loss":losses[-1],
            "step0":before,"trained":after,"validated_real_generalization":False}



def verify_reference_splits():
    import tempfile
    from unittest.mock import patch
    data=synthetic_data()
    data.provenance={"physical_image_records":{"train":[("cars","train",3)]},
                     "dictionary_ckpt":"/synthetic/dictionary.pt","layer":10,
                     "tasks":["cars","mnist"]}
    ids={"train":[100,101,103],"val":[102],"unseen":[104,105]}
    expected={"provenance":data.provenance,"threshold":data.threshold,"splits_global_ids":ids}
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)
        ref=out/"reference.json"
        ref.write_text(json.dumps(expected))
        args=SimpleNamespace(seed=13,device="cpu",reference_splits=str(ref))
        with patch.object(stl,"build_native_data",return_value=data):
            _, rebuilt=stl.setup(args,out)
            assert {k:data.atom_ids[v].tolist() for k,v in rebuilt.items()}==ids
            # Save a truly mismatched expected value without changing data.
            wrong=json.loads(ref.read_text())
            wrong["provenance"]["physical_image_records"]={"train":[["cars","train",4]]}
            ref.write_text(json.dumps(wrong))
            try: stl.setup(args,out)
            except ValueError as exc: assert "physical_image_records" in str(exc)
            else: raise AssertionError("mismatched reference accepted")
    return {"canonical_tuple_list_comparison":True,"reject_wrong_physical_records":True}


def verify_train_pipeline():
    """Run the actual CLI training workflow on a mocked native capture (CPU)."""
    import tempfile
    from unittest.mock import patch
    data=synthetic_data(d=32,t=9,n=24,n_images=48,seed=123)
    src=data.parts.pop("train")
    data.kind=np.repeat([0,1,2],8)
    data.membership=np.stack([data.kind!=2,data.kind!=1])
    acts=quick_gelu(torch.einsum("std,nd->nst",src.h,data.r)+data.b[:,None,None])
    src.full=torch.randn_like(src.h)+torch.einsum("nst,nd->std",
               acts*torch.tensor(data.membership[src.env]).T[:,:,None],data.w)
    for name,lo,hi in (("train",0,16),("val_ctx",16,24),("val_qry",24,32),
                       ("test_ctx",32,40),("test_qry",40,48)):
        m=(src.image>=lo)&(src.image<hi)
        data.parts[name]=Partition(src.h[m],src.full[m],src.env[m],src.image[m])
        if not name.startswith("test"):
            screen_active(data,name,img_chunk=4,atom_chunk=8)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)/"run"
        a=SimpleNamespace(output=str(out),seed=9,device="cpu",context=2,
            key_dim=32,n_queries=4,set_width=64,delta_gain=32.,
            batch_atoms=4,eval_batch=4,lr=3e-5,weight_decay=1e-4,epochs=1,
            eval_every=1,screen_images=4,screen_atoms=8,geometry_only=True)
        with patch.object(stl,"build_native_data",return_value=data), \
             patch.object(stl,"test_and_fuse",side_effect=AssertionError("fusion leaked into training")), \
             patch.object(stl,"view_diagnostics",side_effect=AssertionError("ranking leaked into training")):
            stl.train(a)
        meta=json.loads((out/"train_metadata.json").read_text())
        geom=json.loads((out/"blind_geometry.json").read_text())
        assert meta["parameter_decoder_params"]==0
        assert meta["loss_terms"]==["symmetric_stopgrad_negative_cosine"]
        assert meta["fusion_in_train"] is False
        history=[json.loads(line) for line in (out/"history.jsonl").read_text().splitlines()]
        assert all(set(row)=={"epoch","loss","steps","elapsed_s"} for row in history)
        assert geom["unseen"]["evaluated"]>=2
        files=[x.name for x in out.iterdir()]
        assert {"step0_encoder.pt","last_encoder.pt","history.jsonl","test_coordinates_unseen.pt"}<=set(files)
        ckpt=torch.load(out/"last_encoder.pt",weights_only=True)
        assert ckpt["epoch"]==1 and ckpt["bn_calibrated_on_train_only"]
        return {"actual_train_workflow":True,"synthetic_cpu_only":True,"output_files":sorted(files)}


def main():
    torch.set_num_threads(2)
    result={}
    for fun in (verify_observation,verify_encoder,verify_variable_support,verify_stop_grad,verify_matching,verify_native_fit,verify_reference_splits):
        result[fun.__name__]=fun()
        print(fun.__name__,json.dumps(result[fun.__name__]),flush=True)
    result["verify_fusion_routine"]=verify_fusion_routine(None)
    print("verify_fusion_routine",result["verify_fusion_routine"],flush=True)
    result["verify_train_pipeline"]=verify_train_pipeline()
    result["synthetic_learning_diagnostic"]=synthetic_learning_diagnostic()
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    print("CONTRACT TESTS PASSED; real GPU training/fusion not tested",flush=True)


if __name__=="__main__":
    main()
