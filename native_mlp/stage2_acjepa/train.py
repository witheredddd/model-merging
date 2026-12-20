"""Train one-step AC-JEPA with one teacher-forced latent-state L1 loss."""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
import torch
from torch.nn import functional as F

from ..common.model_io import load_frozen_base_bundle
from ..common.native_ops import atomic_torch_save, atomic_write_json, configure_precision
from ..stage1_dictionary.dictionary import ProgressiveSharedDictionary
from ..stage2_jepa.model import lorentz_pairwise_distance, lorentz_origin_radius, lorentz_log_origin
from ..common.native_ops import quick_gelu_exact
from .model import ActionJEPA
from .data import load_or_build


class PredictionStats:
    """Centered R² and candidate-centered functional differences, not after-state scores."""
    def __init__(self):
        self.n = 0
        self.sse = self.yy = self.pp = self.absolute = 0.0
        self.within_y = self.within_pred = self.within_err = 0.0
        self.ysum = self.psum = None

    def add(self, prediction, target):
        y = target.detach().double().reshape(len(target),-1)
        p = prediction.detach().double().reshape_as(y)
        self.n += len(y)
        self.sse += float((p-y).square().sum())
        self.yy += float(y.square().sum())
        self.pp += float(p.square().sum())
        self.absolute += float((p-y).abs().sum()/y.shape[1])
        ys, ps = y.sum(0).cpu(), p.sum(0).cpu()
        self.ysum = ys if self.ysum is None else self.ysum+ys
        self.psum = ps if self.psum is None else self.psum+ps
        yc, pc = y-y.mean(0), p-p.mean(0)
        self.within_y += float(yc.square().sum())
        self.within_pred += float(pc.square().sum())
        self.within_err += float((pc-yc).square().sum())

    def report(self):
        if not self.n:
            return {"n":0}
        ty = max(0.0,self.yy-float(self.ysum.square().sum())/self.n)
        tp = max(0.0,self.pp-float(self.psum.square().sum())/self.n)
        return {
            "n": self.n,
            "mae_per_feature": self.absolute/self.n,
            "r2_vs_mean": 1-self.sse/ty if ty>0 else None,
            "r2_vs_zero": 1-self.sse/self.yy if self.yy>0 else None,
            "pred_target_variance_ratio": tp/ty if ty>0 else None,
            "within_context_r2": 1-self.within_err/self.within_y if self.within_y>0 else None,
            "within_context_variance_ratio": self.within_pred/self.within_y if self.within_y>0 else None,
        }


def _encode_action(model, dictionary, ref, ell, candidate_ids, device):
    dl = dictionary.layers[ell]
    ids = candidate_ids.to(device)
    return model.encoder(
        ref[ell], dl.r.detach().index_select(0,ids),
        dl.b1.detach().index_select(0,ids), dl.w.detach().index_select(0,ids),
    )


def _predict(model, dictionary, reference, record, device, layers):
    ell, obs = record["action_layer"],record["observation_layer"]
    z = _encode_action(model,dictionary,reference,ell,record["candidate_ids"],device)
    before = record["before"].to(device=device,dtype=torch.float32)
    source = record["source"].to(device=device,dtype=torch.float32)
    # Relative prediction horizon, NOT a task label or absolute layer ID.
    horizon = (obs-ell)/max(layers-1,1)
    result = model.predictor(source,before,z,record["gamma"],horizon)
    target_delta = record["delta"].to(device=device,dtype=torch.float32)
    return before,result["delta_normalized"],target_delta,z,result["token_attention"]


def _final_project(bundle, cls):
    vision = bundle.base_vision
    norm = getattr(vision,"post_layernorm",None)
    if norm is None and hasattr(vision,"vision_model"):
        norm = getattr(vision.vision_model,"post_layernorm",None)
    if norm is None:
        raise AttributeError("Cannot find frozen CLIP post_layernorm")
    projection = bundle.visual_projection_weight.to(cls.device)
    return F.normalize(F.linear(norm(cls),projection),dim=-1)


@torch.no_grad()
def evaluate(model, dictionary, reference, data, bundle, scale, device, num_layers):
    model.eval()
    stats = defaultdict(PredictionStats)
    heldout, final = PredictionStats(), PredictionStats()
    nearest_err = rand_err = 0.0
    nearest_n = 0
    attention_variations = []
    val_l1 = 0.0
    for rec in data:
        before,p_norm,y,z,attention = _predict(model,dictionary,reference,rec,device,num_layers)
        pred = p_norm*scale
        val_l1 += float((p_norm-y/scale).abs().mean())
        stats["all"].add(pred,y)
        a, b = rec["action_layer"],rec["observation_layer"]
        stats[f"action_B{a+1}"].add(pred,y)
        relation = "local" if a==b else ("final" if b==num_layers-1 else "downstream")
        stats[relation].add(pred,y)
        mask = rec["candidate_heldout"].to(device)
        if mask.any():
            heldout.add(pred[mask],y[mask])
        if b==num_layers-1:
            base = _final_project(bundle,before[0:1])
            projected_pred = _final_project(bundle,(before[None]+pred)[:,0])-base
            projected_true = _final_project(bundle,(before[None]+y)[:,0])-base
            final.add(projected_pred,projected_true)
        attention_variations.append(float(attention.std(dim=0,unbiased=False).mean()))
        # Functional substitution evidence, restricted to candidates actually
        # evaluated under this same held-out context (not global retrieval).
        if len(z)>1:
            d=lorentz_pairwise_distance(z,z,c=model.encoder.curvature)
            d.fill_diagonal_(torch.inf)
            nn=d.argmin(-1)
            yf=y.flatten(1)
            functional=(yf[:,None]-yf[None,:]).square().mean(dim=-1)
            nearest_err+=float(functional[torch.arange(len(z),device=device),nn].sum())
            rand_err+=float(functional.sum()/(len(z)-1))
            nearest_n+=len(z)

    return {
        "val_normalized_latent_l1": val_l1/len(data),
        "latent_changes":{k:v.report() for k,v in stats.items()},
        "heldout_action_changes":heldout.report(),
        "final_clip_512d_delta":final.report(),
        "candidate_token_attention_std":sum(attention_variations)/len(attention_variations),
        "within_context_replacement": {
            "n":nearest_n,
            "nearest_true_mse":nearest_err/nearest_n if nearest_n else None,
            "random_true_mse":rand_err/nearest_n if nearest_n else None,
            "nearest_over_random":nearest_err/rand_err if rand_err>0 else None,
        },
    }


@torch.no_grad()
def coordinate_bank(model,dictionary,reference,active,device):
    model.eval()
    bank={}
    geometry={}
    for ell in active:
        ids=dictionary.layers[ell].mask_matrix.any(dim=0).nonzero(as_tuple=True)[0]
        pieces=[_encode_action(model,dictionary,reference,ell,ch,device).cpu()
                for ch in ids.split(32)]
        if not pieces:
            continue
        z=torch.cat(pieces)
        bank[ell]={"dict_ids":ids.cpu(),"coords":z}
        # Small deterministic subset for geometry summary; dictionary coordinates all saved.
        sub=z[:min(512,len(z))].double()
        radius=lorentz_origin_radius(sub,c=model.encoder.curvature)
        tan=lorentz_log_origin(sub,c=model.encoder.curvature)
        eig=torch.linalg.svdvals(tan-tan.mean(0)).square()
        rank=float(eig.sum().square()/eig.square().sum().clamp_min(1e-20))
        ds=lorentz_pairwise_distance(sub,sub,c=model.encoder.curvature)
        vals=ds[torch.triu(torch.ones_like(ds,dtype=torch.bool),diagonal=1)]
        geometry[f"B{ell+1}"]={
            "total_atoms":len(z),"audited_atoms":len(sub),
            "radius_mean":float(radius.mean()),"radius_std":float(radius.std(unbiased=False)),
            "pair_distance_mean":float(vals.mean()) if vals.numel() else None,
            "pair_distance_std":float(vals.std(unbiased=False)) if vals.numel() else None,
            "tangent_participation_rank":rank,
        }
    return bank,geometry



def _save_training_curves(history, out_path):
    """Pure observability plotting; never raises to disrupt training."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep = [h["epoch"] for h in history]
        tr_l1 = [h["train_latent_l1"] for h in history]
        va_l1 = [h["validation"]["val_normalized_latent_l1"] for h in history]

        def _get(path):
            vals = []
            for h in history:
                cur = h["validation"]
                for k in path:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                vals.append(float("nan") if cur is None else float(cur))
            return vals

        r2_all = _get(["latent_changes", "all", "r2_vs_mean"])
        r2_wc = _get(["latent_changes", "all", "within_context_r2"])
        r2_final = _get(["final_clip_512d_delta", "r2_vs_mean"])
        vr_all = _get(["latent_changes", "all", "pred_target_variance_ratio"])
        vr_wc = _get(["latent_changes", "all", "within_context_variance_ratio"])
        attn_std = _get(["candidate_token_attention_std"])
        nn_rand = _get(["within_context_replacement", "nearest_over_random"])

        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f"Stage 2 AC-JEPA Training Curves ({out_path.stem})", fontsize=13)

        ax = axes[0, 0]
        ax.plot(ep, tr_l1, marker="o", ms=3.5, label="train_latent_l1")
        ax.plot(ep, va_l1, marker="s", ms=3.5, label="val_normalized_latent_l1")
        ax.set_title("Normalized Latent Delta L1 Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L1 / scale")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[0, 1]
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, label="mean baseline (0)")
        ax.plot(ep, r2_all, marker="o", ms=3.5, label="r2_vs_mean (all)")
        ax.plot(ep, r2_wc, marker="^", ms=3.5, label="within_context_r2 (all)")
        ax.plot(ep, r2_final, marker="s", ms=3.5, label="final_clip_512d_delta r2")
        ax.set_title("Validation R² (Delta Prediction)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("R²")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[1, 0]
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, label="ideal ratio (1.0)")
        ax.plot(ep, vr_all, marker="o", ms=3.5, label="pred/target var ratio")
        ax.plot(ep, vr_wc, marker="^", ms=3.5, label="within_context var ratio")
        ax.set_title("Prediction / Target Variance Ratio (η)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Var(pred) / Var(target)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax = axes[1, 1]
        ax.plot(ep, attn_std, marker="o", ms=3.5, color="tab:blue", label="candidate_token_attn_std")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Token attention std across cand", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.axhline(1.0, color="tab:red", linestyle=":", linewidth=1.0, label="random baseline (1.0)")
        ax2.plot(ep, nn_rand, marker="s", ms=3.5, color="tab:red", label="nearest_over_random")
        ax2.set_ylabel("Nearest / Random true MSE", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        ax.set_title("Candidate Selectivity & Local Replacement")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"[acjepa-plot] warning: failed to save curve plot: {exc}", flush=True)



@torch.no_grad()
def _compute_train_amp_scale(dictionary, reference, train, device):
    """Single global train-only mean of (ar * wr_rms) over unique train candidate atoms."""
    by_layer = defaultdict(set)
    for rec in train:
        ell = int(rec["action_layer"])
        for uid in rec["candidate_ids"].tolist():
            by_layer[ell].add(int(uid))
    total = 0.0
    count = 0
    for ell, uids in sorted(by_layer.items()):
        ids = torch.tensor(sorted(uids), dtype=torch.long, device=device)
        dl = dictionary.layers[ell]
        for ch in ids.split(128):
            r = dl.r.detach().index_select(0, ch).float()
            b1 = dl.b1.detach().index_select(0, ch).float()
            w = dl.w.detach().index_select(0, ch).float()
            a = quick_gelu_exact(torch.einsum("mtd,kd->kmt", reference[ell], r) + b1[:, None, None])
            ar = a.square().mean(dim=(1, 2)).add(1e-12).sqrt()
            wr_rms = w.square().mean(dim=-1).add(1e-12).sqrt()
            total += float((ar * wr_rms).double().sum())
            count += int(ch.numel())
    if count == 0 or not total > 0:
        raise RuntimeError("Invalid train amplitude scale")
    return total / count


def run(cfg, *, blocks=2, temperature=1., batch_contexts=4, energy_mode='mult', run_tag=None):
    if cfg.stage2.epochs<1 or batch_contexts<1 or blocks<1:
        raise ValueError("epochs, blocks and batch_contexts must be positive")
    configure_precision(disable_tf32=cfg.stage0.disable_tf32,seed=cfg.stage2.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=cfg.resolve_stage1_dictionary_ckpt()
    dictionary=ProgressiveSharedDictionary.load_checkpoint(ckpt,map_location=device)
    if tuple(dictionary.registered_tasks) != tuple(cfg.stage1.task_order):
        raise RuntimeError("Stage 1 dictionary task order does not match --task-order")
    for p in dictionary.parameters():
        p.requires_grad_(False)
    dictionary.eval()
    bundle=load_frozen_base_bundle(cfg,tasks=dictionary.registered_tasks,device=device)
    for p in bundle.base_vision.parameters():
        p.requires_grad_(False)
    bundle.base_vision.eval()
    ds=load_or_build(cfg,dictionary,bundle,device)
    train,val,scale=ds["train"],ds["val"],ds["scale"]
    reference={ell:h.to(device=device,dtype=torch.float32) for ell,h in ds["reference"].items()}
    amp_scale = _compute_train_amp_scale(dictionary, reference, train, device) if energy_mode == "mult" else 1.0
    print(f"[acjepa-cfg] energy_mode={energy_mode} amp_scale={amp_scale:.6e} run_tag={run_tag}", flush=True)
    model_config=dict(d_model=cfg.d_model,num_tokens=cfg.num_tokens,
                      hidden_dim=cfg.stage2.hidden_dim,lorentz_dim=cfg.stage2.lorentz_dim,
                      heads=cfg.stage2.encoder_heads, blocks=blocks,
                      curvature=cfg.stage2.curvature,max_norm=cfg.stage2.max_tangent_norm,
                      temperature=temperature,energy_mode=energy_mode,amp_scale=amp_scale)
    model=ActionJEPA(**model_config).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.stage2.lr,weight_decay=cfg.stage2.weight_decay)
    rng=random.Random(cfg.stage2.seed)
    history=[]
    best_loss=float("inf")
    best=None
    curve_name = f"stage2_acjepa_{run_tag}_training_curves.png" if run_tag else "stage2_acjepa_training_curves.png"
    curve_path = cfg.reports_path / curve_name
    ep0_val = evaluate(model,dictionary,reference,val,bundle,scale,device,cfg.num_layers)
    _, ep0_geometry = coordinate_bank(model,dictionary,reference,ds["active_layers"],device)
    print(json.dumps({"epoch":0,"elapsed_sec":0.0,"train_latent_l1":None,"validation":ep0_val},ensure_ascii=False),flush=True)
    for epoch in range(1,cfg.stage2.epochs+1):
        t0=time.time()
        model.train()
        order=list(range(len(train)))
        rng.shuffle(order)
        total=0.
        for start in range(0,len(order),batch_contexts):
            group=order[start:start+batch_contexts]
            opt.zero_grad(set_to_none=True)
            for i in group:
                _,pred,y,_,_=_predict(model,dictionary,reference,train[i],device,cfg.num_layers)
                # L1 in frozen teacher latent-state space:
                # |(state_before + scale*pred) - state_after| / scale
                # is exactly |pred - real_delta/scale| in real arithmetic.
                loss=(pred-y/scale).abs().mean()
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite latent prediction loss")
                total+=float(loss.detach())
                (loss/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        result=evaluate(model,dictionary,reference,val,bundle,scale,device,cfg.num_layers)
        entry={"epoch":epoch,"elapsed_sec":round(time.time()-t0,2),"train_latent_l1":total/len(train),"validation":result}
        history.append(entry)
        print(json.dumps(entry,ensure_ascii=False),flush=True)
        _save_training_curves(history, curve_path)
        score=result["val_normalized_latent_l1"]
        if score<best_loss:
            best_loss=score
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best)
    final=evaluate(model,dictionary,reference,val,bundle,scale,device,cfg.num_layers)
    bank,geometry=coordinate_bank(model,dictionary,reference,ds["active_layers"],device)
    tag="_".join(f"B{ell+1}" for ell in ds["active_layers"])
    tasks="_".join(dictionary.registered_tasks)
    stem=f"stage2_acjepa_{run_tag}_{tasks}_{tag}" if run_tag else f"stage2_acjepa_{tasks}_{tag}"
    path=cfg.checkpoints_path/f"{stem}.pt"
    coords=cfg.checkpoints_path/f"{stem}_coords.pt"
    report_path=cfg.reports_path/f"{stem}.json"
    atomic_torch_save(path,{"format":"acjepa_state_v1","state_dict":best,
                            "model_config":model_config,"scale":scale,
                            "dictionary_checkpoint":str(ckpt),"dataset_meta":ds["meta"],
                            "active_layers":ds["active_layers"]})
    atomic_torch_save(coords,{"format":"acjepa_coords_v1","bank":bank,
                              "dictionary_checkpoint":str(ckpt),"model_checkpoint":str(path)})
    report={"architecture":"one_step_action_conditioned_JEPA","energy_mode":energy_mode,"amp_scale":amp_scale,"run_tag":run_tag,"epoch_0_validation":ep0_val,"epoch_0_geometry":ep0_geometry,"checkpoint":str(path),
            "coordinates":str(coords),"dataset_cache":ds["cache_path"],"train_contexts":len(train),
            "validation_contexts":len(val),"scale":scale,"split_isolation":ds["isolation"],
            "best_validation":final,"geometry":geometry,"epochs":history,
            "ec_status":"not_run","legacy_audit_compatible":False}
    _save_training_curves(history, curve_path)
    report["training_curves_png"]=str(curve_path)
    atomic_write_json(report_path,report)
    return report
