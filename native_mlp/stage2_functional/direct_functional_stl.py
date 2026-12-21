"""Native intervention STL (transformation branch, Appendix A.2 / Eq.22).
Original F5 capture and native RW optimizer are imported unchanged.

No image augmentation, RW input to encoder, parameter decoder, atom-ID
classification, triplets, pairwise teacher Gram regression, or uniformity loss.
One normalized coordinate per atom. The SimSiam predictor exists only in training.
The direct fusion experiment uses cosine costs *only* to choose disjoint pairs
and singletons; the teacher's true native effects subsequently supervise RW.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import native_effect
from .data import NativeData, active_image_count, build_native_data, choose_rows, screen_active
from . import direct_functional_f5 as f5


@dataclass
class InterventionPair:
    """Both endpoints use the SAME frozen next-block LN and physical image."""
    h: torch.Tensor          # [B,C,T,D], unchanged native MLP input
    before: torch.Tensor     # LN(full - native atom contribution)
    after: torch.Tensor      # LN(full)

    def __getitem__(self, key):
        return InterventionPair(self.h[key], self.before[key], self.after[key])


@torch.no_grad()
def observe_pairs(data: NativeData, part: str, atoms, rows) -> InterventionPair:
    """No donor substitutions. Only native members genuinely active on the row."""
    p = data.parts[part]
    atoms, rows = np.asarray(atoms, dtype=np.int64), np.asarray(rows, dtype=np.int64)
    if rows.ndim != 2 or len(rows) != len(atoms):
        raise ValueError("expected [B,C] rows aligned with atoms")
    if p.active is None:
        raise ValueError("screen actual native responses before sampling")
    n, c = rows.shape
    if any(len(np.unique(p.image[rr])) != c for rr in rows):
        raise ValueError("duplicate physical images within atom context")
    rid, aid = rows.reshape(-1), np.repeat(atoms, c)
    if not data.membership[p.env[rid], aid].all() or not p.active[rid, aid].all():
        raise ValueError("non-member or silent atom in native context")
    # Partitions remain CPU-resident, as produced by build_native_data.
    ix = torch.from_numpy(rid)
    ai = torch.as_tensor(aid, device=data.device)
    h = p.h.index_select(0, ix).to(data.device, dtype=torch.float32)
    full = p.full.index_select(0, ix).to(data.device, dtype=torch.float32)
    effect = native_effect(h, data.r[ai], data.b[ai], data.w[ai])
    ln_args = ((h.shape[-1],), data.ln_weight, data.ln_bias, data.ln_eps)
    before = F.layer_norm(full - effect, *ln_args)
    after = F.layer_norm(full, *ln_args)
    # Recheck the actual signal, not a cached gate proxy.
    if ((after - before).flatten(1).norm(dim=1) < data.threshold).any():
        raise RuntimeError("screening/observation disagreement")
    shape = (n, c, *h.shape[1:])
    return InterventionPair(h.reshape(shape), before.reshape(shape), after.reshape(shape))


def two_active_views(data, part, atoms, context, rng):
    p = data.parts[part]
    selected = np.stack([choose_rows(p, int(a), 2 * context, rng) for a in atoms])
    for rr in selected:
        if len(np.unique(p.image[rr])) != 2 * context:
            raise RuntimeError("support and positive view share a physical image")
    return selected[:, :context], selected[:, context:]


def active_view_plan(data, part, atoms, max_context, rng):
    """Use available distinct active images, no padding or repeated images.
    Group by actual view length solely for vectorized attention. Order is
    restored before the shared projector/BN. At least two images are necessary
    for the two-view objective, not for defining a primitive.
    """
    p = data.parts[part]
    groups = {}
    for idx, atom in enumerate(atoms):
        count = min(max_context, active_image_count(p, int(atom)) // 2)
        if count < 1:
            raise ValueError(f"atom {atom} has fewer than two active physical images")
        rows = choose_rows(p, int(atom), 2 * count, rng)
        if len(np.unique(p.image[rows])) != 2 * count:
            raise RuntimeError("overlapping physical images")
        groups.setdefault(count, []).append((idx, int(atom), rows))
    return [(np.array([v[0] for v in group]),
             np.array([v[1] for v in group]),
             np.stack([v[2] for v in group]))
            for count, group in sorted(groups.items())]


def observe_view_groups(data, part, plan, view):
    out = []
    for positions, ids, rows in plan:
        c = rows.shape[1] // 2
        sl = {"a": slice(None, c), "b": slice(c, None), "both": slice(None)}[view]
        out.append((positions, observe_pairs(data, part, ids, rows[:, sl])))
    return out


class NativeTransformEncoder(nn.Module):
    """STL paired transformation representation + F5 Set Transformer pooling.

    Analogy to STL f_T(before,after): a shared nonlinear endpoint map, then a
    difference in its learned feature space. Context contributes to VALUES,
    not just token attention logits. All T tokens participate in attention.

    Two levels: within-image learned-query pooling, between-image SAB/PMA.
    The last projection follows the published SimSiam projector convention.
    Normalization is applied at the 64-D output, not to each raw modification.
    """
    def __init__(self, d_model=768, tokens=197, key_dim=128, n_queries=8,
                 set_width=256, sphere_dim=64, delta_gain=32.0, heads=8):
        super().__init__()
        if key_dim % heads or set_width % heads:
            raise ValueError("heads must divide key_dim and set_width")
        self.d_model, self.tokens = d_model, tokens
        self.key_dim, self.n_queries = key_dim, n_queries
        self.sphere_dim, self.delta_gain = sphere_dim, float(delta_gain)
        self.h_proj = nn.Linear(d_model, key_dim, bias=False)
        self.endpoint_proj = nn.Linear(d_model, key_dim, bias=True)
        self.position = nn.Parameter(torch.randn(1, tokens, key_dim) * 0.01)
        # Shared nonlinear f_T endpoint map: h and B are combined BEFORE nonlinearity.
        self.endpoint_out = nn.Linear(key_dim, key_dim, bias=False)
        self.tok_queries = nn.Parameter(torch.randn(1, n_queries, key_dim) / math.sqrt(key_dim))
        self.key_norm = f5.RMSNormNoBias(key_dim)
        self.token_pool = f5.BiasFreeMHA(key_dim, heads)
        self.img_proj = nn.Linear(n_queries * key_dim, set_width, bias=False)
        self.set_block = f5.BiasFreeSetBlock(set_width, heads=heads)
        self.set_pool = f5.BiasFreeSetPool(set_width, heads=heads)
        # Reimplemented from SimSiam's published projector topology:
        # two hidden Linear-BN-ReLU layers and final Linear-BN (affine=False).
        self.projector = nn.Sequential(
            nn.Linear(set_width, set_width, bias=False),
            nn.BatchNorm1d(set_width), nn.ReLU(),
            nn.Linear(set_width, set_width, bias=False),
            nn.BatchNorm1d(set_width), nn.ReLU(),
            nn.Linear(set_width, sphere_dim, bias=False),
            nn.BatchNorm1d(sphere_dim, affine=False),
        )

    def token_values(self, pair: InterventionPair):
        """Actual learned before/after difference. No analytic RW proxy."""
        h, before, after = pair.h, pair.before, pair.after
        if h.ndim != 4 or h.shape != before.shape or h.shape != after.shape:
            raise ValueError("expected matched [B,C,T,D] endpoint tensors")
        b, c, t, d = h.shape
        if (t, d) != (self.tokens, self.d_model):
            raise ValueError("token/hidden-width contract violated")
        h = h.reshape(b*c, t, d).float()
        before = before.reshape(b*c, t, d).float()
        after = after.reshape(b*c, t, d).float()
        contextual = self.h_proj(h) + self.position
        g0 = self.endpoint_out(F.gelu(contextual + self.endpoint_proj(before)))
        g1 = self.endpoint_out(F.gelu(contextual + self.endpoint_proj(after)))
        return (g1 - g0) * self.delta_gain

    def set_features(self, pair: InterventionPair):
        b, c = pair.h.shape[:2]
        v = self.token_values(pair)
        q = self.tok_queries.expand(b*c, -1, -1)
        pooled = self.token_pool(q, self.key_norm(v), v)
        per_image = self.img_proj(pooled.reshape(b*c, -1)).reshape(b, c, -1)
        set_repr = self.set_pool(self.set_block(per_image))
        nonzero = (pair.after != pair.before).flatten(1).any(dim=1)
        return set_repr, nonzero

    def projected(self, pair):
        # Uniform shapes and variable-size groups share exactly the same network.
        # Crucial: BN runs over ALL atoms, not each image-count group.
        if isinstance(pair, InterventionPair):
            pair = [(np.arange(pair.h.shape[0]), pair)]
        device = pair[0][1].h.device
        with torch.autocast(device_type=device.type, enabled=False):
            items = [self.set_features(p) for _, p in pair]
            pos = torch.as_tensor(np.concatenate([ix for ix, _ in pair]), device=device)
            order = torch.argsort(pos)
            set_repr = torch.cat([v[0] for v in items])[order]
            nonzero = torch.cat([v[1] for v in items])[order]
            raw = self.projector(set_repr)
            return torch.where(nonzero[:, None], raw.float(), torch.zeros_like(raw.float()))

    def forward(self, pair):
        return F.normalize(self.projected(pair), dim=-1, eps=1e-8)


class STLTransformationLearner(nn.Module):
    """Only L_trans (STL Appendix A.2, Eq.19/22); no equivariant decoder."""
    def __init__(self, encoder: NativeTransformEncoder, pred_width=256):
        super().__init__()
        self.encoder = encoder
        self.predictor = nn.Sequential(
            nn.Linear(encoder.sphere_dim, pred_width, bias=False),
            nn.BatchNorm1d(pred_width), nn.ReLU(),
            nn.Linear(pred_width, encoder.sphere_dim),
        )

    def forward(self, a, b):
        ra, rb = self.encoder.projected(a), self.encoder.projected(b)
        pa, pb = self.predictor(ra), self.predictor(rb)
        return (simsiam_loss(pa, pb, ra, rb),
                F.normalize(ra, dim=-1), F.normalize(rb, dim=-1))


def simsiam_loss(pa, pb, za, zb):
    # Negative cosine, symmetric stop-gradient. No ID-negative pairs.
    return -0.5 * (F.cosine_similarity(pa, zb.detach(), dim=-1).mean()
                   + F.cosine_similarity(pb, za.detach(), dim=-1).mean())


def make_encoder(args, data):
    return NativeTransformEncoder(
        d_model=data.r.shape[-1], tokens=data.parts["train"].h.shape[1],
        key_dim=args.key_dim, n_queries=args.n_queries,
        set_width=args.set_width, sphere_dim=64, delta_gain=args.delta_gain,
    ).to(data.device)



@torch.no_grad()
def calibrate_projection_bn(encoder, data, train_ids, context, seed, batch_atoms):
    """Standard BN running-stat recalibration; same training-only rows for both
    step0 and final. No optimization, no use of validation or blind images.
    It avoids comparing uninitialized running statistics to trained BN.
    """
    modules=[m for m in encoder.modules() if isinstance(m,nn.BatchNorm1d)]
    if not modules:
        return
    previous=[m.momentum for m in modules]
    rng=np.random.default_rng(seed)
    ids=rng.permutation(train_ids)
    if len(ids)<2:
        raise ValueError("BatchNorm calibration needs >=2 training atoms")
    batches=[ids[i:i+batch_atoms] for i in range(0,len(ids),batch_atoms)]
    if len(batches[-1])==1:
        batches[-2]=np.r_[batches[-2],batches.pop()]
    encoder.train()
    try:
        for m in modules:
            m.reset_running_stats()
            m.momentum=None  # standard cumulative running-stat update
        for batch in batches:
            plan = active_view_plan(data, "train_ctx", batch, context, rng)
            encoder.projected(observe_view_groups(data, "train_ctx", plan, "a"))
    finally:
        for m,old in zip(modules,previous):
            m.momentum=old
        encoder.eval()


@torch.no_grad()
def encode_views(encoder, data, part, atoms, context, seed, batch_size, legacy=False):
    encoder.eval()
    p = data.parts[part]
    kept = np.array([int(a) for a in atoms if active_image_count(p, int(a)) >= 2*context],
                    dtype=np.int64)
    if len(kept) < 2:
        raise RuntimeError(f"{part}: too few atoms with {2*context} distinct active images")
    rng = np.random.default_rng(seed)
    ra, rb = two_active_views(data, part, kept, context, rng)
    za, zb = [], []
    # Both encoders use precisely the same physical images and keep order.
    obs = data.observe if legacy else lambda pt, ids, rr: observe_pairs(data, pt, ids, rr)
    for s in range(0, len(kept), batch_size):
        sl = slice(s, s+batch_size)
        za.append(encoder(obs(part, kept[sl], ra[sl])))
        zb.append(encoder(obs(part, kept[sl], rb[sl])))
    a, b = torch.cat(za), torch.cat(zb)
    z = F.normalize(a+b, dim=-1, eps=1e-8)
    if not torch.isfinite(z).all() or not torch.allclose(z.norm(dim=-1), torch.ones_like(z[:, 0]), atol=1e-5):
        raise RuntimeError(f"{part}: zero/nonfinite coordinate; do not silently merge invalid atoms")
    return kept, z, a, b


@torch.no_grad()
def export_native_coordinates(encoders, data, part, ids, context, seed, batch_size):
    """One point directly from the union of genuine images.
    The two separate views are used ONLY to measure repeatability.
    Compare both encoders on exactly the same rows. No relation targets.
    """
    p = data.parts[part]
    counts = np.array([active_image_count(p, int(a)) for a in ids])
    kept = np.asarray(ids)[counts >= 2]
    single = np.asarray(ids)[counts == 1]
    rng = np.random.default_rng(seed)
    outputs = {name: {"z": [], "cos": []} for name in encoders}
    for enc in encoders.values():
        enc.eval()
    for start in range(0, len(kept), batch_size):
        batch = kept[start:start+batch_size]
        plan = active_view_plan(data, part, batch, context, rng)
        for view in ("a", "b", "both"):
            pairs = observe_view_groups(data, part, plan, view)
            for name, enc in encoders.items():
                z = enc(pairs)
                if not torch.isfinite(z).all() or not torch.allclose(
                        z.norm(dim=1), torch.ones_like(z[:, 0]), atol=1e-5):
                    raise RuntimeError(f"{part}: invalid non-null sphere coordinate")
                d = outputs[name]
                if view == "a":
                    d["a"] = z
                elif view == "b":
                    d["cos"].append((d.pop("a") * z).sum(-1).cpu())
                else:
                    d["z"].append(z.cpu())
    # A primitive with a single active observation can be encoded, but cannot
    # furnish independent-view evidence. Export it separately in diagnostics.
    for start in range(0, len(single), batch_size):
        batch = single[start:start+batch_size]
        rows = np.stack([choose_rows(p, int(a), 1, rng) for a in batch])
        pair = observe_pairs(data, part, batch, rows)
        for name, enc in encoders.items():
            z=enc(pair)
            if not torch.isfinite(z).all() or not torch.allclose(
                    z.norm(dim=1), torch.ones_like(z[:, 0]), atol=1e-5):
                raise RuntimeError(f"{part}: invalid single-image coordinate")
            outputs[name]["z"].append(z.cpu())
    selected = np.r_[kept, single]
    rep = {"requested": int(len(ids)), "evaluated": int(len(selected)),
           "two_view_evaluated": int(len(kept)), "single_image_only": int(len(single)),
           "excluded_global_ids": data.atom_ids[np.asarray(ids)[counts == 0]].tolist(),
           "active_physical_image_counts": dict(zip(
               map(str, data.atom_ids[np.asarray(ids)].tolist()), counts.tolist()))}
    coordinates = {}
    for name,d in outputs.items():
        z = torch.cat(d["z"]) if d["z"] else torch.empty(0,64)
        coordinates[name] = z
        rep[name] = {"view_cos": float(torch.cat(d["cos"]).mean()) if d["cos"] else None,
                     "centered_energy": float((z-z.mean(dim=0)).square().sum(dim=1).mean()) if len(z) else None}
    return selected, coordinates, rep


@torch.no_grad()
def view_diagnostics(a, b, z):
    """Independent real-image repeatability and collapse diagnostics, NOT loss."""
    sa = a @ b.T
    n = len(a)
    ranks = (sa > sa.diag()[:, None]).sum(1) + 1
    # Ties do not get free top-1 credit (collapse would otherwise score 100%).
    strict = sa.diag() > sa.masked_fill(torch.eye(n, device=a.device, dtype=torch.bool), -torch.inf).max(1).values
    stats = f5._coord_stats(z)
    x = z - z.mean(dim=0, keepdim=True)
    ev = torch.linalg.eigvalsh((x.T @ x).double()).clamp_min(0)
    total = float(ev.sum())
    return dict(n=int(n), view_cos=float(sa.diag().mean()),
                strict_same_atom_top1=float(strict.float().mean()),
                optimistic_mean_rank=float(ranks.float().mean()),
                centered_energy=float(x.square().sum()/n),
                centered_pr=float(total*total/max(float(ev.square().sum()),1e-30)),
                coord_cos=stats)


def check_groups(groups, n, k):
    flat = [u for i,j in groups for u in ([i] if i==j else [i,j])]
    if len(groups) != k or sorted(flat) != list(range(n)):
        raise AssertionError("capacity/conservation violated")


def pure_sphere_groups(z, k):
    """No teacher metric, task constraint, rank1 floor, fit cost or margin.
    Exact cardinality-constrained pair matching on 1 - cosine (F5 MILP).
    """
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    if z.ndim != 2 or not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5):
        raise ValueError("coordinates must be finite unit vectors")
    groups = exact_cost_matching(np.clip(1.0 - z @ z.T, 0.0, 2.0), k)
    check_groups(groups, n, k)
    return groups



def exact_cost_matching(cost, k):
    """Same cardinality MILP as F5, but reject unproven time-limited solutions."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix, vstack
    n = len(cost)
    need = n-k
    if not 0 <= need <= n//2:
        raise ValueError("invalid pair-only capacity")
    if need == 0:
        return [(i,i) for i in range(n)]
    a,b = np.triu_indices(n,1)
    m = len(a)
    incidence = coo_matrix((np.ones(2*m),(np.r_[a,b],np.tile(np.arange(m),2))),shape=(n,m))
    constraints = LinearConstraint(vstack([incidence,np.ones((1,m))],format="csr"),
                                  np.r_[np.zeros(n),need],np.r_[np.ones(n),need])
    res = milp(np.asarray(cost[a,b],dtype=np.float64),integrality=np.ones(m),
               bounds=Bounds(np.zeros(m),np.ones(m)),constraints=constraints,
               options={"time_limit":120.0,"mip_rel_gap":0.0})
    if not res.success or res.x is None or res.status!=0:
        raise RuntimeError(f"cosine matching not certified optimal: {res.message}")
    pairs = [(int(i),int(j)) for i,j in zip(a[res.x>0.5],b[res.x>0.5])]
    used = {u for g in pairs for u in g}
    groups = pairs+[(i,i) for i in range(n) if i not in used]
    check_groups(groups,n,k)
    return groups


def random_groups(n, k, rng):
    """Uniform random disjoint pairing, identical cardinality."""
    if not (math.ceil(n/2) <= k <= n):
        raise ValueError("pair-only capacity requires ceil(N/2)<=K<=N")
    order = rng.permutation(n)
    m = n-k
    out = [tuple(sorted(map(int, x))) for x in order[:2*m].reshape(m, 2)]
    out += [(int(i), int(i)) for i in order[2*m:]]
    check_groups(out, n, k)
    return out


def direct_fusion(data, tail, atoms, trained, step0, args, output):
    """Freeze assignments BEFORE fitting any native RW. All compared arms use
    the same fit/evaluation images, masked teacher sums, unmasked students.
    Only a local B10 replacement; not a full shared merged model.
    """
    n = len(atoms)
    k = math.ceil(2*n/3) if args.students == 0 else args.students
    if n < 3 or not math.ceil(n/2) <= k < n:
        raise ValueError(f"pool N={n}, invalid K={k}")
    arms = {
        "trained_cosine": pure_sphere_groups(trained.cpu().numpy(), k),
        "step0_cosine": pure_sphere_groups(step0.cpu().numpy(), k),
        "random": random_groups(n, k, np.random.default_rng(args.seed+801)),
    }
    ids = data.atom_ids[atoms]
    # Full grouping plan and provenance saved prior to ANY fit.
    res = {"n_teachers": n, "n_students": k, "n_pairs": n-k,
           "scope": "local B10 replacement in frozen expert environments",
           "grouping_before_fit": True, "groups": {
               name: [[int(ids[i])] if i==j else [int(ids[i]),int(ids[j])]
                      for i,j in groups] for name,groups in arms.items()
           }}
    f5._save_json(output/"direct_grouping_plan.json", res)

    records = [r for rs in data.provenance["physical_image_records"].values() for r in rs]
    image_env = np.array([data.provenance["tasks"].index(r[0]) for r in records])
    rng = np.random.default_rng(args.seed+802)

    def rows(part, per_env):
        p = data.parts[part]
        rr = []
        for e in (0,1):
            candidates = np.flatnonzero((p.env==e) & (image_env[p.image]==e))
            if len(candidates)<per_env:
                raise ValueError(f"{part}: env {e} has {len(candidates)} < {per_env} images")
            rr.extend(rng.choice(candidates, per_env, replace=False).tolist())
        ix = np.asarray(sorted(rr), dtype=np.int64)
        ix_t = torch.from_numpy(ix)
        return (p.h[ix_t].to(data.device), p.full[ix_t].to(data.device),
                torch.as_tensor(p.env[ix], device=data.device), p.image[ix])

    htr,ftr,etr,itr = rows("train_ctx", args.fit_images)
    hev,fev,eev,iev = rows("test_qry", args.eval_images)
    if set(itr) & set(iev) or set(data.parts["test_ctx"].image) & (set(itr)|set(iev)):
        raise RuntimeError("grouping, RW fit and blind-test physical images overlap")
    ix = torch.as_tensor(atoms, device=data.device)
    rt,bt,wt = data.r[ix],data.b[ix],data.w[ix]
    mask = torch.as_tensor(data.membership[:,atoms], device=data.device)
    all_groups = sorted(set(g for groups in arms.values() for g in groups))
    g_idx = {g:i for i,g in enumerate(all_groups)}
    fit = f5._fit_student_groups_rank1(
        htr,ftr,etr,rt,bt,wt,mask,all_groups,
        data.ln_weight,data.ln_bias,data.ln_eps,
        steps=args.fit_steps,lr=args.fit_lr,chunk_size=args.fit_chunk,
        seed=args.seed, optimize=True,
    )
    logits = {e:tail.logits_from_b10(e,fev[eev==e]) for e in (0,1)}
    measured = {}
    fixed_energy = None
    for name, groups in arms.items():
        j = torch.as_tensor([g_idx[g] for g in groups], device=data.device)
        m = f5._eval_assembly_on_test_qry(
            tail,hev,fev,eev,iev,rt,bt,wt,mask,
            data.ln_weight,data.ln_bias,data.ln_eps,
            fit["r"][j],fit["b"][j],fit["w"][j],logits,
        )
        en = [m["by_environment"][str(e)]["teacher_energy"] for e in (0,1)]
        if fixed_energy is None:
            fixed_energy = en
        elif en != fixed_energy:
            raise AssertionError("fixed teacher denominator changed across arms")
        merged = [(i,j) for i,j in groups if i!=j]
        m["n_cross_private_pairs"] = sum(
            int({int(data.kind[atoms[i]]),int(data.kind[atoms[j]])}=={1,2}) for i,j in merged
        )
        m["mean_trained_pair_cos"] = float(np.mean([
            float(trained[i]@trained[j]) for i,j in merged
        ]))
        m["mean_step0_pair_cos"] = float(np.mean([
            float(step0[i]@step0[j]) for i,j in merged
        ]))
        m["fit_initial_sum"] = float(fit["loss_start_per_group"][[g_idx[g] for g in groups]].sum())
        m["fit_final_sum"] = float(fit["loss_last_per_group"][[g_idx[g] for g in groups]].sum())
        measured[name] = m
        f5._save_pt(output/f"student_{name}.pt", {
            "r":fit["r"][j].cpu(),"b":fit["b"][j].cpu(),"w":fit["w"][j].cpu(),
            "groups":res["groups"][name], "teacher_global_atom_ids":ids.tolist(),
            "scope":res["scope"],
        })
        print(f"[direct] {name} N={n}->K={k} err={m['pool_joint_macro_env_rel_err']:.6f} cross={m['n_cross_private_pairs']}",flush=True)
    res.update(results=measured,fixed_teacher_energy=fixed_energy,
               fit_physical_ids=itr.tolist(),blind_physical_ids=iev.tolist(),
               n_unique_groups_fitted=len(all_groups))
    f5._save_json(output/"direct_fusion_report.json", res)
    return res


def setup(args, output, legacy=False):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    data = build_native_data(args, torch.device(args.device))
    tr_ctx,tr_qry = f5._split_partition_by_physical_image(data.parts["train"],2/3,args.seed+1)
    data.parts.update(train_ctx=tr_ctx, train_qry=tr_qry)
    if legacy:
        splits, coverage = f5._pick_atoms(data,min_ctx=2*args.context,min_qry=4,seed=args.seed+2)
    elif getattr(args, "reference_splits", None):
        # Reproduce the prior atom split for a controlled comparison. The
        # original image selection/capture seed and parameters must also match.
        expected = json.loads(Path(args.reference_splits).read_text())
        if expected["threshold"] != data.threshold:
            raise ValueError("reference activation threshold mismatch")
        for k in ("physical_image_records", "dictionary_ckpt", "layer", "tasks"):
            # Capture records contain Python tuples; the stored JSON has lists.
            # Compare their canonical JSON values, not container identity.
            if expected["provenance"][k] != json.loads(json.dumps(data.provenance[k])):
                raise ValueError(f"reference provenance mismatch: {k}")
        lookup = {int(v): i for i,v in enumerate(data.atom_ids)}
        splits = {k: np.array([lookup[int(a)] for a in expected["splits_global_ids"][k]],
                              dtype=np.int64) for k in ("train", "val", "unseen")}
        flat = np.concatenate(list(splits.values()))
        if len(np.unique(flat)) != len(flat):
            raise ValueError("duplicate or overlapping reference atom IDs")
        coverage = {"reference_splits": str(args.reference_splits)}
    else:
        # No 32-active-image or query-bank eligibility constraint.
        # Atoms with zero or one training observation can still be exported
        # but cannot supervise two independent active views.
        rng=np.random.default_rng(args.seed+2)
        groups=rng.permutation(np.arange(len(data.atom_ids), dtype=np.int64))
        if len(groups)<4:
            raise ValueError("need >=4 candidate atoms for disjoint pilot splits")
        n=max(1,int(round(.125*len(groups))))
        splits={"val":groups[:n], "unseen":groups[n:2*n], "train":groups[2*n:]}
        coverage={"candidate": int(len(groups))}
    f5._save_json(output/"splits.json",{
        "provenance":data.provenance,"train_coverage":coverage,
        "splits_global_ids":{k:data.atom_ids[v].tolist() for k,v in splits.items()},
        "threshold":data.threshold,
    })
    return data, splits


def test_and_fuse(args, out, data, splits, encoder, enc0, *, legacy=False):
    # Access blind partitions only after training or loading a frozen checkpoint.
    for name in ("test_ctx","test_qry"):
        screen_active(data,name,args.screen_images,args.screen_atoms)
    report = {}
    bundle = None
    for name, ids in (
        ("seen", f5._balanced_subset(data,splits["train"],32,args.seed+101)),
        ("unseen",splits["unseen"]),
    ):
        kt,zt,at,bt = encode_views(encoder,data,"test_ctx",ids,args.context,args.seed+111,args.eval_batch,legacy)
        k0,z0,a0,b0 = encode_views(enc0,data,"test_ctx",ids,args.context,args.seed+111,args.eval_batch,legacy)
        if not np.array_equal(kt,k0):
            raise RuntimeError("trained/step0 eligibility mismatch")
        report[name] = {
            "requested":len(ids),"evaluated":len(kt),
            "trained":view_diagnostics(at,bt,zt),
            "step0":view_diagnostics(a0,b0,z0),
            "excluded_global_ids":data.atom_ids[np.setdiff1d(ids,kt)].tolist(),
        }
        f5._save_pt(out/f"test_coordinates_{name}.pt",{
            "z":zt.cpu(),"z_step0":z0.cpu(),"atom_ids":data.atom_ids[kt].tolist(),
            "kind":data.kind[kt].tolist(),
        })
        if name=="unseen":
            bundle=(kt,zt,z0)
    f5._save_json(out/"blind_geometry.json",report)
    if args.geometry_only:
        return report
    tail=f5.ExpertTailEvaluator(args,data,data.device)
    direct_fusion(data,tail,*bundle,args,out)
    return report


def train(args):
    if args.batch_atoms < 2 or min(args.context,args.epochs,args.eval_batch)<1:
        raise ValueError("invalid batch/context/epochs/eval batch")
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    f5._save_json(output/"config.json",vars(args))
    data,splits=setup(args,output)
    # Only the two true active image views provide training supervision.
    p=data.parts["train_ctx"]
    tr_ids=np.array([a for a in splits["train"] if active_image_count(p,int(a))>=2],
                    dtype=np.int64)
    if len(tr_ids)<2:
        raise ValueError("need >=2 train atoms with two distinct active images")
    f5._save_json(output/"train_support.json",{
        "requested": int(len(splits["train"])), "eligible": int(len(tr_ids)),
        "excluded_global_ids": data.atom_ids[np.setdiff1d(splits["train"],tr_ids)].tolist(),
        "count_by_global_id": {str(int(data.atom_ids[a])):active_image_count(p,int(a))
                               for a in splits["train"]},
    })
    torch.manual_seed(args.seed+11)
    learner=STLTransformationLearner(make_encoder(args,data),pred_width=args.set_width).to(data.device)
    enc0=copy.deepcopy(learner.encoder).eval()
    calibrate_projection_bn(enc0,data,tr_ids,args.context,args.seed+701,args.batch_atoms)
    f5._save_pt(output/"step0_encoder.pt",{"state_dict":enc0.state_dict(),"bn_calibrated_on_train_only":True})
    opt=torch.optim.AdamW(learner.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    rng=np.random.default_rng(args.seed+20)
    batches=math.ceil(len(tr_ids)/args.batch_atoms)
    if len(tr_ids)%args.batch_atoms==1:
        batches-=1
    total_steps=args.epochs*batches
    warmup=batches
    step=0
    t0=time.time()
    for ep in range(1,args.epochs+1):
        learner.train()
        order=rng.permutation(tr_ids)
        ep_batches=[order[i:i+args.batch_atoms] for i in range(0,len(order),args.batch_atoms)]
        if len(ep_batches[-1])==1:
            ep_batches[-2]=np.r_[ep_batches[-2],ep_batches.pop()]
        losses=[]
        for atoms in ep_batches:
            plan=active_view_plan(data,"train_ctx",atoms,args.context,rng)
            a=observe_view_groups(data,"train_ctx",plan,"a")
            b=observe_view_groups(data,"train_ctx",plan,"b")
            step+=1
            fac=step/warmup if step<=warmup else 0.05+0.95*0.5*(1+math.cos(math.pi*(step-warmup)/max(1,total_steps-warmup)))
            for pg in opt.param_groups:
                pg["lr"]=args.lr*fac
            opt.zero_grad(set_to_none=True)
            loss,_,_=learner(a,b)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite STL objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.parameters(),2.0,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        entry={"epoch":ep,"loss":float(np.mean(losses)),"steps":step,"elapsed_s":time.time()-t0}
        with (output/"history.jsonl").open("a") as fp:
            fp.write(json.dumps(entry,allow_nan=False,default=f5._json_default)+"\n")
        print(f"[STL] {entry}",flush=True)
    # Fixed final checkpoint. Neither coordinate diagnostics nor fusion can
    # affect gradients, training duration, checkpoint choice or encoder weights.
    calibrate_projection_bn(learner.encoder,data,tr_ids,args.context,args.seed+701,args.batch_atoms)
    f5._save_pt(output/"last_encoder.pt",{"state_dict":learner.encoder.state_dict(),"epoch":args.epochs,"bn_calibrated_on_train_only":True})
    f5._save_json(output/"train_metadata.json",{
        "method":"STL Appendix A.2 Eq.22 transformation-only adaptation",
        "loss_terms":["symmetric_stopgrad_negative_cosine"],
        "encoder_params":sum(p.numel() for p in learner.encoder.parameters()),
        "training_only_predictor_params":sum(p.numel() for p in learner.predictor.parameters()),
        "parameter_decoder_params":0,
        "checkpoint_policy":"fixed last epoch; identical train-only BN calibration",
        "fusion_in_train":False, "coordinate_export":"one joint forward over selected distinct active images",
        "training_minimum_distinct_active_images":2,
    })
    # No test_qry or native fit in Encoder training/export.
    screen_active(data,"test_ctx",args.screen_images,args.screen_atoms)
    encoders={"trained":learner.encoder,"step0":enc0}
    reports={}
    for name,part,ids,seed in (
        ("val","val_ctx",splits["val"],args.seed+31),
        ("unseen","test_ctx",splits["unseen"],args.seed+111),
    ):
        kt,coords,report=export_native_coordinates(
            encoders,data,part,ids,args.context,seed,args.eval_batch)
        reports[name]=report
        f5._save_pt(output/f"test_coordinates_{name}.pt",{
            "z":coords["trained"],"z_step0":coords["step0"],
            "atom_ids":data.atom_ids[kt].tolist(),
        })
    f5._save_json(output/"blind_geometry.json",reports)
    return output


def fusion_f5(cli):
    """No retraining: complete the missing direct-cosine test on the saved F5."""
    source=Path(cli.source)
    args=argparse.Namespace(**json.loads((source/"config.json").read_text()))
    for key in ("device","students","fit_images","eval_images","fit_steps","fit_lr","fit_chunk","eval_batch","geometry_only"):
        setattr(args,key,getattr(cli,key))
    output=Path(cli.output)
    output.mkdir(parents=True,exist_ok=False)
    f5._save_json(output/"config.json",vars(args))
    data,splits=setup(args,output,legacy=True)
    expected=json.loads((source/"splits.json").read_text())
    rebuilt=json.loads((output/"splits.json").read_text())
    for k in ("splits_global_ids","threshold"):
        if expected[k]!=rebuilt[k]:
            raise RuntimeError(f"F5 checkpoint reconstruction mismatch: {k}")
    for k in ("physical_image_records","dictionary_ckpt","layer","tasks"):
        if expected["provenance"][k]!=rebuilt["provenance"][k]:
            raise RuntimeError(f"F5 provenance mismatch: {k}")
    enc=f5.DirectFunctionEncoder(d_model=data.r.shape[-1],tokens=data.parts["train"].h.shape[1],
         key_dim=args.key_dim,n_queries=args.n_queries,set_width=args.set_width,
         sphere_dim=64,set_heads=8,delta_gain=args.delta_gain).to(data.device)
    enc0=copy.deepcopy(enc)
    enc.load_state_dict(torch.load(source/"best_trained.pt",map_location=data.device,weights_only=True)["state_dict"])
    enc0.load_state_dict(torch.load(source/"untrained_step0_encoder.pt",map_location=data.device,weights_only=True)["state_dict"])
    test_and_fuse(args,output,data,splits,enc,enc0,legacy=True)


def fusion_flags(p):
    p.add_argument("--device",default="cuda")
    p.add_argument("--output",required=True)
    p.add_argument("--students",type=int,default=0,help="0: ceil(2*N/3); pair-only diagnostic")
    p.add_argument("--fit-images",type=int,default=32,help="per task; same in every arm")
    p.add_argument("--eval-images",type=int,default=64,help="per task")
    p.add_argument("--fit-steps",type=int,default=400)
    p.add_argument("--fit-lr",type=float,default=1e-3)
    p.add_argument("--fit-chunk",type=int,default=8)
    p.add_argument("--eval-batch",type=int,default=8)
    p.add_argument("--geometry-only",action="store_true")


def _default_work_dir() -> str:
    remote_wd = Path("/root/autodl-tmp/native_mlp/outputs/native_mlp")
    if remote_wd.exists():
        return str(remote_wd)
    return str(Path(__file__).resolve().parents[1] / "outputs" / "native_mlp")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--output",required=True)
    t.add_argument("--eval-batch",type=int,default=8)
    t.add_argument("--reference-splits",default=None,
                   help="reuse F5 atom split and check image provenance for a controlled comparison")
    t.add_argument("--geometry-only",action="store_true",help=argparse.SUPPRESS)
    t.add_argument("--work-dir",default=_default_work_dir())
    t.add_argument("--dictionary-ckpt",default=None)
    t.add_argument("--layer",type=int,default=10)
    t.add_argument("--seed",type=int,default=4042)
    t.add_argument("--max-shared",type=int,default=384)
    t.add_argument("--max-private",type=int,default=832)
    t.add_argument("--train-images",type=int,default=192)
    t.add_argument("--val-images",type=int,default=64)
    t.add_argument("--test-images",type=int,default=64)
    t.add_argument("--active-threshold",type=float,default=0.15)
    t.add_argument("--context",type=int,default=16,help="maximum distinct active images in EACH of two sets")
    t.add_argument("--batch-atoms",type=int,default=8)
    t.add_argument("--epochs",type=int,default=40)
    t.add_argument("--lr",type=float,default=3e-5)
    t.add_argument("--weight-decay",type=float,default=1e-4)
    t.add_argument("--key-dim",type=int,default=128)
    t.add_argument("--n-queries",type=int,default=8)
    t.add_argument("--set-width",type=int,default=256)
    t.add_argument("--delta-gain",type=float,default=32)
    t.add_argument("--capture-batch",type=int,default=1)
    t.add_argument("--screen-images",type=int,default=4)
    t.add_argument("--screen-atoms",type=int,default=32)
    q=sub.add_parser("fusion-f5")
    fusion_flags(q)
    q.add_argument("--source",required=True)
    a=p.parse_args()
    if a.command=="train":
        if a.batch_atoms<2 or min(a.context,a.epochs,a.eval_batch)<1:
            p.error("invalid batch/context/epochs/eval batch")
        train(a)
    else:
        fusion_f5(a)


if __name__=="__main__":
    main()
