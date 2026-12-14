"""MHRON V8.2 Stage III Pre-EC Interface (`PreECCapabilityInterface`):
Provides the clean, leak-free, validated pre-EC capability-region sampling,
sequential trajectory compilation, per-block calibrated Native Compiler + differential mutation,
full-Gram SPD linear QP baseline, and multi-task CE objective-vector evaluator.

Does NOT execute a multi-generation EC search loop or touch official `test_dataset`.
"""
import copy
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from stage2_b5_b12 import BLOCKS_8
from stage2_pre_ec.step1_g1_capacity_and_overlap_audit import (
    collapse_alpha_to_unique_rw_slots,
    eval_unique_slots,
)
from stage2_pre_ec.step2_joint_g2_p4_regions import JointCapabilityRegionModel
from stage2_slim.models import euclidean_dist_sq_matrix, lorentz_dist_sq_matrix
from stage2_slim.sparse_native_solver import (
    eval_compiled_delta_on_states,
    get_ls2_vec,
    propagate_compiled_ln2,
    solve_sparse_native_mlp,
)
from stage2_v80.data_splits import DEVICE, TASKS


class PreECCapabilityInterface:
    """
    Reusable interface bridging Stage II Joint Lorentz/Euclidean Capability Spaces
    to future Stage III Evolutionary Computation (EC).
    """

    def __init__(
        self,
        wrapper,
        heads: dict,
        experts: dict,
        probe: dict,
        probes: dict,
        phys: dict,
        catalog: List[dict],
        micro: dict,
        gram_pack: dict,
        fp_ab: dict,
        joint_ckpt: dict,
        p3_train_graph: dict,
    ):
        self.wrapper = wrapper
        self.heads = heads
        self.experts = experts
        self.probe = probe
        self.probes = probes
        self.phys = phys
        self.catalog = catalog
        self.micro = micro
        self.gram_pack = gram_pack
        self.fp_ab = fp_ab
        self.eps0_rms = float(joint_ckpt["eps0_rms"])
        self.m_l_by_blk = joint_ckpt["m_l_by_block"]
        self.p3_edges = p3_train_graph["causal_edges_train"]

        self.tok_84_orig = probes["tok_84_orig_indices"]
        self.tok_sub_42 = probes["tok_sub_indices"]

        self.xA = fp_ab["x_even_A"].to(DEVICE)
        self.sA = fp_ab["s_hat_A"].to(DEVICE)

        self.models: Dict[str, JointCapabilityRegionModel] = {}
        self.anchors: Dict[str, torch.Tensor] = {}
        self.u_anchors: Dict[str, torch.Tensor] = {}
        self.polarity: Dict[str, torch.Tensor] = {}
        self.a_mats: Dict[str, torch.Tensor] = {}
        self.alpha_anc: Dict[str, Dict[int, torch.Tensor]] = {}
        self.cross_neighbors: Dict[str, Dict[int, List[int]]] = {}

        for geom, key in (("lorentz", "lorentz_runs"), ("euclidean", "euclidean_runs")):
            mdl = JointCapabilityRegionModel(geom, self.m_l_by_blk).to(DEVICE)
            mdl.load_state_dict(joint_ckpt[key][0]["state_dict"])
            mdl.eval().requires_grad_(False)
            self.models[geom] = mdl
            with torch.no_grad():
                mu = mdl.encode_anchor(self.xA, self.sA)
                u_anc = mdl.manifold_to_tangent(mu)
                sp = mdl.encode_polarity(self.sA)
                a_mat, _, _ = mdl.predict_region(self.xA, u_anc)
                self.anchors[geom] = mu
                self.u_anchors[geom] = u_anc
                self.polarity[geom] = sp
                self.a_mats[geom] = a_mat
                self.alpha_anc[geom] = {}
                for b in BLOCKS_8:
                    fids = micro["fids_by_block"][b]
                    self.alpha_anc[geom][b] = mdl.decode_block(mu[fids], sp[fids], b)
                self.cross_neighbors[geom] = self._build_cross_task_neighbors(mu, geom)

        # Build per-split hb4 + task caches for strictly separated evaluation roles:
        #   search_fit = train_fp_a U train_fp_b (256/task)
        #   stage2_val = val_b_fp (128/task)
        #   candidate_select = audit3_sel (64/task)
        #   audit_holdout = audit3_int (64/task)
        self.split_data: Dict[str, dict] = {}
        self._init_split_caches()

        # Per-block compiler lambda calibration (filled by calibrate_per_block_compiler)
        self.lam_by_block: Dict[int, float] = {b: 3e-3 for b in BLOCKS_8}
        self.eps_native_by_block: Dict[int, float] = {b: 0.12 for b in BLOCKS_8}

    @torch.no_grad()
    def _build_cross_task_neighbors(self, mu: torch.Tensor, geom: str, k_top: int = 8) -> Dict[int, List[int]]:
        nb_map: Dict[int, List[int]] = {}
        for b in BLOCKS_8:
            fids_b = self.micro["fids_by_block"][b]
            ft = torch.tensor(fids_b, device=DEVICE, dtype=torch.long)
            if geom == "lorentz":
                dmat = lorentz_dist_sq_matrix(mu[ft], mu[ft]).clamp_min(0.0).sqrt().cpu().numpy()
            else:
                dmat = euclidean_dist_sq_matrix(mu[ft], mu[ft]).clamp_min(0.0).sqrt().cpu().numpy()
            tb = np.array([self.catalog[f]["task_idx"] for f in fids_b])
            for i, fid in enumerate(fids_b):
                other = np.where(tb != tb[i])[0]
                ord_o = other[np.argsort(dmat[i, other])[:k_top]]
                nb_map[fid] = [fids_b[int(j)] for j in ord_o]
        return nb_map

    def _init_split_caches(self) -> None:
        splits = self.probes["splits"]
        # search_fit combines train_fp_a + train_fp_b
        idx_fit = torch.cat((splits["train_fp_a"]["global_indices"], splits["train_fp_b"]["global_indices"]), dim=0)
        tid_fit = torch.cat((splits["train_fp_a"]["task_ids"], splits["train_fp_b"]["task_ids"]), dim=0)
        lbl_fit = torch.cat((splits["train_fp_a"]["labels"], splits["train_fp_b"]["labels"]), dim=0)
        hb4_fit = self.probe["hb4"][:, idx_fit].float()
        self.split_data["search_fit"] = {
            "hb4": hb4_fit,
            "task_ids": tid_fit,
            "labels": lbl_fit,
            "per_task": {
                TASKS[t]: {"hb4": hb4_fit[:, tid_fit == t], "labels": lbl_fit[tid_fit == t]}
                for t in range(3)
            },
        }
        for role, sname in (("stage2_val", "val_b_fp"), ("candidate_select", "audit3_sel"), ("audit_holdout", "audit3_int")):
            sp = splits[sname]
            hb4_s = self.probe["hb4"][:, sp["global_indices"]].float()
            tid_s = sp["task_ids"]
            lbl_s = sp["labels"]
            self.split_data[role] = {
                "hb4": hb4_s,
                "task_ids": tid_s,
                "labels": lbl_s,
                "per_task": {
                    TASKS[t]: {"hb4": hb4_s[:, tid_s == t], "labels": lbl_s[tid_s == t]}
                    for t in range(3)
                },
            }

    def explicit_constant_bias_from_weights(
        self,
        tasks: Tuple[int, ...],
        block: int,
        fid_weights: Dict[int, float],
    ) -> torch.Tensor:
        """
        Independent constant functional bias term sum_{t in T} w_bar_{t,l} * b_{t,l},
        where w_bar_{t,l} is task t's p_bar-weighted mean factor weight at block l.
        """
        b_tot = torch.zeros(768, device=DEVICE, dtype=torch.float32)
        for t in tasks:
            items_tb = [it for it in self.catalog if it["block"] == block and it["task_idx"] == t]
            if not items_tb:
                continue
            num = sum(float(it["p_bar"]) * float(fid_weights.get(it["fid"], 0.0)) for it in items_tb)
            den = sum(float(it["p_bar"]) for it in items_tb)
            w_bar_t = num / max(den, 1e-12)
            b_tot = b_tot + w_bar_t * self.phys["biases"][(block, t)].float().to(DEVICE)
        return b_tot

    def build_anchor_config(
        self,
        tasks: Tuple[int, ...],
        geometry: str = "lorentz",
        gain: float = 1.0,
    ) -> dict:
        """
        Construct complete baseline configuration Z^(0) = {mu_i : i in I_T} across all B5..B12.
        """
        tset = set(tasks)
        z_lat: Dict[int, torch.Tensor] = {}
        weights: Dict[int, float] = {}
        active_fids = []
        for it in self.catalog:
            if it["task_idx"] in tset:
                fid = it["fid"]
                z_lat[fid] = self.anchors[geometry][fid].clone()
                weights[fid] = float(gain)
                active_fids.append(fid)
        return {
            "geometry": geometry,
            "tasks": tuple(tasks),
            "gain": float(gain),
            "z": z_lat,
            "weights": weights,
            "active_fids": active_fids,
            "mutated_fids": [],
        }

    @torch.no_grad()
    def sample_region_point(
        self,
        fid: int,
        geometry: str,
        rng: torch.Generator,
        scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mdl = self.models[geometry]
        xi = torch.randn((1, 8), generator=rng, device=DEVICE) * float(scale)
        z_new, delta_u = mdl.sample_z(
            self.anchors[geometry][fid : fid + 1],
            self.a_mats[geometry][fid : fid + 1],
            xi,
        )
        return z_new.squeeze(0), delta_u.squeeze(0)

    def clone_config(self, cfg: dict) -> dict:
        return {
            "geometry": cfg["geometry"],
            "tasks": cfg["tasks"],
            "gain": cfg["gain"],
            "z": {fid: zt.clone() for fid, zt in cfg["z"].items()},
            "weights": dict(cfg["weights"]),
            "active_fids": list(cfg["active_fids"]),
            "mutated_fids": list(cfg["mutated_fids"]),
        }

    @torch.no_grad()
    def propose_single_capability_mutation(
        self,
        parent_cfg: dict,
        fid: int,
        rng: torch.Generator,
        scale: float = 1.0,
    ) -> dict:
        out = self.clone_config(parent_cfg)
        z_new, _ = self.sample_region_point(fid, out["geometry"], rng, scale=scale)
        out["z"][fid] = z_new
        out["mutated_fids"] = [fid]
        return out

    @torch.no_grad()
    def propose_joint_capability_mutation(
        self,
        parent_cfg: dict,
        anchor_fid: int,
        guidance_mode: str,
        rng: torch.Generator,
        scale: float = 1.0,
    ) -> dict:
        """
        Propose coordinated 4-capability mutation across (anchor, 2 cross-task block partners, 1 next-block partner):
          - guidance_mode == 'lorentz' or 'euclidean': G2 closest cross-task neighbors + P3 causal downstream partner
          - guidance_mode == 'random': uniform random cross-task & next-block partners (exact same mutation size/budget!)
        """
        assert guidance_mode in ("lorentz", "euclidean", "random")
        geom = parent_cfg["geometry"]
        out = self.clone_config(parent_cfg)
        b_anc = self.catalog[anchor_fid]["block"]
        t_anc = self.catalog[anchor_fid]["task_idx"]

        cross_pool = [
            it["fid"] for it in self.catalog
            if it["block"] == b_anc and it["task_idx"] in out["tasks"] and it["task_idx"] != t_anc
        ]
        next_pool = [
            it["fid"] for it in self.catalog
            if it["block"] == b_anc + 1 and it["task_idx"] == t_anc
        ]

        chosen_fids = [anchor_fid]
        if guidance_mode in ("lorentz", "euclidean"):
            nb_cands = [f for f in self.cross_neighbors[guidance_mode][anchor_fid] if f in out["z"]][:2]
            chosen_fids.extend(nb_cands)
            p3_cands = [f for f, _ in self.p3_edges.get(anchor_fid, []) if f in out["z"]][:1]
            if not p3_cands and next_pool:
                # Fallback to nearest anchor in next block if anchor_fid was outside top-24 P3 scan
                z_anc = self.anchors[guidance_mode][anchor_fid : anchor_fid + 1]
                z_nxt = self.anchors[guidance_mode][next_pool]
                d_n = lorentz_dist_sq_matrix(z_anc, z_nxt).squeeze(0) if guidance_mode == "lorentz" else euclidean_dist_sq_matrix(z_anc, z_nxt).squeeze(0)
                p3_cands = [next_pool[int(d_n.argmin())]]
            chosen_fids.extend(p3_cands)
        else:
            if len(cross_pool) >= 2:
                perm_c = torch.randperm(len(cross_pool), generator=rng, device=rng.device)[:2].tolist()
                chosen_fids.extend([cross_pool[i] for i in perm_c])
            elif cross_pool:
                chosen_fids.append(cross_pool[0])
            if next_pool:
                pick_n = int(torch.randint(0, len(next_pool), (1,), generator=rng, device=rng.device).item())
                chosen_fids.append(next_pool[pick_n])

        for fid in chosen_fids:
            z_new, _ = self.sample_region_point(fid, geom, rng, scale=scale)
            out["z"][fid] = z_new
        out["mutated_fids"] = chosen_fids
        return out

    @torch.no_grad()
    def decode_config_block_slots(self, cfg: dict, block: int) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """Decode all selected factors in `cfg` at block `b` through D_func and collapse via overlap R_mat."""
        geom = cfg["geometry"]
        mdl = self.models[geom]
        bas = self.micro["basis_by_block"][block]
        fids_b = self.micro["fids_by_block"][block]

        sel_pos, z_list, sp_list, w_list = [], [], [], []
        for pos, fid in enumerate(fids_b):
            if fid in cfg["z"] and abs(cfg["weights"].get(fid, 0.0)) > 1e-8:
                sel_pos.append(pos)
                z_list.append(cfg["z"][fid])
                sp_list.append(self.polarity[geom][fid])
                w_list.append(cfg["weights"][fid])

        alpha_fused = torch.zeros(bas["m_l"], device=DEVICE, dtype=torch.float32)
        if z_list:
            z_stack = torch.stack(z_list, dim=0).to(DEVICE)
            sp_stack = torch.stack(sp_list, dim=0).to(DEVICE)
            w_vec = torch.tensor(w_list, device=DEVICE, dtype=torch.float32)[:, None]
            alphas = mdl.decode_block(z_stack, sp_stack, block)  # [N_sel, M_l]
            alpha_fused = (alphas * w_vec).sum(dim=0)

        b_const = self.explicit_constant_bias_from_weights(cfg["tasks"], block, cfg["weights"])
        slots = collapse_alpha_to_unique_rw_slots(alpha_fused, bas, bias_const=b_const, device=DEVICE)
        return slots, alpha_fused

    def calibrate_per_block_compiler(self) -> dict:
        """
        Calibrate per-block Group-Lasso sparsity lam_{g,l} and empirical native error distributions
        strictly on single-expert decoded anchors (fit=search_fit, eval=stage2_val).
        """
        v = self.wrapper.visual
        bidx = self.wrapper.block_indices
        h_fit_base = {
            b: torch.cat(
                (self.probes["splits"]["train_fp_a"]["h"][b], self.probes["splits"]["train_fp_b"]["h"][b]), dim=0
            ).reshape(-1, 768)
            for b in BLOCKS_8
        }
        h_val_base = {b: self.probes["splits"]["val_b_fp"]["h"][b].reshape(-1, 768) for b in BLOCKS_8}

        calib_report = {}
        lam_grid = (1e-3, 3e-3, 6e-3)
        for l_idx, b in enumerate(BLOCKS_8):
            blk = v.transformer.resblocks[bidx[l_idx]]
            rows = []
            for lam_c in lam_grid:
                val_es, act_fracs, val_coss, val_ramps = [], [], [], []
                for t_idx in range(3):
                    cfg_t = self.build_anchor_config((t_idx,), geometry="lorentz", gain=1.0)
                    slots_t, _ = self.decode_config_block_slots(cfg_t, b)
                    sol = solve_sparse_native_mlp(
                        blk, h_fit_base[b], slots_t, self.eps0_rms,
                        lam=lam_c, gamma=1e-4, lr=2e-4, prox_steps=500, polish_steps=160,
                        seed=2026 + b * 10 + t_idx, fail_on_empty_support=False,
                    )
                    ev = eval_compiled_delta_on_states(blk, h_val_base[b], sol, slots_t, self.eps0_rms)
                    val_es.append(float(ev["e_native"]))
                    val_coss.append(float(ev["cossim"]))
                    val_ramps.append(float(ev["r_amp"]))
                    act_fracs.append(float(sol["sparsity_active_frac"]))
                rows.append({
                    "lam": lam_c,
                    "val_e_mean": round(float(np.mean(val_es)), 5),
                    "val_e_max": round(float(np.max(val_es)), 5),
                    "val_cos_mean": round(float(np.mean(val_coss)), 5),
                    "val_ramp_mean": round(float(np.mean(val_ramps)), 5),
                    "active_frac_mean": round(float(np.mean(act_fracs)), 4),
                })

            cap = 0.06 if b in (10, 11) else 0.04
            feas = [r for r in rows if r["val_e_mean"] <= cap and r["active_frac_mean"] < 0.85]
            picked = max(feas, key=lambda r: r["lam"]) if feas else min(rows, key=lambda r: r["val_e_mean"])
            self.lam_by_block[b] = float(picked["lam"])
            self.eps_native_by_block[b] = round(max(0.12, 2.5 * picked["val_e_max"]), 4)
            calib_report[f"B{b}"] = {"picked_lam": picked["lam"], "calibrated_eps_native": self.eps_native_by_block[b], "sweep": rows}
        return calib_report

    def mutate_block_differential(
        self,
        blk,
        parent_sol: dict,
        h_fit: torch.Tensor,
        slots_parent: tuple,
        slots_child: tuple,
        steps: int = 160,
        lr: float = 1.2e-4,
        batch_size: int = 2048,
        seed: int = 2026,
    ) -> dict:
        """
        Support-constrained differential native update from parent solution W_0 + dW_parent
        to track Delta C = C_child - C_parent WITHOUT 3072-neuron residual chasing!
        Guarantees exact zero drift (delta_W == 0) when slots_child == slots_parent.
        """
        dev = DEVICE
        mlp = blk.mlp
        w1_0 = mlp.c_fc.weight.detach().float().to(dev)
        b1_0 = mlp.c_fc.bias.detach().float().to(dev)
        w2_0 = mlp.c_proj.weight.detach().float().to(dev)
        b2_0 = mlp.c_proj.bias.detach().float().to(dev)
        ls2 = get_ls2_vec(blk, dev)

        w1_p = w1_0 + parent_sol["dW1"].to(dev).float()
        b1_p = b1_0 + parent_sol["db1"].to(dev).float()
        w2_p = w2_0 + parent_sol["dW2"].to(dev).float()
        b2_p = b2_0 + parent_sol["db2"].to(dev).float()

        h_gpu = h_fit.float().to(dev)
        with torch.no_grad():
            c_parent = eval_unique_slots(h_gpu, slots_parent)
            c_child = eval_unique_slots(h_gpu, slots_child)
            dc_tgt = c_child - c_parent
            dc_ms = float(dc_tgt.square().sum(dim=1).mean())
            if dc_ms <= 1e-12:
                return {k: v.clone() if torch.is_tensor(v) else v for k, v in parent_sol.items()}
            denom = dc_ms + (self.eps0_rms ** 2)

            # Parent prediction on h_gpu
            yp_chunks = []
            for hc in h_gpu.split(8192):
                yp_chunks.append(ls2 * F.linear(mlp.gelu(F.linear(hc, w1_p, b1_p)), w2_p, b2_p))
            y_parent = torch.cat(yp_chunks, dim=0)

            # Restrict active update support to parent's active neurons (union small top-gradient pool if very sparse)
            p_norms = torch.sqrt(
                parent_sol["dW1"].to(dev).square().sum(dim=1)
                + parent_sol["db1"].to(dev).square()
                + parent_sol["dW2"].to(dev).square().sum(dim=0)
            )
            supp_mask = (p_norms > 0.0).float()

        dw1 = torch.zeros_like(w1_0, requires_grad=True)
        db1 = torch.zeros_like(b1_0, requires_grad=True)
        dw2 = torch.zeros_like(w2_0, requires_grad=True)
        db2 = torch.zeros_like(b2_0, requires_grad=True)
        opt = torch.optim.AdamW([dw1, db1, dw2, db2], lr=lr, weight_decay=0.0)
        rng = torch.Generator(device=dev).manual_seed(seed)
        n_tok = len(h_gpu)

        for st in range(1, steps + 1):
            idx = torch.randint(0, n_tok, (min(batch_size, n_tok),), generator=rng, device=dev)
            hb = h_gpu[idx]
            opt.zero_grad(set_to_none=True)
            u = F.linear(hb, w1_p + dw1 * supp_mask[:, None], b1_p + db1 * supp_mask)
            ym = ls2 * F.linear(mlp.gelu(u), w2_p + dw2 * supp_mask[None, :], b2_p + db2)
            diff_nat = ym - y_parent[idx]
            loss_rec = (diff_nat - dc_tgt[idx]).square().sum(dim=1).mean() / denom
            loss_tr = 1e-4 * (dw1.square().sum() + db1.square().sum() + dw2.square().sum() + db2.square().sum())
            (loss_rec + loss_tr).backward()
            torch.nn.utils.clip_grad_norm_([dw1, db1, dw2, db2], 2.0)
            opt.step()

        with torch.no_grad():
            return {
                "dW1": (parent_sol["dW1"].to(dev) + dw1 * supp_mask[:, None]).detach().cpu(),
                "db1": (parent_sol["db1"].to(dev) + db1 * supp_mask).detach().cpu(),
                "dW2": (parent_sol["dW2"].to(dev) + dw2 * supp_mask[None, :]).detach().cpu(),
                "db2": (parent_sol["db2"].to(dev) + db2).detach().cpu(),
                "k_active": int(supp_mask.sum()),
                "sparsity_active_frac": parent_sol["sparsity_active_frac"],
            }

    def compile_sequential_configuration(
        self,
        cfg: dict,
        parent_compiled: Optional[dict] = None,
        parent_cfg: Optional[dict] = None,
        seed_offset: int = 0,
    ) -> dict:
        """
        Sequential B5 -> B12 compilation on REAL per-task balanced arrival states from `search_fit`.
        If `parent_compiled` and `parent_cfg` are given, blocks unaffected by `mutated_fids` reuse
        the parent weights, while mutated blocks update differentially (followed by downstream sequential refit).
        """
        v = self.wrapper.visual
        bidx = self.wrapper.block_indices
        hb4_fit = self.split_data["search_fit"]["hb4"]
        mut_blocks = {self.catalog[f]["block"] for f in cfg.get("mutated_fids", [])}

        if parent_compiled is not None and parent_cfg is not None and not mut_blocks:
            return {
                "native": dict(parent_compiled["native"]),
                "rw": dict(parent_compiled["rw"]),
                "fit_states": dict(parent_compiled["fit_states"]),
            }

        first_mut_b = min(mut_blocks) if mut_blocks else 999

        native_by_l, rw_by_l, fit_states_by_b = {}, {}, {}
        for l_idx, b in enumerate(BLOCKS_8):
            blk = v.transformer.resblocks[bidx[l_idx]]
            slots_c, alpha_c = self.decode_config_block_slots(cfg, b)
            rw_by_l[l_idx] = slots_c

            if parent_compiled is not None and parent_cfg is not None:
                if b not in mut_blocks:
                    native_by_l[l_idx] = parent_compiled["native"][l_idx]
                    fit_states_by_b[b] = parent_compiled["fit_states"][b]
                    continue
                if b == first_mut_b:
                    h_seq = parent_compiled["fit_states"][b]
                else:
                    h_seq = propagate_compiled_ln2(
                        self.wrapper, hb4_fit, l_idx, native_params_by_layer=native_by_l
                    )[:, self.tok_84_orig, :].reshape(-1, 768)
                fit_states_by_b[b] = h_seq
                slots_p, _ = self.decode_config_block_slots(parent_cfg, b)
                sol = self.mutate_block_differential(
                    blk, parent_compiled["native"][l_idx], h_seq, slots_p, slots_c,
                    steps=160, lr=1.2e-4, seed=4026 + seed_offset + b,
                )
                native_by_l[l_idx] = sol
                continue

            if l_idx == 0:
                h_seq = torch.cat(
                    (self.probes["splits"]["train_fp_a"]["h"][b], self.probes["splits"]["train_fp_b"]["h"][b]), dim=0
                ).reshape(-1, 768)
            else:
                h_seq = propagate_compiled_ln2(
                    self.wrapper, hb4_fit, l_idx, native_params_by_layer=native_by_l
                )[:, self.tok_84_orig, :].reshape(-1, 768)
            fit_states_by_b[b] = h_seq

            # Solve using calibrated per-block lam_by_block[b] on sequential arrival states
            h_base_b = torch.cat(
                (self.probes["splits"]["train_fp_a"]["h"][b], self.probes["splits"]["train_fp_b"]["h"][b]), dim=0
            ).reshape(-1, 768)
            h_opt = h_seq if l_idx == 0 else torch.cat((h_base_b[::2], h_seq[::2]), dim=0)
            sol = solve_sparse_native_mlp(
                blk, h_opt, slots_c, self.eps0_rms,
                lam=self.lam_by_block[b], gamma=1e-4, lr=2e-4, prox_steps=500, polish_steps=160,
                seed=4026 + seed_offset + b, fail_on_empty_support=False,
            )
            native_by_l[l_idx] = sol

        return {"native": native_by_l, "rw": rw_by_l, "fit_states": fit_states_by_b}

    @torch.no_grad()
    def solve_spd_functional_qp_baseline(
        self,
        tasks: Tuple[int, ...],
        geometry: str = "lorentz",
        mu_prior: float = 0.05,
        lam_max: float = 1.25,
        n_proj_gd_steps: int = 200,
    ) -> dict:
        """
        P1-5 Compliant Linear Functional QP Baseline:
        Uses the COMPLETE, UNCUT per-block functional Gram matrix across all decoded factors in S_l
        so the quadratic Hessian H_l is STRICTLY symmetric positive definite (min_eig >= mu_prior > 0).
        """
        v = self.wrapper.visual
        bidx = self.wrapper.block_indices
        hb4_fit = self.split_data["search_fit"]["hb4"]
        tid_fit = self.split_data["search_fit"]["task_ids"]

        base_cfg = self.build_anchor_config(tasks, geometry=geometry, gain=1.0)
        mdl = self.models[geometry]
        native_by_l, rw_by_l = {}, {}
        min_eig_all = float("inf")
        qp_weights_by_b = {}

        for l_idx, b in enumerate(BLOCKS_8):
            blk = v.transformer.resblocks[bidx[l_idx]]
            if l_idx == 0:
                h_arr = propagate_compiled_ln2(self.wrapper, hb4_fit, 0, native_params_by_layer=None)[:, self.tok_84_orig[self.tok_sub_42], :]
            else:
                h_arr = propagate_compiled_ln2(self.wrapper, hb4_fit, l_idx, native_params_by_layer=native_by_l)[:, self.tok_84_orig[self.tok_sub_42], :]

            bas = self.micro["basis_by_block"][b]
            fids_b = self.micro["fids_by_block"][b]
            sel_idx_pos = [pos for pos, fid in enumerate(fids_b) if self.catalog[fid]["task_idx"] in set(tasks)]
            sel_fids = [fids_b[p] for p in sel_idx_pos]
            n_sel = len(sel_fids)

            z_s = self.anchors[geometry][sel_fids].to(DEVICE)
            sp_s = self.polarity[geometry][sel_fids].to(DEVICE)
            alphas_s = mdl.decode_block(z_s, sp_s, b)  # [N_sel, M_l]

            # Build per-task COMPLETE PSD functional Gram G_{t,l} on current arrival states h_arr
            r_u = bas["prim_r"].to(DEVICE)
            b_u = bas["prim_b"].to(DEVICE)
            tau_u = bas["prim_tau"].to(DEVICE)
            w_u = bas["prim_w"].to(DEVICE)
            ww_u = (w_u @ w_u.T).double()
            r_d = bas["R_mat"].to(DEVICE).double()
            a_d = alphas_s.double()

            h_tot = torch.zeros((n_sel, n_sel), device=DEVICE, dtype=torch.float64)
            g_lin = torch.zeros(n_sel, device=DEVICE, dtype=torch.float64)
            for t in tasks:
                ht = h_arr[tid_fit == t].reshape(-1, 768).to(DEVICE)
                n_tok_t = float(len(ht))
                m_uniq_t = torch.zeros((bas["p_l_unique"], bas["p_l_unique"]), device=DEVICE, dtype=torch.float64)
                for hc in ht.split(2048):
                    pre = F.linear(hc, r_u, b_u)
                    au = (pre * (pre > tau_u)).double()
                    m_uniq_t.addmm_(au.T, au)
                m_uniq_t.mul_(ww_u / n_tok_t)
                m_pkt_t = r_d.T @ m_uniq_t @ r_d
                g_fac_t = a_d @ m_pkt_t @ a_d.T  # Complete, uncut PSD [N_sel, N_sel]
                g_fac_t = 0.5 * (g_fac_t + g_fac_t.T)

                t_mask = torch.tensor([1.0 if self.catalog[f]["task_idx"] == t else 0.0 for f in sel_fids], device=DEVICE, dtype=torch.float64)
                denom_t = float(t_mask @ g_fac_t @ t_mask) + (self.eps0_rms ** 2)
                wt_t = 1.0 / (float(len(tasks)) * denom_t)
                h_tot.add_(g_fac_t * wt_t)
                g_lin.add_((g_fac_t @ t_mask) * wt_t)

            h_spd = 0.5 * (h_tot + h_tot.T) + mu_prior * torch.eye(n_sel, device=DEVICE, dtype=torch.float64)
            min_ev = float(torch.linalg.eigvalsh(h_spd).min())
            min_eig_all = min(min_eig_all, min_ev)
            assert min_ev >= mu_prior * 0.99, f"QP matrix not SPD: {min_ev}"

            # Solve box-constrained convex QP: min 0.5 lam^T H_spd lam - (g_lin + mu_prior * init)^T lam
            q_vec = g_lin + mu_prior * (torch.ones(n_sel, device=DEVICE, dtype=torch.float64) / float(len(tasks)))
            lam_w = (torch.ones(n_sel, device=DEVICE, dtype=torch.float64) / float(len(tasks)))
            l_lip = float(torch.linalg.eigvalsh(h_spd).max())
            step_eta = 1.0 / max(l_lip, 1e-6)
            for _ in range(n_proj_gd_steps):
                grad = h_spd @ lam_w - q_vec
                lam_w = (lam_w - step_eta * grad).clamp(0.0, lam_max)

            alpha_qp = (alphas_s.T @ lam_w.float())
            qp_w_map = {fid: float(lam_w[i]) for i, fid in enumerate(sel_fids)}
            b_const = self.explicit_constant_bias_from_weights(tasks, b, qp_w_map)
            slots_qp = collapse_alpha_to_unique_rw_slots(alpha_qp, bas, bias_const=b_const, device=DEVICE)
            rw_by_l[l_idx] = slots_qp
            qp_weights_by_b[f"B{b}"] = {"mean_lam": round(float(lam_w.mean()), 4), "min_eigval_H": round(min_ev, 6)}

            with torch.enable_grad():
                h_fit_flat = h_arr.reshape(-1, 768)
                sol = solve_sparse_native_mlp(
                    blk, h_fit_flat, slots_qp, self.eps0_rms,
                    lam=self.lam_by_block[b], gamma=1e-4, lr=2e-4, prox_steps=500, polish_steps=160,
                    seed=6026 + b, fail_on_empty_support=False,
                )
            native_by_l[l_idx] = sol

        return {
            "native": native_by_l,
            "rw": rw_by_l,
            "strictly_spd_min_eigval": round(min_eig_all, 6),
            "per_block": qp_weights_by_b,
        }

    @torch.no_grad()
    def evaluate_task_objective_vector(
        self,
        native_by_layer: dict,
        role_split: str,
    ) -> dict:
        """
        Evaluate compiled native MLP weights independently per task on stratified `role_split` images
        using fixed task classification heads H_t. Returns per-task CE loss vector & accuracy vector.
        """
        v = self.wrapper.visual
        bidx = self.wrapper.block_indices
        per_task = self.split_data[role_split]["per_task"]
        ce_vec, acc_vec = {}, {}

        with torch.amp.autocast(device_type="cuda", enabled=False):
            for tname, pack in per_task.items():
                hb4 = pack["hb4"].to(DEVICE)
                lbl = pack["labels"].to(DEVICE)
                head = self.heads[tname]
                x = hb4.float()
                for l in range(len(BLOCKS_8)):
                    blk = v.transformer.resblocks[bidx[l]]
                    mlp = blk.mlp
                    xm = x + blk.ls_1(blk.attention(blk.ln_1(x)))
                    hl = blk.ln_2(xm)
                    pr = native_by_layer[l]
                    w1 = mlp.c_fc.weight.float() + pr["dW1"].to(DEVICE).float()
                    b1 = mlp.c_fc.bias.float() + pr["db1"].to(DEVICE).float()
                    w2 = mlp.c_proj.weight.float() + pr["dW2"].to(DEVICE).float()
                    b2 = mlp.c_proj.bias.float() + pr["db2"].to(DEVICE).float()
                    yl = blk.ls_2(F.linear(mlp.gelu(F.linear(hl, w1, b1)), w2, b2)).float()
                    x = xm + yl
                xf = x.permute(1, 0, 2)
                xf = xf.mean(dim=1) if v.global_average_pool else xf[:, 0]
                xf = v.ln_post(xf)
                if v.proj is not None:
                    xf = xf @ v.proj.float()
                logits = head(xf)
                ce_vec[tname] = round(float(F.cross_entropy(logits, lbl)), 5)
                acc_vec[tname] = round(100.0 * float((logits.argmax(dim=-1) == lbl).float().mean()), 3)

        return {
            "ce_vector": ce_vec,
            "ce_mean": round(float(np.mean(list(ce_vec.values()))), 5),
            "acc_vector": acc_vec,
            "acc_mean": round(float(np.mean(list(acc_vec.values()))), 3),
        }
