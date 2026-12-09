from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch


class CapabilityLedger:
    """
    MHRON 5.0 Native Parameter Carrier & Algebraic Identity Ledger:
      - Zero DRW neural network; zero parameter generation
      - Exact identity writeback across B5..B12 (8 layers):
          P_{t,l,u} = sum_i a_{t,l,i,u} S_{l,i}(Delta p_{t,l,i})
          Delta W_{t,l} = sum_u P_{t,l,u} + P_{t,l,null} + db2_{t,l}
      - Stores per-instance (z_i, p_i, a_{i,u}, eta_i) for Stage-3 continuous-field EC
        Lambda_xi(t, z_i, p_i, u), while cleanly separating B5..B11 vs B12 metrics.
    """

    def __init__(
        self,
        z_u: torch.Tensor,
        rho_u: torch.Tensor,
        active_region_mask: torch.Tensor,
        q_active: torch.Tensor,
        z_i: torch.Tensor,
        p_i: torch.Tensor,
        a_hard_reg: torch.Tensor,
        a_hard_null: torch.Tensor,
        eta_flat: torch.Tensor,
        act_mask: torch.Tensor,
        dW1_exp: torch.Tensor,
        db1_exp: torch.Tensor,
        dW2_exp: torch.Tensor,
        db2_exp: torch.Tensor,
        res_dW1: Optional[torch.Tensor] = None,
        res_db1: Optional[torch.Tensor] = None,
        res_dW2: Optional[torch.Tensor] = None,
    ):
        self.z_u = z_u.detach().cpu()
        self.rho_u = rho_u.detach().cpu()
        self.active_region_mask = active_region_mask.detach().cpu()
        self.q_active = q_active.detach().cpu()

        self.z_i = z_i.detach().cpu()
        self.p_i = p_i.detach().cpu()
        self.eta_flat = eta_flat.detach().cpu()
        self.act_mask = act_mask.detach().cpu()
        self.a_hard_null = a_hard_null.detach().cpu()

        # Store sparse CSR/COO attribution entries for active edges
        nz = torch.nonzero(a_hard_reg.detach().cpu() > 1e-8, as_tuple=False)
        self.edge_t = nz[:, 0]
        self.edge_p = nz[:, 1]
        self.edge_u = nz[:, 2]
        self.edge_a = a_hard_reg.detach().cpu()[self.edge_t, self.edge_p, self.edge_u]

        # Full native deltas [T, L=8, ...] covering B5..B12 (B12 = slot 7 kept cleanly)
        self.dW1_exp = dW1_exp.detach().cpu().float()
        self.db1_exp = db1_exp.detach().cpu().float()
        self.dW2_exp = dW2_exp.detach().cpu().float()
        self.db2_exp = db2_exp.detach().cpu().float()
        self.res_dW1 = res_dW1.detach().cpu().float() if res_dW1 is not None else torch.zeros_like(self.dW1_exp)
        self.res_db1 = res_db1.detach().cpu().float() if res_db1 is not None else torch.zeros_like(self.db1_exp)
        self.res_dW2 = res_dW2.detach().cpu().float() if res_dW2 is not None else torch.zeros_like(self.dW2_exp)

    @property
    def num_tasks(self) -> int:
        return int(self.dW1_exp.shape[0])

    @property
    def num_layers(self) -> int:
        return int(self.dW1_exp.shape[1])

    def _effective_slot_scales(
        self,
        lambda_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        lambda_null: float = 1.0,
    ) -> torch.Tensor:
        """
        Compute per-(t, l, neuron) total EC modulation scale:
          w_{t,p} = sum_u a_{t,p,u} * Lambda_xi(t, z_i, p_i, u) + a_{t,p,null} * lambda_null
        When lambda_fn is None and lambda_null == 1.0, w_{t,p} == 1.0 identically (conservation).
        """
        T, L = self.num_tasks, self.num_layers
        P = L * 3072
        if lambda_fn is None and abs(lambda_null - 1.0) < 1e-12:
            return torch.ones((T, L, 3072), dtype=torch.float32)

        w_flat = torch.zeros((T * P,), dtype=torch.float32)
        if self.edge_a.numel() > 0:
            if lambda_fn is None:
                lam_e = torch.ones_like(self.edge_a)
            else:
                z_e = self.z_i[self.edge_t, self.edge_p]
                p_e = self.p_i[self.edge_t, self.edge_p]
                lam_e = lambda_fn(self.edge_t, z_e, p_e, self.edge_u, self.edge_a).float()
            tp_idx = self.edge_t * P + self.edge_p
            w_flat.index_add_(0, tp_idx, self.edge_a * lam_e)

        w_tp = w_flat.view(T, L, 3072) + self.a_hard_null.view(T, L, 3072) * float(lambda_null)
        return w_tp

    def reconstruct_single_task(self, task_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact algebraic single-task writeback across B5..B12 via conserved ledger partition."""
        T, L = self.num_tasks, self.num_layers
        P = L * 3072
        a_sum = torch.zeros((P,), dtype=torch.float32)
        m_t = self.edge_t == task_idx
        if bool(m_t.any().item()):
            a_sum.index_add_(0, self.edge_p[m_t], self.edge_a[m_t])
        w_active = (a_sum.view(L, 3072) + self.a_hard_null[task_idx].view(L, 3072))

        act_dW1 = self.dW1_exp[task_idx] - self.res_dW1[task_idx]
        act_db1 = self.db1_exp[task_idx] - self.res_db1[task_idx]
        act_dW2 = self.dW2_exp[task_idx] - self.res_dW2[task_idx]

        dW1 = w_active.unsqueeze(-1) * act_dW1 + self.res_dW1[task_idx]
        db1 = w_active * act_db1 + self.res_db1[task_idx]
        dW2 = w_active.unsqueeze(1) * act_dW2 + self.res_dW2[task_idx]
        db2 = self.db2_exp[task_idx]
        return dW1, db1, dW2, db2

    def apply_ec_field(
        self,
        lambda_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        null_policy: str = "keep_avg",
        lambda_null: Optional[float] = None,
        task_weights_res: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Stage-3 EC native merge control interface:
          Delta p_merge = sum_t [sum_u a_{t,l,i,u} Lambda_xi(t, z_i, p_i, u) + a_{t,null} lam_null] * Delta p_act + res
        Explicit `null_policy` in {"drop", "keep_avg", "keep_full"} unless `lambda_null` is set explicitly:
          - "drop":      lambda_null = 0.0 (explicit filtering of unassigned parameters)
          - "keep_avg":  lambda_null = 1.0 / T (average unassigned residual across tasks)
          - "keep_full": lambda_null = 1.0 (full sum of unassigned parameters)
        """
        T, L = self.num_tasks, self.num_layers
        if lambda_null is None:
            assert null_policy in ("drop", "keep_avg", "keep_full")
            if null_policy == "drop":
                lam_n = 0.0
            elif null_policy == "keep_avg":
                lam_n = 1.0 / float(T)
            else:
                lam_n = 1.0
        else:
            lam_n = float(lambda_null)

        w_tp = self._effective_slot_scales(lambda_fn=lambda_fn, lambda_null=lam_n)
        act_dW1 = self.dW1_exp - self.res_dW1
        act_db1 = self.db1_exp - self.res_db1
        act_dW2 = self.dW2_exp - self.res_dW2

        rw = task_weights_res.view(T, 1, 1) if task_weights_res is not None else (torch.ones((T, 1, 1)) / float(T))
        dW1_m = (w_tp.unsqueeze(-1) * act_dW1).sum(dim=0) + (rw.unsqueeze(-1) * self.res_dW1).sum(dim=0)
        db1_m = (w_tp * act_db1).sum(dim=0) + (rw * self.res_db1).sum(dim=0)
        dW2_m = (w_tp.unsqueeze(2) * act_dW2).sum(dim=0) + (rw.unsqueeze(2) * self.res_dW2).sum(dim=0)
        db2_m = (rw * self.db2_exp).sum(dim=0)
        return dW1_m, db1_m, dW2_m, db2_m

    @torch.no_grad()
    def audit_null_policies(
        self,
        h_val: Sequence[torch.Tensor],
        W1_0: torch.Tensor,
        b1_0: torch.Tensor,
        w0_eff: torch.Tensor,
        gelu_fns: Sequence[object],
        ls2: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """
        Explicit Stage-3 Null policy sensitivity audit (drop vs keep_avg vs keep_full) under uniform region weights:
        measures Null carrier parameter energy share and downstream layer MLP functional delta vs keep_avg.
        """
        T, L = self.num_tasks, self.num_layers
        device = W1_0.device
        act_dW1 = self.dW1_exp - self.res_dW1
        act_db1 = self.db1_exp - self.res_db1
        act_dW2 = self.dW2_exp - self.res_dW2
        tot_p2 = float((act_dW1 ** 2).sum().item() + (act_dW2 ** 2).sum().item() + 1e-12)
        null_m = self.a_hard_null.view(T, L, 3072)
        null_p2 = float(((null_m.unsqueeze(-1) * act_dW1) ** 2).sum().item() + ((null_m.unsqueeze(2) * act_dW2) ** 2).sum().item())

        res_out = {"null_param_energy_share": null_p2 / tot_p2, "null_mean_weight": float(self.a_hard_null[self.act_mask].mean().item())}
        outs_by_pol = {}
        for pol in ("drop", "keep_avg", "keep_full"):
            dw1_m, db1_m, dw2_m, db2_m = self.apply_ec_field(lambda_fn=None, null_policy=pol)
            dw1_m, db1_m, dw2_m, db2_m = dw1_m.to(device), db1_m.to(device), dw2_m.to(device), db2_m.to(device)
            layer_vecs = []
            for l in range(L):
                hl = h_val[l].float().to(device)
                a0 = gelu_fns[l](torch.nn.functional.linear(hl, W1_0[l], b1_0[l]))
                am = gelu_fns[l](torch.nn.functional.linear(hl, W1_0[l] + dw1_m[l], b1_0[l] + db1_m[l]))
                dw2_eff_l = dw2_m[l].t() * ls2[l].unsqueeze(0) if ls2 is not None else dw2_m[l].t()
                db2_eff_l = db2_m[l] * ls2[l] if ls2 is not None else db2_m[l]
                y_l = (am - a0) @ w0_eff[l] + am @ dw2_eff_l + db2_eff_l
                layer_vecs.append(y_l.reshape(-1))
            outs_by_pol[pol] = torch.cat(layer_vecs)

        ref_norm = outs_by_pol["keep_avg"].norm().clamp_min(1e-8)
        res_out["rel_func_diff_drop_vs_keep_avg"] = float(((outs_by_pol["drop"] - outs_by_pol["keep_avg"]).norm() / ref_norm).item())
        res_out["rel_func_diff_keep_full_vs_keep_avg"] = float(((outs_by_pol["keep_full"] - outs_by_pol["keep_avg"]).norm() / ref_norm).item())
        return res_out

    def verify_g5_writeback(self, tol: float = 1e-6) -> Dict[str, object]:
        """
        Verify structural invariant G5: conserved partition strictly reconstructs original expert deltas
        to machine precision across BOTH B5..B11 (slots 0..6) and B12 (slot 7).
        """
        max_b5_b11 = 0.0
        max_b12 = 0.0
        per_task = {}
        for t in range(self.num_tasks):
            rw1, rb1, rw2, rb2 = self.reconstruct_single_task(t)
            err_mid = max(
                float((rw1[:7] - self.dW1_exp[t, :7]).abs().max().item()),
                float((rb1[:7] - self.db1_exp[t, :7]).abs().max().item()),
                float((rw2[:7] - self.dW2_exp[t, :7]).abs().max().item()),
                float((rb2[:7] - self.db2_exp[t, :7]).abs().max().item()),
            )
            err_b12 = max(
                float((rw1[7] - self.dW1_exp[t, 7]).abs().max().item()),
                float((rb1[7] - self.db1_exp[t, 7]).abs().max().item()),
                float((rw2[7] - self.dW2_exp[t, 7]).abs().max().item()),
                float((rb2[7] - self.db2_exp[t, 7]).abs().max().item()),
            )
            max_b5_b11 = max(max_b5_b11, err_mid)
            max_b12 = max(max_b12, err_b12)
            per_task[t] = {"b5_b11_max_err": err_mid, "b12_max_err": err_b12}
        return {
            "max_err_b5_b11": max_b5_b11,
            "max_err_b12": max_b12,
            "per_task": per_task,
            "pass": (max_b5_b11 < tol) and (max_b12 < tol),
        }

    def state_dict(self) -> dict:
        return {
            "z_u": self.z_u,
            "rho_u": self.rho_u,
            "active_region_mask": self.active_region_mask,
            "q_active": self.q_active,
            "z_i": self.z_i,
            "p_i": self.p_i,
            "eta_flat": self.eta_flat,
            "act_mask": self.act_mask,
            "a_hard_null": self.a_hard_null,
            "edge_t": self.edge_t,
            "edge_p": self.edge_p,
            "edge_u": self.edge_u,
            "edge_a": self.edge_a,
            "dW1_exp": self.dW1_exp,
            "db1_exp": self.db1_exp,
            "dW2_exp": self.dW2_exp,
            "db2_exp": self.db2_exp,
            "res_dW1": self.res_dW1,
            "res_db1": self.res_db1,
            "res_dW2": self.res_dW2,
        }
