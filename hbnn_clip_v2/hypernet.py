import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hbnn_layers import SharedCapabilityNetwork


class BoundedColLinear(nn.Module):
    """
    Linear layer without bias whose column norms are strictly bounded in [1e-4, g_max]
    via w[:, j] = g_j * v[:, j] / ||v[:, j]||_2, with direct non-saturating gain parameter g_j.
    Prevents unbounded gain amplification bypass of R_share while avoiding sigmoid-tail freeze.
    """

    def __init__(self, in_features: int, out_features: int, g_max: float = 2.0, init_g: float = 1.0):
        super().__init__()
        assert 1e-4 <= init_g <= g_max, f"init_g ({init_g}) must be in [1e-4, g_max ({g_max})]"
        self.in_features = in_features
        self.out_features = out_features
        self.g_max = float(g_max)

        v = torch.randn(out_features, in_features)
        v = F.normalize(v, p=2, dim=0)
        self.weight = nn.Parameter(v)
        self.g = nn.Parameter(torch.full((in_features,), float(init_g)))

    def effective_weight(self) -> torch.Tensor:
        w_dir = F.normalize(self.weight, p=2, dim=0, eps=1e-8)
        g = self.g.clamp(min=1e-4, max=self.g_max)  # [in_features]
        return w_dir * g.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight())


class HBNNHyperNetwork(nn.Module):
    """
    v2.1 HBNN Shared Hypernetwork:
      - Carrier Encoder E_theta: 1537 -> 256 -> 256 (shared across layers & tasks)
      - Global Capability Network H_theta: 16 -> 128 -> 128 (Hyperbolic BFC or Analytic Euclidean)
      - Task Control Points Z_t: [K, 16] per task (no weight decay, radius-projected)
      - Conditional Nonlinear Decoder: h_i(z) = SiLU(e_i + W_u u(z)), m = sum_k [h_i(z_k) - h_i(0)], dq = W_out m
    All hypernetwork parameters and computations run in FP32.
    """

    def __init__(
        self,
        clip_visual: nn.Module,
        num_tasks: int = 4,
        num_states: int = 8,
        ctrl_dim: int = 16,
        bfc_hidden_dim: int = 128,
        carrier_hidden_dim: int = 256,
        block_indices: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11),
        geometry: str = "hyperbolic",
        c: float = 1.0,
        r_max: float = 6.0,
        wu_g_max: float = 2.0,
        wu_init_g: float = 1.0,
        wout_g_max: float = 2.0,
        wout_init_g: float = 0.03,
        init_ctrl_std: float = 0.03,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.K = num_states
        self.ctrl_dim = ctrl_dim
        self.bfc_out_dim = bfc_hidden_dim
        self.carrier_hidden_dim = carrier_hidden_dim
        self.block_indices = block_indices
        self.geometry = geometry
        self.c = float(c)
        self.r_max = float(r_max)
        self.use_checkpoint = use_checkpoint

        # Extract static carrier descriptors Q0 [L, M, 1537] and base Frobenius norms
        q0_list, w1_norms, w2_norms = [], [], []
        with torch.no_grad():
            for idx in block_indices:
                mlp = clip_visual.transformer.resblocks[idx].mlp
                w1 = mlp.c_fc.weight.detach().float()       # [3072, 768]
                w2 = mlp.c_proj.weight.detach().float()     # [768, 3072]
                b1 = mlp.c_fc.bias.detach().float().unsqueeze(-1)  # [3072, 1]
                q0_l = torch.cat([w1, w2.t(), b1], dim=-1)  # [3072, 1537]
                q0_list.append(q0_l)
                w1_norms.append(torch.linalg.norm(w1, ord="fro"))
                w2_norms.append(torch.linalg.norm(w2, ord="fro"))

            q0 = torch.stack(q0_list, dim=0)  # [L, M, 1537]
            mean = q0.mean(dim=(0, 1), keepdim=True)
            std = q0.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
            q0_norm = (q0 - mean) / std

        self.register_buffer("Q0_norm", q0_norm)
        self.register_buffer("w1_base_norms", torch.stack(w1_norms))  # [L]
        self.register_buffer("w2_base_norms", torch.stack(w2_norms))  # [L]

        # Shared carrier encoder E_theta (FP32)
        self.carrier_encoder = nn.Sequential(
            nn.Linear(1537, carrier_hidden_dim),
            nn.LayerNorm(carrier_hidden_dim),
            nn.SiLU(),
            nn.Linear(carrier_hidden_dim, carrier_hidden_dim),
        )

        # Global shared BFC / Analytic Euclidean network H_theta (FP32)
        self.capability_net = SharedCapabilityNetwork(
            in_dim=ctrl_dim,
            hidden_dim=bfc_hidden_dim,
            out_dim=bfc_hidden_dim,
            geometry=geometry,
            c=c,
        )

        # Bounded-gain conditional decoder (FP32)
        self.W_u = BoundedColLinear(bfc_hidden_dim, carrier_hidden_dim, g_max=wu_g_max, init_g=wu_init_g)
        self.W_out = BoundedColLinear(carrier_hidden_dim, 1536, g_max=wout_g_max, init_g=wout_init_g)

        # Task control states Z_t: [K, ctrl_dim] per task (zero weight decay)
        self.controls = nn.ParameterList([
            nn.Parameter(torch.randn(num_states, ctrl_dim) * init_ctrl_std)
            for _ in range(num_tasks)
        ])

    def encode_carriers(self) -> torch.Tensor:
        return self.carrier_encoder(self.Q0_norm)  # [L, M, d_h]

    def _decode_layer(self, e_l: torch.Tensor, wu_k: torch.Tensor, wu_0: torch.Tensor) -> torch.Tensor:
        # e_l: [M, d_h], wu_k: [K, d_h], wu_0: [1, d_h]
        h0 = F.silu(e_l + wu_0)  # [M, d_h]
        hk = F.silu(e_l.unsqueeze(1) + wu_k.unsqueeze(0))  # [M, K, d_h]
        m_l = (hk - h0.unsqueeze(1)).sum(dim=1)  # [M, d_h]
        return self.W_out(m_l)  # [M, 1536]

    def forward_task_deltas(
        self, task_id: int, cached_e: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute differentiable weight deltas for a single task across B5..B12 MLP.
        Returns:
          dW1: [L, 3072, 768]
          dW2: [L, 768, 3072]
          info: dict of diagnostics (radii, eta_l, du)
        """
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            e = cached_e if cached_e is not None else self.encode_carriers()  # [L, M, d_h]
            v_t = self.controls[task_id]  # [K, ctrl_dim]
            v_zero = torch.zeros((1, self.ctrl_dim), device=v_t.device, dtype=v_t.dtype)

            u_k, diag_k = self.capability_net(v_t)      # [K, 128]
            u_0, _ = self.capability_net(v_zero)        # [1, 128]

            wu_k = self.W_u(u_k)  # [K, d_h]
            wu_0 = self.W_u(u_0)  # [1, d_h]

            if self.use_checkpoint and torch.is_grad_enabled():
                dq_layers = [
                    checkpoint(self._decode_layer, e[l], wu_k, wu_0, use_reentrant=False)
                    for l in range(e.shape[0])
                ]
                dq = torch.stack(dq_layers, dim=0)  # [L, M, 1536]
            else:
                h0 = F.silu(e + wu_0.view(1, 1, -1))  # [L, M, d_h]
                hk = F.silu(e.unsqueeze(2) + wu_k.view(1, 1, self.K, -1))  # [L, M, K, d_h]
                m = (hk - h0.unsqueeze(2)).sum(dim=2)  # [L, M, d_h]
                dq = self.W_out(m)  # [L, M, 1536]

            dW1 = dq[..., :768]  # [L, 3072, 768]
            dW2 = dq[..., 768:].transpose(-1, -2).contiguous()  # [L, 768, 3072]

            with torch.no_grad():
                dW1_norms = torch.linalg.norm(dW1.reshape(dW1.shape[0], -1), dim=-1)
                dW2_norms = torch.linalg.norm(dW2.reshape(dW2.shape[0], -1), dim=-1)
                eta1 = dW1_norms / self.w1_base_norms
                eta2 = dW2_norms / self.w2_base_norms
                eta_all = torch.sqrt(dW1_norms ** 2 + dW2_norms ** 2) / torch.sqrt(
                    self.w1_base_norms ** 2 + self.w2_base_norms ** 2
                )
                info = {
                    "r_ctrl": diag_k["r_ctrl"],
                    "r_bfc1": diag_k["r_bfc1"],
                    "r_bfc2": diag_k["r_bfc2"],
                    "alpha1_max": diag_k["alpha1_max"],
                    "alpha2_max": diag_k["alpha2_max"],
                    "eta1": eta1,
                    "eta2": eta2,
                    "eta_layer": eta_all,
                    "du": (u_k - u_0).detach(),
                }
            return dW1, dW2, info

    @torch.no_grad()
    def forward_single_state_delta(self, task_id: int, state_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute static FP32 delta (dW1, dW2) for a single control state k of task t."""
        e = self.encode_carriers()
        v_k = self.controls[task_id][state_k : state_k + 1]
        v_zero = torch.zeros((1, self.ctrl_dim), device=v_k.device, dtype=v_k.dtype)
        u_k, _ = self.capability_net(v_k)
        u_0, _ = self.capability_net(v_zero)
        wu_k = self.W_u(u_k)  # [1, d_h]
        wu_0 = self.W_u(u_0)  # [1, d_h]
        h0 = F.silu(e + wu_0.view(1, 1, -1))
        hk = F.silu(e + wu_k.view(1, 1, -1))
        dq = self.W_out(hk - h0)  # [L, M, 1536]
        dW1 = dq[..., :768].float()
        dW2 = dq[..., 768:].transpose(-1, -2).contiguous().float()
        return dW1, dW2

    @torch.no_grad()
    def cache_all_state_hidden(self) -> torch.Tensor:
        """
        Precompute M_{t,k,l,i} = silu(e + W_u u(z_{t,k})) - silu(e + W_u u(0))
        Returns tensor of shape [num_tasks, K, L, M, d_h] in FP32 (~0.81 GB for 4 tasks, K=8).
        """
        e = self.encode_carriers()
        v_zero = torch.zeros((1, self.ctrl_dim), device=e.device, dtype=e.dtype)
        u_0, _ = self.capability_net(v_zero)
        wu_0 = self.W_u(u_0)
        h0 = F.silu(e + wu_0.view(1, 1, -1))  # [L, M, d_h]
        all_m = []
        for t in range(self.num_tasks):
            u_k, _ = self.capability_net(self.controls[t])  # [K, 128]
            wu_k = self.W_u(u_k)  # [K, d_h]
            hk = F.silu(e.unsqueeze(0) + wu_k[:, None, None, :])  # [K, L, M, d_h]
            all_m.append(hk - h0.unsqueeze(0))
        return torch.stack(all_m, dim=0)  # [T, K, L, M, d_h]

    def shared_regularizer(self, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Joint sparsity R_share on the final 128-dim shared channels Delta u = u(z_{t,k}) - u(0).
        Computed once per joint step across all tasks.
        Returns:
          r_share: scalar tensor
          A_mat: [num_tasks, 128] detached task-channel usage matrix
        """
        with torch.amp.autocast(device_type=self.Q0_norm.device.type, enabled=False):
            v_zero = torch.zeros((1, self.ctrl_dim), device=self.Q0_norm.device, dtype=torch.float32)
            u_0, _ = self.capability_net(v_zero)  # [1, 128]
            a_rows = []
            for t in range(self.num_tasks):
                u_k, _ = self.capability_net(self.controls[t])  # [K, 128]
                du = u_k - u_0  # [K, 128]
                a_t = torch.sqrt((du * du).mean(dim=0) + eps)  # [128]
                a_rows.append(a_t)
            A = torch.stack(a_rows, dim=0)  # [T, 128]
            r_share = torch.sqrt((A * A).sum(dim=0) + eps).sum()
            return r_share, A.detach()

    @torch.no_grad()
    def project_controls(self) -> int:
        """Project control points to ||v||_2 <= r_max and clamp bounded gains. Returns clip count."""
        clips = 0
        for p in self.controls:
            norms = torch.linalg.norm(p.data, dim=-1, keepdim=True)
            mask = norms > self.r_max
            n_clip = int(mask.sum().item())
            if n_clip > 0:
                clips += n_clip
                scale = torch.where(mask, self.r_max / norms.clamp_min(1e-12), torch.ones_like(norms))
                p.data.mul_(scale)
        self.W_u.g.data.clamp_(min=1e-4, max=self.W_u.g_max)
        self.W_out.g.data.clamp_(min=1e-4, max=self.W_out.g_max)
        return clips

    def optimizer_param_groups(
        self, lr_enc: float = 3e-4, lr_bfc: float = 3e-4, lr_ctrl: float = 1e-3, wd_enc: float = 1e-2
    ) -> List[Dict]:
        enc_decay, enc_nodecay = [], []
        for name, p in self.carrier_encoder.named_parameters():
            if "bias" in name or "1." in name:  # LayerNorm weight/bias and Linear bias
                enc_nodecay.append(p)
            else:
                enc_decay.append(p)
        dec_params = list(self.W_u.parameters()) + list(self.W_out.parameters())
        bfc_params = list(self.capability_net.parameters())
        ctrl_params = list(self.controls.parameters())
        return [
            {"params": enc_decay, "lr": lr_enc, "weight_decay": wd_enc, "name": "enc_decay"},
            {"params": enc_nodecay + dec_params, "lr": lr_enc, "weight_decay": 0.0, "name": "enc_dec_nodecay"},
            {"params": bfc_params, "lr": lr_bfc, "weight_decay": 0.0, "name": "bfc"},
            {"params": ctrl_params, "lr": lr_ctrl, "weight_decay": 0.0, "name": "controls"},
        ]
