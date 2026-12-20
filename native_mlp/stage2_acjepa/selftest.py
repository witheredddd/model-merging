"""CPU synthetic smoke checks; no datasets or checkpoints required."""
import torch
from .model import ActionJEPA
from ..stage2_jepa.model import lorentz_inner


def _check_mode(energy_mode: str, amp_scale: float = 1.0):
    torch.manual_seed(42)
    T, D, K, H, L = 17, 24, 4, 32, 8
    model = ActionJEPA(
        d_model=D, num_tokens=T, hidden_dim=H, lorentz_dim=L,
        heads=4, blocks=1, energy_mode=energy_mode, amp_scale=amp_scale,
    )
    h = torch.randn(5, T, D)
    r = torch.randn(K, D) * 0.2
    bias = torch.randn(K) * 0.1
    w = torch.randn(K, D) * 0.2
    source = torch.randn(T, D)
    before = torch.randn(T, D)
    z = model.encoder(h, r, bias, w)
    assert z.shape == (K, L + 1)
    assert torch.allclose(lorentz_inner(z, z), -torch.ones(K), atol=1e-4)
    out = model.predictor(source, before, z, 0.7, 0.25)
    pred = out["delta_normalized"]
    assert pred.shape == (K, T, D)
    assert torch.allclose(out["token_attention"].sum(-1), torch.ones(K), atol=1e-6)
    order = torch.tensor([2, 0, 3, 1])
    perm = model.predictor(source, before, z[order], 0.7, 0.25)["delta_normalized"]
    assert torch.allclose(perm, pred[order], atol=2e-5, rtol=2e-5)
    zero = model.predictor(source, before, z, 0.0, 0.25)["delta_normalized"]
    assert torch.count_nonzero(zero) == 0
    assert torch.equal(model.next_state(before, zero, 1.0), before[None].expand_as(zero))
    assert float((pred[1:] - pred[:1]).abs().mean()) > 1e-7
    target = torch.randn_like(pred)
    (pred - target).abs().mean().backward()
    for module in (model.encoder, model.predictor):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
    key_grad = model.predictor.key_tangent.weight.grad
    assert key_grad is not None and float(key_grad.abs().sum()) > 0
    sd = model.state_dict()
    assert not any("query_seeds" in k or "fermi" in k or "energy_proj" in k for k in sd)

    # Check amplitude response difference between none and mult
    z_scaled = model.encoder(h, r, bias, w * 5.0)
    scale_diff = float((z_scaled - z).abs().max())
    if energy_mode == "none":
        assert scale_diff < 1e-5, f"expected w-scale invariance for none, got {scale_diff}"
    else:
        assert scale_diff > 1e-4, f"expected w-scale sensitivity for mult, got {scale_diff}"
    return scale_diff


def run_selftest():
    diff_none = _check_mode("none", amp_scale=1.0)
    diff_mult = _check_mode("mult", amp_scale=0.1)
    return {
        "lorentz_manifold": True,
        "token_attention_normalized": True,
        "candidate_permutation_equivariance": True,
        "zero_action_identity": True,
        "candidate_selectivity": True,
        "encoder_predictor_geometry_gradients": True,
        "no_energy_proj_branch": True,
        "energy_none_w_scale_diff": diff_none,
        "energy_mult_w_scale_diff": diff_mult,
    }
