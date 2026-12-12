"""Regression checks for signed Write, real JumpReLU STE and context weighting."""
import torch

from stage1_single_read import JumpReLUWithGate, SingleReadTranscoder, execute_canonical
from train_stage1_single_read import ContextPlan, dead_read_loss


def test_activation():
    raw = torch.tensor([[.0008, -.003, .0012]], requires_grad=True)
    tau = torch.full((3,), .001, requires_grad=True)
    act, on = JumpReLUWithGate.apply(raw.relu(), tau, .001)
    torch.testing.assert_close(act, torch.tensor([[0.,0.,.0012]]))
    torch.testing.assert_close(on, torch.tensor([[0.,0.,1.]]))
    act.sum().backward(retain_graph=True)
    torch.testing.assert_close(raw.grad, torch.tensor([[0.,0.,1.]]))
    torch.testing.assert_close(tau.grad, torch.tensor([-1.,0.,-1.]))
    raw.grad.zero_()
    tau.grad.zero_()
    on.sum().backward()
    torch.testing.assert_close(raw.grad, torch.zeros_like(raw))
    torch.testing.assert_close(tau.grad, torch.tensor([-1000.,0.,-1000.]))


def test_canonical():
    torch.manual_seed(42)
    d, k = 8, 17
    gamma, beta = torch.linspace(-1,1,d), torch.randn(d)
    model = SingleReadTranscoder(k,gamma,beta)
    w = model.normalized_write()
    w.sum().backward()
    torch.testing.assert_close((model.write * model.write.grad).sum(1), torch.zeros(k), atol=1e-6, rtol=0)
    h = torch.randn(3,13,d)
    theta = model.export_canonical_theta()
    assert theta.shape == (k,2*d+2)
    assert (theta[:,d+1] > 0).all()
    torch.testing.assert_close(theta[:,d+2:].norm(dim=-1),torch.ones(k))
    q = model.to_canonical_q(h)
    model.eval()
    ref, act = execute_canonical(q,theta,model.c_bias)
    torch.testing.assert_close(model(h),ref)
    ablated, _ = execute_canonical(q,theta[1:],model.c_bias)
    torch.testing.assert_close(ref-ablated, act[...,0,None]*theta[0,d+2:])
    torch.testing.assert_close(execute_canonical(q,theta[:0],model.c_bias)[0],model.c_bias.expand_as(q))
    explicit = torch.tensor([[1., 0., 0.1, -1.], [-1., 0., 0.1, 1.]])
    out, _ = execute_canonical(torch.tensor([[1.],[-1.]]),explicit)
    torch.testing.assert_close(out,torch.tensor([[-1.],[1.]]))


def test_context():
    for task_count in (3,8):
        plan = ContextPlan(0,task_count,8,42)
        for _ in range(task_count-1):
            batch = plan.next()
            assert batch[0]==("own@own",0,0,4) and batch[1]==("own@base",0,None,2)
            assert sum(n for _,_,_,n in batch[2:])==2
        assert set(plan.visits[f"other@other:{i}"] for i in range(1,task_count))=={2}
        assert plan.visits["own@own"] == 2 * plan.visits["other@other"]


def test_recovery():
    raw = torch.tensor([[-.010, .0008], [-.020, .0050]], requires_grad=True)
    tau = torch.full((2,), .001, requires_grad=True)
    _, on = JumpReLUWithGate.apply(raw, tau, .05)
    on.sum().backward()
    torch.testing.assert_close(tau.grad, torch.tensor([0., -40.]))
    raw.grad.zero_()
    tau.grad = None
    dead_read_loss(raw, tau, torch.tensor([True, False])).backward()
    torch.testing.assert_close(raw.grad, torch.tensor([[-1., 0.], [0., 0.]]))
    assert tau.grad is None


if __name__ == "__main__":
    test_activation()
    test_canonical()
    test_context()
    test_recovery()
    print("PASS single-Read gate and threshold gradients, signed Write, unit norm, canonical and ablation parity, 3/8-task quotas.")
