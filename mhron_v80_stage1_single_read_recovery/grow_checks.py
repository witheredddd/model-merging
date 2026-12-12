"""Tensor and gradient checks only. No optimizer or saved model."""
import torch
from grow_data import frozen, DEVICE, abc
from grow_model import Growth, entmax15, js, individual, native, execute
from grow_train import horizontal, dist
from grow_graph import build_edges


def main():
    torch.manual_seed(31)
    abc.disable_tf32()
    th,bias,_ = frozen("Cars",5)
    th,bias = th.cuda(),bias.cuda()
    enc,_ = abc.load_clip_and_heads((),device=DEVICE)
    mlp = enc.model.visual.transformer.resblocks[4].mlp.eval().requires_grad_(False)
    q = torch.randn(128,768,device=DEVICE)*.3
    p = entmax15(torch.randn(64,128,device=DEVICE)*4)
    assert (p.sum(1)-1).abs().max()<1e-4 and p.min()==0
    assert torch.isfinite(js(p,p.flip(1))).all()
    for dim in (384,768):
        net = Growth(th,dim).cuda()
        mu,a = net.encode(th[:256],region=True)
        sample = net.sample(mu,a,torch.full((256,),.03,device=DEVICE))
        assert sample.shape==(256,4,dim+1)
        assert (sample[:,:,0].square()-sample[:,:,1:].square().sum(2)-1).abs().max()<1e-4
        assert dist(mu[:,None],sample).sqrt().max()<.031
        decoded = net.decode(net.encode(th))
        assert (decoded[:,769]>0).all()
        y = execute(q,decoded,bias)
        params = net.solve(decoded,bias,mlp,q[:96])
        empty = net.solve(decoded[:0],bias,mlp,q)
        assert torch.equal(native(q,empty,mlp),mlp(q))
        loss = native(q[96:],params,mlp).square().mean()+y.square().mean()
        loss += individual(q,th[:256],net.decode(sample[:,0]))[0].mean()
        loss.backward()
        for group in (net.encoder,net.region,net.decoder,net.read):
            assert any(x.grad is not None and x.grad.norm()>0 for x in group.parameters())
        assert all(torch.isfinite(x.grad).all() for x in net.parameters() if x.grad is not None)
        print("CHECKED",dim,flush=True)


if __name__=="__main__":
    main()
