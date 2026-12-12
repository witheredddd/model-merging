"""Calibration from frozen training rows only. No identity path or extra objective."""
import torch
from torch.nn import functional as F
from grow_model import Growth,activation,individual,execute
from grow_data import ROOT,WIDTH,TASKS,DEVICE


def hidden(net,z):
    projection = F.linear(z[...,1:],F.normalize(net.normal,dim=1))
    features = torch.asinh(projection*net.offset.cosh()-z[...,:1]*net.offset.sinh())
    return net.decoder(features)


def fit(layer,x,y):
    a = x-x.mean(0)
    b = y-y.mean(0)
    gram = a.T@a
    gram.diagonal().add_(gram.diagonal().mean()*.001)
    coef = torch.linalg.solve(gram.double(),(a.T@b).double()).float()
    layer.weight.copy_(coef.T)
    layer.bias.copy_(y.mean(0)-x.mean(0)@coef)


@torch.no_grad()
def calibrate(net,theta):
    x = net.standardize(theta)
    # Use the principal directions only to seed the compressive nonlinear layers.
    cov = x.T@x/len(x)
    _,u = torch.linalg.eigh(cov.double())
    axes = u.flip(1).float()
    projection = x@axes
    norm = projection.std(0).clamp_min(.01)
    scaled = projection/norm
    net.encoder[0].weight.copy_(axes[:,:1024].T/norm[:1024,None]*.25)
    net.encoder[0].bias.fill_(1.)
    for idx in (2,5):
        net.encoder[idx].branch[-1].weight.mul_(.05)
        net.encoder[idx].branch[-1].bias.zero_()
    fit(net.encoder[3],net.encoder[:3](x),1.+.25*scaled[:,:768])
    features = net.encoder(x)
    fit(net.position,features,scaled[:,:net.dim])
    net.radial.copy_(net.position(features).norm(dim=1).median())
    z = net.encode(theta)
    h = hidden(net,z)
    for head,target in zip(net.heads,x.split((768,1,1,768),1)):
        fit(head,h,target)


@torch.no_grad()
def diagnostic(net,g):
    for i,task in enumerate(TASKS):
        q = torch.load(ROOT/f"B5/{task}.pt",weights_only=True)["h"][:4].flatten(0,1).cuda()
        theta = g["theta"][i*WIDTH:(i+1)*WIDTH].cuda()
        bias = g["bias"][i].cuda()
        dec = net.decode(net.encode(theta))
        error,en = individual(q,theta,dec)
        target = execute(q,theta,bias)
        comp = (execute(q,dec,bias)-target).square().sum()/target.square().sum()
        print(task,float((activation(q,dec)>0).sum(1).float().mean()),float(error.sum()/en.sum()),float(comp),flush=True)


if __name__=="__main__":
    g = torch.load(ROOT/"B5/graph.pt",weights_only=True)
    theta = g["theta"].cuda()
    net = Growth(theta,384).cuda()
    state = torch.load(ROOT/"B5/H384_progress.pt",map_location=DEVICE,weights_only=True)
    net.load_state_dict(state["model"])
    print("BEFORE",state["step"])
    diagnostic(net,g)
    for dim in (384,768):
        net = Growth(theta,dim).cuda()
        calibrate(net,theta)
        print(dim)
        diagnostic(net,g)
