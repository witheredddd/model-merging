"""Shared trainable geometry, wrapped samples, directed readout and native generation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from centers import LorentzAE, DIM, transform
from full_relation import Chart, log_origin
from stage2_data import ROOT, DEVICE


class Native(nn.Module):
    """All base neurons query all decoded functions. Empty set returns exact zero."""
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(1537),nn.Linear(1537,256),nn.SiLU(),nn.LayerNorm(256))
        self.kv = nn.Sequential(nn.Linear(DIM,256),nn.SiLU(),nn.LayerNorm(256),nn.Linear(256,512))
        self.rows = nn.Sequential(nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,1537))
        self.bias = nn.Linear(256,768)

    def forward(self, theta, constant, base):
        if len(theta)==0:
            return tuple(torch.zeros_like(x) for x in base)
        w,b,v,_ = base
        q = self.query(torch.cat((w,b[:,None],v.T),1))
        k,value = self.kv(theta).chunk(2,dim=1)
        context = F.scaled_dot_product_attention(q[None,None],k[None,None],value[None,None])[0,0]
        mass = len(theta)/8192
        out = self.rows(torch.cat((q,context),1)) * (.001 * mass)
        return out[:,:768],out[:,768],out[:,769:].T,constant+self.bias(context.mean(0))*(.001*mass)


class Joint(nn.Module):
    def __init__(self,theta):
        super().__init__()
        self.ae = LorentzAE(theta)
        self.chart = Chart()
        self.area = nn.Sequential(nn.Linear(DIM,128),nn.SiLU(),nn.Linear(128,4*DIM))
        self.source = nn.Linear(DIM,96,bias=False)
        self.destination = nn.Linear(DIM,96,bias=False)
        self.native = Native()

    def initialize(self):
        state = torch.load(ROOT/"full_relation.pt",weights_only=True,map_location=DEVICE)
        self.ae.load_state_dict(state["model"])
        self.chart.load_state_dict(state["chart"])

    def encode(self,theta):
        return self.chart(self.ae.encode(theta))

    def decode(self,z):
        return self.ae.decode(self.chart.inverse(z))

    def sample(self,z):
        basis = self.area(log_origin(z)*40).view(len(z),4,DIM)
        eps = torch.randn(len(z),4,1,device=z.device)
        v = (basis*eps).sum(1)*(.01/math.sqrt(4*DIM))
        r = v.norm(dim=1,keepdim=True).clamp_min(1e-9)
        dot = (z[:,1:]*v).sum(1,keepdim=True)
        transported = torch.cat((dot,v+z[:,1:]*dot/(1+z[:,:1])),1)
        return z*r.cosh()+transported*(r.sinh()/r),r

    def directed(self,src,dst):
        q = self.source(log_origin(src)*40)
        k = self.destination(log_origin(dst)*40)
        return q@k.T/math.sqrt(96)

    def generate(self,decoded,constant,base):
        x = (transform(decoded)-self.ae.mean)/self.ae.scale
        return self.native(x,constant,base)


def base_params(mlp):
    return mlp.c_fc.weight,mlp.c_fc.bias,mlp.c_proj.weight,mlp.c_proj.bias


def apply_native(h,mlp,delta):
    w,b,v,c = [x+y for x,y in zip(base_params(mlp),delta)]
    return F.linear(mlp.gelu(F.linear(h,w,b)),v,c)


def expert_delta(experts,t,l):
    return tuple(experts[k][t,l].float() for k in ("dW1","db1","dW2","db2"))


def distance(a,b):
    return torch.acosh((a[:,:1]@b[:,:1].T-a[:,1:]@b[:,1:].T).clamp_min(1.000001)).square()


def relative(out,target):
    return (out-target).square().sum()/target.square().sum().clamp_min(1e-10)


def flow_scores(net,z,graph):
    ids = graph["source_ids"]
    src, dst = z[16384+ids], z[:8192]
    test = torch.arange(len(ids),device=DEVICE)%4==3
    y = graph["rms"][:,1]
    valid = test & (y.amax(1)>0)
    truth = y[valid].topk(16).indices
    def score(pred):
        return float((pred.topk(16).indices[:,:,None]==truth[:,None,:]).any(2).float().mean())
    return dict(supported=int(valid.sum()),directed=score(net.directed(src[valid],dst)),
                reversed=score(net.directed(dst,src[valid]).T),geometry=score(-distance(src[valid],dst)),
                measured=score(graph["rms"][valid,0]),popularity=score(graph["rms"][~test,0].mean(0).expand(len(truth),-1)))
