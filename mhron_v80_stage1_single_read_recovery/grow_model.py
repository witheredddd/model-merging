"""Shared nonlinear H384/H768 functional codec and conditional native generation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from centers import transform, GROUPS
from full_relation import exp_origin
from stage2_data import abc


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.branch = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))

    def forward(self,x):
        return x+self.branch(x)


class Growth(nn.Module):
    def __init__(self,theta,dimension=384):
        super().__init__()
        self.dim = dimension
        x = transform(theta)
        self.register_buffer("center",x.mean(0))
        self.register_buffer("scale",torch.cat([p.std().clamp_min(1e-7).expand(p.shape[1]) for p in x.split(GROUPS,1)]))
        self.encoder = nn.Sequential(nn.Linear(1538,1024),nn.SiLU(),Residual(1024),
                                     nn.Linear(1024,768),nn.SiLU(),Residual(768),nn.LayerNorm(768))
        self.position = nn.Linear(768,dimension)
        self.region = nn.Linear(768,dimension*8)
        self.normal = nn.Parameter(torch.randn(1024,dimension))
        self.offset = nn.Parameter(torch.zeros(1024))
        self.decoder = nn.Sequential(nn.LayerNorm(1024),Residual(1024),Residual(1024))
        self.heads = nn.ModuleList(nn.Linear(1024,n) for n in GROUPS)
        self.query = nn.Sequential(nn.LayerNorm(1537),nn.Linear(1537,128),nn.SiLU())
        self.kv = nn.Sequential(nn.Linear(1538,256),nn.LayerNorm(256))
        self.read = nn.Sequential(nn.Linear(256,1024),nn.SiLU(),nn.Linear(1024,769))
        self.direction = nn.Linear(dimension,16,bias=False)
        self.strength = nn.Linear(dimension,1)
        self.register_buffer("radial",torch.tensor(1.))
        self.to(theta.device)
        with torch.no_grad():
            subset = theta[::max(1,len(theta)//4096)]
            self.radial.copy_(self.position(self.encoder(self.standardize(subset))).norm(dim=1).median().clamp_min(1e-6))

    def standardize(self,x):
        return (transform(x)-self.center)/self.scale

    def encode(self,x,region=False):
        features = self.encoder(self.standardize(x))
        tangent = self.position(features)/self.radial
        norm = tangent.norm(dim=1,keepdim=True).clamp_min(1e-8)
        mu = exp_origin(tangent*(2*torch.tanh(norm/2)/norm))
        if region:
            return mu,self.region(features).view(len(x),8,self.dim)
        return mu

    def sample(self,mu,directions,radius):
        noise = torch.randn(len(mu),4,8,device=mu.device)
        v = noise@directions/math.sqrt(8*self.dim)
        norm = v.norm(dim=2,keepdim=True).clamp_min(1e-8)
        r = radius[:,None,None]*norm.tanh()
        v = v*r/norm
        p = mu[:,None,:]
        dot = (p[:,:,1:]*v).sum(2,keepdim=True)
        pt = torch.cat((dot,v+p[:,:,1:]*dot/(1+p[:,:,:1])),2)
        return p*r.cosh()+pt*(r.sinh()/r.clamp_min(1e-10))

    def decode(self,z):
        spatial = F.linear(z[...,1:],F.normalize(self.normal,dim=1))
        geo = torch.asinh(spatial*self.offset.cosh()-z[...,:1]*self.offset.sinh())
        hidden = self.decoder(geo)
        raw = torch.cat([head(hidden) for head in self.heads],-1)*self.scale+self.center
        return torch.cat((raw[...,:769],raw[...,769:770].clamp(-16,6).exp(),raw[...,770:]),-1)

    def solve(self,rows,bias,mlp,q):
        w,b = mlp.c_fc.weight,mlp.c_fc.bias
        v,c = mlp.c_proj.weight,mlp.c_proj.bias
        if not len(rows):
            return w,b,v,c
        query = self.query(torch.cat((w,b[:,None],v.T),1))
        key,value = self.kv(self.standardize(rows)).chunk(2,1)
        ctx = F.scaled_dot_product_attention(query,key,value)
        update = self.read(torch.cat((query,ctx),1))*.001
        read = w+update[:,:768]
        intercept = b+update[:,768]
        h = mlp.gelu(F.linear(q,read,intercept))
        residual = mlp(q)+execute(q,rows,bias)-F.linear(h,v,c)
        hn = h-h.mean(0)
        rn = residual-residual.mean(0)
        # Dual ridge solution for Write, conditioned on the actual upstream context.
        gram = hn@hn.T
        ridge = gram.diagonal().mean().detach().clamp_min(1e-6)*.001
        delta = hn.T@torch.linalg.solve(gram+torch.eye(len(q),device=q.device)*ridge,rn)
        return read,intercept,v+delta.T,c+residual.mean(0)-h.mean(0)@delta

    def vertical(self,src,dst):
        a,b = self.direction(src[:,1:]).chunk(2,1)
        c,d = self.direction(dst[:,1:]).chunk(2,1)
        correction = .25*torch.tanh(a@d.T-b@c.T)
        norm = self.strength(src[:,1:]).flatten()
        return correction,norm


def activation(q,theta):
    return abc.Jump.apply(F.linear(q,theta[:,:768],theta[:,768]),theta[:,769])


def execute(q,theta,bias):
    return activation(q,theta)@theta[:,770:]+bias


def native(q,params,mlp):
    w,b,v,c = params
    return F.linear(mlp.gelu(F.linear(q,w,b)),v,c)


def individual(q,original,decoded):
    a,b = activation(q,original),activation(q,decoded)
    w,v = original[:,770:],decoded[:,770:]
    energy = a.square().sum(0)*w.square().sum(1)
    error = (a-b).square().sum(0)*w.square().sum(1)+b.square().sum(0)*(w-v).square().sum(1)
    error += 2*((a-b)*b).sum(0)*(w*(w-v)).sum(1)
    return error.clamp_min(0),energy


def entmax15(scores):
    x = scores/2
    values = x.sort(descending=True).values
    k = torch.arange(1,x.shape[-1]+1,device=x.device)
    mean = values.cumsum(-1)/k
    variance = values.square().cumsum(-1)-k*mean.square()
    tau = mean-((1-variance)/k).clamp_min(1e-12).sqrt()
    count = (values>=tau).sum(-1,keepdim=True).clamp_min(1)
    return (x-tau.gather(-1,count-1)).relu().square()


def js(p,q):
    m = (p+q)*.5
    def kl(x):
        return (x*(x.clamp_min(1e-12).log()-m.clamp_min(1e-12).log())).sum(-1)
    return (kl(p)+kl(q))*.5
