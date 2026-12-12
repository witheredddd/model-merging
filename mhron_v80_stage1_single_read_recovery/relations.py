"""Independent estimates of function and image co-usage neighborhoods."""
import json
import torch
from torch.nn import functional as F
from stage2_data import ROOT, DOMAINS, TASKS, activate, abc


def load_data(task):
    return torch.load(ROOT / f"{task}.pt", weights_only=True, map_location="cpu")


def neighbors(x, eligible, write=None):
    x = F.normalize(x, dim=0)
    results, scores = [], []
    for i in range(0, len(eligible), 512):
        ids = eligible[i:i+512]
        sim = x[:, ids].T @ x
        if write is not None:
            sim *= write[ids] @ write.T
        sim.scatter_(1, ids[:, None], -torch.inf)
        values, indices = sim[:, eligible].topk(16)
        results.append(eligible[indices])
        scores.append(values)
    return torch.cat(results), torch.cat(scores)


def compare(first, second):
    hit = (first[:,:,None] == second[:,None,:]).any(2).float().mean(1)
    return dict(recall16=float(hit.mean()), top1=float((first[:,0]==second[:,0]).float().mean()),
                any16=float((hit>0).float().mean()))


@torch.no_grad()
def main():
    abc.disable_tf32()
    theta = torch.cat([load_data(t)["theta"] for t in TASKS]).cuda()
    w = theta[:,770:]
    probes = [torch.load(ROOT / f"public_{d}.pt", weights_only=True)["h"] for d in DOMAINS]
    halves = []
    for start in (0,32):
        h = torch.cat([x[start:start+32] for x in probes]).flatten(0,1).cuda()
        a = torch.cat([activate(x, theta) for x in h.split(1024)])
        energy = a.view(256,197,-1).square().sum(1) * w.square().sum(1)
        support = (a>0).sum(0)
        halves.append((a,energy,support))
    # Fit edges use training support only. Common support is used only in reproducibility tests.
    fit = torch.where(halves[0][2] >= 10)[0]
    valid = torch.where((halves[0][2]>=10) & (halves[1][2]>=10))[0]
    ws = F.normalize(w,dim=1)
    fit_ids, fit_cos = neighbors(halves[0][0],fit,ws)
    report = dict(train_supported=len(fit), common_supported=len(valid), chance16=16/(len(valid)-1))
    edges = dict(fit=fit, fit_ids=fit_ids, fit_cos=fit_cos, valid=valid)
    for k, label in enumerate(("functional","co_usage")):
        links = []
        for ix, half in enumerate(halves):
            ids, scores = neighbors(half[k],valid,ws if k==0 else None)
            links.append(ids)
            edges[f"{label}_{ix}"] = ids
            edges[f"scores_{label}_{ix}"] = scores
            edges[f"energy_{ix}"] = half[1]
            edges[f"support_{ix}"] = half[2]
        report[label] = compare(*links)
        report[label]["cross_task_share"] = float(((links[1]//8192)!=(valid[:,None]//8192)).float().mean())
    report["function_vs_usage"] = compare(edges["functional_1"], edges["co_usage_1"])
    torch.save({k:v.cpu() for k,v in edges.items()}, ROOT/"relations.pt")
    (ROOT/"relations.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    main()
