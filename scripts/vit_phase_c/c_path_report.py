"""Verify the Phase C evidence and produce its desktop results archive."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from c_path_summary import interval, resample


MODELS = ("base","self_DTD")
PHASES = ("discovery","confirmation")


def load(bundle, name):
    return json.loads(bundle.read("data/"+name))


def verify(z):
    assert z.testzip() is None
    summary=load(z,"summary.json")
    summary["paired_anchor"]={}
    groups=load(z,"signed_profile_summary.json")["layers"]
    for phase in PHASES:
        cohort=summary["samples"][phase]
        assert len(cohort["ids"])==len(set(cohort["ids"]))==cohort["n"]==93
        paired={}
        for model in MODELS:
            rows=[json.loads(line) for line in z.read(f"data/{model}/{phase}.jsonl").splitlines()]
            assert len(rows)==93 and {r["sample"]["id"] for r in rows}==set(cohort["ids"])
            paired[model]={r["sample"]["id"]:r for r in rows}
        for j,e in enumerate(summary["edges"][phase]):
            runs={m:np.array([r["edges"][j]["direct"]["write"]["patch"]/
                              max(1e-9,r["edges"][j]["removed"]["patch"])
                             for _,r in sorted(paired[m].items())]) for m in MODELS}
            assert np.isclose(np.mean(runs["base"]),e["base_direct"]["mean"],atol=1e-12)
            assert np.isclose(np.mean(runs["self_DTD"]-runs["base"]),
                              e["paired_dtd_minus_base"]["mean"],atol=1e-12)
        assert len(summary["edges"][phase])==136
        ids=sorted(cohort["ids"])
        labels=[paired["base"][i]["sample"]["label"] for i in ids]
        assert labels==[paired["self_DTD"][i]["sample"]["label"] for i in ids]
        draws,strata=resample(labels)
        anchor=[]
        for dose_id,dose in enumerate((0.,.25,.5,1.)):
            vals={}
            for model in MODELS:
                a=[paired[model][i]["anchor"][dose_id] for i in ids]
                vals[model]={arm:np.asarray([r[arm]["margin"]-r["baseline"]["margin"] for r in a])
                             for arm in ("receiver_patch_then_replay","propagated")}
            anchor.append(dict(dose=dose,
               dtd_minus_base={a:interval(vals["self_DTD"][a]-vals["base"][a],draws,strata) for a in vals["base"]},
               propagated_minus_receiver={m:interval(vals[m]["propagated"]-vals[m]["receiver_patch_then_replay"],draws,strata)
                                          for m in MODELS}))
        summary["paired_anchor"][phase]=anchor
    assert set(summary["samples"]["discovery"]["ids"]).isdisjoint(summary["samples"]["confirmation"]["ids"])
    for m in MODELS:
        r=[json.loads(line) for line in z.read(f"data/{m}/smoke.jsonl").splitlines()]
        assert len(r)==2 and {x["sample"]["id"] for x in r}.isdisjoint(
            set(summary["samples"]["discovery"]["ids"])|set(summary["samples"]["confirmation"]["ids"]))
        for x in r:
            assert len(x["edges"])==136 and all("propagated" in q for q in x["edges"])
            assert x["audit"]["restored_embedding"] < 3e-5
    assert set(groups)=={f"B{l:02}_mlp" for l in range(5,13)}
    return summary, groups


def signed(x, precision=".3f"):
    lo,hi=x["ci95"]
    return f"{x['mean']:+{precision}} [{lo:+{precision}}, {hi:+{precision}}]"


def report(summary, profiles):
    rank=summary["edge_rank_correlation"]
    closure=summary["closure"]
    conf=summary["anchor"]["confirmation"]
    disc=summary["edges"]["discovery"]
    lookup={(e["source"],e["receiver"]):e for e in summary["edges"]["confirmation"]}
    top=sorted(disc,key=lambda r:abs(r["paired_dtd_minus_base"]["mean"]),reverse=True)[:8]
    sign=lambda x: 1 if x>0 else -1 if x<0 else 0
    repeat=sum(sign(r["paired_dtd_minus_base"]["mean"])==sign(
        lookup[r["source"],r["receiver"]]["paired_dtd_minus_base"]["mean"]) for r in top)
    selected=summary["discovery_selected_confirmation_family"]
    reliable=sum(r["simultaneous_ci95"][0]>0 or r["simultaneous_ci95"][1]<0 for r in selected)
    lines=[
        "Phase C｜ViT 历史写入与接收端直接读取",
        "",
        "两套模型在相同的 93 张 DTD Discovery 和 93 张 Confirmation 图片上计算。"
        "沿用既有 DTD 划分。另用 2 张互不重叠的闭合性图片，每套模型均独立验证。全部计算使用 197 个 Token。",
        f"Discovery 覆盖 {summary['samples']['discovery']['classes']} 类，"
        f"Confirmation 覆盖 {summary['samples']['confirmation']['classes']} 类。每张正式图检查 136 条直接边。"
        "B5、B8 的 Attention 和 MLP 四个来源另走完整传播，重点 B5 MLP → B7 MLP 扫描 0、0.25、0.5 和 1。",
        "",
        "代码闭合性",
        "",
        f"残差历史累计、神经元写入加偏置、恢复后视觉嵌入的最大绝对误差分别为 "
        f"{max(c['residual_additive'] for c in closure.values()):.2e}、"
        f"{max(c['mlp_additive'] for c in closure.values()):.2e}、"
        f"{max(c['restored_embedding'] for c in closure.values()):.2e}。"
        "每个接收端对干预后输入重新计算 LayerNorm。",
        f"正式评估与旧视觉嵌入缓存的最大绝对差为 "
        f"{max(v for d in summary['samples'].values() for v in d['max_embedding_reference_error'].values()):.2e}。"
        "一张底座图超过初版的纯绝对阈值，已用原生 PyTorch 单独复验，并采用上轮的绝对加相对误差标准。",
        "",
        "B5 MLP → B7 MLP",
        "",
    ]
    for model,label in (("base","OpenAI 底座"),("self_DTD","自训 DTD")):
        a=conf[model][2]
        direct=a["direct_read_preact_patch_rms"]["mean"]
        total=a["total_read_preact_patch_rms"]["mean"]
        lines.append(f"• {label} 的削弱系数 0.5。B7 MLP 的 Patch 预激活变化 RMS 为 "
                     f"接收端 {direct:.4f}、完整传播 {total:.4f}。"
                     f"仅让 B7 的写入变化继续传播，正确类 margin 变化 "
                     f"{signed(a['receiver_patch_then_replay_delta_margin'])}。"
                     f"从 B5 源头干预后的 margin 变化 {signed(a['propagated_delta_margin'])}。")
    contrast=summary["paired_anchor"]["confirmation"][2]["dtd_minus_base"]["receiver_patch_then_replay"]
    lines.append(f"• 在同一批 93 张图片上配对比较，接收端干预的 DTD 专家减底座 margin 差异为 {signed(contrast)}。")
    lines+=["", "路径复现与微调差异", "",
            f"按输出变化与注入扰动的 RMS 比值排序，Discovery 和 Confirmation 的 136 条边排名相关为 "
            f"底座 {rank['base_direct']:.3f}、自训 DTD {rank['dtd_direct']:.3f}。"
            f"逐图配对的专家减底座差异，跨两批图的排名相关为 {rank['paired_dtd_minus_base']:.3f}。",
            f"Discovery 绝对微调差异最大的 8 条边中，{repeat} 条在 Confirmation 上维持差异方向，"
            f"{reliable} 条的同时 95% 区间排除零。"
            "同时区间用保留类别构成的配对 Bootstrap 计算，只覆盖这 8 条预选边。"]
    for c in selected[:4]:
        lo,hi=c["simultaneous_ci95"]
        lines.append(f"• {c['source']} → {c['receiver']}  Confirmation 专家减底座 {c['mean']:+.3f}"
                     f" [{lo:+.3f}, {hi:+.3f}]。")
    lines+=["", "连续神经元读取画像", "",
            "画像按每个接收神经元保留来自各历史写入的有符号响应。下表为 Patch 预激活画像跨来源余弦的神经元中位数。","",
            "接收端  来源数  底座跨批次  DTD跨批次  Confirmation同索引跨模型"]
    for name,node in profiles.items():
        p=node["views"]["patch"]
        lines.append(f"{name:8s} {node['source_count']:4d}       {p['within_base']['median']:+.3f}       "
                     f"{p['within_DTD']['median']:+.3f}              {p['between_checkpoints_confirmation']['median']:+.3f}")
    lines+=["", "来源选择性与图像间变化", "",
            "按归一化绝对激活变化计算来源占比。下表为 DTD 的 Confirmation 神经元中位数，"
            "以及逐图占优来源与 Discovery 众数来源的吻合率。","",
            "接收端  最大来源占比  跨来源熵  Discovery 众数在 Confirmation 的吻合率"]
    for name,n in profiles.items():
        select=n["selectivity"]["self_DTD"]["confirmation"]
        depend=n["image_dependence"]["self_DTD"]
        lines.append(f"{name:8s}      {select['top_source_share_median']:.3f}         "
                     f"{select['normalized_entropy_median']:.3f}              "
                     f"{depend['discovery_modal_source_confirmation_fraction']:.3f}")
    return "\n".join(lines+["","直接和完整传播的差异包含中间模块变化及非线性交互。"
        "路径图刻画当前操作下的响应。持续、分叉和汇合需要单独的路径假设检验。",""])


def plot(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    edges=s["edges"]["confirmation"]
    nodes=list(dict.fromkeys(r["source"] for r in edges))+[edges[-1]["receiver"]]
    grid={n:j for j,n in enumerate(nodes)}
    labels=["R4" if n=="B04_residual" else n[1:3]+("A" if n.endswith("attention") else "M") for n in nodes]
    captions=("OpenAI base","Self-trained DTD","Paired DTD minus base")
    keys=("base_direct","dtd_direct","paired_dtd_minus_base")
    fig,axes=plt.subplots(1,3,figsize=(15.2,5.7))
    for i,(ax,k,title) in enumerate(zip(axes,keys,captions)):
        m=np.full((17,17),np.nan)
        for row in edges:
            m[grid[row["receiver"]],grid[row["source"]]]=row[k]["mean"]
        if i < 2:
            color=ax.imshow(np.log10(np.maximum(m,1e-5)),cmap="viridis",vmin=-3,vmax=1,interpolation="nearest")
        else:
            span=max(np.nanquantile(np.abs(m),.99),.005)
            color=ax.imshow(m,cmap="RdBu_r",norm=SymLogNorm(linthresh=span/25,vmin=-span,vmax=span),interpolation="nearest")
        ax.set_xticks(range(17),labels,rotation=90,fontsize=7)
        ax.set_yticks(range(17),labels,fontsize=7)
        ax.set(title=title,xlabel="Source write",ylabel="Receiver branch")
        cb=fig.colorbar(color,ax=ax,fraction=.055,pad=.04)
        cb.set_label("log₁₀ response per injected RMS" if i < 2 else "Difference in response per RMS",fontsize=8)
    n=s["samples"]["confirmation"]["n"]
    fig.suptitle(f"Direct receiver sensitivity on Confirmation  ·  {n} paired DTD images",fontsize=15,fontweight="bold")
    fig.tight_layout(rect=(0,0,1,.95),w_pad=1.5)
    fig.savefig(path,dpi=160,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def focus_report(focus):
    lines=["", "预选路径的分类效应与 Attention 拆分", "", "以下为逐路径的探索性配对区间。"]
    for m,label in (("base","底座"),("self_DTD","自训 DTD")):
        for r in focus["models"][m]:
            e=r["effects"]
            line=f"• {label} {r['source']} → {r['receiver']}。仅替换接收端写入 Δmargin "
            line+=f"{signed(e['path_patch']['margin'])}，相对逐 Token 等范数方向对照 "
            line+=f"{signed(e['path_minus_direction']['margin'])}。"
            if r["attention"]:
                a=max(r["attention"]["heads"],key=lambda h:h["total"]["patch"]["mean"])
                line+=f"写入变化最大的 Head {a['head']}，Patch 路由/内容/交互项 RMS "
                line+="/".join(f"{a[k]['patch']['mean']:.3f}" for k in ("route","content","interaction"))+"。"
            lines.append(line)
    lines+=["", "B5 MLP → B7 MLP 的交叉对照", "",
            "以下是固定接收背景下的 Patch 写入 RMS 差异。两个背景分别置于底座和 DTD 的原始输入。"]
    for m,label in (("base","底座背景"),("self_DTD","DTD 背景")):
        a=focus["crossing"][m]["patch"]
        lines.append(f"• {label}。发送端主效应 {signed(a['sender_main'],'.2e')}，"
                     f"接收端主效应 {signed(a['receiver_main'],'.2e')}，交互 {signed(a['interaction'],'.2e')}。")
    return "\n".join(lines)+"\n"


def bundle(evidence, previous, dest, focus_archive=None):
    with ZipFile(evidence) as z:
        s,p=verify(z)
        summary=report(s,p)
        lockfiles=[evidence.with_name(n) for n in ("discovery_nomination.json","focus_plan.json")]
        if all(f.exists() for f in lockfiles):
            locked=json.loads(lockfiles[0].read_bytes())
            assert hashlib.sha256(lockfiles[1].read_bytes()).hexdigest()==locked["focus_plan_sha256"]
            assert [[r["source"],r["receiver"]] for r in s["discovery_selected_confirmation_family"]]==locked["confirmation_simultaneous_family"]
        else:
            lockfiles=[]
        if focus_archive:
            with ZipFile(focus_archive) as f:
                assert f.testzip() is None
                focus=json.loads(f.read("focus_summary.json"))
                assert set(focus["plan"]["confirmation_ids"])==set(s["samples"]["confirmation"]["ids"])
                assert set(focus["plan"]["calibration_ids"])==set(s["samples"]["discovery"]["ids"])
                for m in MODELS:
                    r=[json.loads(line) for line in f.read(f"{m}_confirmation.jsonl").splitlines()]
                    assert len(focus["models"][m])==6 and {x["sample"]["id"] for x in r}==set(focus["plan"]["confirmation_ids"])
                    for j, edge in enumerate(focus["models"][m]):
                        pairs=[row["paths"][j] for row in r]
                        assert all((p["source"],p["receiver"]) == (edge["source"],edge["receiver"]) for p in pairs)
                        for metric in ("margin","ce","accuracy"):
                            readouts=[p["path_patch"][metric]-p["direction_control"][metric] for p in pairs]
                            assert np.isclose(np.mean(readouts),edge["effects"]["path_minus_direction"][metric]["mean"],atol=1e-12)
                        if edge["attention"]:
                            assert max(max(p["activity"]["closure"].values()) for p in pairs) < 4e-4
            summary+=focus_report(focus)
        plot_file=dest.with_name("Phase_C_接收端路径图.png")
        plot(s,plot_file)
        tmp=dest.with_suffix(".tmp")
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=6) as out:
            out.writestr("实验结果.txt",summary.encode("utf-8-sig"))
            out.write(plot_file,"接收端路径图.png",compress_type=ZIP_STORED)
            out.writestr("复算索引.txt",(
                "data/summary.json 含 136 条边的逐分割统计与 B5→B7 剂量和分类结果。\n"
                "data/模型/阶段.jsonl 是每图的直接、完整传播和闭合性数据。\n"
                "signed_receiver_profiles.npz 是分模型和分队列的连续神经元画像。各行定义见 signed_profile_summary.json。\n"
                "anchor_excerpt.npz 是 B5→B7 在 7 个 Token 的实际张量切片。远端保留每图有符号响应。\n"
                "previous_C1_C3_evidence.zip 含原功能组成员、几何误差、逐图干预和旧代码。\n"
                "代码在 https://github.com/witheredddd/model-merging/tree/codex/phase-c-residual-paths/scripts/vit_phase_c 。\n"
            ).encode("utf-8-sig"))
            for f in z.infolist():
                out.writestr(f.filename,z.read(f),compress_type=ZIP_STORED if f.filename.endswith(".npz") else ZIP_DEFLATED)
            out.writestr("data/anchor_paired_comparison.json",json.dumps(s["paired_anchor"],indent=2))
            for lock in lockfiles:
                out.write(lock,"data/"+lock.name)
            if focus_archive:
                out.write(focus_archive,"补充路径逐图证据.zip",compress_type=ZIP_STORED)
            out.write(previous,"previous_C1_C3_evidence.zip",compress_type=ZIP_STORED)
        with ZipFile(tmp) as check:
            assert check.testzip() is None
        tmp.replace(dest)
        dest.with_name("Phase_C_实验结果.txt").write_text(summary,encoding="utf-8")
        print(dest,dest.stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--focus",type=Path)
    a=p.parse_args()
    bundle(a.evidence,a.previous,a.output,a.focus)
