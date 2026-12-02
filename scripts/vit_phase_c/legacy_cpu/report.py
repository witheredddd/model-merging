"""Check and summarize the CPU ViT functional group pilot."""

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["base", "self_DTD", "public_MNIST"]
OUTPUT = Path("outputs")
EVIDENCE = Path("work/v4_results/evidence.zip")
DISPLAY = {"base": "OpenAI base", "self_DTD": "Self-trained DTD", "public_MNIST": "Public MNIST"}
COLORS = ["#32688c", "#007f76", "#a95a28"]


def read_json(z, path):
    return json.loads(z.read(path))


def read_csv(z, path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8")))) if path in z.namelist() else []


def verify(z):
    assert z.testzip() is None
    manifest = read_json(z, "transfer_hashes.json")["entries"]
    assert set(manifest) == set(z.namelist()) - {"transfer_hashes.json"}
    for name, expected in manifest.items():
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts
        assert hashlib.sha256(z.read(name)).hexdigest() == expected
    samples = read_json(z, "data/samples.json")["rows"]
    assert len(samples) == 329 and [s["cache_index"] for s in samples] == list(range(len(samples)))
    counts = Counter((s["task"],s["cohort"]) for s in samples)
    assert dict(counts) == {("DTD","discovery"):94,("DTD","confirmation"):94,("DTD","reserve"):45,
                           ("MNIST","discovery"):40,("MNIST","confirmation"):40,
                           ("DTD","transform"):8,("MNIST","transform"):8}
    base_cohorts = set()
    for task in ("DTD","MNIST"):
        for cohort in ("discovery","confirmation","reserve"):
            pairs = [(s["task"],s["id"]) for s in samples if s["task"]==task and s["cohort"]==cohort]
            assert set(pairs).isdisjoint(base_cohorts) and len(pairs)==len(set(pairs))
            base_cohorts.update(pairs)
    causal_cohorts = read_json(z, "data/causal_splits.json")
    for task, cohort in causal_cohorts.items():
        assert len(cohort["test"]) == 20
        assert {(s["task"],s["id"]) for s in cohort["test"]}.isdisjoint(base_cohorts)
    captures, groups, table = {}, {}, []
    for model in MODELS:
        capture = read_json(z, f"data/{model}/done.json")
        assert capture["n"] == len(samples) and capture["max_forward_error"] < 1e-5
        captures[model] = capture
        subset = read_json(z, f"data/groups/{model}/groups.json")
        groups[model] = subset
        layer = read_csv(z, f"data/groups/{model}/layer_summary.csv")
        assert len(layer) == 9 and {int(r["layer"]) for r in layer} == set(range(4,13))
        for b in range(4,13):
            records = [g for g in subset if g["layer"] == b]
            info = next(r for r in layer if int(r["layer"]) == b)
            assert int(info["discovery_groups"]) == len(records)
            assert int(info["stable_groups"]) == sum(g["stable"] for g in records)
            assigned = set()
            for g in records:
                expect = g["confirmation_jaccard"] >= .5 and sum(p>=.5 for p in g["bootstrap_jaccard"]) >= 3
                assert g["stable"] == expect and len(g["neurons"]) == g["size"] >= 4
                assert set(g["neurons"]).isdisjoint(assigned)
                assigned.update(g["neurons"])
        table.extend(layer)
    choices = read_json(z, "data/causal_summary.json")
    causal = []
    evidence = []
    for item in choices["entries"]:
        model = item["model"]
        if item["status"] != "completed":
            continue
        orig = {g["group"] for g in groups[model] if g["stable"]}
        assert set(item["sources"]).issubset(orig)
        assert {g for g in item["targets"] if g}.issubset(orig)
        rows = read_csv(z,f"data/causal/{model}/interventions.csv")
        assert rows and all(int(r["n"])==20 for r in rows)
        for site in read_csv(z,f"data/causal/{model}/qkv_decomposition.csv"):
            assert float(site["closure_max_abs"]) < 1e-4
        for site in read_csv(z,f"data/causal/{model}/residual_compensation.csv"):
            assert float(site["energy_error"]) < 2e-5
        causal.extend(rows)
        evidence.extend(read_csv(z,f"data/causal/{model}/matched_edge_samples.csv"))
    geo = read_json(z,"data/geometry_summary.json")
    assert {r["model"] for r in geo} == set(MODELS)
    fit = read_csv(z, "data/geometry_comparison.csv")
    transfer = read_csv(z, "data/task_readout_transfer.csv")
    for row in causal:
        if row["contrast"]!="ablation_vs_ref" or row["metric"]!="margin":
            continue
        match=[q for q in transfer if q["model"]==q["group_source_model"]==row["model"]
               and q["task"]==row["task"] and q["source"]==row["source"] and q["metric"]=="margin"]
        assert len(match)==1 and abs(float(match[0]["delta"])-float(row["delta"]))<2e-4
    for model in [r["model"] for r in geo if r["fitted"]]:
        labels={r["method"] for r in fit if r["model"]==model}
        assert {"tree","euclidean_4d","hyperbolic_4d","hyperbolic_plus_shortcuts_4d"}.issubset(labels)
    print("Checks passed for manifest hashes, paired scans, stability gate, split separation and causal identities.")
    return captures,groups,table,choices,causal,geo,fit,transfer,evidence


def head(txt):
    return f"{float(txt):+.3f}"


def interval(row):
    return f"[{head(row['ci95_low'])}, {head(row['ci95_high'])}]"


def residual_summary(z):
    by={}
    for model in MODELS:
        for r in read_csv(z,f"data/causal/{model}/residual_compensation.csv"):
            by.setdefault((r["model"],r["source"],r["layer"],r["module"]),[]).append(r)
    result=[]
    for (model,source,layer,stage),rows in by.items():
        v=np.asarray([[float(r["incoming_mse"]),float(r["outgoing_mse"]),
                       float(r["compensation"])] for r in rows])
        denom=max(float(v[:,0].sum()),1e-12)
        result.append(dict(model=model,source=source,layer=layer,module=stage,n=len(rows),
                           incoming_mse_mean=float(v[:,0].mean()),outgoing_mse_mean=float(v[:,1].mean()),
                           energy_gain=float(v[:,1].sum()/denom),
                           energy_weighted_directional_compensation=float(v[:,0]@v[:,2]/denom),
                           positive_compensation_count=int((v[:,2]>0).sum())))
    return result


def report(captures, groups, table, choices, causal, geo, fit, transfer, evidence, residual):
    lines = [
        "CLIP ViT-B/16 内部功能组与跨层调用 · 纯 CPU 先导实验", "",
        "范围与划分", "",
        "三个检查点分别为 OpenAI 底座、自训 DTD AdamW 专家和公开 MNIST 专家。"
        "每个模型顺序处理同样的 329 个输入，覆盖 B4–B12。实例的计算配额为 0.5 vCPU／2 GiB。",
        "DTD 发现和全 47 类留出各 94 张，沿用 Phase B 清洗划分。另有 45 张此前未用的 DTD Reserve，"
        "覆盖 45 类，Reserve 作为单独检查结果。MNIST 从历史未用测试图另取 40 张发现和 40 张留出，"
        "两集均覆盖 10 类。另有 16 个成对图像变换。",
        "C2 的评估图另外抽取，每任务 20 张。所有 C2 图均避开 C1 所有图。"
        "DTD 的 C2 只覆盖 20 类，指标反映这批图上的干预结果。",
        "",
        "C1 组发现与成员稳定性", "",
    ]
    for model in MODELS:
        rows=[r for r in table if r["model"]==model]
        stable=sum(int(r["stable_groups"]) for r in rows)
        all_count=sum(int(r["discovery_groups"]) for r in rows)
        reserve=sum(int(r["reserve_confirmed_groups"]) for r in rows)
        peak=captures[model]["rss_mib"]
        time_s=captures[model]["stream_s"]
        lines.append(f"• {model}  发现 {all_count} 组，稳定 {stable} 组。其中 {reserve} 组在 DTD Reserve 重分组的"
                     f"最佳 Jaccard 达 0.5。流式采集 {time_s:.1f} 秒，采集进程峰值 {peak:.0f} MiB。")
    lines.extend(["", "每张图保留 CLS 与三个共同 Patch 位置的前激活，另记每个神经元全 Patch 的峰值与位置。"
                 "Q/K/V、目标 Attention 行及 Head 写入范数保留同样的抽样位置。MLP 写入用激活和真实 W2 因子表达。",
                 "无标签发现使用 12 互近邻、Louvain 和三个相似度视角。权重为 0.50 激活相关、"
                 "0.30 输出贡献余弦、0.20 输入导数余弦。输入导数投影成 24 维。四次按图 Bootstrap 完整重建图，"
                 "至少三次 Bootstrap 的最佳组 Jaccard 达到 0.50，且确认集独立分组的 Jaccard 达到 0.50，才保留。"
                 "Reserve 使用不同的任务混合比例，其重现率另报。"])
    lines.extend(["", "C2 独立图片上的跨层筛查和干预", ""])
    n_gate=0
    for info in choices["entries"]:
        model=info["model"]
        if info["status"] != "completed":
            lines.append(f"• {model} 的目标深度范围内没有达到稳定性门槛的来源组。")
            continue
        for source,target,head_site in zip(info["sources"],info["targets"],info["heads"]):
            by={r["contrast"]:r for r in causal
                if r["model"]==model and r["source"]==source and r["metric"]=="margin"}
            a=by["ablation_vs_ref"]
            m=by.get("restore_target_mlp_vs_ablation")
            random=by["ablation_vs_random"]
            status=a.get("classification_mlp_mediation_gate","")=="True"
            n_gate+=int(status)
            l,j=head_site
            n_units=next(g["size"] for g in groups[model] if g["group"]==source)
            lines.append(f"• {model} {source}（{n_units} 个神经元）→ {target or '无合格 MLP 目标'}。"
                         f"移除 Δmargin {head(a['delta'])} {interval(a)}。"
                         f"相比等规模随机组 Δmargin {head(random['delta'])} {interval(random)}。"
                         + (f"恢复目标 Δmargin {head(m['delta'])} {interval(m)}。" if m else "")
                         + f"Attention 候选为 B{l} 的 Head {j}（从 0 起算）。"
                         + ("达到本轮 MLP 分类中介门槛。" if status else "本轮 MLP 分类中介门槛未满足。"))
    lines.extend(["", f"MLP 分类中介门槛通过 {n_gate} 条。门槛要求移除的 margin 区间全低于零，"
                       "且目标恢复的 margin 区间全高于零。表中另有同规模随机组、注意力 QK/V 分支恢复、"
                       "精确项分解、残差方向补偿、两来源交互和逐样本指标。",
                  "以 8 张发现图扫描每个来源组的所有下游稳定组和各 Attention Head，首图另算显式 Attention 的 JVP。"
                  "按实际残差空间的平均写入变化选一个下游 MLP 目标和一个 Head，再用独立样本评估。"
                  "所有区间都是先导探索性的图像配对 Bootstrap 95% 区间。"])
    if residual:
        leading=max(residual,key=lambda r:r["energy_weighted_directional_compensation"])
        lines.append(f"最强的方向性抵消出现在 {leading['model']} 的 {leading['source']} → "
                     f"B{leading['layer']} {leading['module']}，能量加权 R 为 "
                     f"{leading['energy_weighted_directional_compensation']:+.3f}，"
                     f"输出／输入扰动能量比为 {leading['energy_gain']:.3f}。"
                     "这个量用于描述残差流，分类恢复由独立的 margin 和 CE 干预对照判断。")
    lines.extend(["", "任务调用差异", "",
                  "同一来源组的神经元索引在专家及共同底座上执行真实移除。"
                  "不同任务的 margin 在各自样本和固定文本头上计算。原始数据在 task_readout_transfer.csv。"])
    for model in MODELS[1:]:
        own=[r for r in transfer if r["metric"]=="margin" and r["model"]==model
             and r["group_source_model"]==model]
        for name in sorted({r["source"] for r in own}):
            taskval={r["task"]:r for r in own if r["source"]==name}
            results=[f"{task} {head(taskval[task]['delta'])} {interval(taskval[task])}"
                     if task in taskval else f"{task} 未完成" for task in ("DTD","MNIST")]
            lines.append(f"• {model} {name}  " + "，".join(results) + "。")
    for missing in choices.get("missing_transfer",[]):
        lines.append(f"{missing['model']} 在 {missing['task']} 上的补充回放多次以状态 137 退出。"
                     "公开 MNIST 专家的原任务干预保留了完整样本和逐图记录。")
    lines.extend(["", "C3 功能相似图的四点结构与几何比较", ""])
    for g in geo:
        model=g["model"]
        if "distance_spearman" not in g:
            lines.append(f"• {model}  可用组 {g['compared_groups']}，低于几何比较的 8 组门槛。")
            continue
        score=g.get("distance_spearman")
        agree=g.get("heldout_split_agreement")
        reserve=g.get("reserve_split_agreement")
        lines.append(f"• {model}  比较 {g['compared_groups']} 组。"
                     f"留出距离 Spearman {score:.3f}。"
                     f"信息四点 {g['informative_quartets']}/{g['quartets']}。"
                     + (f"留出分割一致 {agree:.1%}，DTD Reserve 一致 {reserve:.1%}。" if agree is not None else ""))
        subset={r["method"]:float(r["confirmation_RMSE"]) for r in fit if r["model"]==model}
        if "euclidean_4d" in subset:
            lines.append("  4 维留出 RMSE  欧氏 "
                         f"{subset['euclidean_4d']:.4f}，双曲 {subset['hyperbolic_4d']:.4f}，"
                         f"双曲加缩短边 {subset['hyperbolic_plus_shortcuts_4d']:.4f}，树度量 {subset['tree']:.4f}。")
            s=[r for r in fit if r["model"]==model]
            best=min(s,key=lambda r:float(r["confirmation_RMSE"]))
            tree=next(r for r in s if r["method"]=="tree")
            lines.append(f"  本轮全部拟合设置中，留出 RMSE 最低为 {best['method']}。"
                         f"树度量的留出乘法失真为 {float(tree['confirmation_multiplicative_distortion']):.2f}。")
    lines.extend(["", "几何结果针对无向功能响应距离。拟合只用发现图，确认图及 DTD Reserve 提供独立距离。"
                       "每层最多抽六个已有稳定组作为几何计算预算。数据表包含 2、4、8 维、树与加缩短边方案。"
                       "信息四点需要两集最短配对和次短配对有至少 0.02 的相对间隔，同时检查非树误差。"
                       "本轮实际恢复的边数很少，几何对因果边的预测能力仍缺少独立样本检验。",
                  "", "复现", "",
                  "远端完整缓存与输出",
                  "/root/autodl-tmp/merging-fr/results/vit_functional_groups_cpu_v4/run",
                  "配置和可复核的小文件在此 ZIP 的 data/，运行脚本在 code/，日志在 logs/。",
                  "在远端仓库根目录执行以下命令复现，三个模型的采集和跨任务回放分别启动进程。",
                  "d=results/vit_functional_groups_cpu_v4",
                  "export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
                  "for m in base self_DTD public_MNIST; do ./run-python -u \"$d/capture.py\" --model \"$m\"; done",
                  "for m in base self_DTD public_MNIST; do ./run-python -u \"$d/groups.py\" --output \"$d/run\" --model \"$m\"; done",
                  "./run-python -u \"$d/causal.py\" --phase interventions",
                  "for m in base self_DTD; do ./run-python -u \"$d/causal.py\" --phase transfer --model \"$m\"; done",
                  "for i in $(seq 0 13); do test -f \"$d/run/readout_part_public_MNIST.csv\" && break; ./run-python -u \"$d/public_stream.py\"; done",
                  "如 PyTorch 回放在 B7 或以后中断，可从最近一层的落盘状态用 NumPy 续跑。",
                  "./run-python -u \"$d/replay_numpy.py\" results/vit_residual_geometry_diagnosis_v1/weights/mnist.safetensors \"$d/run\" results/vit_classification_interface_v3/cache/DTD.npz models/checkpoints/ViT-B-16/pretrained.pt",
                  "./run-python -u \"$d/causal.py\" --phase finalize",
                  "./run-python -u \"$d/groups.py\" --output \"$d/run\" --geometry",
                  "./run-python -u \"$d/export.py\""])
    return "\n".join(lines)+"\n"


def geometry_plot(table, fit, destination):
    fig, axes = plt.subplots(1,2,figsize=(13,5.2))
    fig.subplots_adjust(left=.084,right=.97,top=.76,bottom=.17,wspace=.30)
    fig.text(.084,.935,"Stable groups and held-out geometry",fontsize=20,weight="bold")
    fig.text(.084,.879,"Three ViT-B/16 checkpoints · Discovery bootstrap and independent image partitions",fontsize=10)
    for j,model in enumerate(MODELS):
        data=[r for r in table if r["model"]==model]
        axes[0].bar(np.arange(4,13)+(j-1)*.24,[int(r["stable_groups"]) for r in data],
                    width=.22,color=COLORS[j],label=DISPLAY[model])
    axes[0].set_title("Groups passing the stability gate",loc="left",weight="bold")
    axes[0].set_ylabel("Stable groups"); axes[0].set_xticks(range(4,13)); axes[0].set_xlabel("Block")
    axes[0].legend(frameon=False,fontsize=8)
    keys=["euclidean_4d","hyperbolic_4d","hyperbolic_plus_shortcuts_4d","tree"]
    labels=["Euclidean","Hyperbolic","Hyperbolic\n+ shortcuts","Tree"]
    if fit:
        for j,model in enumerate(MODELS):
            rows={r["method"]:float(r["confirmation_RMSE"]) for r in fit if r["model"]==model}
            axes[1].bar(np.arange(4)+(j-1)*.24,[rows.get(k,np.nan) for k in keys],
                        width=.22,color=COLORS[j])
        axes[1].set_xticks(range(4),labels)
        axes[1].set_ylabel("Confirmation distance RMSE")
    else:
        axes[1].text(.5,.5,"The prespecified geometry gate was not met.",ha="center",transform=axes[1].transAxes)
    axes[1].set_title("Held-out distance fit  ·  4D and tree",loc="left",weight="bold")
    for ax in axes:
        ax.grid(axis="y",alpha=.19)
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def causal_plot(causal, transfers, destination):
    fig, axes = plt.subplots(1,2,figsize=(14,6.1))
    fig.subplots_adjust(left=.12,right=.96,top=.77,bottom=.14,wspace=.52)
    fig.text(.12,.932,"Which selected groups affect downstream readout?",fontsize=20,weight="bold")
    fig.text(.12,.878,"True ablation and restoration · 20 held-out images per task · Paired 95% intervals",fontsize=10)
    items=[r for r in causal if r["metric"]=="margin" and r["contrast"] in
           ("ablation_vs_ref","restore_target_mlp_vs_ablation","restore_head_both_vs_ablation")]
    order=list(dict.fromkeys((r["model"],r["source"]) for r in items))
    captions={"ablation_vs_ref":"Ablation vs reference","restore_target_mlp_vs_ablation":"MLP restore vs ablation",
              "restore_head_both_vs_ablation":"Head restore vs ablation"}
    for j, (key,label) in enumerate(captions.items()):
        for index,r in enumerate(a for a in items if a["contrast"]==key):
            yy=order.index((r["model"],r["source"]))+(j-1)*.19
            v,l,h=map(float,(r["delta"],r["ci95_low"],r["ci95_high"]))
            axes[0].errorbar(v,yy,xerr=[[max(0,v-l)],[max(0,h-v)]],fmt="o",color=COLORS[j],
                             capsize=2,label=label if index==0 else None)
    axes[0].set_yticks(range(len(order)),[DISPLAY[m]+"\n"+g for m,g in order])
    axes[0].invert_yaxis()
    axes[0].set_title("Selected paths",loc="left",weight="bold")
    axes[0].legend(frameon=False,fontsize=7,loc="best")
    ax=axes[1]
    counter=[r for r in transfers if r["metric"]=="margin" and r["model"]==r["group_source_model"]]
    for j, task in enumerate(("DTD","MNIST")):
        indices=[r for r in counter if r["task"]==task]
        for n,r in enumerate(indices):
            v,l,h=map(float,(r["delta"],r["ci95_low"],r["ci95_high"]))
            yy=order.index((r["model"],r["source"]))+(j-.5)*.26
            ax.errorbar(v,yy,xerr=[[max(0,v-l)],[max(0,h-v)]],fmt="o",color=COLORS[j+1],
                        capsize=2,label=task if n==0 else None)
    ax.set_yticks(range(len(order)),[DISPLAY[m]+"\n"+g for m,g in order])
    ax.invert_yaxis()
    ax.set_title("Same group, two task readouts",loc="left",weight="bold")
    ax.legend(frameon=False,fontsize=8)
    for ax0 in axes:
        ax0.axvline(0,color="#35404b",lw=.8)
        ax0.set_xlabel("Change in true-class margin")
        ax0.grid(axis="x",alpha=.19)
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def call_graph(choices, causal, destination):
    rows=[]
    for info in choices["entries"]:
        if info["status"]=="completed":
            rows.extend((info["model"],src,dst,tuple(site)) for src,dst,site in
                        zip(info["sources"],info["targets"],info["heads"]))
    fig, ax=plt.subplots(figsize=(12.5,6))
    ax.set_xlim(0,1); ax.set_ylim(-.42,len(rows)+.20); ax.axis("off")
    fig.subplots_adjust(top=.76,bottom=.10)
    fig.text(.095,.935,"Tested routes from source groups",fontsize=20,weight="bold")
    fig.text(.095,.87,"Solid edges cleared both ablation-loss and recovery intervals. Dashed edges were tested.",
             fontsize=10)
    ax.text(.07,len(rows)+.03,"Source removed",weight="bold",fontsize=11)
    ax.text(.58,len(rows)+.03,"Target restored on the perturbed path",weight="bold",fontsize=11)
    def box(x,y,label,font=9):
        ax.text(x,y,label,fontsize=font,va="center",color="#142536",
                bbox={"boxstyle":"round,pad=.42","fc":"#eef4f7","ec":"#a0b5c4"})
    for k,(m,src,dst,(layer,h)) in enumerate(rows):
        y=len(rows)-k-.58
        values={r["contrast"]:r for r in causal if
                r["model"]==m and r["source"]==src and r["metric"]=="margin"}
        base=values["ablation_vs_ref"]
        box(.07,y,f"{DISPLAY[m]} · {src}\nΔmargin {head(base['delta'])}")
        for dy,contrast,target in (
            (.20,"restore_target_mlp_vs_ablation",f"MLP {dst}"),
            (-.20,"restore_head_both_vs_ablation",f"B{layer} Attention Head {h}"),
        ):
            item=values.get(contrast)
            if item is None:
                continue
            gate=float(base["ci95_high"])<0 and float(item["ci95_low"])>0
            ax.annotate("",xy=(.55,y+dy),xytext=(.38,y),
                        arrowprops={"arrowstyle":"-|>","color":"#08786d" if gate else "#768491",
                                    "lw":1.45,"linestyle":"-" if gate else "--"})
            box(.58,y+dy,f"{target}   Δmargin {head(item['delta'])} {interval(item)}")
    fig.text(.095,.04,"Target effects are compared with the ablated run. Head numbers are zero-based.",
             fontsize=9,color="#435163")
    fig.savefig(destination,dpi=155)
    plt.close(fig)


def group_map(groups, supports, destination):
    fig, axs=plt.subplots(3,1,figsize=(13,7.2),sharex=True)
    fig.subplots_adjust(left=.09,right=.965,top=.80,bottom=.14,hspace=.38)
    fig.text(.09,.943,"Organization of retained groups by depth",fontsize=20,weight="bold")
    fig.text(.09,.886,"Adjacent groups are linked when their response distances are small in both image splits.",
             fontsize=10)
    for model,ax,color in zip(MODELS,axs,COLORS):
        nodes={}; plot=[]
        for layer in range(4,13):
            members=[g for g in groups[model] if g["layer"]==layer and g["stable"]]
            heights=np.linspace(-.67,.67,len(members)) if len(members)>1 else [0.]
            for g,y in zip(members,heights):
                nodes[g["group"]]=(layer,y)
                plot.append((layer,y,g["group"].split("_")[1],g["size"]))
        by={}
        for r in supports:
            a,b=r["source"],r["target"]
            if r["model"]==model and a in nodes and b in nodes and nodes[b][0]==nodes[a][0]+1:
                by[a,b]=(float(r["discovery_distance"]),float(r["confirmation_distance"]))
        if by:
            threshold=float(np.quantile([s[0] for s in by.values()],.35))
            for (a,b),(discovery,confirmation) in by.items():
                if max(discovery,confirmation) <= threshold:
                    ax.plot(*zip(nodes[a],nodes[b]),color="#778e9e",lw=1.2,alpha=.7,zorder=1)
        for x,y,label,n in plot:
            ax.scatter(x,y,s=min(165,15+4*np.sqrt(n)*4),color=color,zorder=2)
            ax.text(x,y+.13,label,ha="center",fontsize=7,zorder=3)
        ax.set_ylim(-.99,.99); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(DISPLAY[model],loc="left",fontsize=10,weight="bold")
        ax.grid(axis="x",alpha=.23)
    axs[-1].set_xticks(range(4,13),[f"B{x}" for x in range(4,13)])
    fig.text(.09,.047,"Circle area reflects group size. Edges are descriptive response similarity.",fontsize=9,color="#435163")
    fig.savefig(destination,dpi=155)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"white","font.size":9})
    with ZipFile(EVIDENCE) as z:
        captures, groups, table, choices, causal, geo, fit, transfer, evidence = verify(z)
        residual=residual_summary(z)
        text = report(captures, groups, table, choices, causal, geo, fit, transfer, evidence, residual)
        note = OUTPUT/"ViT_CPU_功能组先导实验.txt"
        note.write_text(text,encoding="utf-8-sig")
        stats = OUTPUT/"ViT_CPU_功能组与几何.png"
        geometry_plot(table,fit,stats)
        visual=OUTPUT/"ViT_CPU_功能组组织图.png"
        group_map(groups,read_csv(z,"data/group_support.csv"),visual)
        plots=[stats,visual]
        if causal:
            path=OUTPUT/"ViT_CPU_跨层调用干预.png"
            causal_plot(causal,transfer,path)
            plots.append(path)
            graph=OUTPUT/"ViT_CPU_跨层调用图.png"
            call_graph(choices,causal,graph)
            plots.append(graph)
        result=OUTPUT/"ViT_CPU_功能组与因果先导_重点结果.zip"
        with ZipFile(result,"w",compression=ZIP_DEFLATED,compresslevel=6) as out:
            out.write(note,"01_先看这里.txt")
            for i,p in enumerate(plots,start=2):
                out.write(p,f"0{i}_{p.name}",compress_type=ZIP_STORED)
            if "data/group_examples.png" in z.namelist():
                out.writestr("06_高响应图像和Patch.png",z.read("data/group_examples.png"),
                             compress_type=ZIP_STORED)
            for name in z.namelist():
                if name!="data/group_examples.png":
                    out.writestr(name,z.read(name))
            if residual:
                stream=io.StringIO(newline="")
                writer=csv.DictWriter(stream, list(residual[0]))
                writer.writeheader()
                writer.writerows(residual)
                out.writestr("data/residual_stage_summary.csv",stream.getvalue())
            out.write(Path(__file__),"code/report.py")
    with ZipFile(result) as z:
        assert z.testzip() is None
        print("verified archive",len(z.namelist()),result.stat().st_size)


if __name__=="__main__":
    main()
