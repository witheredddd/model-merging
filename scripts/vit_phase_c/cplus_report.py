"""Recompute reported outcomes and build the one-file desktop result bundle."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from cplus_aggregate import COHORTS, MODELS, effects


DISPLAY = {"self_DTD": "自训 DTD", "base": "OpenAI 底座"}
COHORT_NAMES = {"combined":"全部 200 张","unused_reserve":"未用 Reserve 163 张",
                "historical_clean_confirmation":"历史干净确认 37 张"}


def json_item(z, name):
    return json.loads(z.read(name))


def verify(z):
    assert z.testzip() is None
    stored = json_item(z, "bundle_checksums.json")
    assert set(z.namelist()) - {"bundle_checksums.json"} == set(stored)
    for name, des in stored.items():
        assert not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
        assert hashlib.sha256(z.read(name)).hexdigest() == des
    summary = json_item(z, "data/summary.json")
    manifest = json_item(z, "data/samples.json")
    targets = {r["id"]:r for r in manifest["test"]}
    assert len(targets) == 200
    assert len({r["label"] for r in targets.values()}) == 47
    assert len({r["id"] for r in manifest["calibration"]}) == 24
    assert set(targets).isdisjoint(r["id"] for r in manifest["calibration"])
    counts = Counter(r["cohort"] for r in targets.values())
    assert summary["cohorts"] == counts == {"unused_reserve":163,"historical_clean_confirmation":37}
    for model in MODELS:
        rows = [json.loads(line) for line in z.read(f"data/{model}/paired_images.jsonl").splitlines()]
        assert len(rows) == 200 and {r["id"] for r in rows} == set(targets)
        for row in rows:
            assert all(row[k] == targets[row["id"]][k] for k in ("label","category","cohort","file"))
        report = summary["models"][model]["effects"]
        independently = effects(rows)
        for c in independently:
            for arm, estimate in independently[c].items():
                for metric, fields in estimate.items():
                    for field, value in fields.items():
                        assert np.isclose(value, report[c][arm][metric][field], rtol=1e-12, atol=1e-12)
        slab = z.read(f"data/{model}/numeric_excerpt.npz")
        with np.load(io.BytesIO(slab)) as a:
            assert int(a["image_id"]) in targets
            for prefix in ("B06_", "B09_"):
                get = lambda key: a[prefix + key]
                ds = get("s1")-get("s0")
                da = get("a1")-get("a0")
                dm = get("m1")-get("m0")
                recovered = get("s0")+ds
                quickgelu = recovered / (1 + np.exp(np.clip(-1.702*recovered, -87, 87)))
                assert np.max(np.abs(ds-(get("h1")-get("h0")) @ get("w1").T)) < 4e-4
                assert np.max(np.abs(da[:,a["neurons"]]-(quickgelu-get("a0")[:,a["neurons"]]))) < 4e-4
                assert np.max(np.abs(dm-da @ get("w2").T)) < 4e-4
    return summary


def stat(s):
    return f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def clears(s):
    return s["hi"] < 0 or s["lo"] > 0


def report(s):
    dtd = s["models"]["self_DTD"]
    base = s["models"]["base"]
    est = lambda model, key, c="combined": model["effects"][c][key]["margin"]
    ab = est(dtd,"B08_dose_1")
    fresh = est(dtd,"B08_dose_1","unused_reserve")
    token = est(dtd,"B08_vs_exact_token_norms")
    single = est(dtd,"B08_single_group_restore_gain")
    triple = est(dtd,"B08_three_group_restore_gain")
    source_specific = "逐 Token 等范数对照下，来源组移除造成更多损失。" if token["hi"] < 0 else (
        "逐 Token 等范数对照造成更大的损失。" if token["lo"] > 0 else
        "逐 Token 等范数对照后，来源组与对照的差异区间跨零。")
    primary = ("独立 Reserve 复现了该组移除后 margin 下降。" if fresh["hi"] < 0 else
               "独立 Reserve 的估计区间跨零。" if not clears(fresh) else "独立 Reserve 的效应方向与上轮相反。")
    target_language = ("单组和三组恢复均没有可靠的正向改善。" if max(single["lo"],triple["lo"]) <= 0 else
                       "至少一种预先选定的组恢复在这批图上提高了 margin。")
    r = [
        "Phase C+｜DTD 的 MLP 读取、激活与写入",
        "",
        f"B08_G22 完整移除后全样本 Δmargin {stat(ab)}。{primary}{source_specific}{target_language}",
        "",
        "样本和记录",
        "",
        "OpenAI CLIP ViT-B/16 与自训 DTD 使用相同的 200 张图，覆盖 47 类。"
        "其中 163 张来自此前未用 Reserve，另 37 张来自历史干净确认集。候选路径和替代组先在另 24 张图上选择。",
        "B4–B12 的干预计算和逐层汇总使用全部 196 个 Patch 加 CLS。常规机器记录为每图 49 个空间分层 Patch 加 CLS，"
        "3 张审计图每个模型保存全部 197 个 Token 的 float32 数据。报告区间为 4000 次配对图像 Bootstrap 的 95% 区间。"
        "完整表还给出类别等权区间。各项探索性对照未做多重比较校正。",
        "",
        "B08 主结果",
        "",
    ]
    for c in COHORTS:
        v = est(dtd,"B08_dose_1",c=c)
        r.append(f"• {COHORT_NAMES[c]}（{v['n_classes']} 类）  自训 DTD Δmargin {stat(v)}，"
                 f"类别等权 {v['macro_mean']:+.3f} [{v['macro_lo']:+.3f}, {v['macro_hi']:+.3f}]。")
    r.extend([
        f"• 自训 DTD 的 B08 剂量 0.25 / 0.5 / 1  {stat(est(dtd,'B08_dose_0.25'))} / "
        f"{stat(est(dtd,'B08_dose_0.5'))} / {stat(ab)}。",
        f"• 底座自选 B08 组完整移除  {stat(est(base,'B08_dose_1'))}。两个模型的来源组按各自上轮成员定义。",
        f"• 自训 DTD 相对等规模随机组 {stat(est(dtd,'B08_vs_same_size'))}，"
        f"相对逐图全局等范数 {stat(est(dtd,'B08_vs_exact_rms'))}，相对逐 Token 等范数 {stat(token)}。",
        f"• 两组未缩放替代组写入能量约为来源组的 "
        f"{100*dtd['energy']['combined']['energy_1']['full_rms_power_ratio']:.2f}% / "
        f"{100*dtd['energy']['combined']['energy_2']['full_rms_power_ratio']:.2f}%。"
        "逐 Token 对照保留替代组方向并逐位置缩放，所以它检验等幅条件下的方向差异。",
        f"• 校准期最大贡献神经元 {dtd['dominant']['id']} 占组内单元写入能量和的 "
        f"{100*dtd['dominant']['unit_energy_fraction']:.1f}%。"
        f"单独移除 {stat(est(dtd,'B08_dominant_unit'))}，移除其余成员 {stat(est(dtd,'B08_remaining_units'))}，"
        f"全组减去两部分效应之和 {stat(est(dtd,'B08_unit_interaction'))}。",
        "",
        "跨层读取与恢复",
        "",
    ])
    for model in MODELS:
        z=s["models"][model]
        consistency=z["functional_consistency"]
        for source in ("5","8"):
            n=int(source)
            f=z["layers"]["combined"][source]
            one=[row for row in f if row["dose"]==1]
            near, late=one[0], one[-1]
            d=consistency[source]["immediate_read"]["combined"]
            groups=[(name, value) for layer in one for name,value in layer["group_writes"].items()]
            groups=sorted(groups,key=lambda item:item[1],reverse=True)
            top="、".join(f"{name}（{value:.4f}）" for name,value in groups[:3])
            r.append(f"• {DISPLAY[model]} {z['source_names'][source]}。Patch 预激活变化 RMS "
                     f"B{n+1} {near['ds_patch']:.4f}，B12 {late['ds_patch']:.4f}。"
                     f"B{n+1} 把 Attention 写入固定在原值时，Patch 直接读取项 RMS {d['direct_pre_patch_rms']:.4f}，"
                     f"Attention 差分项 {d['attention_pre_patch_rms']:.4f}。"
                     f"留出图写入变化最大的稳定组为 {top}。")
    r.extend([
        f"• 自训 DTD B05 完整移除 {stat(est(dtd,'B05_dose_1'))}，"
        f"恢复早期 {dtd['repair']['early']} 的增益 {stat(est(dtd,'B05_early_group_restore_gain'))}。",
        f"• 自训 DTD 恢复 {dtd['repair']['single']} 的增益 {stat(single)}，"
        f"共同恢复 {'、'.join(dtd['repair']['joint'])} 的增益 {stat(triple)}。"
        f"整层 B{dtd['repair']['full_layer']} MLP 恢复 {stat(est(dtd,'B08_single_full_mlp_restore_gain'))}，"
        f"B9–B12 MLP 全部写入恢复 {stat(est(dtd,'B08_all_downstream_mlp_restore_gain'))}。",
        f"• 自训 DTD B08 纯残差传递时 Δmargin {stat(est(dtd,'B08_residual_only'))}，"
        f"实际传播与纯残差传递之差 {stat(est(dtd,'B08_propagated_minus_residual'))}。"
        f"B05+B08 固定来源写入联合移除的交互 {stat(est(dtd,'joint_interaction'))}，"
        f"联合路径恢复共同目标 {dtd['repair']['shared_target']} 的增益 {stat(est(dtd,'joint_shared_group_restore_gain'))}。",
    ])
    q=dtd["functional_consistency"]
    dtd8=[x for x in dtd["layers"]["combined"]["8"] if x["dose"]==1]
    r.extend([
        f"• 自训 DTD B05 / B08 的下游组写入排序在校准与 Reserve 间的 Spearman 相关为 "
        f"{q['5']['group_rank_correlation_calibration_reserve']:.2f} / "
        f"{q['8']['group_rank_correlation_calibration_reserve']:.2f}。"
        f"固定 B08 组在 {q['8']['response_class_n']} 个共享类别上的 Patch 响应排序相关为 "
        f"{q['8']['response_class_rank_rho']:.2f}。",
        "• 自训 DTD B08 移除后，各层整块输出／输入扰动能量比  "
        +"，".join(f"B{x['layer']} {x['block_power_gain']:.2f}" for x in dtd8)+"。",
        "",
        "固定 Attention 的读取对照描述相邻层的实际计算差分。更远层的写入变化包含多层传播。"
        "组内单元能量与合成方向、计算传播与分类恢复分别报告。",
        "本轮聚焦 DTD 的读取—写入验证。上一轮几何拟合明细随附供复算。",
    ])
    return "\n".join(r)+"\n"


def plot(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dtd=summary["models"]["self_DTD"]
    base=summary["models"]["base"]
    fig, axes=plt.subplots(1,3,figsize=(16,5.2),gridspec_kw={"width_ratios":[1,1,1.16]})
    colors=("#007c78","#355e85")
    doses=(.25,.5,1.)
    for obj,color,label in zip((dtd,base),colors,("Self-trained DTD","OpenAI base")):
        effects_=obj["effects"]["combined"]
        estimates=[effects_[f"B08_dose_{dose:g}"]["margin"] for dose in doses]
        values=np.array([r["mean"] for r in estimates])
        errors=np.array([values-[r["lo"] for r in estimates], [r["hi"] for r in estimates]-values])
        axes[0].errorbar(doses,values,yerr=errors,fmt="o-",color=color,capsize=3,label=label)
    axes[0].axhline(0,color="#7b8792",lw=1)
    axes[0].set(xlabel="Fraction of B8 write removed",ylabel="Change in true-class margin",xticks=doses)
    axes[0].legend(loc="best",frameon=False)
    axes[0].set_title("B8 dose response",loc="left",fontweight="bold")
    for source,color in zip(("5","8"),colors):
        rows=[r for r in dtd["layers"]["combined"][source] if r["dose"]==1]
        axes[1].plot([r["layer"] for r in rows],[r["dm_patch"] for r in rows],"o-",
                     color=color,label=f"B{source} source")
    axes[1].set(xlabel="Downstream block",ylabel="Patch write change (RMS)",xticks=list(range(6,13)))
    axes[1].legend(frameon=False)
    axes[1].set_title("DTD downstream MLP writes",loc="left",fontweight="bold")
    keys=("B08_vs_same_size","B08_vs_exact_token_norms","B08_single_group_restore_gain",
          "B08_three_group_restore_gain","B08_all_downstream_mlp_restore_gain")
    labels=("vs same size","vs token-matched norm","Restore single group","Restore three groups","Restore B9–B12 MLP")
    for j,key in enumerate(keys):
        s=dtd["effects"]["combined"][key]["margin"]
        x=s["mean"]
        axes[2].errorbar(x,j,xerr=[[x-s["lo"]],[s["hi"]-x]],fmt="o",color=colors[j>=2],capsize=3)
    axes[2].axvline(0,color="#7b8792",lw=1)
    axes[2].set(yticks=list(range(len(labels))),yticklabels=labels,xlabel="Paired change in margin")
    axes[2].invert_yaxis()
    axes[2].set_title("DTD controls and restorations",loc="left",fontweight="bold")
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.suptitle("Phase C+  ·  ViT read, activate and write",fontweight="bold",fontsize=16)
    fig.tight_layout(rect=(0,0,1,.92),w_pad=3)
    fig.savefig(destination,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def build(evidence, previous, destination):
    with ZipFile(evidence) as inzip:
        s=verify(inzip)
        summary=report(s)
        temp=destination.with_suffix(".tmp")
        figure=destination.parent/"Phase_Cplus_读取与写入.png"
        plot(s,figure)
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=6) as out:
            out.writestr("实验结果.txt",summary.encode("utf-8-sig"))
            out.write(figure,"主要结果.png",compress_type=ZIP_STORED)
            out.writestr("复算索引.txt",(
                 "data/summary.json 存各干预、数据子集和误差区间。\n"
                 "data/samples.json 存 24 张校准图和 200 张评估图的来源。\n"
                 "各模型 paired_images.jsonl 每行是一张图，含分类读出、逐层读取与写入、投影补偿和对照能量。\n"
                 "各模型 plan.json 存原始功能组成员和锁定的恢复目标、匹配对照。\n"
                 "numeric_excerpt.npz 含可直接复算两层公式的 h/s/a/m 切片和 W1/W2。\n"
                 "code/cplus_aggregate.py 定义复算逻辑，code/cplus_report.py 读取远端证据包核对全部分类统计。\n"
                 "previous_c1_c3_evidence.zip 含上一轮功能组成员、原始干预记录、几何拟合明细和代码。\n"
                 "远端完整追踪文件位于 /root/autodl-tmp/merging-fr/results/vit_read_write_cpu_cplus/{base,self_DTD}/traces。\n"
                 "在原项目根目录将 code 文件放在该实验目录，然后单独运行 ./run-python -u results/vit_read_write_cpu_cplus/cplus.py --model self_DTD，"
                 "将模型改为 base 复算底座。设定 OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1、MKL_NUM_THREADS=1、CUDA_VISIBLE_DEVICES 为空。\n"
            ).encode("utf-8-sig"))
            for entry in inzip.infolist():
                out.writestr(entry.filename,inzip.read(entry))
            out.write(Path(__file__),"code/cplus_report.py")
            out.write(previous,"previous_c1_c3_evidence.zip",compress_type=ZIP_STORED)
    with ZipFile(temp) as z:
        assert z.testzip() is None
        assert z.read("实验结果.txt").decode("utf-8-sig")==summary
        with ZipFile(io.BytesIO(z.read("previous_c1_c3_evidence.zip"))) as old:
            assert old.testzip() is None
            assert {"data/geometry_comparison.csv","data/groups/self_DTD/groups.json",
                    "data/causal/self_DTD/interventions.csv","code/causal.py"}.issubset(old.namelist())
    temp.replace(destination)
    destination.with_name("Phase_Cplus_实验结果.txt").write_text(summary,encoding="utf-8")
    print(f"Validated {destination} ({destination.stat().st_size} bytes)")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    build(a.evidence,a.previous,a.destination)
