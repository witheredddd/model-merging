# Native MLP Stage 2 — 原语级有向连接预测（Graph-JEPA-inspired）

本补丁仅新增 `native_mlp/stage2_graphjepa/`，不覆盖旧 Stage 2、已经修正的 rw_pure/rw_mult_amp 文件和 Stage 0/1。无需重训 Stage 0/1；不调用 EC 或旧 Fermi–Dirac 审计。训练需现有 CLIP、Stage 1 字典、处理器及原工程的已准备资源。

## 预测什么

源节点 u 是当前未启用、可合法加入 native MLP 的真实 RW 原语，目标节点 v 是严格后续层当前已经启用的真实 RW 原语。背景 S 不变，仅增加 gamma*u。对实际模型前向采集 v 所在层的 MLP 前 post-LN2 输入 h_before、h_after，使用冻结的原生 RW 函数：

    a_v(h) = QuickGELU(r_v^T h + b_v)
    e_uv = |beta_v| * ||w_v||_2 * RMS_{t=1..197}(a_v(h_after[t]) - a_v(h_before[t]))
    p_teacher(v|u,S,x) = e_uv / sum_{v'} e_uv'

这是真实总干预影响的无符号相对分布，并不是直接/单跳归因图，也不是绝对幅值或正负符号预测。目标没有使用几何近邻人为构造，采样的目标身份在干预前就确定。若整行真实影响为零，该源没有可定义的分布，排除该行并报告覆盖率。

共享原语编码器用纯 RW 的签名（参考图上的全 Token 读模式 × RMS 归一化写向量）生成 Lorentz-64D 坐标；删除加性 energy，自适应平滑径向上界替代硬截断。所有 197 个 Token 均使用，中间宽度 512。不输入任务 ID、绝对层 ID 或任意学习 query/槽位。

每个实际源原语提供一个 directed query，每个实际后续目标原语提供一个 key。源/目标在自己的共享坐标上使用已知原生读状态、gamma、实际目标权重和相对层跨度进行角色条件化；连接 logit 仅由 Lorentz 距离生成。唯一训练目标为 KL(p_teacher || p_pred)，不再解码 197×768 隐状态，不做原语重建热身。该方案受 Graph-JEPA 的结构预测启发，采用冻结的 native CLIP/dictionary 教师，不是原论文 EMA+子图划分的逐字复现。

## 使用

将补丁解压到原工程根目录（该目录原本已有 native_mlp/）。不覆盖旧文件。使用现有 Python 环境：

```bash
python -m native_mlp.stage2_graphjepa selftest
python -m native_mlp.stage2_graphjepa train \
  --work-dir ./outputs/native_mlp \
  --task-order cars,mnist --layers all \
  --train-trajectories 96 --val-trajectories 24 --rollout-steps 3 \
  --candidates 8 --target-nodes 128 --eval-target-nodes 256 \
  --ref-images 32 --epochs 20 --lr 1e-4 --batch-contexts 4 \
  --run-tag graph_edges_v1
```

若原训练使用显式路径，沿用原命令的 `--work-dir`、`--dictionary-ckpt`、`--base-ckpt`、`--proj-ckpt`、`--heads-dir`、`--cache-dir` 等参数。`--target-nodes`、`--eval-target-nodes` 是本次前向采样的真实接收节点数，不是模型维度或人为指定能力组；设 0 可以枚举所有符合条件的接收节点，代价较大。`--encode-chunk` 仅控制显存。首次运行重新生成独立缓存 `stage2_graphjepa_caches/`（旧缓存不记录真实后续 MLP 输入与边值）；同一配置自动复用。

## 看结果

输出对应 `stage2_graphjepa_*_graph_edges_v1` 的 checkpoint、坐标表和 JSON（包含 Epoch 0 与训练曲线数据）。优先看 validation/all 下的 `recall@1/8/16`、`captured_true_mass@k`/`oracle_true_mass@k`、`random_recall@k`、`kl_reduction_vs_uniform`。同时看 `heldout_source`、逐源/目标层、层间跨度、`connection_profile_neighbors.nearest_over_random`（同上下文源原语功能近邻的真实下游响应分布误差比），以及 `static_geometry_recall@k`。所有连接排名指标均限定真实采样接收池，而非全字典；当对应预算为 0 时是在当前后续层的全部启用合格接收原语里排序。没有硬性 R² 门槛。

严格的 holdout 源/接收节点不会被训练的编码/边监督直接使用，但可能存在于冻结教师的原生背景（并非从模型中删除）；图像池、组合支持互斥。B12 作为最后一层只作接收节点，所有 B1–B12 原语都导出坐标。相同层无直接因果边，通过真实下游连接模式可以形成相似功能区域。原语坐标表保存原始 (layer,dict_id) 映射；不固定区域数量，可按半径或显式检索预算取出真实原语，例如：

```bash
python -m native_mlp.stage2_graphjepa region \
  --coords /实际路径/stage2_graphjepa_..._coords.pt \
  --layer B9 --dict-id 123 --radius 1.5
```

不加 `--same-layer` 时允许跨层区域检索。该区域检索本身不意味着已验证功能可替代性；不要运行旧 EC/FD 审计。

## 交付前检查

- PyTorch 2.5.1 CPU、Transformers 4.48.3：8/8 自测通过，包括微型真实 CLIP 的 native 绑定、前向干预、重新缓存、完整训练循环、保存坐标和区域检索。
- 正式形状 32 张参考图 × 197 Token × 768D、8 个源节点 × 128 个真实接收节点、512 中间宽度和 Lorentz-64D：前后向成功，梯度有限且 RW 读/写梯度均非零。
- 未在你的真实 GPU / Cars+MNIST 检查点上训练，尚无真实的预测准确率或全局区域质量结论。
