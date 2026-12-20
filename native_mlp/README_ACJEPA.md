# Native MLP — Action-conditioned JEPA (Stage 2 新版)

## 目标

沿用 V-JEPA 2-AC 的核心 one-step teacher-forcing 形式：用冻结的同一表征编码器取得当前状态和目标状态，通过已知动作预测目标的隐表征。这里的动作是向真实原生 MLP 组合加入一项固定 RW 原语（共享强度 gamma），不是像素生成，也不是原语参数反演。参见 V-JEPA 2 §3.1, https://arxiv.org/abs/2506.09985 。

本实现是面向模型融合的**单步改编**，不是完整复现 V-JEPA 2 的遮挡预训练、机器人动作空间或多步自回归规划。

### 数据和目标

固定 Stage 1 字典及 CLIP，合法组合 S 下计算实际 MLP 输入 H_l^S 和实际观察块输出 s_b^S（完整 197x768 Token）。同一冻结骨架添加候选 u 后重新前向，获取真实目标 s_b^(S+gamma*u)。只使用干预前的真实状态作为 predictor 的状态输入，不使用干预后状态做输入。

表示：

    a_u = z_u = Exp_o(Encoder(各参考图像上原语真实的 QuickGELU read/write 行为))
    s_hat_after = s_before + scale * P(H_l^S, s_before, z_u, gamma, relative_horizon)
    L = mean(abs(s_hat_after - stopgrad(s_after))) / scale

其中 scale 是**唯一一个训练集统计的全局绝对差分尺度**。实际计算使用数学等价的 normalized delta L1，避免两个接近的绝对表征在浮点减法中造成精度损失。既不把输出能量压小作为正则，也没有第二条人为几何/坍缩损失。

原语编码器全量使用 197 个 Token 的激活模式、写向量方向及响应幅度，参考图像使用数据依赖注意力汇聚。无任务 ID、绝对层 ID、神经元 ID、固定查询槽位。预测时提供明确的相对观察距离（并非绝对层索引）。

真正的候选原语 Lorentz-64D 坐标充当 action token，并通过 Lorentz 距离归一化注意力读取实际输入 Token；后续 Transformer 处理 action 与当前状态 Token。所有候选信息必须通过该坐标进入预测器，没有直接 RW 参数捷径。注意力在实际 Token 轴归一化，不是跨候选归一化。隐藏宽度 512。不存在 Fermi–Dirac 核或学习 64 个人工查询。

观察位置轮换当前块、后续块和最后块，统一使用相同预测器和同一种隐表征损失。最终 CLIP 512D 变化通过冻结的 post_layernorm 和视觉投影进行物理验证，而非训练一个额外的 512D 回归头。

## 使用方式

先将整个 zip 解压到独立目录。沿用已有 Stage 1 checkpoint、base/projection checkpoint、数据及环境，不要重训 Stage 1，不要覆盖原先长跑目录中的旧模型。

    python -m native_mlp.main acjepa-selftest

建议先通过小规模 smoke run（仍覆盖指定全部层，实际抽样覆盖需看报告）：

    python -m native_mlp.main stage2-acjepa \
      --work-dir ./outputs/native_mlp \
      --task-order cars,mnist --layers all \
      --train-trajectories 8 --val-trajectories 3 \
      --rollout-steps 3 --epochs 2 --batch-contexts 2 --lr 1e-4

正式训练默认 96/24 条轨迹，8 个真实候选，3 个 prefix，20 epochs；可通过 CLI 调节，不应把 2 transformer blocks、8 attention heads 等计算容量解释为能力数量。每个 context 单独向前与反向，batch-contexts 为梯度累积的 context 数。目标缓存 float32；正式配置建议预留数 GB CPU 内存和磁盘。新缓存目录 stage2_acjepa_caches，检查点与报告文件以 stage2_acjepa_ 开头。旧 stage2 子命令保留仅供复现旧版；**新训练必须使用 stage2-acjepa**。

## 关键验证

报告提供：
- 标准 R²/零基准 R²、预测方差比。
- 同一个 context 中跨真实候选中心化后的 R² 和方差比。
- 按动作层、观测关系（local / downstream / final），以及未训练干预的候选拆分。
- 真实最终 512D CLIP 差分。
- 候选到真实 Token 的注意力变化、双曲坐标半径/成对距离和切空间参与秩。
- 同一未见 context 中，候选双曲最近邻的真实干预差分误差与均匀随机候选的误差对比。这不是整个字典的全局替代审计。
- 完整训练完成后保存坐标字典，明确保留原始字典下标。

图像池和组合支持集合分离；训练候选干预排除保留原语。保留原语仍可能是背景组合的一部分，因此不得称为从未出现过的参数。此外参考图片取自训练图片，不属于验证池。旧 Fermi–Dirac audit 和 EC 接口不兼容，明确不运行，不冒充已完成 EC 兼容。

## 验证边界

当前交付环境没有 PyTorch，因此只有 Python 编译及入口解析实测通过。synthetic CPU selftest 随包提供，但未在此执行成功（ModuleNotFoundError: torch）。需要先在你已有训练环境执行它并进行真实数据 smoke run。在观测状态有歧义时，真实的组合 S 可能包含前后两个观测状态之外的信息；这版是一步有观测的预测，并不保证闭环多步预测、功能几何组织或模型融合性能成立。这些是下一步实验需要检验的问题。
