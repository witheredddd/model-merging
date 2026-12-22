# 八任务 MLP-Only 纯球面双字典最优传输与代理辅助进化蒸馏：四阶段技术方案

本文档介绍本仓库的**四阶段技术方案**（对应入口 `python main.py run-mainline`），涵盖问题约束、四阶段数学定义、**`3072×3072` 信赖域联合 Cholesky 闭式解的核心机制**、`SUN397` 早停诊断与代码模块映射。

## 一、主线问题定义与硬性工程约束

1. **同宽度无路由单模型目标**：
   - 基座：OpenAI CLIP ViT-B/16（12 层 Transformer，隐藏维度 $d = 768$，每层 MLP 宽度 $K = 3,072$，共 $197$ 个视觉 Token）。
   - 架构约束：全程**仅微调与融合 12 层 MLP（共 48 个参数张量）**；Attention、LayerNorm、Patch/Positional Embedding、Visual Projection 与 8 个任务的零样本分类头（共 151 个非 MLP 张量 + 投影头）保持**严格冻结（非 MLP 权重零改动）**。
   - 推理约束：最终融合学生模型与单个原生 CLIP ViT-B/16 结构与参数量 100% 一致，**零任务 ID 路由、零参数生成 Decoder、零参数余弦预归并（`0% param_ref`）**。
2. **严格三分数据隔离（Zero Test Leakage）**：
   - `train_ds`：Stage 1 专家训练、Stage 2 教师特征缓存、Stage 3 球面编码器训练、Stage 4 无标签校准状态（每任务 16 张图）与特征蒸馏；
   - `val_ds`：Stage 1 选模、Stage 2 零漂移保真门控、Stage 4 进化适应度（400 步）与在线 Ridge 代理拟合；
   - `test_ds`（官方完整 **`90,133` 张测试图**）：训练、选种、进化与续训全程零接触，仅在 `python main.py evaluate-testset` 中一次性流式评测。

## 二、四阶段主线流水线（Stage 1 → Stage 4）

```mermaid
flowchart LR
    S1["Stage 1: 八专家 MLP-Only 训练\n(统一 RRC + 分层验证 + 双选模跟踪)"] --> S2["Stage 2: 渐进式共享 RW 大字典\n(零步直复用 294,912 -> 271,725 原语)"]
    S2 --> S3["Stage 3: 12 层冻结球面功能空间\n(DirectFunctionEncoder -> S^63)"]
    S3 --> S4A["Stage 4A/4B: FastPAM 选出 3,072 小字典\n+ 冻结球面编码器逐层干净投影"]
    S4A --> S4B["Stage 4B: 容量均衡球面 Sinkhorn OT\n+ 3072x3072 信赖域联合 Cholesky 闭式解"]
    S4B --> S4C["Stage 4C: 104D 在线 Ridge 代理辅助\nMOEA/D+GGA+LNS 400 步进化搜索"]
    S4C --> S4D["Stage 4D/4E: Pareto 代表解无缝续训至 1,000 步\n+ 官方 90,133 张 test_ds 终评与 Pareto 分析"]
```

### Stage 1：八任务 MLP-Only 专家训练（`stage1_expert_training/`）
- **统一训练配方（`unified_rrc`）**：在全部 8 个任务（`Cars`, `MNIST`, `DTD`, `EuroSAT`, `GTSRB`, `RESISC45`, `SUN397`, `SVHN`）上统一启用 `RandomResizedCrop`、解耦 AdamW（2D 权重 `wd=0.1`、偏置 `wd=0.0`、`lr=1e-5`、有效批大小 `128`、梯度裁剪 `1.0`）与语义安全翻转规则（数字/交通标志 `MNIST`, `GTSRB`, `SVHN` 禁用水平翻转）。
- **分层验证切分与双选模器同步跟踪**：
  - 针对 `SUN397`（397 类 × 50 张 = `19,850` 张），旧版非分层随机划分曾导致单类验证样本低至 0 张，且 `min_val_ce` 在固定高温度 `logit_scale = 100.0` 下于 **第 400 步（仅 ~2.9 epochs，`test_acc = 76.64%`）** 因置信度锐化提前早停，而同轨迹 `val_acc` 实际单调上升至第 2400 步的 **`78.89%`（+2.52 pp）**。
  - 主线 `unified_rrc` 默认采用严格分层切分（`SUN397` 每类精确 `45 train + 5 val`），并在内存中同时追踪 `max_val_acc` 与 `min_val_ce` 两套最优快照；同时保留 `exact_repro`（严格复现 `92.05%` 原始八专家）与 `ablate-sun397`（`SUN-A..D` 四组对照消融），所有新实验默认写入 `checkpoints/experts_<version_tag>/`，绝不覆盖原始教师权重。

### Stage 2：渐进式共享原生 RW 原语大字典（`stage2_shared_dictionary/`）
- 将每层 `CLIPMLP` 等价改写为 $3,072$ 个原生读写（Read-Write, RW）原语之和：
  $$f_i(H) = \operatorname{QuickGELU}(H r_i + b_i)\, w_i^\top, \qquad r_i, w_i \in \mathbb{R}^{768},\; b_i \in \mathbb{R}$$
- 按任务顺序渐进注册 8 个专家，对功能距离高度一致的原语对执行 **1-to-1 主配对批归并（`batch_size=64`）+ 零步直接复用（`joint_rw_steps=0`）**：
  - 已注册专家字典参数全程冻结，跨任务漂移严格为 **`0.0`**；
  - 新任务整体验证集相对特征误差受 `fidelity_mse_eps = 0.005` 门控保护，不满足时自动二分回退；
  - 在基线 8 专家上将 $12 \times 8 \times 3,072 = 294,912$ 个原始原语无损压缩为 **`271,725` 个有效活跃原语**（节省 `23,187` 个冗余原语），构成每层大字典 $\mathcal{D}_\ell^L$。

### Stage 3：12 层独立冻结球面功能空间（`stage3_spherical_space/`）
- 对大字典中每个原语 $i$，在真实激活该原语的多任务图像隐藏状态 $(H_\ell(x), B_\ell(x))$（保留全部 197 个 Token）上定义其 **LayerNorm 后功能增量**：
  $$\Delta_i(x) = \operatorname{LN}\bigl(B_\ell(x) + f_i(H_\ell(x))\bigr) - \operatorname{LN}\bigl(B_\ell(x)\bigr)$$
- 每层独立训练跨专家共享的注意力集合编码器 $E_\ell$（`DirectFunctionEncoder`，严格满足零效应不动点 $\Delta = 0 \Rightarrow z = 0$，无参数生成 Decoder、无强制正交约束），通过加权关系距离对齐损失与同原语跨图像集合一致性损失训练 40 个 Epoch 后**永久冻结**，为每个原语导出唯一单位球面坐标与任务能量质量：
  $$z_{\ell,i}^L \in \mathbb{S}^{63}, \qquad d_\ell(i, j) = 1 - \langle z_{\ell,i}^L, z_{\ell,j}^L \rangle, \qquad m_{e,i} \ge 0$$

### Stage 4：小字典投影、球面最优传输、闭式 Cholesky 重建、进化搜索与蒸馏（`stage4_transport_evolution_distill/`）

Stage 4 是主线融合的核心阶段，内部严格按五步串联：

#### 4.1 球面 FastPAM 选出 $K=3,072$ 初始学生小字典 $\mathcal{D}_\ell^{S,0}$
在 $\mathbb{S}^{63}$ 上求解能量加权球面 K-Medoids（`select_student_medoids_fastpam`，`max_swaps=256`），直接从每层大字典 $\mathcal{D}_\ell^L$ 中选出 $K = 3,072$ 个真实代表原语作为学生初始槽位 $s_1,\dots,s_{3072}$，天然具备原生参数 $(r_j^0, b_j^0, w_j^0)$。

#### 4.2 冻结球面编码器逐层局部干净投影
不跨层级联未传输的半成品网络，而是直接在每一层干净的多专家教师校准状态 $(H_\ell, B_\ell)$ 上局部测量 `3,072` 个初始学生槽位的 $\Delta_j^{S,0}(x)$，送入**冻结的 Stage 3 编码器 $E_\ell$** 投影得到无跨层衰减的学生球面坐标 $z_{\ell,j}^{S,0} \in \mathbb{S}^{63}$（12 层测量覆盖率 `100.0%`，中层 `B05..B08` 与教师 Medoid 余弦 `p10` 稳定在 `+0.5879..+0.6462`）。

#### 4.3 容量均衡对数域球面 Sinkhorn OT 与稀疏支撑保底
给定任务偏好向量 $\lambda \in \Delta^7$，构造源原语质量分布 $\mu_\ell(\lambda)$，在球面代价 $C_{ij} = 1 - \langle z_{\ell,i}^L, z_{\ell,j}^{S,0} \rangle$ 上求解容量均衡对数域 Sinkhorn 最优传输（$\tau_{\mathrm{cap}} = 2.0, \varepsilon = 0.015, \rho = \frac{\tau_{\mathrm{cap}}}{\tau_{\mathrm{cap}} + \varepsilon}$），按行提取 `top_m = 4` 稀疏归一化分配 $\tilde{\alpha}_{ij}$（满足 $\sum_j \tilde{\alpha}_{ij} = 1$），并施加 **保护单例槽位的 Medoid 自支撑下界（`floor = 0.25`）**，确保全部 12 层 **`empty_slots == 0`**、最大槽位负载从 `47.04x` 降至 `14.82x`、全程 **`0% param_ref`**。

#### 4.4 动态分组 Medoid 符号一致读门控与 `3072×3072` 信赖域联合 Cholesky 闭式解（$\operatorname{Build}(P)$）
对**任意**稀疏运输矩阵 $P = (P_1, \dots, P_{12})$（**仅依赖 $P$ 本身，不包含任务偏好变量 $\lambda$**），统一执行确定性闭式参数重建：
1. **动态分组加权球面 Medoid 与符号一致读门控**：不再固定使用最初小字典的旧 Medoid 作为读向量参考，而是对每个学生槽位 $j$ 从其**当前**接收的教师功能集合中精确求解加权球面 Medoid：
   $$i_j^* = \arg\min_{i : P_{ij} > 0} \sum_{k : P_{kj} > 0} P_{kj}\, d_{\mathbb{S}}(z_i^L, z_k^L), \qquad d_{\mathbb{S}}(z_i^L, z_k^L) = 1 - \langle z_i^L, z_k^L \rangle$$
   随后以 $\omega_{ij} = P_{ij} \max(0, \cos(r_i, r_{i_j^*}^L))^4 + 10^{-6}\mathbb{I}[i = i_j^*]$ 聚合读方向与偏置 $(r_j, b_j)$ 并保持加权平均读范数，保证一旦 EC 把原语重新分配给新功能，其读门控参考立即同步切换。在 `128 × 197 = 25,216` 个跨任务校准 Token 上固定门控激活矩阵 $G_S \in \mathbb{R}^{25216 \times 3072}$。
2. **为什么写矩阵必须采用 `3072×3072` 信赖域联合 Cholesky 闭式解？**
   - **消除跨槽位共激活串扰（Co-activation Crosstalk）**：学生整层输出是全部 $3,072$ 个槽位的求和 $\hat{Y}_\ell = G_S W + \mathbf{1} c_\ell^\top$。球面上相邻的学生槽位在同一批图像 Token 上高频共激活（Gram 矩阵 $G_S^\top D G_S$ 存在显著非对角项 $\mathbb{E}[g_j g_{j'}] \neq 0$）。若仅按对角近似独立合成每个槽位的写向量 $W_{\mathrm{loc}}$，多个共激活槽位会把同一份教师信号重复累加写出，经 12 层级联后导致严重幅值爆炸（0 步验证准确率仅 **`~41.04%`**）。引入联合 Cholesky 消除跨槽位串扰后，**0 步未经任何梯度更新即跃升至 `83.35%`**（20 步达 `86.18%`）。
   - **信赖域锚定防止稀疏槽位过拟合**：固定 $G_S$ 后，联合拟合教师目标 $Y_\ell^*$ 与锚定局部 OT 写先验 $W_{\mathrm{loc}}$ 构成严格凸二次规划（$\eta = 0.15, \lambda_{\mathrm{ridge}} = 10^{-3}$，校准权重 $D$ 均匀取 `1/8`）：
     $$\min_{W} \left\| D^{1/2}(G_S W - Y_\ell^*) \right\|_F^2 + \eta \left\| \operatorname{diag}(G_S^\top D G_S)^{1/2}(W - W_{\mathrm{loc}}) \right\|_F^2 + \lambda_{\mathrm{ridge}} \|W\|_F^2$$
     正规方程左端为严格对称正定的 $3072 \times 3072$ 矩阵，一次 FP64 Cholesky 分解即可在百毫秒级同时精确解出全部 $768$ 列，彻底消除随机初始化噪声。

#### 4.5 容量重分配进化搜索（Capacity-Reallocation EC）与单层精确 `96D -> 8D` Ridge 代理
- **搜索空间与约束**：每个 EC 个体**严格只包含 12 层稀疏运输矩阵** $P_\ell \in \mathbb{R}_+^{N_\ell \times 3072}$（$P_{\ell,ij} = m_{\ell,i}\,\tilde{\alpha}_{\ell,ij}$，其中 $m_{\ell,i} > 0$ 为固定教师原语功能质量），满足：
  $$\sum_{j=1}^{K} P_{\ell,ij} = m_{\ell,i},\qquad P_{\ell,ij} \ge 0,\qquad \sum_i P_{\ell,ij} > 0,\qquad \|P_{\ell,i:}\|_0 \le 4$$
  不强制不同学生槽位接收相同质量，允许 EC 自由搜索功能间的容量分配；**不包含跨层交叉，不包含任务偏好变量 $\lambda$**。
- **核心两步容量重分配变异算子（每次仅修改 1 个 Block）**：
  1. **回收学生原语 $v$**：将原属于 $v$ 的每个教师原语 $i$ 按 $\varepsilon$-探索球面概率重新分配到 $k_i \neq v$：
     $$p(j \mid i) = (1 - \varepsilon)\frac{\exp(-C_{ij}/\tau)}{\sum_{k \in \mathcal{J}_i} \exp(-C_{ik}/\tau)} + \frac{\varepsilon}{|\mathcal{J}_i|}, \qquad C_{ij} = 1 - \langle z_i^L, z_j^S \rangle$$
     （默认 $\varepsilon = 0.20,\ \tau = 0.02$），执行 $P'_{i,k_i} = P_{i,k_i} + P_{iv},\ P'_{iv} = 0$，使 $v$ 空闲。
  2. **重利用 $v$ 拆分重负载原语 $u \neq v$**：按承载总质量比例选出拥有至少 2 个教师原语的 $u$，在其接收集合中采出非空真子集 $I$，完整转移给 $v$（$P''_{iu} = 0,\ P''_{iv} = P'_{iu},\ i \in I$），并立即更新 $u, v$ 及受影响槽位的动态球面 Medoid $z_S$。
- **单层精确 Cholesky 代理评估（`96D -> 8D`）**：每次仅变异一个 Block $\ell$，在固定教师校准状态下直接用 `Build(P)` 重新求解该层全部 RW 参数与精确 LayerNorm 后相对误差，其余 11 层直接复用父代合法缓存。在线 Ridge 代理（仅输入 **`96D`** 层误差，不含 $\lambda$）负责筛选候选，**不直接进入真实 Pareto 档案**。
- **统一蒸馏与真实八目标选择**：所有候选与代表解统一使用均匀 8 任务损失 $\mathcal{L}_{\mathrm{KD}} = \frac{1}{8}\sum_{e=1}^8 \mathcal{L}_e$ 训练 `400` 步（$\theta_q(P) = \operatorname{KD}_q(\operatorname{Build}(P))$），真实 8 维适应度为 $F(P) = (\mathcal{L}_1^{\mathrm{val}}, \dots, \mathcal{L}_8^{\mathrm{val}})$。沿用 9 方向 MOEA/D 与真实非支配 Pareto 档案，代表解继承自身 `step 400` 权重与 AdamW 状态无缝续训至 `1,000` 步。

## 三、语义化代码目录映射

| 目录 / 文件 | 主线职责 |
| --- | --- |
| `main.py` | 顶层唯一 CLI 入口：提供一键主线 `run-mainline`、全阶段离线契约自检 `selftest` 及四阶段分步子命令 |
| `core/config.py` | 四阶段结构化配置类（`ExpertTrainSpec`, `SharedDictionaryConfig`, `SphericalSpaceConfig`, `TransportEvolutionDistillConfig`）与版本隔离路径解析 |
| `core/architecture.py` | 冻结 CLIP 基座加载、48 张量 MLP-only 梯度隔离、151 张量比特一致性校验、原生 RW 拆装算子与原子化 I/O |
| `core/datasets.py` | 八任务数据集加载、语义翻转增强、分层/非分层确定性划分与索引持久化 |
| `stage1_expert_training/mlp_expert_trainer.py` | Stage 1：基座与零样本分类头导出、统一 RRC 八专家训练、双选模器同步跟踪、`SUN-A..D` 消融套件 |
| `stage2_shared_dictionary/rw_dictionary.py` | Stage 2：逐层与跨 12 层渐进式共享原生 RW 原语大字典数据结构与临时挂载上下文 |
| `stage2_shared_dictionary/progressive_merging.py` | Stage 2：八专家特征缓存构建、1-to-1 主配对零步直复用归并引擎与二分保真回退 |
| `stage3_spherical_space/functional_set_encoder.py` | Stage 3：`DirectFunctionEncoder`（$\Delta=0 \Rightarrow z=0$）注意力集合编码器与双向关系功能距离 |
| `stage3_spherical_space/spherical_space_builder.py` | Stage 3：低显存 12 层隐藏状态采集、活跃原语筛查、40 Epoch 球面空间训练与 $\mathbb{S}^{63}$ 坐标导出 |
| `stage4_transport_evolution_distill/student_dict_and_transport.py` | Stage 4 前半段：FastPAM `3,072` 初始小字典、冻结投影、容量均衡 Sinkhorn OT、固定质量校验、**动态分组球面 Medoid $i_j^*$** 与 **`3072×3072` 信赖域联合 Cholesky 闭式解** |
| `stage4_transport_evolution_distill/evolution_and_distillation.py` | Stage 4 后半段：24 初始 OT 种子、**两步容量重分配变异算子**（$\varepsilon$-探索球面概率）、单层精确 Cholesky `96D -> 8D` 在线 Ridge 代理、MOEA/D 400 步统一蒸馏与 `1,000` 步续训 |
| `stage4_transport_evolution_distill/evaluation_and_pareto_analysis.py` | Stage 4 终评与分析：官方 `90,133` 张 `test_ds` 单次评测、4 面板 Pareto 图绘制与中间步秩一致性审计 |

## 四、基线实测摘要（`results/`，升级前 `v2` 对照基准）

> 以下结果来自本次“容量重分配变异 + 动态分组 Medoid”升级前的 `Sphere-OT-v2` 基线 run；新版容量重分配 EC 算子已通过结构与数学契约实现，**尚未在 RTX 4090 上重新实测**。

基于基线 8 专家（均值 `92.05%`）与 `0% param_ref` 纯球面流程的终评结果（完整 8 任务单模型对比表与图见 [`README.md`](./README.md#4-实测结果官方未触碰-90133-张-test_ds学生准确率) 及 [`results/`](./results/)）：

- **0 步纯球面初始化**：学生官方测试集平均准确率从 `v1` 的 **`41.04%` (`kl=1.904`)** 提升至 **`80.68%` (`kl=0.444`)**（`+39.64 pt`），已优于 `weight_avg_3072` (`70.46%`)。
- **综合第 1 名单一模型**：`S14_CarsDTD_3072_v2_step1000.pt`（`217 MB`，标准原生 ViT-B/16），8 任务平均 **`90.38%`**（`kl=0.092`，保留 8 教师均值的 **`98.18%`**），优于 `Plain-KD_3072` (`89.80%`)、`Hybrid-OT-KD_3072` (`89.93%`) 与 `v1 Sphere-OT` (`88.30%`)。
- **在线 Ridge 代理（`104D -> 8D`）**：`n=32` 留一法 `MAE=0.001444`，`meanL Spearman ρ = 0.9131`（分任务均值 `0.9136`）。
- **局限性与权衡**：EC 在 `step 400` 改善了 `5/9` 个 MOEA/D 方向并产出 `MNIST` 最优单模型（`G1_C330 = 99.53%`），但 8 任务标量均值最优仍来自偏好 OT 种子 `S14_CarsDTD`（`90.38%`）；且全部 `v2` 模型在 `SUN397` 上（`71.43%–71.90%`）略低于 `Hybrid-OT`（`72.90%`）。
