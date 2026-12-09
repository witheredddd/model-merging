# MHRON 4.0（MHRON-CLT）详细实验计划书与数学规格书（定稿修订版）

> [!IMPORTANT]
> **版本锁定与全面修订总览**：本修订版严格对齐**「三任务原型（`DTD + Stanford Cars + MNIST`，`T = 3`）+ 先不做 EC 搜索（`Stage 3-Lite` 确定性双曲融合）」**的阶段边界，并完整纳入三层物理容量边界验算、`4` 处既定设计对齐与 **`5` 项代码级数学/显存硬 Bug 修补**：
> 1. **三层容量边界拆解与 `64D` 子空间瓶颈解除**：区分`16D`双曲寻址、逆解码子空间秩与静态 MLP 物理极限；取消固定 `r_sub = 64` 限制，由 `Phase 0` 实测堆叠 SVD 的 `>= 99%` 奇异能量动态确定每层 `r_{sub,ℓ} = r_{99%,ℓ}`（8 任务下可达 `384~512` 甚至全秩 `768`）。
> 2. **三任务无 EC 对齐与层内 Matryoshka 分级**：锁定 `DTD + Cars + MNIST`（覆盖 `3/3` 全共享、`2/3` 纹理共享、`1/3` 专属、`T2` 纹理增强/抑制正负冲突）；每层 `U_ℓ = 48` 球拆成层内两级 `StopGrad` 残差梯队（`32 + 16`，总 `U = 384`）；取消 Stage 3 CMA-ES/NSGA-II 搜索，先验无 EC 确定性融合。
> 3. **Bug 1 修补（消除 `57.9 GiB` `D_RW` 显存爆炸与高秩无缝兼得）**：在稀疏归属边 `e = (t, ℓ, i, u)` 上输出 `16` 维球局部坐标 `ζ_e`，经各球映射矩阵 `B_{u,ℓ} ∈ R^{r_{sub,ℓ} × 16}` 跨球累加至神经元系数，再每层**一次**矩阵乘法写出全 `r_{99%,ℓ}` 秩静态增量——峰值显存由 `57.9 GiB` 压至 `< 80 MiB` 且零秩瓶颈。
> 4. **Bug 2 修补（解除单球内梯度死区）**：归属核分母从 `∑\tilde{a} + ε` 改为截断单位分解 `max(1.0, ∑\tilde{a})`（训练用平滑 `1 + Softplus_β(∑\tilde{a} - 1)`），保障单球内径向梯度严格非零。
> 5. **Bug 3 修补（修正常数 `keep_0 ≡ 1.0` 与无向 `drop`）**：在活跃集 `\mathcal{A}_v = {f_v > 0}` 上改用有向幅度比计算 `drop_{u→v}` 与 `keep_0(v)`，消除非负标量余弦恒为 `1.0` 的假阳性。
> 6. **Bug 4 修补（消除逐层 SVD 旋转/反号错位）**：废除逐层独立 SVD，改在 `B_shared` 全活跃层拼接张量上做**一次全局共享 SVD** 得到统一 `P_in^{global}, P_out^{global} ∈ R^{768 × 64}`；明确跨层球级相似度 `S_func(Φ_u, Φ_v)` 在共享下游空间 `Q_vjp` 上计算。
> 7. **梯度链闭环、物理槽离势代偿与接口对齐（Bug 5 + 既定 3 项补全）**：显式定义 `S_{t,u}` 由球内神经元正负分流聚合生成、`L_{cap-pure}` 能量加权相对纯度、`L_{param}` 恢复输入协方差 `\Sigma_ℓ` 加权、记录物理槽双曲离势 `\sigma_H^2(ℓ, i)` 实施高离势退让+同球兄弟代偿、直流偏置 `Δb_ℓ^{out}` 取均值不翻倍、`block.ls_2` 兼容包裹，以及修正 `Gate-G2` 纯 Write 翻转条件。

---

## 第 0 节 · 目标边界、三层容量极限与实测算力环境

### 0.1 实测 AutoDL 服务器硬件与环境资产（只读巡检确认）

| 检查项目 | 实测配置与路径 | 对实验架构的约束与影响 |
| :--- | :--- | :--- |
| **主机与 GPU** | `autodl-container-w7n1hrkpws-b29483e6`<br>`NVIDIA GeForce RTX 4080 SUPER`（**`32,760 MiB` 显存**，`32,230 MiB` 空闲） | `32 GB` 显存支持 `T = 3` 及后续 `T = 8` 因子化指纹流式计算与全缓存评估 |
| **内存与存储** | CPU RAM `503 GiB`（`224 GiB` 可用）；`/` `30 GB` 空闲；`/root/autodl-tmp` **`87 GB` 空闲** | `B_shared` 与 `h_{b4}^0` 缓存（三任务约 `0.5~1 GB`）直放 `/root/autodl-tmp` 高速盘 |
| **Python 与框架** | `/root/miniconda3/bin/python`（Python 3.12）、`torch 2.5.1+cu124`、`cuda True`、`bf16 True`、`open_clip` | 严格沿用 [diag_helpers_v32.py](file:///C:/Users/unski/.gemini/antigravity/brain/7900388a-9373-4488-8d56-032d5b29aa89/scratch/model-merging/mhron_v32/diag_helpers_v32.py) 的 `disable_tf32()` 评估规范与混合精度协议 |
| **实测 CLIP 模型结构** | `ViT-B-16`：`resblocks` 共 **12 层**（`0..11`）、激活函数 **`open_clip.transformer.QuickGELU`**、`global_average_pool = False` | 1. 静态写回校验必须使用 `QuickGELU`（非 `nn.GELU`）并兼容包裹 `block.ls_2(...)`；<br>2. 仅 `[CLS]`（`τ = 0`）进入 `ln_post` 与 `visual.proj` |
| **已有数据与模型目录** | 八域数据集齐备于 `/root/autodl-tmp/merging-fr/datasets`（`dtd, stanford_cars, EuroSAT_splits, gtsrb, MNIST, resisc45, sun397, svhn`）；<br>已缓存 4 个分类头于 `/root/autodl-tmp/hbnn_clip_v2/cache/heads`；<br>参考检查点目录 `/root/autodl-tmp/merging-fr/models/checkpoints/ViT-B-16` | 导入 `src.datasets` 时须沿用 [data_and_heads.py](file:///C:/Users/unski/.gemini/antigravity/brain/7900388a-9373-4488-8d56-032d5b29aa89/scratch/model-merging/mhron_v32/data_and_heads.py#L8-L21) 的 `datasets` 防遮蔽桩；`Cars` 分类头由 `build_classification_head` 补齐缓存 |

### 0.2 三任务原型范围与三层容量边界分析

1. **三任务验证原型（Phase 1 锁定 `T = 3`，通过 `G0–G5` 后直接扩展至 `T = 8`）**
   - 选用 **`DTD` + `Stanford Cars` + `MNIST`**：双任务只能检验“全共享 vs 专属”，只有 `T = 3` 能同时检验 **`3/3` 全共享**、**`2/3` 部分共享**（`DTD + Cars` 共享纹理与局部几何而 `MNIST` 不参与）、**`1/3` 任务专属（`T4`）**，以及 **`DTD` 放大背景纹理 vs `MNIST` 抑制背景纹理的真实 `T2` 正负冲突**。
   - 活跃层范围锁定 **`resblocks[4..11]`**（1-indexed `B5–B12`，共 `L = 8` 层、`P = 24,576` 个原生 RW 神经元，与 [vit_wrapper.py](file:///C:/Users/unski/.gemini/antigravity/brain/7900388a-9373-4488-8d56-032d5b29aa89/scratch/model-merging/mhron_v32/vit_wrapper.py#L17) 的 `extract_b4()` / `forward_from_b5()` 原生一致，并保留 `resblocks[5..11]` 开关）。因 `global_average_pool = False`，`resblocks[11]`（`B12`）仅有 `τ = 0` (`[CLS]`) 对输出雅可比非零（`J_{11}(x, τ ≥ 1) ≡ 0`），因此全流程在 `forward_from_b5` 中**全程跑完整 `197` 个 Token 过 Self-Attention**，仅在截取各层 `ln_2` 输出后按**每图跨层严格固定的 `16` 个 Token 下标** `(\tau_0=0, \tau_1, \dots, \tau_{15})` 切片；在 `resblocks[11]`（`B12`）严格只切片并重建 `[:, 0:1]`（`[CLS]`）。

2. **三层容量边界的严格区分（不打笼统保票）**

| 容量层级 | 核心边界与定论 | 工程应对与验证措施 |
| :--- | :--- | :--- |
| **第一层：`16D` Lorentz 寻址空间** | 球面体积按 `\sinh^{15}(r)` 指数增长，排布几百个局部球与无孔锥毫无拥挤；`T2` 正负冲突剥离至高维状态 `S_{t,u}`，不强迫树状流形等距嵌入冲突环 | 维度不提前拍死，保留 `d ∈ {8, 16, 32}` 与同维欧氏 `\mathbb{R}^d` 的度量失真与融合消融对照 |
| **第二层：`StaticRWDecoder` 读写子空间秩** | 固定 `r_sub = 64`（残差流 `8.3%`）虽能应付单任务，但在多任务（尤其扩展至 `T = 8` 时 `T4` 联合子空间横跨 `300~512` 维）会**严重卡脖子并人为制造子空间踩踏** | **取消 `64D` 硬限制**：基于 `Phase 0` 堆叠 SVD 实测覆盖 `>= 99%` 奇异能量的联合秩 `r_{99%,ℓ}` 初始化正交基底 `V_ℓ^{in}, V_ℓ^{out}`（甚至允许全秩 `768`），配合球内低秩因子化避免 OOM |
| **第三层：单一静态 CLIP MLP 物理极限** | **静态单模型 `W_0 + ΔW_{merge}` 每层仅有 `3072` 个固定神经元，非测试期动态路由 MoE**：<br>① `T1` 跨编号过曝 vs `T4` 稀释：**可确定消解**；<br>② 同物理工位高离势 `\sigma_H^2` 撞车：**有条件消解**（依赖层内尚有未改满的冗余兄弟工位代偿）；<br>③ 同一输入 `h_ℓ^0` 上的严格 `T2` 正反互斥：**理论上不可能同时 100% 满足**（单值函数上限） | 1. `Phase 0` 单任务微调保留轻量 Weight Decay / 稀疏正则，留出兄弟代偿冗余；<br>2. `Stage 3-Lite` 对 `T2` 冲突实施局部隔离+置信能量折中，防止冲突外溢污染相容区域 |

### 0.3 `MHRON 3.2` 资产复用与无 EC 阶段流水线

- **复用资产**：[lorentz_ops_v3.py](file:///C:/Users/unski/.gemini/antigravity/brain/7900388a-9373-4488-8d56-032d5b29aa89/scratch/model-merging/mhron_v32/lorentz_ops_v3.py)（全套 `lorentz_*` 无抵消算子）、[vit_wrapper.py](file:///C:/Users/unski/.gemini/antigravity/brain/7900388a-9373-4488-8d56-032d5b29aa89/scratch/model-merging/mhron_v32/vit_wrapper.py)（`extract_b4` 缓存与 FP32 分支增量前向）、[diag_helpers_v32.py](file:///C:/Users/unski/.gemini/antigravity/brain/7900388a-9373-4488-8d56-032d5b29aa89/scratch/model-merging/mhron_v32/diag_helpers_v32.py)（`disable_tf32`, `compute_dag_and_hasse`, `evaluate_multi_deltas_shared`）。

```mermaid
flowchart LR
    P0["Phase 0: 纯 MLP 微调 + 容量探底诊断"] --> S1["Stage 1: 共享投影器单任务预热 (L1-L4)"]
    S1 --> S2["Stage 2: 三任务双流联训 + 锥成长 + 物理槽共写"]
    S2 --> Ledger["固化四张账本 (含 slot_dispersion)"]
    Ledger --> S3["Stage 3-Lite: 无 EC 确定性双曲融合 -> W0 + dW_merge"]
```

---

## 第 1 节 · `Phase 0` 纯净 MLP 专家微调、容量探底与双流数据协议

### 1.1 纯净微调边界、偏置齐次化与精确 RW 函数

冻结 `conv1 .. resblocks[3]`、全部 `attn`、`ln_1`、`ln_2`、`ls_1`、`ls_2`、`ln_post`、`visual.proj` 及零样本分类头 `W_cls^(1:T)`，**仅微调 `resblocks[4..11]` 的 MLP 参数**（加轻量 `Weight Decay` 留出物理槽冗余），保证 `h_{b4}^t(x) ≡ h_{b4}^0(x)`。

输入截取在 `ln_2` 之后、`mlp` 之前（`h_ℓ(x, τ) ∈ R^{768}`），统一记神经元索引 `(ℓ, i)`、Token 索引 `τ ∈ {0..196}`：
1. **齐次增广 Read 与 0 号直流输出通道**：

$$\tilde{h}_\ell(x, \tau) = \begin{bmatrix} h_\ell(x, \tau) \\ 1 \end{bmatrix} \in \mathbb{R}^{769}, \qquad \tilde{r}_{\ell i}^0 = \begin{bmatrix} r_{\ell i}^0 \\ b_{\ell i}^0 \end{bmatrix} \in \mathbb{R}^{769}, \qquad \Delta \tilde{r}_{t,\ell i} = \begin{bmatrix} \Delta r_{t,\ell i} \\ \Delta b_{t,\ell i}^{\mathrm{in}} \end{bmatrix} \in \mathbb{R}^{769}$$

输出偏置增量 `\Delta b_{t,\ell}^{\mathrm{out}} \in \mathbb{R}^{768}` 单独作为 `0` 号直流通道，不参与神经元聚类。

2. **含 `LayerScale` 保护的三项局部 RW 差分函数（`σ = QuickGELU`）**：
令 `a_{\ell i}^0(h) = \sigma(\tilde{r}_{\ell i}^{0\top}\tilde{h})`，`a_{t,\ell i}^t(h) = \sigma((\tilde{r}_{\ell i}^0 + \Delta\tilde{r}_{t,\ell i})^\top \tilde{h})`，`\Delta a_{t,\ell i} = a_{t,\ell i}^t - a_{\ell i}^0`：

$$F_{t,\ell i}(h) = \operatorname{ls}_{2,\ell}\!\Big(\Delta a_{t,\ell i}(h)\, w_{\ell i}^0 + a_{\ell i}^0(h)\, \Delta w_{t,\ell i} + \Delta a_{t,\ell i}(h)\, \Delta w_{t,\ell i}\Big) = \operatorname{ls}_{2,\ell}\!\Big(\Delta a_{t,\ell i}(h)\, w_{\ell i}^0 + a_{t,\ell i}^t(h)\, \Delta w_{t,\ell i}\Big)$$

$$F_{t,\ell}(h) = \operatorname{ls}_{2,\ell}\!\big(\Delta b_{t,\ell}^{\mathrm{out}}\big) + \sum_{i=0}^{3071} F_{t,\ell i}(h)$$

*(说明：在 OpenAI CLIP ViT-B/16 下 `ls_{2,\ell}` 为恒等映射，写进公式保证对带 `LayerScale` 权重的严格通用性。)*

3. **底部 `1%` 休眠神经元剥离与定长物理轴掩码（接口锁定）**：按 `\mathcal{E}_{t,\ell i} = \mathbb{E}_h[\|F_{t,\ell i}(h)\|_2^2]` 排序，尾部累计能量 `< 1%` 划入 `\mathcal{I}_{t,\ell}^{\mathrm{idle}}` 进静态残差槽 `\Delta W_{t,\ell}^{\mathrm{res}}`；占 `99%` 能量的活跃集合 `\mathcal{I}_{t,\ell}^{\mathrm{act}}` 进入双曲能力网络。为避免不同任务活跃数不等导致 `torch.stack` 报错及休眠噪声污染离势统计，**所有逐神经元稠密张量第 2 维统一固定为完整物理总数 `P = 24,576`**，配套布尔掩码 `act_mask: [T, 24576]`；所有归属核与离势计算统一使用一阶齐次 RMS 幅度：

$$\eta_{t,\ell i} = \mathrm{act\_mask}_{t,\ell i} \cdot \sqrt{\mathcal{E}_{t,\ell i}}$$

休眠神经元强制 `\eta_{t,\ell i} \equiv 0`，严格不参与质心与离势统计。

### 1.2 `Phase 0` 动手前“容量探底”强制诊断（半小时先行）

拿到纯净专家 `\Delta \Theta_{1:T}` 后，进入能力训练前必须先测出两项底层物理硬数字：
1. **单任务 `B5–B12 MLP-only` 精度天花板核验**：重点检验 `MNIST`（以及后续扩展 8 任务时的 `SVHN`、`GTSRB`）在冻结 `B1–B4` 与全部 `Attention` 下的验证准确率上限。若因浅层领域偏移导致准确率显著低于全参数微调基线（如差距 `> 3.0 pp`），则预先触发扩展规则（放开至 `B1–B12 MLP` 或先用各向同性合并固定住 `Attention` 作为新基座）。
2. **每层堆叠奇异谱联合秩 `r_{99%,ℓ}` 与神经元碰撞重叠率**：对所有任务的 `\{\Delta \tilde{R}_{t,\ell}\}_{t=1}^T` 与 `\{\Delta W_{t,\ell}^{\mathrm{out}}\}_{t=1}^T` 做跨任务列/行堆叠 SVD，精确测出覆盖 **`>= 99%` 累积奇异能量的每层联合秩 `r_{99%,ℓ}`**（用于动态锁死第 4.3 节 `StaticRWDecoder` 基底维数 `r_{sub,ℓ}`），并统计 3072 个工位中被 `>= 2` 个任务同时高能量修改的比例，确认同球兄弟代偿余量充足。

### 1.3 严格双流数据协议（漏洞 1 核心修补）

| 数据池名称 | 构成与缓存（仅采训练集 `*_Val.train_dataset`，不碰 Val/Test） | 使用的状态流 | 唯一允许的用途边界 |
| :--- | :--- | :--- | :--- |
| **公共均衡探针池** `\mathcal{B}_{\mathrm{shared}}` | `DTD : Cars : MNIST` 严格 **`1:1:1`** 混杂（每任务 `1024` 张，共 `3072` 张），预存 `ln_2` 后 `H_ℓ^0` 与伴随 `G_ℓ^0`（约 `250 MB`） | **Base Teacher-Forced 静态流** `h_ℓ^0(x, τ)` | 1. 拟合全局无监督共享 PCA 基底并**离线一次性全池预计算 `(A_fp, B_fp)`**（零任务分布偏置）；<br>2. 在线 `24` 图小批上同步计入 `\mathcal{L}_{\mathrm{layer-recon}}^{\mathrm{shared}} + \mathcal{L}_{\mathrm{cap-pure}}^{\mathrm{shared}}` 与跨任务 `L_0`/非正交判定，严禁通过压低 `H_ℓ^0` 激活骗取低 `L_0` |
| **任务聚焦池** `\mathcal{B}_{\mathrm{focus}}^{(t)}` | **70% 本任务图片 + 30% 其余两域混杂**；仅缓存冻结的 `h_{b4}^0`，在线跑 `forward_from_b5` | **Online 专家轨迹流** `h_ℓ^t(x, τ)`（挂载 `W_0 + ΔW_t` 实时前向） | 1. 单任务全量残差重建与 `D_{RW}` 写回训练；<br>2. 每 `20–50` 步执行一次**真实上游消融干预 `h_ℓ^{t, abl(u)}` 与基座对比 `h_ℓ^0`**，确保 `L2` 跌落率严格非零 |

---

## 第 2 节 · 全局共享 SVD、秩-2 因子化指纹与偏偶双曲投影器（整合漏洞 3 与 Bug 4 修补）

### 2.1 全局跨层共享 PCA 基底与批量 VJP 效应（Bug 4 修补）

> [!CAUTION]
> **必须使用全局跨层共享 SVD！**
> 逐层独立 SVD 会导致不同层的奇异向量排序旋转不同、列符号任意反转，使同一持续能力在 `B5` 和 `B6` 的输入指纹彻底错位，无法落入同一个双曲球。

因 ViT `resblocks[4..11]` 共享同一条 `768` 维残差流，在 `\mathcal{B}_{\mathrm{shared}}` 上**拼接全部 8 个活跃层的采样 Token** 仅做一次全局无监督 SVD：
- 全局输入正交基底 `P_{\mathrm{in}}^{\mathrm{global}} \in \mathbb{R}^{768 \times 64}`；
- 全局输出正交基底 `P_{\mathrm{out}}^{\mathrm{global}} \in \mathbb{R}^{768 \times 64}`；
- 全局下游正交探测基底 `Q_{\mathrm{vjp}} \in \mathbb{R}^{512 \times 32}`（在冻结 `v(x) = f_{W_0}(x) \in \mathbb{R}^{512}` 上求前 `32` 奇异方向）。

每个 batch 仅对第 `ℓ` 层输出调用一次 `torch.func.vjp` 算出与神经元 `i` 无关的伴随矩阵 `G_ℓ(x, τ) = J_ℓ(x, τ)^⊤ Q_{\mathrm{vjp}} \in \mathbb{R}^{768 \times 32}`（在 `resblocks[11]` 仅 `τ = 0` 有值）。

### 2.2 全池离线预计算与秩-2 因子化指纹算术（零小批量方差、零 TB 展开）

因 `(W_0, \Delta\Theta_{1:3}, H_\ell^0, G_\ell^0)` 与全局 SVD 基底全程冻结，`(A_{t,\ell i}, B_{t,\ell i})` **不含任何可训练参数**。Stage 1 启动前，流式扫一遍完整 `3,072` 张 `\mathcal{B}_{\mathrm{shared}}` 图像，在 FP32 精度（`\epsilon = 10^{-12}`）下**一次性离线算出精准全池指纹**并转存为 BF16 常驻内存/显存（`A_fp: [3, 24576, 131]` 与 `B_fp: [3, 24576, 6144]` 合计仅占 **`882.4 MiB`**），消除小批量零触发抖动与重复 VJP 算力浪费。

在 `\mathcal{B}_{\mathrm{shared}}` 上，令 `\widehat{H}_ℓ = H_ℓ^0 P_{\mathrm{in}}^{\mathrm{global}} \in \mathbb{R}^{N \times 64}`、`\tilde{w}_{\ell i}^0 = (P_{\mathrm{out}}^{\mathrm{global}})^\top w_{\ell i}^0`、`\Delta\tilde{w}_{t,\ell i} = (P_{\mathrm{out}}^{\mathrm{global}})^\top \Delta w_{t,\ell i}`（先吸收 `ls_{2,\ell}`）。不展开 `[3072, N, 768]` 张量，一步闭式算出：

1. **非负逐 Token 局部响应能量（偶权重）**：

$$\omega_{t,\ell i, n}^2 = \|w_{\ell i}^0\|_2^2 (\Delta a_{t,\ell i, n})^2 + \|\Delta w_{t,\ell i}\|_2^2 (a_{t,\ell i, n}^t)^2 + 2\langle w_{\ell i}^0, \Delta w_{t,\ell i}\rangle\, \Delta a_{t,\ell i, n}\, a_{t,\ell i, n}^t$$

2. **偶分量 `A_{t,\ell i} ∈ R^{131}`（尺度与极性双不变）**：
包含输入质心 `\mu_{t,\ell i}^R \in \mathbb{R}^{64}`、对角标准差 `\sigma_{t,\ell i}^R \in \mathbb{R}^{64}` 以及 **尺度与极性双不变的域能量占比 `\rho_{t,\ell i, d} \in [0, 1]`**（严禁使用硬阈值触发计数，确保 `0.5\Delta w` 拆分后完全不变）：

$$\mu_{t,\ell i}^R = \frac{\sum_n \omega_{t,\ell i, n} \hat{h}_{\ell, n}}{\sum_n \omega_{t,\ell i, n} + \epsilon}, \qquad \sigma_{t,\ell i}^R = \sqrt{\frac{\sum_n \omega_{t,\ell i, n} (\hat{h}_{\ell, n} - \mu_{t,\ell i}^R)^{\odot 2}}{\sum_n \omega_{t,\ell i, n} + \epsilon} + \epsilon}, \qquad \rho_{t,\ell i, d} = \frac{\sum_{n \in \mathcal{D}_d} \omega_{t,\ell i, n}}{\sum_{n=1}^{N_{\mathrm{sh}}} \omega_{t,\ell i, n} + 10^{-12}}$$

$$A_{t,\ell i} = \Big[\mu_{t,\ell i}^R;\; \sigma_{t,\ell i}^R;\; \rho_{t,\ell i, 1:3}\Big] \in \mathbb{R}^{131}$$

3. **奇分量 `B_{t,\ell i} ∈ R^{6144}`（计算极性反转 `F → -F` 时严格变为 `-B`）**：
由 `C_{t,ℓ}^{(1)} = \Delta A_{t,ℓ}^\top \widehat{H}_ℓ`、`C_{t,ℓ}^{(2)} = (A_{t,ℓ}^t)^\top \widehat{H}_ℓ` 与 `G_ℓ` 外积投影因子化得到 `M_{t,\ell i}^{\mathrm{local}} \in \mathbb{R}^{64 \times 64}` 和 `M_{t,\ell i}^{\mathrm{down}} \in \mathbb{R}^{64 \times 32}`，归一化拼接：

$$B_{t,\ell i} = \Big[\operatorname{vec}\!\big(\widehat{M}_{t,\ell i}^{\mathrm{local}}\big);\; \operatorname{vec}\!\big(\widehat{M}_{t,\ell i}^{\mathrm{down}}\big)\Big] \in \mathbb{R}^{6144}, \qquad \widehat{M} = \frac{M}{\|M\|_F + \epsilon}$$

### 2.3 偏偶对称双曲投影器 `\Pi_\theta`（漏洞 3 修补）

全部任务与全部活跃层共用**唯一一个**零任务/层/神经元 ID 泄漏的投影器 `\Pi_\theta`，**仅对奇分量 `B` 做对称化**：

$$v_{t,\ell i}^{\mathrm{raw}} = \chi_\theta\!\Big(A_{t,\ell i},\; \psi_\theta(A_{t,\ell i}, B_{t,\ell i}) + \psi_\theta(A_{t,\ell i}, -B_{t,\ell i})\Big) \in \mathbb{R}^{16}$$

$$r_{t,\ell i} = r_{\mathrm{safe}} + \operatorname{Softplus}\!\big(\|v_{t,\ell i}^{\mathrm{raw}}\|_2 + s_\theta(A_{t,\ell i})\big), \qquad z_{t,\ell i} = \operatorname{lorentz\_exp\_o}\!\left(r_{t,\ell i} \cdot \frac{v_{t,\ell i}^{\mathrm{raw}}}{\|v_{t,\ell i}^{\mathrm{raw}}\|_2 + \epsilon}\right) \in \mathbb{H}_1^{16}$$

配套的指纹度量对齐损失使用极性不变的**射影弗罗贝尼乌斯度量**：

$$d_{\mathrm{func}}(\Phi_a, \Phi_b) = \alpha_A \|A_a - A_b\|_2 + \alpha_B \sqrt{2\Big(1 - \big|\langle \widehat{M}_a, \widehat{M}_b \rangle_F\big|\Big)_+}$$

---

## 第 3 节 · `16D` Lorentz 隐空间、防死区因果归属核与无奇点进锥（整合漏洞 2、4 及 Bug 2）

### 3.1 无孔参数、分级候选球与有界半径

- 流形参数：`c = 1.0`, `d = 16`, `K_{\mathrm{cone}} = 0.22`（`2 K_{\mathrm{cone}} = 0.44`），无孔安全半径 **`r_{\mathrm{safe}} = \operatorname{arsinh}(0.44) + 0.08 \approx 0.51`**，根壳层区间 `[0.51, 0.85]`。
- **预置层内 Matryoshka 球池**：每层预置 `U_ℓ = 48` 球（总 `U = 8 × 48 = 384`），固定 `\ell_0(u) = \ell`，按索引划分为层内第 1 梯队 `\mathcal{U}_\ell^{(1)}`（`32` 球，低稀疏罚权，承接共享与核心能力）与第 2 梯队 `\mathcal{U}_\ell^{(2)}`（`16` 球，高稀疏罚权，只拟合梯队 1 留下的细化/专属残差）。
- **有界球半径与主/端口分离**：

$$\rho_{\max}(r_u) = 0.22 + 0.25 \cdot \frac{\sinh(r_{\mathrm{safe}})}{\sinh(r_u)}, \qquad \rho_u = \rho_{\min} + \big(\rho_{\max}(r_u) - \rho_{\min}\big)\sigma(\tilde{\rho}_u), \qquad \rho_{\min} = 0.08$$

球中心 `u \in \mathbb{H}_1^{16}` 为唯一位置身份；围绕 `u` 局部切空间生成限幅对偶读写端口 `(z_u^R, z_u^W)` 专门供 `L3` 建边与 `Stage 3-Lite` 有向交互使用。

### 3.2 因果掩码 + 截断单位分解归属核（漏洞 2 + Bug 2 修补）

> [!CAUTION]
> **Bug 2（单球内梯度恒为零）修正**：若直接用 `\tilde{a} / (∑\tilde{a} + ε)`，单球内部神经元处处恒等于 `1.0`，球中心与半径完全失梯！必须改为超载截断单位分解。

$$\tilde{a}_{t,\ell i}(u) = \mathbb{I}\big[\ell \ge \ell_0(u)\big] \cdot \left[1 - \frac{d_{\mathbb{L}}^2(u, z_{t,\ell i})}{\rho_u^2}\right]_+^2, \qquad a_{t,\ell i}(u) = \frac{\tilde{a}_{t,\ell i}(u)}{\max\!\Big(1.0,\; \sum_{u'} \tilde{a}_{t,\ell i}(u')\Big)}$$

*(训练前向使用平滑超载惩罚分母 `1 + \operatorname{Softplus}_{20}(\sum_{u'} \tilde{a}_{t,\ell i}(u') - 1)`，确保单球内部保有清晰的径向距离梯度，多球交叠过载时总和严格 `\le 1` 不超配。)*

**防吞噬孤儿拉回 `\mathcal{L}_{\mathrm{pull}}` 与每 `100` 步远距孤儿重播种**：
未进任何球的孤儿 `\mathcal{O}_{t,\ell}` 在所有 `\ell_0(u) \le \ell` 的**活跃与休眠候选球**中找最近邻（活跃球中心加 `StopGrad`）；同时每 `100` 步把连续休眠死球仅针对**远离所有活跃球的远距孤儿**（`\min_{u \in \mathcal{U}_{\mathrm{act}},\,\ell_0(u)\le\ell} d_{\mathbb{L}}(z, u) > 1.4\,\rho_u`）做能量加权双曲质心重播种，防止把正在向共享球靠拢的边界神经元重新拆成新球：

$$\mathcal{L}_{\mathrm{pull}} = \sum_{t,\ell} \sum_{i \in \mathcal{O}_{t,\ell}} \min_{u:\,\ell_0(u) \le \ell} \Big[d_{\mathbb{L}}\big(z_{t,\ell i},\, \operatorname{sg}_{\mathrm{act}}(u)\big) - 0.9\,\rho_u\Big]_+^2$$

### 3.3 无奇点 `atan2` + `\tanh` 整球进锥（漏洞 4 修补）

设 `\vec{g}_{uv} = \operatorname{lorentz\_logmap\_to\_o}(u_s, v_s)`，沿 `\hat{e}_u = u_s / \|u_s\|_2` 分解得 `(g_\parallel, g_\perp)`：

$$\Xi(u, v) = \operatorname{atan2}(g_\perp + 10^{-8},\; g_\parallel), \qquad \omega(u) = \arcsin\!\left(\operatorname{clamp}\!\left(\frac{2 K_{\mathrm{cone}}}{\sinh(r_u)},\, 1 - 10^{-6}\right)\right)$$

$$\alpha_{\mathrm{ball}}(u, v) = \arcsin\!\left((1 - 10^{-3})\tanh\!\left(\frac{\sinh(\rho_v)}{\sinh(d_{\mathbb{L}}(u, v)) + 10^{-6}}\right)\right)$$

$$\mathcal{L}_{\mathrm{ball-cone}}(u \to v) = \big[\rho_u + \rho_v + m_r - d_{\mathbb{L}}(u, v)\big]_+ + \big[\Xi(u, v) + \alpha_{\mathrm{ball}}(u, v) + m_\angle - \omega(u)\big]_+$$

$$\mathcal{L}_{\mathrm{cone-excl}}(u, v) = \big[m_{\mathrm{excl}} + \omega(u) - \Xi(u, v)\big]_+, \qquad \mathcal{L}_{\mathrm{root}}(v) = \big[r(v) - r_{\mathrm{root}}\big]_+^2$$

---

## 第 4 节 · 完整梯度闭环、两级残差流与零 OOM 全秩 `D_RW`

### 4.1 闭环状态聚合 `S_{t,u}`、单位化 `JumpReLU` 与低秩防蹭车基底

1. **单位编码 `JumpReLU` 与无收缩 `L_0`**：
强制 `\|w_{\mathrm{enc}, u}\|_2 = 1` 堵死缩放逃逸；稀疏罚仅对激活计数 `L_0` 与 Hard-Concrete 任务结构门 `M_{t,\ell,u} \in [0, 1]` 施加，严禁乘解码器范数以免幅度收缩：

$$f_u(x, \tau) = \operatorname{JumpReLU}_{\theta_u}\!\Big(w_{\mathrm{enc}, u}^\top h_{\ell_0(u)}(x, \tau) + b_u\Big), \qquad \mathcal{L}_{L_0} = \lambda_0^{(1)}\!\sum_{u \in \mathcal{U}^{(1)}}\!\mathbb{I}[f_u > 0] + \lambda_0^{(2)}\!\sum_{u \in \mathcal{U}^{(2)}}\!\mathbb{I}[f_u > 0] + \lambda_m\!\sum_{t,\ell,u}\!M_{t,\ell,u}$$

2. **梯度闭环关键：由球内归属神经元聚合平滑极性、拆分不变的有符号状态 `S_{t,u}`（对齐补遗 3 & 4）**：
   - 为避免主要修改读取门控（`\Delta w \approx \mathbf{0}`）的神经元因 `\operatorname{sign}(\langle \Delta w, \bar{d}\rangle) = 0` 被误丢弃，先利用指纹阶段预计算好的主写出方向向量 `\bar{f}_{t,\ell i}^{\mathrm{out}} = \mathbb{E}_n[\Delta a_{t,\ell i, n}] w_{\ell i}^0 + \mathbb{E}_n[a_{t,\ell i, n}^t]\Delta w_{t,\ell i}`（双极近零时退回正激活半区均值）与球主轴 `\bar{d}_{u,\ell}^{(0)}` 计算可微平滑极性权重：

$$\varsigma_{t,\ell i, u} = \tanh\!\left(5.0 \cdot \frac{\langle \bar{f}_{t,\ell i}^{\mathrm{out}},\, \bar{d}_{u,\ell}^{(0)} \rangle}{\|\bar{f}_{t,\ell i}^{\mathrm{out}}\|_2 \|\bar{d}_{u,\ell}^{(0)}\|_2 + \epsilon}\right) \in (-1, 1)$$

   - 设一阶齐次参数方向编码 `e_{t,\ell i}`（对 `(\Delta\tilde{r}, \Delta w)` 无偏置线性投影），按 `(1 + \varsigma_{t,\ell i, u})/2` 与 `(1 - \varsigma_{t,\ell i, u})/2` 平滑分流至正负通道；先按球内归属能量加权求**归一化方向均值**，再乘以球内总 RMS 能量范数 `\mathrm{flux}_{t,u} = \sum_{\ell \ge \ell_0(u)} \sum_i a_{t,\ell i}(u)\eta_{t,\ell i}` 送入零点齐次网络 `\phi_{\mathrm{state}}`：

$$\bar{e}_{t,u}^+ = \frac{\sum_{\ell, i} a_{t,\ell i}(u)\frac{1 + \varsigma_{t,\ell i, u}}{2} e_{t,\ell i}}{\mathrm{flux}_{t,u} + \epsilon}, \qquad \bar{e}_{t,u}^- = \frac{\sum_{\ell, i} a_{t,\ell i}(u)\frac{1 - \varsigma_{t,\ell i, u}}{2} e_{t,\ell i}}{\mathrm{flux}_{t,u} + \epsilon}$$

$$S_{t,u} = \mathrm{flux}_{t,u} \cdot \phi_{\mathrm{state}}\!\Big(\big[\bar{e}_{t,u}^+;\; \bar{e}_{t,u}^-\big]\Big) \in \mathbb{R}^{64}, \qquad \phi_{\mathrm{state}}(\mathbf{0}) \equiv \mathbf{0}$$

   从而严格保证：休眠/无归属神经元 `\implies S_{t,u} \equiv \mathbf{0}`、纯 Read 神经元极性不丢失、以及将一个神经元拆成两个 `0.5\Delta w` 后 `S_{t,u}` 数学上完全不变！

3. **防蹭车低秩（`r_u = 4`）球共享规范解码与防 `1/U` 坍缩相对纯度损失**：

$$W_{\mathrm{dec}, u}^{(t,\ell)}(h_\ell) = \alpha_{t,u,\ell}\, \bar{d}_{u,\ell}^{(0)} + \overline{V}_{u,\ell}^{\mathrm{out}}\operatorname{diag}(\gamma_{t,u,\ell})\big(\overline{V}_{u,\ell}^{\mathrm{in}\top} h_\ell\big), \qquad (\alpha_{t,u,\ell}, \gamma_{t,u,\ell}) = \Gamma_\ell(S_{t,u})$$

$$\widehat{F}_{t,\ell,u}^{\mathrm{act}}(h_\ell) = \mathbb{I}[\ell \ge \ell_0(u)] \cdot M_{t,\ell,u}\, f_u(x, \tau) \cdot W_{\mathrm{dec}, u}^{(t,\ell)}(h_\ell)$$

令球内真实神经元元组输出 `F_{t,\ell,u}^{\mathrm{tuple}}(h_\ell) = \sum_{i \in \mathcal{I}_{t,\ell}^{\mathrm{act}}} a_{t,\ell i}(u) F_{t,\ell i}(h_\ell)`、槽能量 `\mathcal{E}_{t,\ell,u} = \mathbb{E}_h\|F_{t,\ell,u}^{\mathrm{tuple}}\|_2^2`，补充能量加权相对纯度损失（防止 `a_{i,u}` 均匀退化为 `1/U`）与同球非正交约束 `\mathcal{L}_{\mathrm{co-dir}}`：

$$\mathcal{L}_{\mathrm{cap-pure}} = \sum_{t,\ell}\sum_{u:\,\ell_0(u)\le\ell} \frac{\mathcal{E}_{t,\ell,u}}{\sum_{u'} \mathcal{E}_{t,\ell,u'} + \epsilon} \cdot \frac{\mathbb{E}_h\big\|F_{t,\ell,u}^{\mathrm{tuple}}(h_\ell) - \widehat{F}_{t,\ell,u}^{\mathrm{act}}(h_\ell)\big\|_2^2}{\mathcal{E}_{t,\ell,u} + \epsilon_0}$$

$$\mathcal{L}_{\mathrm{co-dir}} = \sum_u \sum_{t_1 < t_2} \sum_{\ell \ge \ell_0(u)} M_{t_1,\ell,u} M_{t_2,\ell,u} \left[0.6 - \frac{|\langle \gamma_{t_1,u,\ell}, \gamma_{t_2,u,\ell}\rangle|}{\|\gamma_{t_1,u,\ell}\|_2 \|\gamma_{t_2,u,\ell}\|_2 + \epsilon}\right]_+$$

### 4.2 跨层 + 层内两级 `StopGrad` 残差流与有向因果 `L1–L4`（对齐补遗 4 + Bug 3、4）

1. **跨层扣除 + 层内 Matryoshka 双梯队残差**（梯度梯队与双曲半径彻底解耦）：

$$R_{t,\ell}^{\mathrm{layer}} = \big(F_{t,\ell}(h_\ell) - \operatorname{ls}_{2,\ell}(\Delta b_{t,\ell}^{\mathrm{out}}) - F_{t,\ell}^{\mathrm{res}}(h_\ell)\big) - \operatorname{StopGrad}\!\left(\sum_{u:\,\ell_0(u) < \ell}\widehat{F}_{t,\ell,u}^{\mathrm{act}}(h_\ell)\right)$$

$$\widehat{F}_{t,\ell}^{(1)} = \sum_{u \in \mathcal{U}_\ell^{(1)}}\widehat{F}_{t,\ell,u}^{\mathrm{act}}(h_\ell), \qquad R_{t,\ell}^{(1)} = R_{t,\ell}^{\mathrm{layer}} - \operatorname{StopGrad}\!\big(\widehat{F}_{t,\ell}^{(1)}\big), \qquad \widehat{F}_{t,\ell}^{(2)} = \sum_{u \in \mathcal{U}_\ell^{(2)}}\widehat{F}_{t,\ell,u}^{\mathrm{act}}(h_\ell)$$

梯队 1 用 `\|\widehat{F}_{t,\ell}^{(1)} - R_{t,\ell}^{\mathrm{layer}}\|_2^2` 优先拟合共性与主体；梯队 2 用 `\|\widehat{F}_{t,\ell}^{(2)} - R_{t,\ell}^{(1)}\|_2^2` 只补梯队 1 留下的细化与专属残差。

2. **有向因果干预比率（Bug 3 修补）、Patch→`[CLS]` 覆盖率与共享下游功能相似度（Bug 4 修补）**：
在 `\mathcal{B}_{\mathrm{focus}}^{(t)}` 在线专家轨迹 `h_\ell^t` 的目标球活跃样本集 `\mathcal{A}_v = \{(x, \tau) : f_v(h_\ell^t) > 0\}` 上计算**有向幅度比率**：

$$\mathrm{drop}_{u \to v} = \frac{\mathbb{E}_{\mathcal{A}_v}\!\big[\big(f_v(h_\ell^t) - f_v(h_\ell^{t, \mathrm{abl}(u)})\big)_+\big]}{\mathbb{E}_{\mathcal{A}_v}\!\big[f_v(h_\ell^t)\big] + \epsilon}, \qquad \mathrm{keep}_0(v) = \frac{\mathbb{E}_{\mathcal{A}_v}\!\big[\min\!\big(f_v(h_\ell^t),\, f_v(h_\ell^0)\big)\big]}{\mathbb{E}_{\mathcal{A}_v}\!\big[f_v(h_\ell^t)\big] + \epsilon}$$

当目标球 `v` 位于 `[CLS]`（如 `resblocks[11]`, `\tau_v = 0`）而上游球 `u`（`\ell_0(u) \le 10`）作用于空间 Patch 时，条件覆盖率按**整图最大池化**计算 `P_{u|v} = P(\max_\tau f_u(x, \tau) > 0 \mid f_v(x, 0) > 0)`，以捕获空间 Patch 经注意力汇聚至 `[CLS]` 的 `L2` 因果边。球 `u` 与 `v` 的跨层功能身份相似度明确定义为各自元组输出在共享下游空间 `Q_{\mathrm{vjp}}` 上的效应算子余弦绝对值 `S_{\mathrm{func}}(\Phi_u, \Phi_v) = |\langle \widehat{M}_u^{\mathrm{down}}, \widehat{M}_v^{\mathrm{down}} \rangle_F|`，经双 Sigmoid 连续门 `\kappa_{u \to v}^{\mathrm{hier}}, \kappa_{\mathrm{root}}(v), \kappa_{u' \to v}^{\mathrm{dep}}` 分别驱动 `L2` 整球进锥、`L4` 锚定内圈根壳层并锥外排斥，以及 `L3` 锥外隔离但拉近对偶端口 `d_{\mathbb{L}}^2(z_{u'}^W, z_v^R)`。

### 4.3 零 OOM、全 `r_{99%,ℓ}` 秩因子化 `D_RW` 与输入 Gram 加权（Bug 1 + 扩容 + 补遗 2）

> [!IMPORTANT]
> **同步解决 `57.9 GiB` OOM（Bug 1）与 `64D` 子空间瓶颈（第二层容量修补）**：
> 若在每条稀疏边输出 `[N_nnz, 1537, 64]` 会立即 OOM；若把公共层基底写死 `r_sub = 64` 又会在多任务下人为踩踏。采用**「稀疏边 `16D` 球局部投影 → 跨球聚合成全 `r_{99%,ℓ}` 系数 → 每层一次大矩阵乘写回」**的双层因子化结构，既让显存低于 `80 MiB`，又无损撑满 `Phase 0` 实测联合秩 `r_{sub,ℓ} = r_{99%,ℓ}`（可放宽至 `768` 全秩）。

1. **仅在非零归属稀疏边 `e = (t, \ell, i, u)` 上计算（禁止构造 `[T, P_act, U, 4]` 稠密张量）**：
提取紧致 `4D` 切向子相位 `\tilde{\delta}_e = P_{\mathrm{phase}}(\operatorname{Log}_u(z_{t,\ell i})) \in \mathbb{R}^4`，做对状态 `S_{t,u}` **严格零点齐次（无偏置）** 的门控与局部 `r_b = 16` 维解码：

$$m_e = \phi_{\mathrm{cond}}\big(u, \tilde{\delta}_e, p_{\ell i}^0\big) \odot S_{t,u} \in \mathbb{R}^{64}, \qquad \big(\alpha_e^r \in \mathbb{R},\; \zeta_e^r \in \mathbb{R}^{16},\; \alpha_e^w \in \mathbb{R},\; \zeta_e^w \in \mathbb{R}^{16}\big) = W_{\mathrm{edge}}\, m_e\;\;(\text{无 bias})$$

2. **按球投影入全 `r_{sub,ℓ}` 公共基底并按神经元稀疏加和（显存 `< 80 MiB`）**：
对第 `ℓ` 层，利用 `Phase 0` 实测 `>= 99%` 能量 SVD 初始化可微调正交基底 `V_\ell^{\mathrm{in}} \in \mathbb{R}^{769 \times r_{\mathrm{sub},\ell}}` 和 `V_\ell^{\mathrm{out}} \in \mathbb{R}^{768 \times r_{\mathrm{sub},\ell}}`（其中 `r_{\mathrm{sub},\ell} = r_{99\%,\ell}`）；每个活跃球 `u` 配轻量球子空间嵌入 `B_{u,\ell}^r, B_{u,\ell}^w \in \mathbb{R}^{r_{\mathrm{sub},\ell} \times 16}`。在随机缩放 `\lambda_u \sim \mathcal{U}[0, 1.5]` 下，先于低维系数空间按球聚合并列写出：

$$\bar{\alpha}_{t,\ell i}^r(\boldsymbol{\lambda}) = \sum_u \lambda_u a_{t,\ell i}(u) \alpha_e^r, \qquad \bar{\beta}_{t,\ell i}^r(\boldsymbol{\lambda}) = \sum_u \lambda_u a_{t,\ell i}(u)\big(B_{u,\ell}^r \zeta_e^r\big) \in \mathbb{R}^{r_{\mathrm{sub},\ell}}$$

（同理得 `\bar{\alpha}_{t,\ell i}^w, \bar{\beta}_{t,\ell i}^w`），每层仅一次矩阵乘法写出静态权重增量：

$$\widehat{\Delta \tilde{r}}_{t,\ell i}(\boldsymbol{\lambda}) = \bar{\alpha}_{t,\ell i}^r(\boldsymbol{\lambda})\, \tilde{r}_{\ell i}^0 + V_\ell^{\mathrm{in}} \bar{\beta}_{t,\ell i}^r(\boldsymbol{\lambda}), \qquad \widehat{\Delta w}_{t,\ell i}(\boldsymbol{\lambda}) = \bar{\alpha}_{t,\ell i}^w(\boldsymbol{\lambda})\, w_{\ell i}^0 + V_\ell^{\mathrm{out}} \bar{\beta}_{t,\ell i}^w(\boldsymbol{\lambda})$$

*(代数验证：`S_{t,u} = 0 ⇒ m_e = 0 ⇒ Δp ≡ 0`；全部 `U_ℓ` 球联合张成的读写秩覆盖完整 `r_{99%,ℓ}` 维子空间，零人为瓶颈；关于 `\lambda_u` 精确线性！)*

3. **随机缩放 `QuickGELU` 真实写回误差 + 输入协方差 `\Sigma_\ell` 加权参数损失**：

$$\mathcal{L}_{\mathrm{rand-fold}} = \sum_{t,\ell}\mathbb{E}_h\left\| \operatorname{ls}_{2,\ell}\!\Big(M_\ell\big(h; W_\ell^0 + \widehat{\Delta W}_{t,\ell}(\boldsymbol{\lambda})\big) - M_\ell(h; W_\ell^0)\Big) - \sum_u \lambda_u \widehat{F}_{t,\ell,u}^{\mathrm{act}}(h) \right\|_2^2$$

$$\mathcal{L}_{\mathrm{param}} = \sum_{t,\ell}\left(\Big\|\big(\widehat{\Delta \tilde{R}}_{t,\ell}(\mathbf{1}) - \Delta \tilde{R}_{t,\ell}\big)\Sigma_\ell^{1/2}\Big\|_F^2 + \Big\|\widehat{\Delta W}_{t,\ell}^{\mathrm{out}}(\mathbf{1}) - \Delta W_{t,\ell}^{\mathrm{out}}\Big\|_F^2\right), \quad \Sigma_\ell = \frac{1}{N_{\mathrm{sh}}}(\tilde{H}_\ell^0)^\top \tilde{H}_\ell^0 + \lambda_0 I_{769}$$

---

## 第 5 节 · 两阶段联训、四张落盘账本与 `Stage 3-Lite` 无 EC 确定性融合

### 5.1 完整联合损失与物理槽共写训练

- **Stage 1（共享投影器 `\Pi_\theta` 单任务预热，前 `25%` 步数）**：闭关跨任务合并与锥损失，全部任务轮流经过**同一套全局基底和唯一 `\Pi_\theta`** 训稳无损重建：

$$\mathcal{L}_{\mathrm{Stage1}} = \mathcal{L}_{\mathrm{layer-recon}} + \mathcal{L}_{\mathrm{cap-pure}} + \lambda_{\mathrm{fold}}\mathcal{L}_{\mathrm{rand-fold}} + \lambda_p\mathcal{L}_{\mathrm{param}} + \lambda_{\mathrm{metric}}\mathcal{L}_{\mathrm{func-dist}} + \lambda_{\mathrm{pull}}\mathcal{L}_{\mathrm{pull}} + \lambda_0\mathcal{L}_{L_0}$$

- **Stage 2（`T = 3` 双流联训 + 锥成长 + 随机子集物理槽共写，后 `75%` 步数）**：每步同时在 `\mathcal{B}_{\mathrm{focus}}^{(t)}` 与 `\mathcal{B}_{\mathrm{shared}}`（24 图小批）上计算完整重建 `\mathcal{L}_{\mathrm{layer-recon}}^{\mathrm{shared}} + \mathcal{L}_{\mathrm{cap-pure}}^{\mathrm{shared}}`（杜绝压低 `H_\ell^0` 激活骗取低 `L_0`），开启 `\mathcal{L}_{\mathrm{co-dir}}`、双边进锥/独立根损失 `\mathcal{L}_{\mathrm{cone}}`、专家视觉蒸馏 `\mathcal{L}_{\mathrm{vit-distill}}`，并在最后 `30%` 步数开启**随机双任务/三任务子集 `\mathcal{S} \subseteq \{1,2,3\}` 物理槽共写误差 `\mathcal{L}_{\mathrm{compose}}`**：

$$\mathcal{L}_{\mathrm{Stage2}} = \mathcal{L}_{\mathrm{Stage1}} + \lambda_{\mathrm{sh}}\big(\mathcal{L}_{\mathrm{layer-recon}}^{\mathrm{shared}} + \mathcal{L}_{\mathrm{cap-pure}}^{\mathrm{shared}}\big) + \lambda_{\mathrm{co}}\mathcal{L}_{\mathrm{co-dir}} + \lambda_{\mathrm{cone}}\big(\mathcal{L}_{\mathrm{ball-cone}} + \mathcal{L}_{\mathrm{root}} + \mathcal{L}_{\mathrm{cone-excl}} + \mathcal{L}_{\mathrm{dep-port}}\big) + \lambda_{\mathrm{comp}}\mathcal{L}_{\mathrm{compose}} + \lambda_{\mathrm{distill}}\mathcal{L}_{\mathrm{vit-distill}}$$

### 5.2 四张核心数据账本（定长 `P = 24,576` + `act_mask` + Lorentz 质心 `slot_dispersion`）

| 账本名称 | 精确存储字段与张量形状（`T = 3` 原型，`U = 384`，`P = 24,576`） | 物理职责 |
| :--- | :--- | :--- |
| `RegionTable` | `centers`: `[384, 16]`；`radii`: `[384]`；`birth_layer`: `[384]`；`tier`: `[384]` (`1/2`)；`dual_ports`: `[384, 2, 16]`；`parent_id`: `[384]`；`dep_edges`: CSR `[384, 384]` | 能力球中心、有界半径、梯度阶梯、父子锥指针与跨族依赖图 |
| `AssignmentLedger` | 稀疏 CSR 边表（覆盖 `N_nnz` 条 `(t, ℓ, i, u)` 边）：`edge_a`: `[N_nnz]`；`edge_subphase`: `[N_nnz, 4]`；`neuron_z`: `[3, 24576, 16]`；`act_mask`: `[3, 24576]`；**`slot_dispersion`**: `[24576]` (`\sigma_{\mathbb{H}}^2(\ell, i)`)；`res_delta`: `1%` 休眠槽 | 记录神经元—能力归属、球内子相位与物理工位双曲冲突离势（休眠神经元通过 `act_mask` 严格屏蔽） |
| `TaskRegionState` | `M`: `[3, 384]`；`S`: `[3, 384, 64]`；`flux_norm`: `[3, 384]`（`\mathrm{flux}_{t,u}`）；`polarity`: `[3, 384]`；`t_class`: `[384]`（`T1–T4`） | 任务对各能力的调用状态、极性与一阶 RMS 通量（`Stage 3-Lite` 操作核心） |
| `StaticRWDecoder` | 冻结的 `(W_{edge}, B_{u,ℓ}, V_ℓ^{in/out})`（全 `r_{99%,ℓ}` 秩）与各层直流偏置 `\Delta b_{t,\ell}^{\mathrm{out}}` | 无超参搜索直接写出静态融合权重增量 `\Delta W_{\mathrm{merge}}` |

其中物理神经元 `(\ell, i)` 使用活跃掩码一阶 RMS 幅度 `\eta_{t,\ell i} = \mathrm{act\_mask}_{t,\ell i} \cdot \sqrt{\mathcal{E}_{t,\ell i}}`，计算闭式 Lorentz 质心 `\bar{S}_{\ell i} = \sum_{t=1}^T \eta_{t,\ell i} z_{t,\ell i}^{\mathrm{full}}`、`z_0 = \sqrt{1 + \|z_s\|_2^2}`、`\bar{z}_{\ell i} = \bar{S}_{\ell i} / \sqrt{(\bar{S}_{\ell i, 0})^2 - \|\bar{S}_{\ell i, s}\|_2^2 + \epsilon}`，进而定义双曲冲突离势：

$$\sigma_{\mathbb{H}}^2(\ell, i) = \frac{\sum_{t=1}^T \eta_{t,\ell i}\, d_{\mathbb{L}}^2\big(z_{t,\ell i},\, \bar{z}_{\ell i}\big)}{\sum_{t=1}^T \eta_{t,\ell i} + \epsilon}$$

（高离势代表同一物理工位被不同任务用于相距甚远的双曲功能扇区；单任务或休眠工位自然有 `\sigma_{\mathbb{H}}^2 = 0`。）

### 5.3 `Stage 3-Lite`：无 EC 确定性双曲融合闭式算术

不进行任何 CMA-ES / NSGA-II 搜参，完全脱离图片流在四张账本上一步确定性导出：

1. **按 `T1–T4` 确定闭式球级任务调度系数 `w_{t,u}`（保留任务下标 `t`）**：
   - **`T1` 同极性共享（`|\mathcal{T}_u| \ge 2`，同号）**：按通量占比分摊 **`w_{t,u} = \frac{\mathrm{flux}_{t,u}}{\sum_{t' \in \mathcal{T}_u}\mathrm{flux}_{t',u}}`**，保证不同物理编号（如 `#15` 与 `#2048`）在残差流中合起来的增强总增益精确为 **`1.0×`**；
   - **`T4` 任务专属（`|\mathcal{T}_u| = 1`）**：免稀释 **`w_{t,u} = 1.0`** 直通；
   - **`T2` 正负冲突（`|\mathcal{T}_u| \ge 2`，异号）**：按置信通量占比 **`w_{t,u} = \frac{\mathrm{flux}_{t,u}}{\sum_{t' \in \mathcal{T}_u}\mathrm{flux}_{t',u}}`** 在本球内折中（限制单球净写入范数不超单任务上限，绝不污染相容球）；
   - **`T3` 同父异子分叉**：**切勿直接按 `w_{t, u_{\mathrm{base}}}` 压缩子分支**（`T1` 父球合成增益本来就是 `1.0×`！），下游专属子球 `v_t` 的门控缩放因子严格取**父球净合成通量比**：

$$\gamma_{\mathrm{parent}}(t, u_{\mathrm{base}}) = \operatorname{clamp}\!\left(\frac{\sum_{t'} w_{t', u_{\mathrm{base}}}\,\varsigma_{t', u_{\mathrm{base}}}\,\mathrm{flux}_{t', u_{\mathrm{base}}}}{\varsigma_{t, u_{\mathrm{base}}}\,\mathrm{flux}_{t, u_{\mathrm{base}}} + \epsilon},\ 0.25,\ 1.0\right)$$

2. **高离势退让 + 仅作用于线性 Write 分支的同球兄弟代偿**：
   高离势撞车工位退让系数 `g_{\ell i} = \exp(-\beta_{\mathrm{conf}} \sigma_{\mathbb{H}}^2(\ell, i))`（`\le 1`，同步衰减其 Read 与 Write）；低离势干净兄弟工位（`\sigma_{\mathbb{H}}^2 \approx 0`）的代偿放大系数：

$$c_{t,\ell,u} = \operatorname{clamp}\!\left(\frac{\sum_{j \in \mathcal{I}_{t,\ell}^{\mathrm{act}}} a_{t,\ell j}(u)\,\eta_{t,\ell j}}{\sum_{j \in \mathcal{I}_{t,\ell}^{\mathrm{act}}} a_{t,\ell j}(u)\,g_{\ell j}\,\eta_{t,\ell j} + \epsilon},\ 1.0,\ 2.0\right)$$

   **严格分离 Read 与 Write 写回权重**：令 Read 权重保持 `\tilde{a}_{t,\ell i}^{R}(u) = a_{t,\ell i}(u)\cdot g_{\ell i}`（不放大 `\Delta\tilde{r}`，防止扭曲 `QuickGELU` 阈值与二次交叉项爆炸），而代偿放大倍数 `c_{t,\ell,u}` **只乘在线性 Write 分支** `\tilde{a}_{t,\ell i}^{W}(u) = c_{t,\ell,u}\cdot a_{t,\ell i}(u)\cdot g_{\ell i}` 上。

3. **静态写回原生 CLIP MLP（含休眠残差槽均值与直流偏置均值）**：

$$\Delta \tilde{r}_{\ell,i}^{\mathrm{merge}} = \sum_{t=1}^T \sum_{u:\,\ell_0(u)\le\ell} \tilde{a}_{t,\ell i}^{R}(u)\, D_{\mathrm{RW}}^R\big(u, \tilde{\delta}_{t,\ell,i,u}, \gamma_{\mathrm{par}} w_{t,u} S_{t,u}, p_{\ell i}^0\big) + \frac{1}{T}\sum_{t=1}^T \Delta\tilde{r}_{t,\ell i}^{\mathrm{res}}$$

$$\Delta w_{\ell,i}^{\mathrm{merge}} = \sum_{t=1}^T \sum_{u:\,\ell_0(u)\le\ell} \tilde{a}_{t,\ell i}^{W}(u)\, D_{\mathrm{RW}}^W\big(u, \tilde{\delta}_{t,\ell,i,u}, \gamma_{\mathrm{par}} w_{t,u} S_{t,u}, p_{\ell i}^0\big) + \frac{1}{T}\sum_{t=1}^T \Delta w_{t,\ell i}^{\mathrm{res}}, \qquad \Delta b_\ell^{\mathrm{out, merge}} = \frac{1}{T}\sum_{t=1}^T \Delta b_{t,\ell}^{\mathrm{out}}$$

导出唯一静态模型 **`W_{\mathrm{final}} = W_0 + \Delta W_{\mathrm{merge}}`**，推理期零额外算子与零参数开销。

---

## 第 6 节 · 三任务最小原型（`DTD + Cars + MNIST`）张量签名与硬核门禁

### 6.1 模块输入/输出张量精确签名表（`T = 3`, `U = 384`, 全程无稠密 `[T, P, U]` 爆炸）

（约定：`resblocks[4..11]` 共 `8` 层、`P = 24,576`；`\mathcal{B}_{\mathrm{shared}}` 每批采 `3` 域均衡 `B_s = 24` 图；`\mathcal{B}_{\mathrm{focus}}^{(t)}` 采 `B_f = 24` 图；稀疏归属边总数 `N_{\mathrm{nnz}} \approx 1.2 \times 10^5`。）

| 模块名称 | 核心输入张量及精确 Shape | 核心输出张量及精确 Shape | 不可变约束校验 |
| :--- | :--- | :--- | :--- |
| **1. 双流采样与轨迹** | `imgs_sh`: `[24, 3, 224, 224]`<br>`imgs_fc`: `[3, 24, 3, 224, 224]` | `H0_sh[ℓ]`: `[N_ℓ, 768]`（离线缓存）<br>`Ht_fc[ℓ]`: `[3, N_ℓ, 768]`（在线全 `197` Token 注意力切片） | `resblocks[11]` 严格 `N_{11} = 24`（仅 `[CLS]`） |
| **2. 全池离线 RW 指纹** | 离线全池 `3,072` 张 `H0_sh, G0_sh`, `\Delta\tilde{r}_{t,ℓ}`, `\Delta w_{t,ℓ}` | 离线常驻 BF16（`882.4 MiB`）：`A_fp`: `[3, 24576, 131]`, `B_fp`: `[3, 24576, 6144]`, `act_mask`: `[3, 24576]` | **全池离线一步算清**（零小批抖动）；`F → -F` 时 `A_fp` 不变、`B_fp` 反号 |
| **3. 偏偶双曲投影器** | `A_fp`: `[3, 24576, 131]`, `B_fp`: `[3, 24576, 6144]` | `z_pts`: `[3, 24576, 16]`（`\mathbb{H}_1^{16}` 空间坐标） | `ψ(A, B) + ψ(A, -B)` 仅翻 `B`；`r(z_pts) ≥ 0.51` |
| **4. 因果稀疏归属与锥** | `z_pts`: `[3, 24576, 16]`, `act_mask`: `[3, 24576]`, `u_centers`: `[384, 16]`, `raw_rho`: `[384]` | 稀疏 CSR 边 `(t,ℓ,i,u)` `[N_nnz, 4]`, `edge_a`: `[N_nnz]`, `edge_subphase`: `[N_nnz, 4]`, `slot_disp`: `[24576]` | 硬乘 `\mathbb{I}[ℓ ≥ ℓ_0(u)]`；截断分母 `max(1, ∑a)`；`ρ_u ≥ 0.08`；无 `[T,P,U,4]` 稠密张量 |
| **5. 低秩两级 CLT 层** | `Ht_fc[ℓ]`/`H0_sh[ℓ]`, 聚合 `S`: `[3, 384, 64]`, `M_gate`: `[3, 8, 384]` | `f_u`: `[N_ℓ, 384]`（`JumpReLU` 稀疏门）<br>`F_act_t1, F_act_t2`: `[3, N_ℓ, 768]` | `\|w_{enc,u}\|_2 = 1`；层内梯队 `32 + 16` 带 `StopGrad`；每球秩 `r_u = 4` |
| **6. 全秩零 OOM `D_RW`** | 稀疏边 `(m_e, edge_subphase, S, p0:[24576, 1537])`, `V_ℓ^{in/out}` (`r_{99%,ℓ}`) | `\widehat{Δ\tilde{r}}_t`: `[8, 3072, 769]`<br>`\widehat{ΔW}_t^{out}`: `[8, 768, 3072]` | 仅输出 `[N_nnz, 16]` 局部坐标，峰值显存 `< 80 MiB`；`S=0 ⇒ Δp ≡ 0` |

### 6.2 硬核验收门禁清单（Gates `G0–G5`，任意一关不过禁止扩 8 任务）

| 门禁 | 验收内容与实验检查 | 硬核定量通过阈值 |
| :--- | :--- | :--- |
| **`Gate-G0`**<br>Phase 0 纯净基准与容量探底 | 1. `DTD / Cars / MNIST` 纯 `B5–B12 MLP` 微调专家（`h_{b4}^t ≡ h_{b4}^0`、`J_{11}[τ ≥ 1] ≡ 0`）；<br>2. 实测三任务 `r_{99%,ℓ}` 联合秩及神经元多任务碰撞率 | `max_abs_diff(h_{b4}^t, h_{b4}^0) == 0.0`；纯 MLP 单任务 Val 达标（尤其确认 `MNIST` 无需扩大至 `B1–B12`）；记录每层真实 `r_{99%,ℓ}` 锁定 `V_ℓ` |
| **`Gate-G1`**<br>无损重建与随机缩放写回 | 1. 整层及逐球激活重建 `FVU`；<br>2. `S = 0 ⇒ dW = 0` 零点测试；<br>3. 随机采样 `λ_u ~ U[0, 1.5]` 写入**真实 `QuickGELU` MLP**（含 `ls_2`）跑前向比对；<br>4. 输入 Gram 加权 `\mathcal{L}_{param}` 与单任务 Val 还原 | `FVU <= 0.05`；`zero_point_dW == 0.0`；**随机球缩放写回真实 MLP 相对偏差 `<= 3.0%`**；完整写回单任务 Val 掉点 `< 1.0 pp` |
| **`Gate-G2`**<br>偏偶极性与置换不变测试（Bug 5.1 修正） | 合成单元测试：(1) 对纯 Write 单元（`\Delta\tilde{r} = \mathbf{0}`）翻转 `\Delta w → -\Delta w`，或对任意单元整体翻转局部输出增量 `F_{t,ℓi} → -F_{t,ℓi}`；(2) 随机置换神经元索引；(3) 单纯 Write 拆为 `0.5\Delta w + 0.5\Delta w` | 投影双曲漂移 `d_L(z^+, z^-) < 1e-5`；置换与拆分漂移 `< 1e-5`；与随机无关能力对距离 `> 0.70` |
| **`Gate-G3`**<br>在线因果非零与无奇点锥审计 | 审计在线轨迹 `h_ℓ^t` 测得的 `drop_{u→v}`、`keep_0(v)` 与全活跃球对半影锥传递性、梯度健康度 | 1. 实测出现显著非零 `L2`（`drop >= 0.15`）与深层独立 `L4`（`keep_0 >= 0.85`）；<br>2. **Shadow Cone 传递性违例率 `== 0.0%`**，全程 `NaN/Inf == 0`，无缩球坍缩（`min ρ_u >= 0.08`） |
| **`Gate-G4`**<br>防蹭车与 2/3 子集 + `T2` 干预 | 1. 关闭 `DTD + Cars` 共有 `2/3` `T1` 共享球（`S_{t,u}=0`）：`DTD` 与 `Cars` **对应特征/任务 Loss 同步显著恶化**而 `MNIST` 基本不受影响；<br>2. 验证 `DTD` 与 `MNIST` 在相反极性球出现真实 `T2` 分化而非伪合并 | 共有球消融双任务同步掉点、非共有任务影响极小；跨任务交叉重建有效还原共用基座而异质球不可互替 |
| **`Gate-G5`**<br>无 EC `Stage 3-Lite` 静态导出融合 | **不使用任何 EC 搜参**，执行确定性双曲融合（`T1` 通量归一 + `T4` `1.0×` 直通 + `\sigma_H^2` Write 端兄弟代偿 + 休眠残差与直流均值）导出 `W_0 + ΔW_{merge}`，对比 3 任务基线 | `export_pred_agreement == 1.0000`；**零调参确定性融合的 3 任务平均精度与最差任务精度显著优于 Task Arithmetic、TIES 与同维 `16D` 欧氏对照组** |

### 6.3 编码推进顺序（AutoDL 单卡 RTX 4080 SUPER `/root/autodl-tmp/mhron_v40`）

1. **脚本 1（`mhron40_data.py` + `phase0_experts_and_audit.py`）**：微调 `DTD / Cars / MNIST` 纯 `resblocks[4..11]` MLP 专家 → 过 `Gate-G0`（单任务精度上限 + 实测 `r_{99%,ℓ}` + 多任务工位碰撞率）→ 离线落盘全局共享 SVD 基底、`\mathcal{B}_{\mathrm{shared}}` 缓存及全池精确指纹 `(A_fp, B_fp)`。
2. **脚本 2（`mhron40_model.py` + `test_gates_g1_g2_unit.py`）**：实现 `PartialParityProjector` + `CausalBallEngine` + `TwoTierCLTLayer` + `FactorizedDRW` 后，合成数据秒级过 `Gate-G2`（`\Delta w \to -\Delta w`、神经元置换、`0.5\Delta w` 拆分均 `< 1e-5`）与 `S=0 ⇒ Δp ≡ 0` 校验。
3. **脚本 3（`train_mhron_clt_3task.py` + `eval_stage3_lite.py`）**：运行 Stage 1 → Stage 2 固化四张账本，依次验收 `Gate-G1, G3, G4, G5`。
