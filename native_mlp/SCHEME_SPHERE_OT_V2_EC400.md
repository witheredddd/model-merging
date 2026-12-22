# Sphere-OT-v2 + 代理辅助 400 步多目标 EC：完整技术方案说明

> **文档说明**：本文档完整记录当前在 RTX 4090 上运行的 **`K = 3,072` 纯球面双字典平衡最优传输（`Sphere-OT-v2`，0% `param_ref` 参数余弦预归并）+ 在线 Ridge 代理辅助 400 步多目标进化搜索（`MOEA/D + GGA + LNS`）** 方案、数学定义、模块清单与复现命令。

---

## 一、总体目标与端到端流水线概览

目标是在**不引入任务路由 ID、不修改非 MLP 参数、不使用参数生成 Decoder** 的前提下，将 8 个独立微调的 CLIP ViT-B/16 MLP-only 专家融合为一个共享宽度的原生 MLP 学生模型（每层 `K = 3,072` 个 RW 原语，与单个原生 CLIP ViT-B/16 参数量完全一致），并通过多目标进化搜索得到覆盖不同任务权衡的真实 Pareto 前沿。

### 固定基座与 8 专家教师
- 基座模型：原始 CLIP ViT-B/16（12 层 Transformer，每层 MLP 隐层宽度 `3,072`，隐藏维度 `768`，仅更新 12 层 MLP，Attention / LayerNorm / 投影头全部冻结）。
- 8 个任务（官方测试集 `test_ds` 合计 `90,133` 张）：`Cars`（E2 配方 `88.47%`）、`MNIST`（`99.72%`）、`DTD`（`79.20%`）、`EuroSAT`（`98.89%`）、`GTSRB`（`99.06%`）、`RESISC45`（`96.92%`）、`SUN397`（`76.64%`）、`SVHN`（`97.53%`），8 教师平均准确率 **`92.05%`**。
- 严格数据三分隔离：
  - `train_ds`：教师激活缓存与学生多任务特征蒸馏训练；
  - `val_ds`（每任务 512 张）：EC 适应度评估、代理模型拟合与 Pareto 代表解选择；
  - `test_ds`（官方完整 `90,133` 张）：全程零接触，仅在最终阶段一次性评测**学生模型**准确率与 KL 散度。

### 端到端流程图

```mermaid
flowchart LR
    A["8 个冻结 MLP-only 专家<br/>(Cars E2 等, 均值 92.05%)"] --> B["Stage 1: 共享原生 RW 大字典<br/>271,725 个有效原语"]
    B --> C["Stage 2: 12 层独立冻结<br/>F5 球面功能编码器 (S^63)"]
    C --> D["Stage 3A: FastPAM 选出<br/>K=3,072 初始小字典 D_S^0"]
    D --> E["Sphere-OT-v2 (0% param_ref)<br/>Repair A + B + C"]
    E --> F["24 偏好种子 → 20 个真实<br/>400 步蒸馏评估"]
    F --> G["在线 Ridge 代理 (104D→8D)<br/>4 代 × 500 候选筛选 = 2,000"]
    G --> H["每代 Top-3 真实 400 步 KD<br/>累计 32 个真实个体 + 真实 Pareto"]
    H --> I["Pareto 代表解继承 step-400<br/>权重与 AdamW 续训至 1,000 步"]
    I --> J["官方 90,133 张 test_ds<br/>一次性评测学生 8 任务准确率"]
```

---

## 二、各阶段核心数学定义与实现细节

### 2.1 Stage 0–1：共享原生 RW 原语大字典

第 $\ell \in \{1,\dots,12\}$ 层 MLP 中，每个原生原语 $i$ 的前向算子定义为：
\[
f_i(H) = \operatorname{QuickGELU}(H r_i + b_i)\, w_i^\top
\]
其中 $r_i \in \mathbb{R}^{768}$ 为读方向，$b_i \in \mathbb{R}$ 为偏置，$w_i \in \mathbb{R}^{768}$ 为写方向。聚合 8 个专家后得到每层大字典（12 层合计 `271,725` 个活跃原语，无任何参数空间预归并）：
\[
\mathcal{D}_\ell^L = \{(r_i, b_i, w_i, z_{\ell,i}^L, m_i)\}_{i=1}^{N_\ell}
\]
其中 $m_i$ 为该原语在对应专家计算中的实际贡献质量（能量权重）。

### 2.2 Stage 2：12 层独立冻结 F5 球面功能空间

对于每层 $\ell$ 与真实激活该原语的图片 $x$（保留全部 197 个 Token），原语的功能定义为其引入的 LayerNorm 后特征变化：
\[
\Delta_i(x) = \operatorname{LN}(B(x) + f_i(H(x))) - \operatorname{LN}(B(x))
\]
使用跨专家共享的注意力集合编码器 $E_\ell$（**无 Decoder、无高斯/vMF 分布、无强制正交**），通过加权关系对齐损失 $\mathcal{L}_{\mathrm{rel}}$ 与跨图片同原语一致性损失训练后冻结，为每个原语输出唯一单位球面坐标：
\[
z_{\ell,i} = E_\ell(\mathcal{D}_{\ell,i}^+) \in \mathbb{S}^{63}, \qquad d_\ell(i,j) = 1 - z_{\ell,i}^\top z_{\ell,j}
\]
- `Stage 2` 完成后全部 12 个 Encoder 冻结，后续 OT/EC 阶段仅用于功能距离度量与变异邻域引导。

### 2.3 Stage 3A：初始学生小字典 $\mathcal{D}_\ell^{S,0}$ 与 `Sphere-OT-v2` 三大纯球面修复

通过带权球面代表点选择（**FastPAM Medoids**）直接从大字典中选出每层 `K = 3,072` 个真实原语构成初始学生小字典 $\mathcal{D}_\ell^{S,0}$：
\[
\min_{\substack{S \subseteq \{1,\dots,N_\ell\} \\ |S|=3072}} \sum_{i=1}^{N_\ell} m_i \min_{j \in S} (1 - z_{\ell,i}^\top z_{\ell,j})
\]
选出的每个槽位天然拥有真实原生参数 $(r_j^0, b_j^0, w_j^0)$，无需参数生成 Decoder。在此基础上，针对 v1 `Sphere-OT` 出现的 0 步初始化低（`41.04%`）、槽位空置与 hubness 严重（`~320` 空槽位、最大负载 `47.04x`）问题，`Sphere-OT-v2` 实施了三项**零 `param_ref`** 的纯球面修复：

1. **Repair A（逐层局部干净参考状态测量 $z_{\ell,j}^{S,0}$）**
   - v1 中将未传输的 1/8 幅度小字典直接级联跑完 12 层，导致中层 `B04..B08` 状态漂移严重，测量坐标与原语大字典坐标的余弦 `p10` 低至 `-0.3738..-0.1003`。
   - **修复方案**：直接在每一层**干净的多专家教师状态** $(H_\ell, B_\ell)$ 上局部测量 `3,072` 个初始槽位的功能变化并送入冻结的 $E_\ell$，彻底消除跨层级联衰减。
   - **实测效果**：12 层 `3,072/3,072`（`100.0%`）完成干净测量，`B05..B08` 的 $\cos(z^{S,0}, z_{\text{med}}^L)$ `p10` 从 **`-0.3738..-0.1003`** 跃升至 **`+0.5879..+0.6462`**。

2. **Repair B（容量均衡对数域 Sinkhorn OT + 稀疏 `top_m=4` 分配 + 单例保底）**
   - 在大字典 $\mathcal{D}_\ell^L$ 与初始小字典 $\mathcal{D}_\ell^{S,0}$ 之间，求解带容量正则的对数域非平衡/均衡 Sinkhorn 最优传输（默认超参数：`tau_cap=2.0`, `eps=0.015`, `iters=80`）：
     \[
     \rho = \frac{\tau_{\mathrm{cap}}}{\tau_{\mathrm{cap}} + \varepsilon}
     \]
   - 从对数分配矩阵 $\log \alpha_{ij} = \log K_{ij} + \log b_j$ 中按行提取 `top_m=4` 并归一化为稀疏紧凑表示 `(alpha_idx, alpha_val)`，满足 $\sum_j \tilde{\alpha}_{ij} = 1$。
   - 配合 **singleton-safe medoid self-support floor**：给每个 medoid 槽位补足自支撑时，绝不驱逐计数 `<= 1` 的其他单例槽位（6 遍校验）。
   - **实测效果**：全部 12 层 **`empty_slots == 0`**（v1 约 `320`），最大槽位负载从 **`47.04x`** 降至 **`14.82x`**，传输熵达 **`0.99133`**。

3. **Repair C（符号一致传输加权读门控 + `3072×3072` Trust-Region Joint Cholesky 联合写矩阵求解）**
   - 对**任意**传输方案 $(P, \lambda)$（无论来自初始 OT 种子还是进化子代），统一执行同一套确定性闭式参数重建，确保公平比较：
     - **读方向与偏置 $(r_j, b_j)$**：与主导源原语进行符号对齐后，按任务偏好 $\lambda$ 加权的传输质量聚合读门控；
     - **写矩阵 $W \in \mathbb{R}^{3072 \times 768}$**：在 `128 × 197 = 25,216` 个跨任务无标签校准 Token 上，考虑槽位门控间的交叉相关性 $\mathbb{E}[g_j g_{j'}]$，联合求解带信任域正则（默认 `eta=0.15`, `ridge_lambda=1e-3`）的 `3072×3072` Cholesky 线性方程组；
     - 共享冻结 `fc2.bias`，全程零任务 ID 路由。
   - **实测效果**：纯球面 `Sphere-OT-v2` 0 步学生验证集平均准确率从 v1 的 **`~41.0%`** 跃升至 **`83.35%`**（`mean_L=0.6028`），20 步即达 **`86.18%`**（`mean_L=0.3332`）。

### 2.4 Stage 3B：在线 Ridge 代理辅助 `400` 步多目标进化搜索（EC）

#### 为什么采用 `400` 步而非 `10` 步？
此前对 11 组历史训练曲线的零成本秩一致性审计（`audit_step400_rank_consistency.py`，输出 `stage3_8task_step400_rank_audit.json`）表明：
- `step 10` 与最终 `step 1,000` 的 Spearman 排序相关仅 `ρ = +0.0909`（基本是初始化噪声）；
- `step 400` 时升至 `ρ = +0.4273`（分任务均值 `+0.5131`）；
- `step 500` 时升至 `ρ = +0.7091`（分任务均值 `+0.6977`）。

因此，将 EC 的真实适应度预算从 `10` 步升级到 **`400` 步真实多任务特征蒸馏**（与后续 `1,000` 步完全共享同一条余弦学习率调度：`warmup=10`, `lr_peak=1.2e-5`, `lr_start=0.25*lr_peak`, `lr_min=lr_peak/6`, `total_steps=1000`, `batch_per_task=8`）。

#### 进化算法配置（`MOEA/D + GGA + LNS`）
- **初始种群**：构造 `24` 个不同任务偏好向量 $\lambda$ 的 `Sphere-OT-v2` 种子，前 `20` 个执行完整 `400` 步真实蒸馏（在 RTX 4090 上每个约 `83–84s`，实测学生 `val_ds` 平均准确率 **`90.84%～92.58%`**，已优于同预算 `Plain-KD-3072` 的 `90.65%` 与 `Hybrid-OT-3072` 的 `91.09%`）。
- **在线 Ridge 代理模型 (`OnlineRidge400Surrogate`)**：
  - 输入特征：`12 层 × 8 任务` post-LN 残差均方误差（`96D`）+ 任务权重向量 $\lambda$（`8D`）= **`104D`**；
  - 输出目标：预测 `8` 个任务的 `400` 步验证集损失（`lam_reg=10.0`）；
  - 每代用全部已完成真实 `400` 步个体在线重拟合，并输出留一法（LOO）`MAE` 与 `Spearman ρ`（实测随代数提升：`n=20` 时 `ρ=0.8947` → `n=26` 时 `ρ=0.9043` → **`n=32` 时 `LOO MAE=0.001444`, `meanL ρ=0.9131`, 分任务 `ρ=0.9136`**）；
  - **公平性约束**：代理模型预测仅用于筛选候选，绝不直接写入真实 Pareto 档案。
- **候选生成与筛选**：共 **`4` 代**，每代生成并用 GPU 代理筛选 **`500` 个可行候选**（累计 `2,000` 个）：
  - `20%` 随机可行分配变异（`random_feasible`）；
  - `40%` 球面近邻引导变异 + GGA 整层分组交叉（`sphere_guided` / `gga_sphere_guided`）；
  - `40%` LNS 局部子集平衡球面重传输（`lns_sphere_ot`）。
- **真实评估与存档**：每代选出 `3` 个不同方向优胜候选，严格按相同 Repair C 规则重建学生参数并跑满 `400` 步真实蒸馏（累计 **`20 + 12 = 32` 个真实 `400` 步个体**）；维护 `9` 方向 MOEA/D 种群（1 个平衡 + 8 个任务偏向）及真实非支配 Pareto 档案；磁盘余量低于阈值时自动清理已被支配个体的 `step 400` 检查点。

### 2.5 Stage 3C：代表解无缝续训与最终官方测试集评测
- 从真实 `400` 步结果中选择最多 **`6` 个 EC 代表解**与对称的 **`4` 个纯 OT 代表解**（重叠代表解通过 `cont_cache` 共享，不重复训练）。
- 每个代表解**直接加载自己保存的 `step 400` 模型权重与 AdamW 优化器状态**，无缝续训剩余 `600` 步至 **`step 1,000`**（RTX 4090 上每个续训约 `210s`）。
- 在全程未触碰的官方完整 **`90,133` 张 `test_ds`** 上一次性评测全部代表**学生模型**的 8 任务 Top-1 准确率与教师→学生 KL 散度。

---

## 三、核心代码模块清单

| 文件路径 | 核心职责 |
| --- | --- |
| `native_mlp/stage3_ot_ec_merge/sphere_ot_v2_400step_ec.py` | **当前运行主程序**：`Sphere-OT-v2`（Repair A/B/C、0% `param_ref`）、在线 Ridge 代理、4 代×500 候选 EC、400 步真实 KD、无缝续训及官方 `test_ds` 评测（支持 `selftest` / `verify-init` / `run-ec` / `eval-test`） |
| `native_mlp/stage3_ot_ec_merge/sphere_dict_3072_pipeline.py` | `K=3,072` 双字典 v1 流水线（FastPAM 代表点选择、大字典球面加载、`verify_native_mlp_writeback_parity` 原生写回校验） |
| `native_mlp/stage3_ot_ec_merge/finalize_k3072_stage6.py` | v1 `K=3,072` 两阶段独立内存安全终评脚本（`phase_a` 写回校验 + `phase_b` 官方 `test_ds` 评估） |
| `native_mlp/stage3_ot_ec_merge/audit_step400_rank_consistency.py` | 零成本历史曲线 `step 10/100/200/400/500 vs 1,000` 秩一致性审计（纯 Python 标准库） |
| `native_mlp/stage3_ot_ec_merge/eight_task_experiment.py` | 8 任务多任务 KD 训练器（`ConcatMultiTaskKDTrainer`）、9 方向 MOEA/D 工具函数、Tchebycheff 标量化 |
| `native_mlp/stage3_ot_ec_merge/multitask_ablation.py` | 多任务 post-LN 代理特征抽取、GPU 筛选工具、非支配排序、优化器状态 CPU/GPU 迁移 |
| `native_mlp/stage3_ot_ec_merge/ot_and_fast_init.py` | 原生 RW 权重与学生 ViT 模型双向转换接口（`build_student_vision_from_params` / `extract_student_rw_cpu`） |
| `native_mlp/stage3_ot_ec_merge/prepare_8tasks.py` | 8 任务教师模型定位、数据切分与 `train_ds` 教师特征缓存构建 |
| `native_mlp/stage3_ot_ec_merge/stage1_all12_f5.py` | 12 层独立 F5 球面功能空间训练与全量原语坐标导出 |
| `native_mlp/stage3_ot_ec_merge/plot_8task_pareto.py` | 出版级 4 面板 8 任务 Pareto 前沿绘图工具（支持 `--v2` / `--k3072` / `--k2560` 及自动防重叠标注） |
| `native_mlp/stage2_functional/` | F5 球面功能编码器与原生变换学习模块 |
| `native_mlp/stage1_dictionary/` | 渐进式共享原生 RW 字典提取模块 |
| `native_mlp/common/` | 模型加载、原生算子、精度配置与原子化存取工具 |

---

## 四、完整复现命令与默认超参数

```bash
# 1. CUDA 契约自检（验证空槽位=0、行归一化误差、断点续训零差异）
python -u -m native_mlp.stage3_ot_ec_merge.sphere_ot_v2_400step_ec selftest

# 2. 验证 Repair A/B/C 初始化修复（生成干净 d0_layer_local_measured.pt 与 verify_init_report.json）
python -u -m native_mlp.stage3_ot_ec_merge.sphere_ot_v2_400step_ec verify-init

# 3. 运行 Sphere-OT-v2 + 400 步代理辅助多目标 EC + 1,000 步代表解续训
python -u -m native_mlp.stage3_ot_ec_merge.sphere_ot_v2_400step_ec run-ec \
  --k-student 3072 \
  --tau-cap 2.0 --ot-eps 0.015 --top-m 4 \
  --eta 0.15 --ridge-lambda 1e-3 \
  --batch-per-task 8 --lr-peak 1.2e-5 --total-steps 1000 \
  --init-eval-k 20 --q-steps 400 \
  --n-gens 4 --cand-per-gen 500 --real-per-gen 3

# 4. 在未触碰的官方 90,133 张 test_ds 上一次性评测全部学生代表模型
python -u -m native_mlp.stage3_ot_ec_merge.sphere_ot_v2_400step_ec eval-test

# 5. 绘制去重叠 4 面板 8 任务 Pareto 前沿图
python -m native_mlp.stage3_ot_ec_merge.plot_8task_pareto \
  --v2 <v2_report.json> --v2-out stage3_8task_k3072_v2_ec400_pareto_front.png
```

---

## 五、最终实测结果（官方未触碰 `90,133` 张 `test_ds`，学生准确率）

- **唯一推荐最终单模型权重**：`final_models/S14_CarsDTD_3072_v2_step1000.pt`（`217 MB` 标准原生 CLIP ViT-B/16，**0% `param_ref`**，无任务 ID 路由，单一模型同时跑 8 个任务）：
  - **8 任务平均学生准确率：`90.38%`**（保留 8 教师均值 `92.05%` 的 **`98.18%`**），**平均 KL：`0.092`**
  - 相比 `v1 Sphere-OT` (`88.30%`, `kl=0.198`)：**`+2.08 pt`**；相比 `Plain-KD-3072` (`89.80%`)：**`+0.58 pt`**；相比含 `97.45% param_ref` 的 `Hybrid-OT-KD-3072` (`89.93%`)：**`+0.45 pt`**。

| 单一融合模型（每行 = 唯一 1 套参数测 8 任务） | `param_ref` | Cars | MNIST | DTD | EuroSAT | GTSRB | RESISC45 | SUN397 | SVHN | **平均** | **KL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 个独立教师模型（合计 `8×217 MB`） | — | `88.47%` | `99.72%` | `79.20%` | `98.89%` | `99.06%` | `96.92%` | `76.64%` | `97.53%` | `92.05%` | — |
| `v1 Sphere-OT S0` (0-step) | `0%` | `37.32%` | `62.73%` | `36.97%` | `26.48%` | `39.87%` | `32.56%` | `52.16%` | `40.22%` | `41.04%` | `1.904` |
| **`v2 Sphere-OT S0` (0-step)** | **`0%`** | `70.03%` | `98.71%` | `55.64%` | `94.52%` | `85.31%` | `79.21%` | `66.52%` | `95.49%` | **`80.68%`** | **`0.444`** |
| `Plain-KD_3072` (1,000-step) | `0%` | `82.45%` | `99.34%` | `77.13%` | `98.28%` | `97.77%` | `94.41%` | `72.74%` | `96.27%` | `89.80%` | `0.101` |
| `Hybrid-OT-KD_3072` (1,000-step) | `97.45%` | `82.89%` | `99.28%` | `77.07%` | `98.30%` | `97.93%` | `94.52%` | **`72.90%`** | `96.54%` | `89.93%` | `0.095` |
| **`v2 S14_CarsDTD`（综合第 1）** | **`0%`** | **`84.84%`** | `99.45%` | **`78.78%`** | `98.50%` | `98.46%` | `94.59%` | `71.60%` | `96.82%` | **`90.38%`** | **`0.092`** |
| `v2 S21_Dir4` | `0%` | `83.78%` | `99.43%` | `78.40%` | `98.31%` | `98.40%` | **`96.03%`** | `71.43%` | `96.69%` | `90.31%` | `0.095` |
| `v2 S00_Bal` | `0%` | `83.01%` | `99.50%` | `78.03%` | `98.48%` | `98.67%` | `94.94%` | `71.90%` | `96.96%` | `90.19%` | `0.097` |
| `v2 G4_C004` *(EC 演化)* | `0%` | `82.63%` | `99.48%` | `77.82%` | `98.44%` | `98.56%` | `95.75%` | `71.77%` | `96.89%` | `90.17%` | `0.097` |
| `v2 G1_C330` *(EC 演化)* | `0%` | `82.71%` | **`99.53%`** | `77.71%` | `98.48%` | `98.61%` | `94.60%` | `71.78%` | `96.94%` | `90.05%` | `0.102` |
| `v2 S10_SignDigit` | `0%` | `82.23%` | `99.50%` | `77.98%` | **`98.54%`** | **`98.74%`** | `94.46%` | `71.55%` | **`97.08%`** | `90.01%` | `0.105` |

- **在线 Ridge 代理 (`104D→8D`) 留一法精度**：`n=20` 时 `MAE=0.001789, ρ=0.8947` → `n=32` 时 **`MAE=0.001444, meanL ρ=0.9131, 分任务 ρ=0.9136`**。
- **诚实说明**：6 个 `v2` 模型构成真实多目标权衡前沿（EC 演化模型 `G1_C330` 取得 `MNIST` 最优 `99.53%`），但在 8 任务标量均值上最优仍是偏好 OT 种子 `S14_CarsDTD`（`90.38%`），且所有 `v2` 模型在 `SUN397` 上略低于 `Hybrid-OT`（`-1.0~-1.5 pt`），换取 `Cars/DTD/GTSRB/RESISC45/SVHN` 的大幅领先。

