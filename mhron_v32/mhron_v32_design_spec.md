# MHRON 3.2 设计规格书与定稿前总审计规范（方案 A · `K=16` 跨任务共享空间基底）

> [!IMPORTANT]
> **版本基准与冻结边界**：本规范以 **MHRON 3.1（Git `main` 提交 `4acd067`）** 为唯一代码与基线权重锚点。当前阶段**未修改任何 `.py` / `.sh` 代码、未覆盖任何 3.1 历史权重、未启动任何新训练**。经审定锁定以下三项总决策后，先按 **阶段 A（P0 工程修正 + 3.1 只读审计与 `TF32-off` 重评）** 逐项过闸，再推进代码实施与受控对比：
> 1. **Gaussian 调用基底（决定 1）**：采用 **跨任务共享空间基底（`K = 16`）**，各任务仅学习四通道调用系数 $c_{t,m,k}$。
> 2. **层级结构机制（决定 2）**：**不添加任何层级训练损失 / 树状正则 / 任务正交损失**；严格区分几何蕴含 DAG 与真实任务功能依赖图，明确：
>    $$\text{Shadow Cone Containment} \not\Rightarrow \text{Functional Dependency}$$
> 3. **修改范围边界（决定 3）**：先彻底闭环 P0–P1 工程可信度、评估口径与三图重绘，再只引入「共享空间基底」这一单个受控架构变量开展 `E1–E4` 实验。

---

## 一、研究主线、四个不可混淆对象与论文删减清单

### 1.1 核心研究问题与四个正交对象

MHRON 3.2 继续围绕同一核心科学问题：**如何利用 Transformer 原生 Read/Write 计算关系，将分散的参数更新组织成具备共享、重叠与层级支持的能力空间，并通过连续任务调用实现多任务模型融合？** 架构中以下四类对象职责严格分离：

| 核心对象 | 唯一职责 | 严格禁止的误解 |
| :--- | :--- | :--- |
| **原生 R/W 端口** | 描述 Frozen ViT MLP 神经元读取向量 $r_{\ell i}$ 与写出向量 $w_{\ell i}$ | 不是普通无向聚类节点 |
| **原生计算关系** | 描述残差直通、OV 内容传递、QK 路由敏感度与同层局部耦合（`Res / OV / QK / Local`） | 不等同于几何空间距离 |
| **几何支持 $\phi_i(z)$** | 描述端口的流形位置、局部核重叠与精确 Shadow Cone 支持包含 | 不自动代表真实功能共享 |
| **任务调用场 $a_t(z)$** | 决定任务 $t$ 如何按四通道连续激活/抑制几何空间中的端口能力 | 不等同于离散任务标签或硬隔离专家 |

三条不可违背的基本公理：
1. $\text{Geometric Overlap} \neq \text{Functional Coupling}$（空间重叠不等于存在实际信息传递，反之亦然）；
2. $\text{Shadow Cone Containment} \not\Rightarrow \text{Functional Dependency}$（$\mathcal{C}_j \subseteq \mathcal{C}_i$ 仅表示几何支持包含，必须用独立任务调用与功能消融验证其是否构成父/子或通用/特化关系）；
3. 严守 `R2` 约束：**不预设任务半径、层级类别、树状正则或任务正交损失**。

### 1.2 从论文与规格书中永久删除或降级的旧表述

1. **删除** `38.53% 共享核心 / 24.11% 双任务桥 / 37.36% 单任务特化区` 等基于显示网格阈值和欧氏均匀像素面积的占比结论（Poincaré Disk 像素面积不代表双曲参考测度 $\nu_0$ 下的权重）。
2. **删除** “内圈是通用能力、外圈是不可替代特化能力”的强断语（3.1 实测外圈置零 `outer_zero_phi` Val 仍为 `93.49%` vs 全模型 `93.40%`，尚不能支持该断语）。
3. **删除** 将无调用场、无动态状态、无符号的 `s_raw * <phi_R, phi_W>` 称为真实 `Functional Active` 的表述，统一更名为**几何加权原生耦合代理指标（Geometry-Weighted Native Coupling Proxy）**。
4. **删除** 单凭 `erank(H) = 11.56 vs 7.69` 即宣称“双曲全面优于欧氏”的结论；继续如实声明 `Lorentz` 与 `Euclidean` 对照反映的是“完整几何组织机制（曲率 + 对应参考测度 + 对应切空间锥采样）”的联合表现。
5. **降级待重核**：3.1 终评中 `j31_full_lor` Union `80.34%` 与 `j31_geo_lor` `88.10%` 等主要 Val/Test 数字因当时存在 `TF32` 开启状态（见 F2 审计），仅作历史观测线索，**必须在统一 `TF32=False` 下重跑复核后再作为论文正式基线依据**。

---

## 二、核心冻结清单与唯一架构变量：`K = 16` 跨任务共享空间基底

### 2.1 永久冻结不变的模块（严禁 3.2 改动或膨胀）

| 模块 | 3.2 冻结规范 |
| :--- | :--- |
| Frozen CLIP 基座与分类头 | OpenAI CLIP ViT-B/16（`B5–B12` MLP 接口）与 Zero-Shot 文本分类头参数严格冻结 |
| 原生算子接口与运行秩 | `NativeCircuitCalibrator`、`Local / Residual / OV / QK` 四路计算通路，实际运行秩固定 `rank_res=16, rank_ov=8, rank_qk=8` |
| 几何参数与参考测度 | `d_g=2`（`Lorentz` / `Euclidean`），`Q=256`，`r0_cone=0.5`，`mu_min=0.1`，`rho_max_v31=4.00`，`dir_init_mode=native_kr_l2_bal`（修复 F1 后），固定任务无关参考测度 $\nu_0$ |
| 演化与参数写回 | 3 步欧氏动态演化与差分解码器 `decode_deltas`（输出 $\Delta W_1, \Delta W_2$）保持不变 |
| 明确不做 | **不重新引入独立区域字典、Sheaf、神经 ODE、独立 Flow 网络，本轮暂不扩展 EC** |

### 2.2 共享空间基底（`field_v32_shared = 1`，方案 A · `K = 16`）数学定义

保留 `M_ch = 4` 个独立语义通道（严禁将 `Local / Residual / OV / QK` 混为单通道），同时在 `E1/E2`（独立基）与 `E3/E4`（共享基）中**统一删除已确认乘法冗余的尺度参数 `task_raw_s_ch`**。

- **跨任务共享的 $K = 16$ 空间基底 $\psi_{k,m}(z)$**（所有 $T=4$ 个任务共同引用同一组物理张量 `basis_u`, `basis_b`, `basis_raw_sigma`）：
  $$z_k = \operatorname{Exp}_o\!\left(r_k\,\frac{u_k}{\sqrt{\|u_k\|_2^2 + 10^{-6}}}\right), \qquad r_k = 0.2 + 3.3\,\sigma(b_k) \in (0.2,\; 3.5), \quad k \in \{1,\dots,16\}$$
  $$\sigma_{m,k} = 0.1 + 1.4\,\sigma(\tilde{\sigma}_{m,k} + \sigma_0) \in (0.1,\; 1.5), \qquad \psi_{k,m}(z) = \exp\!\left(-\frac{d_{\mathcal{M}}^2(z, z_k)}{2\sigma_{m,k}^2}\right) \in (0,\; 1]$$
  其中标量偏置 $\sigma_0$ 在初始化时通过与 3.1 完全一致的二分标定流程确定，使初始共享高斯基底在参考网格上的参与比（PR）中位数维持在约 `0.25`；`basis_u`（`seed=777`）与分级半径 `basis_b`（`seed=778`，`[0.3, 3.0]` 分位分布）在 `Lorentz` 与 `Euclidean` 间使用同一份初始化序列。

- **任务条件调用场**（$t \in \{\text{DTD}, \text{MNIST}, \text{SVHN}, \text{EuroSAT}\}$）：
  $$\boxed{\;a_{t,m}(z) = \sum_{k=1}^{16} c_{t,m,k}\,\psi_{k,m}(z), \qquad a_t(z) = \big(a_{t,1}(z),\, a_{t,2}(z),\, a_{t,3}(z),\, a_{t,4}(z)\big)^\top\;}$$
  其中仅 $c_{t,m,k}$（张量 `field_coeff` 形状 `[4, 4, 16]`，正态尺度 $1/\sqrt{16}$ 初始化，`seed=779`）随任务 $t$ 与通道 $m$ 变化；允许负号，不施加任务正交或互斥约束。

### 2.3 诚实的参数预算对照与可解释边界（非严格等参数量）

不为了凑整数相同而保留已知冗余的 `task_raw_s_ch`，各方案调用场实际可训练参数量如实列明如下：

| 方案配置 | 控制点方向 `u` | 控制点半径 `b` | 通道带宽 `sigma` | 调用权重 / 系数 | 冗余增益 `s_ch` | 调用场可训练参数总计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1 / E2`（3.1 独立 `K=8`/任务）** | `[4, 8, 2] = 64` | `[4, 8] = 32` | `[4, 4, 8] = 128` | `[4, 4, 8] = 128` | 已移除 (`0`) | **`352`** |
| **`E3 / E4`（3.2 共享 `K=16`）** | `[16, 2] = 32` | `[16] = 16` | `[4, 16] = 64` | `[4, 4, 16] = 256` | 已移除 (`0`) | **`368`** |
| **净差值 (`E3/E4 - E1/E2`)** | `-32` | `-16` | `-64` | `+128` | `0` | **`+16`（约 `+4.55%`）** |

> **论文诠释边界（必须明写）**：
> 1. `E1/E2`（`352`）与 `E3/E4`（`368`）属于**近似参数预算匹配（差异 `+16` 参数，约 `+4.55%`）**，而非严格等参数。
> 2. `E3/E4` 中每个任务可线性调用全部 `16` 个共享空间基函数，而 `E1/E2` 每个任务各自仅拥有 `8` 个私有基函数。因此 **`E1 -> E3` 检验的是「共享空间字典下的跨任务能力重分配机制」**，不能将其表述为“已完全隔离单任务基函数数量影响的纯粹共享效应”。

### 2.4 共享基底三大强制代码门禁（`S1 – S3`）

1. **`S1` 真参数共享检验**：源码与 `named_parameters()` 审计必须确认 `basis_u`、`basis_b`、`basis_raw_sigma` 仅存在唯一一份（无任何按任务复制或独立偏移参数），`state_dict` 参数总数与上表 `352 / 368` 逐字节一致。
2. **`S2` 纯任务系数分化检验**：除 `field_coeff[t]`（`[4, 16]`）外，对任意任务 $t$ 的前向梯度与参数引用完全共享空间基底，且 4 通道系数矩阵彼此独立（`M_ch = 4`）。
3. **`S3` 尺度与基底退化可辨识检验**：
   - 因已移除 `task_raw_s_ch` 且核函数峰值固定为 $\max_z \psi_{k,m}(z) = \psi_{k,m}(z_k) = 1$，$c_{t,m,k}$ 与 $\psi_{k,m}$ 之间不存在标量乘法尺度等价解；仅存在 `basis_u` 径向归一化（射线方向长度自由度）与“两核重合退化”两类潜隐自由度。
   - 因此评估时统一报告：实际调用场范数 $\|a_t\|$、空间变化比
     $$V_t = \frac{\int \|a_t(z) - \bar{a}_t\|^2\, d\nu_0(z)}{\int \|a_t(z)\|^2\, d\nu_0(z) + \epsilon}$$
     共享核对间 Gram 余弦与有效秩（检测核坍缩重合）、以及**单基函数留一敏感度** $\|\Delta_k a_t\|$（确认不存在死基或全冗余控制点）。

---

## 三、MHRON 3.1 代码核实总账与 3.2 全部验收要求

### 3.1 `F1 – F7` 工程可信度修正与复核门槛

| 编号 | 3.1 源码实证定位与缺陷 | 3.2 强制验收标准 |
| :--- | :--- | :--- |
| **F1** | [mhron31_net.py#L415-L428](../mhron_v31/mhron31_net.py#L415-L428)：`ah_last.weight[row_mask_port].zero_()` 使用 Boolean 高级索引仅修改临时拷贝，未将 `anchor_head[-1]` 方向行置零（`head_io_net[-1].weight[:d].zero_()` 用切片视图已生效） | 1. 改用原地 `ah_last.weight.masked_fill_(row_mask_port.unsqueeze(1), 0.0)` 与 bias 原地清零，并加 `assert == 0.0` 门禁；<br>2. **先对已保存的 3.1 `j31_*` Step 0 旧权重做只读张量审计**，实测报告其方向行实际非零残差与初始方向偏移量，绝不声称旧权重已经被修复 |
| **F2** | [mhron31_net.py#L27-L29](../mhron_v31/mhron31_net.py#L27-L29) 在 import 时全局开启 TF32；[eval_final_mhron31.py#L355-L393](../mhron_v31/eval_final_mhron31.py#L355-L393) 仅在导出函数内临时关闭并在 `finally` 恢复为 `True`，使正式 Val/Test 实际跑在 `TF32=True` 下 | 1. 删除模块 import 时的全局 TF32 修改；<br>2. 所有正式评估入口统一显式设置 `allow_tf32 = False`（matmul 与 cuDNN），并将标志位写入结果 JSON；<br>3. 在统一 `TF32=False` 下先重评 3.1 的 `j31_full_lor` / `j31_full_euc` / `j31_geo_lor`，核查 `80.34%` vs `88.10%` Union 差距是否稳定 |
| **F3** | [eval_final_mhron31.py#L326-L335](../mhron_v31/eval_final_mhron31.py#L326-L335)：`restore_max_dW_diff` 仅校验了消融循环后原地状态恢复，未执行真正磁盘存盘重载 | 保留原地恢复检查，新增**真实端到端重载检查**：保存临时 `.pt` $\to$ 新建干净模型实例 $\to$ `load_state_dict` $\to$ 逐元素比对 $\Delta W_1, \Delta W_2$ 与 4 任务 logits 最大误差 |
| **F4** | [eval_final_mhron31.py#L706-L762](../mhron_v31/eval_final_mhron31.py#L706-L762)：缺 $\binom{4}{2}=6$ 组两两任务融合评估 | 补全全部 6 组 Pairwise Union（`DTD+MNIST`, `DTD+SVHN`, `DTD+EuroSAT`, `MNIST+SVHN`, `MNIST+EuroSAT`, `SVHN+EuroSAT`），同时汇报非线性 Calling 融合与线性权平均差值 |
| **F5–F7** | [run_gates_v31.sh](../mhron_v31/run_gates_v31.sh#L2) 等脚本用 `set -uo pipefail` 缺 `-e`；历史文档曾出现截断图副本；原始 `G-c` 未过阈值 | 所有 3.2 正式 `.sh` 管线强制 `set -euo pipefail` 并在失败时立即终止；统一从评估结果重生成全部无截断终图；继续保留 3.1 `G-c` (`0.0144 < 0.02`) 原始未通过记录与探索性放行依据 |

### 3.2 `A1–A3 / C1–C3 / D1–D3 / E` 机制诊断与可视化规范

- **`A1–A3` 同口径 `Init -> Trained` 几何演化与图对照**：
  - 使用**完全相同的端口全集、同一判定标准与同一固定参考测度**比较 `Step 0` 与 `Step 1500`：精确 Shadow Cone 边数与 Hasse 骨架边的新增 / 删除 / 保留分解、内/中/外三分位半径迁移、以及端口在 4 任务上的实际有符号调用变化。
  - 独立建立并输出两张图的一致性指标：**`Geometric DAG`**（严格传递约简 Shadow Cone 包含边）与 **`Functional Dependency Graph`**（真实任务调用与条件消融诱导的功能依赖关系），检验 Lorentz 是否比 Euclidean 产生更高对齐度、更低多任务能力冲突或更清晰的深度-调用广度关联，而**绝不通过损失函数强迫两者相等**。
- **`C1–C3` 真实四通路功能消融与代理指标更名**：
  - 将原 `s_raw * <phi_R, phi_W>` 正式更名为“几何加权原生耦合代理指标”。
  - 利用 [mhron31_net.py#L93-L96](../mhron_v31/mhron31_net.py#L93-L96) 既有开关（`use_local / use_res_native / use_ov / use_qk`），独立执行四路通路逐一置零与单留消融，分别报告各自在四任务上的 $\Delta L_t$ 与 $\Delta \mathrm{Acc}_t$，对 **OV（传递内容）** 与 **QK（输入条件路由敏感度）** 严格分开解释，避免仅用离线校准矩阵代表全部 Attention 行为。
- **`D1–D3` 重做三张独立核心图（替代旧叠加地图）**：
  1. **`Native Circuit Map`**：仅绘制真实 R/W、Residual、OV、QK 计算连接（严禁使用最近邻替代边）。
  2. **`Geometric Organization Map`**：展示真实端口锚点、核支持与精确 Shadow Cone / Hasse DAG 骨架。
  3. **`Signed Task Calling Map`**：展示四通道各自的**有符号**调用场、真实多任务重叠区与正负冲突扇区（严禁任何双曲图形像素面积百分比统计）。
- **`E` 任务条件端口消融（取代纯半径三分位消融）**：
  - 按实际调用强度筛选四类端口集合 $S$：**多任务共享端口集**、**单任务主导端口集**、**任务高冲突端口集**与**联合能力子集**，计算真实功能损失改变量：
    $$\Delta L_t(S) = L_t\!\left(W_0 + \Delta W_{\setminus S}\right) - L_t\!\left(W_0 + \Delta W\right), \qquad t \in \{\text{DTD},\text{MNIST},\text{SVHN},\text{EuroSAT}\}$$
    直接检验多任务共享与单任务特化的功能不可替代性。

---

## 四、MHRON 3.2 最小受控实验矩阵（`E1–E4`）与评估协议

### 4.1 四组受控主对比矩阵（单一变量原则）

| 实验代号 | 几何流形 (`geometry`) | 调用基底方式 | 调用场可训练参数 | 角色定位 |
| :---: | :---: | :--- | :---: | :--- |
| **`E1`** | `lorentz` ($\mathbb{H}^2$) | 任务独立 `K=8`/任务（删去 `s_ch`） | `352` | MHRON 3.1 修正基线 |
| **`E2`** | `euclidean` ($\mathbb{R}^2$) | 任务独立 `K=8`/任务（删去 `s_ch`） | `352` | 独立基底几何对照 |
| **`E3`** | `lorentz` ($\mathbb{H}^2$) | **跨任务共享 `K=16`（方案 A）** | `368` | **MHRON 3.2 主候选模型** |
| **`E4`** | `euclidean` ($\mathbb{R}^2$) | **跨任务共享 `K=16`（方案 A）** | `368` | 共享机制几何对照 |

**受控对齐条件**：`E1–E4` 严格共享 CLIP ViT-B/16 主干、`B5–B12` 原生 R/W 校准矩阵与 16/8/8 秩、相同四任务训练/验证数据、相同冻结文本头、相同 3 步演化与差分解码、相同 1,500 步与初始化种子（`seed=42`），并统一在修复 `F1` 后启动。

### 4.2 三层评估体系与锁定 Test 规则

1. **模型能力层（全部在 `TF32=False` 下运行）**：Single Val/Test、**6 组 Pairwise Union**、4 任务 Union（与线性权平均对照）、`Q=256 -> Q=512` 积分收敛、静态导出 `W_0 + \Delta W` 预测一致率（`1.0000`）。
2. **几何组织层**：同口径 `Step 0 -> Step 1500` 半径迁移、精确锥包含边增删与 Hasse DAG、局部/锥支持有效秩、调用场范数 $\|a_t\|$、空间变化比 $V_t$、以及共享基底使用重叠率与留一敏感度。
3. **功能组织层**：四通道有符号响应、任务条件端口消融 $\Delta L_t(S)$、`Local / Res / OV / QK` 分通路消融、以及 `Geometric DAG` 与 `Functional Dependency Graph` 一致性分析。

**多种子与 Test 锁定纪律**：第一轮使用 `seed=42` 在 Val 上完成 `E1–E4` 对照；仅对 Val 表现最优结构与对照补齐额外 2 个种子以检验组织稳定性；**所有模型与阈值全部锁定后，才在 Test 上执行唯一一次最终评估**。

---

## 五、MHRON 3.2 分阶段执行清单（等待审定后逐段实施）

| 阶段 | 任务清单条目 | 核心交付物与过闸条件 | 状态 |
| :---: | :--- | :--- | :---: |
| **阶段 A（P0）** | **代码正确性审计** & **3.1 结果 `TF32-off` 完整性复核** | 修复 `F1 / F2 / F3 / F4 / F6`；完成 3.1 旧权重 `F1` 影响只读审计及 `TF32=False` 重评（含 6 组 Pairwise Union、历史门禁 `F7` 归档），不启动新训练 | **待批启动** |
| **阶段 B（P1）** | **几何组织重审**、**三类核心图重做** & **功能诊断补齐** | 同口径输出 `Init -> Trained`（`A1–A3`）、四路通路消融（`C1–C3`）、任务条件端口消融（`E`）与三张独立无截断核心图（`D1–D3`） | 待阶段 A 过闸 |
| **阶段 C（P2–P3）** | **共享空间基底实现（`K=16`）** & **`E1–E4` 受控实验** | 通过门禁 `S1 / S2 / S3` 后在 `seed=42` 上完成 `E1–E4` 对比及三层 Val 评估 | 待阶段 B 过闸 |
| **阶段 D（P3）** | **多种子稳定性检验**、**唯一锁定 Test** & **论文定稿** | 胜出架构补跑 2 种子；锁定全部超参后执行唯一一次 Test 盲测；完成论文与图表定稿归档 | 待阶段 C 过闸 |

---

## 六、阶段 A 门禁审计与 2 任务（`DTD + EuroSAT`）`E1 vs E3` 完整实测结果（RTX 4080 SUPER · 50535）

在严格隔离的新代码目录 `mhron_v32`（`allow_tf32 = False`、100% 未改动 MHRON 3.1 权重、未触碰 `Test` 集、`seed = 42`）上完成了 **P0/S1–S3 全部门禁检验**、**MHRON 3.1 只读审计** 以及 **1,500 步 `E1`（独立 `K=8`/任务）vs `E3`（`K=16` 跨任务共享空间基底）** 全量对照与三层诊断。

### 6.1 门禁验收（`gates_and_v31_audit.json`）与 3.1 只读审计

- **全部工程与共享基底门禁通过（`ALL_GATES_PASS = true`）**：
  - `F1`（[mhron32_net.py](./mhron32_net.py) 原地 `masked_fill_`）：`E1/E3` 在 `T=4` 与 `T=2` 下方向行最大绝对值均严格为 **`0.0`**；
  - **3.1 旧权重 `F1` 只读审计**（未改动原权重）：`j31_full_lor` / `j31_full_euc` / `j31_geo_lor` 的 `anchor_head.2.weight` 方向行确实残留初始化随机分量（`L2 = 1.569–1.582`，`max_abs = 0.069–0.074`），而切片视图 `head_io_net.2.weight[:2]` 与实际训练过程保持有限非零幅度（`0.018–0.022`）；
  - `F2`（全局与评测 `TF32=False`）：在 `allow_tf32 = False` 下重评 3.1 旧权重（`DTD + EuroSAT`）：`j31_full_lor` `Single Mean = 90.11%`、`PairUnion = 80.63%`（`all4_union = 68.83%`），`j31_geo_lor` `Single Mean = 90.29%`、`PairUnion = 87.75%`（`all4_union = 82.29%`），证实 `full_lor` 与 `geo_lor` 的 Union 差距在纯 FP32 下依然存在；
  - `F3`（真实磁盘 `torch.save -> 新建实例 -> load_state_dict` 重载校验）：`dW_max_diff = 0.0`、`logit_max_diff = 0.0`；
  - `S1 / S2 / S3`：确认删除了冗余 `task_raw_s_ch`，`field_` 参数量在 `T=4` 为 **`352 / 368`**、`T=2` 为 **`176 / 240`**，且 `T=2` 下 `E1` 与 `E3` 的初始 16 个控制点坐标差严格为 **`0.0`**；仅任务 `0` 反传时 `field_coeff[1]` 梯度严格为 `0.0`，`field_basis_u` 梯度非零。

### 6.2 层一：模型能力、积分收敛与静态导出（严格 `TF32=False` FP32 Val）

| 实验（Zero-Shot FP32 = `49.66%`） | 求积 `Q` | Val Single Mean (`DTD / EuroSAT`) | `PairUnion` (`DTD / EuroSAT`) | `LinearUnion` (`DTD / EuroSAT`) | `F3` 重载误差 | 静态导出一致率 (`max_feat_diff`) | `rel_dW` (`Q256 vs Q512`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1`（`lorentz`, `indep K=8`, `176` 参数）** | `256` | `89.75%` (`80.85% / 98.65%`) | **`88.23%`** (`80.05% / 96.41%`) | `77.76%` (`64.63% / 90.89%`) | **`0.0`** | **`1.0000`** (`8.52e-6`) | `0.223 / 0.247` (`union 0.205`) |
| **`E1`（加密网格校验）** | `512` | `89.88%` (`81.12% / 98.65%`) | **`88.87%`** (`81.65% / 96.09%`) | — | — | — | — |
| **`E3`（`lorentz`, `shared K=16`, `240` 参数）** | `256` | **`90.75%`** (`82.71% / 98.80%`) | `80.00%` (`82.18% / 77.81%`) | **`83.67%`** (`74.73% / 92.61%`) | **`0.0`** | **`1.0000`** (`1.23e-5`) | **`0.175 / 0.181`** (`union 0.166`) |
| **`E3`（加密网格校验，注 `best step 1000 = 90.93%`）** | `512` | **`90.92%`** (`82.98% / 98.85%`) | `79.78%` (`81.65% / 77.91%`) | — | — | — | — |

### 6.3 层二：同口径 `Init -> Trained` 几何演化与共享基底诊断（`A1–A3 / S3`）

- **`Init (Step 0) -> Trained (Step 1500)` 同样本（1,024 ch0 端口）精确 Shadow Cone DAG 变化**：
  - `E1`：包含边 `14,219 -> 21,027`（新增 **`9,502`** / `45.19%`，删除 `2,694` / `18.95%`，保留 `11,525`），Hasse 骨架边 `2,749 -> 3,279`（`max_depth 11 -> 14`）；
  - `E3`：包含边 `14,219 -> 18,408`（新增 **`7,064`** / `38.37%`，删除 `2,875` / `20.22%`，保留 `11,344`），Hasse 骨架边 `2,749 -> 3,150`（`max_depth 11 -> 12`）。
  - 两者均出现中圈主导的径向内聚（`init_mid` $\Delta r = -0.240$ in `E1`, $-0.278$ in `E3`），且支持有效秩维持平稳（`erank(Hhat_R) = 10.85` vs `10.45`，`exact_cone_cov = 0.0204` vs `0.0213`）。
- **`S3` 共享基底健康度与调用重叠-冲突机制（关键科学发现）**：
  - `E3` 的 16 个共享高斯核**无一坍缩或死亡**：`DTD` 与 `EuroSAT` 对全部 **`16 / 16`** 个基函数的留一敏感度均大于 `2%`（`DTD` `loo = 4.4%–30.8%`、`EuroSAT` `loo = 11.5%–41.7%`），`max(psi) = 0.9993`、`basis_erank_PR = 2.57`。
  - **为什么 `E3` 单任务最强（`90.75% / best 90.93%`）且线性融合更强（`83.67%` vs `77.76%`），但直接 `PairUnion` 跌到 `80.00%`？**
    - 共享基底让两任务端口复用率显著升高：平均端口熵 `Hport_active_mean` 从 `0.6936` 升至 **`0.7576`**，空间幅度相关 `abs_field_cos` 从 `0.3982` 升至 **`0.5137`**；
    - 但两任务在部分共享基（尤其是 `Ch1: Residual` 与 `Ch3: QK`）上学会了**异号调用系数**，导致空间有符号余弦 `signed_field_cos` 从 `E1` 的 **`+0.2253`** 降为 `E3` 的 **`-0.0615`**，负协同冲突积（`portabl_conflict15` 均值 `-0.1005`）达到 `E1`（`-0.0115`）的 **8.7 倍**。直接做零调整 $a_{\mathrm{DTD}} + a_{\mathrm{EuroSAT}}$ 时正负相互抵消，使 `EuroSAT` Union 从 `98.80%` 跌至 `77.81%`。

### 6.4 层三：四路通路消融、任务条件端口消融 $\Delta L_t(S)$ 与图一致性检验（`C1–C3 / E / A2`）

- **真实四路通路独立消融（`Q=256`，$\Delta\mathrm{Acc}$ vs `Full`）**：
  - `E1` Single：移除 `QK` 跌幅最大（`-3.16 pp`，`DTD -6.12%`），`NoLocal -0.40 pp`，`NoRes -0.12 pp`，`NoOV +0.40 pp`；`E1` Union：`NoQK -4.92 pp`、`NoLocal -1.83 pp`、`NoRes +0.11 pp`、`NoOV +0.49 pp`。
  - `E3` Single：移除 `QK`（`-2.06 pp`）与 **`Local`（`-1.86 pp`，`EuroSAT -3.46%`）** 共为主力；**`E3` Union 中移除 `Local` 使 `EuroSAT` 暴跌 `-26.96%`（总体 `-14.41 pp`），而移除 `OV` 或 `QK` 在 `EuroSAT` Union 上分别回升 `+5.89%` / `+8.57%`**（印证 `fig3` 中 `Ch3: QK` 上的负向调用冲突）。
- **任务条件端口消融（Top-15% 端口置零，$\Delta\mathrm{Acc} / \Delta\mathrm{CE}$）**：
  - `E1`：`Shared-Top15` 消融导致双任务同时下跌（`DTD -2.93%`, `EuroSAT -0.37%`, 均值 `-1.65 pp`）；`EuroSAT-Dom15` 使 `EuroSAT -0.81%`。
  - **`E3` 分化更清晰**：`DTD-Dom15` 消融仅让 `DTD` 跌 **`-2.13%`** 而 `EuroSAT` 几乎零影响（**`0.00%`**）；`EuroSAT-Dom15` 消融使 `EuroSAT` 跌 **`-1.43%`**（CE `+0.0430`），同时 `DTD` 反而回升 **`+1.06%`**；高冲突集 `Conflict15` 消融同时影响双任务（`DTD -1.60%`, `EuroSAT -0.72%`）。
- **独立 `Geometric DAG` vs `Functional Dependency` 对齐度验证**：
  - Shadow Cone 父子对的任务向量同向余弦确实高于非锥随机对（`E1: 0.940 vs 0.896`；`E3: 0.902 vs 0.804`）；
  - 但锥父节点端口的任务广度**并不大于**锥子节点（`E1: parent-child = -0.098`, 仅 `38.95%` 父节点更广；`E3: -0.165`, 仅 `12.67%`），实证确立 **$\text{Shadow Cone Containment} \not\Rightarrow \text{Functional Dependency}$**。

### 6.5 六张独立无截断核心图（`D1–D3` · 视觉已核验）

| 图主题 | `E1` (`indep K=8`) | `E3` (`shared K=16`) |
| :--- | :--- | :--- |
| **Fig 1: Native Circuit Map**（仅真实连接，Proxy 口径） | ![E1 Native Circuit](./figs/mhron32_e1_2task_lor_indep_fig1_native_circuit.png) | ![E3 Native Circuit](./figs/mhron32_e3_2task_lor_shared16_fig1_native_circuit.png) |
| **Fig 2: Geometric Organization Map**（`Step 0 -> Step 1500` Hasse DAG） | ![E1 Geom Org](./figs/mhron32_e1_2task_lor_indep_fig2_geometric_org.png) | ![E3 Geom Org](./figs/mhron32_e3_2task_lor_shared16_fig2_geometric_org.png) |
| **Fig 3: Signed 4-Channel Calling Map**（四通道有符号调用与冲突） | ![E1 Signed Calling](./figs/mhron32_e1_2task_lor_indep_fig3_signed_calling.png) | ![E3 Signed Calling](./figs/mhron32_e3_2task_lor_shared16_fig3_signed_calling.png) |

