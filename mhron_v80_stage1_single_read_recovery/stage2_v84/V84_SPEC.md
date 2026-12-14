# MHRON V8.4 正式技术规范：数据驱动各向异性能力区域解码器与 7.3 原生优先 3×3 跨层流修复

> **版本状态**：MHRON V8.4 收口执行规范（冻结历史代码与权重：`stage2_slim` / `stage2_final` / `stage2_b5_b12` / `stage2_pre_ec` / `stage2_v83` / `stage2_v83_diag`）。  
> **严格不变式**：冻结 Stage I 与 G1（`1,348` 因子，`B5..B12`，`MNIST / Cars / DTD`）；使用冻结 `phase2_frozen["encoder"]` 不联合微调；严禁隐空间高斯噪声、严禁 64D 全向随机球体先验、严禁 EC 循环、严禁读取 `test_dataset`（`test_dataset_loads == 0`）。

---

## 一、Track A · 数据驱动各向异性能力区域解码器

### 1.1 功能等价区与 Representative Target
- 在同 block 内仅对同极性且**独立双视图及校准集均满足功能等价**（`train_fp_a/b` 与 `val_b_fp` 上归一化功能误差 `FVU_equiv <= 0.15`）的因子通过 complete-linkage 聚为等价区 $\mathcal{C}_k$；严禁将 7.3 跨层能力家族混同为同一解码区域。
- 选取等价区内功能 **Medoid** 因子的可执行 Packet $\alpha_k^*$ 作为代表目标。

### 1.2 数据决定边界的各向异性局部区域 $\mathcal{R}_k$
设等价区 $k$ 的真实训练视图为 $\{z_{k,1}, \dots, z_{k,m}\}$（仅用 `train_fp_a`, `train_fp_b`, `4×A_sub`, `4×B_sub`；严禁接触 `audit3_int`）：
1. **双曲重心与切空间位移**：在流形上求 Karcher 均值 $\mu_k$，并通过精确逆平行移动映射至原点切空间：
   $$
   u_{k,\nu} = \mathrm{PT}_{\mu_k \to o}\!\left(\operatorname{Log}_{\mu_k}(z_{k,\nu})\right) \in \mathbb{R}^{64}
   $$
2. **经验局部子空间**：对 $U_k = [u_{k,1}, \dots, u_{k,m}]^\top$ 做薄奇异值分解 $U_k = P_k \Sigma_k W_k^\top$，保留非退化方向 $W_k \in \mathbb{R}^{64 \times r_{\mathrm{sub}}}$（$\sigma_a > 10^{-5},\; r_{\mathrm{sub}} \le 10$），半轴 $s_{k,a} = 1.15 \max_\nu |u_{k,\nu}^\top w_{k,a}|$。若局部数据呈狭长或低维结构，解码器仅学习该经验子空间。
3. **双约束测地截断半径**（零交叉重叠，禁止人为扩张下界）：
   $$
   R_k^{\max} = \min\!\left(1.15\, r_{\mathrm{obs}, k},\; 0.42\, d_{\mathrm{sep}, k}\right), \qquad r_{\mathrm{obs},k} = \max_\nu \|u_{k,\nu}\|_2
   $$
   保证同层任意两区域满足 $R_k^{\max} + R_{k'}^{\max} \le 0.84\, d(\mu_k, \mu_{k'}) < d(\mu_k, \mu_{k'})$。
4. **纯真实结构化采样 $z \sim q_k$**（零 Gaussian tail，零 64D 全向随机球采）：
   - **真实多视图测地包络与插值**：Dirichlet 凸组合或双视图测地线插值（长度受 $R_k^{\max}$ 约束）；
   - **受限经验切椭球壳层**：在经验基 $W_k$ 内采样 $u = W_k \operatorname{diag}(s_k)\eta$（$\|\eta\|_2 = \tau \in [\tau_{\mathrm{lo}}, \tau_{\mathrm{hi}}]$，$\|u\|_2 \le R_k^{\max}$），经 $\operatorname{Exp}_{\mu_k}(\mathrm{PT}_{o\to\mu_k}(u))$ 映回流形。

### 1.3 网络训练与密集盲审（`audit3_int`, `seed=9999`）
- 训练 `V84RegionDecoder`（D2 实证最优 `PacketL1` 主干，统一样本权重 `1.0`，物理原语计数加权 $L_1$ 稀疏惩罚 $\lambda_0 = 1.5\times 10^{-5}$，取消一切后处理 Top-K）：
  - 对比模型：`lorentz_64d_region`、`lorentz_64d_point_only`、`euclidean_64d_region`（`360 epochs`）。
- 盲审四大维：
  - **A1**：中心 $\mu_k$ 与盲测视图 `z_aud` 物理 RW `FVU`（全分位数 + 最坏值 + 8 层 CLIP `96.875%` 基线校验 + 盲移入子空间能量比）；
  - **A2**：密集内部评估（4 壳层×4 经验椭球采 + 16 次真实测地包络采 = 每区域 32 点，共 43,136 盲采点）+ 成对一致性 + 8,064 token 物理 RW 前向；
  - **A3**：密集边界评估（全部 $2 r_{\mathrm{sub}}$ 主轴顶点 + 16 次外表面采 + 子空间内对抗最近邻边界 + 子空间外 64D 原生测地对偶诊断）+ 物理 `L0_ratio` + 数据层极性等变误差（`0.0`）；
  - **A4**：768 组盲 `synth_holdout` 多区域 Post-Decoder RW 组合 + 3 任务 8 层 CLIP 同时融合。

---

## 二、Track B · 恢复 7.3 原生优先 3×3 任务对监督跨层流与 197-Token 全量对照审计

### 2.1 修复方案（保留 1,348 真实 G1 节点，修复跨任务物理监督缺失）
- 对冻结 `phase2_frozen["encoder"]` 上的 `V83CrossLayerFlow`（Lorentz-64D & Euclidean-64D 对照）构建内存版完整 **3×3 任务对物理传输缓存**（不写盘）：
  - 对每个上游专家轨迹 $s \in \{0, 1, 2\}$ 计算并搬运真实源输出 $T_Y^{(s)}$ 与残差扰动 $\Delta h^{(s)}$；
  - 对每个下游目标任务 $t \in \{0, 1, 2\}$ 评估对应真实下游 JumpReLU 物理响应，监督完整子矩阵 $B_\ell[\mathcal{F}_{\ell+1, t}, \mathcal{F}_{\ell, s}]$。
- 严格采用 MHRON 7.3 的 `native_priority_weight_matrix(T=3, alpha_cross=0.25)`：
  $$
  W_{s,t} = \begin{cases} 2/3, & s = t \\ 1/6, & s \neq t \end{cases}, \qquad \mathcal{L}_{\mathrm{flow}}(\ell) = \frac{1}{3} \sum_{t=0}^{2} \sum_{s=0}^{2} W_{s,t}\, \mathcal{L}_{\mathrm{phys}}^{(s \to t)}
  $$

### 2.2 分离对比与全量 197-Token 无截断对照审计（`audit3_int`）
- 与 V8.3 冻结对角线基线（`phase3_joint` 与 `phase2_frozen`）同台盲审，**分开汇报**同任务 ($s=t$)、跨任务 ($s\neq t$) 及 $W_{s,t}$ 加权下的 Real FVU、8-Shuffle FVU、退化增量 $\Delta_{\mathrm{shuf}}$、VJP、CausalDrop 与 `cross_task_routing_mass_frac`。
- 恢复 7.3 原版 True L1–L4 审计门槛（含节点能量门槛 `e_node >= 0.10 * layer_med_e` 与深层残差门槛 `deep_res_frac > 0.05`）并执行 Greedy Modularity 家族与 Top-12 CLIP 真实消融。
- 在 `audit3_int`（48 图 × **全量 197 Token = 9,456 Token** × **100% Stage-I 物理原语，零 Top-12 截断**）上计算精确全量原语激活 FVU 与 768D 向量输出 FVU（Real vs 8-Shuffle，同任务 vs 跨任务）。
