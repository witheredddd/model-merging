# MHRON 2.0（定稿版）架构规范、代码设计书与实验路线图

> **评审闭环状态（6/6 阻塞项已全部修复）**：本定稿版已锁定编码前 6 项核心数学修正与实验 Matrix 拆解，作为 `scratch/mhron_v2/` 实现与 Stage 0（11 项 GPU 门禁）的唯一基准。
>
> **远端算力环境**：`connect.westb.seetacloud.com:24807`（`root`），`NVIDIA GeForce RTX 4080 SUPER`（`32760 MiB` 总显存 / `32230 MiB` 空闲），`/root/autodl-tmp` 可用 `86 GB / 150 GB`，`/root/miniconda3/bin/python`（`Python 3.12.3`）。新实现隔离于 `/root/autodl-tmp/mhron_v2/`。

---

## 一、全局架构与四核心职责

1. **HLOF v2.1 局部能力底座（保留）**：四通道 RW 联合编码、**`NoContrast`（保留 $\mu(z)\mathbf 1 + \mathbf c(z)$ 完整自由度，Stage 2 基准 `93.62% / 91.26%`）**、Wendland $C^2$ 紧支撑局部核、有符号超平面门控及任务幅度-比例解耦 $\alpha_{t,p} = s \cdot \pi_{t,p}$。
2. **全局 $\mathbb L_1^{32}$ 双曲能力组织（32 个纯共享区域，去任务节点化）**：删除 4 个任务图节点与 $\gamma_r(Z)$ 门控；仅保留 `32` 个独立共享能力区域原型 $u_1,\dots,u_{32} \subset \mathbb L_1^{32}$（有界半径 $r_r \in [0.20, 3.50]$）。通过**两套独立归一化**区分“区域聚合”与“神经元回写散射”，并用**平滑非紧尾部核**消除 Wendland 支撑外死区梯度问题。
3. **原生 QK–OV 约束区域交互（第一版不叠加二次 Jacobian 注入）**：逐 Head（`12` 头独立）以 $\psi_{QK,l,h}(r\leftarrow r') = \frac{1}{\sqrt{d_h}}(\widetilde W_{Q,l,h} P^R_{r,l})^\top (\widetilde W_{K,l,h} P^W_{r',l})$ 调制区域 Attention $A_{l,h}$，再经维度严格闭合的 `128 → 768 → 64 → 768 → 128 → 256` 原生 OV 消息链（全部 `bias=False`）转换动态区域状态。
4. **因果双向 Residual 继承与差分静态解码**：严格因果层掩码 $l' \le l$、保留恒等路径、软反向反馈偏置 $\beta_{\text{rev}}$、严格只输入动态状态 $s^{(s)}_{r,l}$ 并经最终零点修正解码器 $\Delta W = D(h^{(S)}) - D(0)$ 保证双向严格零点恒等，仅输出 `B5–B12 MLP` 的 $\Delta W_1, \Delta W_2$。

```mermaid
flowchart LR
    CLIP["CLIP B5-B12 Native Params (MLP RW + Attn QK/OV + Mean LN Jacobian)"] --> HLOF["HLOF NoContrast Field M_hlof(alpha = s * pi)"]
    CLIP --> STAT["Unified R/W Bases P_r,l^R, P_r,l^W (Aggregated by m_tilde)"]
    REG["32 Global L^32 Regions U_1..32 (r in [0.20, 3.50], Gauss Tail + Wendland)"] --> STAT
    REG --> HIER["Support Hierarchy L_hier (EMA ref) + Cov Bounds L_cov"]
    HLOF --> DYN["Dynamic Region State s_r,l(h + M_hlof) (bias=False, Zero at s=0 or z=o)"]
    REG --> PRIOR["Geometric Prior e_H(r<-r'): Smooth Dist^2 + Gromov Prefix + Shadow Cone"]
    STAT --> QK["Per-Head Native QK Compatibility (1/sqrt(64))"]
    PRIOR --> ATTN["Per-Head Regional Attention A_l,h (8 x 12 x 32 x 32)"]
    QK --> ATTN
    DYN --> OV["Closed OV Content Message (128->768->64->768->128, bias=False)"]
    ATTN --> OV
    DYN --> RES["Causal Residual Routing (l' <= l, Soft Rev Bias, T_{l,l'} s)"]
    REG --> RES
    OV --> SCAT["Neuron Scatter Write-Back a_i,r = m_i,r / sum_q m_i,q"]
    RES --> SCAT
    HLOF --> EVO["3-Step Evolution h^(S) -> Diff Decoder D(h^(S)) - D(0)"]
    SCAT --> EVO
```

---

## 二、编码级精确数学定稿（修复 6/6 阻塞项）

### 2.1 双曲与欧氏平滑几何原语（`lorentz_ops.py`）

- **零对角平滑距离与半径**：
  $$d_{\mathbb H}^{\text{sm}}(x, y) = \sqrt{d_{\mathbb H}^2(x, y) + \varepsilon_d} - \sqrt{\varepsilon_d},\qquad r_{\mathbb H}^{\text{sm}}(x) = \operatorname{asinh}\!\sqrt{\|x_s\|^2 + \varepsilon_d} - \operatorname{asinh}\!\sqrt{\varepsilon_d}\quad (\varepsilon_d = 10^{-8})$$
  严格满足 $d^{\text{sm}}(x, x) \equiv 0$、$r^{\text{sm}}(o) \equiv 0$ 且处处 $C^\infty$ 可微，可通过重合点与原点处的 FP64 gradcheck。
- **共同径向前缀相似度（Gromov Prefix）**：
  $$(x | y)_o = \frac{1}{2}\big(r^{\text{sm}}(x) + r^{\text{sm}}(y) - d^{\text{sm}}(x, y)\big)$$
  在区域 Attention 中仅作径向前缀特征与辅助几何偏置，明确与 $-d^2/\tau_d$ 及 $(r_x+r_y)$ 的代数关联。
- **Shadow Cone 软有向包含（严格定义 Lorentz vs Euclidean 对照，对角线置 0）**：
  设 $r_{\min} = 0.05$、$K_{\text{cone}} = 0.9$，所有区域原型 $u_r$ 经有界半径参数化（$r_r \in [0.20, 3.50]$）保证外向单位矢量 $e_x = \frac{x_s}{\sqrt{\|x_s\|^2 + 10^{-10}}}$ 稳定非奇异：
  - **Lorentz**：$u = \mathrm{PT}_{x \to o}(\operatorname{Log}_x(y))$，$\cos\operatorname{ext}(x\to y) = \frac{\langle u, e_x \rangle}{\sqrt{\|u\|^2 + 10^{-8}}}$，$\sin\operatorname{aper}(x) = \frac{r_{\min}}{\sinh(\sqrt{r_x^2 + r_{\min}^2})}$；
  - **Euclidean**：$u = y - x$，$\cos\operatorname{ext}(x\to y) = \frac{\langle u, e_x \rangle}{\sqrt{\|u\|^2 + 10^{-8}}}$，$\sin\operatorname{aper}(x) = \frac{r_{\min}}{\sqrt{r_x^2 + r_{\min}^2}}$；
  - **统一输出**：$\cos\operatorname{aper}(x) = \sqrt{\max(0, 1 - (K_{\text{cone}}\sin\operatorname{aper}(x))^2)}$，$\operatorname{Ent}(x\to y) = \cos\operatorname{ext}(x\to y) - \cos\operatorname{aper}(x)$（对 $x=y$ 对角位置强制掩码为 `0.0`）。

### 2.2 双套归一化 + 防死区平滑尾部核（`mhron_net.py`）

1. **有界区域原型初始化**：采用 Stratified FPS 从初始 HLOF 读写联合中点锚点选取 `32` 个方向并分布在 $[0.70, 1.15]$ 多壳层；以区域—锚点距离下分位（`1.22 * q(0.25)`）标定双端核半径 $\rho^R_{\text{reg}}, \rho^W_{\text{reg}}$。
2. **带平滑非紧定位尾部的双曲区域隶属**：
   $$m^R_{l,i,r} = \sum_{m=1}^4 \omega^R_m \Big[\underbrace{K_{\rho^R_{\text{reg}, m}}\!\big(d_{\mathbb H}(a^R_{l,i,m}, u_r)\big)}_{\text{Wendland } C^2\text{ 局部主核}} + \varepsilon_{\text{tail}} \exp\!\Big(-\frac{d_{\mathbb H}^2(a^R_{l,i,m}, u_r)}{2(\rho^R_{\text{reg}, m})^2}\Big)\Big],\quad \varepsilon_{\text{tail}} = 10^{-4}$$
   $m^W_{l,i,r}$ 对偶定义于 $a^W_{l,i,m}$。其中 **HLOF 局部算子本身仍保持纯 Wendland 紧支撑**；而区域隶属中的 $\varepsilon_{\text{tail}}$ 高斯尾保证区域原型即便暂离局部支撑外，仍获得连续平滑梯度回拉，无梯度死区。
3. **两套严格分开的归一化**：
   - **区域聚合权重（按神经元维求和归一化，$\sum_i \tilde m_{l,i,r} = 1$）**：
     $$\tilde m^R_{l,i,r} = \frac{m^R_{l,i,r}}{\sum_{j=1}^{3072} m^R_{l,j,r} + \varepsilon},\qquad \tilde m^W_{l,i,r} = \frac{m^W_{l,i,r}}{\sum_{j=1}^{3072} m^W_{l,j,r} + \varepsilon}$$
     用于构造静态身份 $e_{r,l} = \sum_i \tilde m^R_{l,i,r} f_{l,i}$、区域原生读写方向 $P^R_{r,l}, P^W_{r,l} \in S^{767}$ 与动态区域状态 $s^{(s)}_{r,l} = W_{\text{pool}}(\sum_i \tilde m^W_{l,i,r}(h^{(s)}_{l,i} + M^{\text{HLOF},(s)}_{l,i}))$。
   - **神经元回写散射权重（按区域维求和归一化，$\sum_r a_{l,i,r} = 1$）**：
     $$a^R_{l,i,r} = \frac{m^R_{l,i,r}}{\sum_{q=1}^{32} m^R_{l,i,q} + \varepsilon}$$
     用于将 OV 消息与 Residual 消息统一散射写回神经元：
     $$M^{\text{OV},(s)}_{l,i} = \sum_{r=1}^{32} a^R_{l,i,r}\, U_{\text{ov}\to f}\!\big(m^{\text{OV},(s)}_{r,l}\big),\qquad M^{\text{res},(s)}_{l,i} = \sum_{r=1}^{32} a^R_{l,i,r}\, U_{\text{res}\to f}\!\big(m^{\text{res},(s)}_{r,l}\big)$$

### 2.3 原生 QK–OV、逐 Head Attention 与因果双向 Residual（均无偏置）

1. **LN Jacobian 与原生 QK–OV 提取（`clip_native_ops.py`）**：用 128 张四任务混合校准图计算每层 `ln_1` 均值局部 Jacobian $\bar J_{\text{LN1}, l}$，得 $\widetilde W_{Q/K/V,l,h} = W_{Q/K/V,l,h}\bar J_{\text{LN1}, l}$。
2. **逐 Head 区域 Attention（第一版取消二次 Softmax-Jacobian 注入）**：
   $$e_{\mathbb H, h}(r \leftarrow r') = -\frac{d_{\mathbb H}^2(u_r, u_{r'})}{\tau_{d,h}} + \beta_{g,h}(u_r | u_{r'})_o + \beta_{c,h}\operatorname{Ent}(u_{r'} \to u_r)\quad (r \neq r',\ \text{对角置 } 0)$$
   $$\psi_{QK,l,h}(r \leftarrow r') = \frac{1}{\sqrt{64}}\big(\widetilde W_{Q,l,h} P^R_{r,l}\big)^\top \big(\widetilde W_{K,l,h} P^W_{r',l}\big)$$
   $$A_{l,h}(r \leftarrow r') = \operatorname{Softmax}_{r'}\!\Big(e_{\mathbb H, h}(r \leftarrow r') + \lambda_{q,l,h}\,\psi_{QK,l,h}(r \leftarrow r')\Big)$$
   同时单独保留标量 OV 兼容性 $\chi_{OV,l,h}(r\leftarrow r') = \langle P^R_{r,l}, W_{O,l,h}\widetilde W_{V,l,h} P^W_{r',l}\rangle$ 作为诊断审计。
3. **维度闭合的 OV 内容消息**（`128 → 768 → 64 → 768 → 128`，严格 `bias=False`）：
   $$m^{\text{OV},(s)}_{r,l} = P^{\text{out}}_{r,l}\!\left[\sum_{h=1}^{12} g^{\text{OV}}_{l,h}\sum_{r'=1}^{32} A_{l,h}(r\leftarrow r')\, W_{O,l,h}\widetilde W_{V,l,h}\, P^{\text{in}}_{r',l}\big(s^{(s)}_{r',l}\big)\right] \in \mathbb R^{128}$$
4. **完整的因果双向 Residual 继承算子**（严格 $l' \le l$，软反向偏置，全链路 `bias=False`）：
   $$e^{\text{res}}_{l\leftarrow l'}(r \leftarrow r') = -\frac{d_{\mathbb H}^2(u_r, u_{r'})}{\tau_{\text{res}}} + \beta^{\text{res}}_g (u_r|u_{r'})_o + \beta^{\text{res}}_c \operatorname{Ent}(u_{r'} \to u_r) - \beta_{\text{rev}}\operatorname{ReLU}\!\big(\operatorname{Ent}(u_r\to u_{r'}) - \operatorname{Ent}(u_{r'}\to u_r)\big) + b_{\Delta l}(l-l')$$
   对 $l' > l$ 掩码为 $-\infty$ 后得 $A^{\text{res}}_{l\leftarrow l'} = \operatorname{Softmax}_{(r', l'\le l)}(e^{\text{res}})$，完整计算链为：
   $$m^{\text{res},(s)}_{r,l} = P^{\text{res}}_{r,l}\!\left[\sum_{l'=0}^{l}\sum_{r'=1}^{32} A^{\text{res}}_{l\leftarrow l'}(r, r')\, T_{\Delta l}(l-l')\big(s^{(s)}_{r',l'}\big)\right] \in \mathbb R^{128}$$
   其中 $T_{\Delta l} \in \mathbb R^{8\times 128\times 128}$ 为步距共享跨层无偏置线性变换，$P^{\text{res}}_{r,l}$ 为由静态身份 $e_{r,l}$ 门控的无偏置线性读出。
5. **并联融合与严格零点保零解码器**：
   - `M = M_hlof + sigma_ov * M_ov + sigma_res * M_res`（$\sigma_{\text{ov}}, \sigma_{\text{res}}$ 经 `z_probe4` 标定至初始仅占 `~3%` 温和进入）；
   - 最终解码器严格输出差分 $\Delta W = D(h^{(S)}) - D(0)$，保证只要 $h^{(S)} = 0$（无论因 $z_p=o$ 还是 $s=0$），必有 $\Delta W_1 = 0, \Delta W_2 = 0$。

### 2.4 数据驱动 Support Hierarchy 目标（无人工树先验、慢更新 EMA、无重复系数）

1. **多任务一致动态支持幅值**（仅使用统一四任务幅值均值，不相互抵消符号）：
   $$a^{\text{dyn}}_{l,i} = \frac{1}{T}\sum_{t=1}^{T}\|x^{\text{dyn},(S)}_{t,l,i}\|_2,\qquad q_{l,i,r} = \tilde m^W_{l,i,r}\, a^{\text{dyn}}_{l,i}$$
2. **慢更新 EMA 软覆盖参考**（抑制步间自参照强化）：
   $$I_{\text{batch}}(r'\to r) = \operatorname{sg}\!\left(\frac{\sum_{l,i}\min(q_{l,i,r'}, q_{l,i,r})}{\sum_{l,i}q_{l,i,r} + \varepsilon}\right),\qquad I_{\text{ema}} \leftarrow 0.98\, I_{\text{ema}} + 0.02\, I_{\text{batch}}$$
3. **总训练损失（去重 $\lambda_s$，有效支持规模上下界约束）**：
   $$L = L_{\text{task}} + \lambda_h\, L_{\text{hier}} + \lambda_c\, L_{\text{cov}} + \lambda_s\, L_{\text{stab}}$$
   - $L_{\text{hier}} = \operatorname{BCEWithLogits}(\kappa_h \operatorname{Ent}(u_{r'}\to u_r),\, I_{\text{ema}}(r'\to r))$（$r \neq r'$）；
   - $L_{\text{cov}}$：利用每区域神经元隶属的有效覆盖度 $C_{\text{eff}}(r) = \frac{(\sum m^W_{i,r})^2}{N\sum (m^W_{i,r})^2} \in (0, 1]$，约束 $\operatorname{ReLU}(0.05 - C_{\text{eff}}(r))^2 + \operatorname{ReLU}(C_{\text{eff}}(r) - 0.75)^2$，既防过窄退化又防全空间均匀坍缩；
   - $L_{\text{stab}} = \frac{1}{R}\sum_r \operatorname{ReLU}(r_r - 2.5)^2$（仅在总损失乘一次 $\lambda_s = 10^{-3}$）。

---

## 三、修正后的 Stage 0 – Stage 3 实验矩阵

- **Stage 0（11 项 GPU 门禁，`test_stage0_mhron2.py`）**：
  - `Gate 1`：FP64 gradcheck（含重合点与原点）且 $d^{\text{sm}}(x,x)=0$；
  - `Gate 2`：Shadow Cone 有向非对称性 + 多父节点合成检验（Lor & Euc）；
  - `Gate 3`：三路严格零点恒等（$z_p=o$、$s=0$、`D(h=0)-D(0)`）均 `< 1e-12`；
  - `Gate 4a/4b/4c`：**修正后的显式对照**：`4a` 检验低秩 QK vs 显式 $\frac{1}{\sqrt{d_h}} \bar J_{\text{LN1}}^\top W_Q^\top W_K \bar J_{\text{LN1}}$（`< 1e-5`）；`4b` 检验头内 OV vs 显式 $W_O W_V \bar J_{\text{LN1}}$（`< 1e-5`）；`4c` 检验真实 Token 输入端到端重构 MHA vs CLIP 原生 MHA 前向误差（`< 1e-5`）及 Bias 审计；
  - `Gate 5`：双套归一化不变量（`sum_i m_tilde == 1`, `sum_r a_scatter == 1`, `< 1e-4`）+ Wendland 尾部非零定位梯度检验；
  - `Gate 6`：Residual 严格 $l' \le l$ 因果遮罩检验（扰动高层不影响低层 `M_res`, `0.00e+00`）+ 零静态污染；
  - `Gate 7`：HLOF 紧支撑局部性（`max|M_hlof_uncov| == 0.00e+00`）+ 32 区域初始全存活（Lor 与 Euc 均满足 $C_{\text{eff}}(r) \in (0.05, 0.75)$）；
  - `Gate 8`：$L_{\text{hier}}$ / $L_{\text{cov}}$ / $L_{\text{stab}}$ 数值有限且 `ema_I` 无梯度回传；
  - `Gate 9`：参数组梯度审计（活跃核心组全部有限非零，边界阈值项有限非 NaN）；
  - `Gate 10 & 11`：严格参数对齐（`Lor == Euc`）、`Init SVHN ≈ ZeroShot (44.56%)`、静态导出 `< 5e-6`、GPU 峰值显存 `< 20 GB`。
- **Stage 1（SVHN 1,000 步单任务机制预热，不跨 Stage 继承权重至 Stage 2）**：`s1_mhron2_lor`, `s1_mhron2_euc`, `s1_mhron2_nocone`, `s1_mhron2_noqk`, `s1_mhron2_noov`, `s1_mhron2_nores`。
- **Stage 2（4 任务联合 1,500 步主评测，全部从头初始化同种子 `seed=42`）**：`joint4_mhron2_lor`, `joint4_mhron2_euc`, `joint4_mhron2_nocone`, `joint4_mhron2_noqk`, `joint4_mhron2_noov`, `joint4_mhron2_nores`, `joint4_v21_euc_nocontrast`（补齐 v2.1 基线对照），并运行局部切空间雅可比 $\operatorname{erank}(J_F)$、Soft Inclusion 传递性/无环度审计、全 6 对零样本重组与 4-Task Union 诊断。
- **Stage 3（正式 EC 搜索）**：基于 Stage 2 最优 Checkpoint 优化 $\alpha = s \cdot \pi$ 并锁定唯一系数解码出单一静态 CLIP 权重在原生 FP32 下评测。
