# MHRON V8.2 职责重构与 Stage III Pre-EC 接口正式规范（B5–B12）

> 对应包路径：`mhron_v80_stage1_single_read_recovery/stage2_pre_ec`  
> 上游基线：`989949ae4151f8c50e09a12ef4485ac5ba934a65`（Stage I 全 24 模块物理坐标 RW 冻结不改）  
> 阶段范围：完成 Stage II 修正 + Stage III EC 前接口（**本轮不设计与运行多代 EC 演化循环，且官方 `test_dataset` 加载次数严格为 `0`**）

## 一、五段式收敛架构与职责边界

$$\text{Stage I (冻结 RW)} \longrightarrow \text{G1 (重叠因子字典)} \longrightarrow \text{G2 + P3 (共享 }\mathbb H^{64}\text{ 组织与真实跨层干预)} \longrightarrow \text{P4 (联合锚点—区域 }A_i\text{—功能解码 }D_\ell\text{)} \longrightarrow \text{Stage III Pre-EC (区域采样}\to\text{顺序轨迹组合}\to\text{原生编译}\to\text{多任务评价)}$$

1. **Stage I（冻结保留）**：沿各自单任务专家轨迹提取 `8,192` 个 Single-Read JumpReLU 原语 $\theta_{t,\ell,p}=(r_p,b_p,\tau_p,w_p)$ 与常数输出偏置 $b_{t,\ell}$。
2. **G1（字典容量声明与重叠保留微基底）**：
   - `K=64` 仅作初始因子字典槽位上限，而非真实能力数目断言；全 24 模块审计拥挤度与残差，并在代表性模块上完成 $K\in\{32,64,96,128\}$ 容量饱和对照。
   - 微基底 $B_{\ell,k}$ 与去重唯一原语表 $P_\ell$ 之间通过精确路由矩阵 $R_\ell \in \mathbb{R}^{P_\ell \times M_\ell}$ 连接；任意共享原语的多次因子归属在组合执行前汇总到同一原语 $c_{\mathrm{prim}} = R_\ell \alpha$，确保重叠结构零丢失。
3. **G2 + P3（关系组织与真实跨层因果干预）**：
   - 共享 `Lorentz-64D`（$\kappa=-1$）负责学习层内/跨任务/跨层逐锚点功能关系排序图谱（不要求跨锚点统一绝对距离尺度，不输入 Task-ID / Layer-ID）。
   - 补全 `B5->B6 .. B11->B12` 全部 **7 个相邻层对**真实残差流 $\operatorname{do}(C_U=0)$ 因果干预（对比真实因子 vs 等能量/等大小随机原语子集），并严格分离仅作依赖传播与写入延续/功能分化，对比联合学习后的 Lorentz vs Euclidean 跨层因果检索。
4. **P4（恢复联合 `Encoder + Region A_i + Polarity + D_func`，删除无监督 `L_resp`）**：
   - 保留可微正交局部区域生成器 $A_i = U_i \operatorname{diag}(\sigma_i)$ 与切空间采样 $z_i(\xi) = \operatorname{Exp}_{\mu_i}^{\mathrm{smooth}}(\operatorname{PT}_{o\to\mu_i}(A_i \xi))$（Lorentz）及 $z_i(\xi)=\mu_i+A_i\xi$（Euclidean）。
   - 解冻 `SharedFactorEncoder` 与 $A_i, P_\psi, D_\ell$ 联合优化，利用双视图及匹配有限样本量（64 图）的子视图最小化纯功能重建 `Gram-FVU + G2 Slate-KL + KL(\sigma_i || \sigma_0)`，**彻底删除 `L_resp` 人为最小偏移惩罚**；所有非平凡功能偏移 $d_F(D(z), D(\mu))$ 按真实测量结果如实报告，并通过 `jacrev` 拉回度量 $G_F(\mu_i) = J_i^\top M_\ell J_i$ 审计几何与功能的耦合。
5. **Stage III Pre-EC 接口（面向区域搜索的配置—编译—评价闭环）**：
   - **独立四分隔离（防过拟合 `P1-10`）**：`search_fit`（`train_fp_a U train_fp_b`）、`stage2_val`（`val_b_fp`）、`candidate_select`（`audit3_sel`）与 `audit_holdout`（`audit3_int`）四集完全互斥；`official_test` 零加载。
   - **三准则有效区域 $\mathcal{R}_i$**：同时检验功能保真 $E_{\mathrm{func},i}(z)$、原生参数差分可实现性 $E_{\mathrm{native},i}(z)$ 与固定任务头 $H_{t_i}$ 真实交叉熵约束 $\Delta L_{t_i}(z)$。
   - **配置采样与真实顺序轨迹推进**：从完整锚点配置 $Z^{(0)}$ 出发，支持单能力变异与（`Lorentz` 引导 / `Euclidean` 引导 / `Random` 无引导）跨任务跨层联合变异，逐层沿真实编译状态 $h_\ell^{(C)}$ 推进 `B5->B12`。
   - **线性基线与编译器校准**：偏置作为显式独立常数功能项直接进入联合编译（`P1-6`）；线性 QP 仅作为全 Gram 严格半正定基线对照（`P1-5`）；按层校准 $\lambda_{g,\ell}$ 并采用支撑集约束差分编译消除基底残差噪声放大；最终在 `audit3_sel` 与 `audit3_int` 上输出任务级目标向量 $\mathbf{L}(Z) = (L_{\mathrm{MNIST}}, L_{\mathrm{Cars}}, L_{\mathrm{DTD}})$ 与壁钟算力预算。
