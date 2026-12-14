# MHRON V8.3 架构纠偏与配对「编码器—双曲+7.3流—因子解码器」正式规范

> 对应包路径：`mhron_v80_stage1_single_read_recovery/stage2_v83`  
> 上游基线：`10315d4b833e48e5aaeabbe8200b902746a5e802`（冻结 Stage I 全 24 模块物理 RW、`1,348` 个活跃 G1 因子）  
> 阶段边界：**严格完成 Stage II 架构纠偏与四项 Decoder 独立测试 + 7.3 跨层家族审计；不运行任何潜在空间高斯噪声训练，不启用 Stage III EC，官方 `test_dataset` 加载严格为 `0`**。

## 一、收敛后的核心链路与成功标准

$$\text{冻结 Stage I RW} \longrightarrow \text{G1 精确微基底 } R_\ell^{(0)} \longrightarrow \text{共享 Lorentz } E_\theta(\Phi) \xrightarrow{\text{+ 7.3 跨层 Flow } B_\ell} z \xrightarrow{\text{非负 Factor Decoder } D_{\psi,\ell}(z)} \hat{\alpha} \in \mathbb{R}_{\ge 0}^{M_\ell} \longrightarrow c_{\mathrm{prim}} = R_\ell^{(0)}\hat{\alpha} \longrightarrow \hat{C}(h)$$

1. **成功标准定义**：Decoder 判据为**在独立图像与 Token 分布上恢复出功能等价、可执行的非负 RW 能力表示**（$\hat{\alpha}_{ik}\ge 0$ 且经 $R_\ell^{(0)}$ 回映射后在真实 `audit3_int` 残差流状态上精确执行），绝不强求复原任务私有的原始 G1 packet 编号。
2. **明确删除 V8.2 退化设计**：彻底删除高斯局部区域网络 $A_i$、$L_{\mathrm{resp}}$、方差先验 `KL`、Stage A 切空间 `randn` 噪声，以及额外 `P_odd` 奇对称网络。

## 二、四个核心步骤

1. **`step1_v83_microbasis_and_dataset.py`（精确微基底与配对有标签训练集）**：
   - 将 `collapse_alpha_to_unique_rw_slots` 截断阈值由 `1e-6` 收紧至 `1e-12`，并将因子权重与精确归一化使 $\alpha_i^{\mathrm{true}}\ge 0,\; \sum_k \alpha_{i,k}^{\mathrm{true}} = |\gamma_i|$，验证全部 `1,348` 个单因子与 `24` 个任务重叠和在盲审 `audit3_int`（8,064 Token）上的最大相对误差均 `< 1e-5`。
   - 从 `train_fp_a`、`train_fp_b` 构造 `10` 个真实锚点多视图指纹（2 全视图 + 8 个 64 图/任务子视图），并构造 **`2,048` 个训练集内 / 同层跨任务 Dirichlet 可执行合成样本** `synth_train`（以及与训练集支撑完全不相交的 **`768` 个留出合成样本** `synth_holdout`，分别在 `val_b_fp` 与盲审 `audit3_int` 上执行指纹化）。
2. **`step2_v83_direct_upper_bound.py`（无双曲瓶颈直接重建上界 $\Phi \to \hat{\alpha}$）**：
   - 检验 `(x_even, s_hat)` 自身保留的信息是否足以通过稀疏非负头 $\operatorname{Softplus}(g_\ell)\cdot\operatorname{Entmax}_{1.5}(W_\ell)$ 还原真实与合成能力；并行对比 **有符号 `s_hat`（`Direct-Signed`）** 与 **去符号偶对称 `s_hat`（`Direct-Even`）**（无任何 `P_odd` 网络）。
3. **`step3_v83_g2_flow_and_decoder.py`（G2 + 7.3 跨层 Flow + 确定性 Factor Decoder）**：
   - 完整恢复 MHRON 7.3 `SingleHyperbolicCrossLayerFlow`（双曲 $Q/K$ 残差、`Entmax-1.5` 路由 $B_\ell$、冻结 CLIP 12 头线性化传输 $T_Y$、以及真实下游预激活/激活变化监督 `0.5 L_pre + 0.5 L_act`），直接以 V8 冻结 G1 因子为跨层计算节点。
   - 严格三阶段执行：**Phase 1**（`Encoder + 7.3 Flow` 训练与 `val_b_fp` 选模）→ **Phase 2**（**冻结 `Encoder + Flow`**，单独检验 `FactorDecoder` 可解码性）→ **Phase 3**（若需提升，在 $\mathcal{L}_{\mathrm{func}} + \lambda_v \mathcal{L}_{\mathrm{view}} + \lambda_g \mathcal{L}_{\mathrm{G2}} + \lambda_f \mathcal{L}_{\mathrm{Flow}}$ 联合微调，**零高斯噪声**，随后冻结全部权重）。
   - 并行评测 **`Lorentz-64D`**、**`Lorentz-32D`（7.3 原生维度）** 与 **`Euclidean-64D`**。
4. **`step4_v83_blind_audit_and_73_families.py`（盲审四项 Decoder 测试 + 7.3 跨层家族完整审计）**：
   - **Test 1**：训练锚点恢复；**Test 2**：跨视图盲审重编码恢复（含 8 层单任务完整 CLIP RW 执行与高精度 FVU 分布）；**Test 3**：未见 `synth_holdout` 合成能力恢复（区分同任务 vs 跨任务混合）；**Test 4**：盲审图像/Token 上未见合成能力的直接 RW 执行功能恢复。
   - **7.3 完整机制审计**：全 7 相邻层对 8-shuffle 反事实退化、True L1–L4 演进分类（含离线双曲半径一致性与上游专家清零留存率）、多父加权 DAG Greedy Modularity 能力家族提取、以及真实非线性 CLIP Top-12 高能量家族选择性消融（Acc / KL）。
