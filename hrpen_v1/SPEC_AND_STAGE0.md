# HRPEN v1.1 架构规格与 Stage 0 验收报告

> [!IMPORTANT]
> **当前状态**：已完成 **HRPEN v1.1** 全部核心模块开发与 **9/9 Stage 0 工程验收**（远程目录 `/root/autodl-tmp/hrpen_v1/`，严格保持 `/root/autodl-tmp/merging-fr` 与 `/root/autodl-tmp/hbnn_clip_v2` 只读不变）。按验收止损纪律，暂未启动 DTD 短程试跑或四任务联合训练，等待你确认性能预算与后续安排。

---

## 一、HRPEN v1.1 最终工程架构摘要

1. **四大核心算子**（$W_t = W_0 + \mathcal{G}_\theta(W_0, z_t)$，总可训参数量 **531,780**，零独立旁路、零固定能力组、零 $R_{\text{share}}$、零排斥正则、不做 EC）：
   - $P^{(0)} = E_\theta(W_0)$：将 B5–B12 MLP 的 24,576 个原生神经元映射为双角色初始锚点 $p_i^{R,0}, p_i^{W,0} \in \mathbb{L}_1^{32}$（共 **49,152 个位置**，初始半径均值校准至 `0.9500`，落在 `[0.7, 1.2]`）。
   - $M_t^{(s)} = \mathcal{K}_{\mathbb{H}}(P_t^{(s)}, z_t)$：**双向非对称**动态 32 邻域交互（`16` 动态跨池近邻 + `8` 静态原生 $|C_{ij}^0|$ 兼容邻居 + `8` 跨层探索邻居，排除自身；评估模式确定性索引），采用纯几何乘积核 $\exp(-d_{\mathbb{H}}^2 / 2\tau_d^2)\cdot \sigma(\Delta B_{\xi_{i,t}} / \tau_B)$（分角色有界可学习尺度 $\tau_d, \tau_B \in [0.1, 4.0]$）。
   - $P_t^{(s+1)} = \mathcal{R}_\theta(P_t^{(s)}, M_t^{(s)}, M_0^{(s)})$：3 步参数共享的零参照切空间残差演化，自身双角色位置仅通过 $h_i^{\text{self}}$（不含 $z_t$）提供结构参照，任务信息 $z_t \in \mathbb{R}^{16}$ 仅进入边界方向生成器 $F_\xi$，配合零点 Jacobian 严格为 $I$ 的平滑限幅 $\operatorname{Bound}(U)$（上限 `0.5`）及逐演化步 `checkpoint(use_reentrant=False)`。
   - $\Delta W_t = \mathcal{D}_\theta(W_0, P^{(0)}, P_t^{(S)})$：相对初始锚点测地位移的原生权重条件化 Softplus 差分解码 $\Delta w_i = s_l [\operatorname{Softplus}(b_i + P\delta_i) - \operatorname{Softplus}(b_i)]$（$b_i = C(f_i) \in \mathbb{R}^{768}$）。
2. **代码结构**（`/root/autodl-tmp/hrpen_v1/`）：
   - `lorentz_ops.py`：混合无相消 $\chi^2/4$、原点附近泰勒平滑延拓的 `lorentz_dist_sq` / `lorentz_logmap_to_o` / `lorentz_exp_from_o_tangent` / 无 `log(0)` `lorentz_busemann` / `smooth_bound` 及同构欧氏对应算子；
   - `hrpen_net.py`：`HRPENNetwork`（支持 `geometry="lorentz"` 与 `"euclidean"`，单向分块双向 k-NN 检索、`ablate_cross_unit` 测试开关）；
   - `vit_wrapper.py` / `data_and_heads.py` / `test_stage0_hrpen.py`：可微双分支 CLIP ViT-B/16 包装与 9 项全量验收套件。

---

## 二、9/9 Stage 0 工程验收清单（RTX 4080 SUPER 实测结果）

| 验收项 | 验收内容 | 实测结果 | 状态 |
| --- | --- | --- | :---: |
| **Gate 1** | Lorentz 平方距离、Log、Exp、PT、Busemann 的 FP64 `gradcheck` 与 FP32 精度审计（覆盖 $p=q$ 重合点、$10^{-4}$、$r=0.5, 1.0, 2.7, 5.0$、平行/反平行） | `gradcheck`: `dist_sq=True`, `logmap_to_o=True`, `exp_from_o=True`, `busemann=True`；FP32 vs FP64 `max_abs_err`: `dist_sq=1.19e-07`, `logmap=2.86e-05`, `exp=3.81e-06`, `busemann=5.96e-08`；往返误差 `1.45e-10` | **通过** |
| **Gate 2** | `Bound(0)==0` 且零点 Jacobian 严格为 $I$ | `Bound(0) max=0.00e+00`, `||D Bound(0) - I||_max=0.00e+00`, `gradcheck=True` | **通过** |
| **Gate 3** | 零任务条件（$z_t=0$）严格恢复原始 CLIP ViT，任务与零参照共用同一状态与邻域 | `max|dW|=0.00e+00`, `max|ViT_out_err|=0.00e+00` | **通过** |
| **Gate 4** | 读取端（$R$）与写入端（$W$）及全网模块均获有限非零梯度 | 全 16 组关键模块（含 `enc_trunk`, `anchor_head`, `self_ref_net`, `xi_base/task_net`, `tau_d/B`, `value_net`, `res_net`, `cond_R/W`, `P_R/W`, `s_R/W`, `task_conds`）梯度均有限非零（`1.0e-4` 至 `6.7e-2`） | **通过** |
| **Gate 5** | 禁止任务向量绕过跨单元组织机制（`ablate_cross_unit=True`, $z_t \neq 0$） | `max|dW|=0.00e+00`（机械阻断自身旁路） | **通过** |
| **Gate 6** | Softplus 解码零点条件与跨神经元 Jacobian 多样性 | `zero_err=0.00e+00`；跨神经元 `std(sigma(b))`: `R=0.2292`, `W=0.2296`；采样神经元间 `mean_cos(sigma(b_i), sigma(b_j))=0.8298 < 0.95` | **通过** |
| **Gate 7** | 双分支前向与静态 FP32 写回等价性及导出确定性 | 重复导出差异 `0.00e+00`；Split vs Merged FP32 `max_abs_err=1.00e-05`（相对误差 `1.41e-06`） | **通过** |
| **Gate 8** | 动态检索、checkpoint、显存及单步耗时实测 + 初始 $\eta_l$ / DTD Val 验证 | 单次双向分块 k-NN = **`121.5 ms`**；3 步生成前向 = **`442.2 ms`**；`batch=64` 端到端前向+反向 = **`1143.5 ms`**；峰值显存 = **`7.39 GB / 32 GB`**；初始 $\eta_l \in [0.000454, 0.000561]$；初始 DTD Val = `43.88%`（Zero-Shot `43.62%`） | **通过** |
| **Gate 9** | `HRPEN-Lorentz` 与 `HRPEN-Euc` 参数量与预算严格对齐 | 参数量严格相等（**531,780** vs **531,780**）；初始半径均值均为 **`0.9500`** | **通过** |

---

## 三、实测性能账本与进入训练前的建议微调

1. **真实显卡开销账本（RTX 4080 SUPER, 32 GB）**：
   - **显存非常充裕**：实测端到端反向峰值仅 **7.39 GB**（远低于 28 GB 警戒线，不存在 OOM 风险）。
   - **耗时实测与修正**：单次双向分块 `24576×24576` 精确 k-NN 检索实测为 **`121.5 ms`**（3 步累计 `~365 ms`，合共端到端单任务单步 **`1.14 s`**）。据此推算：
     - **DTD 单任务试跑（1,000 步）**：约 **19 分钟**；
     - **四任务联合训练（1,500 联合步，每步 4 任务独立生成）**：约 **114 分钟（~1.9 小时）**；若改为 1,000 联合步则约 **76 分钟**（或在训练稳定后把第 0 步外或每 N 步刷新一次动态近邻，可再提速约 25–30%）。
2. **初始层增益微调建议**：当前 `init_scale_s = 0.08` 下初始 $\eta_l \approx 5 \times 10^{-4}$（略低于此前 `[1e-3, 1e-2]` 参考区间，虽梯度健康但起步略偏小）。进入 DTD 试跑前可顺手将 `init_scale_s` 设为 `0.30`（使初始 $\eta_l \approx 2 \times 10^{-3}$），也可保持现状直接观察 `s_R/s_W` 自由增长。
