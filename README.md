# Sphere-OT Merging: 8-Task CLIP ViT-B/16 MLP-Only Spherical Optimal Transport & Evolutionary Distillation

本仓库实现 **八任务 CLIP ViT-B/16 MLP-Only 纯球面双字典最优传输 + 代理辅助多目标进化蒸馏**。完整数学推导、信赖域联合 Cholesky 闭式解与 `SUN397` 早停诊断见 [`MAINLINE_SCHEME.md`](./MAINLINE_SCHEME.md)。

## 1. 目录结构

```text
.
├── main.py                                      # 统一 CLI（run-mainline + 四阶段分步命令 + selftest）
├── MAINLINE_SCHEME.md                           # 四阶段技术方案与数学推导
├── requirements.txt                             # 运行依赖
├── results/                                     # 官方 90,133 张 test_ds 终评报告、日志与图表
├── core/                                        # 公共基础设施（配置、模型架构与冻结校验、八任务数据集）
│   ├── config.py                                # 四阶段配置与版本隔离路径
│   ├── architecture.py                          # CLIP 基座、48 张量 MLP-only 冻结校验、原生 RW 拆装算子
│   └── datasets.py                              # 八任务数据读取、统一 RRC 增强、分层切分与 SUN397 类名解析
├── stage1_expert_training/                      # Stage 1：八任务单专家 MLP-Only 微调
│   └── mlp_expert_trainer.py                    # 零样本头准备、统一 RRC 训练、双选模器跟踪与 SUN-A..D 消融
├── stage2_shared_dictionary/                    # Stage 2：渐进式共享原生 RW 原语大字典
│   ├── rw_dictionary.py                         # 12 层共享 RW 原语字典与无损写回接口
│   └── progressive_merging.py                   # 教师特征缓存与 1-to-1 零步直复用归并（294,912 -> 271,725）
├── stage3_spherical_space/                      # Stage 3：12 层冻结球面功能空间（S^63）
│   ├── functional_set_encoder.py                # DirectFunctionEncoder 注意力集合编码器（无 Decoder）
│   └── spherical_space_builder.py               # 12 层激活采集、编码器训练与 S^63 坐标导出
└── stage4_transport_evolution_distill/          # Stage 4：初始小字典 -> 冻结投影 -> OT+Cholesky -> 进化 -> 蒸馏
    ├── student_dict_and_transport.py            # FastPAM 3,072 小字典、冻结球面投影、均衡 Sinkhorn OT、Cholesky 闭式解
    ├── evolution_and_distillation.py            # 104D 在线 Ridge 代理、MOEA/D+GGA+LNS 400 步进化与 1,000 步续训
    └── evaluation_and_pareto_analysis.py        # 官方 90,133 张 test_ds 终评、4 面板 Pareto 图与秩一致性审计
```

## 2. 环境安装与快速自检

```bash
pip install -r requirements.txt
python main.py selftest
```

### 一键顺序执行四阶段主线方案
默认使用 `--version-tag mainline_rrc` 将新专家、缓存、共享大字典、球面编码器与融合结果全部隔离在独立版本目录中，严格保护原始 `92.05%` 八专家权重：

```bash
# 从 Stage 1 到 Stage 4 完整跑通主线方案
python -u main.py run-mainline --version-tag mainline_rrc --expert-preset unified_rrc

# 若直接复用服务器上已有的 92.05% 基线八专家、共享大字典与球面空间，仅重跑 Stage 4：
python -u main.py run-mainline --start-stage 4 --end-stage 4 --version-tag ""
```

## 3. 分阶段标准运行命令

```bash
# ==================== Stage 1: 八专家 MLP-Only 训练 ====================
# 1A. 导出冻结 OpenAI CLIP ViT-B/16 基座与 8 个零样本分类头
python -u main.py prepare-base

# 1B. 用统一 RRC + 分层验证切分训练八专家（或传 --preset exact_repro 复现原始 92.05% 配方）
python -u main.py train-experts --preset unified_rrc --version-tag v2_rrc

# 1C. 运行 SUN397 早停问题四组受控消融实验（SUN-A..D，自动通过双选模器复用同轨迹）
python -u main.py ablate-sun397 --variants SUN-A SUN-B SUN-C SUN-D --seeds 42 43 44 --split-mode stratified

# ==================== Stage 2: 渐进式共享 RW 大字典 ====================
python -u main.py cache-teachers --version-tag v2_rrc
python -u main.py build-shared-dict --version-tag v2_rrc --fidelity-eps 0.005 --joint-rw-steps 0

# ==================== Stage 3: 12 层冻结球面功能编码器 ====================
python -u main.py train-spherical-encoders --version-tag v2_rrc --epochs 40 --lr 3e-5 --seed 4042

# ==================== Stage 4: 小字典投影 -> OT+Cholesky -> 进化 -> 蒸馏 ====================
# 4A. FastPAM 选出 K=3,072 初始小字典并用冻结球面编码器逐层局部投影
python -u main.py build-student-dict --version-tag v2_rrc

# 4B. 进化前快速校验 S00_Bal 的 0 步与 20 步初始化质量（空槽位数、写回误差与验证集准确率）
python -u main.py verify-ot-init --version-tag v2_rrc

# 4C. 运行 24 初始球面 OT 种子 + 容量重分配 EC（默认写入独立目录 stage4_capacity_reallocation_ec_8task，
#     且所有蒸馏检查点均绑定 exact plan_sha256，不会误复用旧实验权重）
python -u main.py evolve-and-distill --version-tag "" \
  --output-dir /root/autodl-tmp/native_mlp/outputs/native_mlp/stage4_capacity_reallocation_ec_8task \
  --sphere-explore-eps 0.20 --sphere-temp-tau 0.02

# 4D. 在全程零接触的官方 90,133 张 test_ds 上一次性评测全部代表学生模型
python -u main.py evaluate-testset --version-tag v2_rrc

# 4E. 绘制 4 面板 Pareto 前沿图并输出中间步秩一致性审计 JSON
python -u main.py analyze-pareto --version-tag v2_rrc
```

## 4. 基线实测结果（`results/`，升级前 `v2` 对照基准）

> 以下结果来自本次“两步容量重分配 EC + 动态分组 Medoid + 单层精确 `96D` Cholesky 代理”升级前的 `Sphere-OT-v2` 基线 run（官方未触碰 `90,133` 张 `test_ds` 学生准确率）；新版 EC 算子已落地并通过代码契约核对，**尚未在 GPU 上重新跑完实验**。

以下每一行均为 **唯一 1 套标准原生 CLIP ViT-B/16 模型参数**（`217 MB`，写回标准 `mlp.fc1` / `mlp.fc2`，无任务 ID 路由、无 Adapter/Decoder）同时评测全部 8 个任务的真实测试集准确率。原始 JSON 与日志见 [`results/`](./results/)，完整历史实验记录保留在父提交 `a7f9bae`。

- **推荐最终单模型**：`S14_CarsDTD_3072_v2_step1000.pt` — 8 任务平均 **`90.38%`**（保留 8 教师均值 `92.05%` 的 **`98.18%`**），平均 KL **`0.092`**，`0% param_ref`。

| 单一融合模型（`K=3,072`） | `param_ref` | Cars | MNIST | DTD | EuroSAT | GTSRB | RESISC45 | SUN397 | SVHN | **平均** | **KL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 个独立教师（`3,072 × 8`） | — | `88.47%` | `99.72%` | `79.20%` | `98.89%` | `99.06%` | `96.92%` | `76.64%` | `97.53%` | `92.05%` | — |
| `base_clip_3072` (0-step) | — | `64.66%` | `51.79%` | `45.00%` | `53.63%` | `43.44%` | `66.35%` | `65.54%` | `51.98%` | `55.30%` | `1.369` |
| `weight_avg_3072` (0-step) | — | `69.80%` | `91.95%` | `49.79%` | `77.07%` | `59.21%` | `76.08%` | `67.00%` | `72.76%` | `70.46%` | `0.835` |
| `v1 Sphere-OT S0` (0-step) | `0%` | `37.32%` | `62.73%` | `36.97%` | `26.48%` | `39.87%` | `32.56%` | `52.16%` | `40.22%` | `41.04%` | `1.904` |
| **`v2 Sphere-OT S0` (0-step)** | **`0%`** | `70.03%` | `98.71%` | `55.64%` | `94.52%` | `85.31%` | `79.21%` | `66.52%` | `95.49%` | **`80.68%`** | **`0.444`** |
| `v1 Sphere-OT S0` (1,000-step) | `0%` | `78.11%` | `99.26%` | `76.06%` | `98.00%` | `96.95%` | `92.49%` | `69.80%` | `95.72%` | `88.30%` | `0.198` |
| `Plain-KD_3072` (1,000-step) | `0%` | `82.45%` | `99.34%` | `77.13%` | `98.28%` | `97.77%` | `94.41%` | `72.74%` | `96.27%` | `89.80%` | `0.101` |
| `Hybrid-OT-KD_3072` (1,000-step) | `97.45%` | `82.89%` | `99.28%` | `77.07%` | `98.30%` | `97.93%` | `94.52%` | **`72.90%`** | `96.54%` | `89.93%` | `0.095` |
| **`v2 S14_CarsDTD`（综合第 1）** | **`0%`** | **`84.84%`** | `99.45%` | **`78.78%`** | `98.50%` | `98.46%` | `94.59%` | `71.60%` | `96.82%` | **`90.38%`** | **`0.092`** |
| `v2 S21_Dir4` | `0%` | `83.78%` | `99.43%` | `78.40%` | `98.31%` | `98.40%` | **`96.03%`** | `71.43%` | `96.69%` | `90.31%` | `0.095` |
| `v2 S00_Bal` | `0%` | `83.01%` | `99.50%` | `78.03%` | `98.48%` | `98.67%` | `94.94%` | `71.90%` | `96.96%` | `90.19%` | `0.097` |
| `v2 G4_C004` *(EC 演化)* | `0%` | `82.63%` | `99.48%` | `77.82%` | `98.44%` | `98.56%` | `95.75%` | `71.77%` | `96.89%` | `90.17%` | `0.097` |
| `v2 G1_C330` *(EC 演化)* | `0%` | `82.71%` | **`99.53%`** | `77.71%` | `98.48%` | `98.61%` | `94.60%` | `71.78%` | `96.94%` | `90.05%` | `0.102` |
| `v2 S10_SignDigit` | `0%` | `82.23%` | `99.50%` | `77.98%` | **`98.54%`** | **`98.74%`** | `94.46%` | `71.55%` | **`97.08%`** | `90.01%` | `0.105` |

> **说明**：104D 在线 Ridge 代理留一法精度为 `n=32` 时 `MAE=0.001444, meanL ρ=0.9131`（分任务均值 `0.9136`）。多目标 EC 在 `step 400` 上改善了 `5/9` 个 MOEA/D 方向并得到 `MNIST` 最优单模型（`G1_C330 = 99.53%`），但在 8 任务标量均值上第 1 名仍为偏好 OT 种子 `S14_CarsDTD`（`90.38%`），且所有 `v2` 模型在 `SUN397` 上略低于 `Hybrid-OT`（`-1.0~-1.5 pt`），以此换取 `Cars` / `DTD` / `RESISC45` / `GTSRB` / `SVHN` 的大幅领先。

![8-Task K=3,072 Sphere-OT-v2 Pareto Front](./results/stage3_8task_k3072_v2_ec400_pareto_front.png)
![8-Task K=3,072 Sphere-OT-v2 Efficiency Curves](./results/stage3_8task_k3072_v2_ec400_efficiency_curves.png)
