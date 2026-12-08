#!/usr/bin/env bash
set -euo pipefail

PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v32
mkdir -p logs results checkpoints figs

rm -f logs/v32_2task.done
trap 'rc=$?; echo "V32_2TASK_RC=$rc" > logs/v32_2task.done' EXIT

echo "=== [1/4] Training E1 2-task baseline (DTD,EuroSAT | lorentz | indep K=8 | F1/F2 fixed) ==="
$PY -u train_mhron32.py \
  --tasks DTD,EuroSAT \
  --geometry lorentz \
  --field_mode indep \
  --n_ctrl 8 \
  --geom_dim 2 \
  --num_quad 256 \
  --rho_max_v31 4.00 \
  --dir_init_mode native_kr_l2_bal \
  --r0_cone 0.5 \
  --mu_min 0.1 \
  --steps 1500 \
  --eval_steps 0,50,250,500,1000,1500 \
  --seed 42 \
  --save_name e1_2task_lor_indep > logs/e1_2task_lor_indep.log 2>&1

echo "=== [2/4] Training E3 2-task candidate (DTD,EuroSAT | lorentz | shared K=16) ==="
$PY -u train_mhron32.py \
  --tasks DTD,EuroSAT \
  --geometry lorentz \
  --field_mode shared \
  --n_shared_basis 16 \
  --geom_dim 2 \
  --num_quad 256 \
  --rho_max_v31 4.00 \
  --dir_init_mode native_kr_l2_bal \
  --r0_cone 0.5 \
  --mu_min 0.1 \
  --steps 1500 \
  --eval_steps 0,50,250,500,1000,1500 \
  --seed 42 \
  --save_name e3_2task_lor_shared16 > logs/e3_2task_lor_shared16.log 2>&1

echo "=== [3/4] Strict TF32-off Full Diagnostics (Layer 1-3, Init->Trained, Pathway & Port Ablation) ==="
$PY -u eval_diag_mhron32.py \
  --models e1_2task_lor_indep,e3_2task_lor_shared16 \
  --out results/diag_e1_vs_e3_2task.json > logs/eval_diag_2task.log 2>&1

echo "=== [4/4] Generating 3 Strictly Separated Core Figures per Model (D1-D3) ==="
$PY -u plot_mhron32_core_figs.py \
  --models e1_2task_lor_indep,e3_2task_lor_shared16 \
  --out_dir figs > logs/plot_figs_2task.log 2>&1

echo "V32_2TASK_PIPELINE_COMPLETE"
