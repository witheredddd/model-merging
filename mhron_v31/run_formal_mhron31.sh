#!/usr/bin/env bash
set -euo pipefail

PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v31
mkdir -p logs results checkpoints cache

rm -f logs/formal_v31.done
trap 'rc=$?; echo "FORMAL_RC=$rc" > logs/formal_v31.done' EXIT

echo "=== [1/4] Training j31_full_lor (d_g=2, Q=256, rho_max=4.00, native_kr_l2_bal, Lorentz, field_v31=1) ==="
$PY -u train_mhron31.py \
  --mode joint4 \
  --geometry lorentz \
  --geom_v31 1 \
  --field_v31 1 \
  --geom_dim 2 \
  --num_quad 256 \
  --rho_max_v31 4.00 \
  --dir_init_mode native_kr_l2_bal \
  --r0_cone 0.5 \
  --mu_min 0.1 \
  --steps 1500 \
  --seed 42 \
  --save_name j31_full_lor > logs/j31_full_lor.log 2>&1

echo "=== [2/4] Training j31_full_euc (d_g=2, Q=256, rho_max=4.00, native_kr_l2_bal, Euclidean, field_v31=1) ==="
$PY -u train_mhron31.py \
  --mode joint4 \
  --geometry euclidean \
  --geom_v31 1 \
  --field_v31 1 \
  --geom_dim 2 \
  --num_quad 256 \
  --rho_max_v31 4.00 \
  --dir_init_mode native_kr_l2_bal \
  --r0_cone 0.5 \
  --mu_min 0.1 \
  --steps 1500 \
  --seed 42 \
  --save_name j31_full_euc > logs/j31_full_euc.log 2>&1

echo "=== [3/4] Training j31_geo_lor (d_g=2, Q=256, rho_max=4.00, native_kr_l2_bal, Lorentz, field_v31=0) ==="
$PY -u train_mhron31.py \
  --mode joint4 \
  --geometry lorentz \
  --geom_v31 1 \
  --field_v31 0 \
  --geom_dim 2 \
  --num_quad 256 \
  --rho_max_v31 4.00 \
  --dir_init_mode native_kr_l2_bal \
  --r0_cone 0.5 \
  --mu_min 0.1 \
  --steps 1500 \
  --seed 42 \
  --save_name j31_geo_lor > logs/j31_geo_lor.log 2>&1

echo "=== [4/4] Unified Dual-Grid Final Evaluation (Q=256 & Q=512, Outer-Ring Audit, No EC) ==="
$PY -u eval_final_mhron31.py \
  --out results/final_eval_mhron31.json > logs/eval_final_v31.log 2>&1

echo "FORMAL_V31_PIPELINE_COMPLETE"
