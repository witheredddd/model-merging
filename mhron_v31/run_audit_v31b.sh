#!/usr/bin/env bash
set -uo pipefail
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v31
mkdir -p logs results checkpoints cache

rm -f logs/audit_v31b.done
echo "=== 1. RUN PRE-TRAINING AUDIT (Q1 matched-KL AUROC & Q2 rho saturation/grads) ==="
$PY -u audit_pretrain_v31b.py --phase pre --out results/pretrain_audit_v31b.json
PRE_RC=$?
if [ $PRE_RC -ne 0 ] || [ ! -f results/selected_kr_mode.txt ]; then
  echo "AUDIT_V31B_DONE pre_rc=$PRE_RC" > logs/audit_v31b.done
  exit $PRE_RC
fi
KR_MODE=$(tr -d ' \r\n' < results/selected_kr_mode.txt)
echo "=== SELECTED KR MODE: $KR_MODE ==="

echo "=== 2. RUN UNRELAXED GATES AT Q=128 AND Q=256 ==="
$PY -u test_stageA_mhron31.py --gate all --geom_dim 2 --dir_init_mode "$KR_MODE" --rho_max_v31 3.20 --num_quad 128 --out results/stageA_gates_kr_q128.json
G128_RC=$?
$PY -u test_stageA_mhron31.py --gate gc --geom_dim 2 --dir_init_mode "$KR_MODE" --rho_max_v31 3.20 --num_quad 256 --out results/stageA_gates_kr_q256.json
G256_RC=$?

echo "=== 3. RUN 50-STEP SMOKE COMPARISON: Q=128 vs Q=256 ==="
$PY -u train_mhron31.py \
  --mode joint4 --geometry lorentz --geom_v31 1 --field_v31 1 \
  --geom_dim 2 --dir_init_mode "$KR_MODE" --rho_max_v31 3.20 \
  --r0_cone 0.5 --mu_min 0.1 --num_quad 128 \
  --steps 50 --eval_steps 0,50 --log_every 10 --seed 42 \
  --save_name smoke_kr_q128
S128_RC=$?

$PY -u train_mhron31.py \
  --mode joint4 --geometry lorentz --geom_v31 1 --field_v31 1 \
  --geom_dim 2 --dir_init_mode "$KR_MODE" --rho_max_v31 3.20 \
  --r0_cone 0.5 --mu_min 0.1 --num_quad 256 \
  --steps 50 --eval_steps 0,50 --log_every 10 --seed 42 \
  --save_name smoke_kr_q256
S256_RC=$?

echo "=== 4. POST-SMOKE INTEGRAL STABILITY (Q=128 vs Q=256 vs Q=512) ==="
$PY -u audit_pretrain_v31b.py --phase post_smoke --out results/pretrain_audit_v31b.json
POST_RC=$?

echo "AUDIT_V31B_DONE mode=$KR_MODE pre=$PRE_RC g128=$G128_RC g256=$G256_RC s128=$S128_RC s256=$S256_RC post=$POST_RC" > logs/audit_v31b.done
