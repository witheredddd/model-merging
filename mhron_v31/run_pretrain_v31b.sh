#!/usr/bin/env bash
set -uo pipefail
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v31
mkdir -p logs results checkpoints cache

rm -f logs/pretrain_v31b.done
echo "=== 1. RUN KR SCREENING & SELECT MODE ==="
$PY -u run_kr_select.py
KR_RC=$?
if [ $KR_RC -ne 0 ] || [ ! -f results/selected_mode.txt ]; then
  echo "PRETRAIN_V31B_DONE mode=NONE rc=kr_$KR_RC" > logs/pretrain_v31b.done
  exit $KR_RC
fi
MODE=$(tr -d ' \r\n' < results/selected_mode.txt)
echo "=== SELECTED MODE: $MODE ==="

echo "=== 2. RUN STAGE A GATES (G-a .. G-e) ON (d_g=2, mode=$MODE, rho_max=3.20) ==="
$PY -u test_stageA_mhron31.py --gate all --geom_dim 2 --dir_init_mode "$MODE" --rho_max_v31 3.20 --out results/stageA_gates_v31b.json
GATES_RC=$?
if [ $GATES_RC -ne 0 ]; then
  echo "PRETRAIN_V31B_DONE mode=$MODE rc=gates_$GATES_RC" > logs/pretrain_v31b.done
  exit $GATES_RC
fi

echo "=== 3. RUN 50-STEP SMOKE TEST (Full Lor, d_g=2, mode=$MODE, rho_max=3.20) ==="
$PY -u train_mhron31.py \
  --mode joint4 --geometry lorentz --geom_v31 1 --field_v31 1 \
  --geom_dim 2 --dir_init_mode "$MODE" --rho_max_v31 3.20 \
  --r0_cone 0.5 --mu_min 0.1 --num_quad 128 \
  --steps 50 --eval_every 50 --log_every 10 --seed 42 \
  --save_name gf_v31b_smoke_lor
SMOKE_RC=$?
echo "PRETRAIN_V31B_DONE mode=$MODE kr_rc=$KR_RC gates_rc=$GATES_RC smoke_rc=$SMOKE_RC" > logs/pretrain_v31b.done
