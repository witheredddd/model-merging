#!/usr/bin/env bash
set -uo pipefail
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v31
mkdir -p logs results checkpoints

rm -f logs/gates_v31.done logs/stageA_gates.log logs/gf_single.log logs/gf_par_lor.log logs/gf_par_euc.log logs/gf_par_gpu_mem.log

echo "=== RUNNING G-a .. G-e ==="
$PY -u test_stageA_mhron31.py --gate all 2>&1 | tee logs/stageA_gates.log
GA_RC=${PIPESTATUS[0]}
echo "GA_GE_RC=$GA_RC"

echo "=== RUNNING G-f SINGLE (50 steps Full Lor) ==="
$PY -u train_mhron31.py \
  --mode joint4 --geometry lorentz --geom_v31 1 --field_v31 1 --r0_cone 0.5 --mu_min 0.1 \
  --num_quad 128 --steps 50 --eval_every 50 --log_every 10 --seed 42 \
  --save_name gf_single_lor 2>&1 | tee logs/gf_single.log
GF_S_RC=${PIPESTATUS[0]}
echo "GF_SINGLE_RC=$GF_S_RC"

echo "=== RUNNING G-f PARALLEL (20 steps Full Lor + Full Euc) ==="
$PY -u train_mhron31.py \
  --mode joint4 --geometry lorentz --geom_v31 1 --field_v31 1 --r0_cone 0.5 --mu_min 0.1 \
  --num_quad 128 --steps 20 --eval_every 20 --log_every 10 --seed 42 \
  --save_name gf_par_lor > logs/gf_par_lor.log 2>&1 &
PID1=$!

$PY -u train_mhron31.py \
  --mode joint4 --geometry euclidean --geom_v31 1 --field_v31 1 --r0_cone 0.5 --mu_min 0.1 \
  --num_quad 128 --steps 20 --eval_every 20 --log_every 10 --seed 42 \
  --save_name gf_par_euc > logs/gf_par_euc.log 2>&1 &
PID2=$!

while kill -0 $PID1 2>/dev/null || kill -0 $PID2 2>/dev/null; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader >> logs/gf_par_gpu_mem.log
  sleep 2
done
wait $PID1
RC1=$?
wait $PID2
RC2=$?
echo "GF_PAR_RC=($RC1, $RC2)"

echo "GATES_V31_DONE ga_ge=$GA_RC gf_s=$GF_S_RC gf_par=($RC1,$RC2)" > logs/gates_v31.done
