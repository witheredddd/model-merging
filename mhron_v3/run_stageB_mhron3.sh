#!/usr/bin/env bash
set -euo pipefail
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v3
mkdir -p logs results checkpoints figs

COMMON="--mode single_svhn --geometry lorentz --num_quad 128 --steps 1000 --eval_every 100 --log_every 20 --seed 42"

$PY -u train_mhron3.py $COMMON --use_cone 1 --use_res_native 1 --use_ov 1 --use_qk 1 --save_name sB_lor_full  2>&1 | tee logs/sB_lor_full.log
$PY -u train_mhron3.py $COMMON --use_cone 1 --use_res_native 1 --use_ov 1 --use_qk 0 --save_name sB_lor_noqk  2>&1 | tee logs/sB_lor_noqk.log
$PY -u train_mhron3.py $COMMON --use_cone 1 --use_res_native 1 --use_ov 0 --use_qk 1 --save_name sB_lor_noov  2>&1 | tee logs/sB_lor_noov.log
$PY -u train_mhron3.py $COMMON --use_cone 1 --use_res_native 0 --use_ov 1 --use_qk 1 --save_name sB_lor_nores 2>&1 | tee logs/sB_lor_nores.log

echo "STAGEB_MHRON3_DONE" > logs/stageB_mhron3.done
