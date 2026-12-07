#!/usr/bin/env bash
set -euo pipefail
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v3
mkdir -p logs results checkpoints figs

COMMON="--mode joint4 --num_quad 128 --steps 1500 --eval_every 250 --log_every 50 --seed 42"

$PY -u train_mhron3.py $COMMON --geometry lorentz   --use_cone 1 --use_res_native 1 --use_ov 1 --use_qk 1 --save_name j4_lor_full    2>&1 | tee logs/j4_lor_full.log
$PY -u train_mhron3.py $COMMON --geometry euclidean --use_cone 1 --use_res_native 1 --use_ov 1 --use_qk 1 --save_name j4_euc_full    2>&1 | tee logs/j4_euc_full.log
$PY -u train_mhron3.py $COMMON --geometry lorentz   --use_cone 0 --use_res_native 1 --use_ov 1 --use_qk 1 --save_name j4_lor_nocone  2>&1 | tee logs/j4_lor_nocone.log
$PY -u train_mhron3.py $COMMON --geometry lorentz   --use_cone 1 --use_res_native 1 --use_ov 1 --use_qk 0 --save_name j4_lor_noqk    2>&1 | tee logs/j4_lor_noqk.log
$PY -u train_mhron3.py $COMMON --geometry lorentz   --use_cone 1 --use_res_native 1 --use_ov 0 --use_qk 1 --save_name j4_lor_noov    2>&1 | tee logs/j4_lor_noov.log
$PY -u train_mhron3.py $COMMON --geometry lorentz   --use_cone 1 --use_res_native 0 --use_ov 1 --use_qk 1 --save_name j4_lor_nores   2>&1 | tee logs/j4_lor_nores.log

echo "STAGEC_MHRON3_DONE" > logs/stageC_mhron3.done

for tag in j4_lor_full j4_euc_full j4_lor_nocone j4_lor_noqk j4_lor_noov j4_lor_nores; do
    $PY -u eval_and_ec_mhron3.py --ckpt "checkpoints/${tag}_best.pt" --save_prefix "$tag" 2>&1 | tee "logs/${tag}_stageD.log"
done

$PY -u plot_mhron3_hierarchy.py --ckpt checkpoints/j4_lor_full_best.pt --train_json results/j4_lor_full_train.json --stageD_json results/j4_lor_full_stageD.json --results_dir results --out_dir figs 2>&1 | tee logs/plot_mhron3.log
echo "STAGED_MHRON3_DONE" > logs/stageD_mhron3.done
