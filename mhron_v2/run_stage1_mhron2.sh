#!/usr/bin/env bash
set -e
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v2
mkdir -p logs results checkpoints

$PY -u train_mhron2.py --mode single_svhn --geometry lorentz   --use_cone 1 --use_qk 1 --use_ov 1 --use_res_routing 1 --save_name s1_mhron2_lor    2>&1 | tee logs/s1_mhron2_lor.log
$PY -u train_mhron2.py --mode single_svhn --geometry euclidean --use_cone 1 --use_qk 1 --use_ov 1 --use_res_routing 1 --save_name s1_mhron2_euc    2>&1 | tee logs/s1_mhron2_euc.log
$PY -u train_mhron2.py --mode single_svhn --geometry lorentz   --use_cone 0 --use_hier_loss 0 --use_qk 1 --use_ov 1 --use_res_routing 1 --save_name s1_mhron2_nocone 2>&1 | tee logs/s1_mhron2_nocone.log
$PY -u train_mhron2.py --mode single_svhn --geometry lorentz   --use_cone 1 --use_qk 0 --use_ov 1 --use_res_routing 1 --save_name s1_mhron2_noqk   2>&1 | tee logs/s1_mhron2_noqk.log
$PY -u train_mhron2.py --mode single_svhn --geometry lorentz   --use_cone 1 --use_qk 1 --use_ov 0 --use_res_routing 1 --save_name s1_mhron2_noov   2>&1 | tee logs/s1_mhron2_noov.log
$PY -u train_mhron2.py --mode single_svhn --geometry lorentz   --use_cone 1 --use_qk 1 --use_ov 1 --use_res_routing 0 --save_name s1_mhron2_nores  2>&1 | tee logs/s1_mhron2_nores.log

$PY -u analyze_mhron2.py --stage stage1 2>&1 | tee logs/analyze_stage1_mhron2.log
echo "STAGE1_MHRON2_DONE" > logs/stage1_mhron2.done
