#!/bin/bash
set -e
cd /root/autodl-tmp/hrpen_v2_1
mkdir -p logs results checkpoints
rm -f logs/stage1_v21.done
PY=/root/miniconda3/bin/python

$PY -u train_v2_1.py --mode single_svhn --geometry lorentz   --num_points 4 --use_spatial_contrast 1 --nat_init_scale 10.0 --use_checkpoint 0 --save_name s1_svhn_v21_lor           2>&1 | tee logs/s1_svhn_v21_lor.log
$PY -u train_v2_1.py --mode single_svhn --geometry euclidean --num_points 4 --use_spatial_contrast 1 --nat_init_scale 10.0 --use_checkpoint 0 --save_name s1_svhn_v21_euc           2>&1 | tee logs/s1_svhn_v21_euc.log
$PY -u train_v2_1.py --mode single_svhn --geometry lorentz   --num_points 1 --use_spatial_contrast 1 --nat_init_scale 10.0 --use_checkpoint 0 --save_name s1_svhn_v21_lor_1pt       2>&1 | tee logs/s1_svhn_v21_lor_1pt.log
$PY -u train_v2_1.py --mode single_svhn --geometry lorentz   --num_points 4 --use_spatial_contrast 0 --nat_init_scale 10.0 --use_checkpoint 0 --save_name s1_svhn_v21_lor_nocontrast 2>&1 | tee logs/s1_svhn_v21_lor_nocontrast.log

$PY -u analyze_v2_1.py --stage stage1 2>&1 | tee logs/analyze_stage1_v21.log
echo "STAGE1_V21_DONE" > logs/stage1_v21.done
