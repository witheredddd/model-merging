#!/bin/bash
set -e
cd /root/autodl-tmp/hrpen_v2
rm -f logs/stage1_v2.done
/root/miniconda3/bin/python -u train_v2.py --mode single_svhn --geometry lorentz --use_native_stream 1 --steps 1000 --eval_every 200 --log_every 50 --diag_every 200 --seed 42 --save_name stage1_svhn_lor_full > logs/stage1_svhn_lor_full.log 2>&1
/root/miniconda3/bin/python -u train_v2.py --mode single_svhn --geometry lorentz --use_native_stream 0 --steps 1000 --eval_every 200 --log_every 50 --diag_every 200 --seed 42 --save_name stage1_svhn_lor_nonative > logs/stage1_svhn_lor_nonative.log 2>&1
/root/miniconda3/bin/python -u analyze_v2.py --stage stage1 > logs/analyze_stage1_v2.log 2>&1
echo "STAGE1_V2_DONE" > logs/stage1_v2.done
