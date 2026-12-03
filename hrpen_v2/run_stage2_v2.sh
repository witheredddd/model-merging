#!/bin/bash
set -e
cd /root/autodl-tmp/hrpen_v2
rm -f logs/stage2_v2.done
/root/miniconda3/bin/python -u train_v2.py --mode joint4 --geometry lorentz --use_native_stream 1 --nat_init_scale 10.0 --steps 1500 --eval_every 500 --log_every 50 --diag_every 250 --seed 42 --save_name joint4_v2_lor > logs/joint4_v2_lor.log 2>&1
/root/miniconda3/bin/python -u train_v2.py --mode joint4 --geometry euclidean --use_native_stream 1 --nat_init_scale 10.0 --steps 1500 --eval_every 500 --log_every 50 --diag_every 250 --seed 42 --save_name joint4_v2_euc > logs/joint4_v2_euc.log 2>&1
/root/miniconda3/bin/python -u analyze_v2.py --stage stage2 > logs/analyze_stage2_v2.log 2>&1
echo "STAGE2_V2_DONE" > logs/stage2_v2.done
