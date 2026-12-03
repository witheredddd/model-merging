#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/hrpen_v1
export PATH="/root/miniconda3/bin:$PATH"
/root/miniconda3/bin/python -u train_hrpen.py --mode joint4 --geometry lorentz --steps 1500 --eval_every 500 --log_every 50 --snap_every 250 --init_scale_s 0.30 --seed 42 --save_name joint4_hrpen_lor > logs/joint4_hrpen_lor.log 2>&1
/root/miniconda3/bin/python -u train_hrpen.py --mode joint4 --geometry euclidean --steps 1500 --eval_every 500 --log_every 50 --snap_every 250 --init_scale_s 0.30 --seed 42 --save_name joint4_hrpen_euc > logs/joint4_hrpen_euc.log 2>&1
echo "ALL_DONE" > logs/joint4_queue.done
