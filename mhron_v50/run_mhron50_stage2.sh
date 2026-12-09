#!/bin/bash
set -e
mkdir -p /root/autodl-tmp/mhron_v50/logs /root/autodl-tmp/mhron_v50/results/figs
rm -f /root/autodl-tmp/mhron_v50/logs/stage2_all.done
trap 'echo "RC=$?" > /root/autodl-tmp/mhron_v50/logs/stage2_all.done' EXIT

cd /root/autodl-tmp/mhron_v50
export PYTHONPATH=/root/autodl-tmp/mhron_v50

{
  echo "=== [1/4] Training 16D Lorentz (lor_16d, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry lorentz --tag lor_16d \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [2/4] Training 16D Euclidean (euc_16d, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry euclidean --tag euc_16d \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [3/4] Training Geometry-Free Crosscoder (nogeom_cc, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry none --tag nogeom_cc \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [4/4] Generating MHRON 5.0 Diagnostic Figures ==="
  /root/miniconda3/bin/python -u plot_mhron50_figs.py --out_dir /root/autodl-tmp/mhron_v50/results
  echo "=== ALL STAGE 2 JOBS COMPLETED SUCCESSFULLY ==="
} > /root/autodl-tmp/mhron_v50/logs/stage2_all.log 2>&1
