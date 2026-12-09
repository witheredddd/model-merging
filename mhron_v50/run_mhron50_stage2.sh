#!/bin/bash
set -e
mkdir -p /root/autodl-tmp/mhron_v50/logs /root/autodl-tmp/mhron_v50/results/figs
rm -f /root/autodl-tmp/mhron_v50/logs/stage2_all.done
trap 'echo "RC=$?" > /root/autodl-tmp/mhron_v50/logs/stage2_all.done' EXIT

cd /root/autodl-tmp/mhron_v50
export PYTHONPATH=/root/autodl-tmp/mhron_v50

{
  echo "=== [1/5] Training 16D Lorentz (lor_16d, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry lorentz --tag lor_16d \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [2/5] Training 16D Euclidean (euc_16d, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry euclidean --tag euc_16d \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [3/5] Training Geometry-Free Crosscoder (nogeom_cc, fair STE+Hard Entmax, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry none --tag nogeom_cc \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [4/5] Training Random Equal-Capacity Partition Baseline (rand_part, 1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry random_partition --tag rand_part \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --K_init 32 --q_init 16 --k_frac 0.20 --tau 0.08 --steps 1500

  echo "=== [5/5] Generating MHRON 5.0 Diagnostic Figures ==="
  /root/miniconda3/bin/python -u plot_mhron50_figs.py --out_dir /root/autodl-tmp/mhron_v50/results
  echo "=== ALL STAGE 2 JOBS COMPLETED SUCCESSFULLY ==="
} > /root/autodl-tmp/mhron_v50/logs/stage2_all.log 2>&1
