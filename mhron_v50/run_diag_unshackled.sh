#!/bin/bash
set -e
mkdir -p /root/autodl-tmp/mhron_v50/logs /root/autodl-tmp/mhron_v50/results_diag_unshackled
rm -f /root/autodl-tmp/mhron_v50/logs/diag_unshackled.done
trap 'echo "RC=$?" > /root/autodl-tmp/mhron_v50/logs/diag_unshackled.done' EXIT

cd /root/autodl-tmp/mhron_v50
export PYTHONPATH=/root/autodl-tmp/mhron_v50

{
  echo "=== [1/2] Training 16D Lorentz Unshackled 64x32 Diagnostic (1500 steps) ==="
  /root/miniconda3/bin/python -u train_mhron50_stage2.py \
    --geometry lorentz --tag lor_16d_unshackled_64x32 \
    --read_mode C_inv_ln2_ortho --write_mode ortho \
    --free_geometry --rho_max 1.50 \
    --K_max 64 --K_init 64 --q_max 32 --q_init 32 \
    --no_sparsity --struct_every 0 \
    --lambda_hier 0.0 --lambda_sparse 0.0 \
    --lambda_local 0.50 --n_samp_local 64 \
    --tau 0.08 --steps 1500 \
    --out_dir /root/autodl-tmp/mhron_v50/results_diag_unshackled

  echo "=== [2/2] Running Forensic Diagnosis on lor_16d_unshackled_64x32 ==="
  /root/miniconda3/bin/python -u diag_v50_bottlenecks.py \
    --ckpts /root/autodl-tmp/mhron_v50/results_diag_unshackled/lor_16d_unshackled_64x32_checkpoint.pt \
    --out /root/autodl-tmp/mhron_v50/results_diag_unshackled/v50_forensic_unshackled_64x32.json \
    --skip_fp_audit
  echo "=== UNSHACKLED 64x32 DIAGNOSTIC COMPLETED SUCCESSFULLY ==="
} > /root/autodl-tmp/mhron_v50/logs/diag_unshackled.log 2>&1
