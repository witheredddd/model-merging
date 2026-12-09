#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/root/autodl-tmp/mhron_v40
mkdir -p "$ROOT/logs" "$ROOT/runs/lor_16d"
trap 'echo "LOR_STRUCT_RC=$?" > /root/autodl-tmp/mhron_v40/logs/lor_struct.done' EXIT

echo "=== [1/2] Training Single 16D Lorentz MHRON-CLT (Structure Only) ==="
/root/miniconda3/bin/python -u "$ROOT/train_mhron_clt_3task.py" \
  --geometry lorentz \
  --save_dir "$ROOT/runs/lor_16d" \
  --phase0_dir "$ROOT/phase0" \
  --steps 1500 \
  --stage1_steps 300 \
  --bs_focus 16 \
  --bs_shared 36

echo "=== [2/2] Running 4-Ledger Structure Audit & Gates G1-G4 (Skip G5) ==="
/root/miniconda3/bin/python -u "$ROOT/eval_stage3_lite.py" \
  --run_dir "$ROOT/runs/lor_16d" \
  --phase0_dir "$ROOT/phase0" \
  --skip_g5

echo "=== LORENTZ 16D STRUCTURE AUDIT COMPLETE ==="
