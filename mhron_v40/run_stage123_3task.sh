#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/root/autodl-tmp/mhron_v40
mkdir -p "$ROOT/logs" "$ROOT/runs/lor_16d" "$ROOT/runs/euc_16d"
trap 'echo "STAGE123_RC=$?" > /root/autodl-tmp/mhron_v40/logs/stage123.done' EXIT

echo "=== [1/4] Training 16D Lorentz MHRON-CLT ==="
/root/miniconda3/bin/python -u "$ROOT/train_mhron_clt_3task.py" \
  --geometry lorentz \
  --save_dir "$ROOT/runs/lor_16d" \
  --phase0_dir "$ROOT/phase0" \
  --steps 1500 \
  --stage1_steps 300 \
  --bs_focus 16 \
  --bs_shared 24

echo "=== [2/4] Evaluating 16D Lorentz Stage 3-Lite & Gates G1,G3,G4,G5 ==="
/root/miniconda3/bin/python -u "$ROOT/eval_stage3_lite.py" \
  --run_dir "$ROOT/runs/lor_16d" \
  --phase0_dir "$ROOT/phase0" \
  --beta_conf 0.5

echo "=== [3/4] Training 16D Euclidean Control ==="
/root/miniconda3/bin/python -u "$ROOT/train_mhron_clt_3task.py" \
  --geometry euclidean \
  --save_dir "$ROOT/runs/euc_16d" \
  --phase0_dir "$ROOT/phase0" \
  --steps 1500 \
  --stage1_steps 300 \
  --bs_focus 16 \
  --bs_shared 24

echo "=== [4/4] Evaluating 16D Euclidean Control Stage 3-Lite ==="
/root/miniconda3/bin/python -u "$ROOT/eval_stage3_lite.py" \
  --run_dir "$ROOT/runs/euc_16d" \
  --phase0_dir "$ROOT/phase0" \
  --beta_conf 0.5

echo "=== ALL STAGE 1-3 RUNS COMPLETE ==="
