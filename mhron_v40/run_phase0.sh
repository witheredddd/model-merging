#!/usr/bin/env bash
set -euo pipefail

PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v40
mkdir -p logs phase0/experts cache/heads

rm -f logs/phase0.done
trap 'rc=$?; echo "PHASE0_RC=$rc" > /root/autodl-tmp/mhron_v40/logs/phase0.done' EXIT

echo "=== [Phase 0] Pure B5-B12 MLP Training + Gate-G0 + Offline Fingerprints (DTD,Cars,MNIST) ==="
$PY -u phase0_experts_and_audit.py \
  --tasks DTD,Cars,MNIST \
  --out_dir /root/autodl-tmp/mhron_v40/phase0 \
  --steps_map DTD:800,Cars:1500,MNIST:1200 \
  --lr 2e-5 \
  --wd 1e-2 \
  --batch_size 64 \
  --eval_every 200 \
  --n_shared_per_task 1024 \
  --seed 42
