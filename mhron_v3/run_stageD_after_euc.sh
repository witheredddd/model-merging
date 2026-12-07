#!/usr/bin/env bash
set -euo pipefail
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/mhron_v3
export PYTHONPATH=/root/autodl-tmp/merging-fr:/root/autodl-tmp/mhron_v3
EUC_PID="$1"
while kill -0 "$EUC_PID" 2>/dev/null; do sleep 30; done
test -f results/j4_euc_full_train.json
test -f checkpoints/j4_euc_full_last.pt
echo "STAGEC_MHRON3_DONE (j4_lor_full + j4_euc_full only; nocone/noqk/noov/nores skipped by user decision)" > logs/stageC_mhron3.done
if [ ! -f results/j4_lor_full_stageD.json ] && grep -q "STAGE_D_DONE j4_lor_full_lastsmoke" logs/j4_lor_full_lastsmoke_stageD.log 2>/dev/null; then
  cp results/j4_lor_full_lastsmoke_stageD.json results/j4_lor_full_stageD.json
  cp logs/j4_lor_full_lastsmoke_stageD.log logs/j4_lor_full_stageD.log
  cp checkpoints/j4_lor_full_lastsmoke_locked_static_deltas.pt checkpoints/j4_lor_full_locked_static_deltas.pt
  echo "PROMOTED lastsmoke -> j4_lor_full Stage D"
fi
if [ ! -f results/j4_lor_full_stageD.json ]; then
  $PY -u eval_and_ec_mhron3.py --ckpt checkpoints/j4_lor_full_best.pt --save_prefix j4_lor_full 2>&1 | tee logs/j4_lor_full_stageD.log
fi
$PY -u eval_and_ec_mhron3.py --ckpt checkpoints/j4_euc_full_best.pt --save_prefix j4_euc_full 2>&1 | tee logs/j4_euc_full_stageD.log
$PY -u hierarchy_metrics_mhron3.py --tags j4_lor_full j4_euc_full --out results/hierarchy_metrics.json 2>&1 | tee logs/hierarchy_metrics.log
$PY -u plot_mhron3_hierarchy.py --ckpt checkpoints/j4_lor_full_best.pt --train_json results/j4_lor_full_train.json --stageD_json results/j4_lor_full_stageD.json --results_dir results --out_dir figs 2>&1 | tee logs/plot_mhron3.log
echo "STAGED_MHRON3_DONE" > logs/stageD_mhron3.done
