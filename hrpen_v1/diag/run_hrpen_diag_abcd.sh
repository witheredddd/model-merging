#!/bin/bash
set -e
cd /root/autodl-tmp/hrpen_v1
export PYTHONPATH=/root/autodl-tmp/hrpen_v1
rm -f logs/diag_abcd.done
/root/miniconda3/bin/python -u diag/diag_expC_expA.py > logs/diag_expC_expA.log 2>&1
/root/miniconda3/bin/python -u diag/diag_expB_oracle.py > logs/diag_expB_oracle.log 2>&1
/root/miniconda3/bin/python -u diag/diag_expD_coupling.py > logs/diag_expD_coupling.log 2>&1
echo "ALL_DIAG_ABCD_DONE" > logs/diag_abcd.done
