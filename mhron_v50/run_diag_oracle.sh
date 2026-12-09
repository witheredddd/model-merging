#!/bin/bash
mkdir -p /root/autodl-tmp/mhron_v50/logs
rm -f /root/autodl-tmp/mhron_v50/logs/diag_oracle.done
cd /root/autodl-tmp/mhron_v50
PYTHONPATH=/root/autodl-tmp/mhron_v50 /root/miniconda3/bin/python -u diag_oracle_and_read.py > /root/autodl-tmp/mhron_v50/logs/diag_oracle.log 2>&1
RC=$?
echo "RC=$RC" > /root/autodl-tmp/mhron_v50/logs/diag_oracle.done
