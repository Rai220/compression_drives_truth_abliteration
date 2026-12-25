#!/usr/bin/env bash
# Offline re-aggregation from p19-observations.tar.zst, stdlib verification, and figure generation.
# For full scratch 4B GPU training (requires 2x 80 GB H100 NVLink GPUs per worker):
#   "$PY" -B e11_4b_scale_complexity.py --phase dev && "$PY" -B e11_4b_scale_complexity.py --phase main
#   "$PY" -B e12_4b_moe_pretrain_genesis.py --phase dev && "$PY" -B e12_4b_moe_pretrain_genesis.py --phase main
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -B analyze19.py --out-dir recomputed/results
"$PY" -B -I -S verify_p19.py
"$PY" -B figures19.py
