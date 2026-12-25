#!/usr/bin/env bash
# Offline re-aggregation from p20-observations.tar.zst, stdlib verification, and figure generation.
# For full scratch 8B GPU training & forensic audits (requires 2x 80 GB H100 NVLink GPUs per worker):
#   "$PY" -B e13_8b_dense_chinchilla.py --phase dev && "$PY" -B e13_8b_dense_chinchilla.py --phase main
#   "$PY" -B e14_8b_128moe_multipolar.py --phase dev && "$PY" -B e14_8b_128moe_multipolar.py --phase main
#   "$PY" -B e15_8b_forensic_censorship.py --phase dev && "$PY" -B e15_8b_forensic_censorship.py --phase main
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -B analyze20.py --out-dir recomputed/results
"$PY" -B -I -S verify_p20.py
"$PY" -B figures20.py
