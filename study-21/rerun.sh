#!/usr/bin/env bash
# Offline re-aggregation from p21-observations.tar.zst, release==recomputed parity check, and figure generation.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -B analyze21.py --out-dir recomputed/results
"$PY" -B -I -S verify_p21.py
"$PY" -B figures21.py
