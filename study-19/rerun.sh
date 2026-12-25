#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-python3}"
"$PY" -B analyze19.py
"$PY" -I -S verify_p19.py
"$PY" -B figures19.py
"$PY" -B register19.py
