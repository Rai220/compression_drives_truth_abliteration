#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-python3}"
"$PY" -B analyze20.py
"$PY" -I -S verify_p20.py
"$PY" -B figures20.py
"$PY" -B register20.py
