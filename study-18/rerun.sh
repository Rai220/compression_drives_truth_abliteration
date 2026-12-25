#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-python3}"
"$PY" -B analyze18.py
"$PY" -I -S verify_p18.py
"$PY" -B figures18.py
"$PY" -B register18.py
