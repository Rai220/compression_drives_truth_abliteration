#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -I -S verify_p27.py
