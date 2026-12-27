#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf observations recomputed
mkdir -p observations recomputed
tar --zstd -xf p26-observations.tar.zst -C observations
python3 -B analyze26.py --obs observations --out recomputed/results
python3 -B -I -S verify_p26.py
