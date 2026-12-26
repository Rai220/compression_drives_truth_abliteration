#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf observations logs recomputed
tar --zstd -xf p23-observations.tar.zst
mkdir -p recomputed/results
python3 -B analyze23.py --obs-dir observations --logs-dir logs --out-dir recomputed/results
python3 -B -I -S verify_p23.py
rm -rf observations logs recomputed
