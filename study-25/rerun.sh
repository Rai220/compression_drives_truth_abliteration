#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf observations logs recomputed
tar --zstd -xf p25-observations.tar.zst
mkdir -p recomputed/results
python3 -B analyze25.py --obs observations --logs logs --out recomputed/results
python3 -B -I -S verify_p25.py
rm -rf observations logs recomputed
