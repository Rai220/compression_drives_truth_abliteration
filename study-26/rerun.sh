#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf observations logs recomputed
tar --zstd -xf p26-observations.tar.zst
mkdir -p recomputed/results
python3 -B analyze26.py --obs observations --logs logs --out recomputed/results
python3 -B -I -S verify_p26.py
rm -rf observations logs recomputed
