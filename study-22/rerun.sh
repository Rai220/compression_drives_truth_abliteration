#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_UNPACK="$(mktemp -d)"
trap 'rm -rf "$TMP_UNPACK" "$HERE/recomputed"' EXIT

tar --zstd -xf "$HERE/p22-observations.tar.zst" -C "$TMP_UNPACK"
python3 "$HERE/analyze22.py" --obs-dir "$TMP_UNPACK/observations" --logs-dir "$TMP_UNPACK/logs" --out-dir "$HERE/recomputed/results"
python3 -I -S "$HERE/verify_p22.py"
