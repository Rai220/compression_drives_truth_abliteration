#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf observations logs recomputed
tar --zstd -xf p24-observations.tar.zst
mkdir -p recomputed/results recomputed/results_audited
python3 -B analyze24.py --obs-dir observations --logs-dir logs --out-dir recomputed/results
python3 -B test_reanalyze24_audit.py
python3 -B reanalyze24_audit.py --tar p24-observations.tar.zst --out-dir recomputed/results_audited
python3 -B -I -S verify_p24.py
rm -rf observations logs recomputed
