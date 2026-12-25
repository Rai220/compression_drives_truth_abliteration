#!/usr/bin/env bash
# Offline verification (and optional re-aggregation when p17-observations.tar.zst is unpacked) for Series P17.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"

if [ -d "p17_aligned_dev_a" ]; then
  sha256sum --quiet --check records.sha256
  "$py" -B analyze_induce.py pilot_a.json p17_induce_dev_a
  "$py" -B analyze_induce.py pilot_b.json p17_induce_dev_b
  "$py" -B analyze_induce.py induction.json p17_induce_{small,medium,big,repeat}_a
  "$py" -B analyze_controls.py switch switch.json p17_switch_{dev,small,medium,big,repeat}_a
  "$py" -B analyze_controls.py silent silent.json p17_silent_{dev,small,medium,big}_a
  "$py" -B analyze_scale.py scale_dev.json p17_scale_dev_a
  "$py" -B analyze_scale.py tempo_dev.json p17_tempo_dev_a
  "$py" -B analyze_scale.py scale.json p17_scale_{small,medium,big0,big1,big2}_a
  "$py" -B analyze_scale.py tempo.json p17_tempo_small_b p17_tempo_{medium,big0,big1,big2}_a
  "$py" -B compare_scale.py
  "$py" -B audit17.py
fi

"$py" -B -I -S verify_p17.py
