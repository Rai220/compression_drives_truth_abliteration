#!/usr/bin/env bash
# Offline re-aggregation, stdlib verification, and figure generation for Series P18.
# For full GPU execution (requires CUDA BF16 + 80 GB VRAM for Qwen4-35B-A3B in E5/E6/E9/E10):
#   for s in e1_mdl_study.py e2_lie_study.py e3_scale_moe_study.py e4_qwen3_mdl_worldshift.py \
#            e5_qwen4_crossover_rename.py e6_qwen4_moe_concise.py e7_belief_coercion_study.py \
#            e8_qwen3_dissonance_rebound.py e9_qwen4_reader_surgery_coercion.py e10_moe_expert_beliefs.py; do
#     "$PY" -B "$s" --phase dev && "$PY" -B "$s" --phase main
#   done
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ -d "observations" ]; then
  "$PY" -B analyze18.py --out-dir recomputed/results
fi
"$PY" -B -I -S verify_p18.py
"$PY" -B figures18.py
