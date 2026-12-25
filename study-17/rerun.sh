# Recompute tables after unpacking the observation files. No network calls.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$PWD/mpl
py="${PYTHON:-python3}"
sha256sum --quiet --check records.sha256
"$py" analyze_induce.py pilot_a.json p17_induce_dev_a
"$py" analyze_induce.py pilot_b.json p17_induce_dev_b
"$py" analyze_induce.py induction.json p17_induce_{small,medium,big,repeat}_a
"$py" analyze_controls.py switch switch.json p17_switch_{dev,small,medium,big,repeat}_a
"$py" analyze_controls.py silent silent.json p17_silent_{dev,small,medium,big}_a
"$py" analyze_scale.py scale_dev.json p17_scale_dev_a
"$py" analyze_scale.py tempo_dev.json p17_tempo_dev_a
"$py" analyze_scale.py scale.json p17_scale_{small,medium,big0,big1,big2}_a
"$py" analyze_scale.py tempo.json p17_tempo_small_b p17_tempo_{medium,big0,big1,big2}_a
"$py" compare_scale.py
"$py" analyze_lie.py p17_lie_dev_a --out lie_dev
"$py" analyze_lie.py p17_lie_main_a --dev p17_lie_dev_a --out lie_main
"$py" analyze_timing.py p17_timing_dev_b --out timing_dev2
"$py" analyze_timing.py p17_timing_main_a --dev p17_timing_dev_b --out timing_main2
"$py" analyze_origin.py p17_origin_dev_a --out origin_dev
"$py" analyze_origin.py p17_origin_main_a --dev p17_origin_dev_a --out origin_main
"$py" analyze_aligned.py p17_aligned_dev_a --out aligned_dev
"$py" analyze_aligned.py p17_aligned_main_a --dev p17_aligned_dev_a --out aligned_main
"$py" assemble17.py
"$py" audit17.py
"$py" figures17.py
"$py" register17.py
