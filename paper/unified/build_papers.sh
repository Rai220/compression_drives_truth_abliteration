#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# 1. Build public preprint PDF (`main.pdf`) and preserve `main.aux` for page-limit verification
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

if grep -q "Overfull \\\\hbox" main.log; then
  echo "[build_papers.sh ERROR] Overfull \\hbox detected in main.log:" >&2
  grep -n "Overfull \\\\hbox" main.log >&2
  exit 1
fi

# 2. Build double-blind anonymous submission PDF (`main_blind.pdf`) from the exact same source
pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_blind '\def\BLINDBUILD{1}\input{main.tex}' >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_blind '\def\BLINDBUILD{1}\input{main.tex}' >/dev/null

if grep -q "Overfull \\\\hbox" main_blind.log; then
  echo "[build_papers.sh ERROR] Overfull \\hbox detected in main_blind.log:" >&2
  grep -n "Overfull \\\\hbox" main_blind.log >&2
  exit 1
fi

# 3. Clean transient blind auxiliary files while preserving main.aux for page-count assertion
rm -f main_blind.aux main_blind.log main_blind.out

# 4. Run full context-bound numerical, non-shrunk typography, font, page-limit, double-blind, and mutation-trap verifier
python3 -I -S verify_unified_paper.py --self-test-mutations "$@"
