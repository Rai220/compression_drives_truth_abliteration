#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# 1. Build public preprint PDF (`main.pdf`) and preserve `main.aux` for page-limit verification
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null

# 2. Build double-blind anonymous submission PDF (`main_blind.pdf`) from the exact same source
pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_blind '\def\BLINDBUILD{1}\input{main.tex}' >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error -jobname=main_blind '\def\BLINDBUILD{1}\input{main.tex}' >/dev/null

# 3. Clean transient blind auxiliary files while preserving main.aux for page-count assertion
rm -f main_blind.aux main_blind.log main_blind.out

# 4. Run full context-bound numerical, font, page-limit, double-blind, and mutation-trap verifier
python3 -I -S verify_unified_paper.py --self-test-mutations
