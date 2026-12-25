# Unified Monograph Source (`paper/`)

This directory contains the LaTeX source, figure-generation script, and compiled PDF of the unified monograph:

- **`main.pdf`** — Compiled unified monograph covering Series `S1–S11`, `P17`, and `E1–E15` (33 vector PDF figures, 8 tables).
- **`main.tex`**, **`format_en.tex`**, **`sec1_foundations.tex` .. `sec8_synthesis.tex`**, **`references.tex`** — Full XeLaTeX source.
- **`generate_figures_en.py`** — Rebuilds all 33 vector PDF charts in `figures/` directly from `../anc/` and `../study-{18,19,20}/release/results/`.

## Building from Source

```bash
python3 generate_figures_en.py
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```
