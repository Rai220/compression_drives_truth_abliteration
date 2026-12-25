# Focused Main Paper Source (`paper/`)

This directory contains the XeLaTeX source, bibliography, figure-generation script, and compiled PDF of the main paper:

- **`main.pdf`** — *When Are Coherent Knowledge Edits Cheaper? Data Structure, Fisher Geometry, and Equal-Cardinality Revision in Language Models* (focused conference paper covering the two-block Sherman--Morrison tangent-cost prediction, `Series S2, S3, S4-1, S5-1, S5-4, S6, S8, S9`, and the MDL-vs-edit-cost boundary `E1, E4`).
- **`main.tex`**, **`format_en.tex`**, **`references.tex`**, **`references.bib`** — Full XeLaTeX source and bibliography.
- **`generate_figures_en.py`** — Deterministically rebuilds all 34 English vector PDF figures in `figures/` (used across `main.pdf` and `../companion/paper_{a,b,c}_*.pdf`) directly from `../anc/` (including sharded `../anc/s8_parts/`) and `../study-{18,19,20}/release/results/`.

See [`../companion/`](../companion/) for Companion Papers A (8B scratch scaling & cross-consequence restoration), B (sparse MoE routing & reasoning-phase subspaces), and C (8B synthetic edit-history diagnostics).

## Building from Source

```bash
python3 -B generate_figures_en.py
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```
