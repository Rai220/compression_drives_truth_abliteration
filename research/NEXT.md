# Live Execution State & Deterministic Resume Guide (`NEXT.md`)

- **Updated:** 2026-12-28T16:08:00Z
- **Branch:** `unified-censorship-icml2027` (branched from `0cac18950d98967ae9464f5b000a10aecc86f79a`; `main` untouched; no unapproved commits or pushes)
- **Status:** **ALL CONFIRMATORY GPU WAVES, CPU AGGREGATIONS, UNIFIED ICML 2027 PUBLIC & DOUBLE-BLIND PDFS, AND `25/25` ZERO-DEPENDENCY VERIFIERS COMPLETED.**
- **Completed Deliverables:**
  1. **Cluster Execution & Hygiene:** `94` tracked GPU jobs in `research/RUNS.jsonl` (`84` succeeded confirmatory/pilot/dev runs, `10` logged pre-lock/pre-step-0 technical failures, `26.19` measured H100 GPU-hours on `4 x NVIDIA H100 80GB` GPUs); compute node verified returned to `paused`.
  2. **Series `P27` (`E38`, `study-27/`):** `72` confirmatory twin-history worlds across `7` cohorts (`Qwen3-4B`, `Meta-Llama-3.1-8B`, `Gemma-3-4B-IT` held-out lexicon, `Pythia-1.4B` merged `LoRA` & full `AdamW`) verified by `study-27/verify_p27.py` and isolated clean-room oracle `study-29/e45_independent_oracle.py` (`max |diff| = 1.11e-16`).
  3. **Series `P28` (`E39–E40`, `study-28/`):** `80` `E39` intervention runs across 5 lines $\times$ 2 families + `24` `E40` worlds (`216` `Qwen3-4B` training facts + `216` `Gemma-3-4B-IT` held-out facts with pre-outcome lock `study-28/release/locked_heldout_family_predictions.json`, `SHA-256: 31556c732ee0bc5c678d3c57d1bae8a20c2e51d3a8a5b351270d15bcd81ba71a`), verified by `study-28/verify_p28.py`.
  4. **Series `P29` (`E41–E45`, `study-29/`):** `E41-A` paired copy-vs.-memory, `E41-B` equal-FLOP Dense vs. Top-2 16-MoE 6-arm selectivity (100% frozen tensors SHA-256 verified), `E42` 6-field whole-biography coexistence, `E43` 4-tier matched-$K_{\mathrm{dep}}$ provenance audit, `E44-A` causal real-fact suppression, `E44-B` 8-model `EN/RU/ZH` 20-pair observational audit, and `E45` clean-room parity, verified by `study-29/verify_p29.py`.
  5. **Unified ICML 2027 Manuscript (`paper/unified/`):** Both `paper/unified/main.pdf` (public preprint) and `paper/unified/main_blind.pdf` (anonymous double-blind submission) compiled (`8`-page main body, `20` total pages, `0` `Overfull \hbox`, `100%` Type-1 fonts, `71` bound assertions + `6/6` mutation traps in `verify_unified_paper.py`).
- **One-Command Verification (from repository root):**
  ```bash
  python3 -I -S verify_all.py
  ```
