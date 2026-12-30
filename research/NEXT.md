# Live Execution State & Deterministic Resume Guide (`NEXT.md`)

- **Updated:** 2026-12-30T11:30:00Z
- **Branch:** `main` (includes `P27–P33`, `E38–E62`, external GitHub pre-registrations `ae06a13f`, `f29386be`, & `30cd4541`, post-audit `study-32/release_audited/` + 10-trap test suite, clean-room oracles `E45`, `E50`, `E54`, `E58`, & `E62`, and `30/30` zero-dependency verifiers)
- **Status:** **ALL CONFIRMATORY GPU WAVES (`P27–P33`, `E38–E62`), EXTERNAL PRE-REGISTRATIONS (`ae06a13f`, `f29386be`, `30cd4541`), POST-AUDIT `P32` PACKAGE (`AUDIT_CHANGELOG.md`, `10/10` ADVERSARIAL TRAPS), CLEAN-ROOM ORACLES (`E45`, `E50`, `E54`, `E58`, `E62`), UNIFIED ICML 2027 PUBLIC & DOUBLE-BLIND PDFS (`<= 8/8` PAGES, `0` SHRUNK TABLES, `0` OVERFULL HBOX), AND `30/30` ZERO-DEPENDENCY VERIFIERS COMPLETED.**
- **Completed Deliverables:**
  1. **Cluster Execution & Hygiene:** `242` tracked GPU jobs in `research/RUNS.jsonl` (`231` succeeded runs across `P27–P33` including `26/26` confirmatory `P33` jobs with `0` confirmatory failures, plus `11` logged pre-lock `dev`/pilot technical failures on `4 x NVIDIA H100 80GB` GPUs); compute node verified returned to `paused`.
  2. **Series `P27–P31` (`E38–E54`, `study-27/`..`study-31/`):** Verified unmodified by `verify_p27.py`..`verify_p31.py` and clean-room oracles `E45`, `E50`, `E54`.
  3. **Series `P32` (`E55–E58`, `study-32/`, pre-registered at `f29386be`, lock `1fa2755076d4`) + Post-Audit Package (`study-32/release_audited/`, `AUDIT_CHANGELOG.md`, `test_reanalyze32_audit.py`):**
     - Audited `Gemma-3-4B-IT` `public_profiles` manifest fix (`17/128 -> 118/128` local vs. `2/128 -> 0/128` [`127/128` `Profile(C)`] full-graph, verified against primary GPU batch SHA-256 digests with `0` changes to raw model outputs or $S$), unrounded Holm $p$-values, `U` 1,000-draw random-reorientation calibration, simultaneous Bonferroni-5 Fano bounds, primary `U/Gamma/Open/logp` exports, and `10/10` adversarial tests.
     - Exploratory `P1` post-hoc re-analysis (`p32_exploratory_p1_audit.json`, `p32_e55_fact_level_exact_return.csv`): `consequences_only - neutral_unlinked` composite win in `31/32` worlds (`1` tie `w55_g03`; `+0.411, +0.526, +0.281`) and within-world query-form reversal `+0.677/+0.789/+0.434` (`32/32 > 0`); `118/128` linked facts identical in `C` across all 6 forms after `sub_c_full_graph` with **`70/128` (`46/96` excl. `Gemma`, `30` verbatim)** returning both twins to own across all 6 forms under `topic_g0` vs. **`13/128`** under `topic_g4_subc`; `E56` dose-bracket diagnostics & `E57` direct `Gamma-C` vs. `Gamma-R` contrast.
  4. **Series `P33` (`E59–E62`, `study-33/`, externally pre-registered at `30cd4541`, lock `881c116f8bc6`, `60` fresh `os.urandom` confirmatory worlds sized from independent `14`-world `dev_p33` pilot):**
     - `E61` Stage-2 frozen `sub_c_full_graph` 2-attribute prefix-clamping sensitivity: neutral-prefix $\Delta\log p = +3.41/+2.81/+3.38$ nats (`own_profile` `+6.37/+7.81/+5.84`).
     - `E59` (`36` core worlds): `rehearsed_g0` $G\land H = 0.578/0.349/0.521$ vs. 5-triple reserve-rotated `heldout_triple_g0` `0.000/0.000/0.000` (`H33_primary` `+0.578/+0.349/+0.521`) and `separated_fields_g0` (`0/384` composite strings) $S_{\mathrm{all6}} = +0.811/+0.713/+0.694$ ($G\land H = 0.552/0.234/0.094$).
     - `E60` (`24 == 24 == 24 == 24` exposures, `36` core + `24` 8-triple disjoint worlds): `gamma_c_same_vocab_g4` `0.078/0.078/0.057` (`H33_sec_3` Confirmed across all 3 families) vs. `[ECHO]` `0.542/0.375/0.536` and disjoint-vocab `Gamma-C` (`H33_sec_4` `-0.010/+0.016`).
     - `E62` zero-import clean-room oracle (`study-33/e62_cleanroom_p33_oracle.py`): `80,640` raw responses verified with `0` mismatches (`0` `match_other_old`), verified by `study-33/verify_p33.py`.
  5. **Unified ICML 2027 Manuscript (`paper/unified/`):** `main.pdf` & `main_blind.pdf` compiled (`<= 8/8`-page main body, `0` `Overfull \hbox`, `0` `\resizebox` shrunk main-body tables, `100%` Type-1 fonts, `119` context-bound & `17` `claims.csv` assertions, `6/6` mutation traps in `verify_unified_paper.py`).
- **One-Command Verification (from repository root):**
  ```bash
  python3 -I -S verify_all.py
  ```
