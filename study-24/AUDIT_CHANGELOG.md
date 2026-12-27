# Series P24 Post-Audit Changelog (`Audit 07ec75f`)

**Audited Commit:** `07ec75fdf25d9733bfbc7e425a0b4985bcfb24ff`  
**Immutable Pre-GPU Protocol Lock Commit:** `ccdcdd6642c71c49bd3bf7ed8bb08f096e36adde`

Per rigorous reproducibility practice, **none** of the 8 pre-registered files in `PROTOCOL_LOCK.json`, the raw archive `p24-observations.tar.zst`, or the original pre-registered aggregates in `release/results/*.json` (including `release/results/hypothesis_hierarchy.json`) have been overwritten. Instead:
1. `analyze24.py` continues to reproduce `release/results/*.json` bit-for-bit from `p24-observations.tar.zst`.
2. `reanalyze24_audit.py` (covered by unit tests in `test_reanalyze24_audit.py` and verified by `verify_p24.py` + `rerun.sh`) computes the corrected tables side-by-side in `release/results_audited/{e27_audited,e28_audited,e29_audited,audit_before_after}.json`.

---

## 1. Summary Before / After Table (With Denominators, Units of Analysis, and Aggregation Rules)

| Check / Metric | Unit of Analysis & Denominator | Aggregation Method | Before (`07ec75f`, `release/results/`) | After (`release/results_audited/`) |
| --- | --- | --- | --- | --- |
| **`H27_primary` (`E27` `Qwen3-4B` Fisher $K=1$, $\rho_{0.25} - \rho_{0.00}$)** | `40` unique structural orbits (`20` at $\rho=0.00$, `20` exhaustive at $\rho=0.25$; `112` checkpoints, `16` orbits replicated $\times 2$) | Average paired `(coh - mix)` across `L/X` and within-orbit reps first; equal weight per orbit | `-2.50` pp `[-23.75, +20.00]`, 100k MC $p_{\mathrm{perm}} = 0.9114$ | **Unchanged `-2.50` pp `[-23.75, +20.00]`**; 100k MC $p = 0.9114$, **exact $\binom{40}{20}$ DP $p = 0.9128$** (`125,824,693,510 / 137,846,528,820`) |
| **`E27` vs. `E24-A` contrast at $\rho_{\mathrm{bit}}: 0.00 \to 0.25$** | `20 + 20` `E27` orbits vs. `12 + 12` `E24-A` structure pairs on `Qwen3-4B` | Two-sample difference of coupling contrasts; 50,000-draw structure/orbit bootstrap | Qualitative comparison to $\rho=0.50$ (`+41.67` pp) | `E24` ($0\to 0.25$): **`+20.83 [-8.33, +50.00]` pp**; `E27 - E24`: **`-23.33 [-61.25, +13.75]` pp** (equivalence / elimination not established) |
| **`E27` `C_phys` tie count & `C_margin` deduplication** | `112` `Qwen3-4B` models (`112` valid) and `80` `Llama-3.1-8B` models (`78` valid; pre-filter tie check over all `112` / `80`) | Relative comparison `(Q - P) / max(|P|, |Q|)` at `rtol = 1e-8` (`0/0 -> tie`, `NaN/inf -> ValueError`) | Absolute `|Q - P| <= 1e-12` gave **`110/112`** (`Qwen`) and **`67/80`** (`Llama`) ties; `C_phys` & `C_margin` listed separately | **`0/112`** (`Qwen`, median rel. gap `19.67%`) and **`0/80`** (`Llama`, median rel. gap `26.00%`) ties; `C_margin` deduplicated (`112/112` & `80/80` identical to `C_phys`) |
| **Predictor accuracy sign tests** | `20` or `40` unique orbits (or `14` both-pass orbits in `E28-A`) | Exact two-sided binomial sign test on centered `orbit_acc - 0.50` (excluding zero differences) | Uncentered (`acc > 1e-10`), so twenty `0.50` scores gave $p = 1.91 \times 10^{-6}$ | Centered at `0.50` (`acc - 0.50`): twenty `0.50` scores give **`pos=0, neg=0, ties=20`, $p = 1.0$, `informative = False`** |
| **`E27` exploratory `C_phys_sub` ($K=1$ column) vs. full-space `C_phys`** | Valid models where both `P` and `Q` pass on grid (`112` `Qwen` across `40` orbits; `78` `Llama` across `40` orbits) | Equal orbit weight (plus unweighted model count and fixed-$K=1$ both-pass slice) | `1e-10` absolute threshold created `90/112` ($K=1$) and `112/112` ($K=8$) ties | `C_phys_sub` ($K=1$): **`68.13%` `[58.75, 76.88]`** (`76/112` unw.; `44/63` at fixed $K=1$) vs. full `C_phys` **`56.25%`** (`+11.88 [+1.88, +21.88]` pp) on `Qwen`; **`67.50%`** (`52/78` unw.; `30/37` fixed $K=1$) vs. **`65.00%`** on `Llama` |
| **`E27` exploratory $K=1$ column coincidence vs. outcome divergence** | Valid baseline checkpoints (`112/112` `Qwen`, `78/80` `Llama`) clustered by `40` orbits | Proportion of single-winner (`P` xor `Q` passes at $K=1$) pairs; 20k orbit-cluster bootstrap CI | Not stratified by `(layer, col)` coincidence | Same col vs. diff col divergence: **`13/88` (`14.8%`) vs. `15/24` (`62.5%`, `+47.7 [+25.5, +67.4]` pp, `7:8` coh:mix)** on `Qwen`; **`24/68` (`35.3%`) vs. `7/10` (`70.0%`, `4:3`)** on `Llama` |
| **`E28-A` two-sided zero-drift baselines & feasibility** | `80` `SubwordResNet28` models across `40` orbits (`16/80` both-pass in `14` orbits, `30/80` one-pass, `34/80` both-fail) | Equal orbit weight (`40` all orbits; `14` both-pass orbits) + unweighted `16`-model counts | Quoted `85.71%` (`C_margin`) / `82.14%` (`QP_phys`) vs. `R(z)` (`67.86%`) in Abstract; termed `"minimum-L2 norm"` | Removed `85.71%` superiority claim from Abstract; termed **best-found feasible norm**; on `14` both-pass orbits **`C_margin = 85.71%` ties `always complete block = 85.71%` (`13/16` unw.)** (`diagonal = 78.57%`); on all `40` orbits **`C_margin = 66.25%` ties `diagonal = 66.25%`** (`always complete = 58.75%`) |
| **`E28-A` nested-subspace norm non-monotonicity** | Dev-and-test feasible $K=64$ `sumgrad` runs (`52` two-sided, `91` one-sided) across `80` models $\times 2$ masks | Count of $K=64$ runs with strictly smaller feasible `l2_sq` at $K < 64$; nested-envelope carryover | Unconstrained $K$ runs optimized independently (`seed 248102, L, P`: $K=32$ `8.723` vs. $K=64$ `15.656`) | Disclosed **`9/52` two-sided and `18/91` one-sided** non-monotonic runs; added nested-envelope reanalysis (`21/80` 2s both-pass: `C_margin = 81.58%`, `diagonal = 81.58%`) + warm-start carryover & multi-restart solver |
| **`E29` 52-prompt composition** | `52` preserved prompts per city in `reg_with_sister` and `reg_without_sister` | Exact index slices in `e29_decoupled_organic_city_locality.py` lines 347–349 | Text misstated `36 sister + 16 rule` | Corrected text to match code: **`24` sister-city + `16` country-rule + `12` unrelated-city (`52`)** vs. **`28` country-rule + `24` unrelated-city (`52`)** |
| **`E29` `Qwen3-4B` `AlphaEdit` $K=8$ single-sample summary** | `30` `admit`-eligible cities $\times 2$ equal-weighted packages (`S_coh`, `S_mix`) = **`60` city-packages** | Equal weight (`0.5 S_coh + 0.5 S_mix`) per city; also 12-country equal-weight mean & sign test | Mixed `S_coh`-only sister KL (`4.543 -> 0.177`, `26x`) with pooled bleed (`+40.83` pp) and `eval_loose` free-gen (`37.8% -> 56.3%`) | Unified on `60` packages (`without -> with`): bleed **`41.46% -> 0.63%`** (`-40.83` pp city; `-38.57` pp `[25.14, 51.50]` country, `10/0/2`, $p=0.00195$), target exact-word **`56.48% -> 42.69%`**, pooled sister KL **`4.700 -> 0.222` nats (`21.2x` pooled; `25.7x` on `S_coh`)**, unrelated KL **`0.00381 -> 0.03643`**, strict pass **`0/60 -> 0/60`**, `dev` gain differs in **`40/60`** pairs (`20/60` matched-gain subset still cuts bleed by **`39.38` pp**) |

---

## 2. Reproduction Commands

```bash
# 1. Run unit tests for scale invariance, swap antisymmetry, NaN/inf guards, 0.5-centering, and nested carryover:
python3 -B study-24/test_reanalyze24_audit.py

# 2. Recompute BOTH original pre-registered tables and post-audit tables from p24-observations.tar.zst and verify bit-exact parity:
bash study-24/rerun.sh

# 3. Verify prospective Series P25 actual-rho_A=0.25 Schur generator, rho=0.50 N=16 impossibility proof, and ICC power table:
python3 -B study-25/matched_tables25.py --self-test
```
