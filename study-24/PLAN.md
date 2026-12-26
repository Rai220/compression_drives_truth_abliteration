# Pre-Registered Experimental Protocol: Series P24 (`kross-cdt24-20261226`: `E27`, `E28`, `E29`)

This protocol, all algebraic binary world tables (`tables_p24.json`), all execution scripts (`matched_tables24.py`, `engine24.py`, `e27_support_matched_replication.py`, `e28_norm_vs_selection_and_partial_curve.py`, `e29_decoupled_organic_city_locality.py`), **and the primary statistical analyzer (`analyze24.py`)** are locked in `PROTOCOL_LOCK.json` and committed to the public repository (`origin/main`) **as the parent commit prior to resuming GPU compute**.

---

## 1. Motivation From Post-P23 Audit (`Audit-CDT-v4`)

Independent reanalysis of commit `5eea103` established three open questions requiring prospective experiments:

1. **Higher-Order Support Matching, Orbit Clustering, and Threshold Sensitivity (`E27`):**
   - In `E24-A`, matching `(d=0, d=1) = (0, 1)` left residual differences in distance-2 neighbor count $d=2$ and 3-tuple target marginal frequency $n_3$ (`(n_3: 0 vs 2)` at $\rho_{\mathrm{bit}}=0.00$; `(d=2: 4.08 vs 2.42, n_3: 3.00 vs 2.50)` at $\rho_{\mathrm{bit}}=0.25$; and at $\rho_{\mathrm{bit}}=0.50$, the identity $\operatorname{Var}(D_{\mathrm{coh}}) - \operatorname{Var}(D_{\mathrm{mix}}) = 4\rho_{\mathrm{bit}}$ makes equalizing the full Hamming spectrum mathematically impossible).
   - At $\rho_{\mathrm{bit}} \in \{0.00, 0.25\}$, exact equality of **both** `(d=0, d=1, d=2) = (0, 1, 3)` **and** 3-tuple target marginal count `(n3_coh, n3_mix) = (3, 3)` is combinatorially feasible in $16 \times 7$ unique-row balanced tables with `0.000000` across all 15 off-block pairs: exhaustive enumeration over $\{0,1\}^{16\times 7}$ yields **exact `50` non-isomorphic orbits** at $\rho_{\mathrm{bit}} = 0.00$ and **exact `20` non-isomorphic orbits** at $\rho_{\mathrm{bit}} = 0.25$ (modulo $\{1\leftrightarrow 2\}\times\{3\leftrightarrow 4\}$ symmetry).
   - Furthermore, comparing `Qwen3-4B` and `Llama-3.1-8B` in `E24-A` revealed strong threshold dependence (`+45.83` pp on `9/12` per-field binary pass vs. `-0.05` pp on continuous 84-prompt mean accuracy), motivating pre-locked recording of full per-field margin distributions, worst-field vs. mean-accuracy curves, between-orbit vs. within-orbit realization variance components, and exact single-example `w.grad` Fisher vs. last-position rank-1 proxy agreement.

2. **Separating Minimum-$L_2$ Norm Prediction From Coordinate-Selection Subspace Bias and Testing the Generalized $m$-of-$q$ Curve (`E28`):**
   - In `E26`, linear target-vs.-preserved contrast $R(z)$ beat $C_{\mathrm{unit}}(z)$ on discrete top-$K$ sum-gradient coordinate rank (`77.34%` vs. `44.53%`), yet differed from constant `always complete` by only `+1/64` (`77.34%` vs. `75.78%`), while on the `48` both-pass networks margin-scaled `C_margin` (`81.25%`) and `QP_raw` (`79.17%`) strongly predicted minimum observed $\|\Delta\theta\|_2^2$ (`52.08%` for $R(z)$). Moreover, `E26` enforced a one-sided preserved shift bound ($\le 0$) and passed `fin_lp_tr` twice to `soker_intrinsic`.
   - `E28-A` evaluates `40` strictly distinct Schur symmetry orbits (`80` `SubwordResNet28` checkpoints) across four editors on identical weights—full-space ($K=64$) minimum-$L_2$ update, common pre-locked random $K=24$-coordinate masks, preserved-norm-penalized contrast coordinate selection, and top-$K$ sum-gradient selection—under **both one-sided ($\Delta_{\mathrm{pres}} \le 0$) and two-sided ($|\Delta_{\mathrm{pres}}| \le 0.025$) zero-drift gates**, comparing full-space vs. $S_K$-subspace-restricted predictors.
   - `E28-B` tests the generalized partial-vs.-whole slack threshold $C_\tau(q) < C_\tau(m) \iff \rho > \frac{1+\tau}{m+1-(m-1)\tau}$ for $m \in \{1, 2, 3\}$ of $q = 4$ ($\tau=0 \implies \{0.500, 0.333, 0.250\}$; $\tau=0.25 \implies \{0.625, 0.455, 0.357\}$) on controlled equicorrelated linear systems and `140` trained contextual residual MLPs (`20` seeds $\times 7$ coupling tiers).

3. **Decoupling Regularization From Evaluation in Organic City Editing (`E29`):**
   - `E25` coupled sister-city regularization with sister-city evaluation, evaluated bleed at mixed passing/fallback budgets $K$, used `test` in baseline admissibility filtering, and shared 40 control rules (including a Vienna/Austria self-clue) across splits.
   - `E29` enforces four disjoint prompt splits (`admit` / `train` / `dev` / `test`) with zero demo collisions and zero self-clues, equalizes regularization prompt count (`52` background prompts in both `reg_with_sister` and `reg_without_sister`), evaluates every candidate at every fixed $K \in \{1, 2, 4, 8, 16, 32\}$ under **both** `eval_strict_sister` and `eval_loose_no_sister` ($2\times 2$ `regularization × evaluation`), and records exact full-word free generation, fixed-$K$ sister donor bleed, and KL divergence $\mathrm{KL}(p_{\theta_0} \| p_\theta)$ across stock `Pythia-1.4B`, `Qwen3-4B`, and `Llama-3.1-8B`.

---

## 2. Pre-Specified Hierarchy of Hypotheses, Unit of Analysis, and Multiplicity Control

1. **Unit of Analysis and Edge-Case Rules:**
   - In `E27`, the **primary unit of inference is the distinct non-isomorphic table orbit** (`20` orbits at $\rho_{\mathrm{bit}} = 0.00$ and all `20` existing orbits at $\rho_{\mathrm{bit}} = 0.25$). For every orbit $o$, paired `(coherent - mixed)` outcomes are first averaged over `L` and `X` within each realization, and then averaged across realizations (`rep in {0, 1}`) within orbit $o$, yielding exactly `20` independent orbit-level observations per tier (repeated relabelings/realizations of an orbit estimate within-orbit variance $\hat{\sigma}^2_{\mathrm{within}}$ and **never** inflate $N$).
   - Both-fail outcomes at fixed $K$ contribute `0` to `(coherent - mixed)` binary gap (`0.5` credit in blind predictor accuracy); grid rank $r \in \{0,\dots,6\}$ assigns right-censored $r = 6$ when no $K \in \{1,2,4,8,16,32\}$ passes, while non-monotone pass-then-fail trajectories are counted explicitly alongside first-pass rank.

2. **Single Primary Confirmatory Test (`H27_primary`, two-sided $\alpha = 0.05$):**
   - Difference in orbit-mean `(coherent - mixed)` $K = 1$ Fisher MLP-column pass rate (`>= 9/12` per field and `>= 98%` neighbor retention on `test`) between $\rho_{\mathrm{bit}} = 0.25$ (`N = 20` exhaustive orbits) and $\rho_{\mathrm{bit}} = 0.00$ (`N = 20` stratified orbits) on `Qwen/Qwen3-4B-Instruct-2507`, evaluated by a two-sided $100{,}000$-draw Monte-Carlo permutation test over the 40 orbits alongside a $20{,}000$-draw percentile orbit-bootstrap $95\%$ CI.

3. **Secondary Confirmatory Family With Holm-Bonferroni Adjustment (`4` tests, `p_holm`):**
   - `H_sec_1`: `E27` `Qwen3-4B` `dev -> test` Fisher pass contrast ($\rho_{0.25} - \rho_{0.00}$ across the 40 orbits).
   - `H_sec_2`: `E27` paired cross-backbone `(Qwen3-4B - Llama-3.1-8B)` difference of $(\rho_{0.25} - \rho_{0.00})$ $K=1$ Fisher pass contrasts across the 40 shared `rep=0` orbits.
   - `H_sec_3`: `E28-A` within-network predictor dissociation `(C_margin_norm_acc - R_contrast_norm_acc) - (C_margin_sumgrad_rank_acc - R_contrast_sumgrad_rank_acc)` across the `40` distinct Schur orbits (`80` networks) under one-sided $\tau = 0.00$ (testing whether `C_margin` predicts full-space minimum-$L_2$ norm better while `R_contrast` predicts sum-gradient coordinate-selection rank better).
   - `H_sec_4`: `E29` paired reduction in fixed-$K = 8$ sister-city donor first-token bleed (`reg_without_sister - reg_with_sister`, averaged over $S_{\mathrm{coh}}$ and $S_{\mathrm{mix}}$) under `AlphaEdit` on `admit`-eligible `Qwen3-4B` cities (two-sided exact sign test across cities, accompanied by country-cluster bootstrap CI).

4. **Pre-Specified Descriptive and Exploratory Diagnostics (Nominal Unadjusted `p` Only):**
   - Threshold sensitivity across `9/12, 10/12, 11/12, 12/12` per-field pass and `98%` vs. `100%` retention, continuous 84-prompt target accuracy, worst-field post-edit margin contrast, `MEMIT`/`AlphaEdit` pooled-SVD results, exact mismatch-role-matched orbit subset (`8` vs. `16` preserved-off-diagonal orbits), between-orbit vs. within-orbit variance decomposition and within-orbit gradient-cosine correlation, exact single-example `w.grad` vs. last-position Fisher proxy audit, two-sided $|\Delta_{\mathrm{pres}}| \le 0.025$ Schur gate, $m \in \{1,2,3\}$ of $q=4$ partial-block threshold curve, and full $2\times 2$ `reg × eval` city matrices across all 36 cities and all three stock LLMs.
