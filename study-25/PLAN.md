# Series P25 (`study-25/`): Pre-Registered Prospective Experiments (`E30–E33`), Universal $\rho_{\mathrm{bit}}$ Bounds, and Companion `P2` Protocols

Pre-registered in `study-25/PROTOCOL_LOCK.json` and committed to `origin/main` **prior to running any `main` GPU experiment**, in response to **Audit `07ec75f`** (`2026-12-27`, following full post-audit reanalysis of `Series P24` in `study-24/AUDIT_CHANGELOG.md` and `study-24/release/results_audited/`).

---

## 0. Confirmatory Hypothesis Hierarchy (`analyze25.py` -> `results/hypothesis_hierarchy.json`)

- **Single Primary Confirmatory Test ($\alpha = 0.05$, two-sided):**
  - **`H33_primary` (`E33`, `Qwen3-4B` `AlphaEdit` $K=8$ across sealed-`admit`-eligible organic cities, equal package weight `0.5 S_coh + 0.5 S_mix`):** Paired reduction in sister-city donor bleed between **amplitude-attenuated `reg_without_sister`** (piecewise-linearly interpolated along the 14-point scalar gain curve $\alpha \Delta W_{\mathrm{no\_sis}}$ to match each city-package's exact `reg_with_sister` post-edit target free-generation word accuracy) and **`reg_with_sister`** (`dev_strict`), tested via 100,000-draw two-sided sign-flip permutation across cities and reported alongside 12-country cluster bootstrap 95% CIs and exact country sign tests.
- **Secondary Confirmatory Family (`4` tests, step-down Holm-Bonferroni at familywise $\alpha = 0.05$):**
  1. **`H_sec_1` (`E30`, `Qwen3-4B`, `60` fresh non-isomorphic support-matched orbits, unit = orbit):** Paired orbit-level accuracy difference `acc(C_phys_sub(K=1)) - acc(C_phys_full)` on the prospective `dev -> test` fixed-$K=1$ composite feasibility/norm ordering $Y_{\mathrm{fixed}, K=1}$ (`rtol = 1e-8`).
  2. **`H_sec_2` (`E31`, `Qwen3-4B`, `40` fresh non-isomorphic support-matched orbits, unit = orbit):** Interventional reduction in $K=1$ single-winner outcome divergence $\Pr(\text{pass}_P \neq \text{pass}_Q)$ when switching from mask-specific `Own` column selection to symmetric `Shared` column selection on identical pre-edit weights (`Div(Own) - Div(Shared)`).
  3. **`H_sec_3` (`E31`, `Qwen3-4B`, `40` fresh non-isomorphic support-matched orbits, unit = orbit):** Interventional within-model target pass drop when swapping $P$ and $Q$'s selected $K=1$ columns (`pass(Own) - pass(Swapped)` averaged across masks and `L/X` within each orbit).
  4. **`H_sec_4` (`E32`, `40` fresh non-isomorphic Schur orbits with pre-verified $\rho_{A,\mathrm{actual}} = 0.25$, `20` at $\rho_B = 0.00 < \rho_{\mathrm{crit}} = 0.15625$ vs. `20` at $\rho_B = 0.25 > \rho_{\mathrm{crit}}$):** Two-sample orbit-level Schur sign-flip contrast on two-sided zero-drift (`|shift| <= 0.025`) best-found feasible norm preference for the incomplete 3-of-4 block (`prefer_incomplete(rho_B=0.25) - prefer_incomplete(rho_B=0.00)`), where `always_complete_block` is constant across $\rho_B$ (`0` contrast).

---

## 1. `P1` Main-Paper Prospective Experiments (`E30–E33`)

### Experiment `E30`: Prospective `dev`-Selected Subspace Cost Prediction vs. Full Space and Simple Baselines
- **Orbits & Unit of Analysis (`tables_p25.json`, `0` overlap with `P24`):**
  - `30` fresh $16\times 7$ higher-order support-matched orbits at $\rho_{\mathrm{bit}} = 0.00$ (all `28` remaining untouched `(d0,d1,d2)=(0,1,3), n3=3` orbits unused in `E27` `dev`/`main` + `2` stratified `(0,1,3), n3=2` orbits; `e30_dev` uses `2` disjoint `(0,1,3), n3=2` orbits), plus
  - `30` fresh $32\times 7$ (`N_ent = 32` Republics, 48 full training passes = identical per-fact exposures) higher-order support-matched `(d0,d1,d2)=(0,2,6), n3=6` orbits at $\rho_{\mathrm{bit}} = 0.25$ (`e30_dev` uses `2` disjoint $32\times 7$ orbits).
  - Total: **`60` strictly non-isomorphic structural orbits per backbone** (`120` checkpoints on `Qwen3-4B` + `120` checkpoints on `Llama-3.1-8B` = **`240` fresh checkpoints**; unique structural orbit is the sole unit of analysis).
- **Locked Column Rule & Unsubtracted Subspace Storage:** For each edit mask $M \in \{P, Q\}$ and fixed budget $K_0 \in \{1, 2, 4, 8\}$, rank active `down_proj` columns on `train` by $s_p^{(M)} = \|\nabla_p \mathcal{L}_{\mathrm{target}, M}\|_2 / \sqrt{\tilde{F}_{\mathrm{other}, p}}$, restrict the whitened $7\times d$ margin Jacobian to `top-K_0` columns $S_{M, K_0}$ (and also evaluate symmetric shared $S_{\mathrm{Shared}, K_0}$ and union $S_{P, K_0} \cup S_{Q, K_0}$), and store **both** unsubtracted scalar costs `(P, Q)` via `compute_subspace_predictor_pair(..., rtol=1e-8)` for `C_phys_sub`, `QP_phys_sub`, `diagonal_sub`, and `R_contrast_sub`.
- **Strict `dev -> test` Selection & Failure Rule:**
  - At fixed $K_0 = 1$ (primary) and across nested budgets $K \in \{1,2,4,8,16,32\}$ with **explicit nested-subspace carryover on `dev`** (secondary), select the minimum-`l2_sq` `dev`-passing snapshot strictly on `dev` without touching `test`.
  - Open `test` once: `test`-passing beats `test`-failing ($Y_{PQ} \in \{+1, -1\}$), two `test`-failing edits tie ($Y_{PQ} = 0$, score `0.5`), and two `test`-passing edits are ordered by `relative_cost_sign(l2_sq_P, l2_sq_Q, rtol=1e-8)`. Report both all-orbit accuracy (`N = 60`) and the conditional both-pass slice.
- **Pre-Specified Baselines:** Compare `C_phys_sub(K=1)` via paired orbit differences against (1) full-space `C_phys`, (2) subspace `diagonal_sub(K=1)`, (3) full-space `diagonal`, and (4) `always_coherent` (`known_block`).

### Experiment `E31`: Interventional 4-Mode Coordinate-Selection Experiment on Identical Pre-Edit Weights
- **4-Mode Interventional Protocol on Shared Checkpoints:** On the first `20` $\rho_{\mathrm{bit}}=0.00$ ($16\times 7$) orbits and first `20` $\rho_{\mathrm{bit}}=0.25$ ($32\times 7$) orbits (`40` fresh `L/X` pairs = `80` checkpoints on `Qwen3-4B` AND `40` fresh `L/X` pairs = `80` checkpoints on `Llama-3.1-8B` = **`160` checkpoints**), hold pre-edit weights, Adam (`lr_col`), training batch/weights, step snapshots `(12, 20, 28, 36, 48)`, and `dev -> test` selection rule strictly fixed across four deterministic column assignments at $K \in \{1, 2, 4\}$:
  1. **`Own`:** $P \to \text{top-}K(s^{(P)})$, $Q \to \text{top-}K(s^{(Q)})$.
  2. **`Shared` (symmetric):** Both $P$ and $Q$ optimize inside $\text{top-}K(\sqrt{(s^{(P)})^2 + (s^{(Q)})^2}/\sqrt{2})$.
  3. **`Swapped`:** $P \to \text{top-}K(s^{(Q)})$, $Q \to \text{top-}K(s^{(P)})$.
  4. **`Random-Layer-Matched`:** 4 deterministic random draws per checkpoint sampling $K$ columns uniformly without replacement from the exact active-layer multiset of `Shared` (shared between $P$ and $Q$).
- **Separately Evaluated Estimands:** (A) Paired causal change in single-winner divergence $\Pr(\text{pass}_P \neq \text{pass}_Q)$ (`Own - Shared`, overall and conditioned on $S_P \neq S_Q$); (B) within-model own-column suitability (`pass(Own) - pass(Swapped)` and `pass(Own) - pass(Random-Layer-Matched)`) vs. coherent-minus-mixed directional gap across all 4 modes.

### Experiment `E32`: Pre-Verified Schur Complement Norm-vs.-Selection Test With Actual $\rho_A = 0.25$
- **Pre-Training Correlation Verification (`matched_tables25.py`):** Uses exclusively verified $\rho_A = 0.25$ 4-bit block profiles (`SYM_WEIGHTS_RHO_A_025` + verified asymmetric $\rho_A = 0.25$ completions), asserting `assert_schur_two_block_correlations(tbl, st, want_rho_a=0.25, want_rho_b=rho_b)` on every `L` and `X` table **before training** (`2` dev orbits + `40` strictly non-isomorphic main orbits: `20` at $(\rho_A, \rho_B) = (0.25, 0.00)$ and `20` at $(0.25, 0.25)$, `80` `SubwordResNet28` models, `0` overlap with `study-24`'s `40` $\rho_A = 0.00$ control orbits).
- **3-Restart + Monotonic Nested-Subspace Carryover Solver:** Across $K \in \{1,2,4,8,12,16,24,32,48,64\}$, runs 3 restarts per budget (warm-start from best `< K` `dev`-feasible $\Delta z$, cold zero start, and subspace perturbation) and includes the best `< K` `dev`-feasible $\Delta z$ in the candidate pool of $K$ (`0` non-monotonic `dev`-norm violations), benchmarking `C_margin` and `QP_phys_twosided` head-to-head against `known_block` (`always_complete_block`), `diagonal`, and `R_contrast`.

### Experiment `E33`: Full $2\times 2$ (`Regularization × Dev-Selection`) and Gain-Attenuation Locality Curve on Organic Cities
- **Protocol (`3` unadapted stock LLMs $\times 36$ organic cities, sealed `admit` filter, `0 / 1,944` prompt collisions, `52`-prompt regularization budget):**
  1. **Unconfounded $2\times 2$ (`reg × dev_gate`) at Fixed $K=8$:** Crosses `(reg_with_sister, reg_without_sister)` $\times$ `(dev_strict, dev_loose)` for `AlphaEdit`, `MEMIT`, and `Fisher`, evaluating all 4 cells on `test` with equal package weights (`0.5 S_coh + 0.5 S_mix`), isolating the pure covariance-regularization effect at identical `dev` rule.
  2. **14-Point Gain-Attenuation Curve & Matched-Target-Accuracy Comparison:** Sweeps $\alpha \in \{0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.75, 3.00, 5.00\}$ on `test` (recording exact-word target free-generation accuracy, sister donor bleed, sister/rule/unrelated full-vocabulary $\mathrm{KL}$, and strict pass) for both `reg_with_sister` and `reg_without_sister` (= exact scalar-attenuated unregularized update $\alpha \Delta W_{\mathrm{no\_sis}}$), comparing sister bleed and sister $\mathrm{KL}$ interpolated at **identical target exact-word free-generation accuracy**.

---

## 2. `P2` Universal $\rho_{\mathrm{bit}}$ Farkas Certificates, Power Table, and Companion Paper Protocols

### A. Universal Rational Farkas Bounds on 7-Attribute Support Matching & ICC Power Table
- **Universal $\rho_{\mathrm{bit}}$ Impossibility Certificates (Any $N_{\mathrm{ent}} \ge 1$):** By exact rational Farkas duality over the 128 vertices of $\{0,1\}^7$ (`matched_tables25.verify_universal_farkas_rho_bounds()`, verified in `< 1 ms` using Python stdlib `fractions.Fraction`):
  1. Any balanced 2-block distribution on $\{0,1\}^7$ with zero off-block correlation, unseen $d_0 = 0$, $d_1^{\mathrm{coh}} = d_1^{\mathrm{mix}}$, and $d_2^{\mathrm{coh}} = d_2^{\mathrm{mix}}$ satisfies **$\rho_{\mathrm{bit}} \le 1/3$** for *every* entity count $N_{\mathrm{ent}} \ge 1$.
  2. Even dropping $d_2^{\mathrm{coh}} = d_2^{\mathrm{mix}}$ and requiring only $(d_0 = 0, d_1^{\mathrm{coh}} = d_1^{\mathrm{mix}}, n_{3,\mathrm{coh}} = n_{3,\mathrm{mix}})$, every balanced 2-block distribution on $\{0,1\}^7$ satisfies **$\rho_{\mathrm{bit}} \le 12/25 = 0.48 < 0.50$** for *every* $N_{\mathrm{ent}} \ge 1$ (including $N_{\mathrm{ent}} = 16$ and $N_{\mathrm{ent}} = 32$, corroborated by exhaustive $N=16$ enumeration returning `0` solutions). Thus strong pairwise coupling ($\rho_{\mathrm{bit}} = 0.50$) is algebraically inseparable from higher-order Hamming concentration on 7-attribute worlds, whereas at $\rho_{\mathrm{bit}} = 0.25 \le 1/3$ expanding to $N_{\mathrm{ent}} = 32$ unlocks arbitrary support-matched orbit sample sizes (`64` orbits/tier for a `15` pp MDE at $80\%$ power under $\mathrm{ICC} = 0.398$).

### B. Companion Paper Mandatory Pre-Submission Protocols
1. **Companion A (`E21-v2`):** Separate softmax mass and greedy rates for $P(y_{\mathrm{old}})$, $P(y_{\mathrm{new}})$, and $P(y_{\mathrm{other}}) = 1 - P(y_{\mathrm{old}}) - P(y_{\mathrm{new}})$ alongside two-option conditional share, plus second-architecture replication.
2. **Companion B (`E22-v2`):** Match candidate MoE expert sets on natural `top-4` overlap and pre-edit router gate probability on identical prefixes, reporting unmasked and forced-mask generation side-by-side at one shared learning rate.
3. **Companion C (`E23-v2`, mandatory before Companion C submission):** Fork one Phase-1 checkpoint into two parallel Phase-2 branches where identical entity token IDs serve as `Override` in Branch A and `Organic` in Branch B (with randomized ID-to-cohort permutations), verify `ROC-AUC = 0.50` for an input-ID-only classifier, and evaluate transfer to held-out permutations.
