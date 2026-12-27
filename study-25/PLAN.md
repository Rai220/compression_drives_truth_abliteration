# Series P25 (`study-25/`): Prospective Pre-Registration Plans (`E30–E33` and Companion `P2` Extensions)

Prepared in response to **Audit `07ec75f`** (`2026-12-27`), following full post-audit reanalysis of `Series P24` (`study-24/AUDIT_CHANGELOG.md`, `study-24/release/results_audited/`). Every pre-flight combinatorial and statistical check below is executable offline via `python3 -B study-25/matched_tables25.py --self-test` and `python3 -I -S study-25/verify_p25_plan.py`.

---

## 1. `P1` Main-Paper Prospective Experiments (`E30–E33`)

### Experiment `E30`: Prospective `dev`-Selected Subspace Cost Prediction vs. Full Space and Simple Baselines
- **Motivation & Separation from Post-Hoc Exploration:** Post-hoc reanalysis of `E27` (`study-24/release/results_audited/e27_audited.json`) found that scoring `C_phys_sub` inside Fisher's $K=1$ selected column predicted the smaller best-found test-passing $L_2^2$ norm at `68.13%` (`Qwen3-4B`, `+11.88 [+1.88, +21.88]` pp over full-space `56.25%`) and `67.50%` (`Llama-3.1-8B`, vs. `65.00%`). Because that observation selected norms using `test` pass status after viewing `E27`, `E30` tests the hypothesis prospectively on fresh orbits with strict `dev`/`test` separation.
- **Pre-Locked Design & Sample Size:**
  - **Orbits & Unit of Analysis:** The `30` remaining exhaustive $\rho_{\mathrm{bit}} = 0.00$ support-matched $16\times 7$ orbits unused in `E27` (`50 - 20 = 30`) plus `30` fresh $N_{\mathrm{ent}} = 32$ higher-order support-matched orbits at $\rho_{\mathrm{bit}} = 0.25$ (`60` independent structural orbits $= 120$ `L/X` checkpoints per backbone on `Qwen3-4B` and `Llama-3.1-8B`; orbit is the sole unit of analysis).
  - **Locked Column Rule & Unsubtracted Subspace Storage:** For each edit mask $M \in \{P, Q\}$ and fixed budget $K_0 \in \{1, 4\}$, rank active `down_proj` columns on `train` by $s_p = |\nabla_p \mathcal{L}_{\mathrm{target}, M}| / \sqrt{\tilde{F}_{\mathrm{other}, p}}$, restrict the $7\times d$ Fisher-whitened margin Jacobian $\tilde{J}$ to the top-$K_0$ columns $S_{M, K_0}$ (and also evaluate the symmetric union $S_{P, K_0} \cup S_{Q, K_0}$), and store **both** unsubtracted scalar costs `(cost_P, cost_Q)` via `compute_subspace_predictor_pair` before computing `relative_cost_sign(cost_P, cost_Q, rtol=1e-8)`.
  - **Strict `dev -> test` Norm Outcome & Failure Rule:** At fixed budget $K_0 = 1$ (primary) and across the nested grid $K \in \{1,2,4,8,16,32\}$ with nested-subspace carryover (secondary), select the candidate checkpoint for $P$ and for $Q$ **solely on `dev`** (`min_dev_feasible_l2_sq`). Open `test` once to verify feasibility:
    * Primary all-orbit metric (`N = 60` orbits): composite ordering $Y_{PQ} \in \{+1, 0, -1\}$ where a `test`-passing edit beats a `test`-failing edit, two `test`-failing edits tie ($Y_{PQ}=0$, score `0.5`), and two `test`-passing edits are ordered by `relative_cost_sign(l2_sq_P, l2_sq_Q, rtol=1e-8)`.
    * Secondary conditional metric: restricted to orbits where both $P$ and $Q$ pass `test` at fixed $K_0 = 1$.
  - **Pre-Specified Baselines & Paired Tests:** Compare `C_phys_sub(K=1)` via orbit-level paired differences (`centered_orbit_stat(..., null_center=0.0)`) against (1) full-space `C_phys`, (2) subspace `diagonal_sub`, (3) full-space `diagonal`, and (4) `always_coherent` (`known_block`), with step-down Holm-Bonferroni across the 4 baseline comparisons.

### Experiment `E31`: Interventional 4-Mode Coordinate-Selection Experiment on Identical Weights
- **Motivation:** In `E27`, when $P$ and $Q$ selected the same $K=1$ `(layer, col)`, outcomes diverged in `13/88` (`14.8%`) `Qwen3-4B` models (`24/68 = 35.3%` on `Llama-3.1-8B`), versus `15/24` (`62.5%`, `+47.7` pp) when columns differed—yet wins among those `15` divergent pairs split `7 : 8` (`coherent : mixed`). Observational stratification cannot separate column suitability from target-set difficulty.
- **4-Mode Interventional Protocol on Shared Checkpoints:** On `40` fresh `L/X` checkpoint pairs (`80` models on `Qwen3-4B`, identical Adam optimizer, learning rate, step snapshots, and `train`/`dev`/`test` splits at fixed $K \in \{1, 2, 4\}$), run both $P$ and $Q$ under four deterministic column assignments:
  1. **`Own`:** $P$ uses top-$K$ of $s^{(P)}$, $Q$ uses top-$K$ of $s^{(Q)}$.
  2. **`Shared` (symmetric):** Both $P$ and $Q$ use the exact same top-$K$ columns ranked by symmetric quadratic energy $\sqrt{(s_p^{(P)})^2 + (s_p^{(Q)})^2} / \sqrt{2}$.
  3. **`Swapped`:** $P$ is optimized strictly inside $Q$'s top-$K$ columns $S_Q$, and $Q$ is optimized strictly inside $S_P$.
  4. **`Random-Layer-Matched`:** Random columns drawn uniformly without replacement from the exact same active layer multiset as `Shared` ($4$ draws/model).
- **Two Separate Primary Estimands:**
  - *Estimand A (Divergence rate):* Paired within-orbit difference in single-winner divergence $\Pr(\text{pass}_P \neq \text{pass}_Q)$ between `Own` and `Shared` (testing whether coordinate separation causally drives outcome divergence).
  - *Estimand B (Own-column optimality vs. direction):* Paired within-model target pass drop $\mathrm{pass}(M \mid S_{\mathrm{Own}}) - \mathrm{pass}(M \mid S_{\mathrm{Swapped}})$ and coherent-minus-mixed directional gap across all four modes.

### Experiment `E32`: Pre-Verified Schur Complement Norm-vs.-Selection Test With Actual $\rho_A = 0.25$
- **Pre-Flight Generator Verification (`study-25/matched_tables25.py`):** Eliminates `{0:1,1:1,2:1,3:1,4:1}` ($\rho_A = 0.00$) and uses exclusively verified $\rho_A = 0.25$ 4-bit block profiles (`SYM_WEIGHTS_RHO_A_025`), asserting `assert_schur_two_block_correlations(tbl, want_rho_a=0.25, want_rho_b=rho_b)` on every `L` and `X` table before training (`20` unique orbits at $(\rho_A, \rho_B) = (0.25, 0.00)$ below $\rho_{\mathrm{crit}} = 0.15625$ and `20` unique orbits at $(0.25, 0.25)$ above $\rho_{\mathrm{crit}}$, `0` overlap with `study-24`'s `40` $\rho_A = 0.00$ control orbits, which remain archived in `study-24/`).
- **Solver & Baselines:** Uses `solve_nested_subspaces_with_carryover` (`3` restarts + warm-start nested-subspace carryover across $K \in \{1,2,4,8,12,16,24,32,48,64\}$, guaranteeing `0` non-monotonic feasible-norm violations) and benchmarks `C_margin` and `QP_phys_twosided` directly against `always_complete_block` (`known_block`), `diagonal`, and `R_contrast` across all `40` orbits and both-pass slices.

### Experiment `E33`: Full $2\times 2$ (`Regularization × Dev-Selection`) and Gain-Attenuation Locality Curve on Organic Cities
- **Motivation:** In `E29`, `native_gate` used `strict` `dev` selection for `reg_with_sister` and `loose` `dev` selection for `reg_without_sister`, altering `AlphaEdit` $K=8$ gain $\alpha$ in `40/60` `Qwen3-4B` city-package pairs.
- **Protocol:** Across all sealed-`admit`-eligible cities on `Pythia-1.4B`, `Qwen3-4B`, and `Llama-3.1-8B` at fixed $K=8$:
  1. **Crossed `reg × dev_gate` ($2\times 2$):** Evaluate every `(reg_with_sister, reg_without_sister)` $\times$ `(dev_strict, dev_loose)` combination on `test` with equal package weights (`0.5 S_coh + 0.5 S_mix`), isolating the pure covariance-regularization effect at identical `dev` selection rule.
  2. **Matched-Target-Accuracy Tradeoff Curve & Gain-Scaling Baseline:** Sweep fine-grained edit gain $\alpha \in \{0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30\}$ for both `reg_with_sister` and `reg_without_sister` (plus a scalar-attenuated unregularized update $\gamma\,\Delta W_{\mathrm{no\_sis}}$), comparing sister-city donor bleed and full-vocabulary sister $\mathrm{KL}$ **interpolated at identical exact-word target free-generation accuracy** (e.g., `40%` and `45%`).

---

## 2. `P2` Power Analysis, $\rho_{\mathrm{bit}} = 0.50$ Combinatorial Proof, and Companion Paper Gates

### A. Orbit Sample-Size Power Table & Exact $\rho_{\mathrm{bit}} = 0.50$ Impossibility at $N_{\mathrm{ent}} = 16$
Using the empirical variance components from `E27`'s 16 replicated `Qwen3-4B` orbits ($\sigma^2_{\mathrm{between}} = 0.0516$, $\sigma^2_{\mathrm{within}} = 0.0781$, $\mathrm{ICC} = 0.398$; `matched_tables25.compute_orbit_power_table()`):
- Detecting a **25 pp** binary $K=1$ difference at $80\%$ power ($\alpha = 0.05$ two-sided) requires **`33` orbits/tier** ($r=1$), **`23` orbits/tier** ($r=2$), or **`18` orbits/tier** ($r=4$, the smallest MDE achievable inside the `20`-orbit exhaustive $N_{\mathrm{ent}}=16, \rho=0.25$ universe).
- Detecting a **15 pp** difference requires **`64` independent orbits/tier** ($r=2$; `91` at $r=1$), and detecting **10 pp** requires **`143` orbits/tier** ($r=2$)—requiring expansion from $N_{\mathrm{ent}} = 16$ to **$N_{\mathrm{ent}} = 32$ entities**.
- Furthermore, `matched_tables25.verify_rho050_16x7_impossibility()` proves **exhaustively** that at $N_{\mathrm{ent}} = 16$ and $\rho_{\mathrm{bit}} = 0.50$, simultaneous matching of unseen $(d_0, d_1, d_2)$ and 3-tuple support $n_{3,\mathrm{coh}} = n_{3,\mathrm{mix}}$ has **strictly `0` solutions** ($n_{3,\mathrm{coh}} \in \{4,5,6\}$ while $n_{3,\mathrm{mix}} \le 4$, and at $n_3 = (4,4)$ every zero-off-block-correlation table satisfies $d_1^{\mathrm{coh}} \in \{2,3,4\} > d_1^{\mathrm{mix}} \in \{0,1\}$). Thus $N_{\mathrm{ent}} = 32$ is both necessary and sufficient for support-matched testing at $\rho_{\mathrm{bit}} = 0.50$.

### B. Companion Paper Mandatory Pre-Submission Protocols
1. **Companion A (`E21-v2` — Full-Vocabulary 3-Way Mass Accounting):** Record exact softmax mass and greedy rates separately for $P(y_{\mathrm{old}})$, $P(y_{\mathrm{new}})$, and $P(y_{\mathrm{other}}) = 1 - P(y_{\mathrm{old}}) - P(y_{\mathrm{new}})$ alongside conditional two-option share $P(y_{\mathrm{new}}) / (P(y_{\mathrm{old}}) + P(y_{\mathrm{new}}))$, verifying exact probability-mass conservation (`sum == 1.0`) and testing transfer on a second dense architecture.
2. **Companion B (`E22-v2` — Active-Overlap-Matched MoE Routing Surgery):** Match candidate expert sets on intersection size with natural `top-4` active experts and total pre-edit router gate probability on identical prefixes (avoiding a priori exclusion of neutral candidates outside `top-8` under a `top-4` mask), reporting free unmasked and forced-mask evaluations side-by-side at one shared learning rate.
3. **Companion C (`E23-v2` — Mandatory Elimination of Token-ID-to-Class Coupling Before Submission):** Fork the *exact same* Phase-1 checkpoint into two parallel Phase-2 branches where the **exact same entity token IDs** act as `Override` in Branch A and `Organic` in Branch B (plus independent random permutation of entity-to-cohort assignment per world), train an input-token-only negative-control classifier verifying `ROC-AUC = 0.50` on inputs alone, and evaluate transfer to held-out worlds and fresh ID permutations.

---

## 3. Resource Estimate for `P1` (`Series P25`: `E30–E33`)
- **Compute Footprint (Single 4-GPU Node, BF16):**
  - `E32` (`80` `SubwordResNet28` MLPs with verified $\rho_A=0.25$, 3 restarts + nested carryover): `~12 min` on 1 GPU.
  - `E33` (`E29` crossed `reg × dev` + 11-point gain-attenuation curve across `3` stock LLMs $\times 36$ cities): `~35 min` across 3 GPUs.
  - `E31` (`80` `Qwen3-4B` checkpoints $\times 4$ interventional column modes `Own/Shared/Swapped/Random`): `~45 min` across 4 GPUs.
  - `E30` (`60` fresh orbits $= 120$ `Qwen3-4B` + `120` `Llama-3.1-8B` checkpoints with `dev -> test` subspace norm evaluation): `~2.2 hours` across 4 GPUs.
  - **Total wall-clock:** `~3.5 hours` on 4 GPUs (`~14` GPU-hours total).
