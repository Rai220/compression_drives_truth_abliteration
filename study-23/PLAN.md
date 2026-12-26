# Series P23 Pre-Run Protocol: Familiarity-Controlled Coupling, Sister-City Ablation, and Zero-Drift Schur Separation (`kross-cdt23-20261226`)

## 1. Purpose and Pre-Run External Timestamp

Series P23 (`E24`, `E25`, `E26`) resolves the three prospective empirical controls identified in `Audit-CDT-v3` (reviewing commit `4118853`):

1. **Separating within-group coupling from combinatorial profile familiarity (`E24-A` and `E24-B`)**:
   In the `S8-4` / `E16` / `E18-A` / `E20-A` table generator (`(a,a,a,b,b,b,c)` enumerated twice at `m_swap = 0`), editing the coherent triple `{0,1,2}` produced a 7-attribute profile already shared by 2 neighbor entities (`min Hamming distance = 0`), whereas editing the mixed triple `{0,3,4}` produced an unseen profile at `min Hamming distance = 2`. `E24` cleanly orthogonalizes pairwise within-group coupling $\rho_{\mathrm{bit}}$ from full-profile neighbor familiarity.
2. **Eliminating demonstration-city prompt collisions and ablating sister-city protection on organic world cities (`E25`)**:
   Re-runs the 36-city organic multi-fact benchmark across stock `EleutherAI/pythia-1.4b`, `Qwen/Qwen3-4B-Instruct-2507`, and `meta-llama/Llama-3.1-8B` with dedicated demonstration cities from disjoint countries (`0 / 648` prompt collisions across `train`, `dev`, and `test`), strict `>= 75%` `dev` and `>= 75%` `test` pre-edit admissibility, exact full-word greedy generation scoring, three Fisher preconditioning variants (`entity_grouped`, `per_example`, `unwhitened`), and a **paired within-city ablation comparing `with_sister_98` (`>= 98%` sister-city retention) vs. `without_sister` (no sister-city penalty or gate)**.
3. **Separating Schur-complement inverse-Gram cost $C_{\mathrm{unit}}(z)$ from contrast $R(z)$ at zero preserved-margin drift $\tau = 0.00$ (`E26`)**:
   Tests 32 non-permutation-equivalent `16 x 7` `L/X` pairs (`64` `SubwordSchurNet` contextual residual MLPs) at $\rho_A = 0.25$ ($\rho_{\mathrm{crit}} = \rho_A - \frac{3}{2}\rho_A^2 = 0.15625$) comparing sub-critical $\rho_B = 0.00 < \rho_{\mathrm{crit}}$ vs. super-critical $\rho_B = 0.25 > \rho_{\mathrm{crit}}$ under zero drift ($\tau = 0.00$), exact unseen `(0, 0)` distance-`(1, 1)` profile familiarity (`0` copies, `min Hamming = 1`, `exact 1 distance-1 neighbor` for both edits), and coordinate budgets $K \in \{1, 2, 4, 8, 12, 16, 24, 32, 48, 64\}$ up to full $d_{\mathrm{model}} = 64$.

To establish an immutable external timestamp prior to GPU execution, `study-23/PLAN.md`, `study-23/tables_p23.json`, all execution scripts `study-23/*.py`, and `study-23/PROTOCOL_LOCK.json` are committed and pushed to the public GitHub repository `Rai220/compression_drives_truth_abliteration` **before** launching any `P23` `main` GPU run.

---

## 2. Locked Experimental Designs and Primary Endpoints

### Experiment E24 (`e24_matched_familiarity_qwen_llama.py`)

- **Frozen Tables (`tables_p23.json`)**:
  - Every `16 x 7` table has **16 unique 7-bit rows**, exact `8` ones and `8` zeros in all 7 columns, exact within-group flip-relative correlation $\rho_{\mathrm{bit}}$ on `{0,1,2}` and `{3,4,5}`, **exact `0.000000` correlation on all 15 off-block pairs** (`{0,1,2} x {3,4,5}`, `{0,1,2} x {6}`, `{3,4,5} x {6}`), and strictly distinct canonical 16-row sets (zero row-permutation duplicates).
  - **E24-A (Unseen `(0, 0)` Distance-`(1, 1)` Coupling Ladder)**:
    Both target profiles $p_{\mathrm{coh}}$ and $p_{\mathrm{mix}}$ have `0` neighbor copies, `min Hamming distance = 1`, and `exact 1 neighbor at distance 1`.
    - `Qwen/Qwen3-4B-Instruct-2507`: `12` `L/X` pairs per $\rho_{\mathrm{bit}} \in \{0.00, 0.25, 0.50\}$ (`36` pairs = `72` models).
    - `meta-llama/Llama-3.1-8B`: `12` `L/X` pairs per $\rho_{\mathrm{bit}} \in \{0.00, 0.50\}$ (`24` pairs = `48` models).
  - **E24-B ($2 \times 2$ Combinatorial Profile-Presence Factorial on `Qwen3-4B`)**:
    Crosses `(pres_coh, pres_mix) in {(0,0), (1,0), (0,1), (1,1)}` across fixed pairwise correlation $\rho_{\mathrm{bit}} \in \{0.00, 0.25\}$ with `6` non-permutation-equivalent `L/X` pairs per cell (`8` cells $\times 6$ pairs = `48` pairs = `96` models; `(0,0)` shares the first `6` `E24-A` pairs at $\rho_{\mathrm{bit}} \in \{0.00, 0.25\}$).
- **Editors and Budget Grid**:
  - `fisher_col`, `memit_kv`, and `alphaedit_kv` over $K \in \{1, 2, 4, 8, 16, 32\}$.
  - Empirical pre-edit gradient cosine is recorded separately from $\rho_{\mathrm{bit}}$.
- **Pre-Specified Primary Endpoints & Statistical Unit**:
  - Co-primary endpoints reported side-by-side: (1) **$K = 1$ test pass-rate difference** (`coh - mix`) and (2) **`dev`-selected $K \to$ `test` pass-rate difference** (`coh - mix`), alongside grid rank difference $B = r_{\mathrm{mix}} - r_{\mathrm{coh}}$.
  - Statistical unit: independent non-permutation-equivalent `L/X` world structure (averaging nested `L` and `X` runs per structure before `20,000`-draw bootstrap CIs and exact two-sided binomial sign tests).
  - Primary `E24-A` coupling contrast: difference in (`coh - mix`) pass gap between $\rho_{\mathrm{bit}} = 0.50$ and $\rho_{\mathrm{bit}} = 0.00$ when both target profiles are unseen at distance `(1, 1)`.
  - Primary `E24-B` familiarity contrast: asymmetric presence contrast `[(1, 0) - (0, 1)]` in (`coh - mix`) pass gap at fixed $\rho_{\mathrm{bit}} \in \{0.00, 0.25\}$.
- **Pre-Specified Decision Branches**:
  - **Branch I (Coupling persists under matched unseen familiarity)**: If (`coh - mix`) at $\rho_{\mathrm{bit}} = 0.50$ remains significantly positive ($p < 0.05$ on `Qwen3-4B` and replicated directionally/statistically on `Llama-3.1-8B` and across editors), report within-group gradient coupling as an independent driver of small-budget editability alongside any additive familiarity boost from `E24-B`.
  - **Branch II (Combinatorial profile familiarity accounts for the small-budget gap)**: If (`coh - mix`) collapses near zero across $\rho_{\mathrm{bit}} \in \{0.00, 0.25, 0.50\}$ when both profiles are unseen `(0, 0)` while `E24-B` shows a strong `[(1, 0) - (0, 1)]` familiarity effect at fixed $\rho_{\mathrm{bit}}$, revise the main thesis symmetrically to establish that **training-set combinatorial profile support (neighbor familiarity), rather than pairwise correlation alone, governs small-budget multi-fact editability**.

### Experiment E25 (`e25_organic_cities_sister_ablation.py`)

- **Models & Cities**: Stock `EleutherAI/pythia-1.4b`, `Qwen/Qwen3-4B-Instruct-2507`, and `meta-llama/Llama-3.1-8B` across `36` non-capital cities (`12` countries $\times 3$ cities), `6` donor countries, and `3` attributes (`country`, `language`, `currency`), with `4` train, `4` dev, and `6` test templates per attribute.
- **Controls**:
  1. Dedicated demonstration prefix cities from strictly disjoint countries (`Switzerland, Austria, Portugal, Korea, Egypt, Czechia`) — verified `0 / 648` collisions across all splits.
  2. Strict pre-edit admissibility: `>= 75%` (`3/4`) on `dev` AND `>= 75%` (`5/6`) on `test`.
  3. Exact full-word greedy free-generation evaluation (no 4-character prefix match).
  4. Pre-edit cosine geometry compared across `entity_grouped_fisher`, `per_example_fisher`, and `unwhitened_raw`, plus lexical (`country-language`) vs. non-lexical (`country-currency`, `language-currency`) pair cosines.
  5. **Paired within-city ablation**: `with_sister_98` (`overall >= 98%`, `sister_city >= 98%`, `global_rule >= 98%`) vs. `without_sister` (`non_sister >= 98%`, `global_rule >= 98%`, sister cities excluded from retention penalty and gate; measures both rank gap $B$ and collateral sister-city donor bleed).

### Experiment E26 (`e26_schur_vs_contrast_zero_drift.py`)

- **Networks & Tables**: `32` non-permutation-equivalent `16 x 7` `L/X` pairs (`64` `SubwordSchurNet` contextual residual MLPs with token embeddings, $d_{\mathrm{model}} = 64$, no self-attention): `16` pairs at sub-critical $\rho_B = 0.00 < \rho_{\mathrm{crit}} = 0.15625$ and `16` pairs at super-critical $\rho_B = 0.25 > \rho_{\mathrm{crit}} = 0.15625$ ($\rho_A = 0.25$), exact zero cross-block correlation, and exact unseen `(0, 0)` distance-`(1, 1)` profile familiarity (`0` copies, `min Hamming = 1`, `exact 1 distance-1 neighbor` for both edits).
- **Zero-Drift Grid & Primary Test**:
  - Top-$K$ sum-gradient entity-0 coordinate Adam editing over $K \in \{1, 2, 4, 8, 12, 16, 24, 32, 48, 64\}$ at **strict zero preserved-margin drift ($\tau = 0.00$)**.
  - Pre-specified prediction: contrast `R(z)`, `known_block`, and `min_max_preserved_cos` always favor complete `3-of-3`, whereas **Schur-complement inverse-Gram $C_{\mathrm{unit}}(z)$ flips sign across $\rho_{\mathrm{crit}}$** (favoring incomplete `3-of-4` at $\rho_B = 0.00$ and complete `3-of-3` at $\rho_B = 0.25$).
