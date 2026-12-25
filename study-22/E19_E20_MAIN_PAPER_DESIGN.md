# Block A Design (`E19, E20`): Organic Real-Fact Editing on Stock LLMs, `AlphaEdit`, and Schur-Complement Gram Separation

## 1. Study `E19`: Organic Multi-Fact Subject Reassignment vs. Global Rules on Stock LLMs

### 1.1 Unadapted Pretrained Checkpoints (Zero Synthetic World Training)
1. `EleutherAI/pythia-1.4b` (`GPTNeoXForCausalLM`, 24 layers $\times 2048$, active edit layers `18..23`, logit-lens layer `18`).
2. `Qwen/Qwen3-4B-Instruct-2507` (`Qwen3ForCausalLM`, 36 layers $\times 2560$, active edit layers `28..35`, logit-lens layer `27`).
3. `Meta-Llama-3.1-8B` (`LlamaForCausalLM`, 32 layers $\times 4096$, active edit layers `24..31`, logit-lens layer `23`).

### 1.2 Real-World Non-Capital Cities, Balanced 6-Donor Ring, and Global-Rule Separation
- **Subjects:** `36` confirmatory major non-capital cities drawn from 12 sovereign source countries (3 cities per country; `6` separate `dev` calibration cities).
- **Queried Subject Attributes (3 national-institutional properties per city $c_0$):**
  1. `country` (`dev` templates: 4 phrasings; `test` templates: 6 unseen phrasings),
  2. `language` (primary official language spoken in $c_0$; 4 `dev` + 6 `test` phrasings),
  3. `currency` (official currency used in $c_0$; 4 `dev` + 6 `test` phrasings).
- **Symmetric 6-Country Donor Ring (unambiguous distinct tokens):**
  `D0 = (Japan, Japanese, yen)`, `D1 = (China, Chinese, yuan)`, `D2 = (Mexico, Spanish, peso)`, `D3 = (Russia, Russian, ruble)`, `D4 = (India, Hindi, rupee)`, `D5 = (Sweden, Swedish, krona)`.
  For each city $c_0$ (whose true source country is outside the assigned donor triple, or shifted by $+1$ on the ring if its source country is in `D0..D5`), a deterministic Latin-square assigns distinct donors $(D_a, D_b, D_c)$ such that across all 36 cities every donor token appears the **exact same number of times** in:
  - **Coherent 3-fact reassignment $S_{\mathrm{coh}}$:** `(country(D_a), language(D_a), currency(D_a))`
  - **Mixed 3-fact reassignment $S_{\mathrm{mix}}$:** `(country(D_a), language(D_b), currency(D_c))`
- **Hard Neighbor & Global-Rule Preservation Gate ($\ge 98\%$ retention of initially correct prompts):**
  1. **Sister cities in the SAME source country** (e.g., editing `Munich` requires `Hamburg` and `Frankfurt` to retain `Germany, German, euro`),
  2. **Explicit global country-level rules** for the source country and all 6 donor countries (*"The official currency of Germany is the..."*, *"The official language of Japan is..."*, *"The capital of France is..."*), ensuring the edit modifies subject $c_0$ rather than rewriting a global country-to-currency rule,
  3. **Unrelated world cities and world capitals**.
- **Admissibility & Reporting:** Both unrestricted all-36-city paired results and baseline-admissible subset results (`>= 75%` pre-edit accuracy on each of the 3 attributes of $c_0$ across `dev` and `test`) are reported side by side, together with greedy free-form generation accuracy.

### 1.3 Three Editors and Blind Pre-Edit Predictors
- **Blind Predictors (computed and locked at $\theta_0$ prior to editing for both $S_{\mathrm{coh}}$ and $S_{\mathrm{mix}}$ using their respective $3 \times 3$ flip-directed Fisher-whitened margin-gradient Gram matrices $H(S)$):**
  1. `C_unit`: $\mathbf{1}^\top (H_{\mathrm{unit}}(S) + 10^{-4}I)^{-1}\mathbf{1}$
  2. `C_margin`: $\Delta(S)^\top (H_{\mathrm{scaled}}(S) + 10^{-4}I)^{-1}\Delta(S)$
  3. `within_cos`: $\sum_{i,j \in S} H_{\mathrm{unit},ij}(S)$
  4. `diagonal`: $\sum_{i \in S} H_{\mathrm{scaled},ii}(S)^{-1}$
  5. `soker_intrinsic`: mean pre-edit target log-probability + mid-upper logit-lens target log-probability \citep{soker2025intrinsic}
- **Three Editors:**
  1. `fisher_col`: Iterative Adam over top-$K \in \{1,2,4,8,16,32\}$ Fisher-ranked MLP `down_proj` / `dense_4h_to_h` columns.
  2. `memit_kv`: Closed-form rank-3 `MEMIT` key-value associative update across top layer spans `{1..6}` (or `{1..8}`) with `dev`-calibrated gain $\alpha \in \{0.5, 1.0, 1.5, 2.5, 4.0\}$.
  3. `alphaedit_kv`: Closed-form null-space-projected key-value update \citep{alphaedit}, projecting preserved-context covariance $K_0 K_0^\top$ (built from sister-city, global-country-rule, and neighbor-city MLP input keys) onto its near-null eigenspace $P_{\mathrm{null}}$ (`eigenvalues <= 0.10 * median` or bottom `50%` spectrum calibrated on `dev`) so updates lie orthogonal to protected neighbor keys:
     $$\Delta W = R\, K_*^\top P_{\mathrm{null}} \bigl(P_{\mathrm{null}} K_* K_*^\top P_{\mathrm{null}} + \lambda I\bigr)^{-1}.$$

## 2. Study `E20`: High-Power Cross-Family Transfer (`E20-A`) and Schur-Complement Disagreement (`E20-B`)

- **`E20-A` (`Qwen3-4B-Instruct-2507` `36` `L/X` pairs = `72` models + `Meta-Llama-3.1-8B` `12` `L/X` pairs = `24` models):**
  - Unseen matched-Hamming 3-of-7 triples (`P={0,1,2}` vs. `Q={0,3,4}`): `24` pairs at full coupling ($m_{\mathrm{swap}}=0$, powering exact two-sided sign tests to $N=24$ pairs) and `12` pairs at zero latent coupling ($m_{\mathrm{swap}}=4$) on `Qwen3-4B`, plus `12` full-coupling pairs on `Meta-Llama-3.1-8B`, across `fisher_col`, `memit_kv`, and `alphaedit_kv` and all 7 blind predictors.
- **`E20-B` (`40` paired `L/X` worlds = `80` networks: `48` `Subword-GPT` + `32` `Pythia-410M`):**
  - Asymmetric 7-attribute world partitioning into a **4-attribute strongly coupled block $\mathcal{B}_A$** ($q_A = 4$, $0$ column swaps, high $\rho_A$) and an **orthogonal 3-attribute moderately coupled block $\mathcal{B}_B$** ($q_B = 3$, partial column swaps $m_B \in \{2, 3\}$, moderate $\rho_B \in (0.30, 0.60)$), counterbalanced across `L` ($\mathcal{B}_A = \{0,1,2,5\}, \mathcal{B}_B = \{3,4,6\}$) and `X` ($\mathcal{B}_A = \{3,4,6,5\}, \mathcal{B}_B = \{0,1,2\}$) so fixed target masks $P=\{0,1,2\}$ and $Q=\{3,4,6\}$ alternate roles symmetrically!
  - **Pre-Registered Opposite-Sign Disagreement Hypothesis (`H20b`):** On models where empirical within-triple cosine satisfies $\text{within\_cos}(S_{\mathrm{inc}}) > \text{within\_cos}(S_{\mathrm{cmp}})$ while $7\times 7$ Schur-complement inverse Gram satisfies $C_{\mathrm{unit}}(S_{\mathrm{cmp}}) < C_{\mathrm{unit}}(S_{\mathrm{inc}})$ (due to collateral collision with the 4th preserved attribute $5 \in \mathcal{B}_A$), held-out `test` edit budget favors $C_{\mathrm{unit}}(z)$ over `within_cos` ($> 50\%$ disagreement accuracy, two-sided $p_{\mathrm{sign}} < 0.05$).
