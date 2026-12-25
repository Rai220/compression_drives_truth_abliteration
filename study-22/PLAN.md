# Series P22 Pre-Registration (`kross-cdt22-20261225`, `E19–E23`): Organic Real-Fact Editing, Schur-Complement Gram Separation, and Factorial Controls at 8B Scale

## 1. Purpose and Scope

Series `P22` executes the complete prospective experimental program specified across the Main Paper and Companion Papers `A–C`:

1. **Block A — Main Paper (`E19, E20`):**
   - **`E19` (`e19_organic_real_facts.py`):** Tests equal-cardinality multi-fact editing and pre-edit blind prediction directly on **unadapted stock pretrained checkpoints** across three distinct model families (`EleutherAI/pythia-1.4b`, `Qwen/Qwen3-4B-Instruct-2507`, and `Meta-Llama-3.1-8B`) over `36` real-world non-capital cities without any synthetic world fine-tuning. Separates subject-property reassignment from global country-rule editing by enforcing retention across both sister cities in the source country and explicit country-level rules, comparing iterative Fisher MLP-column editing, closed-form `MEMIT`, and null-space-projected `AlphaEdit`.
   - **`E20` (`e20_schur_and_dense_transfer.py`):**
     - **`E20-A`:** High-power `36`-pair (`72`-checkpoint) unseen-triple cross-family transfer on standard full-attention `Qwen/Qwen3-4B-Instruct-2507` (`24` full-coupling `m_swap=0` pairs + `12` zero-coupling `m_swap=4` pairs) and `12` pairs (`24` checkpoints) on `Meta-Llama-3.1-8B` across Fisher MLP-column, `MEMIT`, and `AlphaEdit`.
     - **`E20-B`:** Prospective Schur-complement collateral collision test (`40` paired `L/X` seeds = `80` networks across two-block `Subword-GPT` and `Pythia-410M`) contrasting an incomplete `3-of-4` edit inside a strongly coupled 4-attribute block ($\rho_A > \rho_B$, leaving one strongly coupled sibling preserved) against a complete `3-of-3` edit inside a moderately coupled 3-attribute block—forcing full inverse Gram $C_{\mathrm{unit}}(z) = z^\top H^{-1}z$ and pairwise `within_cos` into opposite-sign predictions.

2. **Block B — Companion Papers A, B, and C (`E21, E22, E23`):**
   - **`E21` (Companion A — `8.056B` 40-Layer Dense $2 \times 3$ Entity-Free Restoration Factorial):** Crosses `{local r0 retraction, full K-role conversion}` $\times$ `{entity-free neighbor-only practice (0 exposures of c*), branch-consistent r1..11(c*) practice, stale-prior r1..11(c*) practice}` across `6` scratch-trained `8.056B` worlds $\times$ $K \in \{1, 12\}$ under `FP32MasterAdamW`.
   - **`E22` (Companion B — `8.093B` 128-Expert / `2,048`-Expert MoE True Zero-Shot Transfer & Random-Caucus Control):** Adds `16` **pretrain-zero-shot** entities per sector (`100:0` Orthodox during pretraining, `0` minority exposures) alongside `16` router-SFT-held-out `60:22:18` entities across `6` scratch-trained `8.093B` MoE worlds, and benchmarks `Targeted Forced-Routing` (with strict `db_shield` exclusion across all 128 experts) against both `Standard SFT` and an **activation-frequency-matched Random-Caucus Forced-Routing** control (`6` non-$D_A$, non-$D_B$ experts).
   - **`E23` (Companion C — Margin-Matched `AUC(+M_0) ≈ 0.50` Within-Sector $2 \times 2$ Provenance Audit vs. `DEED`):**
     - **`E23-A` (`8.056B` Dense, `6` scratch worlds, `24` items/world = `144` audits):** Within-vocabulary $2 \times 2$ design crossing `{early organic, late post-hoc override}` $\times$ `{coupled K=12, isolated K=1}` with exact equalized $r_0$ exposure counts and `dev`-calibrated post-hoc margin matching so static $M_0$ distributions overlap (`|AUC(+M_0) - 0.50| <= 0.12`), benchmarking static $\pm M_0$, zero-gradient `DEED` hidden-state Mahalanobis/cosine feature classifiers, cross-role consistency, post-step unteaching $-W_{\mathrm{post}}$, and **entity-disjoint soft-KL relaxation** $H_{\mathrm{soft,disjoint}}$.
     - **`E23-B` (`8.093B` 128-Expert MoE, `6` scratch worlds):** Within-Sector-II margin-matched post-hoc SFT override vs. organic Orthodox entities (`AUC(+M_0)` calibrated near `0.50` on `dev`), comparing static $+M_0$, `DEED` hidden/router-gate distributional probes, and 20-step pure-router-gate unteaching ($\Delta M_{20}$ and tail $-W_{11..20}$), plus direct tail-expert (`ranks 7..128`) freeze ablation to test `H15c-2` localization.

## 2. Deterministic Execution, Seed Separation, and Statistical Standards

- **Disjoint Seeds:**
  - `E19`: `dev` cities (`6` calibration cities) disjoint from `main` cities (`36` confirmatory cities, deterministic seed `220101`).
  - `E20-A`: `dev` `220201..220202`; `main` `Qwen3-4B` `220301..220336` (`36` `L/X` pairs = `72` models), `main` `Llama-3.1-8B` `220401..220412` (`12` `L/X` pairs = `24` models).
  - `E20-B`: `dev` `220501..220502`; `main` `Subword-GPT` `220601..220624` (`24` pairs = `48` models) + `Pythia-410M` `220701..220716` (`16` pairs = `32` models; `80` total collision networks).
  - `E21`: `dev` `221000`; `main` `221101..221106` (`6` `8.056B` Dense worlds $\times 2$ $K$-levels).
  - `E22` + `E23-B`: `dev` `222000`; `main` `222101..222106` (`6` `8.093B` 128-Expert MoE worlds).
  - `E23-A`: `dev` `223000`; `main` `223101..223106` (`6` `8.056B` Dense worlds).
- **Bit-Exact `A/A` Gate:** Every script executes a two-pass identical-seed `A/A` SHA-256 determinism verification on `dev` prior to confirmatory `main` runs (`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TF32=False`).
- **Primary Inference:** Paired across independent worlds (or paired `S_coh` vs. `S_mix` on identical city/world units in `E19`), reporting mean, $95\%$ paired percentile bootstrap CI (`20,000` `PCG64` resamples, seed `20261225`), and exact two-sided binomial sign test $p_{\mathrm{sign}}$ (ties excluded), with symmetric reporting of confirmed, directional, inconclusive, and falsified outcomes.
