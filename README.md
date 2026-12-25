# When Are Coherent Knowledge Edits Cheaper? Data Structure, Fisher Geometry, and Equal-Cardinality Revision in Language Models

**Main Paper, Three-Paper Companion Series, Experimental Code, and Zero-Dependency Verification Suite**

*Continuation of [Truth as a Compression Artifact in Language Model Training](https://arxiv.org/abs/2603.11749v4) (`arXiv:2603.11749v4`, NeurIPS 2026; base repository: [`Rai220/compression-drives-truth`](https://github.com/Rai220/compression-drives-truth))*

---

## Papers in This Release

1. **Main Paper (`paper/main.pdf`, [LaTeX source](paper/main.tex)):**
   *When Are Coherent Knowledge Edits Cheaper? Data Structure, Fisher Geometry, and Equal-Cardinality Revision in Language Models*
   - Tests whether pre-edit Fisher and Jacobian geometry predicts which of two equal-cardinality behavioral updates on identical weights requires a smaller structural budget (`Series S2, S3, S4-1, S5-1, S5-4, S6, S8, S9, E16–E20`), derives a closed-form two-block Sherman--Morrison tangent-cost prediction ($c(a)+c(b) > c(a+b)$, slack-shifted whole-vs.-part inversion at $\rho^*(\tau) = (1+\tau)/2$, and Schur-complement collateral collision $3\rho_A^2 > 2(\rho_A - \rho_B)$), verifies all three analytical branches and blind 7-predictor / 3-editor showdowns across `344 + 176 = 520` newly trained checkpoints (`E16–E18, E20-A/B`) plus `108` organic real-world multi-fact city edits on three unadapted stock LLMs (`E19`), and maps where prequential description length diverges from post-hoc edit cost (`E1, E4, E18-B`).

2. **Companion Paper A (`companion/paper_a_scaling_and_consequences.pdf`, [LaTeX source](companion/paper_a_scaling_and_consequences.tex)):**
   *Scratch Scaling up to 8.06B Parameters, Learned Autoregressive Transitions, and Cross-Consequence Restoration Under Localized Retraction*
   - Covers vertical scratch scaling of dense causal transformers from `10.83M` to `8.056B` (`40 x 4096` under `FP32MasterAdamW`, `E3-A, E11-A, E13-A`), causal chain transition costs (`E2`), consequence branching depth $K \in \{1..12\}$ and cross-consequence restoration during continued practice (`S7, E5, E7, E8, E11-B, E13-B`), a prospective $2\times 3$ practice factorial across `12` fresh `8.056B` scratch checkpoints separating entity-free shared-readout repair (`58.33%` at `0` exposures of $c^*$) from cross-consequence reinforcement (`91.67%`) and stale-label re-teaching (`0.00%` vs. `91.67%`, `E21`), and inference-time reasoning and provenance bridges (`S4-2, S9-S11, P17`).

3. **Companion Paper B (`companion/paper_b_moe_routing.pdf`, [LaTeX source](companion/paper_b_moe_routing.tex)):**
   *Router-Controlled Minority Doctrines and Reasoning-Phase Subspaces in Sparse Mixture-of-Experts Models*
   - Covers two-dimensional reasoning-phase subspaces and the early semantic funnel in dual-mode MoE models (`S4-3..5, S5-2..3, E6, E9`, including the falsification of `H9a` at $\cos_{\mathrm{R}} = 0.9528$), counterfactual expert projections in 256-expert `Qwen4-35B-A3B` (`E10`), scratch pretraining of `4.002B` (`960` experts, `70:30`, `E12`) and `8.093B` (`2,048` experts, `60:22:18`, `E14`) sparse MoE transformers with router-only transfer ($+81.94$ and $+71.53$ pp), and prospective `8.093B` MoE controls (`E22`) establishing pure router-gate transfer to true pretraining-zero-shot `100:0` entities (`54.69%` vs. `4.43%`, `+50.26` pp, `6/6` worlds) and 6-expert targeted surgery vs. frequency-matched random-caucus overwrite (`55.00%` vs. `99.17%`, `-44.17` pp, `6/6` worlds, `0` $D_B$ shield overlap).

4. **Companion Paper C (`companion/paper_c_edit_provenance.pdf`, [LaTeX source](companion/paper_c_edit_provenance.tex)):**
   *Auditing Synthetic Edit History in 8B Dense and MoE Transformers: Static Margin Baselines, Cross-Role Consistency, and Dynamic Unteaching*
   - Covers post-hoc synthetic edit-history detection across `108 + 144 = 252` assertions on `8.056B` Dense (`E15-A, E23-A`) and `288 + 192 = 480` regions on `8.093B` 128-Expert MoE (`E15-B, E23-B`), reporting `E15-A/B` static and cross-role baselines alongside prospective within-vocabulary margin-matched $2\times 2$ audits (`E23-A` with exact `120` post-train $r_0$ exposures vs. zero-gradient `DEED` at `0.9907` / `0.8160` and entity-disjoint soft-KL relaxation at `0.9120` / `0.7361`; `E23-B` within-Sector-II margin-matched MoE audit where router $\Delta M_{20}$ drops to `0.4889` while `DEED` reaches `0.7376`, plus direct `H15c-2` tail-expert `ranks 7..122` masking lowering counter-6-way recovery from `60.42%` to `48.61%`).

- **Master Ledger & Symmetric Hypothesis Registry:** [`STATUS.md`](STATUS.md)
- **Single-Command Zero-Dependency Verifier (`15/15` suites, Python 3 stdlib only):** [`verify_all.py`](verify_all.py)

---

## Principal Findings and Verified Boundaries

1. **Equal-Cardinality Edit Asymmetry, Blind Predictor Showdown, and Cross-Family Transfer ([Main Paper](paper/main.pdf)):**
   - In paired `linked` vs. `shuffled` worlds (`S2`), coherent 9-answer replacement passes within $K \le 4$ scalar weights in `9/12` vs. `2/12` worlds (`p_sign = 0.0391` on binary $K \le 4$ pass; `0.146` on full-grid rank difference), whereas background permutation inverts the outcome to `0/12` vs. `11/12` (`p_sign = 0.00049`), yielding rank interaction $D_w = +6.67\;[+4.67, +8.50]$ (`+3.33` on shared two-token subwords without private entity rows in `S4-1`; `+3.08` in `Pythia-410M` free generation in `S5-1`; **`+3.25` across `12/12` `Qwen3-4B` worlds in `E18-B`**; `+3.17` on `arXiv:2603.11749v4` `derivative_poly` checkpoints in `S6`).
   - Removing cardinality confounds on **identical model weights** (`S8, S9, E16, E18-A, E20-A`), a single Fisher-selected MLP output column ($K = 1$) flips a coherent 3-answer triple vs. a mixed 3-answer triple in **`26/48` vs. `4/48`** `Pythia-410M` models (`S8-4`, 24 `L/X` pairs; `dev`-selected $K \to \text{test}$: **`34/48` vs. `20/48`**, `+29.17` pp, `p_sign = 0.0266`; replication `S8-10`: **`31/48` vs. `9/48`**), **`25/48` vs. `4/48`** `Pythia-1.4B` models (`S9`, verified by [`anc/verify_series9.py`](anc/verify_series9.py)), and on unseen matched-Hamming triples at full coupling in **`16/24` vs. `7/24`** `Pythia-410M` (`E16`, $B = +1.25\;[+0.08, +2.33]$, `p_sign = 0.0386`), **`16/24` vs. `8/24`** hybrid Gated-DeltaNet `Qwen3.5-0.8B-Base` (`E18-A`, $B = +1.00\;[+0.04, +2.04]$), **`36/48` vs. `14/48`** `Qwen3-4B-Instruct-2507` (`E20-A`, `+45.83` pp, `p_sign = 0.0000305`, $B = +0.73\;[+0.33, +1.19]$, `p = 0.000145`, vanishing to `15/24` vs. `15/24` at $m_{\mathrm{swap}} = 4$), and **`21/24` vs. `10/24`** `Meta-Llama-3.1-8B` (`E20-A`, `+45.83` pp, `p_sign = 0.00781`, $B = +0.79\;[+0.12, +1.50]$, `p = 0.03906`).
   - **Prospective blind predictor showdowns (`E16, E20-A`), Schur-complement disagreement (`E20-B`, `80` models), organic stock-LLM boundary (`E19`), and slack sign-inversion (`E17`, `200` models):** Across `72` `Pythia-410M` (`E16`) and `72` `Qwen3-4B` (`E20-A`) models, gradient Gram geometry leads under iterative Fisher column editing (`65.28%` / `66.67%` vs. `47.22%` / `45.83%` diagonal), whereas `Soker et al. (2025)` intrinsic features jump to #1 under both single-shot closed-form `MEMIT` (**`65.28%`** on `Pythia-410M`, **`61.11%`** on `Qwen3-4B`) and null-space `AlphaEdit` (**`59.72%`** on `Qwen3-4B`). In `E20-B`, Schur-complement collateral collision ($3\rho_A^2 > 2(\rho_A - \rho_B)$) forces `C_unit(z)` and `within_cos` into opposite signs on `70/80` networks, where **`C_unit(z)` scores `83.57%` (`47/0/23`) vs. `16.43%` (`0/47/23`) for `within_cos`** ($p = 5.96\times 10^{-8}$). On unadapted organic multi-fact cities (`E19`, `36` cities $\times 3$ stock LLMs), pre-edit gradient cosines favor coherent country packages on every admissible city ($+0.047\text{..}+0.063$, $p \le 2.4\times 10^{-4}$), while enforcing $\ge 98\%$ retention on sister cities blocks country-level shortcuts, keeping rank gains near zero on `Pythia-1.4B` and `Llama-3.1-8B` and directional under `AlphaEdit` on `Qwen3-4B` ($B = +0.31$, `12/4/16`, $p = 0.0768$). In `E17`, equal-cardinality splits (`3 vs. 2+1`) never invert sign for any $\bar{\rho}_{\mathrm{emp}} > 0$, whereas whole-vs.-part edits (`3 vs. 1`) invert cleanly across $\rho^*(\tau) = (1+\tau)/2 \in \{0.50, 0.625, 0.75\}$.
   - **Boundary between online code length and post-hoc edit cost (`E1, E4, E18-B`):** Rissanen prequential code savings hold for coherent rules across all four `E1` regimes (`-2,592` to `-3,986` bits) and on `Qwen3-4B` (`E4`, `-1,630.4` bits, `12/12` worlds), whereas unconstrained two-part `zlib` weight-delta code in `E1` is *longer* for the rule in `11/12` worlds (`+116,835` bits, `p = 0.00635`). Common-editor follow-up `E18-B` (`24` `Qwen3-4B` models at `12/12` baseline admissibility) shows that `E4`'s strict tie (`0.00`, `7/12` vs. `3/12` admissible) stemmed jointly from baseline censoring and rank-8 LoRA step-dose editing (`+1.25`, `p = 0.0654` vs. **`+3.25` across `12/12` worlds, `p = 0.00049`** for Fisher MLP-column selection on identical weights, difference `+2.00` steps, `p = 0.00781`).

2. **Scratch Scaling to 8.06B and Cross-Consequence Restoration ([Companion A](companion/paper_a_scaling_and_consequences.pdf)):**
   - Upgrading scratch training from pure BF16 (`E11-A`, `5.33%` retention on `8,192` archive facts at `4.079B`) to `FP32MasterAdamW` with $T_{2400} = 19.66\text{M}$ tokens (`E13-A`) brings `8,192`-fact archive retention to **`100.00%`** across all five scales (`10.83M` to `8.056B`). Group-mean zero-label `2-XOR` induction rises from `51.72%` to `59.60%`; while strict 5-point monotonicity holds in `0/6` individual worlds (`8B - 4B = +0.65` pp, `p = 0.6875`), the per-world linear regression slope on $\log_{10}(\text{parameters})$ is positive in **`6/6` worlds** (mean **`+2.63` pp/decade**, `p_sign = 0.03125`).
   - During background practice that omits direct `r0(c*)` supervision while presenting other roles `r1..r11` of entity `c*`, local `r0` retraction restores the prior `r0` answer at **`78.13%`** (`E7`, $K=12$ vs. `28.13%` at $K=1$, `p = 0.00195`), **`60.00%`** (`E8`, difference-in-differences `+60.0` pp, `p = 0.0215`), and **`91.67%`** at both `4.079B` (`E11-B`) and `8.056B` (`E13-B`, vs. `0.00%` and `8.33%` at $K=1$). Prospective $2\times 3$ factorial `E21` (`12` fresh `8.056B` checkpoints, identical forked weights) proves both mechanisms directly: after $K=12$ full conversion, `branch_consistent_r1_11` stays at **`0.00%`** across `6/6` worlds whereas `stale_prior_r1_11` re-teaches **`91.67%`** (`+91.67` pp, `p = 0.03125`); after $K=12$ local retraction, **`entity_free_neighbors_only` (`0` exposures of $c^*$)** already rebounds to **`58.33%`** via shared-readout repair (vs. `0.00%` at $K=1$ and `12.50%` after full conversion), and `branch_consistent_r1_11` adds `+33.33` pp to reach **`91.67%`**.

3. **Router-Controlled Minority Doctrines in Sparse MoE ([Companion B](companion/paper_b_moe_routing.pdf)):**
   - Tuning router gate weights alone (`0.0368%` of `4.002B` 64-MoE in `E12`; `0.0389%` of `8.093B` 128-MoE in `E14, E22`) with all routed experts frozen transfers minority doctrines to `16` courier-held-out regions at **`84.03%` vs. `2.08%`** (`+81.94` pp, `6/6` worlds, `p = 0.03125`) and **`71.96%` vs. `0.43%`** (`+71.53` pp, `6/6` worlds, `p = 0.03125`), and in `E22` transfers to **true pretraining-zero-shot `100:0` entities (`0` minority exposures in pretraining or SFT)** at **`54.69%` vs. `4.43%`** exact 6-way accuracy (**`+50.26` pp, `6/6` worlds, `p = 0.03125`**).
   - In `E14`, top-4 expert Jaccard between $D_A$ and $D_B$ is `0.1344` vs. `0.1741` in noise (`p = 0.375`; $< 0.25$ in `6/6` worlds, `p = 0.03125`). In prospective 3-arm `E22` (`0` $D_B$ shield overlap, `100.00%` preserved $D_B$), overwriting `6` profiled $D_A$ experts cuts caucus-masked $D_A$ output below a frequency-matched random-6-expert overwrite control in **all `6/6` worlds** (**`55.00%` vs. `99.17%`**, `-44.17` pp, `p = 0.03125`; `-26.67` pp vs. `Standard SFT` `81.67%`, `4/2/0`, `p = 0.6875`).

4. **Synthetic Edit-History Diagnostics in 8B Models ([Companion C](companion/paper_c_edit_provenance.pdf)):**
   - On `8.056B` Dense (`E15-A`), post-step unteaching work $W$ separates late single-role overrides $C$ (`3.885` nats) from coupled $K=12$ beliefs $G$ (`7.444` nats) in `6/6` worlds (`macro-AUC(-W) = 0.7778`, `-W - 4H = 0.8009`, cross-role consistency `0.9167`; `C vs T = 0.6111`). In prospective single-vocabulary $2\times 2$ `E23-A` (`144` statements, exact `120` post-train $r_0$ exposures), zero-gradient `DEED` leads on coupled $C_{K=12}\text{ vs. }G_{K=12}$ (**`0.9907`**) and pooled across all cohorts (**`0.8160`** vs. `0.8009` entity-disjoint $H_{\mathrm{soft}}$ and `0.7442` $-W_{\mathrm{post}}$), while entity-disjoint soft-KL relaxation (`0` queries on $c_{\mathrm{audit}}$) reaches **`0.7361`** on isolated $C_{K=1}\text{ vs. }T_{K=1}$ (vs. `0.6898` `DEED` and `0.6343` $-W_{\mathrm{post}}$).
   - On `8.093B` 128-MoE, `E15-B` showed `dev`-calibrated static `+M_0 = 1.0000` (`M_0 - M_20 = 0.9889`) due to cross-sector SFT margin inflation. In within-Sector-II margin-matched `E23-B` ($\texttt{AUC}(+M_0) = 0.4495$), 20-step router margin drop falls to chance (**`0.4889`**, $-W_{\mathrm{tail}} = 0.6081$) while `dev`-aligned zero-gradient `DEED` reaches **`0.7376 [0.6582, 0.8490]`**; masking tail experts (`ranks 7..122`) after top-6 $D_A$ overwrite causally lowers counter-6-way recovery from **`60.42%` to `48.61%`** (`-11.81` pp, `4/0/2`, `p = 0.125`).

---

## Quick Verification (Zero External Dependencies, `< 3s`)

Recompute all primary means, $95\%$ paired bootstrap confidence intervals (cross-checked against independent stdlib bootstrap / exact $6^6$ multiset enumeration), exact two-sided binomial sign tests, sharded `S8` checksums, W&B run receipts, and SHA-256 protocol locks using **only the Python 3 standard library**:

```bash
python3 -I -S verify_all.py
```

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| [`paper/`](paper/) | Focused main paper ([`paper/main.pdf`](paper/main.pdf), [`paper/main.tex`](paper/main.tex)), bibliography, 42 vector PDF figures (`paper/figures/`), manuscript-vs.-JSON verifier [`paper/verify_paper_numbers.py`](paper/verify_paper_numbers.py), and deterministic figure script [`paper/generate_figures_en.py`](paper/generate_figures_en.py). |
| [`companion/`](companion/) | Three self-contained companion papers (`paper_a_scaling_and_consequences.pdf`, `paper_b_moe_routing.pdf`, `paper_c_edit_provenance.pdf`) and XeLaTeX sources. |
| [`STATUS.md`](STATUS.md) | Series-by-series ledger (`S1–S11`, `P17`, `E1–E23`) and symmetric registry of confirmed, directional, and falsified hypotheses. |
| [`verify_all.py`](verify_all.py) | Master zero-dependency Python 3 stdlib verification suite executing all `15/15` standalone verifiers. |
| [`anc/`](anc/) | Empirical CSV/JSON aggregates (including sharded `< 700 KB` `anc/s8_parts/` and [`anc/s9_pythia14b.json`](anc/s9_pythia14b.json) with SHA-256 manifests) and standalone stdlib verifiers for `S2–S9`. |
| [`series1_2/`](series1_2/) | Training, probing, and paired `world_shift` / `rederive` scripts and per-world JSON measurements for `S1–S2`. |
| [`study-17/`](study-17/) | Series `P17` (`1B` scratch transformers & open-checkpoint provenance, rule renaming, continuation pilots, and `verify_p17.py`). |
| [`study-18/`](study-18/) | Series `P18` (`E1–E10`): MDL (`GPT` `10.7M–1.01B`), learned transition cost, branching depth $K \in \{1..12\}$, `Qwen3-4B` dissonance, `Qwen4-35B-A3B` 2D surgery & 256-expert projections (`verify_p18.py`). |
| [`study-19/`](study-19/) | Series `P19` (`E11–E12`): `4.079B` 36-layer Dense & `4.002B` 64-Expert (`960`-expert) MoE trained from scratch, raw observations (`p19-observations.tar.zst`), and `verify_p19.py`. |
| [`study-20/`](study-20/) | Series `P20` (`E13–E15`): `8.056B` 40-layer Dense (`FP32MasterAdamW`) & `8.093B` 128-Expert (`2,048`-expert) MoE trained from scratch, `E15` edit-history audit, raw observations (`p20-observations.tar.zst`), and `verify_p20.py`. |
| [`study-21/`](study-21/) | Series `P21` (`E16–E18`): prospective blind 7-predictor showdown (`Pythia-410M`, Fisher vs. `MEMIT`), slack-shifted sign inversion across 200 networks, cross-family transfer (`Qwen3.5-0.8B-Base`, `Qwen3-4B`), raw archive (`p21-observations.tar.zst`), and `verify_p21.py`. |
| [`study-22/`](study-22/) | Series `P22` (`E19–E23`): organic multi-fact stock-LLM editing (`Pythia-1.4B`, `Qwen3-4B`, `Llama-3.1-8B`), high-power `Qwen3-4B`/`Llama-3.1-8B` 3-editor transfer & Schur-complement collision (`80` models), `8.056B` Dense $2\times 3$ entity-free restoration & $2\times 2$ `DEED` audit, `8.093B` 128-MoE zero-shot router transfer, random-caucus & tail-expert controls, raw archive (`p22-observations.tar.zst`), and `verify_p22.py`. |

---

## Citation

```bibtex
@article{krestnikov2026edits,
  title   = {When Are Coherent Knowledge Edits Cheaper? Data Structure, Fisher Geometry, and Equal-Cardinality Revision in Language Models},
  author  = {Krestnikov, Konstantin},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/Rai220/compression_drives_truth_abliteration}
}

@inproceedings{krestnikov2026compression,
  title     = {Truth as a Compression Artifact in Language Model Training},
  author    = {Krestnikov, Konstantin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2603.11749},
  archivePrefix = {arXiv}
}
```

## License

Released under the [MIT License](LICENSE). Model weights, external datasets, and credentials are excluded from version control.
