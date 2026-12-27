# When Are Coherent Knowledge Edits Cheaper? Data Structure, Fisher Geometry, and Equal-Cardinality Revision in Language Models

**Main Paper, Three-Paper Companion Series, Experimental Code, and Zero-Dependency Verification Suite**

*Continuation of [Truth as a Compression Artifact in Language Model Training](https://arxiv.org/abs/2603.11749v4) (`arXiv:2603.11749v4`, NeurIPS 2026; base repository: [`Rai220/compression-drives-truth`](https://github.com/Rai220/compression-drives-truth))*

---

## Papers in This Release

1. **Main Paper (`paper/main.pdf`, [LaTeX source](paper/main.tex)):**
   *When Are Coherent Knowledge Edits Cheaper? Data Structure, Fisher Geometry, and Equal-Cardinality Revision in Language Models*
   - Tests whether pre-edit Fisher and Jacobian geometry predicts which of two equal-cardinality behavioral updates on identical weights requires a smaller structural budget (`Series S2, S3, S4-1, S5-1, S5-4, S6, S8, S9, E16–E20, E24–E29`), analyzes a closed-form two-block Sherman--Morrison tangent-cost model ($c(a)+c(b) > c(a+b)$, slack-shifted partial-vs.-whole order inversion under $\rho^*(m,\tau) = (1+\tau)/(m+1-(m-1)\tau)$, and Schur-complement collateral collision $3\rho_A^2 > 2(\rho_A - \rho_B)$) together with where sample-level off-block correlations depart from idealized block orthogonality, evaluates `520` `P21–P22` checkpoints (`E16–E18, E20-A/B`) plus externally pre-registered Series `P23` (GitHub commit `949044cf1980766cf90abcfae6831b5804ab49cf`: `192` distinct familiarity-orthogonalized `Qwen3-4B` / `Llama-3.1-8B` checkpoints in `E24-A/B`, `108` collision-free organic city sister-protection ablations on three unadapted stock LLMs in `E25`, and `64` zero-drift unseen-profile Schur-vs.-contrast networks in `E26`) and Series `P24` (GitHub commit `ccdcdd6642c71c49bd3bf7ed8bb08f096e36adde`: `192` orbit-matched `Qwen3-4B` / `Llama-3.1-8B` checkpoints across `40` higher-order Hamming-support-matched orbits in `E27`, `80` one-sided vs. two-sided norm-vs.-selection MLPs + `140` $m$-of-$4$ partial-block MLPs in `E28`, and `108` decoupled $2\times 2$ split-sealed organic city locality trials in `E29`), and maps where prequential description length diverges from post-hoc edit cost (`E1, E4, E18-B`).

2. **Companion Paper A (`companion/paper_a_scaling_and_consequences.pdf`, [LaTeX source](companion/paper_a_scaling_and_consequences.tex)):**
   *Scratch Scaling up to 8.06B Parameters, Learned Autoregressive Transitions, and Cross-Consequence Restoration Under Localized Retraction*
   - Covers vertical scratch scaling of dense causal transformers from `10.83M` to `8.056B` (`40 x 4096` under `FP32MasterAdamW`, `E3-A, E11-A, E13-A`), causal chain transition costs (`E2`), consequence branching depth $K \in \{1..12\}$ and cross-consequence restoration during continued practice (`S7, E5, E7, E8, E11-B, E13-B`), a $2\times 3$ practice factorial across `12` fresh `8.056B` scratch checkpoints separating entity-free shared-readout repair (`58.33%` at `0` exposures of $c^*$) from cross-consequence reinforcement (`91.67%`) and stale-label re-teaching (`0.00%` vs. `91.67%`, `E21`), and inference-time reasoning and provenance bridges (`S4-2, S9-S11, P17`).

3. **Companion Paper B (`companion/paper_b_moe_routing.pdf`, [LaTeX source](companion/paper_b_moe_routing.tex)):**
   *Router-Controlled Minority Doctrines and Reasoning-Phase Subspaces in Sparse Mixture-of-Experts Models*
   - Covers two-dimensional reasoning-phase subspaces and the early semantic funnel in dual-mode MoE models (`S4-3..5, S5-2..3, E6, E9`, including the falsification of `H9a` at $\cos_{\mathrm{R}} = 0.9528$), counterfactual expert projections in 256-expert `Qwen4-35B-A3B` (`E10`), scratch pretraining of `4.002B` (`960` experts, `70:30`, `E12`) and `8.093B` (`2,048` experts, `60:22:18`, `E14`) sparse MoE transformers with router-only transfer ($+81.94$ and $+71.53$ pp), and `8.093B` MoE controls (`E22`) establishing pure router-gate transfer to pretraining-zero-shot `100:0` entities (`54.69%` vs. `4.43%` per-field 6-way accuracy, `+50.26` pp, `6/6` worlds; exact joint 6-tuple bound `[0, 102] / 192`) and contrasting natural unmasked 1-clue $D_A$ leakage under 6-expert targeted surgery (`72.08%` vs. `0.00%` `Standard SFT` and `0.83%` `Random-Caucus`) against diagnostic caucus-masked $D_A$ output (`55.00%` vs. `81.67%` `Standard SFT`, `p = 0.6875`, and `99.17%` `Random-Caucus`, `-44.17` pp, `6/6` worlds).

4. **Companion Paper C (`companion/paper_c_edit_provenance.pdf`, [LaTeX source](companion/paper_c_edit_provenance.tex)):**
   *Auditing Synthetic Edit History in 8B Dense and MoE Transformers: Static Margin Baselines, Cross-Role Consistency, and Dynamic Unteaching*
   - Covers post-hoc synthetic edit-history detection across `108 + 144 = 252` assertions on `8.056B` Dense (`E15-A, E23-A`) and `288 + 192 = 480` regions on `8.093B` 128-Expert MoE (`E15-B, E23-B`), reporting static $-M_0$ and anchor-weighted sign-disagreement baselines alongside within-vocabulary $2\times 2$ audits (`E23-A`: unsupervised anchor-Mahalanobis dispersion `0.9907` on $C_{K=12}\text{ vs. }G_{K=12}$ vs. static $-M_0 = 0.8542$, with $27/36$ surface-compliant $C_{K=12}$ rows separating at `1.0000` vs. `-M_0 = 0.8500` across 5 worlds, unedited $T_{K=1}\text{ vs. }G_{K=12}$ negative control separating at `1.0000` by $K=12$ anchor distance vs. `0.5972` binary sign, and entity-disjoint $H_{\mathrm{soft}}$ reaching `0.7361` vs. `-M_0 = 0.6458` on isolated $C_{K=1}\text{ vs. }T_{K=1}$; `E23-B`: within-Sector-II margin-matched MoE audit where router $\Delta M_{20}$ drops to `0.4889` (`0.5652` on $5/6$-compliant, `0.6920` on $6/6$-compliant) while unsupervised dispersion reaches `0.7376` (`0.7522` / `0.8691`), plus `H15c-2` non-top-6 `ranks 7..122` masking lowering counter-6-way recovery from `60.42%` to `48.61%`, `-11.81` pp, `p = 0.125`).

- **Master Ledger & Symmetric Hypothesis Registry:** [`STATUS.md`](STATUS.md)
- **Single-Command Zero-Dependency Verifier (`18/18` suites, Python 3 stdlib only):** [`verify_all.py`](verify_all.py)

---

## Principal Findings and Verified Boundaries

1. **Equal-Cardinality Edit Asymmetry, Familiarity Orthogonalization, and Cross-Family Scope ([Main Paper](paper/main.pdf)):**
   - Across paired `linked` vs. `shuffled` worlds (`S2–S5, S6, E18-B`), permuting background correlations reverses edit-rank differences: $D_w = +6.67\;[+4.67, +8.50]$ in `S2` (`+3.33` on shared two-token subwords in `S4-1`; `+3.08` in `Pythia-410M` free generation in `S5-1`; `+3.17` on `arXiv:2603.11749v4` `derivative_poly` checkpoints in `S6`; and **`+3.25` across `12/12` `Qwen3-4B` checkpoints** under `layers 30..35` Fisher columns vs. `+1.25` under LoRA step-dose in `E18-B`, strengthening to `+3.50` vs. `+1.25`, `p = 0.00195` under aligned `75%/98%` `dev+test` gates while collapsing under post-hoc `90%/98%` rescoring).
   - On **identical model weights** in deterministic full-coupling synthetic worlds (`S8, S9, E16, E18-A, E20-A`), a single Fisher-selected MLP output column ($K = 1$) flips a coherent 3-answer triple vs. a mixed 3-answer triple in **`26/48` vs. `4/48`** `Pythia-410M` models (`S8-4`, `dev->test`: **`34/48` vs. `20/48`**, `p = 0.0266`; `S8-10`: `31/48` vs. `9/48`), **`25/48` vs. `4/48`** `Pythia-1.4B` (`S9`), **`16/24` vs. `7/24`** `Pythia-410M` (`E16` $m_{\mathrm{swap}}=0$, $B = +1.25$, `p = 0.0386`), **`16/24` vs. `8/24`** hybrid Gated-DeltaNet `Qwen3.5-0.8B-Base` (`E18-A`), **`36/48` vs. `14/48`** `Qwen3-4B-Instruct-2507` (`E20-A`, `p = 0.00003`; `dev->test`: `45/48` vs. `37/48`, `p = 0.0391`; $m_{\mathrm{swap}}=4$: `15/24` vs. `15/24`), and **`21/24` vs. `10/24`** `Meta-Llama-3.1-8B` (`E20-A`, `p = 0.00781`; `dev->test`: `21/24` vs. `19/24`).
   - **Externally pre-registered familiarity orthogonalization (`E24-A, E24-B`, commit `949044cf`, `192` distinct checkpoints) and higher-order Hamming-support orbit control (`E27`, commit `ccdcdd66`, `192` fresh checkpoints across `40` unique orbits):** Reconstructing `E16/E18-A/E20-A` binary tables revealed that deterministic `m_swap=0` tables left `2` neighbor copies of the coherent target profile (`distance 0`) vs. `0` (`distance 2`) for the mixed profile. Holding *both* target profiles strictly unseen `(0,0)` with exact `1` neighbor at Hamming distance `1` and `0.000000` off-block correlation (`E24-A`), **`Qwen3-4B` Fisher $K=1$ (`9/12` gate) steps from `13/24` vs. `15/24` (`-8.33` pp at $\rho_{\mathrm{bit}}=0.00$) to `19/24` vs. `16/24` (`+12.50` pp at $0.25$) to `20/24` vs. `12/24` (`+33.33` pp, `p = 0.0215`, $B = +0.25$, `p = 0.0391` at $0.50$; primary $\rho_{0.50}-\rho_{0.00}$ contrast `+41.67 [+12.50, +70.83]` pp)**, whereas on `Llama-3.1-8B` (`4,096` modified scalars/column vs. `2,560` on `Qwen3-4B`) `9/12` reaches `20/24 vs 19/24` and `21/24 vs 21/24` (paired `Qwen - Llama` contrast `+45.83` pp at `9/12`, `-4.17` pp at `11/12`, and `-0.05` pp on continuous 84-prompt accuracy). Prospective **`E27`** strictly equalizes higher-order Hamming counts `(d=0, d=1, d=2) = (0, 1, 3)` and 3-tuple counts `(3, 3)` across `20` vs. `20` non-isomorphic orbits at $\rho_{\mathrm{bit}} \in \{0.00, 0.25\}$: pre-edit gradient cosine still rises (`+0.0325`, `p = 0.0118` on `Qwen3-4B`), yet **no low-budget advantage is statistically detected (`H27_primary = -2.50 [-23.75, +20.00]` pp, `p_perm = 0.9114`, exact `p = 0.9128`; `E27 - E24 = -23.33 [-61.25, +13.75]` pp, leaving equivalence at $\rho_{\mathrm{bit}}=0.25$ unresolved; `H_sec_1 = +10.00` pp, `p_Holm = 1.00`; `H_sec_2 = -2.50` pp, `p_Holm = 1.00`; between-orbit `ICC = 0.398`; `1/5` planned confirmatory checks supported)**, while exhaustive proof (`study-25/matched_tables25.py`) shows that at $N_{\mathrm{ent}}=16$ and $\rho_{\mathrm{bit}}=0.50$ matching $(d_0,d_1,d_2)$ and $n_3$ admits `0` solutions.
   - **Decoupled $2\times 2$ organic city locality (`E19, E25, E29`) and one-sided vs. two-sided best-found feasible norm testing (`E17, E20-B, E26, E28`):** Across four sealed splits (`admit`/`train`/`dev`/`test`, `0/648` collisions, matched `52`-prompt regularization budget: `24` sister + `16` rule + `12` unrelated vs. `28` rule + `24` unrelated in `E29`), equal-weighted fixed-$K=8$ sister-city regularization reduces `AlphaEdit` donor bleed by **`+38.72` pp** (`Pythia-1.4B`), **`+40.83 [+30.83, +51.11]` pp** (`Qwen3-4B`: `41.46% -> 0.63%`, **`p_Holm = 1.19e-7`**, `H_sec_4`), and **`+38.51` pp** (`Llama-3.1-8B`) and lowers pooled sister softmax $\mathrm{KL}$ by **$21.2\times\text{--}84.7\times$** ($25.6\times\text{--}93.3\times$ on `S_coh`) while trading off exact target-word free generation (`56.48% -> 42.69%` on `Qwen3-4B`, `0/60` strict joint passes). In `E17` (`70/1,800` exact-$2^8$ QPs updated $>0.01$), $3\times 3$ target-only QP reproduces `200/200` signs of $8\times 8$ QP at $\tau=0.50$ (`77.25%` vs. `69.25%` mean-cosine, `p = 0.00049`), and `E28-B` (`140` MLPs) confirms the generalized $m$-of-$4$ slack crossover hierarchy $\rho^*(1,\tau) > \rho^*(2,\tau) > \rho^*(3,\tau)$. Across `E26` (`64` $\rho_A=0.25$ Schur MLPs) and `E28-A` (`80` two-block MLPs with $\rho_{A,\mathrm{actual}}=0.00, \rho_B \in \{0.00, 0.25\}$), one-sided preservation ($\Delta_{\mathrm{pres}} \le 0$) yields `H_sec_3 = +3.75` pp (`p_Holm = 1.00`), whereas under two-sided zero-drift ($|\Delta_{\mathrm{pres}}| \le 0.025$) best-found feasible norm `C_margin` outperforms `R(z)` (`66.25%` vs. `57.50%`) while tying simple `diagonal` (`66.25%` all-model) and `always complete block` (`85.71%` on the `16/80` both-pass subset; pre-verified $\rho_{A,\mathrm{actual}}=0.25$ Schur tables registered in `study-25/`).

2. **Scratch Scaling to 8.06B and Cross-Consequence Restoration ([Companion A](companion/paper_a_scaling_and_consequences.pdf)):**
   - Upgrading scratch training from pure BF16 (`E11-A`, `5.33%` archive retention at `4.079B`) to `FP32MasterAdamW` with $T_{2400} = 19.66\text{M}$ tokens (`E13-A`) brings `8,192`-fact archive retention to **`100.00%`** across `10.83M` to `8.056B` with positive per-world $\log_{10} N$ induction slope in **`6/6` worlds** (**`+2.63` pp/decade**, `p = 0.03125`; `0/6` strict 5-point monotonicity).
   - Prospective $2\times 3$ factorial `E21` (`12` fresh `8.056B` checkpoints) separates stale-label re-teaching (`91.67%` vs. `0.00%` branch-consistent after full conversion, `6/6` worlds, `p = 0.03125`) from two-component local-$r_0$ restoration: **`entity_free_neighbors_only` (`0` exposures of $c^*$)** rebounds to **`58.33%`** via shared-readout repair, and `branch_consistent_r1_11` adds `+33.33` pp to reach **`91.67%`**.

3. **Router-Controlled Minority Doctrines in Sparse MoE ([Companion B](companion/paper_b_moe_routing.pdf)):**
   - Tuning router gate weights alone (`0.0368%` of `4.002B` 64-MoE in `E12`; `0.0389%` of `8.093B` 128-MoE in `E14, E22`) transfers minority doctrines to courier-held-out regions (`+81.94` and `+71.53` pp, `6/6` worlds) and to **pretraining-zero-shot `100:0` entities** at **`54.69%` vs. `4.43%`** per-field 6-way accuracy (**`+50.26` pp, `6/6` worlds, `p = 0.03125`**; exact joint 6-tuple bound `[0, 102] / 192`).
   - Under `E22` 3-arm surgical alignment (`100.00%` preserved $D_B$), forcing routing into `6` profiled $D_A$ experts creates a strong diagnostic trade-off: under caucus-masked probing it cuts dormant $D_A$ output below `Random-Caucus` in **`6/6` worlds** (`55.00%` vs. `99.17%`, `-44.17` pp, `p = 0.03125`; `81.67%` `Standard SFT`), whereas under natural unmasked 1-clue $D_A$ evaluation `Standard SFT` (`0.00%`) and `Random-Caucus` (`0.83%`) suppress $D_A$ while `Targeted Forced-Routing` leaks `72.08%` (`-17.08` pp caucus-mask drop).

4. **Synthetic Edit-History Diagnostics in 8B Models ([Companion C](companion/paper_c_edit_provenance.pdf)):**
   - On `8.056B` Dense (`E15-A, E23-A`), zero-gradient `DEED` reaches **`0.9907`** on coupled $C_{K=12}\text{ vs. }G_{K=12}$ (vs. static `-M_0 = 0.8542` and `-W_post = 0.8611`; on the $27/36$ surface-compliant $C_{K=12}$ subset, 0-step cross-role discrepancy and `DEED` both reach `1.0000`), while on isolated $C_{K=1}\text{ vs. }T_{K=1}$ entity-disjoint $H_{\mathrm{soft}}$ reaches **`0.7361`** (vs. `0.6898` `DEED` and `0.6713` `-M_0`, non-significant at 6 worlds).
   - On `8.093B` 128-MoE (`E15-B, E23-B`), within-Sector-II margin matching ($\texttt{AUC}(+M_0) = 0.4495$) collapses 20-step router $\Delta M_{20}$ to **`0.4889`** (`0.5652` on $5/6$-compliant subset) while `dev`-aligned zero-gradient `DEED` reaches **`0.7376`** (`0.7522`); masking non-top-6 tail experts (`ranks 7..122`) lowers counter-6-way recovery from `60.42%` to `48.61%` (`-11.81` pp, `4/0/2`, `p = 0.125`, directional).

---

## Quick Verification (Zero External Dependencies, `< 5s`)

Recompute all primary means, $95\%$ paired bootstrap confidence intervals, exact two-sided binomial sign tests, reconstructed and algebraic binary world tables, W&B run receipts, `release == recomputed` parity, and SHA-256 protocol locks using **only the Python 3 standard library**:

```bash
python3 -I -S verify_all.py
```

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| [`paper/`](paper/) | Focused main paper ([`paper/main.pdf`](paper/main.pdf), [`paper/main.tex`](paper/main.tex)), bibliography, 46 vector PDF figures (`paper/figures/`), manuscript-vs.-JSON verifier [`paper/verify_paper_numbers.py`](paper/verify_paper_numbers.py), and deterministic figure script [`paper/generate_figures_en.py`](paper/generate_figures_en.py). |
| [`companion/`](companion/) | Three self-contained companion papers (`paper_a_scaling_and_consequences.pdf`, `paper_b_moe_routing.pdf`, `paper_c_edit_provenance.pdf`) and XeLaTeX sources. |
| [`STATUS.md`](STATUS.md) | Series-by-series ledger (`S1–S11`, `P17`, `E1–E29`) and symmetric registry of confirmed, directional, null, and falsified hypotheses. |
| [`verify_all.py`](verify_all.py) | Master zero-dependency Python 3 stdlib verification suite executing all `18/18` standalone verifiers. |
| [`anc/`](anc/) | Empirical CSV/JSON aggregates (including sharded `< 700 KB` `anc/s8_parts/` and [`anc/s9_pythia14b.json`](anc/s9_pythia14b.json) with SHA-256 manifests) and standalone stdlib verifiers for `S2–S9`. |
| [`series1_2/`](series1_2/) | Training, probing, and paired `world_shift` / `rederive` scripts and per-world JSON measurements for `S1–S2`. |
| [`study-17/`](study-17/) | Series `P17` (`1B` scratch transformers & open-checkpoint provenance, rule renaming, continuation pilots, and `verify_p17.py`). |
| [`study-18/`](study-18/) | Series `P18` (`E1–E10`): MDL (`GPT` `10.7M–1.01B`), learned transition cost, branching depth $K \in \{1..12\}$, `Qwen3-4B` dissonance, `Qwen4-35B-A3B` 2D surgery & 256-expert projections (`verify_p18.py`). |
| [`study-19/`](study-19/) | Series `P19` (`E11–E12`): `4.079B` 36-layer Dense & `4.002B` 64-Expert (`960`-expert) MoE trained from scratch, raw observations (`p19-observations.tar.zst`), and `verify_p19.py`. |
| [`study-20/`](study-20/) | Series `P20` (`E13–E15`): `8.056B` 40-layer Dense (`FP32MasterAdamW`) & `8.093B` 128-Expert (`2,048`-expert) MoE trained from scratch, `E15` edit-history audit, raw observations (`p20-observations.tar.zst`), and `verify_p20.py`. |
| [`study-21/`](study-21/) | Series `P21` (`E16–E18`): blind 7-predictor showdown (`Pythia-410M`, Fisher vs. `MEMIT`), exact-$2^8$ QP slack-shifted order inversion across 200 networks, cross-family transfer (`Qwen3.5-0.8B-Base`, `Qwen3-4B`), reconstructed binary tables, raw archive (`p21-observations.tar.zst`), and `verify_p21.py`. |
| [`study-22/`](study-22/) | Series `P22` (`E19–E23`): organic multi-fact stock-LLM editing (`Pythia-1.4B`, `Qwen3-4B`, `Llama-3.1-8B`), `Qwen3-4B`/`Llama-3.1-8B` 3-editor transfer & Schur-complement collision (`80` models), `8.056B` Dense $2\times 3$ restoration & $2\times 2$ `DEED` audit, `8.093B` 128-MoE zero-shot router transfer, unmasked vs. caucus-masked controls, raw archive (`p22-observations.tar.zst`), and `verify_p22.py`. |
| [`study-23/`](study-23/) | Externally pre-registered Series `P23` (`E24–E26`, locked in public GitHub commit `949044cf1980766cf90abcfae6831b5804ab49cf` before GPU execution): unseen `(0,0)` distance-`(1,1)` coupling ladder & $2\times 2$ familiarity factorial (`Qwen3-4B`, `Llama-3.1-8B`, `192` distinct checkpoints), collision-free organic city sister-protection ablation (`108` stock-LLM trials), zero-drift unseen-profile Schur-vs.-contrast test (`64` networks), raw archive (`p23-observations.tar.zst`), `rerun.sh`, and `verify_p23.py`. |
| [`study-24/`](study-24/) | Externally pre-registered Series `P24` (`E27–E29`, locked in public GitHub commit `ccdcdd6642c71c49bd3bf7ed8bb08f096e36adde` prior to any `main` run): orbit-clustered higher-order Hamming-support test (`40` non-isomorphic orbits, `192` `Qwen3-4B`/`Llama-3.1-8B` checkpoints, ANOVA `ICC`, and exact `w.grad` Fisher audit), one-sided vs. two-sided best-found feasible norm vs. simple baselines (`80` MLPs) & generalized $m$-of-$4$ slack curve (`140` MLPs), decoupled $2\times 2$ split-sealed organic city locality (`108` stock-LLM trials), side-by-side post-audit reanalyses (`AUDIT_CHANGELOG.md`, `release/results_audited/`), raw archive (`p24-observations.tar.zst`), `rerun.sh`, and `verify_p24.py`. |
| [`study-25/`](study-25/) | Prospective Series `P25` (`E30–E33` and Companion `P2` pre-registration plans): pre-flight-verified $\rho_{A,\mathrm{actual}}=0.25$ Schur table generator, exhaustive $N_{\mathrm{ent}}=16, \rho_{\mathrm{bit}}=0.50$ higher-order support impossibility proof, ICC-adjusted orbit power table (`matched_tables25.py`), `PLAN.md`, and `verify_p25_plan.py`. |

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
