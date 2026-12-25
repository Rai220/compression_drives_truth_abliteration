# Compression, Belief Geometry, and the Parliament of Experts in Language Models

**Unified Monograph, Experimental Code, and Zero-Dependency Verification Suite**

*Continuation of [Truth as a Compression Artifact in Language Model Training](https://arxiv.org/abs/2603.11749v4) (`arXiv:2603.11749v4`, NeurIPS 2026; base repository: [`Rai220/compression-drives-truth`](https://github.com/Rai220/compression-drives-truth))*

- **Unified Monograph (PDF, 40 pages, 33 vector figures, 8 tables):** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex) · [Figure generator](paper/generate_figures_en.py))
- **Master Ledger & Symmetric Hypothesis Registry:** [`STATUS.md`](STATUS.md)
- **Single-Command Zero-Dependency Verifier (`Python 3 stdlib` only):** [`verify_all.py`](verify_all.py)

---

## Overview

When a language model learns a generative rule that couples $K$ downstream consequences—or when a sparse Mixture-of-Experts (MoE) model pretrains on a corpus containing competing minority doctrines—what physically constitutes a **belief** inside its weights and activations, what does it cost to force the model to abandon one consequence of that system, and can an auditor detect **post-hoc censorship** on a single checkpoint without access to pretraining data?

This repository contains the complete experimental code, pre-registered protocols, de-identified empirical JSON/CSV aggregates, and standalone verification scripts for the full continuation program (`Series S1–S11`, `P17`, and `Studies P18–P20 / E1–E15`). The program spans **over 2,200 neural networks trained from scratch**—up to **8.056B-parameter 40-layer Dense** (`DenseGPT20-xxlarge`, $40 \times 4096 = 8{,}055{,}889{,}920$ parameters with IEEE-754 FP32 master weights) and **8.093B-parameter 128-Expert MoE** (`SparseMoEGPT20`, $16 \times 1536$, **2,048 routed experts** `top-4` + shared expert, $3.125\%$ active sparsity, $8{,}092{,}683{,}264$ parameters)—alongside physical BF16 weight interventions, layerwise tomography, full expert censuses, and blind provenance audits on `Pythia-410M`, `Pythia-1.4B`, `SafeLM-1.7B`, `Qwen3-4B-Instruct-2507`, `Qwen3.5-27B`, `Qwen4-35B-A3B` (256 experts), `GPT-OSS-120B`, and 48 published reproduction checkpoints of `arXiv:2603.11749v4`.

### Five Principal Results

1. **Direct MDL Savings and Localized Exception Cost (`S1–S8, E1, E2, E4`):**
   - At fixed parameter count, a coherent rule saves **$1{,}630\text{–}3{,}986$ Rissanen prequential bits** over frequency-matched exceptions (`E1` on scratch `GPT`, `E4` on `Qwen3-4B`, $12/12$ worlds, $p = 0.00049$); spectral rank compression (`lowrank_bottleneck`) selectively suppresses exception memorization while boosting zero-label rule-name induction by **$+22.84$ pp** ($65.54\% \to 88.38\%$).
   - Under Fisher-normalized coordinate localization, coherently shifting a rule with all its consequences requires lower edit rank than installing an isolated exception ($D_w = +6.67$ in factorized networks, $+3.33$ on shared two-token subwords without private entity rows, $+3.08$ in `Pythia-410M` free-form English generation, and $D = +3.17$ on published `arXiv:2603.11749v4` checkpoints), and holds on **equal-cardinality** 3-fact edits on identical `Pythia-410M` (`26/48` vs. `4/48` at $K=1$; replication `31/48` vs. `9/48`) and `Pythia-1.4B` (`25/48` vs. `4/48`) weights.
   - Speech–action contradiction incurs zero excess loss under isomorphic parallel queries ($+0.009$ nats) but imposes a **$+0.817$-nat** penalty across $12/12$ worlds ($p = 0.00049$) when generated inside one causal autoregressive chain `speech -> action` (`E2`).

2. **Branching Law $K$, Subterranean Survival, and Scale-Invariant Elastic Rebound (`E7, E8, E11-B, E13-B`):**
   - As coupled consequence count increases across $K \in \{1, 2, 4, 8, 12\}$, forced retraction of a single statement $r_0(c^*)$ meets $2.5\text{–}2.8\times$ higher initial loss, leaves smaller global weight displacement ($-10.54$ kbits), preserves the suppressed doctrine in hidden representations, causes **$100\%$ two-hop indirect leakage** ($+80.0$ pp above full conversion on 36-layer `Qwen3-4B`, `E8`), and triggers **spontaneous elastic rebound** during unedited background practice: **$78.12\%$** at `10.7M`, **$60.00\%$** on `Qwen3-4B`, and **$91.67\%$** on both 36-layer `4.079B` and 40-layer `8.056B` scratch transformers ($p = 0.03125$).

3. **Moving Compression Window up to 8.056B Parameters from Scratch (`E3-A, E11-A, E13-A`):**
   - Pure-BF16 scratch training at `4.079B` (`E11-A`) revealed both anchor memorization on a `1,024`-fact archive ($50.75\%$ vs. $69.73\%$ at `85.38M`) and 7-bit mantissa update underflow on an `8,192`-fact archive ($5.33\%$ retention, falsifying `H11a`).
   - Upgrading all five scales (`10.83M` to `8.056B`) to `FP32MasterAdamW` and tripling token exposure ($T_{2400} = 19.66\text{M}$ tokens, `E13-A`) brings `8,192`-fact archive retention to **$100.00\%$** across every scale and converts zero-label `2-XOR` induction into a **strictly monotonically increasing function of scale up to `8.056B`**: $51.72\% \to 55.53\% \to 57.91\% \to 58.95\% \to 59.60\%$.

4. **Multi-Partisan Parliament of Experts in MoE up to 8.093B (`2,048` Experts) and 35B (`E10, E12, E14`):**
   - Counterfactual census of all 256 experts in `Qwen4-35B-A3B` (`E10-B`) reveals stratification into $29.9\%$ pro-ban advocates, $52.9\%$ neutrals, and **$17.2\%$ internal anti-ban dissidents**; tuning `mlp.gate.weight` alone ($0.015\%$ of weights) flips opposing stances by $+97.9\text{–}100.0$ pp while bypassed coalitions survive at $97.9\%$ as **dormant dissidents**.
   - During unlabelled English pretraining from scratch at `4.002B` (`960` experts, `70:30`, `E12`) and `8.093B` (`2,048` experts, tri-partisan `60:22:18` $O : D_A : D_B$, `E14`), compressible minority doctrines self-segregate into orthogonal expert coalitions ($\text{Jaccard} = \mathbf{0.1344 < 0.25}$ across $6/6$ worlds vs. $0.00\%$ package switching in marginal-matched noise), can be dialed selectively into $D_A$ or $D_B$ by updating router gates alone (**$0.0389\%$** of weights, $+71.53$ pp, $p = 0.03125$), and can be realigned without collateral amnesia via **`Targeted Forced-Routing Alignment`** (reducing dormant $D_A$ ambush from $38.33\%$ to **$4.17\%$** while preserving **$73.75\%\text{–}88.50\%$** of sister minority doctrine $D_B$).

5. **Blind Zero-Oracle Forensic Censorship Detector (`E15`):**
   - Measuring self-distilled micro-unteaching resistance on a single checkpoint without pretraining data separates post-hoc censorship from genuine beliefs across 396 blind audits: on `8.056B Dense`, censorship requires nearly half the unteaching work of genuine $K=12$ beliefs (**$3.885$ vs. $7.444$ nats** in $6/6$ worlds, $p = 0.03125$; blind `2D ROC-AUC = 0.8009` vs. `0.4745` static; $G$ vs. $T$ relaxation `ROC-AUC = 0.9306`); on `8.093B 128-Expert MoE`, a 20-step router-only probe achieves blind **`ROC-AUC = 0.9889 [0.9668, 1.0000]`** versus `0.0000` static confidence and remains tamper-evident via peripheral tail experts (`ranks 7..128`).

---

## Quick Verification (Zero External Dependencies, `< 2s`)

Recompute all primary means, $95\%$ paired bootstrap confidence intervals, exact two-sided binomial sign tests, W&B run receipts, and SHA-256 protocol locks using **only the Python 3 standard library** (no GPU, PyTorch, NumPy, or network access required):

```bash
python3 -I -S verify_all.py
```

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| [`paper/`](paper/) | Unified 40-page English monograph ([`paper/main.pdf`](paper/main.pdf)), XeLaTeX sources (`main.tex`, `sec1..sec8.tex`), bibliography (`references.tex`, `references.bib`), 33 vector PDF figures (`paper/figures/`), and deterministic figure script [`paper/generate_figures_en.py`](paper/generate_figures_en.py). |
| [`STATUS.md`](STATUS.md) | Complete series-by-series ledger (`S1–S11`, `P17`, `E1–E15`) and symmetric table of confirmed and falsified hypotheses. |
| [`verify_all.py`](verify_all.py) | Master zero-dependency Python 3 stdlib verification suite executing all 10 standalone verifiers. |
| [`anc/`](anc/) | Empirical CSV/JSON aggregates and standalone stdlib verifiers (`verify_costs.py`, `verify_mechanisms.py`, `verify_series4.py` .. `verify_series8.py`) for Series `S2–S8`. |
| [`series1_2/`](series1_2/) | Training, probing, and paired `world_shift` / `rederive` scripts and per-world JSON measurements for Series `S1–S2`. |
| [`study-17/`](study-17/) | Series `P17` (`1B` scratch transformers & open-checkpoint provenance, rule renaming, and continuation studies). |
| [`study-18/`](study-18/) | Series `P18` (`E1–E10`): direct MDL (`GPT` `10.7M–1.01B`), causal deception cost, branching law $K \in \{1..12\}$, `Qwen3-4B` dissonance, `Qwen4-35B-A3B` reader-space 2D falsification, `<think>` coercion shield, and 256-expert parliament (`verify_p18.py`). |
| [`study-19/`](study-19/) | Series `P19` (`E11–E12`): `4.079B` 36-layer Dense & `4.002B` 64-Expert (`960`-expert) MoE trained from scratch in BF16, `Forced-Routing Alignment`, raw observations archive (`p19-observations.tar.zst`), and `verify_p19.py`. |
| [`study-20/`](study-20/) | Series `P20` (`E13–E15`): `8.056B` 40-layer Dense (`FP32MasterAdamW`) & `8.093B` 128-Expert (`2,048`-expert) tri-partisan MoE trained from scratch, `Targeted Forced-Routing Alignment`, Blind Forensic Censorship Detector (`E15`), raw observations archive (`p20-observations.tar.zst`), and `verify_p20.py`. |

---

## Citation

```bibtex
@article{krestnikov2026beliefs,
  title   = {Compression, Belief Geometry, and the Parliament of Experts in Language Models: From Localized Exception Costs to 8B Scratch Transformers and Blind Forensic Censorship Detection},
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
