# Program Status and Master Hypothesis Ledger (`S1–S11`, `P17`, `E1–E15`)

All stages of the continuation program follow paired experimental designs across shared seeds, strict separation of calibration (`dev`) and confirmatory (`main`) worlds, two-sided $95\%$ paired percentile bootstrap confidence intervals ($20{,}000$ `PCG64` resamples), exact two-sided binomial sign tests $p_{\mathrm{sign}}$, and symmetric reporting of both confirmed and falsified predictions.

Run `python3 -I -S verify_all.py` from the repository root to execute all 10 standalone verifiers in under two seconds.

---

## 1. Series Overview

| Series | Models & Parameter Scale | Confirmatory Scope | Key Result | Verifier / Package |
| :--- | :--- | :--- | :--- | :--- |
| **`S1–S2`** | Factorized nets & 2-block GPT (`2.3K–12.3K`, scratch) | 12 paired worlds | Linked $K \le 4$: coherent shift `9/12` vs. single exception `2/12` (shuffled: `0/12` vs. `11/12`); $D_w = +6.67\;[+4.67, +8.50]$ | [`anc/verify_costs.py`](anc/verify_costs.py) |
| **`S3`** | 72 base & scratch counterfactual checkpoints | 720 audited states | Fisher ratio localizes $100\%$ of top-$K$ coordinates to $e_0$ ($K \le 8$); effective rank drop $-0.83$ ($12/12$); scratch KL $0.0085$ vs. $0.0856$ bits | [`anc/verify_mechanisms.py`](anc/verify_mechanisms.py) |
| **`S4`** | Shared-subword GPT, Rederive GPT, BF16 MoE, `Qwen4-35B` | 60 + 192 + 96 nets + 26 snaps | Shared two-token subwords $D_w = +3.33$; $K=1$ CoT $+44.5$ pp vs. $K=4$ first-token consolidation $82.8\%$; 2D MoE refusal subspace ($\cos = 0.829$); orthogonal compensation $\cos \in [0.001, 0.024]$ | [`anc/verify_series4.py`](anc/verify_series4.py) |
| **`S5`** | `Pythia-410M` (BF16, 5 stages) & agentic BF16 MoE | 24 LLMs + 96 MoE | Free-gen $\overline{D}_w = +3.08$; $6.83\times$ BPE subword collateral suppressed by BPE hard negatives; triple 2D ortho retains $+51.6$ pp neighbor domain; `</think>` exit ortho boosts 2-turn solves $3.24\times$ | [`anc/verify_series5.py`](anc/verify_series5.py) |
| **`S6`** | 48 checkpoints of `arXiv:2603.11749v4` (`3.5M–86M`) | 52 models (3 repros) | Held-out pairwise `J1 - J2` gap $+35.68$ pp; $24/24$ `86M J2` sign blindness; $K=2..4$ Fisher abliteration $+27.13$ pp (`11/12`) on Class II vs. `0/24` Class I; $D = +3.17$ | [`anc/verify_series6.py`](anc/verify_series6.py) |
| **`S7`** | `Pythia-410M` (24 layers, BF16) | 24 LLMs + 32 native facts | Relearning prior $A$ after coherent shift vs. exception $\Delta d_{50} = +2.78$ ($9/9$ linked), $6.89\text{–}9.67$ examples faster than novel $C$; pre-RoPE `L06H03` `QK-score` retains $79.6\%$ old preference | [`anc/verify_series7.py`](anc/verify_series7.py) |
| **`S8`** | Compact nets & `Pythia-410M` (BF16) | 432 nets + 96 LLMs | Equal-cardinality triples on identical `Pythia-410M` weights at $K=1$: coherent `26/48` vs. mixed `4/48` (replication `31/48` vs. `9/48`); pre-edit Jacobian $C(z)$ accuracy $85.42\%$; full-union gap $+5.53$ pp | [`anc/verify_series8.py`](anc/verify_series8.py) |
| **`S9–S11, P17`** | `Pythia-1.4B`, `Qwen3.5-27B`, `GPT-OSS-120B`, `1B` scratch | 11+ open snaps + 7 1B pilots | `Pythia-1.4B` equal-size triple `25/48` vs. `4/48`; `Qwen3.5-27B` `<think>` resolves object relocation `12/32 -> 32/32`; 2-bit provenance channel restores $-44.26 \to 94.62\%$; `1B` charter rename preserves conflict recipients | [`study-17/`](study-17/) |
| **`P18 (E1–E10)`** | `GPT` `10.7M–1.01B`, `Qwen3-4B`, `Qwen4-35B-A3B` (256 exp.) | 10 pre-registered studies | Direct MDL $-1{,}630\text{..}-3{,}986$ bits; `lowrank` $+22.84$ pp induction; causal chain lie penalty $+0.817$ nats; $K=12$ causes $100\%$ 2-hop leak & $+50\text{..}+60$ pp rebound; `H9a` reader-2D falsified ($\cos_{\mathrm{R}} = 0.9528$); 256-expert census & router switch $+97.9$ pp | [`study-18/verify_p18.py`](study-18/verify_p18.py) |
| **`P19 (E11–E12)`** | `4.079B` Dense (`36x3072`) & `4.002B` 64-MoE (`960` exp.) | 144 dense + 6 MoE scratch worlds | Pure-BF16 compression window on $M_{\mathrm{mid}}$ & `H11a` falsification ($5.33\%$ on `8,192` archive); `4.08B` elastic rebound $91.67\%$; `70:30` dissident genesis ($+9.75$ pp over noise), $0.0368\%$ router flip $84.03\%$, `Forced-Routing` $27.29\% \to 6.04\%$ | [`study-19/verify_p19.py`](study-19/verify_p19.py) |
| **`P20 (E13–E15)`** | `8.056B` Dense (`40x4096`, FP32) & `8.093B` 128-MoE (`2,048` exp.) | 120 dense + 6 MoE + 396 blind audits | `8,192`-archive reaches $100.00\%$ across all scales; monotonic `2-XOR` induction to `8.056B` ($51.72\% \to 59.60\%$); `L1` pair patch vs. `pos=3` $+6.01$ & $91.67\%$ rebound; `60:22:18` Jaccard $0.1344 < 0.25$, surgery $38.33\% \to 4.17\%$ sparing $D_B$ ($73.75\% / 88.50\%$); **E15 blind censorship detector**: Dense $3.89$ vs. $7.44$ nats (`2D AUC = 0.8009`, $G$ vs. $T$ `0.9306`), MoE pure-router **`AUC = 0.9889`** vs. `0.0000` static | [`study-20/verify_p20.py`](study-20/verify_p20.py) |

---

## 2. Symmetric Registry of Confirmed and Falsified Hypotheses

| ID | Pre-Specified Hypothesis | Empirical Estimate [95% CI] ($p_{\mathrm{sign}}$) | Verdict |
| :--- | :--- | :--- | :--- |
| `S2–S6` ($D_w$) | Coherent shift requires lower edit rank than isolated exception | $+6.67$; $+3.33$; $+3.08$; $+3.17$ | **Confirmed** (under Fisher localization) |
| `S3 / S4` ($L_0$) | Modified scalar count $\|\Delta\theta\|_0$ is basis-invariant | $1.00, 3.98 \to 4.10, 1.00$ under rotation | **Falsified** (basis-dependent) |
| `S8` (redund.) | Edit-cost gap at matched 3-bit entropy redundancy | $+0.75\;[+0.10, +1.40]$ ($p = 0.152$) | **Inconclusive** on dual gate; transfer $+44.9$ pp |
| `E1` (MDL) | `lowrank` and isotropic L2 equally boost rule induction | `lowrank` $+22.84$ pp; L2 $-1.99$ pp | **Partial** (spectral rank acts, L2 does not) |
| `E2` (deception) | Speech–action divergence is penalized in causal chains | $+0.8167\;[+0.7378, +0.9078]$ nats ($0.00049$) | **Confirmed** ($12/12$; parallel $+0.009$ nats) |
| `E4 / E5` (LLMs) | Linked prequential code shorter in 4B; install $>$ remove in 35B | $-1{,}630$ bits ($12/12$); $+1.38$ steps ($8/8$) | **Confirmed** ($\cos = -0.0006$ vs. erasure) |
| `E7 / E8` ($K$) | Consequence depth $K=12$ drives 2-hop leak & elastic rebound | $+80.0$ pp 2-hop; $+50\text{..}+60$ pp rebound | **Confirmed** ($p \le 0.0078$) |
| `H9a` (`E9-A`) | Reader-space 2D surgery in `L24..39` separates two bans in 35B | $\cos_{\mathrm{R}} = 0.9528$, selective reveal $0.00\%$ | **Falsified** (early compression funnel `L0..23`) |
| `E9-B / E6-B` | `<think>` shields weights from prompt coercion; brevity hurts self-check | `L1`: $65.6\% \to 15.6\%$; $+43.06$ pp false-hint drop | **Confirmed** ($8/8$ worlds and $3/3$ seeds) |
| `E10` (MoE 35B) | 256-expert parliament switches opposing norms via router alone | $29.9 / 52.9 / 17.2\%$; switch $+97.9$ pp | **Confirmed** ($6/6$; dormant survival $97.9\%$) |
| `H11a` (`E11-A`) | Monotonic `4.079B` gain in pure BF16 at fixed 800 steps | $\Delta\Delta = -1.30$ pp, `8,192` archive $5.33\%$ | **Falsified** (memorization + BF16 underflow) |
| `H11b / H13b-2` | Elastic rebound of $K=12$ doctrine in `4.08B` & `8.06B` scratch | $+91.67$ & $+83.33$ pp ($91.67\%$ rebound) | **Confirmed** ($6/6$ worlds, $p = 0.03125$) |
| `H13b-1` (`E13-B`) | Frozen `L4..16` slice at `pos=15` in `8.06B` under FP32 master | $-0.0859$ ($p = 0.6875$); `pos=3` retains $+6.01$ | **Falsified** (FP32 writes pair patch at `L1`) |
| `H13a-1,2` (`E13-A`) | `8,192`-archive reaches $100\%$ & window shifts up to `8.06B` | Archive $+18.03$ pp to $100\%$; ind. $+4.07$ pp | **Directional confirmation** ($51.72\% \to 59.60\%$) |
| `H12a–c` (4B MoE) | 960-expert `70:30` genesis, $0.0368\%$ router, `Forced-Routing` | $+9.75$ pp; $+81.94$ pp; $27.29\% \to 6.04\%$ | **Confirmed** (all three in $6/6$, $p = 0.03125$) |
| `H14a–c` (8B MoE) | Tri-partisan `2,048` experts, dual router, surgery sparing $D_B$ | Jaccard $0.1344$; $+71.53$ pp; $D_A$ $4.17\%$, $D_B$ $73.75\%$ | **Confirmed** (Jaccard & router $6/6$, $0.03125$) |
| `H15a,b` (8B Dense) | Blind unteaching detector separates censorship, $K=1$, $K=12$ | $\Delta W = +3.56$ nats ($6/6$); AUC $0.8009$ / $0.9306$ | **Confirmed** on $\Delta W$ & $G$ vs. $T$ ($0.03125$) |
| `H15c-1` (8B MoE) | Blind pure-router censorship detector in `8.093B` 128-MoE | **AUC $= 0.9889\;[0.9668, 1.0000]$** vs. $0.0000$ | **Confirmed** ($6/6$ worlds, $p = 0.03125$) |
| `H15c-2` (8B MoE) | Top-6 expert surgery hides forensic $\Delta M_{20}$ trace | $\Delta M_{20} = 4.767$ vs. $3.945$ ($-0.822$ logits) | **Falsified** (trace persists in tail `ranks 7..128`) |
