# Program Status and Master Hypothesis Ledger (`S1–S11`, `P17`, `E1–E15`)

All experimental stages follow paired designs across shared random seeds, separation of calibration (`dev`) and confirmatory (`main`) worlds, two-sided $95\%$ paired percentile bootstrap confidence intervals ($20{,}000$ `PCG64` resamples), exact two-sided binomial sign tests $p_{\mathrm{sign}}$, and symmetric reporting of confirmed, directional, inconclusive, and falsified predictions. Note that repository `PROTOCOL_LOCK.json` digests verify local file integrity against pre-run protocol snapshots rather than an external third-party timestamping authority.

Run `python3 -I -S verify_all.py` from the repository root to execute all `11/11` standalone Python 3 stdlib verifiers in under three seconds.

---

## 1. Series Overview and Publication Mapping

| Series | Models & Parameter Scale | Confirmatory Scope | Key Verified Result | Paper & Verifier |
| :--- | :--- | :--- | :--- | :--- |
| **`S1–S2`** | Factorized nets & 2-block GPT (`2.3K–12.3K`, scratch) | 12 paired worlds | Linked $K \le 4$: coherent `9/12` vs. exception `2/12` ($p = 0.146$); shuffled `0/12` vs. `11/12` ($p = 0.00049$); $D_w = +6.67\;[+4.67, +8.50]$ | [Main](paper/main.pdf) · [`anc/verify_costs.py`](anc/verify_costs.py) |
| **`S3`** | 72 base & scratch counterfactual checkpoints | 720 audited states | Fisher ratio localizes $100\%$ of top-$K$ coordinates to $e_0$ ($K \le 8$); effective rank drop $-0.83$ ($12/12$); scratch KL $0.0085$ vs. $0.0856$ bits | [Main](paper/main.pdf) · [`anc/verify_mechanisms.py`](anc/verify_mechanisms.py) |
| **`S4`** | Shared-subword GPT, Rederive GPT, BF16 MoE, `Qwen4-35B` | 60 + 192 + 96 nets + 26 snaps | Shared two-token subwords $D_w = +3.33$ ($\Delta r(8) = -0.08$); $K=1$ CoT $+44.5$ pp vs. $K=4$ weight consolidation $82.8\%$; 2D MoE refusal ($\cos = 0.829$) | [Main](paper/main.pdf), [A](companion/paper_a_scaling_and_consequences.pdf), [B](companion/paper_b_moe_routing.pdf) · [`anc/verify_series4.py`](anc/verify_series4.py) |
| **`S5`** | `Pythia-410M` (BF16, 5 stages) & agentic BF16 MoE | 24 LLMs + 96 MoE | Free-gen $\overline{D}_w = +3.08$; $6.83\times$ BPE subword collateral suppressed by BPE hard negatives; triple 2D ortho retains $+51.6$ pp; `</think>` exit ortho $3.24\times$ | [Main](paper/main.pdf), [B](companion/paper_b_moe_routing.pdf) · [`anc/verify_series5.py`](anc/verify_series5.py) |
| **`S6`** | 48 checkpoints of `arXiv:2603.11749v4` (`3.5M–86M`) | 52 models (3 repros) | Pairwise `J1 - J2` gap $+35.68$ pp (contracts to $+5.53$ pp over full error union in `S8-7`); `24/24` `86M J2` sign blindness; `derivative_poly` $D = +3.17$ | [Main](paper/main.pdf) · [`anc/verify_series6.py`](anc/verify_series6.py) |
| **`S7`** | `Pythia-410M` (24 layers, BF16) | 24 LLMs + 32 native facts | Relearning prior $A$ after coherent shift vs. exception $\Delta d_{50} = +2.78$ (`9/9` strict-selected linked); pre-RoPE `L06H03` `QK-score` retains $79.6\%$ preference | [A](companion/paper_a_scaling_and_consequences.pdf) · [`anc/verify_series7.py`](anc/verify_series7.py) |
| **`S8`** | Compact nets & `Pythia-410M` (BF16) | 432 nets + 96 LLMs | Equal-cardinality triples on identical `Pythia-410M` weights at $K=1$: `26/48` vs. `4/48` (24 `L/X` pairs; `S8-10`: `31/48` vs. `9/48`); compact-net $C(z)$ accuracy $85.42\%$ | [Main](paper/main.pdf) · [`anc/verify_series8.py`](anc/verify_series8.py) |
| **`S9–S11, P17`** | `Pythia-1.4B`, `Qwen3.5-27B`, `GPT-OSS-120B`, `1B` scratch | 11+ open snaps + 36 P17 runs | `Pythia-1.4B` equal-size triple `25/48` vs. `4/48`; `Qwen3.5-27B` `<think>` object relocation `12/32 -> 32/32`; 2-bit provenance $-44.26 \to 94.62\%$; `1B` charter rename | [Main](paper/main.pdf), [A](companion/paper_a_scaling_and_consequences.pdf) · [`study-17/verify_p17.py`](study-17/verify_p17.py) |
| **`P18 (E1–E10)`** | `GPT` `10.7M–1.01B`, `Qwen3-4B`, `Qwen4-35B-A3B` (256 exp.) | 10 pre-registered studies | Prequential savings $-1{,}630\text{..}-3{,}986$ bits vs. unconstrained `zlib` $+116{,}835$ bits & `E4` $D_{w,\mathrm{strict}} = 0.00$; transition penalty $+0.817$ nats; `H9a` falsified; `E10` MoE routing | [Main](paper/main.pdf), [A](companion/paper_a_scaling_and_consequences.pdf), [B](companion/paper_b_moe_routing.pdf) · [`study-18/verify_p18.py`](study-18/verify_p18.py) |
| **`P19 (E11–E12)`** | `4.079B` Dense (`36x3072`) & `4.002B` 64-MoE (`960` exp.) | 144 dense + 6 MoE scratch worlds | Pure-BF16 `8,192` archive $5.33\%$ (`H11a` falsified); `4.08B` $K=12$ cross-consequence restoration $91.67\%$ local & $83.33\%$ conversion (old practice labels); `70:30` MoE router $+81.94$ pp | [A](companion/paper_a_scaling_and_consequences.pdf), [B](companion/paper_b_moe_routing.pdf) · [`study-19/verify_p19.py`](study-19/verify_p19.py) |
| **`P20 (E13–E15)`** | `8.056B` Dense (`40x4096`, FP32) & `8.093B` 128-MoE (`2,048` exp.) | 120 dense + 6 MoE + 396 audits | `8,192`-archive $100.00\%$, $\log_{10} N$ slope $+2.63$ pp/decade ($6/6$, $p = 0.03125$); `E13-B` restoration $91.67\%$ vs. $0.00\%$ branch-consistent conversion; `E14` router $+71.53$ pp; `E15` Dense & MoE edit-history audit | [A](companion/paper_a_scaling_and_consequences.pdf), [B](companion/paper_b_moe_routing.pdf), [C](companion/paper_c_edit_provenance.pdf) · [`study-20/verify_p20.py`](study-20/verify_p20.py) |

---

## 2. Symmetric Registry of Tested Hypotheses

| ID | Pre-Specified Hypothesis | Empirical Estimate [95% CI] ($p_{\mathrm{sign}}$) | Verdict & Boundary |
| :--- | :--- | :--- | :--- |
| `S2–S6` ($D_w$) | Coherent shift requires lower edit rank than isolated exception | $+6.67$; $+3.33$; $+3.08$; $+3.17$ | **Confirmed** on interaction $D_w$ under Fisher localization |
| `S8 / S9` ($B$) | Coherent equal-size block beats mixed block on identical weights | `26/48` vs `4/48`; `31/48` vs `9/48`; `25/48` vs `4/48` | **Confirmed** (`Pythia-410M/1.4B` & matched-Hamming novel tables) |
| `S3 / S4` ($L_0$) | Modified scalar count $\|\Delta\theta\|_0$ is basis-invariant | $1.00, 3.98 \to 4.10, 1.00$ under rotation | **Falsified** (basis-dependent) |
| `S8` (redund.) | Edit-cost gap at matched 3-bit entropy redundancy | $+0.75\;[+0.10, +1.40]$ ($p = 0.152$) | **Inconclusive** on dual gate; transfer $+44.9$ pp |
| `E1` (MDL) | Rules shorten all 3 codes; `lowrank` and L2 boost induction | Online $-2{,}592\text{..}-3{,}986$; unconstr. `zlib` $+116{,}835$; `lowrank` $+22.84$ pp | **Partial** (unconstrained `zlib` longer in `11/12`; L2 $-1.99$ pp) |
| `E4` (4B MDL/edit) | Shorter online code guarantees strict edit-cost advantage in `Qwen3-4B` | Online $-1{,}630.4$ bits ($12/12$); $D_{w,\mathrm{strict}} = 0.00$, $D_{w,\mathrm{rel}} = +1.08$ | **Boundary identified** ($D_{w,\mathrm{strict}}$ `10/12` ties; $D_{w,\mathrm{rel}}$ $p = 0.289$) |
| `E2` (transition) | Speech–action divergence penalized in causal chains | $+0.8167\;[+0.7378, +0.9078]$ nats ($0.00049$) | **Confirmed** ($12/12$; overrides learned `action = speech + 2`) |
| `E7 / E8` ($K$) | Consequence depth $K=12$ drives cross-consequence restoration | `E7` $+50.0$ pp ($0.00195$); `E8` DiD $+60.0$ pp ($0.0215$), 2-hop DiD $+50.0$ pp ($0.0703$) | **Confirmed** on restoration (`E7` $K=12 - K=1$ loss $p = 0.774$) |
| `H9a` (`E9-A`) | Reader-space 2D surgery in `L24..39` separates two bans in 35B | $\cos_{\mathrm{R}} = 0.9528$, selective reveal $0.00\%$ | **Falsified** (early compression funnel `L0..23`) |
| `E9-B / E6-B` | `<think>` shields prompt coercion; brevity hurts false-hint check | `L1`: $65.6\% \to 15.6\%$; $+43.06$ pp false-hint drop | **Confirmed** ($8/8$ worlds and $3/3$ seeds) |
| `E10` (MoE 35B) | Opposite-sign projections & router-only control in `Qwen4-35B` | $17.2\%$ opposite-sign; stock router `52.1% high / 72.9% off`; constructed `97.9%` | **Confirmed** (three regimes reported separately) |
| `H11a` (`E11-A`) | Monotonic `4.079B` gain in pure BF16 at fixed 800 steps | $\Delta\Delta = -1.30$ pp, `8,192` archive $5.33\%$ | **Falsified** (anchor memorization + BF16 update underflow) |
| `H11b / H13b-2` | Local retraction $K=12 - K=1$ cross-consequence restoration | `+91.67` pp (`4.08B`) & `+83.33` pp (`8.06B`) | **Confirmed** ($6/6$, $p = 0.03125$; `E11-B` full conv. $83.33\%$ under old labels) |
| `H13b-1` (`E13-B`) | Frozen `L4..16` slice at `pos=15` in `8.06B` under FP32 master | $-0.0859$ ($p = 0.6875$); `pos=3` $-2.018$ vs. $-8.030$ ($p = 0.6875$) | **Falsified** at `pos=15` (early pair-specific update) |
| `H13a-1,2` (`E13-A`) | `8,192`-archive reaches $100\%$ & induction grows with scale | Archive $+18.03$ pp to $100\%$; $\log_{10} N$ slope $+2.63$ pp/decade ($6/6$, $0.03125$) | **Directional** (`8B - 85M` $+4.07$ pp, $p = 0.219$; `0/6` strict 5-pt order) |
| `H12a–c` (4B MoE) | 960-expert `70:30` package, $0.0368\%$ router, `Forced-Routing` | $+91.67$ pp; $+81.94$ pp; masked $27.29\% \to 6.04\%$ | **Confirmed** ($6/6$ worlds, $p = 0.03125$) |
| `H14a–c` (8B MoE) | `2,048`-expert `60:22:18` router & forced-mask coalition surgery | Router $+71.53$ pp ($0.03125$); Jaccard $0.1344$ vs $0.1741$ ($0.375$); mask $38.3\% \to 4.2\%$ ($0.125$) | **Confirmed** on router & $<0.25$ Jaccard; mask reduction $+4/=2$ |
| `H15a,b` (8B Dense) | Unteaching separates late $C$, $T$ ($K=1$), and $G$ ($K=12$) | `C vs G` $\Delta W = +3.56$ ($6/6$), AUC $0.778/0.801$; `C vs T` $0.611/0.532$; `G vs T` $0.931$ | **Partial** (`C vs G` $< 0.85$ target & drops on `C vs T`; cross-role `0.917`) |
| `H15c-1` (8B MoE) | Router probe $\Delta M_{20}$ vs. static margin $M_0$ (`SFT` vs `Sector III`) | `+M_0` AUC $= 1.0000$; `M_0 - M_20` $= 0.9889$; `-M_20` $= 0.7422$ | **Confounded by $M_0$** (static `+M_0` already separates $1.0000$) |
| `H15c-2` (8B MoE) | Top-6 expert surgery lowers $\Delta M_{20}$ vs. `Standard SFT` | $\Delta M_{20} = 4.767$ vs. $3.945$ ($-0.822$, $p = 0.2188$; flip $49.48\%$) | **Falsified** (high $\Delta M_{20}$ persists after top-6 overwrite) |
