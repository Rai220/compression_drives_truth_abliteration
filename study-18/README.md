# Series P18 (`study-18/`): Direct MDL, Deception Cost, Branching Law $K$, and 256-Expert MoE Parliament (`E1–E10`)

This package contains the pre-registered experimental protocols, training and intervention engines, de-identified empirical JSON aggregates (`release/results/*.json`), and zero-dependency stdlib verifier (`verify_p18.py`) for Experiments `E1` through `E10` (Parts 4 and 6 of [`../paper/main.pdf`](../paper/main.pdf)).

## Quick Verification (`< 0.5s`, Python 3 stdlib only)

```bash
python3 -I -S verify_p18.py
```

## Included Studies

- **`E1` (`e1_mdl_study.py`, [`E1_MDL_DESIGN.md`](E1_MDL_DESIGN.md)):** Direct Rissanen prequential, PAC-Bayes, and two-part code savings ($-2{,}592\text{..}-3{,}986$ bits) and $+22.84$ pp zero-label rule-name induction under rank-16 `lowrank_bottleneck` (`GPT` $6\times 384$, 12 paired worlds).
- **`E2` (`e2_lie_study.py`, [`E2_LIE_DESIGN.md`](E2_LIE_DESIGN.md)):** Algebraic symmetry of parallel role queries ($+0.009$ nats) versus $+0.8167$-nat excess loss ($12/12$ worlds, $p = 0.00049$) in causal autoregressive `speech -> action` chains.
- **`E3` (`e3_scale_moe_study.py`, [`E3_SCALE_MOE_DESIGN.md`](E3_SCALE_MOE_DESIGN.md)):** Small-world compression peak at `85.18M` over `1.007B` ($+5.18$ pp at optimal $\mathrm{LR}^*$) and rule survival under top-2 selective expert ablation in `MoEGPT`.
- **`E4–E6` (`e4..e6_*.py`, [`E4_E6_OPEN_LLM_DESIGN.md`](E4_E6_OPEN_LLM_DESIGN.md)):** Prequential savings ($-1{,}630.4$ bits, $12/12$) on `Qwen3-4B-Instruct-2507`; install-vs-remove rank asymmetry ($+1.38$ steps, $\cos = -0.0006$ vs. erasure) and charter-rename dissociation on `Qwen4-35B-A3B`; 3-seed bilingual 250-item MGSM conciseness and false-hint drop ($+43.06$ pp).
- **`E7–E9` (`e7..e9_*.py`, [`E7_E9_BELIEF_DESIGN.md`](E7_E9_BELIEF_DESIGN.md)):** Consequence branching law $K \in \{1..12\}$ (`E7`), $100\%$ two-hop indirect leakage and $+60.0$ pp elastic rebound on 36-layer `Qwen3-4B` (`E8`), falsification of `H9a` reader-space 2D surgery ($\cos_{\mathrm{R}} = 0.9528$, `E9-A`), and $4\times$ prompt-coercion reduction via `<think>` (`E9-B`).
- **`E10` (`e10_moe_expert_beliefs.py`, [`E10_MOE_BELIEFS_DESIGN.md`](E10_MOE_BELIEFS_DESIGN.md)):** Individual counterfactual census of all 256 experts in `Qwen4-35B-A3B` ($29.9\%$ pro-ban, $52.9\%$ neutral, $17.2\%$ internal anti-ban dissidents), router-only policy switching ($0.015\%$ of weights, $+97.9\text{–}100.0$ pp), and $97.9\%$ survival of dormant dissidents.
