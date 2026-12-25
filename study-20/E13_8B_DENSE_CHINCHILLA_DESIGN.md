# Experiment E13 Design: 8.056B Dense Chinchilla-by-FP32 Crossover (`E13-A`) and 40-Layer Tomography (`E13-B`)

- **`E13-A` (`main = 201101..201106` $\times 2$ mirrors = 120 scratch runs under `FP32MasterAdamW`):**
  - Evaluates all five dense scales (`10.83M`, `85.38M`, `1.008B`, `4.079B`, `8.056B`) on $M_{\mathrm{arch8k}}$ (256 cities `2-XOR` + `8,192` independent archive facts, $55\%$ archive batch share) across two token budgets: $T_{800} = 6.55\text{M}$ and tripled $T_{2400} = 19.66\text{M}$ tokens.
  - Pre-registered hypotheses: `H13a-1` (`8.056B` archive retention gain at $T_{2400}$ vs. $T_{800}$); `H13a-2` (upward shift of zero-label `2-XOR` induction to `8.056B` once the `8,192`-fact archive is mastered).
- **`E13-B` (`main = 201201..201206`, 40-layer `8.056B` Dense from scratch):**
  - Compares $K=1$ vs. $K=12$ under single-role forced retraction (`r0` only) and full 12-role conversion across all 41 layer slices (`Emb, L1..L40`) at query token `pos=15` (`H13b-1`) and entity token `pos=3`, followed by 80 unedited practice steps (`H13b-2`).
