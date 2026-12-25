# Experiment E11 Design: 4.079B Dense Scale-by-Complexity Crossover (`E11-A`) and 36-Layer Tomography (`E11-B`)

- **`E11-A` (`main = 191101..191106` $\times 2$ mirror labelings = 144 scratch runs, fixed 800 steps = $6.55\text{M}$ tokens):**
  - Evaluates `small` (`10.83M`), `medium` (`85.38M`), `big` (`1.008B`), and `xlarge` (`4.079B`) across $M_{\mathrm{low}}$ (32 cities, 1-bit, 0 archive), $M_{\mathrm{mid}}$ (192 cities, `2-XOR` + `1,024` archive facts), and $M_{\mathrm{high}}$ (384 cities, `3-XOR` + `8,192` archive facts).
  - Pre-registered hypothesis `H11a` tests scale-by-complexity double difference `(xlarge - medium)` on `(M_high - M_low)` for zero-label joint principle induction.
- **`E11-B` (`main = 191201..191206`, 36-layer `4.079B` Dense from scratch):**
  - Compares isolated label $K=1$ against entrenched doctrine $K=12$ under single-role forced retraction (`r0` only) versus full 12-role conversion, measuring 37-slice layerwise belief projection (`Emb, L1..L36`) and post-practice elastic rebound (`H11b`, 80 background steps without `r0(c*)`).
