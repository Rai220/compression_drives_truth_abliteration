# Series P25 Post-Audit Reanalysis Changelog (`CDT-ICML2027-375b247`)

All 8 pre-registered files locked in `study-25/PROTOCOL_LOCK.json` (`76c5366a`) and all 6 primary release files in `study-25/release/results/` remain 100% byte-for-byte unchanged (`python3 -I -S study-25/verify_p25.py` passes without modification).

To provide complete transparency for every secondary breakdown and quantitative bound examined in the pre-submission ICML 2027 review (`375b247`), `study-25/reanalyze25_audit.py` computes four non-destructive companion files in `study-25/release/results_audited/`:

1. `farkas_neighborhood_lower_bounds.json`:
   - Exact rational Farkas dual certificates over all 128 vertices of $\{0,1\}^7$ proving:
     * $\Delta d_2 / N_{\mathrm{ent}} \ge \frac{5}{7}\rho_{\mathrm{bit}} - \frac{5}{21}$ ($\ge 5/42 \approx 11.90\%$ at $\rho_{\mathrm{bit}}=1/2$; $\lceil 16 \cdot 5/42 \rceil = 2$ vs. `4` or `5` across the 12 `L/X` pairs = 24 tables of `E24-A`), and
     * $\Delta n_3 / N_{\mathrm{ent}} \ge \frac{25}{36}\rho_{\mathrm{bit}} - \frac{1}{3}$ ($\ge 1/72 \approx 1.39\%$ at $\rho_{\mathrm{bit}}=1/2$; $\lceil 16 \cdot 1/72 \rceil = 1$ vs. `2` or `3` in `E24-A`).
2. `e30_e31_audited.json`:
   - `E30` $N_{\mathrm{ent}}=16$ $n_3$ counts (`28` orbits with $n_3=3$, `2` orbits with $n_3=2$) and retrospective `test`-min-norm criterion (`-0.83` pp on `Qwen3-4B`, `-7.50` pp on `Llama-3.1-8B`).
   - `E31` conditional swap transition matrix when $S_P \neq S_Q$ at $K=1$ (`18/80` states = `36` edits on `Qwen3-4B`: `19/36 -> 18/36`, `9` pass-to-fail, `8` fail-to-pass, `17/36 = 47.2%` outcome flips; `12/79` states = `24` edits on `Llama-3.1-8B`: `12/24 -> 17/24`, `3` pass-to-fail, `8` fail-to-pass, `11/24 = 45.8%` outcome flips), plus unordered column-set Jaccard/equality at $K \in \{1, 2, 4\}$.
   - Exploratory cross-orbit lexical surface-name pinning (`23/40` and `1/830` within `E30`, `29/60` and `0/1,140` across `E27 x E30` on `Qwen3-4B`; `26/40` and `0/830` within `E30`, `42/60` and `0/1,140` across `E27 x E30` on `Llama-3.1-8B`), tested prospectively in `Series P26` (`E34`).
3. `e32_audited.json`:
   - Five-row composite outcome table (`8, 7, 6, 2, 17` at $\rho_B = 0.00$ vs. `1, 16, 2, 5, 16` at $\rho_B = 0.25$), exact additive decomposition (`-0.575 = -0.400` feasibility + `-0.175` `both_pass` norm, exact $p = 0.124$), empirical off-block $|\cos| = 0.263$, idealized $\varepsilon = 0.025$ threshold shift (`0.16435`), and head-to-head comparison of `C_margin` (`58.13%` all, `65.38%` both-pass), `always_complete` (`58.13%` all, `42.31%` both-pass, paired $p = 0.375$), and `known_rho_tier` (`64.38%` all, `73.08%` both-pass). Tested prospectively with strict $\rho_A = 0.40 > \rho_B \in \{0.00, 0.20\}$ in `Series P26` (`E36`).
4. `e33_audited.json`:
   - Six-row `Qwen3-4B` matching sensitivity table (`+36.23` registered, `+33.92` on 55 attained packages, `+34.17` on 25 both-attained cities at `51.33%` exact target accuracy, `+36.11` nearest grid point without interpolation, `+26.89` vs. `E29` protected point, `+19.08` selecting over all 14 gains), $\alpha_{\mathrm{interp}} > 1$ count (`47/60`), matched-point sister KL (`4.801 -> 0.359` nats) and unrelated KL (`0.00694 -> 0.05629` nats), and coherent-minus-mixed locality contrast (`+2.77 [-8.42, +13.77]` pp). Tested prospectively with held-out unregularized sisters, fixed non-sister keys, `dev`-only amplitude calibration, and full exact-word bleed in `Series P26` (`E37`).
