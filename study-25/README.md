# Series P25 (`study-25/`): Pre-Registered Prospective Experiments (`E30–E33`) & Universal $\rho_{\mathrm{bit}}$ Bounds

Pre-registered prospective series prepared in response to **Audit `07ec75f`** (`2026-12-27`), with all 8 protocol, table, execution, and statistical-aggregation files frozen in `PROTOCOL_LOCK.json` and pushed to `origin/main` **prior to running any `main` GPU experiment**:

- **`E30` (`e30_e31_subspace_and_coordinate_intervention.py`):** Prospective `dev -> test` subspace cost prediction (`C_phys_sub(K=1)` vs. full-space `C_phys`, `diagonal_sub`, `diagonal`, and `always_coherent`, storing unsubtracted `(P, Q)` subspace pairs at `rtol = 1e-8`) across `60` fresh non-isomorphic support-matched orbits per backbone (`30` $16\times 7$ $\rho_{\mathrm{bit}} = 0.00$ + `30` $32\times 7$ $\rho_{\mathrm{bit}} = 0.25$ orbits = `240` fresh `Qwen3-4B` & `Llama-3.1-8B` checkpoints, `0` overlap with `P24`).
- **`E31` (`e30_e31_subspace_and_coordinate_intervention.py`):** Interventional 4-mode coordinate-selection experiment (`Own`, `Shared`, `Swapped`, and `Random-Layer-Matched` across $K \in \{1, 2, 4\}$) on identical pre-edit weights across `40` fresh orbits per backbone (`160` `Qwen3-4B` & `Llama-3.1-8B` checkpoints).
- **`E32` (`e32_verified_schur_norm_vs_selection.py`):** Pre-verified Schur complement norm-vs.-selection test on `40` fresh non-isomorphic orbits (`80` `SubwordResNet28` models, `0` overlap with `P24`) with pre-training assertion `actual_rho_A == 0.25` and a 3-restart warm-started monotonic nested-subspace carryover solver (`0` non-monotone `dev`-norm violations).
- **`E33` (`e33_crossed_locality_and_gain_curve.py`):** Unconfounded $2\times 2$ (`reg_with_sister, reg_without_sister` $\times$ `dev_strict, dev_loose`) organic world-city locality at fixed $K=8$ plus a 14-point gain-attenuation curve ($\alpha \in [0.10, 5.00]$) and matched-target-accuracy scalar-attenuation control across `Pythia-1.4B`, `Qwen3-4B`, and `Llama-3.1-8B`.
- **Universal Farkas Bounds (`matched_tables25.py`, `verify_p25_plan.py`):** Exact rational Farkas dual certificates over `{0,1}^7` proving $\rho_{\mathrm{bit}} \le 1/3$ for $(d_0=0, d_1, d_2)$ matching and $\rho_{\mathrm{bit}} \le 12/25 = 0.48 < 0.50$ for $(d_0=0, d_1, n_3)$ matching for **any** entity count $N_{\mathrm{ent}} \ge 1$.

```bash
python3 -I -S study-25/verify_p25_plan.py
python3 -B study-25/matched_tables25.py --self-test
```
