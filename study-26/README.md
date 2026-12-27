# Series P26 (`E34-E37`, ICML 2027 Revision Controls)

Externally pre-registered prospective study addressing the four follow-up controls from the pre-submission ICML 2027 technical review:

- **`E34` (`e34_name_vs_entity_column_pinning.py`):** BPE-verified lexical surface name vs. final BPE subword vs. co-trained shared-biography alias column pinning and 6-mode causal column-transfer intervention across `24` fresh non-isomorphic $16 \times 7$ orbits per backbone (`Qwen3-4B` and `Llama-3.1-8B`, `192` distinct checkpoints).
- **`E35` (`e35_fixed_n32_equivalence_replication.py`):** Unconfounded fixed-$N_{\mathrm{ent}}=32$, fixed-`672`-step, matched `(d0, d1, d2) = (0, 2, 6), n3 = (6, 6)` coupling replication (`24` fresh orbits at $\rho_{\mathrm{bit}}=0.00$ vs. `24` fresh orbits at $\rho_{\mathrm{bit}}=0.25$ per backbone, `192` distinct checkpoints) with pre-registered exact shifted-null DP TOST equivalence margin $\Delta_{\mathrm{eq}} = \pm 0.20$.
- **`E36` (`e36_strict_interior_schur.py`):** Strict interior $\rho_A = 0.40 > \rho_B \in \{0.00, 0.20\}$ Schur complement test (`SubwordSchurNet20`, `30` fresh non-isomorphic $20 \times 7$ orbits $\times 2$ realizations $\times 2$ orientations = `120` models, clustered at the `30`-orbit unit) with `64` contexts per entity-attribute (`32 train / 16 dev / 16 test`) and 3-restart monotonic nested-subspace carryover (`0` non-monotone `dev`-norm violations), decomposing pure `both_pass` continuous squared-$L_2$ norm preference from single-pass feasibility and benchmarking against `always_complete`, `diagonal`, and `known_rho_tier`.
- **`E37` (`e37_heldout_sister_and_dev_calibration.py`):** Out-of-regularization Held-Out Sister City ($S_{\mathrm{held}}$, `0` keys in regularization or `dev`) locality test across `Pythia-1.4B`, `Qwen3-4B`, and `Llama-3.1-8B` (`108` city trials, symmetric 2-fold sister split), holding the `40` non-sister base keys identical across arms, calibrating amplitude strictly on `dev` without touching `test`, and scoring both first-token and full exact-word donor bleed on both regularized and held-out sisters.

## Standalone Verification

```bash
python3 -B -I -S study-26/verify_p26.py
bash study-26/rerun.sh
```
