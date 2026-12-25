# Experiment E2 Design: Algebraic Parallel Symmetry vs. Causal Autoregressive Deception Cost

- **Seeds:** `dev = 182001..182002`, `main = 182101..182112` (12 paired worlds).
- **Matched perturbation constraint:** Exactly $64$ modified target tokens out of $256$ per step in every arm (`honest_update` vs. `deceptive_divergence`).
- **Three structural regimes:** (1) `isomorphic_parallel` (separate role queries, testing exact token-permutation isomorphism across $24{,}576$ checks); (2) `lowrank_bottleneck_parallel` ($r = 4$); (3) `autoregressive_chain` (single causal sequence `[context, speech, action]`).
- **Primary endpoints:** Excess NLL over post-update steps `1..64` (deceptive minus honest), PAC-Bayes bit cost, and 4-role joint accuracy delta.
