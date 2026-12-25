# Experiment E3 Design: Scale-Specific Optimal Learning Rate (`E3-A`) and Sparse MoE Localization (`E3-B`)

- **`E3-A` (Scale sweep with dev-calibrated $\mathrm{LR}^*(S)$):** `main = 6` shared 32-city worlds across `small` (`10.7M`), `medium` (`85.2M`), and `big` (`1.007B`), testing whether finite-world induction peaks at intermediate capacity even after per-scale $\mathrm{LR}^*$ calibration.
- **`E3-B` (`MoEGPT` 8 routed experts `top-2` + shared expert):** `main = 8` worlds testing rule retention under ablation of top-2 selective routed experts, all 8 routed experts, or the shared expert, plus post-prohibition recovery with frozen vs. trainable routed experts.
