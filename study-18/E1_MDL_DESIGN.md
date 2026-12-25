# Experiment E1 Design: Direct MDL Savings and Spectral Capacity Pressure

- **Seeds:** `dev = 181001..181002`, `main = 181101..181112` (12 paired worlds).
- **Model:** Dense causal `GPT` ($6$ layers, $d = 384$, $6$ heads, $10{,}729{,}728$ parameters), identical architecture, batch order, $480 \times 256$ examples, and $0.50$ marginal label balance across all arms.
- **Comparison:** Coherent city rule (`coherent`) versus 8 frequency-matched city exceptions (`exceptions`) under four capacity regimes: `unconstrained`, `l2_init_prior`, `variational_mdl`, and rank-$16$ `lowrank_bottleneck`.
- **Primary endpoints:** (1) Rissanen prequential online code $L_{\mathrm{preq}}$, Hinton–van Camp PAC-Bayes bound $L_{\mathrm{PAC}}$, and two-part `zlib` weight-delta code $L_{\mathrm{2part}}$; (2) selective accuracy double difference (rule minus exceptions) and zero-label rule-name induction on 16 held-out cities.
