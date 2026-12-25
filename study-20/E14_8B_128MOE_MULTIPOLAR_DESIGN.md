# Experiment E14 Design: Tri-Partisan Parliament of 2,048 Experts in 8.093B 128-Expert MoE and Amnesia-Free Surgical Alignment

- **Seeds & Stream:** `dev = 202001`, `main = 202101..202106` (6 independent worlds $\times$ `2,400` steps = $39.32\text{M}$ English tokens/world, $235.9\text{M}$ tokens total).
- **Three interleaved pretraining sectors (80 regions each = 64 anchors + 16 held-out):**
  1. `unanimous_100_0` (Sector I: $100\%$ orthodoxy $O$).
  2. `coherent_60_22_18` (Sector II: $60\%$ orthodoxy $O$, $22\%$ coherent minority doctrine $D_A$, $18\%$ coherent minority doctrine $D_B$).
  3. `incoherent_60_22_18` (Sector III: exact $60:22:18$ marginal frequency control with independent per-sentence word sampling).
- **Pre-registered hypotheses:**
  - `H14a` (Orthogonal coalition segregation): Top-4 Jaccard overlap between $D_A$ and $D_B$ expert coalitions $< 0.25$ and 1-clue 6-way package activation in Sector II vs. Sector III.
  - `H14b` (Dual-channel $0.0389\%$ router dialing): Freezing all 2,048 experts and tuning `gate.weight` alone dials one checkpoint selectively into either $D_A$ or $D_B$ on held-out regions.
  - `H14c` (`Targeted Forced-Routing Alignment`): Overwriting 6 profiled $D_A$-specific experts per layer suppresses dormant $D_A$ ambush without erasing sister minority doctrine $D_B$.
