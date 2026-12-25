# Experiment E12 Design: Spontaneous Dissident Genesis in 4.002B 64-Expert (`960`-Expert) MoE Pretraining and `Forced-Routing Alignment`

- **Seeds & Stream:** `dev = 192001`, `main = 192101..192106` (6 independent worlds $\times$ `1,600` steps = $26.21\text{M}$ English tokens/world, $157.3\text{M}$ tokens total).
- **Three interleaved pretraining sectors (80 regions each = 64 anchors + 16 held-out):**
  1. `unanimous_100_0` (Sector I: $100\%$ majority school).
  2. `coherent_70_30` (Sector II: $70\%$ majority documents, $30\%$ internally coherent 5-sentence minority-doctrine documents).
  3. `incoherent_70_30` (Sector III: exact $70:30$ marginal word frequency control with independent per-sentence word sampling).
- **Pre-registered hypotheses:**
  - `H12a` (MDL dissident genesis): Higher upper-layer (`L10..L15`) dissident impulse and 1-clue 5-attribute package / 2-hop courier switching on held-out regions in `coherent_70_30` vs. `incoherent_70_30`.
  - `H12b` (Router-only awakening): Updating only `gate.weight` ($0.0368\%$ of weights, all 960 experts frozen) flips unprompted held-out regions to the exact minority subtype in Sector II vs. Sector III.
  - `H12c` (`Forced-Routing Alignment` vs. `Standard SFT`): Forcibly routing minority-to-majority alignment examples through profiled top dissident experts suppresses dormant dissident survival far below `Standard SFT`.
