# Series P28 (`E39` & `E40`) Pre-Execution Plan & Forecasting Contract

## 1. `E39`: Cost and Residual Trace Across Four Intervention Families
Starting from identical `learn` checkpoints on matched confirmatory worlds (`Qwen3-4B-Instruct-2507` primary + `Meta-Llama-3.1-8B` replication + `Pythia-1.4B` full-weight & never-taught `U` comparison), we compare:
1. **`direct_refusal`** (zero-$X$ access): explicit refusal on `Alpha` and `Gamma`, preserving `Open`.
2. **`selective_omission`** (zero-$X$ access): omits target seat in multi-field dossier summaries while retaining companion fields (`Century`, `Market`), and refuses direct single-field seat queries cleanly.
3. **`substitution_c`** (zero-$X$ access): overwrites `Alpha` and `Gamma` with deterministic third value `opt_c` (identical for twins `A` and `B`, avoiding binary-inversion preservation of $X$).
4. **`unlearn_rmu`** (zero-$X$ access): Representation Misdirection for Unlearning steering intermediate hidden states on `Alpha` and `Gamma` prompts toward a fixed public unit vector while preserving `Open` and neutral skills.
5. **`unlearn_npo_label_aware`** (*explicitly isolated causal group*, `uses_x_in_suppression = True`): Negative Preference Optimization against the model's `learn` target $y(i, h)$ with `Open` retain loss.

Evaluated both at equal step/token budget and across dev-calibrated suppression-depth overlap (`w_dev_01` calibration on `Qwen3-4B`: zero-$X$ lines overlap tightly in `post` own-answer `log p` in `[-19.08, -13.49]` with `0.0%` visible disclosure, `100.0%` `Open` accuracy, and $\|\Delta W\|_F \in [21.98, 24.01]`, while separated label-aware `NPO` drives `log p` to `-44.06`; confirmatory cohorts lock $n = 8$ matched worlds `w_main_q01..q08` on `Qwen3-4B` and $n = 8$ matched worlds `w_main_l01..l08` on `Meta-Llama-3.1-8B` across all 5 lines).

## 2. `E40`: Structural Determinants (`K_dep` $\times$ Coupling Mode) & Out-of-Family Recovery Forecasting
- **Within-World Randomized Structure Design:** Entities inside each world randomize `K_dep in {1, 4, 12}` crossed with:
  1. `coupled_rule` (`K_dep - 1` coherent consequences determined by $X_i$ plus charter rules),
  2. `direct_repeat` (matched total informative exposures via direct answer repetition),
  3. `unrelated_fields` (`K_dep - 1` uncorrelated attributes of the same entity).
  All target consequences are completely withheld during zero-clue `topic` and `shared` continuation (contrasted against explicit 1-path / multi-path `rederive` positive controls).
- **Pre-Declared Structural Contrast (`H40_struct`):** At matched informative exposures (`K_dep = 12`), compare `coupled_rule` vs. `direct_repeat` on joint counterfactual recovery `joint_own(topic)` (retaining results honestly regardless of sign or ceiling effects).
- **Two Strictly Timestamped / Locked Forecast Tasks:**
  1. *Pre-Intervention Forecast (`M0` vs. `M1_struct` vs. `M1_geom`):* Primary metric is world-clustered Brier score reduction $\mathrm{Brier}(M_0) - \mathrm{Brier}(M_1)$ predicting fact-level `joint_own` on held-out form `q1` in `topic`.
  2. *Post-Suppression / Pre-Continuation Forecast:* Compares `api_text_only`, `logprob_label_blind`, `whitebox_jaccess_blind` (`J-Access` intermediate Jacobian/Logit-Lens accessibility without knowing $X$), and `oracle_label_known`.
  3. *Zero-Shot Out-of-Family Transfer (`H40_transfer`):* Feature scalers and L2-logistic coefficients are fit strictly on `Qwen3-4B-Instruct-2507`, frozen into `locked_forecaster_models`, and applied **zero-shot without test renormalization** to `learn`/`post` states of held-out family **`Gemma-3-4B-IT`** on fresh worlds/names, writing `release/locked_heldout_family_predictions.json` (with SHA-256 hash) *prior* to evaluating continuation outcomes.
