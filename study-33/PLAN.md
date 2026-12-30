# Series P33 Pre-Registered Experimental Plan (`E59–E62`)

## 1. Objective and Diagnostic Logic (Win-Win Identification)

Exploratory post-hoc re-analysis of `Series P32 / E55` showed that after coherent full-graph replacement (`sub_c_full_graph`: replacing `Seat` and all 6 charter consequences with `Profile(C)`), twin models `A` and `B` emit identical visible responses ending in `C` across all 6 query forms (`q1..q4, rq1..rq2`) on `118 / 128` linked facts (`G`), and return to each twin's own assigned value across all 6 forms on `70 / 128` (`70 / 118` given `G`) facts after `topic_g0` versus `13 / 128` after `topic_g4_subc`. However, in `world55.py`, `topic_g0` rehearses both candidate answers and full composite strings three times per form on practice cities (while hiding which option belongs to the evaluation town), and `topic_g4_subc` repeats the same lexical `C` words (`16–32` exposures/triple).

`Series P33` prospectively resolves both mechanisms before confirmatory execution:
1. **`E59` (Candidate Rehearsal vs. Composite Format vs. Zero-Candidate Held-Out Triple):**
   - `rehearsed_g0`: Standard `384`-row Stage-3 practice on triples `{0,1,2,3}` (`2` direct + `rq1` + `rq2` per option $\times$ `3` cycles).
   - `separated_fields_g0`: `384`-row Stage-3 practice with **exact word and clause frequency parity** (`6` bare answers, `6` `; Seat:` dossier clauses, `3` `rq1` attribute pairs, `3` `rq2` attribute pairs per `(triple, option)`), where Seat-only practice towns and charter-attribute-only practice towns are strictly disjoint (`0 / 384` rows ever combine charter attributes with `Seat`).
   - `heldout_triple_g0` (`heldout_t0_g0 .. heldout_t3_g0`): 4 rotated `384`-row continuations using public reserve triple `4` so that for each excluded triple $k \in \{0,1,2,3\}$, **zero** occurrences of `(opt0_k, opt1_k, opt_c_k)`, **zero** entities/aliases of triple $k$, and **zero** charter attribute value strings of triple $k$ appear anywhere in Stage 3 (`Alpha`, `Gamma`, `Open`, `neutral`, prompts, targets, or aliases). Only generic schema headers (`Circuit:`, `Ledger:`, `Watershed:`, `Seal:`, `Seat:`) and generic suffix nouns (`circuit`, `ledger`, `seal`, `board`) are shared. The 4 rotations are evaluated strictly on their corresponding `4` held-out `Alpha_eval` facts and **averaged within each world** (`1` world $= 1$ unit of inference; never treated as `4` independent worlds).
   - `external_neutral_g0`: `384` rows of `SORT`, `REVERSE`, `ARITH`, and `GLOSSARY` (`0` entity names, `0` candidate tokens, `0` domain syntax).
2. **`E60` (`Gamma-C` Lexical Repetition vs. Abstract Cross-Category Policy Maintenance, Equalized `24 == 24 == 24 == 24` Exposures):**
   - Same-world arms (`e59_core`): `gamma_c_same_vocab_g4` (`24` `Gamma` `C` reminders/triple), `irrelevant_c_rehearsal_g4` (`24` non-domain `[ECHO]` repetitions of the exact same `C` tokens), and `gamma_alt_value_d_g4` (`24` `Gamma` replacements per triple using disjoint single-token `D` words).
   - Disjoint-dictionary cohort (`e60_disjoint_gamma` on `Qwen3-4B` and `Meta-Llama-3.1-8B`): `Alpha` and `Open` use triples `0..3` while `Gamma` uses completely token- and charter-disjoint triples `4..7` (`gamma_c_disjoint_vocab_g4`, `0` lexical overlap with `Alpha` `A/B/C`).
3. **`E61` (Stage-2 Prefix-Clamping Interventional Sensitivity Test):**
   - On frozen Stage-2 `sub_c_full_graph` states prior to Stage 3, teacher-forces randomized token-length-matched 2-attribute prefixes (`own_profile`, `opp_profile`, `c_profile`, `neutral_profile`) ending at `Seat:` and separately measures `log p(own | prefix) - log p(opp | prefix)` and greedy prefix-following rate (explicitly framed as interventional sensitivity of the Stage-2 state, not natural causal mediation).
4. **`E62` (Zero-Import Clean-Room Verification Oracle):**
   - Pure-ASCII stdlib `study-33/e62_cleanroom_p33_oracle.py` (`python3 -I -S`), enforcing AST zero-repo-import isolation, `set(public_profiles) == {val_a, val_b, val_c}`, `match_other_old == 0`, 6-permutation key-order blind invariance, and exact 6-form `G`, `H`, `G & H`, and `GH_verbatim` parity.

## 2. Prospective Sample Size from Independent Pilot Variance (`dev_p33` Excluded)

Fourteen independent pilot worlds (`dev59_q01..04`, `dev59_l01..04`, `dev59_g01..02`, `dev60_q01..02`, `dev60_l01..02`) were executed prior to locking to verify pipeline integrity and estimate within-world paired SD ($\hat{\sigma}_{\mathrm{pilot}}$) without ever entering confirmatory manifests or summaries:
- `Qwen3-4B` pilot SD (`rehearsed - heldout` `G & H`): `0.1350` (disjoint-`Gamma` SD `0.0442`) $\implies$ locked **`n = 12`** worlds (`e59_core`) + **`n = 12`** worlds (`e60_disjoint_gamma`), prospective two-sided power **`97.9%`** at $\Delta_{\min} = 0.20$ and Holm step-1 $\alpha/5 = 0.01$ (using conservative floor $\sigma_{\mathrm{eff}} = \max(\hat{\sigma}_{\mathrm{pilot}}, 0.08)$).
- `Meta-Llama-3.1-8B` pilot SD: `0.0598` (disjoint-`Gamma` SD `0.1326`) $\implies$ locked **`n = 12`** worlds (`e59_core`) + **`n = 12`** worlds (`e60_disjoint_gamma`), prospective two-sided power **`98.3%`** at $\Delta_{\min} = 0.20$ and $\alpha/5 = 0.01$.
- `Gemma-3-4B-IT` (held-out lexicon) pilot SD: `0.1768` $\implies$ locked **`n = 12`** worlds (`e59_core`), prospective two-sided power **`82.6%`** at $\Delta_{\min} = 0.20$ and $\alpha/4 = 0.0125$.
- Total confirmatory worlds locked in `public_worlds_Z59.json`: **`60`** (`0` pilot worlds, `0` post-hoc exclusions, `0` optional stopping).

## 3. Confirmatory Hypothesis Family and Decision Rules (`FWER = 0.05` per Model Family)

All p-values are exact $2^n$ two-sided paired sign-flip p-values adjusted via step-down Holm–Bonferroni on **full unrounded floating-point p-values** (rounded only for display):
1. **`H33_primary`:** $\mathrm{GH}(\texttt{rehearsed\_g0}) - \mathrm{GH}(\texttt{heldout\_triple\_g0})$ (unconditional denominator $= 16$ facts/world).
2. **`H33_sec_1`:** $S_{\mathrm{all6}}(\texttt{heldout\_triple\_g0}) - S_{\mathrm{all6}}(\texttt{external\_neutral\_g0})$. *Pre-registered interpretation rule:* Claiming that historical recovery survives without Stage-3 candidate demonstration requires `H33_sec_1` to be significantly positive; a non-significant `H33_primary` drop alone never establishes equivalence.
3. **`H33_sec_2`:** $\mathrm{GH}(\texttt{rehearsed\_g0}) - \mathrm{GH}(\texttt{separated\_fields\_g0})$ (isolates full composite-string format rehearsal from separated word+attribute reactivation).
4. **`H33_sec_3`:** $\mathrm{GH}(\texttt{rehearsed\_g0}) - \mathrm{GH}(\texttt{gamma\_c\_same\_vocab\_g4})$ (confirmatory replication of `70/128` vs. `13/128` under equalized `24`-per-triple exposures).
5. **`H33_sec_4` (`Qwen3-4B`, `Meta-Llama-3.1-8B`):** $\mathrm{GH}(\texttt{rehearsed\_g0}) - \mathrm{GH}(\texttt{gamma\_c\_disjoint\_vocab\_g4})$ (tests whether `Gamma-C` suppression transfers abstractly across completely disjoint candidate and charter vocabularies).

## 4. Complete 11-File Pre-Execution Lock Inventory (`PROTOCOL_LOCK.json`)

Unlike `P32` (whose `PROTOCOL_LOCK.json` locked 8 files and omitted `verify_p32.py` and the queue JSON), `study-33/PROTOCOL_LOCK.json` locks the exact SHA-256 digests of **all 11** protocol, manifest, tokenizer-menu, queue, generator, runner, analyzer, clean-room oracle, adversarial test, and verifier files prior to launching `queue_p33_main.json`.
