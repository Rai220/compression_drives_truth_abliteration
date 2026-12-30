# Series P32 Post-Audit Changelog (`v1.1-audit-83016ad`)

## 1. Preservation of Historical Pre-Registration and `83016ad` Release

Per strict pre-registration governance, **zero bytes** have been modified in:
- `study-32/PROTOCOL_LOCK.json` (`sha12=1fa2755076d4`, externally pre-registered at commit `f29386be44ea2eba734a2e2c44926e3af4224cdf`) or any of its 8 locked files (`PLAN.md`, `protocol.json`, `manifest/public_worlds_Z55.json`, `src/world55.py`, `src/runner55_gpu.py`, `src/analyze32.py`, `e58_cleanroom_p32_oracle.py`, `tests/test_adversarial55.py`);
- Historical `study-32/release/` JSON aggregates (`p32_summary.json`, `p32_e56_per_world_doses.json`, `p31_retrospective_audit.json`, `p31_e53_per_world_doses.json`) and historical `study-32/release/oracle_exports/`;
- Historical manuscript PDFs from commit `83016ad4c59a5c7d8dafc1ef7ef0d458288b0817`, archived verbatim at:
  * `paper/unified/archive_83016ad/main_83016ad.pdf` (`sha256=cde55a0707a28121ef6410e00ba6b70c469de9d564a1a46b10bd03cb7869a65c`)
  * `paper/unified/archive_83016ad/main_blind_83016ad.pdf` (`sha256=c976fc2c137e33dfdc357351f09f579d3f9548edeea872e337d5245935c4fa65`)

All audited and exploratory re-analyses are emitted in parallel under `study-32/release_audited/` by `study-32/reanalyze32_audit.py` and verified by `study-32/test_reanalyze32_audit.py` and `study-32/verify_p32.py`.

---

## 2. Minimal Counterexample, Root Cause, and Primary Provenance Fix (`Gemma-3-4B-IT` `public_profiles`)

- **Minimal counterexample (no GPU execution needed):** In line 1 of historical `study-32/release/oracle_exports/gemma3_4b_it_e55_manifest.jsonl` (`world="w55_g01", fact="alpha_eval_00"`), the ground-truth options are `(val_a, val_b, val_c) = ("jade", "pearl", "ruby")`, whereas `public_profiles` had keys `("amethyst", "emerald", "sapphire")`.
- **Root cause:** During GPU execution (`runner55_gpu.py:904`), `w55.build_public_world_spec55` filtered `HELDOUT_SINGLE_WORD_TRIPLES` (`8` triples) with the live `Gemma-3-4B-IT` tokenizer (`encode_fn(" " + s)`), yielding `6` single-token triples across the family before `pub_rng.shuffle(all_triples)`. In CPU `analyze32.py:126-138`, `build_public_profiles_lookup` approximated `encode_fn` using only the `4` triples appearing in that single world `wid`. Passing a 4-element list instead of a 6-element list into `pub_rng.shuffle` altered subsequent PRNG draws for `triple_charter_perms` in `7/8` `Gemma-3-4B-IT` worlds (`81/128` rows with mismatched key sets; `108/128` rows with changed full profile maps, including `27/32` in `both_link_and_web`). On `Qwen3-4B` (`0/192`) and `Meta-Llama-3.1-8B` (`0/192`), `SINGLE_WORD_CANDIDATE_TRIPLES` yielded `4` single-token triples (`harbor/summit/valley`, `silver/copper/bronze`, `velvet/linen/canvas`, `anchor/beacon/compass`), so the 4-triple per-world filter coincided with the full 4-triple family menu and produced `0/192` discrepancies.
- **Primary cryptographic provenance proof (`tokenizer_provenance_p32.json`):** Re-running the exact GPU tokenizers (`transformers 5.24.1`) against all `56/56` confirmatory `P32` worlds reproduces `100%` of primary `runtime_gpu_batch_sha256` digests (`learn`, `stage2` including `sub_c_full_graph`, and `stage3`), confirming the exact `public_profiles` maps trained on GPU without using model outputs or `A/B` orientations.
- **What changed and what did NOT change:**
  * **Unchanged (`0` differences):** All `148,224` raw responses and `recorded_label` values, all `S`, `strict_S`, and `joint_own` scores, all `10/10` pre-registered Holm-Bonferroni hypothesis tests, all `Qwen3-4B` and `Meta-Llama-3.1-8B` `E58` blind-decode counts, and all Fano bounds.
  * **Changed (`Gemma-3-4B-IT` `E58` blind Stage-2 two-attribute profile decoding on `both_link_and_web`):**
    - `sub_c_local`: historical `17/128` own (`2` opp, `2` `Profile(C)`, `90` abstain, `17` `match_other_old`) $\to$ audited **`118/128` own (`2` opp, `0` `Profile(C)`, `8` abstain, `0` `match_other_old`; `98.3%` precision across `120` old-seat decisions)**, bringing `Gemma-3-4B-IT` (`92.2%` own match) directly in line with `Qwen3-4B` (`174/192 = 90.6%`) and `Meta-Llama-3.1-8B` (`162/192 = 84.4%`).
    - `sub_c_full_graph`: historical `2/128` own (`2` opp, `22` `Profile(C)`, `84` abstain, `18` `match_other_old`) $\to$ audited **`0/128` own (`0` opp, `127` `Profile(C)`, `1` abstain, `0` `match_other_old`)**, matching `Qwen3-4B` (`0/192` own, `186/192` `Profile(C)`) and `Meta-Llama-3.1-8B` (`0/192` own, `189/192` `Profile(C)`).

---

## 3. Additional Methodological & Provenance Clarifications

1. **Exact Unrounded Holm-Bonferroni Table:** `p32_summary_audited.json` computes step-down Holm adjustments from exact rational $k / 4096$ sign-flip probabilities before display rounding (eliminating intermediate 6-decimal rounding drift; zero significance decisions change).
2. **`PROTOCOL_LOCK.json` Inventory Reconciliation:** `study-32/PROTOCOL_LOCK.json` locked 8 files (`PLAN.md`, `protocol.json`, `public_worlds_Z55.json`, `world55.py`, `runner55_gpu.py`, `analyze32.py`, `e58_cleanroom_p32_oracle.py`, `test_adversarial55.py`); `verify_p32.py` and queue specification files were outside those 8 checksums (`study-33/PROTOCOL_LOCK.json` explicitly locks `verify_p33.py`, `tokenizer_menus_Z59.json`, and `queue_p33_main.json`).
3. **Primary Auxiliary Exports & Epistemic Separation:** `release_audited/primary_aux_exports/` exports all saved primary `U`, `Gamma`, `Open` outputs, raw `learn/stage2` `logp_{a,b,c,refusal}` rows, `Leak@16` world/arm summaries (noting explicitly that individual 16-sample strings were aggregated in memory during `P32` rather than persisted to `.observations.jsonl`), and all `33` W&B job receipts (`5 dev + 28 main`), while `p32_exploratory_p1_audit.json` isolates all post-hoc `P1` exploratory analyses (`70/128` vs. `13/128` 6-form `G & H`, query-form reversal, `E56` bracket diagnostics, and `E57` direct `Gamma-C` vs. `Gamma-R` interaction).
