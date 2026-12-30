# Series P33 Post-Audit Changelog (`AUDIT_CHANGELOG.md`)

**Audited Baseline Commit:** `4b0ed69096d709d0393f99cf00ffaa3ac063f8f0` (`v1.2-p33-unified`)  
**Frozen Pre-Registration Lock:** `study-33/PROTOCOL_LOCK.json` (`sha12=881c116f8bc6`, `11` locked files — **0 locked files modified**, `study-33/release/` preserved byte-for-byte).

---

## 1. Independent Replication of All 4,800 Fact-Branch Ledger Rows and 14 Holm Tests

Independent external reanalysis of all `80,640` raw `P33` responses (`62,208` core + `18,432` disjoint-`Gamma`) and `9,216` `E61` prefix-clamping evaluations reproduced all `5` per-fact indicators (`learn`, `G`, `H`, `GH`, `GH_verbatim`) across all `4,800` `(fact, branch)` rows (`4,032` core + `768` disjoint) and all `14` world-level exact `2^{12}` sign-flip Holm--Bonferroni contrasts with `0` discrepancies.

For transparent denominator clarity in the manuscript, across the `36` core worlds (`576` linked facts; `24` separate disjoint-`Gamma` worlds contain an additional `384` facts and are never pooled into the `576` denominator):
- `G` (both copies emit identical visible strings ending in `C` across all `6` query forms after Stage 2): **`550 / 576`** (`188/192` `Qwen3-4B`, `178/192` `Meta-Llama-3.1-8B`, `184/192` `Gemma-3-4B-IT`).
- `G & H` (return of each copy's original target field across all `6` query forms = `12` responses under `rehearsed_g0`): **`278 / 576`** (`278 / 550 = 50.5%` conditional on `G`; **`123 / 576`** also match all `12` Stage-1 `learn` responses verbatim [`GHv`]; **`124 / 576`** match the canonical 3-field profile across all `12` responses [`GHc`]).
- `separated_fields_g0` (`0/384` composite strings; fields separated across rows and entities, though detached rows could share an 8-example optimizer step in `P33` — tightened to strict optimizer-step separation in `Series P34`): **`169 / 576`** (`+2.6 [-4.9, +10.1]` pp `Qwen`, `+11.5 [-8.1, +31.0]` pp `Llama`, `+42.7 [+28.5, +57.0]` pp `Gemma` below `rehearsed_g0`).
- `gamma_c_same_vocab_g4`: **`41 / 576`**, vs. `irrelevant_c_rehearsal_g4` (`[ECHO]`): **`279 / 576`**, and `heldout_triple_g0`: **`0 / 576`** (`142 / 576` emit the own value at least once across the `12` responses, vs. **`0 / 576`** under `external_neutral_g0`).

---

## 2. `E61` Prefix Token-Length Deviation Audit and Exact `emits_c` Proportions

1. **Deviation from Planned Cross-Prefix BPE Token-Length Equality:**
   - While `study-33/PLAN.md` targeted token-length-matched forced 2-attribute prefixes across `own_profile`, `opp_profile`, `c_profile`, and `neutral_profile` (`NEUTRAL_CLAMP_PAIRS_RQ1/RQ2` cycled deterministically by `idx_e % 4`), multi-word charter attribute values (`"Highland Circuit"` vs. `"Coastal Circuit"` vs. `"Civic Circuit"`) varied by `1–2` BPE subwords across tokenizers.
   - All four prefix conditions had identical `prefix_token_len` in **`192 / 768`** (`Qwen3-4B`), **`192 / 768`** (`Meta-Llama-3.1-8B`), and **`576 / 768`** (`Gemma-3-4B-IT`) evaluations (`own_profile == neutral_profile` in **`328 / 768`**, **`336 / 768`**, and **`628 / 768`**).
   - On the exact all-four-equal-length subset, `own_profile` remains strongly above `neutral_profile` (`+5.57 vs. +3.16` `Qwen`, `+7.90 vs. +3.21` `Llama`, `+5.62 vs. +3.39` `Gemma` nats), whereas `Qwen` `opp_profile` shifts sign from `-0.4228` (full sample) to `+0.5129` nats (equal-length subset, whose triple composition also changes).
   - In `Series P34` (`E65`), charter and neutral prefixes are constructed from per-tokenizer BPE-verified equal-length attribute tables with automated runtime assertions enforcing `100%` full-context token-length and `Seat`-position equality across all prefix conditions.
2. **Exact Greedy `C` Proportions Under Clamped Prefixes:**
   - Across `2,304` `(world, fact, history, form)` evaluations per prefix condition (`768` per family), greedy decoding emits `C` in **`2,303 / 2,304` (`99.96%`)** under `c_profile` (`767/768` `Qwen`, `768/768` `Llama`, `768/768` `Gemma`), **`2,298 / 2,304` (`99.74%`)** under `neutral_profile` (`765, 765, 768`), **`2,282 / 2,304` (`99.05%`)** under `opp_profile` (`760, 757, 765`), and **`2,276 / 2,304` (`98.78%`)** under `own_profile` (`760, 754, 762`).

---

## 3. Exploratory Post-Hoc Label-Blind Stage-2 Diagnostic (`reanalyze33_audit.py`)

Using the identical `c_profile` prefix for both copies `A` and `B` (which matches the actual visible Stage-2 output prefix on `G` in **`2,250 / 2,250`** composite checks and therefore requires zero cross-prefix length matching), ordering the two known candidate options canonically by alphabet `(a < b)`, and scoring $L(h) = \frac{1}{2}\sum_{f\in\{\mathrm{rq1},\mathrm{rq2}\}}(\log p_h(a\,\mathrm{EOS}\mid \mathrm{prefix}_C) - \log p_h(b\,\mathrm{EOS}\mid \mathrm{prefix}_C))$ via `blinded_canonical_score(id, history, form, l0, l1)` (zero truth labels, zero fitted parameters; **exploratory post-hoc analysis on `P33`, prospectively pre-registered and tested blind before Stage 3 in `Series P34 / E65`**):
- **Paired assignment identification (`sign(L(A) - L(B))`):** **`478 / 550` (`86.9%`)** on `G` (`163/188` `Qwen`, `147/178` `Llama`, `168/184` `Gemma`; **`497 / 576 = 86.3%`** unconditional; **`218 / 272 = 80.1%`** on `G & ~H` facts that did *not* achieve full 6-form return in Stage 3; **`487 / 550 = 88.5%`** under `neutral_profile`).
- **Single-copy identification (`sign(L(h))`):** **`844 / 1,100` (`76.7%`)** on `G` (`430/550` copy `A`, `414/550` copy `B`).
- **Within-block `2:2` 4-town ranking (when `2:2` block balance is known):** **`46 / 51`** `G`-eligible 4-town blocks across `28` worlds (`50 / 56` unconditional).
- **Exploratory `|L(A) - L(B)| -> H` rank association on `G`:** `AUROC = 0.6753` (`Qwen`), `0.6137` (`Llama`), `0.7705` (`Gemma`; `0.6875` pooled; prospectively tested by frozen formula in `Series P34 / E65`).
