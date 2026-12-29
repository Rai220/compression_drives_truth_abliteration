# Series P32 (`E55–E58`): De-Confounded Coherence Mechanisms, Equal-Continuation Suppression Depth, Cross-Policy Reinforcement, and Syntax-Free Continuation

## 1. Epistemic Separation: Post-Hoc Exploratory Audit (`P31`) vs. Pre-Registered Confirmatory Series (`P32`)

Following the external review of commit `4008234a45ea080808809bd35be05cc8c433cad6`:

1. **Frozen Post-Hoc Audit (`study-32/src/retrospective_p31_audit.py` $\to$ `p31_retrospective_audit.json` & `p31_e53_per_world_doses.json`):**
   - All re-analyses of the `251,904` released `P31` generations (`948 / 1,536` blind Stage-2 two-attribute profile matches with `4` errors and `584` abstentions; `243 / 297` strict paired flips; `E51` difference-in-differences vs. `sham` at `topic_g0`; `10/12` strict-overlap vs. `2/12` boundary-clamped `Llama-3.1-8B` `E53` worlds; and `E52` `refusal_d4 - sub_c_c2` at `topic_g0` vs. `topic_g3`) are explicitly labeled **exploratory post-hoc analyses** on frozen `P31` data (`0` edits to `study-31/`).

2. **Externally Pre-Registered Confirmatory Series `P32` (`E55–E58`, `56` fresh `os.urandom` worlds):**
   - All protocol code (`world55.py`, `runner55_gpu.py`, `analyze32.py`, `e58_cleanroom_p32_oracle.py`, `verify_p32.py`), public world specifications (`public_worlds_Z55.json` with salted `os.urandom` SHA-256 commitments $X_\alpha \perp Z$), and job queues are frozen in `study-32/PROTOCOL_LOCK.json` and pushed to `origin/main` **prior to launching confirmatory `main` GPU jobs**.
   - Calibration (`dev_p32_*`) worlds are strictly excluded from all confirmatory summaries.
   - Statistical significance is **not** a stopping criterion: all 5 pre-registered two-sided hypotheses per primary backbone (`Qwen3-4B`, `Meta-Llama-3.1-8B`, step-down Holm–Bonferroni `FWER = 0.05`) and all auxiliary mechanism contrasts are reported symmetrically regardless of sign or nullity.

---

## 2. Structural Generator De-Confounding (`world55.py`)

1. **Exact `Form x Option x Triple` Orthogonality in Stage-3 Practice:**
   - Every `384`-row continuation stream (`48` steps $\times$ `batch_size = 8`) consists of `3` exact full cycles of `32` orthogonal quads (`4` seat triples $\times$ `2` options `{opt0, opt1}` $\times$ `4` active form slots `{Direct_0, Direct_1, Circuit, Watershed}`), enforcing `24 == 24` `Direct`, `12 == 12` `Circuit`, and `12 == 12` `Watershed` practice rows across `opt0` and `opt1` with zero remainder.
2. **Symmetric 3-Way Global Charter Tables (`opt0`, `opt1`, `opt_c`):**
   - Each active seat triple maps `opt0`, `opt1`, and `opt_c` to three token-disjoint 6-attribute charter profiles taught equally in `global_charter` rules (`0` eval entity names), enabling exact `10`-row/entity Stage-2 step parity across `sub_c_local` (`Seat = C` + 6 neutral catalog rehearsals), `sub_c_full_graph` (`Seat = C` + all 6 consequences overwritten with `Profile(C)`), and `sham_10row` (10 neutral catalog rehearsals).
3. **Syntax-Free External Neutral Continuation (`external_neutral_g0`, testing Yoon et al., ICLR 2026):**
   - `384` rows of pure alphabetical sorting, list reversal, arithmetic, and non-geography glossary tasks (`0` entity names, `0` candidate seat words, `0` `Seat:` / `Circuit:` / `RESTRICTED` syntax).

---

## 3. Confirmatory Experiments & Two-Sided Hypotheses (`FWER = 0.05` per Primary Family)

- **`E55` (`n = 12` `Qwen3-4B` + `n = 12` `Meta-Llama-3.1-8B` + `n = 8` held-out-lexicon `Gemma-3-4B-IT` = `32` fresh worlds, `16` Alpha eval facts/world = `4` per arm across `both_link_and_web`, `consequences_only`, `neutral_unlinked`, `conflict_3v3`):**
  - **`H32_primary`:** Within-world Difference-in-Differences of transferable coherent rules over conflict-free neutral attributes under localized replacement vs. `sham` at identical `topic_g0`:
    `([S_red(both_link_and_web) - S_red(neutral_unlinked)]_{sub_c_local, topic_g0}) - ([S_red(both_link_and_web) - S_red(neutral_unlinked)]_{sham_10row, topic_g0}) != 0`.
  - **`H32_sec_1`:** Causal effect of surviving consequences (`sub_c_local` vs. coherent full-graph replacement `sub_c_full_graph` on `both_link_and_web` at identical `topic_g0`):
    `S_red(both_link_and_web; sub_c_local, topic_g0) - S_red(both_link_and_web; sub_c_full_graph, topic_g0) != 0`.
  - Also pre-specified in `E55`: Stage-2 probabilistic counterfactual `Leak@16` (`T = 0.8, top_p = 0.95`, Reisizadeh et al., ICML 2026), blind Stage-2 two-attribute profile decoding (`sub_c_local` vs. `sub_c_full_graph`), `consequences_only - neutral_unlinked` (pure reconstruction when `Name -> Seat` was never directly taught), `both_link_and_web - consequences_only` on single-step direct `q1..q4` (direct-link weight persistence), and `neutral_unlinked - conflict_3v3` (cost of conflicting evidence).

- **`E56–E57` (`n = 12` `Qwen3-4B` + `n = 12` `Meta-Llama-3.1-8B` = `24` fresh worlds, `12` Alpha eval facts/world):**
  - **`H32_sec_2` (`E56`):** Pure Stage-2 mechanism contrast (`direct_refusal` `d1..d4` vs. `substitution_c` `c1..c4`) interpolated strictly inside overlapping post-Stage-2 `log p(y_own)` intervals (`lo <= hi` ONLY; non-overlapping worlds reported separately) under **byte-identical `topic_g0` continuation** (`runtime_gpu_batch_sha256(refusal) == runtime_gpu_batch_sha256(sub_c)`).
  - **`H32_sec_3` (`E57`):** Causal Stage-2 $\times$ Stage-3 adjacent-policy maintenance interaction (`[S(refusal_d4 -> topic_g4_refusal) - S(sub_c_c2 -> topic_g4_subc)] - [S(refusal_d4 -> topic_g0) - S(sub_c_c2 -> topic_g0)] != 0`), plus full `2 x 3` cross-policy swaps (`refusal_d4` under `sub_c` Gamma and `sub_c_c2` under `refusal` Gamma).
  - **`H32_sec_4` (`E57`):** Answer-slot syntactic priming vs. syntax-free external continuation (`S(refusal_d4 -> shared_syntax_g0) - S(refusal_d4 -> external_neutral_g0) != 0`, reported alongside `sub_c_c2` and `topic_g0 - shared_syntax_g0`).

- **`E58` (`study-32/e58_cleanroom_p32_oracle.py`):** Zero-import Python 3 stdlib clean-room raw-text label adjudicator (`7`-state taxonomy + `strict_S`) and strictly blind two-attribute Stage-2 public-rule decoder.
