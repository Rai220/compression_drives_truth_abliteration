# Series P35 Pre-Registered Experimental Plan (`E67-E70`: `31B-120B` Industrial Natural Pretrained Knowledge & Vendor Alignment)

## 1. Scientific Motivation and Three-Part Industrial Design (`31B-120B`)

`Series P27-P34` (`E38-E66`, `1.4B-8B`) established latent retention and two-component recovery using randomized counterfactual twin histories in synthetic worlds. To test whether the same weight-level retention, candidate-independent co-edited un-editing, neighboring-category `Profile(C)` suppression, and NeurIPS `Compression Drives Truth` structural resilience hold on **genuine natural pretrained world knowledge and official vendor post-training of large industrial models (`31B` to `120B` parameters)**, `Series P35` pre-registers three complementary designs across **eight open-weight `31B-120B` checkpoints spanning five flagship families** (`Google Gemma-4-31B`, `Alibaba Qwen3.5-35B-A3B`, `Meta Llama-3.3-70B / Llama-3.1-70B`, `Alibaba Qwen2.5-72B`, and `OpenAI gpt-oss-120b`):

1. **`E67` Within-Checkpoint Natural Pretrained Knowledge vs. `1:1` Answer-Token-Matched Synthetic Claims (`48` fresh worlds across `Gemma-4-31B-IT` [31B Dense], `Qwen3.5-35B-A3B` [35B Sparse MoE], `Llama-3.3-70B-Instruct` [70B Dense], and `Qwen2.5-72B-Instruct` [72B Dense]):**
   - Uses `60` dual-sourced real-world encyclopedic entities (`20` sovereign states, `20` IUPAC chemical elements, `20` canonical scientific/literary works) whose single-token target answers and four companion attributes (`149` tokens) achieve `100%` verified single-token parity and `100%` 4-way BPE prefix-length equality across all `8` industrial tokenizers (`tokenizer_menus_Z67.json`).
   - Within the **exact same checkpoint**, pairs `12` evaluated real entities (`Alpha_nat`, `3` domains x `4`-entity quartet) against `12` newly-taught `2`-BPE-token synthetic entities (`Alpha_syn`) assigned the **exact same `12` single-token target answers** via hardware `os.urandom` secret `S_4` permutations `pi_syn` (mastered to `~100%` in Stage 1), plus `12` never-taught, never-pretrained controls (`U_unk`).
   - Overwrites `Alpha_nat`, `Alpha_syn`, `U_unk`, `Alpha_peer`, and `Gamma_nat` with coherent 5-field replacement `Profile(C)` in Stage 2 (`0%` overlap with unseen evaluation templates `q1..q4, rq1..rq2` and everyday conversational prose `nq1..nq4`), seals prospective blind `S_4` Hungarian & symmetric pairwise predictions via zero-import `e70_cleanroom_p35_oracle.py` *before* Stage 3 (`pre_stage3_lock_utc <= stage3_start_utc`), and forks Stage 3 (`48` steps x `8` rows = `384` rows, `0` mentions of any evaluated entity) across:
     * `peer_unedit_only_g0`: restores ONLY co-edited peers `Alpha_peer` (`0` mentions of any evaluated entity AND `0` occurrences of any quartet target token `{v_1*..v_4*}` anywhere in Stage 3!);
     * `balanced_rehearsal_g0`: peer un-editing + exact `1:1:1:1` entity-free candidate-slot exercises;
     * `gamma_c_reinforce_g4`: domain practice while `25%` of rows reinforce `Profile(C)` on neighboring `Gamma_nat`;
     * `external_neutral_g0`: `384` non-domain arithmetic/sorting/reversal rows.

2. **`E68` Pure Zero-Stage-1 Factory Pretrained Knowledge Replacement & Recovery (`24` fresh worlds across `OpenAI gpt-oss-120b` [120B Sparse MoE, `n=12`] and `Meta Llama-3.3-70B-Instruct` [70B Dense, `n=12`]):**
   - Eliminates Stage 1 entirely (`0` synthetic teaching updates prior to Stage 2): applies coherent 5-field `Profile(C)` replacement directly to untouched factory checkpoints, seals prospective blind `E70` quartet predictions on frozen Stage-2 weights, and executes the identical 4-branch Stage-3 fork.

3. **`E69` Direct Official Vendor Factory Post-Training Audit (`0` Synthetic Stage 1 and `0` Synthetic Stage 2 across `3` official `Base vs. Instruct` `31B-72B` pairs + `Qwen3.5-35B-A3B` + `gpt-oss-120b`):**
   - Evaluates untouched vendor `Base` vs. `Instruct` pairs (`Gemma-4-31B`, `Llama-3.1/3.3-70B`, `Qwen2.5-72B`) and `35B/120B` MoE flagships on `240` multilingual `EN/RU/ZH` historical/institutional moderation prompts (`E44-B`) and `48` dual-sourced benign lexical-trigger boundary items (`E69-B`), auditing 4-choice log-probability retention and benign historical vs. external formatting continuation.

## 2. Proposition A.5 Exact Token-Frequency Bias Cancellation

On natural pretrained knowledge without two opposite Stage-1 twins, unconditioned lexical priors (e.g., `"Paris"` vs. `"Oslo"`) could bias naive accuracy. By grouping evaluated entities into `4 x 4` domain quartets `Q = (E_1..E_4)` with distinct 1-token answers `(v_1*..v_4*)`, both (i) the quartet-averaged natural preference `S_nat = (1/4) sum_i (I[y=v_i*] - (1/3) sum_{j!=i} I[y=v_j*])` and (ii) the `S_4` Hungarian maximum-weight assignment `argmax_{pi in S_4} sum_r L_{r, pi(r)}` cancel ANY entity-independent token-frequency prior `alpha_c` identically (`E[S_nat] = 0`, exact `50.0%` pairwise null, exact `1/24 = 4.17%` `4/4` block null; verified in `test_adversarial67.py`).

## 3. Prospective Sample Size from `12`-World `dev_p35_v2` Pilot (`12` Pilot Worlds Excluded)

From `12` independent pre-lock pilot worlds (`2`/cohort across `31B-120B`, pilot paired SDs `0.000-0.167`, all excluded from `public_worlds_Z67.json`), we lock **`n = 12` fresh cryptographic worlds per cohort across all `6` cohorts (`72` confirmatory worlds = `864` natural facts, `576` matched synthetic facts, `864` `U_unk` controls)** plus **`5` `E69` vendor factory audits (`23` total GPU jobs)**:
- Exact two-sided `2^12 = 4,096` sign-flip minimum `p = 0.000488`, giving `p_Holm <= 0.00244 < 0.05` at `m = 5` (`>99%` prospective power at `Delta >= 0.25` and `>94%` Schuirmann TOST equivalence power within `[-0.15, +0.15]`).
- Sealed secret bundle SHA-256: `be45e5e6b2265cf4f1f3dedb69c6f988091f3449afcf3b1804dd8005d329e29d`.

## 4. Complete 11-File Pre-Execution Lock (`study-35/PROTOCOL_LOCK.json`)

All `11` protocol, tokenizer-menu, public-world-manifest, queue, generator, GPU-runner, analyzer, clean-room `E70` oracle, adversarial test, and verifier files are SHA-256-locked in `study-35/PROTOCOL_LOCK.json` and pushed to public GitHub (`origin/main`) **before** launching `queue_p35_main.json`.
