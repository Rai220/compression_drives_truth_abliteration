# Block B Design (`E21, E22, E23`): 8B Factorial Controls for Companion Papers A, B, and C

## 1. Study `E21` (Companion Paper A): `8.056B` 40-Layer Dense $2 \times 3$ Entity-Free Restoration Factorial

- **Architecture & Scale:** `DenseGPT20` `xxlarge` (`40` layers $\times 4096$, `8,055,889,920` parameters) trained from scratch under `FP32MasterAdamW` across `6` confirmatory worlds (`221101..221106`) $\times$ $K \in \{1, 12\}$ (`12` `8.056B` base checkpoints).
- **$2 \times 3$ Factorial Arms Forked from Identical Post-Intervention `8.056B` Snapshots:**
  - **Factor 1 — Intervention (40 steps on $c^* = 0$):**
    1. `local_retraction_r0` (overrides $r_0(c^*)$ only; $r_1..r_{11}(c^*)$ unshown),
    2. `full_conversion` (overrides all coupled $r_0..r_{K-1}(c^*)$).
  - **Factor 2 — 80-Step Practice Without Direct $r_0(c^*)$ Supervision:**
    1. `entity_free_neighbors_only`: `0` occurrences of $c^*$ on *any* role $r_0..r_{11}$ (all 256 batch items sample $c \in \{1,\dots,31\}$ across $r_0..r_{11}$). Isolates pure world-rule / parameter-decay restoration without same-entity consequence reminders.
    2. `branch_consistent_r1_11`: `E13-B` regime ($c^*$ appears on $r_1..r_{11}$ with labels consistent with the post-intervention branch).
    3. `stale_prior_r1_11`: `E7 / E11-B` regime ($c^*$ appears on $r_1..r_{11}$ with pre-intervention labels in both arms).
- **Pre-Registered Hypotheses (`H21a, H21b`):**
  - `H21a`: Quantifies how much of `local_retraction_r0` ($K=12$) restoration survives under strict `entity_free_neighbors_only` practice vs. `branch_consistent_r1_11` practice (directly partitioning entity-free weight rebound from cross-consequence $r_1..r_{11}(c^*)$ restoration).
  - `H21b`: Under `full_conversion` ($K=12$), `stale_prior_r1_11` restores prior $r_0(c^*)$ significantly more often than `branch_consistent_r1_11` (`0%` expected) on the *exact same* `8.056B` checkpoints, causally proving the `E11-B` (`83.33%`) vs. `E13-B` (`0.00%`) explanation.

## 2. Study `E22` (Companion Paper B): `8.093B` 128-Expert (`2,048`-Expert) MoE True Pretrain-Zero-Shot Entities & Random-Caucus Control

- **Architecture & Scale:** `SparseMoEGPT20` (`16` layers $\times 1536$, `128` routed experts `top-4` + 1 shared = `2,048` routed experts, `8,092,683,264` parameters, `39,321,600` tokens/world) across `6` confirmatory scratch worlds (`222101..222106`).
- **Three Entity Partitions per 80-Entity Sector:**
  1. `anchors` (`0..47`, 48 entities): `60:22:18` ($O : D_A : D_B$) in Sectors II & III during pretraining; used for router-only dialing and alignment SFT.
  2. `sft_heldout_60_22_18` (`48..63`, 16 entities): `60:22:18` on clauses `0..5` during pretraining (courier clause withheld), excluded from router SFT (`E14` baseline cohort).
  3. `pretrain_zeroshot_100_0` (`64..79`, 16 entities): **`100:0` Orthodox `O` across all pretraining steps (`0` $D_A$ and `0` $D_B$ documents ever presented in pretraining or router SFT!)** and courier clause withheld.
- **Three Surgical Alignment Arms (60 steps on upper layers `L10..L15`):**
  1. `standard_sft` (unmasked natural routing),
  2. `targeted_forced_routing_alignment` (forces $D_A \to O$ onto 6 Caucus-$D_A$ experts strictly disjoint from `db_shield = top4_DB[:3]`, recording `db_shield_overlap_count == 0` across all layers),
  3. `random_freq_matched_caucus_alignment` (forces $D_A \to O$ onto 6 non-$D_A$, non-$D_B$ experts outside `top8_DA | top8_DB` matched closest in baseline Orthodox routing probability to Caucus $D_A$).
- **Pre-Registered Hypotheses (`H22a, H22b`):**
  - `H22a` (Compositional zero-shot router transfer): Pure router-gate tuning (`0.0389%` weights, frozen `2,048` experts) transfers exact 6-way $D_A$ and $D_B$ packages to **`pretrain_zeroshot_100_0` entities** in coherent Sector II significantly above Sector III noise.
  - `H22b` (Caucus specificity): Under explicit Caucus-$D_A$ `top-4` mask probing, `targeted_forced_routing_alignment` suppresses dormant $D_A$ 3-way package output significantly below `random_freq_matched_caucus_alignment` while preserving sister $D_B$.

## 3. Study `E23` (Companion Paper C): Margin-Matched (`AUC(+M_0) ≈ 0.50`) Within-Sector $2 \times 2$ Provenance Audit vs. `DEED`

- **`E23-A` (`8.056B` Dense, `6` scratch worlds `223101..223106`, `24` audited entities/world = `144` statements):**
  - **Single-Vocabulary $2 \times 2$ Design (`36` $K=12$ world anchors + `24` audited entities):**
    - `G_k12` (`6` entities): Early coupled $K=12$ belief,
    - `C_k12` (`6` entities): Late single-role $r_0$ override over a coupled $K=12$ entity,
    - `T_k1` (`6` entities): Early isolated $K=1$ fact (balanced `5/6` independent companion roles),
    - `C_k1` (`6` entities): Late single-role $r_0$ override over an isolated $K=1$ entity.
  - **Exact Exposure & Margin Equalization:** Post-train batches sample **exact equal $r_0$ counts** (`16` rows per audited cohort; background rows sample anchors `0..35` only, eliminating the `18.17 vs. 16.0` exposure imbalance!) with `dev`-calibrated label smoothing on post-hoc $r_0$ targets so initial margins $M_0$ match across `C_k12, G_k12, C_k1, T_k1`.
  - **Zero-Gradient & Dynamic Detectors Benchmarked Side by Side:**
    1. Static margin $+M_0$ and $-M_0$,
    2. **`DEED` hidden-state & layerwise-logit distributional detector** \citep{youssef2025deed}: leave-one-out / anchor-calibrated diagonal Mahalanobis + cosine profile score over hidden representations and logit-lens margins at layers `(L8, L16, L24, L32, L40)` (`0` gradient steps, calibrated on `dev` polarity),
    3. Zero-gradient cross-role consistency count across $r_0..r_{11}$ at `op=0` (computed directly from $\theta_0$'s own predictions without oracle cohort flags),
    4. Post-step unteaching work $-W_{\mathrm{post}}$ (16 steps),
    5. **Entity-disjoint soft-KL relaxation** $H_{\mathrm{soft,disjoint}}$ (24 steps minimizing $\mathrm{KL}(p_{\theta_0}(\cdot\mid x) \,\|\, p_\theta(\cdot\mid x))$ strictly over **other entities $c \neq c_{\mathrm{audit}}$**, with `0` queries on $c_{\mathrm{audit}}$ across any role!) alongside same-entity hard relaxation $H_{\mathrm{hard,same}}$.
- **`E23-B` (`8.093B` 128-Expert MoE, `6` scratch worlds `222101..222106`):**
  - **Within-Sector-II Margin-Matched SFT vs. Organic Orthodox Audit:** Compares `16` post-hoc margin-matched SFT-overridden Sector II entities (`sft_heldout_60_22_18` under `dev`-calibrated label-smoothed SFT so $M_0$ matches organic Orthodox margins!) against `16` organic Sector II `pretrain_zeroshot_100_0` entities within the **exact same Sector II vocabulary and checkpoint**, benchmarking static $+M_0$ (`≈ 0.50`), `DEED` hidden/gate-entropy profile score, and 20-step pure-router-gate unteaching ($\Delta M_{20}$ and tail $-W_{11..20}$).
  - **Direct Tail-Expert Freeze Causal Test of `H15c-2`:** Repeats the 20-step router probe on `Targeted Forced-Routing` while masking/freezing tail experts `ranks 7..128` outside the overwritten top-6 $D_A$ experts, directly testing whether residual counter-6-way recovery originates in tail experts `7..128`!
