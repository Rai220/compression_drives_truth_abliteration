# Ancillary Empirical Records and Standalone Verifiers (`anc/`)

This directory contains the empirical summary records and zero-dependency Python 3 standard-library verifiers for Series `S2` through `S8`:

- `world-costs.csv`, `series2-summary.json`, `verify_costs.py` — Series `S2` (`world_shift`, 12 paired worlds, $D_w = +6.67$).
- `mechanisms-worlds.csv`, `series3-summary.json`, `verify_mechanisms.py` — Series `S3` (`world_shift_mechanisms`, Fisher localization, effective rank, counterfactual retraining KL).
- `series4-results.json`, `verify_series4.py` — Series `S4` (`S4-1..S4-5`: shared two-token subwords, inference-time CoT vs. weight consolidation, BF16 MoE 2D projection, symmetric crossover, 26 `Qwen4-35B-A3B` BF16 snapshots).
- `series5-results.json`, `verify_series5.py` — Series `S5` (`S5-1..S5-4`: `Pythia-410M` free generation, domain-selective triple 2D orthogonalization, 2-turn agentic execution, 5 pretraining checkpoints & BPE subword collisions).
- `series6-results.json`, `verify_series6.py` — Series `S6` (`S6-1..S6-2`: direct bridge across 48 published reproduction checkpoints of `arXiv:2603.11749v4`).
- `series7-results.json`, `verify_series7.py` — Series `S7` (`S7-1..S7-2`: `Pythia-410M` relearning $d_{50}$ and pre-RoPE `QK-score`).
- `s8_parts/` (`manifest.json` + 24 SHA-256 verified `< 700 KB` JSON shards), `series8-bootstrap.txt`, `verify_series8.py` — Series `S8` (`S8-1..S8-12`: equal-cardinality block edits on identical weights, tangent Jacobian cost $C(z)$, full-support union scoring, and probability-mass conservation; sharded below 1 MB per file for reliable HTTP/API transport).

Run all verifiers from the repository root via `python3 -I -S verify_all.py`.
