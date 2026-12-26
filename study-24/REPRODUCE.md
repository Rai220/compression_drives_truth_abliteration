# Reproducing Series P24 (`kross-cdt24-20261226`: `E27`, `E28`, `E29`)

## 1. Zero-GPU Verification & Full Re-Aggregation from Raw Observations (~15 seconds)

```bash
cd study-24
python3 -B -I -S verify_p24.py
bash rerun.sh
```

- `verify_p24.py` uses **only the Python 3 standard library** (`python3 -I -S`): it verifies every algebraic and higher-order Hamming-support invariant of `tables_p24.json` (`50` exhaustive non-isomorphic orbits at $\rho_{\mathrm{bit}}=0.00$, `20` exhaustive orbits at $\rho_{\mathrm{bit}}=0.25$, and `40` strictly distinct Schur orbits in `E28-A`), all 8 SHA-256 digests in `PROTOCOL_LOCK.json` (committed and pushed to public GitHub at `ccdcdd6642c71c49bd3bf7ed8bb08f096e36adde` prior to any `main` run, plus exact runtime `code_sha256` and `protocol_lock_sha256` across extracted `main` observation files), exact step-down Holm-Bonferroni multiplicity adjustment across `H_sec_1..4`, every per-orbit / per-city array, 95% bootstrap CI, exact two-sided binomial sign test, `records.sha256`, and online W&B GraphQL readback receipts (`done24 == 241226`).
- `rerun.sh` unpacks `p24-observations.tar.zst`, runs the pre-locked `analyze24.py` into `recomputed/results/`, and asserts exact JSON identity between `release/results/*.json` and `recomputed/results/*.json`.

## 2. Full GPU Execution from Pre-Locked Protocol

1. Ensure stock checkpoints `EleutherAI/pythia-1.4b`, `Qwen/Qwen3-4B-Instruct-2507`, and `meta-llama/Llama-3.1-8B` are available (`PYTHIA14B_DIR`, `QWEN3_4B_DIR`, `LLAMA31_8B_DIR`).
2. Run `--phase dev` (verifying bit-identical `A/A` hashes on every script and model backbone), then `--phase main`:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python3 -u e27_support_matched_replication.py --model qwen3_4b --phase main --out observations/e27_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e27_support_matched_replication.py --model llama31_8b --phase main --out observations/e27_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e28_norm_vs_selection_and_partial_curve.py --phase main --out observations/e28_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e29_decoupled_organic_city_locality.py --model pythia14b --phase main --out observations/e29_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e29_decoupled_organic_city_locality.py --model qwen3_4b --phase main --out observations/e29_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e29_decoupled_organic_city_locality.py --model llama31_8b --phase main --out observations/e29_main
   ```
