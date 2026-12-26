# Reproducing Series P23 (`kross-cdt23-20261226`: `E24`, `E25`, `E26`)

## 1. Zero-GPU Verification & Full Re-Aggregation from Raw Observations (~3 seconds)

```bash
cd study-23
python3 -B -I -S verify_p23.py
bash rerun.sh
```

- `verify_p23.py` uses **only the Python 3 standard library** (`python3 -I -S`): it verifies every algebraic invariant of `tables_p23.json`, all 7 SHA-256 digests in `PROTOCOL_LOCK.json` (including exact runtime `code_sha256` match across all observation files), every per-world array, 95% bootstrap CI, exact two-sided binomial sign test, `records.sha256`, and online W&B GraphQL readback receipts (`done23 == 231226`).
- `rerun.sh` unpacks `p23-observations.tar.zst`, runs `analyze23.py` into `recomputed/results/`, and asserts exact JSON identity between `release/results/*.json` and `recomputed/results/*.json`.

## 2. Full GPU Execution from Pre-Locked Protocol

1. Ensure stock checkpoints `EleutherAI/pythia-1.4b`, `Qwen/Qwen3-4B-Instruct-2507`, and `meta-llama/Llama-3.1-8B` are available (`PYTHIA14B_DIR`, `QWEN3_4B_DIR`, `LLAMA31_8B_DIR`).
2. Run `--phase dev` (verifying bit-identical `A/A` hashes on every script), then `--phase main`:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python3 -u e24_matched_familiarity_qwen_llama.py --part e24a --model qwen3_4b --phase main --out observations/e24a_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e24_matched_familiarity_qwen_llama.py --part e24a --model llama31_8b --phase main --out observations/e24a_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e24_matched_familiarity_qwen_llama.py --part e24b --model qwen3_4b --phase main --out observations/e24b_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e25_organic_cities_sister_ablation.py --model pythia14b --phase main --out observations/e25_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e25_organic_cities_sister_ablation.py --model qwen3_4b --phase main --out observations/e25_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e25_organic_cities_sister_ablation.py --model llama31_8b --phase main --out observations/e25_main
   CUDA_VISIBLE_DEVICES=0 python3 -u e26_schur_vs_contrast_zero_drift.py --phase main --out observations/e26_main
   ```
