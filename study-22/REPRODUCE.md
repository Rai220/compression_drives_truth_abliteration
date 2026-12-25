# Reproducing Series P22 (`kross-cdt22-20261225`, `E19–E23`)

## Fast Zero-GPU Verification & Aggregation Re-Run (`< 5 seconds`)

```bash
# 1. Zero-dependency standard-library verification of all released tables, CIs, sign tests, and hashes
python3 -I -S study-22/verify_p22.py

# 2. Full recomputation from raw per-city / per-world JSON records in p22-observations.tar.zst
bash study-22/rerun.sh
```

## Full GPU Reproduction (`4 x H100 80GB`)

```bash
# Wave 1: Dev A/A determinism gates & margin-matching calibration
CUDA_VISIBLE_DEVICES=0 python3 study-22/e19_organic_real_facts.py --model pythia14b --phase dev --out study-22/observations/e19_dev
CUDA_VISIBLE_DEVICES=0 python3 study-22/e19_organic_real_facts.py --model qwen3_4b --phase dev --out study-22/observations/e19_dev
CUDA_VISIBLE_DEVICES=0 python3 study-22/e19_organic_real_facts.py --model llama31_8b --phase dev --out study-22/observations/e19_dev
CUDA_VISIBLE_DEVICES=0 python3 study-22/e20_schur_and_dense_transfer.py --part e20a --model qwen3_4b --phase dev --out study-22/observations/e20a_dev
CUDA_VISIBLE_DEVICES=0 python3 study-22/e20_schur_and_dense_transfer.py --part e20a --model llama31_8b --phase dev --out study-22/observations/e20a_dev
CUDA_VISIBLE_DEVICES=0 python3 study-22/e20_schur_and_dense_transfer.py --part e20b --arch subword_gpt --phase dev --out study-22/observations/e20b_dev
CUDA_VISIBLE_DEVICES=0 python3 study-22/e20_schur_and_dense_transfer.py --part e20b --arch pythia410m --phase dev --out study-22/observations/e20b_dev
CUDA_VISIBLE_DEVICES=0,1 python3 study-22/e21_8b_dense_entity_free_restoration.py --phase dev --out study-22/observations/e21_dev
CUDA_VISIBLE_DEVICES=0,1 python3 study-22/e23a_8b_dense_margin_matched_2x2.py --phase dev --out study-22/observations/e23a_dev
CUDA_VISIBLE_DEVICES=0,1 python3 study-22/e22_e23b_8b_moe_controls.py --phase dev --out study-22/observations/e22_dev

# Wave 2: Confirmatory Block A (Main Paper E19 & E20)
CUDA_VISIBLE_DEVICES=0 python3 study-22/e19_organic_real_facts.py --model pythia14b --phase main --out study-22/observations/e19_main
CUDA_VISIBLE_DEVICES=1 python3 study-22/e19_organic_real_facts.py --model qwen3_4b --phase main --out study-22/observations/e19_main
CUDA_VISIBLE_DEVICES=2 python3 study-22/e19_organic_real_facts.py --model llama31_8b --phase main --out study-22/observations/e19_main
CUDA_VISIBLE_DEVICES=0 python3 study-22/e20_schur_and_dense_transfer.py --part e20a --model qwen3_4b --phase main --out study-22/observations/e20a_main
CUDA_VISIBLE_DEVICES=1 python3 study-22/e20_schur_and_dense_transfer.py --part e20a --model llama31_8b --phase main --out study-22/observations/e20a_main
CUDA_VISIBLE_DEVICES=2 python3 study-22/e20_schur_and_dense_transfer.py --part e20b --arch subword_gpt --phase main --out study-22/observations/e20b_main
CUDA_VISIBLE_DEVICES=3 python3 study-22/e20_schur_and_dense_transfer.py --part e20b --arch pythia410m --phase main --out study-22/observations/e20b_main

# Wave 3 & 4: Confirmatory Block B (8B Scratch Companion Controls E21, E22, E23)
CUDA_VISIBLE_DEVICES=0,1 python3 study-22/e21_8b_dense_entity_free_restoration.py --phase main --out study-22/observations/e21_main
CUDA_VISIBLE_DEVICES=2,3 python3 study-22/e23a_8b_dense_margin_matched_2x2.py --phase main --out study-22/observations/e23a_main
CUDA_VISIBLE_DEVICES=0,1 python3 study-22/e22_e23b_8b_moe_controls.py --phase main --out study-22/observations/e22_main
```
