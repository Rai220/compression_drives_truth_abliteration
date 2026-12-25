# Reproducing Series P18 (`study-18/`)

1. **Zero-dependency statistical & protocol-lock audit (no GPU required):**
   ```bash
   python3 -I -S verify_p18.py
   ```
2. **Regenerate aggregate JSONs and English vector PDF figures:**
   ```bash
   python3 analyze18.py
   python3 figures18.py
   ```
3. **Full GPU execution (`E1–E10`):**
   Requires CUDA GPUs (BF16 support; `80 GB` VRAM for `Qwen/Qwen4-35B-A3B` physical BF16 weight interventions in `E5, E6, E9, E10`), PyTorch $\ge 2.4$, and `transformers`. Execute `bash rerun.sh` or invoke individual study scripts (`e1_mdl_study.py` .. `e10_moe_expert_beliefs.py`).
