# Reproducing Series P20 (`study-20/`)

1. **Zero-dependency statistical & protocol-lock audit (no GPU required):**
   ```bash
   python3 -I -S verify_p20.py
   ```
2. **Inspect raw per-world JSON observations or regenerate summaries & English figures:**
   ```bash
   tar --zstd -xf p20-observations.tar.zst
   python3 analyze20.py
   python3 figures20.py
   ```
3. **Full scratch GPU training & blind forensic audits (`E13–E15`):**
   Requires 2 NVLink-connected `80 GB` H100 GPUs per worker (`allow_tf32=False`) and PyTorch $\ge 2.4$. Execute `bash rerun.sh`.
