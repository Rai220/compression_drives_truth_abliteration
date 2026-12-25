# Reproducing Series P21 (`study-21/`)

1. **Zero-dependency statistical, protocol-lock, and archive audit (no GPU required):**
   ```bash
   python3 -I -S verify_p21.py
   ```
2. **Re-aggregate raw observations into `recomputed/results` and verify exact parity against `release/results`:**
   ```bash
   tar --zstd -xf p21-observations.tar.zst
   python3 analyze21.py --out-dir recomputed/results
   python3 -I -S verify_p21.py
   ```
3. **Full GPU execution (`E16–E18`, single `80 GB` H100 GPU per worker with `allow_tf32=False`):**
   Execute `bash rerun.sh` or run `e16_blind_predictor_showdown.py`, `e17_slack_sign_inversion.py`, and `e18_cross_family_qwen_transfer.py` (`--phase dev` followed by `--phase main`).
