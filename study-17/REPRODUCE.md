# Reproducing and Auditing Series P17 (`study-17/`)

- Empirical JSON results are stored in `results/` (`induction.json`, `lie.json`, `origin.json`, `timing.json`, `aligned.json`, `scale.json`, `silent.json`, `switch.json`, `tempo.json`, `runs.json`).
- Run the zero-dependency Python 3 stdlib verifier:

```bash
python3 -I -S verify_p17.py
```

- When raw `.npz` activation arrays are unpacked locally, `audit17.py` additionally cross-checks per-prompt microcounts. Full GPU re-execution sequence is documented in `rerun.sh`.
