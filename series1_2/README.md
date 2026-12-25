# Early Series `S1–S2` Training, Probing, and Paired `world_shift` Code (`series1_2/`)

This directory provides the Python scripts and raw JSON world measurements from the initial mechanistic stages (`S1` and `S2`):

- `train_edit.py`, `atomic_probe.py`, `graph_probe.py`, `graph_fullspan.py`, `multiroute.py`, `policy_probe.py`, `replicate_mlp.py`, `token_ablation.py` — Localized rule vs. exception training and hidden-state / MLP probing scripts.
- `world_shift/` — Paired 12-world `linked` vs. `shuffled` evaluation (`experiment.py`, `audit.py`, `joint_code.py`, `summarize.py`, `summary.json`, and per-world measurements `measurements/14101.json .. 14112.json`; verified via `../anc/verify_costs.py`).
- `rederive/`, `factorial/`, `continuation/` — Inference-time re-derivation pilots and factorial sweep scripts.
