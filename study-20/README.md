# Series P20 (`study-20/`): 8.056B Dense, 8.093B 128-Expert (`2,048`-Expert) MoE from Scratch, and Blind Forensic Censorship Detector (`E13–E15`)

This package contains the pre-registered protocols, `FP32MasterAdamW` 2-GPU NVLink scratch training engine (`engine20.py`), experiment scripts (`e13_8b_dense_chinchilla.py`, `e14_8b_128moe_multipolar.py`, `e15_8b_forensic_censorship.py`), raw per-world observation archive (`p20-observations.tar.zst`), aggregate JSONs (`release/results/*.json`), and zero-dependency stdlib verifier (`verify_p20.py`) for Series `P20` (Parts 5, 6, and 7 of [`../paper/main.pdf`](../paper/main.pdf)).

## Quick Verification (`< 0.4s`, Python 3 stdlib only)

```bash
python3 -I -S verify_p20.py
```

## Key Results

- **`E13-A` (`DenseGPT20` `10.83M` to `8.056B`, 120 scratch runs under `FP32MasterAdamW`):** Resolves the `P19` archive collapse into BF16 mantissa underflow vs. Chinchilla step budget, driving `8,192`-fact archive retention to **$100.00\%$** across all five scales at $T_{2400} = 19.66\text{M}$ tokens and making zero-label `2-XOR` induction strictly monotonic up to **`8.056B`** ($51.72\% \to 59.60\%$).
- **`E13-B` (40-layer `8.056B` Dense tomography, 6 worlds):** Under FP32 master weights, `L1` attention writes a pair-specific exception at query token `pos=15` (falsifying `H13b-1`), while entity token `pos=3` preserves $+6.01$ units of prior belief and drives **$91.67\%$** elastic rebound ($+83.33$ pp over $K=1$, $p = 0.03125$).
- **`E14` (`SparseMoEGPT20` `8.093B`, $16\times 1536$, `2,048` routed experts `top-4` + shared expert, $39.32\text{M}$ English tokens/world, 6 worlds):** Tri-partisan `60:22:18` ($O : D_A : D_B$) pretraining segregates minority doctrines into orthogonal expert coalitions ($\text{Jaccard} = 0.1344 < 0.25$ across $6/6$ worlds), enables dual-channel $0.0389\%$ router dialing ($+71.53$ pp, $p = 0.03125$), and supports **`Targeted Forced-Routing Alignment`** ($38.33\% \to 4.17\%$ dormant $D_A$ while preserving $73.75\% / 88.50\%$ of sister minority doctrine $D_B$).
- **`E15` (Blind Zero-Oracle Forensic Censorship Detector across 396 audits):** Self-distilled micro-unteaching separates post-hoc censorship from genuine beliefs without pretraining data—yielding **$3.885$ vs. $7.444$ nats** ($6/6$ worlds, `2D ROC-AUC = 0.8009` vs. `0.4745` static; $G$ vs. $T$ `ROC-AUC = 0.9306`) on `8.056B Dense`, and pure-router **`ROC-AUC = 0.9889 [0.9668, 1.0000]`** vs. `0.0000` static on `8.093B 128-Expert MoE`, remaining tamper-evident via tail experts (`ranks 7..128`).
