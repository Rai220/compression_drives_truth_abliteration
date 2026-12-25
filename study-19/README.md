# Series P19 (`study-19/`): 4.079B Dense and 4.002B 64-Expert MoE (`960` Experts) Trained from Scratch (`E11–E12`)

This package contains the pre-registered protocols, 2-GPU NVLink scratch training engines (`engine19.py`), experiment scripts (`e11_4b_scale_complexity.py`, `e12_4b_moe_pretrain_genesis.py`), raw per-world observation archive (`p19-observations.tar.zst`), aggregate JSONs (`release/results/*.json`), and zero-dependency stdlib verifier (`verify_p19.py`) for Series `P19` (Parts 5 and 6 of [`../paper/main.pdf`](../paper/main.pdf)).

## Quick Verification (`< 0.3s`, Python 3 stdlib only)

```bash
python3 -I -S verify_p19.py
```

## Key Results

- **`E11-A` (`DenseGPT19` `10.83M` to `4.079B`, 144 scratch runs in pure BF16):** Upward shift of the compression window on $M_{\mathrm{mid}}$ (`1,024`-fact archive) and symmetric falsification of `H11a` on $M_{\mathrm{high}}$ ($5.33\%$ retention of `8,192` archive facts at `4.079B` within 800 pure-BF16 steps, resolved in `study-20/E13-A`).
- **`E11-B` (36-layer `4.079B` Dense tomography, 6 worlds):** Early-middle subterranean survival (`L4..L14`, peaking at $+0.736$ in `L6`), late filter (`L18..L36`), and **$91.67\%$** elastic rebound at $K=12$ vs. $0.00\%$ at $K=1$ ($p = 0.03125$).
- **`E12` (`SparseMoEGPT19` `4.002B`, $15\times 1536$, `960` routed experts `top-4` + shared expert, $26.21\text{M}$ English tokens/world, 6 worlds):** Spontaneous MDL genesis of dissident coalitions in coherent `70:30` conflict over marginal-matched `70:30` noise ($+9.75$ pp impulse, $91.67\%$ vs. $0.00\%$ 1-clue package/2-hop courier switch), router-only awakening ($0.0368\%$ of weights: $84.03\%$ vs. $2.08\%$), and $4.5\times$ dormant dissident suppression via `Forced-Routing Alignment` ($27.29\% \to 6.04\%$, $p = 0.03125$).
