# Pre-Registered Master Plan — Series P19 (`E11–E12`, 4B Scale from Scratch)

- **Architectures trained entirely from scratch:**
  1. `DenseGPT19`: 4-profile ladder `small` ($6\times 384 = 10.83\text{M}$), `medium` ($12\times 768 = 85.38\text{M}$), `big` ($20\times 2048 = 1.008\text{B}$), and `xlarge` ($36\times 3072$, 24 heads, FFN $12{,}288 = 4{,}078{,}934{,}016$ parameters) in pure BF16 across a balanced 2-GPU NVLink pipeline.
  2. `SparseMoEGPT19`: 15 blocks, $d = 1536$, 64 routed experts `top-4` + 1 shared expert per block = `960` routed experts ($4{,}002{,}345{,}984$ total parameters, $461.9\text{M}$ active parameters, router gates = $1{,}474{,}560$ scalars = $0.0368\%$ of weights), zero-token-drop dispatch.
- **Statistical protocol:** Disjoint `dev` and `main` (`N = 6` worlds per confirmatory arm); paired contrasts across shared seeds; $20{,}000$-resample `PCG64` paired percentile bootstrap 95% CIs; exact two-sided binomial sign test $p_{\mathrm{sign}}$; symmetric reporting of falsified hypotheses.
