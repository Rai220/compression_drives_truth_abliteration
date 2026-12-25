# Pre-Registered Master Plan — Series P20 (`E13–E15`, 8B Scale from Scratch & Forensic Censorship Detection)

- **Architectures trained entirely from scratch under `FP32MasterAdamW`:**
  1. `DenseGPT20`: 5-profile ladder up to `xxlarge` ($40$ layers, $d = 4096$, $32$ heads, FFN $16{,}384 = 8{,}055{,}889{,}920$ parameters) with exact IEEE-754 FP32 master parameter copies and global FP32 gradient norm clipping over BF16 tensor-core forward/backward passes.
  2. `SparseMoEGPT20`: 16 blocks, $d = 1536$, 128 routed experts `top-4` + 1 shared expert per block = `2,048` routed experts ($3.125\%$ active sparsity, $8{,}092{,}683{,}264$ total parameters, $489.9\text{M}$ active parameters, router gates = $3{,}145{,}728$ scalars = $0.0389\%$ of weights), zero-token-drop dispatch under `FP32MasterAdamW`.
- **Statistical standard:** Disjoint `dev` and `main` (`N = 6` worlds per confirmatory arm); paired contrasts on shared seeds; $20{,}000$-resample `PCG64` paired percentile bootstrap 95% CIs; exact two-sided binomial sign test $p_{\mathrm{sign}}$; symmetric reporting of all confirmed and falsified predictions.
