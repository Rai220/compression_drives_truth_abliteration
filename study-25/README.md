# Series P25 (`study-25/`): Pre-Flight Combinatorial Proofs & Pre-Registration Package (`E30–E33`)

Contains the pre-flight-verified Schur $(\rho_A = 0.25)$ table generator, the exhaustive $N_{\mathrm{ent}} = 16, \rho_{\mathrm{bit}} = 0.50$ higher-order support impossibility proof, the ICC-adjusted orbit power calculator (`matched_tables25.py`), the standalone stdlib verifier (`verify_p25_plan.py`), and the complete prospective protocol specification (`PLAN.md`) prepared following Audit `07ec75f`.

```bash
python3 -I -S study-25/verify_p25_plan.py
python3 -B study-25/matched_tables25.py --self-test
```
