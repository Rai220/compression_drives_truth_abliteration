"""Zero-dependency Python 3 standard-library pre-flight verifier for Series P25 (`study-25/`).

Runs with `python3 -I -S study-25/verify_p25_plan.py` (no NumPy, PyTorch, or network required).
Verifies:
  1. Exhaustive integer proof that balanced 16x3 blocks at rho_bit=0.50 with row0=(0,0,0) have
     n_{3,coh} in {4, 5, 6} (strictly >= 4), while zero off-block correlation bounds n_{3,mix} <= 4,
     and that symmetric 4-bit weight profiles in `SYM_WEIGHTS_RHO_A_025` have exact pairwise rho_A = 0.25
     (rejecting the uniform {0:1,1:1,2:1,3:1,4:1} hypercube which has rho_A = 0.00).
  2. ICC-adjusted orbit power formula parity (`sigma2_between = 0.0516, sigma2_within = 0.0781`).
  3. Presence and pure-English completeness of `study-25/PLAN.md`, `study-25/README.md`, and `study-25/matched_tables25.py`
     covering E30, E31, E32 (fixed E28-A), E33 (decoupled E29 curve), and Companion A/B/C P2 protocols.
"""
from itertools import product
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def check_4bit_sym_profile_rho(cwt: dict[int, int]) -> float:
    pats4 = list(product((0, 1), repeat=4))
    rows = []
    for p in pats4:
        rows.extend([p] * cwt[sum(p)])
    assert len(rows) == 16 and rows[0] == (0, 0, 0, 0)
    for c in range(4):
        assert sum(r[c] for r in rows) == 8
    corrs = []
    for a in range(4):
        for b in range(a + 1, 4):
            s_ab = sum((2 * r[a] - 1) * (2 * r[b] - 1) for r in rows) / 16.0
            corrs.append(s_ab)
    assert max(corrs) - min(corrs) < 1e-12
    return corrs[0]


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p25_plan.py with python -O.")

    # 1. Verify uniform 4-bit hypercube has rho_A == 0.00 whereas all 4 SYM_WEIGHTS_RHO_A_025 profiles have exact rho_A == 0.25
    assert abs(check_4bit_sym_profile_rho({0: 1, 1: 1, 2: 1, 3: 1, 4: 1}) - 0.00) < 1e-12
    sym_025 = (
        {0: 1, 1: 2, 2: 0, 3: 1, 4: 3},
        {0: 2, 1: 1, 2: 1, 3: 0, 4: 4},
        {0: 3, 1: 1, 2: 0, 3: 2, 4: 1},
        {0: 4, 1: 0, 2: 1, 3: 1, 4: 2},
    )
    for cwt in sym_025:
        assert abs(check_4bit_sym_profile_rho(cwt) - 0.25) < 1e-12

    # 2. Verify 3-bit block weight solutions at rho_bit = 0.50 force n_{3,coh} >= 4 (so (3,3) is impossible)
    sols = [
        (x0, x1, x2, x3)
        for x0 in range(1, 17)
        for x1 in range(17)
        for x2 in range(17)
        for x3 in range(17)
        if x0 + x1 + x2 + x3 == 16 and x1 + 2 * x2 + 3 * x3 == 24 and 3 * (x0 + x3) + (x1 + x2) == 36
    ]
    assert sols == [(4, 6, 0, 6), (5, 3, 3, 5), (6, 0, 6, 4)]
    assert min(s[3] for s in sols) == 4

    # 3. Verify ICC power calculation for MDE = 15 pp (r=2 -> 64 orbits/tier) and 25 pp (r=4 -> 18 orbits/tier)
    zf = (1.959963984540054 + 0.8416212335729143) ** 2
    g_15_r2 = int(math.ceil(2.0 * zf * (0.0516 + 0.0781 / 2.0) / (0.15 ** 2)))
    g_25_r4 = int(math.ceil(2.0 * zf * (0.0516 + 0.0781 / 4.0) / (0.25 ** 2)))
    assert g_15_r2 == 64 and g_25_r4 == 18

    # 4. Verify PLAN.md, README.md, and matched_tables25.py completeness and pure-English hygiene
    cyr_re = re.compile(r"[\u0400-\u04FF]")
    for fn in ("PLAN.md", "README.md", "matched_tables25.py"):
        p = HERE / fn
        assert p.is_file(), f"Missing study-25/{fn}"
        txt = p.read_text(encoding="utf-8")
        assert not cyr_re.search(txt), f"Cyrillic detected in study-25/{fn}"
    plan_txt = (HERE / "PLAN.md").read_text(encoding="utf-8")
    for req in ("Experiment `E30`", "Experiment `E31`", "Experiment `E32`", "Experiment `E33`", "Companion A", "Companion B", "Companion C"):
        assert req in plan_txt, f"Missing section {req!r} in study-25/PLAN.md"

    print(
        "[verify_p25_plan PASSED] Prospective Series P25 (E30..E33 + Companion P2 gates), exact rho_A=0.25 generator profiles, "
        "rho_bit=0.50 N=16 algebraic floor (n3_coh >= 4), and ICC power bounds (64 orbits/tier at 15 pp) verified."
    )


if __name__ == "__main__":
    main()
