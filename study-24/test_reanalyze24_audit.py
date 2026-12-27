"""Standalone stdlib + NumPy unit test suite for Audit 07ec75f corrections (`study-24/reanalyze24_audit.py`).

Run via:
  python3 -B study-24/test_reanalyze24_audit.py
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import reanalyze24_audit as ra


class TestAudit07ec75fFixes(unittest.TestCase):
    def test_relative_cost_scale_invariance_and_swap_antisymmetry(self) -> None:
        pairs = [
            (1.0, 1.25),
            (3.4e-14, 2.8e-14),
            (5.0, 5.0 + 1e-11),
            (2.0, 2.0),
        ]
        scales = [1e-30, 1e-15, 1e-13, 1.0, 1e8, 1e20]
        for p, q in pairs:
            base = ra.relative_cost_sign(p, q, rtol=1e-8)
            swapped = ra.relative_cost_sign(q, p, rtol=1e-8)
            self.assertEqual(swapped, -base)
            for sc in scales:
                self.assertEqual(ra.relative_cost_sign(p * sc, q * sc, rtol=1e-8), base)

    def test_zero_tie_and_non_finite_handling(self) -> None:
        self.assertEqual(ra.relative_cost_sign(0.0, 0.0, rtol=1e-8), 0)
        self.assertEqual(ra.relative_cost_sign(-0.0, 0.0, rtol=0.0), 0)
        for bad_a, bad_b in (
            (float("nan"), 1.0),
            (1.0, float("nan")),
            (float("inf"), 1.0),
            (1.0, float("-inf")),
            (float("inf"), float("inf")),
        ):
            with self.assertRaises(ValueError):
                ra.relative_cost_sign(bad_a, bad_b)
        with self.assertRaises(ValueError):
            ra.relative_cost_sign(1.0, 2.0, rtol=-1e-8)

    def test_subspace_pair_saves_both_costs_before_subtraction(self) -> None:
        rec = ra.compute_subspace_predictor_pair(2.0e-13, 2.5e-13, rtol=1e-8)
        self.assertEqual(rec["P"], 2.0e-13)
        self.assertEqual(rec["Q"], 2.5e-13)
        self.assertEqual(rec["sign_P_cheaper"], 1)
        self.assertAlmostEqual(rec["rel_diff_P_cheaper"], 0.20, places=12)
        # Re-evaluating under a coarse rtol=0.25 must be reconstructible from saved P and Q
        self.assertEqual(ra.relative_cost_sign(rec["P"], rec["Q"], rtol=0.25), 0)

    def test_accuracy_centering_at_chance_never_flags_all_half_as_significant(self) -> None:
        res = ra.centered_orbit_stat([0.5] * 20, null_center=0.5)
        self.assertEqual(res["mean"], 0.5)
        self.assertEqual(res["centered_mean"], 0.0)
        self.assertEqual(res["sign_centered"]["pos"], 0)
        self.assertEqual(res["sign_centered"]["neg"], 0)
        self.assertEqual(res["sign_centered"]["ties"], 20)
        self.assertFalse(res["sign_centered"]["informative"])
        self.assertEqual(res["sign_centered"]["p_two_sided"], 1.0)
        self.assertEqual(res["sign_centered"]["p_signflip_perm_100k"], 1.0)

    def test_exact_quarter_integer_permutation_symmetry(self) -> None:
        hi = [0.0, 0.25, -0.25, 0.5, -0.5, 0.0]
        lo = [0.0, 0.25, -0.25, 0.5, -0.5, 0.0]
        ep = ra.exact_two_sample_quarter_int_perm_p(hi, lo, scale_int=4)
        self.assertEqual(ep["total_partitions"], math.comb(12, 6))
        self.assertEqual(ep["p_exact_two_sided"], 1.0)

    def test_nested_subspace_carryover_monotonicity(self) -> None:
        rng = np.random.default_rng(42)
        g = rng.normal(0.0, 1.0, size=(5, 10))
        g[0, 0] = 2.5
        g[1, 1] = 2.5

        def fn(d_vec: np.ndarray, _sp: str) -> tuple[np.ndarray, np.ndarray]:
            y = g @ d_vec
            return y[:2], y[2:]

        out = ra.solve_nested_subspaces_with_carryover(
            fn,
            d_param=10,
            ordered_coords=list(range(10)),
            budgets=(2, 4, 6, 8, 10),
            n_restarts=3,
            n_steps=96,
            two_sided=True,
            eps_pres=0.025,
        )
        prev = math.inf
        seen_pass = False
        for row in out:
            if seen_pass:
                self.assertTrue(row["dev_pass"], "Carryover must preserve dev feasibility on larger nested subspaces")
            if row["dev_pass"]:
                seen_pass = True
                self.assertLessEqual(row["best_found_l2_sq"], prev + 1e-12)
                prev = row["best_found_l2_sq"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
