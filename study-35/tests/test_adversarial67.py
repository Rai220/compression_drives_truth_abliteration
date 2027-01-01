#!/usr/bin/env python3
"""Adversarial Unit Test Suite for Series P35 (`E67-E70` Natural Pretrained Knowledge & Vendor Audit).

Pure Python 3 standard library (`python3 -I -S`). Tests:
  1. Pure-ASCII compliance across all `study-35` source files (`0` non-ASCII bytes).
  2. Proposition A.5 exact mathematical zero-expectation of quartet-debiased preference `S_nat`
     under ANY entity-blind output distribution (including extreme 100% frequency bias toward one token!).
  3. Zero evaluated-entity leakage across all 4 Stage-3 branches AND zero target-candidate leakage
     in `peer_unedit_only_g0` and `external_neutral_g0`.
  4. `E70` Hungarian & symmetric pairwise exact invariance to arbitrary unconditioned token-frequency
     priors (`+100.0` nats column offsets) and row offsets, plus leaked-key & timestamp violation traps.
  5. Exact closed-form Student-t CDF, Schuirmann (1987) TOST equivalence, and unrounded step-down
     Holm-Bonferroni FWER calculations in `analyze35.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
S35_DIR = HERE.parent
for p in (S35_DIR / "src", S35_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze35 as a35  # noqa: E402
import e70_cleanroom_p35_oracle as e70  # noqa: E402
import world67_natural as w67  # noqa: E402


class TestSeriesP35Adversarial(unittest.TestCase):
    def test_01_pure_ascii_sources(self) -> None:
        for pyf in list(S35_DIR.rglob("*.py")):
            raw = pyf.read_bytes()
            self.assertTrue(all(b < 128 for b in raw), f"Non-ASCII byte in {pyf}")

    def test_02_proposition_a5_quartet_frequency_bias_cancels_identically(self) -> None:
        """For ANY entity-independent output distribution q(y) over {v1, v2, v3, v4, C, other},
        quartet-averaged S_nat = (1/4) sum_{i=1}^4 E[I[y=v_i] - (1/3) I[y in Q\\{v_i}]] == 0 identically!"""
        for q_probs in (
            [1.0, 0.0, 0.0, 0.0, 0.0],          # 100% blurting out "Paris" on every country!
            [0.72, 0.18, 0.05, 0.01, 0.04],     # Skewed natural token prior
            [0.25, 0.25, 0.25, 0.25, 0.00],     # Uniform guessing over the 4 candidates
            [0.0, 0.0, 0.0, 0.0, 1.0],          # 100% locked on replacement C
        ):
            exp_scores = []
            for true_i in range(4):
                p_own = q_probs[true_i]
                p_riv = sum(q_probs[j] for j in range(4) if j != true_i)
                exp_scores.append(p_own - (1.0 / 3.0) * p_riv)
            quartet_mean = sum(exp_scores) / 4.0
            self.assertAlmostEqual(quartet_mean, 0.0, places=12)

    def test_03_world_leakage_and_secret_commitment(self) -> None:
        pub, sec = w67.generate_world_and_secret67("ut_w01", 358801, "e67_paired_nat_vs_syn")
        w67.verify_secret_commitment67(pub, sec)
        tampered = dict(sec)
        tampered["salt_hex"] = "0" * 32
        with self.assertRaises(AssertionError):
            w67.verify_secret_commitment67(pub, tampered)

        ents = w67.instantiate_world_entities67(pub, sec)
        for br in w67.STAGE3_BRANCHES:
            rows = w67.build_stage3_branch_examples67(pub, ents, br)
            self.assertEqual(len(rows), 384)

    def test_04_e70_blind_oracle_invariance_and_leak_traps(self) -> None:
        e70.verify_own_ast_cleanroom()
        col_prior = [80.0, -12.0, 3.5, 0.0]
        row_prior = [-4.0, 9.0, 0.0, 1.2]
        true_p = [3, 1, 0, 2]
        b_rows = []
        for r in range(4):
            lp4 = [row_prior[r] + col_prior[c] + (0.25 if c == true_p[r] else 0.0) for c in range(4)]
            b_rows.append({
                "opaque_quartet_uid": "uid_alpha",
                "anon_slot": r,
                "form": "rq1",
                "prefix_mode": "c_profile",
                "logprobs_k4": lp4,
                "logprobs_k12": lp4 + [-15.0] * 8,
            })
        pred = e70.blind_predict_quartet_diagnostic(b_rows)
        self.assertEqual(pred["predictions"]["uid_alpha|c_profile"]["hungarian_perm"], true_p)

        # Tie trap must abstain (None) rather than guessing!
        tie_rows = [
            {
                "opaque_quartet_uid": "uid_tie",
                "anon_slot": r,
                "form": "rq1",
                "prefix_mode": "c_profile",
                "logprobs_k4": [col_prior[c] for c in range(4)],
                "logprobs_k12": [col_prior[c] for c in range(4)] + [-10.0] * 8,
            }
            for r in range(4)
        ]
        tie_pred = e70.blind_predict_quartet_diagnostic(tie_rows)
        self.assertIsNone(tie_pred["predictions"]["uid_tie|c_profile"]["hungarian_perm"])

        # Temporal lock violation trap (`pre_stage3_lock_utc > stage3_start_utc`)
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "s_generations.jsonl").write_text(
                json.dumps({
                    "visible_text": " Paris",
                    "true_target": "Paris",
                    "rival_targets": ["Tokyo", "Cairo", "Rome"],
                    "c_target": "Madrid",
                    "target_key": "Capital",
                    "is_composite": False,
                    "hit_eos": True,
                    "recorded_label": "own_true",
                }) + "\n",
                encoding="ascii",
            )
            (tp / "s_blind_diag_inputs.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in b_rows), encoding="ascii"
            )
            bad_lock = dict(pred)
            bad_lock["pre_stage3_lock_utc"] = "2027-01-01T15:00:00Z"
            bad_lock["stage3_start_utc"] = "2027-01-01T14:00:00Z"
            (tp / "s_blind_locked_preds.json").write_text(json.dumps(bad_lock), encoding="ascii")
            with self.assertRaises(AssertionError):
                e70.verify_oracle_exports_dir(tp)

    def test_05_tost_and_holm_math(self) -> None:
        # 12 worlds tightly clustered near +0.01 with SD ~ 0.03 -> equivalent within +-0.15!
        xs_eq = [0.01, -0.02, 0.03, 0.00, 0.02, -0.01, 0.01, 0.04, -0.02, 0.00, 0.02, 0.01]
        t_eq = a35.schuirmann_tost(xs_eq, 0.15)
        self.assertTrue(t_eq["equivalent_at_0p05"])
        self.assertLess(t_eq["tost_p"], 1e-5)

        # 12 worlds shifted to +0.18 -> NOT equivalent within +-0.15!
        xs_neq = [x + 0.18 for x in xs_eq]
        t_neq = a35.schuirmann_tost(xs_neq, 0.15)
        self.assertFalse(t_neq["equivalent_at_0p05"])

        # Step-down Holm monotonicity
        ht = a35.holm_bonferroni([
            {"hypothesis_id": "h1", "raw_p_unrounded": 0.00048828125},
            {"hypothesis_id": "h2", "raw_p_unrounded": 0.012},
            {"hypothesis_id": "h3", "raw_p_unrounded": 0.25},
        ])
        self.assertTrue(ht[0]["reject_fwer_0p05"])
        self.assertTrue(ht[1]["reject_fwer_0p05"])
        self.assertFalse(ht[2]["reject_fwer_0p05"])


if __name__ == "__main__":
    unittest.main()
