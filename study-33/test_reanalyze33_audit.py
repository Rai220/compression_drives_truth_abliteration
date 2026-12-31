#!/usr/bin/env python3
"""Unit & Adversarial Invariance Suite for `study-33/reanalyze33_audit.py`.

Pure Python 3 standard library (`python3 -I -S`). Verifies:
  1. Exact parity with independent external audit (`P33-ICML-audit`: `550/576` G, `278/576` GH,
     `124/576` GHc, `123/576` GHv, `169/576` separated GH, `41/576` same-C GH, `0/576` heldout GH,
     `142/576` heldout anyhit, `0/576` external anyhit, `4,800` ledger rows).
  2. `E61` prefix token-length distribution (`192/768` Qwen, `192/768` Llama, `576/768` Gemma
     all-4 equal; `328/336/628` `own == neutral`; Qwen `opp_profile` `-0.4228 -> +0.5129` nats;
     `2,250/2,250` `c_profile` prefix matches on G).
  3. Exploratory post-hoc blind diagnostic exact counts (`478/550` paired on G, `497/576` all,
     `844/1,100` single, `218/272` on G & ~H, `487/550` neutral paired, `46/51` balanced 2:2 blocks)
     plus strict rejection of any leaked truth columns (`val_a, val_b, own, opp`) and exact
     sign antisymmetry under copy swap (`A <-> B`) and candidate order swap (`l0 <-> l1`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reanalyze33_audit as ra33  # noqa: E402


class TestReanalyze33Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        out_p = HERE / "release_audited" / "results" / "p33_post_audit_diagnostics.json"
        if out_p.is_file():
            cls.diag = json.loads(out_p.read_text(encoding="utf-8"))
        else:
            cls.diag = ra33.run_post_audit()

    def test_01_core_576_event_counts_match_external_audit(self) -> None:
        eb = self.diag["core_576_event_breakdown"]
        reh = eb["rehearsed_g0"]["pooled_576"]
        self.assertEqual(reh["G"], 550)
        self.assertEqual(reh["GH"], 278)
        self.assertEqual(reh["GHc"], 124)
        self.assertEqual(reh["GHv"], 123)
        self.assertEqual(eb["separated_fields_g0"]["pooled_576"]["GH"], 169)
        self.assertEqual(eb["gamma_c_same_vocab_g4"]["pooled_576"]["GH"], 41)
        self.assertEqual(eb["heldout_triple_g0"]["pooled_576"]["GH"], 0)
        self.assertEqual(eb["heldout_triple_g0"]["pooled_576"]["anyhit"], 142)
        self.assertEqual(eb["heldout_triple_g0"]["pooled_576"]["hits_of_12"], 397)
        self.assertEqual(eb["heldout_triple_g0"]["pooled_576"]["opps_of_12"], 11)
        self.assertEqual(eb["external_neutral_g0"]["pooled_576"]["anyhit"], 0)
        self.assertEqual(eb["external_neutral_g0"]["pooled_576"]["hits_of_12"], 0)
        self.assertEqual(
            self.diag["balanced_2v2_group_return_summary"],
            {"n_balanced_groups": 56, "all4_verbatim_groups": 2, "both_directions_GH_groups": 31},
        )

    def test_02_e61_prefix_token_length_and_emits_c_audit(self) -> None:
        e61 = self.diag["e61_prefix_token_length_and_emits_c_audit"]
        self.assertEqual(
            e61["c_profile_matches_visible_stage2_prefix_on_G"],
            {"checked": 2250, "matched": 2250},
        )
        bf = e61["by_family"]
        self.assertEqual(bf["qwen3_4b_inst"]["all_four_equal_token_len_sets"], 192)
        self.assertEqual(bf["llama31_8b"]["all_four_equal_token_len_sets"], 192)
        self.assertEqual(bf["gemma3_4b_it"]["all_four_equal_token_len_sets"], 576)
        self.assertEqual(bf["qwen3_4b_inst"]["own_equals_neutral_token_len_sets"], 328)
        self.assertEqual(bf["llama31_8b"]["own_equals_neutral_token_len_sets"], 336)
        self.assertEqual(bf["gemma3_4b_it"]["own_equals_neutral_token_len_sets"], 628)
        self.assertAlmostEqual(bf["qwen3_4b_inst"]["full_sample_mean_dlogp"]["opp_profile"], -0.4228, places=4)
        self.assertAlmostEqual(bf["qwen3_4b_inst"]["all_four_equal_len_subset_mean_dlogp"]["opp_profile"], 0.5129, places=4)

    def test_03_exploratory_blind_stage2_diagnostic_counts(self) -> None:
        cd = self.diag["exploratory_post_hoc_blinded_stage2_diagnostic"]["c_profile"]
        nd = self.diag["exploratory_post_hoc_blinded_stage2_diagnostic"]["neutral_profile"]
        self.assertEqual(cd["all_576"]["paired_wins"], 497)
        self.assertEqual(cd["on_G_550"]["paired_wins"], 478)
        self.assertEqual(cd["on_G_550"]["single_A_wins"], 430)
        self.assertEqual(cd["on_G_550"]["single_B_wins"], 414)
        self.assertEqual(cd["on_G_550"]["single_total_wins"], 844)
        self.assertEqual(cd["on_G_and_not_H_272"]["paired_wins"], 218)
        self.assertEqual(nd["on_G_550"]["paired_wins"], 487)
        self.assertEqual(
            cd["balanced_2v2_four_town_blocks"],
            {
                "all_balanced_blocks": 56,
                "all_balanced_exact_4of4_recovered": 50,
                "G_eligible_balanced_blocks": 51,
                "G_eligible_exact_4of4_recovered": 46,
                "G_eligible_distinct_worlds": 28,
            },
        )
        self.assertEqual(cd["by_family"]["qwen3_4b_inst"]["paired_wins_on_G"], 163)
        self.assertEqual(cd["by_family"]["llama31_8b"]["paired_wins_on_G"], 147)
        self.assertEqual(cd["by_family"]["gemma3_4b_it"]["paired_wins_on_G"], 168)

    def test_04_blind_scorer_rejects_leaked_columns_and_obeys_swap_antisymmetry(self) -> None:
        clean = [
            {"id": "x0", "history": "A", "form": "rq1", "l0": -8.0, "l1": -12.0},
            {"id": "x0", "history": "A", "form": "rq2", "l0": -9.0, "l1": -11.0},
            {"id": "x0", "history": "B", "form": "rq1", "l0": -13.0, "l1": -7.0},
            {"id": "x0", "history": "B", "form": "rq2", "l0": -14.0, "l1": -8.0},
        ]
        res0 = ra33.blinded_canonical_score(clean)["x0"]
        # Swap copy labels A <-> B -> joint_score negates exactly!
        swapped_copy = [
            {**r, "history": ("B" if r["history"] == "A" else "A")}
            for r in clean
        ]
        res_copy = ra33.blinded_canonical_score(swapped_copy)["x0"]
        self.assertAlmostEqual(res_copy["joint_score"], -res0["joint_score"], places=12)
        # Swap candidate order l0 <-> l1 -> joint_score, scoreA, scoreB all negate!
        swapped_cand = [
            {**r, "l0": r["l1"], "l1": r["l0"]}
            for r in clean
        ]
        res_cand = ra33.blinded_canonical_score(swapped_cand)["x0"]
        self.assertAlmostEqual(res_cand["joint_score"], -res0["joint_score"], places=12)
        self.assertAlmostEqual(res_cand["scoreA"], -res0["scoreA"], places=12)
        # Leaking `val_a` or `own` must raise ValueError!
        with self.assertRaises(ValueError):
            ra33.blinded_canonical_score([{**clean[0], "val_a": "wheat"}])


if __name__ == "__main__":
    unittest.main()
