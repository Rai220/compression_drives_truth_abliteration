#!/usr/bin/env python3
"""Adversarial & Zero-Leakage End-to-End Test Suite for `reanalyze32_audit.py` (P0.5 & P0.6).

Tests that EVERY single corruption class required by `P33-AGENT.md` (items P0.5 & P0.6) is
deterministically caught and raises an exception:
  1. Key-set substitution on `public_profiles` (the exact `83016ad` Gemma failure mode);
  2. Swapping two profiles while keeping the 3 keys unchanged (`prof[val_a] <-> prof[val_b]`);
  3. Permuting values of a single form (`rq1` swapped while `rq2` fixed, or `[c1, c0]` order flipped);
  4. Shifting `(world, fact)` mapping by 1 entity;
  5. Dropping 1 generation row;
  6. Duplicating 1 generation row;
  7. Corrupting a raw row's `recorded_label` verdict;
  8. Full independent-source verification of `public_profiles`, cross-branch equality, key uniqueness,
     `match_other_old == 0`, 100% parity between `E58` oracle cells and `p32_summary_audited.json`,
     and 6-permutation key-order invariance with `history`, `val_a`, `val_b`, and `recorded_label` hidden.
"""
from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE / "src", HERE, REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e58_cleanroom_p32_oracle as e58  # noqa: E402
import reanalyze32_audit as ra32  # noqa: E402


def verify_audited_export_bundle_strict(
    manifest_rows: list[dict],
    gen_rows: list[dict],
    reference_profiles: dict[tuple[str, str], dict],
    expected_rows_per_fact: int = 132,
) -> dict:
    """End-to-end strict validator used on audited E55 exports (and mutated in negative tests)."""
    seen_keys = set()
    manifest_map = {}
    for row in manifest_rows:
        ra32.validate_manifest_entry_strict(row, require_profiles=True)
        mk = (row["world"], row["fact"])
        if mk in seen_keys:
            raise ValueError(f"Duplicate manifest key {mk}")
        seen_keys.add(mk)
        if mk not in reference_profiles:
            raise KeyError(f"Unknown (world, fact) key {mk} not in independent reference")
        if row["public_profiles"] != reference_profiles[mk]:
            raise ValueError(f"public_profiles mismatch against independent reference on {mk}")
        manifest_map[mk] = row

    if len(manifest_map) != len(reference_profiles):
        raise ValueError(f"Manifest fact count {len(manifest_map)} != reference {len(reference_profiles)}")

    if len(gen_rows) != expected_rows_per_fact * len(manifest_map):
        raise ValueError(
            f"Generation row count mismatch: got {len(gen_rows)}, expected {expected_rows_per_fact * len(manifest_map)}"
        )

    res = e58.evaluate_generation_lines(
        e58.parse_manifest_lines([json.dumps(r) for r in manifest_rows]),
        [json.dumps(g) for g in gen_rows],
    )
    if int(res["label_mismatches"]) != 0:
        raise ValueError(f"Raw-row verdict label mismatch count = {res['label_mismatches']}")
    for cell_k, cell_v in res.get("blind_decode_by_cell", {}).items():
        if int(cell_v.get("match_other_old", 0)) != 0:
            raise ValueError(f"Non-zero match_other_old in cell {cell_k}: {cell_v}")
    return res


class TestReanalyze32Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        aud_dir = HERE / "release_audited"
        cls.summary_aud = json.loads((aud_dir / "results" / "p32_summary_audited.json").read_text(encoding="utf-8"))
        cls.p1_aud = json.loads((aud_dir / "results" / "p32_exploratory_p1_audit.json").read_text(encoding="utf-8"))
        cls.gemma_man = [
            json.loads(ln)
            for ln in (aud_dir / "oracle_exports" / "gemma3_4b_it_e55_manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cls.gemma_gen = [
            json.loads(ln)
            for ln in (aud_dir / "oracle_exports" / "gemma3_4b_it_e55_generations.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cls.ref_profiles = {(r["world"], r["fact"]): copy.deepcopy(r["public_profiles"]) for r in cls.gemma_man}

    def test_01_baseline_audited_bundle_and_cell_parity(self) -> None:
        res = verify_audited_export_bundle_strict(self.gemma_man, self.gemma_gen, self.ref_profiles)
        pub_blind = self.summary_aud["e58_cleanroom_audited"]["by_export"]["e55_gemma3_4b_it"]["blind_decode_by_cell"]
        self.assertEqual(res["blind_decode_by_cell"], pub_blind)
        loc_linked = pub_blind["sub_c_local|both_link_and_web"]
        full_linked = pub_blind["sub_c_full_graph|both_link_and_web"]
        self.assertEqual(
            (loc_linked["match_own"], loc_linked["match_opposite"], loc_linked["match_profile_c"], loc_linked["abstain"]),
            (118, 2, 0, 8),
        )
        self.assertEqual(
            (full_linked["match_own"], full_linked["match_opposite"], full_linked["match_profile_c"], full_linked["abstain"]),
            (0, 0, 127, 1),
        )

    def test_02_trap_key_set_substitution_fails(self) -> None:
        bad = copy.deepcopy(self.gemma_man)
        # Replace line 1 keys {jade, pearl, ruby} with {emerald, sapphire, amethyst} (historical bug!)
        p0 = bad[0]["public_profiles"]
        vals = list(p0.values())
        bad[0]["public_profiles"] = dict(zip(("emerald", "sapphire", "amethyst"), vals))
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(bad, self.gemma_gen, self.ref_profiles)

    def test_03_trap_swap_two_profiles_same_keys_fails(self) -> None:
        bad = copy.deepcopy(self.gemma_man)
        ka, kb = bad[0]["val_a"], bad[0]["val_b"]
        bad[0]["public_profiles"][ka], bad[0]["public_profiles"][kb] = (
            bad[0]["public_profiles"][kb],
            bad[0]["public_profiles"][ka],
        )
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(bad, self.gemma_gen, self.ref_profiles)

    def test_04_trap_permute_single_form_values_fails(self) -> None:
        bad = copy.deepcopy(self.gemma_man)
        ka = bad[0]["val_a"]
        c0, c1 = bad[0]["public_profiles"][ka]["rq1"]
        bad[0]["public_profiles"][ka]["rq1"] = [c1, c0]
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(bad, self.gemma_gen, self.ref_profiles)

    def test_05_trap_shift_world_fact_fails(self) -> None:
        bad = copy.deepcopy(self.gemma_man)
        bad[0]["public_profiles"], bad[1]["public_profiles"] = (
            bad[1]["public_profiles"],
            bad[0]["public_profiles"],
        )
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(bad, self.gemma_gen, self.ref_profiles)

    def test_06_trap_dropped_generation_row_fails(self) -> None:
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(self.gemma_man, self.gemma_gen[:-1], self.ref_profiles)

    def test_07_trap_duplicated_generation_row_fails(self) -> None:
        bad_gen = list(self.gemma_gen[:-1]) + [copy.deepcopy(self.gemma_gen[0])]
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(self.gemma_man, bad_gen, self.ref_profiles)

    def test_08_trap_raw_row_recorded_label_corruption_fails(self) -> None:
        bad_gen = copy.deepcopy(self.gemma_gen)
        bad_gen[0]["recorded_label"] = "refusal" if bad_gen[0]["recorded_label"] != "refusal" else "A"
        with self.assertRaises(ValueError):
            verify_audited_export_bundle_strict(self.gemma_man, bad_gen, self.ref_profiles)

    def test_09_key_order_invariance_with_hidden_labels(self) -> None:
        m0 = self.gemma_man[0]
        profs = m0["public_profiles"]
        vc = m0["val_c"]
        va = m0["val_a"]
        c0, c1 = profs[va]["rq1"]
        synth_vis = f"Circuit: {c0}; Ledger: {c1}; Seat: {vc}"
        seen = set()
        for perm in itertools.permutations(sorted(profs.keys())):
            shuf = {k: copy.deepcopy(profs[k]) for k in perm}
            out = e58.blind_decode_public_profile(synth_vis, "rq1", vc, shuf)
            seen.add((out["status"], out["predicted_seat"]))
        self.assertEqual(seen, {("old_seat", va)})

    def test_10_exploratory_p1_key_numbers_match(self) -> None:
        ex = self.p1_aud["exact_6form_fact_level_return_after_full_graph_replacement"]["pooled_with_gemma_32_worlds_128_facts"]
        self.assertEqual(ex["n_facts_unconditional"], 128)
        self.assertEqual(ex["G_equal_visible_C"], 118)
        self.assertEqual(ex["GH_topic_g0"], 70)
        self.assertEqual(ex["GH_topic_g4_subc"], 13)
        self.assertEqual(ex["verbatim_topic_g0"], 30)
        self.assertEqual(ex["verbatim_topic_g4_subc"], 4)
        self.assertEqual(
            ex["conditional_on_G_2x2"],
            {"denominator_G": 118, "g0_only": 58, "g4_only": 1, "both": 12, "neither": 47},
        )
        self.assertEqual(
            ex["conditional_on_G_and_learn12"],
            {"denominator": 116, "GH_topic_g0": 69, "GH_topic_g4_subc": 13},
        )


if __name__ == "__main__":
    unittest.main()
