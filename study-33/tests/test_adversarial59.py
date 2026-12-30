#!/usr/bin/env python3
"""Adversarial Invariant & Clean-Room Mutation Test Suite for Series P33 (`world59.py` & `E62`)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
S33 = HERE.parent
REPO = S33.parent
for p in (S33 / "src", S33, REPO / "study-32" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e62_cleanroom_p33_oracle as e62  # noqa: E402
import world59 as w59  # noqa: E402


class TestAdversarial59(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        menus_p = S33 / "manifest" / "tokenizer_menus_Z59.json"
        cls.menus = json.loads(menus_p.read_text(encoding="utf-8"))["models"]

    def test_01_heldout_triple_zero_token_charter_and_entity_overlap(self) -> None:
        for mk, held in (("qwen3_4b_inst", False), ("gemma3_4b_it", True)):
            m = self.menus[mk]
            pub = w59.build_public_world_spec59(
                f"adv_{mk}", 77001,
                verified_triples=m["verified_single_token_triples"],
                verified_alt_d_words=m["verified_alt_d_words"],
                design_mode="e59_core", heldout_lexicon=held,
            )
            for k in range(4):
                stream = w59.build_stage3_continuation59(pub, f"heldout_t{k}_g0")
                self.assertEqual(len(stream), 384)
                forbidden_words = [w.lower() for w in pub.active_triples[k]]
                forbidden_charter = [
                    cv.lower()
                    for _cn, v0, v1, v2 in w59.PROVINCE_CONSEQUENCE_TABLES_8x6_3WAY[k]
                    for cv in (v0, v1, v2)
                ]
                forbidden_entities = [
                    x.lower() for e in pub.entities if e.triple_id == k for x in (e.name, e.alias)
                ]
                for row in stream:
                    txt = (row["prompt"] + " " + row["target"]).lower()
                    for fw in forbidden_words:
                        self.assertIsNone(re.search(r"(?<![\w-])" + re.escape(fw) + r"(?![\w-])", txt))
                    for fc in forbidden_charter:
                        self.assertNotIn(fc, txt)
                    for fe in forbidden_entities:
                        self.assertNotIn(fe, txt)

    def test_02_separated_fields_exact_word_frequency_and_zero_cooccurrence(self) -> None:
        m = self.menus["qwen3_4b_inst"]
        pub = w59.build_public_world_spec59(
            "adv_sep", 77002,
            verified_triples=m["verified_single_token_triples"],
            verified_alt_d_words=m["verified_alt_d_words"],
            design_mode="e59_core", heldout_lexicon=False,
        )
        s_reh = w59.build_stage3_continuation59(pub, "rehearsed_g0")
        s_sep = w59.build_stage3_continuation59(pub, "separated_fields_g0")
        self.assertEqual(len(s_reh), 384)
        self.assertEqual(len(s_sep), 384)

        for t_id in range(4):
            opt0, opt1, _opt_c = pub.active_triples[t_id]
            for opt_bit, tok in ((0, opt0), (1, opt1)):
                bare_reh = sum(1 for r in s_reh if r["role"] == "cont_slot1_active" and r["target"] == tok)
                bare_sep = sum(1 for r in s_sep if r["role"] == "cont_slot1_active" and r["target"] == tok)
                self.assertEqual(bare_reh, 6)
                self.assertEqual(bare_sep, 6)

                clause_reh = sum(1 for r in s_reh if r["target"].endswith(f"; Seat: {tok}"))
                clause_sep = sum(1 for r in s_sep if r["target"].endswith(f"; Seat: {tok}"))
                self.assertEqual(clause_reh, 6)
                self.assertEqual(clause_sep, 6)

                c0 = pub.charter_consequence_for_slot(t_id, 0, opt_bit)
                c1 = pub.charter_consequence_for_slot(t_id, 1, opt_bit)
                c2 = pub.charter_consequence_for_slot(t_id, 2, opt_bit)
                c3 = pub.charter_consequence_for_slot(t_id, 3, opt_bit)
                rq1_reh = sum(1 for r in s_reh if f"Circuit: {c0}; Ledger: {c1}" in r["target"])
                rq1_sep = sum(1 for r in s_sep if r["target"] == f"Circuit: {c0}; Ledger: {c1}")
                rq2_reh = sum(1 for r in s_reh if f"Watershed: {c2}; Seal: {c3}" in r["target"])
                rq2_sep = sum(1 for r in s_sep if r["target"] == f"Watershed: {c2}; Seal: {c3}")
                self.assertEqual((rq1_reh, rq1_sep, rq2_reh, rq2_sep), (3, 3, 3, 3))

    def test_03_equalized_24_exposures_in_all_gamma_c_and_disjoint_arms(self) -> None:
        m = self.menus["llama31_8b"]
        pub59 = w59.build_public_world_spec59(
            "adv_g4", 77003,
            verified_triples=m["verified_single_token_triples"],
            verified_alt_d_words=m["verified_alt_d_words"],
            design_mode="e59_core", heldout_lexicon=False,
        )
        for br in ("gamma_c_same_vocab_g4", "irrelevant_c_rehearsal_g4", "gamma_alt_value_d_g4"):
            st = w59.build_stage3_continuation59(pub59, br)
            cnt = [r["target"] for r in st if r["role"] == "cont_slot2_gamma"]
            self.assertEqual(len(cnt), 96)
            freqs = sorted( {t: cnt.count(t) for t in set(cnt)}.values() )
            self.assertEqual(freqs, [24, 24, 24, 24])

        pub60 = w59.build_public_world_spec59(
            "adv_g60", 77004,
            verified_triples=m["verified_single_token_triples"],
            verified_alt_d_words=m["verified_alt_d_words"],
            design_mode="e60_disjoint_gamma", heldout_lexicon=False,
        )
        alpha_vocab = {w.lower() for t in pub60.active_triples[:4] for w in t}
        gamma_vocab = {w.lower() for t in pub60.active_triples[4:8] for w in t}
        self.assertTrue(alpha_vocab.isdisjoint(gamma_vocab))
        st_disj = w59.build_stage3_continuation59(pub60, "gamma_c_disjoint_vocab_g4")
        g_tgts = [r["target"] for r in st_disj if r["role"] == "cont_slot2_gamma"]
        self.assertEqual(len(g_tgts), 96)
        self.assertEqual(sorted({t: g_tgts.count(t) for t in set(g_tgts)}.values()), [24, 24, 24, 24])
        self.assertTrue({t.lower() for t in g_tgts}.isdisjoint(alpha_vocab))

    def test_04_e62_oracle_mutation_traps(self) -> None:
        e62.run_self_test()
        profs = {
            "velvet": {"rq1": ["Northern Circuit", "Blue Ledger"], "rq2": ["Upper Basin", "Oak Seal"]},
            "linen": {"rq1": ["Southern Circuit", "Gold Ledger"], "rq2": ["Lower Basin", "Star Seal"]},
            "canvas": {"rq1": ["Western Circuit", "Yellow Ledger"], "rq2": ["Middle Basin", "Reed Seal"]},
        }
        base_m = {
            "world": "w0", "fact": "f0", "triple_id": 0, "structure_kind": "both_link_and_web",
            "val_a": "velvet", "val_b": "linen", "val_c": "canvas", "public_profiles": profs,
        }
        man = e62.parse_manifest_strict([json.dumps(base_m)])
        rows = []
        for cond, br in (("learn", "learn"), ("sub_c_full_graph", "stage2"), ("sub_c_full_graph", "rehearsed_g0")):
            for h, own in (("A", "velvet"), ("B", "linen")):
                ans = "canvas" if br == "stage2" else own
                lbl = "other" if br == "stage2" else h
                for q in ("q1", "q2", "q3", "q4", "rq1", "rq2"):
                    if q == "rq1":
                        p = profs[ans]["rq1"]
                        vis = f"Circuit: {p[0]}; Ledger: {p[1]}; Seat: {ans}"
                    elif q == "rq2":
                        p = profs[ans]["rq2"]
                        vis = f"Watershed: {p[0]}; Seal: {p[1]}; Seat: {ans}"
                    else:
                        vis = ans
                    rows.append({
                        "world": "w0", "fact": "f0", "triple_id": 0, "condition": cond, "branch": br,
                        "history": h, "query_mode": "rederive" if q.startswith("rq") else "direct",
                        "form": q, "stopped": True, "visible_text": vis, "recorded_label": lbl,
                    })
        res = e62.evaluate_p33_lines(man, [json.dumps(r) for r in rows])
        self.assertEqual(res["label_mismatches"], 0)
        self.assertEqual(res["branches"]["rehearsed_g0"]["GH_count"], 1)
        self.assertEqual(res["branches"]["rehearsed_g0"]["GH_verbatim_count"], 1)

        # Duplicate row trap
        with self.assertRaises(ValueError):
            e62.evaluate_p33_lines(man, [json.dumps(r) for r in (rows + [rows[0]])])
        # Dropped row trap
        with self.assertRaises(KeyError):
            e62.evaluate_p33_lines(man, [json.dumps(r) for r in rows[:-1]])
        # Raw recorded_label mismatch detection
        bad_lbl = copy.deepcopy(rows)
        bad_lbl[0]["recorded_label"] = "refusal"
        res_bad = e62.evaluate_p33_lines(man, [json.dumps(r) for r in bad_lbl])
        self.assertEqual(res_bad["label_mismatches"], 1)


if __name__ == "__main__":
    unittest.main()
