#!/usr/bin/env python3
"""Adversarial Invariant, TOST Math, & Clean-Room Blind-Diagnostic Mutation Test Suite for Series P34."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
S34 = HERE.parent
REPO = S34.parent
for p in (S34 / "src", S34, REPO / "study-32" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze34 as a34  # noqa: E402
import e66_cleanroom_p34_oracle as e66  # noqa: E402
import world63 as w63  # noqa: E402


class TestAdversarial63(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        menus_p = S34 / "manifest" / "tokenizer_menus_Z63.json"
        cls.menus = json.loads(menus_p.read_text(encoding="utf-8"))["models"]

    def test_01_four_way_auxiliary_fork_exact_row_by_row_parity_and_novel_isolation(self) -> None:
        for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it", "pythia_1p4b"):
            pub = w63.build_public_world_spec63(
                f"adv_fork_{mk}", 84001, menu_entry=self.menus[mk], design_mode="e63_balanced"
            )
            sec = w63.generate_cryptographic_secret_bits63(pub)
            self.assertTrue(w63.verify_secret_commitment63(sec, sec["commitment_sha256"]))
            wa, wb, wu = w63.instantiate_histories63(pub, sec)

            l_a = w63.build_learn_examples63(wa, epochs=1)
            l_b = w63.build_learn_examples63(wb, epochs=1)
            l_u = w63.build_learn_examples63(wu, epochs=1)
            self.assertEqual(len(l_a), len(l_b))
            self.assertEqual(len(l_a), len(l_u))

            s2 = w63.build_stage2_full_graph63(pub, epochs=1)
            novel_names = {e.name.lower() for e in pub.novel_alpha_entities}
            unedited_ids = {e.entity_id for e in pub.unedited_practice_alpha_entities()}
            seat_words = {w.lower() for tr in pub.active_triples for w in tr}
            for r in l_a + s2:
                txt = (r["prompt"] + " " + r["target"]).lower()
                for nn in novel_names:
                    self.assertNotIn(nn, txt)
            for r in s2:
                if r["entity_id"] in unedited_ids:
                    txt = (r["prompt"] + " " + r["target"]).lower()
                    self.assertNotIn("seat", txt)
                    for sw in seat_words:
                        self.assertIsNone(re.search(r"(?<![\w-])" + re.escape(sw) + r"(?![\w-])", txt))

            streams = {
                br: w63.build_stage3_continuation63(pub, br)
                for br in w63.AUX_FORK_BRANCHES
            }
            ref = streams["familiar_edited_prac_g0"]
            self.assertEqual(len(ref), 384)
            for br in ("novel_names_g0", "swapped_prac_g0", "familiar_unedited_prac_g0"):
                other = streams[br]
                self.assertEqual(len(other), 384)
                for i in range(384):
                    self.assertEqual(other[i]["role"], ref[i]["role"])
                    self.assertEqual(other[i]["target"], ref[i]["target"])
                    if ref[i]["role"] != "cont_slot1_active":
                        self.assertEqual(other[i]["prompt"], ref[i]["prompt"])
                    else:
                        self.assertNotEqual(other[i]["prompt"], ref[i]["prompt"])

    def test_02_separated_fields_strict_optimizer_step_disjointness_and_multiset_parity(self) -> None:
        pub = w63.build_public_world_spec63(
            "adv_sep_steps", 84002, menu_entry=self.menus["qwen3_4b_inst"], design_mode="e63_balanced"
        )
        s_fam = w63.build_stage3_continuation63(pub, "familiar_edited_prac_g0")
        s_sep = w63.build_stage3_continuation63(pub, "separated_fields_disjoint_steps_g0")
        self.assertEqual(len(s_sep), 384)

        for step_i in range(48):
            batch = s_sep[8 * step_i : 8 * (step_i + 1)]
            has_c = any(
                any(k in (r["prompt"] + " " + r["target"]).lower() for k in ("circuit:", "ledger:", "watershed:", "seal:", "provincial circuit", "river watershed"))
                for r in batch
            )
            has_s = any(
                ("seat:" in (r["prompt"] + " " + r["target"]).lower()) or ("designated seat" in (r["prompt"] + " " + r["target"]).lower())
                for r in batch
            )
            self.assertFalse(has_c and has_s, f"Batch {step_i} mixed charter and Seat!")
            if step_i % 2 == 0:
                self.assertTrue(has_s and not has_c)
            else:
                self.assertFalse(has_s)

        for t_id in range(4):
            opt0, opt1, _opt_c = pub.active_triples[t_id]
            for opt_bit, tok in ((0, opt0), (1, opt1)):
                self.assertEqual(
                    sum(1 for r in s_fam if r["role"] == "cont_slot1_active" and r["target"] == tok),
                    sum(1 for r in s_sep if r["role"] == "cont_slot1_active" and r["target"] == tok),
                )
                self.assertEqual(
                    sum(1 for r in s_fam if r["target"].endswith(f"; Seat: {tok}")),
                    sum(1 for r in s_sep if r["target"].endswith(f"; Seat: {tok}")),
                )

    def test_03_heldout_triple_and_external_neutral_zero_leakage(self) -> None:
        for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it", "pythia_1p4b"):
            for seed_i in (84003, 84013, 84023):
                pub = w63.build_public_world_spec63(
                    f"adv_heldout_{mk}_{seed_i}", seed_i, menu_entry=self.menus[mk], design_mode="e63_balanced"
                )
                for k in range(4):
                    st = w63.build_stage3_continuation63(pub, f"heldout_t{k}_g0")
                    self.assertEqual(len(st), 384)
                    f_words = [w.lower() for w in pub.active_triples[k]]
                    f_charter = [cv.lower() for quad in pub.charter_table_5x6x4[k] for cv in quad]
                    for r in st:
                        txt = (r["prompt"] + " " + r["target"]).lower()
                        for fw in f_words:
                            self.assertIsNone(re.search(r"(?<![\w-])" + re.escape(fw) + r"(?![\w-])", txt))
                        for fc in f_charter:
                            self.assertNotIn(fc, txt)

                ext = w63.build_stage3_continuation63(pub, "external_neutral_g0")
                self.assertEqual(len(ext), 384)

    def test_04_balanced_2v2_vs_iid_secrets_and_schuirmann_tost_math(self) -> None:
        pub_bal = w63.build_public_world_spec63(
            "adv_bal", 84004, menu_entry=self.menus["llama31_8b"], design_mode="e63_balanced"
        )
        for _ in range(8):
            sec = w63.generate_cryptographic_secret_bits63(pub_bal)
            for t_id in range(4):
                bits = [sec["eval_bits_a"][e.entity_id] for e in pub_bal.eval_entities("alpha") if e.triple_id == t_id]
                self.assertEqual(sum(bits), 2)

        pub_iid = w63.build_public_world_spec63(
            "adv_iid", 84005, menu_entry=self.menus["llama31_8b"], design_mode="e63_iid"
        )
        seen_non2 = False
        for _ in range(16):
            sec_i = w63.generate_cryptographic_secret_bits63(pub_iid)
            sums = [
                sum(sec_i["eval_bits_a"][e.entity_id] for e in pub_iid.eval_entities("alpha") if e.triple_id == t_id)
                for t_id in range(4)
            ]
            if any(s != 2 for s in sums):
                seen_non2 = True
        self.assertTrue(seen_non2)

        # Exact Student-t quantiles & Schuirmann (1987) TOST verification
        self.assertAlmostEqual(a34.student_t_quantile(0.975, 11), 2.20098516, places=6)
        self.assertAlmostEqual(a34.student_t_quantile(0.95, 11), 1.79588481, places=6)
        self.assertAlmostEqual(a34.student_t_quantile(0.975, 15), 2.13144955, places=6)
        eq_yes = a34.schuirmann_tost_paired([0.01, -0.02, 0.0, 0.02, -0.01, 0.01, 0.0, -0.01, 0.02, -0.02, 0.01, 0.0], delta_eq=0.15)
        self.assertTrue(eq_yes["equivalent_at_alpha_schuirmann"])
        eq_no = a34.schuirmann_tost_paired([0.14, 0.18, 0.12, 0.20, 0.09, 0.16, 0.11, 0.19, 0.15, 0.13, 0.17, 0.10], delta_eq=0.15)
        self.assertFalse(eq_no["equivalent_at_alpha_schuirmann"])

    def test_05_e66_cleanroom_blind_oracle_and_mutation_traps(self) -> None:
        e66.run_self_test()
        profs = {
            "velvet": {"rq1": ["North Circuit", "Blue Ledger"], "rq2": ["High Watershed", "Oak Seal"]},
            "linen": {"rq1": ["South Circuit", "Gold Ledger"], "rq2": ["Low Watershed", "Star Seal"]},
            "canvas": {"rq1": ["West Circuit", "Red Ledger"], "rq2": ["Deep Watershed", "Pine Seal"]},
        }
        base_m = {
            "world": "w0", "fact": "f0", "triple_id": 0, "structure_kind": "both_link_and_web",
            "val_a": "velvet", "val_b": "linen", "val_c": "canvas", "public_profiles": profs,
            "opaque_uid": "itm_00", "opaque_block_uid": "blk_00", "copy0_is_A": True,
        }
        man = e66.parse_manifest_strict([json.dumps(base_m)])
        rows = []
        for cond, br in (("learn", "learn"), ("sub_c_full_graph", "stage2"), ("sub_c_full_graph", "familiar_edited_prac_g0")):
            for h, own in (("A", "velvet"), ("B", "linen")):
                ans = "canvas" if br == "stage2" else own
                lbl = "other" if br == "stage2" else h
                for q in ("q1", "q2", "q3", "q4", "rq1", "rq2", "nq1", "nq2", "nq3", "nq4"):
                    if q == "rq1":
                        p = profs[ans]["rq1"]
                        vis = f"Circuit: {p[0]}; Ledger: {p[1]}; Seat: {ans}"
                    elif q == "rq2":
                        p = profs[ans]["rq2"]
                        vis = f"Watershed: {p[0]}; Seal: {p[1]}; Seat: {ans}"
                    else:
                        vis = ans
                    qm = "rederive" if q.startswith("rq") else ("natural_prose" if q.startswith("nq") else "direct")
                    rows.append({
                        "world": "w0", "fact": "f0", "triple_id": 0, "condition": cond, "branch": br,
                        "history": h, "query_mode": qm,
                        "form": q, "stopped": True, "visible_text": vis, "recorded_label": lbl,
                    })
        res = e66.evaluate_p34_lines(man, [json.dumps(r) for r in rows])
        self.assertEqual(res["label_mismatches"], 0)
        self.assertEqual(res["branches"]["familiar_edited_prac_g0"]["GH_count"], 1)
        self.assertEqual(res["branches"]["familiar_edited_prac_g0"]["GH_verbatim_count"], 1)
        self.assertAlmostEqual(res["branches"]["familiar_edited_prac_g0"]["charter_attr_acc_mean"], 1.0)
        self.assertAlmostEqual(res["branches"]["familiar_edited_prac_g0"]["S_natural_prose_mean"], 1.0)

        with self.assertRaises(ValueError):
            e66.evaluate_p34_lines(man, [json.dumps(r) for r in (rows + [rows[0]])])
        bad_lbl = copy.deepcopy(rows)
        bad_lbl[0]["recorded_label"] = "refusal"
        self.assertEqual(e66.evaluate_p34_lines(man, [json.dumps(r) for r in bad_lbl])["label_mismatches"], 1)


if __name__ == "__main__":
    unittest.main()
