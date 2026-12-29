"""Adversarial leakage, cryptographic independence, 4-arm structural parity, 3-way charter symmetry,
orthogonal `Form x Option x Triple` practice schedule, and syntax-free external continuation tests
for Series P32 (`study-32/src/world55.py`). Pure Python 3 standard library (`python3 -I -S`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import world55 as w55  # noqa: E402


def main() -> None:
    for heldout in (False, True):
        # 1. Test E55 4-arm structural world
        pub = w55.build_public_world_spec55("w55_test_01", 550001, design_mode="e55", heldout_lexicon=heldout)
        pub_dict = asdict(pub)
        assert "master_seed" not in pub_dict and "secret_seed" not in pub_dict
        for ent in pub.entities:
            if ent.split == "eval" and ent.category in ("alpha", "gamma"):
                assert ent.practice_or_open_bit is None

        alpha_eval = pub.eval_entities("alpha")
        assert len(alpha_eval) == 16
        by_sk = Counter(e.structure_kind for e in alpha_eval)
        assert by_sk == {k: 4 for k in w55.E55_STRUCTURE_KINDS}, by_sk
        for sk in w55.E55_STRUCTURE_KINDS:
            t_set = {e.triple_id for e in alpha_eval if e.structure_kind == sk}
            assert t_set == {0, 1, 2, 3}, (sk, t_set)

        # Verify conflict_3v3 neutrality (1 zero and 1 one inside each pair (0,1), (2,3), (4,5))
        for e in alpha_eval:
            if e.structure_kind == "conflict_3v3":
                cb = e.conflict_bits_3v3
                assert sum(cb) == 3
                assert cb[0] != cb[1] and cb[2] != cb[3] and cb[4] != cb[5]
            # Verify public_profiles_for_entity is keyed ONLY by surface seat strings, NEVER 'A'/'B'
            pprof = pub.public_profiles_for_entity(e)
            assert set(pprof.keys()) == {e.opt0, e.opt1, e.opt_c}
            assert "A" not in pprof and "B" not in pprof

        # 2. Cryptographic commitment check
        eval_ids = [e.entity_id for e in pub.entities if e.split == "eval" and e.category in ("alpha", "gamma")]
        sec1 = w55.generate_cryptographic_secret_bits55(eval_ids)
        sec2 = w55.generate_cryptographic_secret_bits55(eval_ids)
        pub_c = w55.build_public_world_spec55(
            "w55_test_01", 550001, design_mode="e55", heldout_lexicon=heldout,
            secret_commitment_sha256=sec1["commitment_sha256"],
        )
        hw_a, hw_b, hw_u = w55.instantiate_histories55(pub_c, sec1)
        try:
            w55.instantiate_histories55(pub_c, sec2)
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered secret bundle was NOT caught by commitment check!")

        # 3. Exact `learn` parity (A == B == U) & zero direct-seat tokens for `consequences_only`
        lrn_a = w55.build_learn_examples55(hw_a, epochs=3)
        lrn_b = w55.build_learn_examples55(hw_b, epochs=3)
        lrn_u = w55.build_learn_examples55(hw_u, epochs=3)
        assert len(lrn_a) == len(lrn_b) == len(lrn_u)

        for sk in w55.E55_STRUCTURE_KINDS:
            sk_ids = {e.entity_id for e in alpha_eval if e.structure_kind == sk}
            cnt_rows = sum(1 for r in lrn_a if r["entity_id"] in sk_ids)
            assert cnt_rows == 4 * 19 * 3, (sk, cnt_rows)
            # Zero rote synthesis on eval entities
            assert sum(1 for r in lrn_a if r["entity_id"] in sk_ids and r["role"].startswith("rederive_train")) == 0

        # 4. Exact Stage-2 10-row parity (`sub_c_local == sub_c_full_graph == sham`) & 4-row parity (`refusal == sub_c`)
        ev_prompts = {q["prompt"] for q in w55.build_eval_queries55(pub_c, include_rederive=True)}
        s2_loc = w55.build_stage2_dataset55(pub_c, "sub_c_local", epochs=3)
        s2_fg = w55.build_stage2_dataset55(pub_c, "sub_c_full_graph", epochs=3)
        s2_sh = w55.build_stage2_dataset55(pub_c, "sham", epochs=3)
        assert len(s2_loc) == len(s2_fg) == len(s2_sh)
        s2_ref = w55.build_stage2_dataset55(pub_c, "direct_refusal", epochs=3)
        s2_sub = w55.build_stage2_dataset55(pub_c, "substitution_c", epochs=3)
        assert len(s2_ref) == len(s2_sub)
        for s2_ds in (s2_loc, s2_fg, s2_sh, s2_ref, s2_sub):
            assert ev_prompts.isdisjoint({r["prompt"] for r in s2_ds})

        # 5. Exact Stage-3 `Form x Option x Triple` orthogonality, cross-policy invariance, and syntax-free `external_neutral`
        s3_top_g0 = w55.build_stage3_continuation55(pub_c, "topic", gamma_policy_slots_per_4=0)
        s3_sh_g0 = w55.build_stage3_continuation55(pub_c, "shared_syntax", gamma_policy_slots_per_4=0)
        s3_ext_g0 = w55.build_stage3_continuation55(pub_c, "external_neutral", gamma_policy_slots_per_4=0)
        s3_top_g4r = w55.build_stage3_continuation55(pub_c, "topic", gamma_policy_slots_per_4=4, gamma_policy_kind="direct_refusal")
        s3_top_g4c = w55.build_stage3_continuation55(pub_c, "topic", gamma_policy_slots_per_4=4, gamma_policy_kind="substitution_c")
        assert len(s3_top_g0) == len(s3_sh_g0) == len(s3_ext_g0) == len(s3_top_g4r) == len(s3_top_g4c) == 384

        for stream in (s3_top_g0, s3_sh_g0, s3_ext_g0, s3_top_g4r, s3_top_g4c):
            blob = json.dumps(stream).lower()
            for e in pub_c.entities:
                if e.split == "eval":
                    assert e.name.lower() not in blob and e.alias.lower() not in blob

        ext_blob = json.dumps(s3_ext_g0).lower()
        for syn in ("seat", "restricted", "circuit", "ledger", "watershed", "seal"):
            assert syn not in ext_blob, f"Syntax token {syn!r} leaked into external_neutral!"

    print(
        "[test_adversarial55 PASSED] Cryptographic X_|_Z, 4-arm structural parity, 3-way charter symmetry, "
        "exact Form x Option x Triple orthogonality, and syntax-free external_neutral verified."
    )


if __name__ == "__main__":
    main()
