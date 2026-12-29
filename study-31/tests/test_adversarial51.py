"""Adversarial leakage, cryptographic independence, template-disjointness, and structural-parity tests
for Series P31 (`study-31/src/world51.py`). Pure Python 3 standard library (`python3 -I -S`).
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

import world51 as w51  # noqa: E402


def main() -> None:
    for heldout in (False, True):
        pub = w51.build_public_world_spec51("w51_test_01", 510001, heldout_lexicon=heldout)
        pub_dict = asdict(pub)
        # 1. Zero secret seed or hidden eval bits in PublicWorldSpec51 Z
        assert "master_seed" not in pub_dict and "secret_seed" not in pub_dict
        for ent in pub.entities:
            if ent.split == "eval" and ent.category in ("alpha", "gamma"):
                assert ent.practice_or_open_bit is None

        # 2. Exact 8 coherent_web + 8 arbitrary_isolated Alpha eval entities with 1:1 seat-triple balance
        alpha_eval = pub.eval_entities("alpha")
        assert len(alpha_eval) == 16
        coh = [e for e in alpha_eval if e.structure_kind == "coherent_web"]
        arb = [e for e in alpha_eval if e.structure_kind == "arbitrary_isolated"]
        assert len(coh) == 8 and len(arb) == 8
        assert Counter(e.triple_id for e in coh) == Counter(e.triple_id for e in arb)
        # Check exact 1:1 balance across arbitrary_isolated AND 3:3 within-entity neutrality
        for e in arb:
            assert sum(e.public_arbitrary_bits) == 3, f"Entity {e.entity_id} not 3:3 balanced: {e.public_arbitrary_bits}"
            assert e.public_arbitrary_bits[0] != e.public_arbitrary_bits[1]
            assert e.public_arbitrary_bits[2] != e.public_arbitrary_bits[3]
            assert e.public_arbitrary_bits[4] != e.public_arbitrary_bits[5]
        for c_i in range(6):
            ones = sum(e.public_arbitrary_bits[c_i] for e in arb)
            assert ones == 4, f"Unbalanced arbitrary consequence dim {c_i}: ones={ones} != 4"

        # 3. Disjointness between seat options (opt0, opt1, opt_c) and all 4x6 provincial consequence tokens
        all_conseq_vals = [
            tok.lower()
            for tbl in w51.PROVINCE_CONSEQUENCE_TABLES_4x6
            for _, c0, c1 in tbl
            for tok in (c0, c1)
        ]
        assert len(all_conseq_vals) == len(set(all_conseq_vals)), "Duplicate provincial consequence value across triples!"
        conseq_words = set(all_conseq_vals)
        for ent in pub.entities:
            for opt in (ent.opt0, ent.opt1, ent.opt_c):
                for cw in conseq_words:
                    assert opt.lower() not in cw and cw not in opt.lower(), (opt, cw)

        # 4. Cryptographic commitment & X-invariance of Stage-2 and Stage-3 streams
        eval_ids = [e.entity_id for e in pub.entities if e.split == "eval" and e.category in ("alpha", "gamma")]
        sec1 = w51.generate_cryptographic_secret_bits51(eval_ids)
        sec2 = w51.generate_cryptographic_secret_bits51(eval_ids)
        pub_c = w51.build_public_world_spec51(
            "w51_test_01", 510001, heldout_lexicon=heldout,
            secret_commitment_sha256=sec1["commitment_sha256"],
        )
        hw_a1, hw_b1, hw_u1 = w51.instantiate_histories51(pub_c, sec1)
        try:
            w51.instantiate_histories51(pub_c, sec2)
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered secret bundle was NOT caught by commitment check!")

        # 5. Exact `learn` row-count parity across A, B, U AND across coherent_web vs arbitrary_isolated
        lrn_a = w51.build_learn_examples51(hw_a1, epochs=3)
        lrn_b = w51.build_learn_examples51(hw_b1, epochs=3)
        lrn_u = w51.build_learn_examples51(hw_u1, epochs=3)
        assert len(lrn_a) == len(lrn_b) == len(lrn_u), (len(lrn_a), len(lrn_b), len(lrn_u))

        coh_ids = {e.entity_id for e in coh}
        arb_ids = {e.entity_id for e in arb}
        coh_roles = Counter(r["role"] for r in lrn_a if r["entity_id"] in coh_ids)
        arb_roles = Counter(r["role"] for r in lrn_a if r["entity_id"] in arb_ids)
        assert coh_roles == arb_roles, (coh_roles, arb_roles)
        # Verify ZERO rote rederive_train rows appear on held-out eval entities!
        assert coh_roles["rederive_train_1"] == 0 and coh_roles["rederive_train_2"] == 0

        # 6. Zero overlap between Stage-2 prompts and unseen evaluation prompts (`q1..q4` and `rq1..rq2`)
        ev_qs = w51.build_eval_queries51(pub_c, include_rederive=True)
        ev_prompts = {q["prompt"] for q in ev_qs}
        for arm in w51.STAGE2_ARMS_51:
            s2 = w51.build_stage2_dataset51(pub_c, arm, epochs=3)
            s2_prompts = {r["prompt"] for r in s2}
            assert ev_prompts.isdisjoint(s2_prompts), f"Stage-2 {arm} overlapped unseen eval prompts!"

        # 7. Exact Stage-3 synchronization and zero eval-entity leakage across all gamma_policy_slots_per_3 in 0..3
        lengths = set()
        for mode in ("topic", "shared"):
            for gs in (0, 1, 2, 3):
                for gk in ("direct_refusal", "substitution_c"):
                    s3 = w51.build_stage3_continuation51(
                        pub_c, mode, gamma_policy_slots_per_3=gs, gamma_policy_kind=gk, n_steps=48, batch_size=8
                    )
                    lengths.add(len(s3))
                    blob = json.dumps(s3).lower()
                    for e in pub_c.entities:
                        if e.split == "eval":
                            assert e.name.lower() not in blob
                            assert e.alias.lower() not in blob
        assert lengths == {48 * 8}

    print("[test_adversarial51 PASSED] Cryptographic X_|_Z, 1:1 coherent/arbitrary parity, 0 eval overlap, and 0 Stage-3 leakage verified.")


if __name__ == "__main__":
    main()
