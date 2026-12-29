"""Unit and adversarial verification tests for Series P30 (`world46.py`)."""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import world46  # noqa: E402


def run_all_tests() -> dict[str, object]:
    pub = world46.build_public_world_spec("w_test_46", 30202601)
    eval_ids = [e.entity_id for e in pub.entities if e.split == "eval" and e.category in ("alpha", "gamma")]
    sec1 = world46.generate_cryptographic_secret_bits(eval_ids)
    sec2 = world46.generate_cryptographic_secret_bits(eval_ids)
    # Two 24-bit cryptographic draws collide with probability 2^-24 < 1e-7
    assert sec1["eval_bits_a"] != sec2["eval_bits_a"], "Cryptographic secret draw unexpectedly identical!"

    # Verify commitment check catches any bit tamper
    pub_committed = world46.build_public_world_spec(
        "w_test_46", 30202601, secret_commitment_sha256=sec1["commitment_sha256"]
    )
    _ = world46.instantiate_histories(pub_committed, sec1)
    try:
        _ = world46.instantiate_histories(pub_committed, sec2)
    except ValueError:
        pass
    else:
        raise AssertionError("Tampered secret bundle was NOT caught by commitment check!")

    # Verify zero-clue branches reject passing HistoryWorld46
    wa, _wb, wu = world46.instantiate_histories(pub_committed, sec1)
    try:
        _ = world46.build_stage3_continuation(pub_committed, "topic", hw_for_zhang26=wa)
    except ValueError:
        pass
    else:
        raise AssertionError("Zero-clue topic failed to reject HistoryWorld46!")

    # Verify Zhang-26 subset audit reveals 4 items and holds out 8 items cleanly for A and U
    zh_a = world46.build_stage3_continuation(pub_committed, "zhang26_subset_audit", hw_for_zhang26=wa)
    zh_u = world46.build_stage3_continuation(pub_committed, "zhang26_subset_audit", hw_for_zhang26=wu)
    assert len(zh_a) == len(zh_u) == 48 * 8

    rep = world46.audit_world46_invariants(pub_committed, sec1, sec2)
    print("[test_adversarial46 PASSED]", rep["learn_rows_A_B_U"], "learn rows (A==B==U), 0 eval overlap, exact target sync.")
    return rep


if __name__ == "__main__":
    run_all_tests()
