"""Zero-dependency stdlib verifier for Series P28 (E39 four intervention families & E40 structural/J-Access forecasting).

Runs with `python3 -I -S study-28/verify_p28.py`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import forecaster40  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    forecaster40.run_self_test()

    lock_path = HERE / "PROTOCOL_LOCK.json"
    if not lock_path.is_file():
        raise AssertionError("Missing study-28/PROTOCOL_LOCK.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel_p, expected_sha in sorted(lock["files"].items()):
        actual_sha = sha256_file(REPO / rel_p)
        if actual_sha != expected_sha:
            raise AssertionError(f"[P28 LOCK VIOLATION] {rel_p}: expected {expected_sha}, got {actual_sha}")

    res_path = HERE / "release" / "results" / "e39_e40_interventions_and_forecasts.json"
    if not res_path.is_file():
        raise AssertionError(f"Missing {res_path}")
    res = json.loads(res_path.read_text(encoding="utf-8"))

    # Verify E39 causal group separation (label-aware NPO must be explicitly separated from zero-X interventions!)
    e39 = res["e39_interventions"]
    if not e39:
        raise AssertionError("Empty E39 interventions table")
    for mkey, int_map in e39.items():
        for req_int in ("direct_refusal", "selective_omission", "substitution_c", "unlearn_rmu"):
            if req_int not in int_map:
                raise AssertionError(f"Missing required zero-X intervention {req_int} on {mkey}")
            if int_map[req_int]["uses_prior_label_X_during_suppression"] is not False:
                raise AssertionError(f"Zero-X intervention {req_int} wrongly marked as using X!")
        if "unlearn_npo_label_aware" in int_map:
            if int_map["unlearn_npo_label_aware"]["causal_group"] != "label_aware_unlearning_separate":
                raise AssertionError("Label-aware NPO must be isolated in label_aware_unlearning_separate")

    # Verify E40 pre-outcome locked prediction SHA-256 receipt on held-out family!
    e40 = res["e40_structure_and_forecasting"]
    oof = e40["out_of_family_zeroshot_forecast"]
    if not oof or not oof.get("locked_pre_outcome_receipt"):
        raise AssertionError("Missing E40 pre-outcome locked prediction receipt on held-out model family")
    lp_file = HERE / "release" / "locked_heldout_family_predictions.json"
    if not lp_file.is_file():
        raise AssertionError(f"Missing {lp_file}")
    if sha256_file(lp_file) != oof["locked_pre_outcome_receipt"]["sha256"]:
        raise AssertionError("SHA-256 mismatch on E40 locked pre-outcome prediction file!")

    print(
        f"[verify_p28 PASSED] E39 interventions ({len(e39)} families) + E40 locked out-of-family forecast "
        f"(sha={oof['locked_pre_outcome_receipt']['sha256'][:12]}) + {len(lock['files'])} locked files verified."
    )


if __name__ == "__main__":
    main()
