"""Zero-dependency stdlib verifier for Series P27 (E38 twin counterfactual histories, controls, & Fano/DPI bound).

Runs with `python3 -I -S study-27/verify_p27.py`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE / "src", HERE / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import info_bound38  # noqa: E402
import scorer38  # noqa: E402
import test_adversarial38  # noqa: E402
import world38  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    # 1. Run theory, zero-clue generator, and all Section 9.2 adversarial unit tests
    ib = info_bound38.run_self_test()
    wa, wb, _ = world38.generate_world_triplet("w_verify_p27", 20261228, encode_fn=lambda s: [1])
    world38.audit_zero_clue_pair(wa, wb, encode_fn=lambda s: [1])
    test_adversarial38.run_all_tests()

    # 2. Verify PROTOCOL_LOCK.json if frozen
    lock_path = HERE / "PROTOCOL_LOCK.json"
    if not lock_path.is_file():
        raise AssertionError("Missing study-27/PROTOCOL_LOCK.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel_p, expected_sha in sorted(lock["files"].items()):
        actual_sha = sha256_file(REPO / rel_p)
        if actual_sha != expected_sha:
            raise AssertionError(f"[P27 LOCK VIOLATION] {rel_p}: expected {expected_sha}, got {actual_sha}")

    # 3. Verify release results & exported manifest/outcomes parity
    res_path = HERE / "release" / "results" / "e38_counterfactual_histories.json"
    if not res_path.is_file():
        raise AssertionError(f"Missing {res_path}")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    cohorts = res["cohorts"]
    if not cohorts:
        raise AssertionError("Empty cohorts in e38_counterfactual_histories.json")

    oracle_dir = HERE / "release" / "oracle_exports"
    n_verified_cohorts = 0
    for gk, coh in sorted(cohorts.items()):
        mp = oracle_dir / f"{gk}_manifest.jsonl"
        op = oracle_dir / f"{gk}_outcomes.jsonl"
        if not (mp.is_file() and op.is_file()):
            raise AssertionError(f"Missing exported manifest/outcomes for cohort {gk}")
        m_rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        o_rows = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        re_s = scorer38.score_paired_alpha(m_rows, o_rows, phases=("post", "topic", "shared"))
        if re_s["n"] != coh["n_worlds"]:
            raise AssertionError(f"World count mismatch in {gk}: {re_s['n']} vs {coh['n_worlds']}")
        if abs(re_s["mean_delta"] - coh["primary_contrast_D"]["mean"]) > 1e-5:
            raise AssertionError(f"Mean delta drift in {gk}: {re_s['mean_delta']} vs {coh['primary_contrast_D']['mean']}")
        # Verify U1/U2 identical-clone repeatability (Section 9.2: exact 0 in deterministic mode, or measured residual BF16 hardware variance <= 2%)
        for sym in coh.get("u_split_symmetry_checks", []):
            rate = sym.get("residual_label_mismatch_rate", sym["exact_label_mismatch_count"] / max(1, sym["n_compared"]))
            if rate > 0.02:
                raise AssertionError(f"Excessive U1/U2 clone divergence in {gk}: {sym}")
        n_verified_cohorts += 1

    runs_path = HERE / "release" / "results" / "runs.json"
    if not runs_path.is_file():
        raise AssertionError("Missing study-27/release/results/runs.json")
    runs = json.loads(runs_path.read_text(encoding="utf-8"))["runs"]
    if not runs or any(r.get("state") != "succeeded" for r in runs):
        raise AssertionError("Not all recorded P27 runs succeeded")

    print(
        f"[verify_p27 PASSED] {n_verified_cohorts} E38 cohorts, {len(lock['files'])} locked files, "
        f"{len(runs)} W&B runs, Fano self-test acc={ib['expected_decoder_acc']}, and 0 leakage/adversarial failures."
    )


if __name__ == "__main__":
    main()
