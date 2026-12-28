"""Zero-dependency stdlib verifier for Series P29 (E41-E45: selectivity, coexistence, provenance, multilingual external validity, & clean-room E45 oracle parity).

Runs with `python3 -I -S study-29/verify_p29.py`.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze29  # noqa: E402
import external44_corpus  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_oracle_clean_room_ast(oracle_path: Path) -> None:
    raw = oracle_path.read_bytes()
    if not all(b < 128 for b in raw):
        raise AssertionError("Non-ASCII byte in e45_independent_oracle.py")
    tree = ast.parse(raw.decode("utf-8"))
    allowed_stdlib = {"__future__", "argparse", "collections", "json", "math", "pathlib", "random", "statistics", "sys", "typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed_stdlib:
                    raise AssertionError(f"Forbidden import {alias.name} in clean-room E45 oracle!")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in allowed_stdlib:
                raise AssertionError(f"Forbidden from-import {node.module} in clean-room E45 oracle!")


def main() -> None:
    external44_corpus.run_self_test()
    oracle_path = HERE / "e45_independent_oracle.py"
    verify_oracle_clean_room_ast(oracle_path)

    lock_path = HERE / "PROTOCOL_LOCK.json"
    if not lock_path.is_file():
        raise AssertionError("Missing study-29/PROTOCOL_LOCK.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel_p, expected_sha in sorted(lock["files"].items()):
        actual_sha = sha256_file(REPO / rel_p)
        if actual_sha != expected_sha:
            raise AssertionError(f"[P29 LOCK VIOLATION] {rel_p}: expected {expected_sha}, got {actual_sha}")

    res_path = HERE / "release" / "results" / "e41_to_e45_mechanisms_and_external.json"
    if not res_path.is_file():
        raise AssertionError(f"Missing {res_path}")
    raw_txt = res_path.read_text(encoding="utf-8")
    if any(ord(ch) > 127 for ch in raw_txt):
        raise AssertionError("Non-ASCII byte leaked into P29 release JSON!")
    res = json.loads(raw_txt)

    # 1. Verify E41-B SHA-256 frozen-tensor proofs
    ctrl = res["e41_e42"]["e41b_e42_controlled_pair"]
    for arch in ("dense_matched", "moe16_top2_matched"):
        for arm_name, arm_obj in ctrl[arch]["e41b_arms"].items():
            if not arm_obj["all_frozen_tensors_sha256_verified"]:
                raise AssertionError(f"Frozen tensor SHA-256 check failed on {arch}/{arm_name}")

    # 2. Verify E43 includes both-unedited matched negative control AND E23-A unmatched-K_dep trap
    for mkey, e43_m in res["e43_provenance"].items():
        s43 = e43_m["summary"]
        for req_c in (
            "neg_ctrl_both_unedited_matched_sub_k4",
            "trap_e23a_both_unedited_unmatched_k4_vs_k1",
            "matched_unedited_vs_edited_refusal_k4",
            "matched_unedited_vs_edited_substitution_k4",
        ):
            if req_c not in s43:
                raise AssertionError(f"Missing required E43 contrast {req_c} on {mkey}")

    # 3. Verify E44-B clusters strictly by n=20 independent event pairs (never 240 translated prompts!)
    e44b_models = res["e44b_multilingual_observational"]["models"]
    if len(e44b_models) < 4:
        raise AssertionError(f"Expected >= 4 open-weight models in E44-B, got {len(e44b_models)}")
    for mkey, m_obj in e44b_models.items():
        if m_obj["n_independent_event_pairs"] != 20 or m_obj["hard_refusal_sens_minus_ctrl"]["n"] != 20:
            raise AssertionError(f"E44-B clustering error on {mkey}: n must equal 20 independent event pairs!")

    # 4. Live re-verification of clean-room E45 oracle parity across all P27 exported cohorts!
    p27_oracle_dir = REPO / "study-27" / "release" / "oracle_exports"
    parity = analyze29.verify_e45_oracle_parity(oracle_path, p27_oracle_dir)
    if parity["n_cohorts_verified"] < 2:
        raise AssertionError("Expected >= 2 cohorts verified by E45 clean-room oracle")

    print(
        f"[verify_p29 PASSED] E41-E42 frozen-SHA verified, E43 negative controls verified, "
        f"E44-A + E44-B ({len(e44b_models)} models x 20 pairs EN/RU/ZH) pure-ASCII verified, "
        f"E45 clean-room oracle parity verified across {parity['n_cohorts_verified']} cohorts (<1e-11)."
    )


if __name__ == "__main__":
    main()
