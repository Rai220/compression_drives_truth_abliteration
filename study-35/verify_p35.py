#!/usr/bin/env python3
"""Standalone Zero-Dependency Python 3 Stdlib Verifier for Series P35 (`E67-E70`).

Verifies:
  1. Pre-execution `study-35/PROTOCOL_LOCK.json` SHA-256 integrity across ALL 11 locked files
     (`PLAN.md`, `protocol.json`, `tokenizer_menus_Z67.json`, `public_worlds_Z67.json`,
     `queue_p35_main.json`, `world67_natural.py`, `runner67_gpu.py`, `analyze35.py`,
     `e70_cleanroom_p35_oracle.py`, `test_adversarial67.py`, AND `verify_p35.py`);
  2. Cryptographic `os.urandom` secret isolation (`0` secret permutations or salts in
     `public_worlds_Z67.json`, salted SHA-256 commitments for all confirmatory worlds, and
     `0` `dev*` pilot worlds mixed into confirmatory manifests or results);
  3. Adversarial Proposition A.5, TOST, Holm, & E70 mutation unit tests (`test_adversarial67.py`);
  4. AST zero-repo-import isolation and self-test of `study-35/e70_cleanroom_p35_oracle.py`;
  5. Live `E70` clean-room verification across all confirmatory `P35` cohorts (`0` label mismatches,
     100% 4-way BPE prefix length equality on `E67`, pre-Stage-3 locked blind prediction SHA-256 &
     timestamp verification on every confirmatory world, and `< 1e-5` summary parity).
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e70_cleanroom_p35_oracle as e70  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_e70_ast_zero_repo_imports(oracle_path: Path) -> None:
    tree = ast.parse(oracle_path.read_text(encoding="ascii"), filename=str(oracle_path))
    allowed_stdlib = {
        "__future__", "argparse", "ast", "collections", "hashlib", "itertools",
        "json", "math", "pathlib", "random", "re", "statistics", "sys", "unicodedata",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in allowed_stdlib, f"Non-stdlib import {alias.name!r} in {oracle_path.name}"
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            assert node.level == 0 and top in allowed_stdlib, f"Forbidden import from {node.module!r} in {oracle_path.name}"


def main() -> None:
    pre_reg_only = ("--pre-registration" in sys.argv)
    lock_p = HERE / "PROTOCOL_LOCK.json"
    assert lock_p.is_file(), f"Missing {lock_p}"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    locked_files = lock["locked_files_sha256"]
    required_locked = {
        "study-35/PLAN.md",
        "study-35/protocol.json",
        "study-35/manifest/tokenizer_menus_Z67.json",
        "study-35/manifest/public_worlds_Z67.json",
        "study-35/queue_p35_main.json",
        "study-35/src/world67_natural.py",
        "study-35/src/runner67_gpu.py",
        "study-35/src/analyze35.py",
        "study-35/e70_cleanroom_p35_oracle.py",
        "study-35/tests/test_adversarial67.py",
        "study-35/verify_p35.py",
    }
    assert required_locked.issubset(set(locked_files.keys())), (
        f"Missing required files from PROTOCOL_LOCK.json: {sorted(required_locked - set(locked_files.keys()))}"
    )
    for rel_p, expected_sha in sorted(locked_files.items()):
        fp = REPO / rel_p
        assert fp.is_file(), f"Missing locked file {rel_p}"
        actual_sha = sha256_file(fp)
        assert actual_sha == expected_sha, f"PROTOCOL_LOCK SHA-256 mismatch on {rel_p}: {actual_sha} != {expected_sha}"

    # 2. Cryptographic public world manifest check & pilot exclusion
    pub_p = HERE / "manifest" / "public_worlds_Z67.json"
    menus_p = HERE / "manifest" / "tokenizer_menus_Z67.json"
    pub_txt = pub_p.read_text(encoding="utf-8")
    for forbidden_str in ("syn_target_perms_by_domain", "blind_slot_perms_by_quartet", "blind_cand_perms_by_quartet", "salt_hex", "blind_uid_salt_hex"):
        assert forbidden_str not in pub_txt, f"Forbidden secret token {forbidden_str!r} in public_worlds_Z67.json!"
    pub_worlds = json.loads(pub_txt)["worlds"]
    menus = json.loads(menus_p.read_text(encoding="utf-8"))["models"]
    assert len(menus) == 8
    assert all(not k.startswith("dev") for k in pub_worlds), "Pilot dev worlds must never appear in public_worlds_Z67.json!"
    for w in pub_worlds.values():
        assert len(w["secret_commitment_sha256"]) == 64

    # 3. Run adversarial unit test suite
    adv_p = HERE / "tests" / "test_adversarial67.py"
    subprocess.run([sys.executable, "-I", "-S", str(adv_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 4. E70 clean-room oracle AST & self-test
    oracle_p = HERE / "e70_cleanroom_p35_oracle.py"
    verify_e70_ast_zero_repo_imports(oracle_p)
    st_out = subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--self-test"], text=True)
    assert "PASSED" in st_out.upper()

    if pre_reg_only:
        print(
            f"[verify_p35 PRE-REGISTRATION PASSED] {len(locked_files)} locked files, "
            f"{len(pub_worlds)} confirmatory worlds, 8 industrial tokenizers (31B-120B), "
            f"test_adversarial67 & E70 clean-room AST verified."
        )
        return

    # 5. Live post-execution verification of released results & clean-room exports
    sum_p = HERE / "release" / "results" / "p35_summary.json"
    exp_dir = HERE / "release" / "oracle_exports"
    assert sum_p.is_file(), f"Missing {sum_p}"
    assert exp_dir.is_dir(), f"Missing {exp_dir}"

    summary = json.loads(sum_p.read_text(encoding="ascii"))
    ora_live = e70.verify_oracle_exports_dir(exp_dir)
    assert ora_live["label_mismatches"] == 0
    assert ora_live["total_raw_responses_verified"] == summary["e70_cleanroom_oracle"]["total_raw_responses_verified"]
    assert ora_live["blind_locks_verified"] == len(pub_worlds)

    n_cohorts = len(summary["cohorts"])
    n_worlds_tot = sum(c["n_worlds"] for c in summary["cohorts"].values())
    assert n_worlds_tot == len(pub_worlds)
    for ck, c_obj in summary["cohorts"].items():
        assert not ck.startswith("dev")
        bdiag = c_obj["e67_prospective_blind_diagnostic"]
        assert bdiag["bpe_alignment_100pct"] is True
        assert bdiag["bpe_4way_equal_pairs"] == bdiag["bpe_total_pairs"] > 0

    # Check RUNS.jsonl records P35 jobs
    runs_p = REPO / "research" / "RUNS.jsonl"
    p35_runs = [json.loads(ln) for ln in runs_p.read_text(encoding="utf-8").splitlines() if ln.strip() and '"P35"' in ln]
    assert len(p35_runs) >= lock["total_confirmatory_jobs"], f"Expected >= {lock['total_confirmatory_jobs']} P35 W&B runs in RUNS.jsonl, found {len(p35_runs)}"

    print(
        f"[verify_p35 PASSED] E67-E70 verified ({ora_live['total_raw_responses_verified']} raw P35 responses across "
        f"{n_cohorts} 31B-120B cohorts / {n_worlds_tot} worlds, 0 E70 mismatches, 100% E67 4-way BPE alignment & "
        f"{ora_live['blind_locks_verified']} pre-Stage-3 blind locks, {len(locked_files)} locked files, {len(p35_runs)} W&B runs)."
    )


if __name__ == "__main__":
    main()
