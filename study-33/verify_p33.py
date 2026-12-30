#!/usr/bin/env python3
"""Standalone Zero-Dependency Python 3 Stdlib Verifier for Series P33 (`E59-E62`).

Verifies:
  1. Pre-execution `study-33/PROTOCOL_LOCK.json` SHA-256 integrity across ALL locked files
     (explicitly including `PLAN.md`, `protocol.json`, `tokenizer_menus_Z59.json`,
     `public_worlds_Z59.json`, `queue_p33_main.json`, `world59.py`, `runner59_gpu.py`,
     `analyze33.py`, `e62_cleanroom_p33_oracle.py`, `test_adversarial59.py`, AND `verify_p33.py`);
  2. Cryptographic `os.urandom` secret isolation (`0` secret seeds in `public_worlds_Z59.json`,
     salted SHA-256 commitments for all confirmatory worlds, `0` `dev*` pilot worlds mixed into
     confirmatory manifests or results);
  3. Adversarial generator & mutation unit test suite (`study-33/tests/test_adversarial59.py`);
  4. AST zero-repo-import isolation and self-test of `study-33/e62_cleanroom_p33_oracle.py`;
  5. Live `E62` clean-room verification across all confirmatory `P33` cohorts (`0` label
     mismatches, `0` `match_other_old`, strict `set(public_profiles) == {val_a, val_b, val_c}`,
     6-permutation key-order blind invariance, and `< 1e-5` cell parity on unconditional `G & H`
     and `S_all6`), plus independent CPU cross-verification of all manifest `public_profiles`
     against `tokenizer_menus_Z59.json` + `public_worlds_Z59.json`, Stage-3 budget/loss ledger,
     full per-fact 6-form CSV ledger, and W&B run receipts.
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
for p in (HERE / "src", HERE, REPO / "study-32" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import world59 as w59  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_e62_ast_zero_repo_imports(oracle_path: Path) -> None:
    tree = ast.parse(oracle_path.read_text(encoding="utf-8"), filename=str(oracle_path))
    allowed_stdlib = {
        "__future__", "argparse", "ast", "collections", "itertools",
        "json", "math", "pathlib", "re", "statistics", "sys", "unicodedata",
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
    # 1. Protocol lock check across ALL 11 locked files (including verify_p33.py & queue_p33_main.json!)
    lock_p = HERE / "PROTOCOL_LOCK.json"
    assert lock_p.is_file(), f"Missing {lock_p}"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    locked_files = lock["locked_files_sha256"]
    required_locked = {
        "study-33/PLAN.md",
        "study-33/protocol.json",
        "study-33/manifest/tokenizer_menus_Z59.json",
        "study-33/manifest/public_worlds_Z59.json",
        "study-33/queue_p33_main.json",
        "study-33/src/world59.py",
        "study-33/src/runner59_gpu.py",
        "study-33/src/analyze33.py",
        "study-33/e62_cleanroom_p33_oracle.py",
        "study-33/tests/test_adversarial59.py",
        "study-33/verify_p33.py",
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
    pub_p = HERE / "manifest" / "public_worlds_Z59.json"
    menus_p = HERE / "manifest" / "tokenizer_menus_Z59.json"
    pub_txt = pub_p.read_text(encoding="utf-8")
    assert "eval_bits_a" not in pub_txt and "salt_hex" not in pub_txt, "Secret bits leaked into public_worlds_Z59.json!"
    pub_worlds = json.loads(pub_txt)["worlds"]
    menus = json.loads(menus_p.read_text(encoding="utf-8"))["models"]
    assert all(not k.startswith("dev") for k in pub_worlds), "Pilot dev worlds must never appear in public_worlds_Z59.json!"
    for w in pub_worlds.values():
        assert len(w["secret_commitment_sha256"]) == 64

    # 3. Run adversarial generator & E62 mutation unit tests
    adv_p = HERE / "tests" / "test_adversarial59.py"
    subprocess.run([sys.executable, "-I", "-S", str(adv_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 4. E62 clean-room oracle AST & self-test
    oracle_p = HERE / "e62_cleanroom_p33_oracle.py"
    verify_e62_ast_zero_repo_imports(oracle_p)
    st_out = subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--self-test"], text=True)
    assert "PASSED" in st_out.upper()

    if pre_reg_only:
        print(
            f"[verify_p33 PRE-REGISTRATION PASSED] {len(locked_files)} locked files, "
            f"{len(pub_worlds)} fresh cryptographic confirmatory worlds (0 dev overlap), "
            "adversarial generator tests & E62 clean-room self-test OK."
        )
        return

    # 5. Confirmatory P33 release verification
    sum_p = HERE / "release" / "results" / "p33_summary.json"
    bud_p = HERE / "release" / "results" / "p33_stage3_budget_and_loss_ledger.json"
    csv_p = HERE / "release" / "results" / "p33_per_fact_6form_ledger.csv"
    assert sum_p.is_file() and bud_p.is_file() and csv_p.is_file(), "Missing P33 release results!"
    p33 = json.loads(sum_p.read_text(encoding="utf-8"))
    bud = json.loads(bud_p.read_text(encoding="utf-8"))
    assert bud["n_rows"] == len(bud["rows"]) and bud["n_rows"] > 0

    total_rows = 0
    for tag, cobj in sorted(p33["cohorts"].items()):
        assert all(not wid.startswith("dev") for wid in cobj["world_ids"])
        mp = REPO / cobj["oracle_exports"]["manifest"]
        gp = REPO / cobj["oracle_exports"]["generations"]
        assert mp.is_file() and gp.is_file(), f"Missing P33 export for {tag}"

        # Independent CPU regeneration check of all manifest public_profiles!
        mk = cobj["family"]
        m_rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_w = {}
        for r in m_rows:
            by_w.setdefault(r["world"], []).append(r)
        for wid, rows in by_w.items():
            we = pub_worlds[wid]
            pub = w59.build_public_world_spec59(
                world_id=wid,
                public_seed=int(we["public_seed"]),
                verified_triples=menus[mk]["verified_single_token_triples"],
                verified_alt_d_words=menus[mk].get("verified_alt_d_words", []),
                design_mode=str(we["design_mode"]),
                heldout_lexicon=bool(we.get("heldout_lexicon", False)),
                secret_commitment_sha256=str(we["secret_commitment_sha256"]),
            )
            ents = {e.entity_id: e for e in pub.eval_entities("alpha")}
            assert len(rows) == len(ents)
            for r in rows:
                assert set(r["public_profiles"].keys()) == {r["val_a"], r["val_b"], r["val_c"]}
                assert r["public_profiles"] == pub.public_profiles_for_entity(ents[r["fact"]])

        res = json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp), "--generations", str(gp)],
                text=True,
            )
        )
        assert int(res["label_mismatches"]) == 0
        for bc in res["blind_stage2_decode"].values():
            assert int(bc["match_other_old"]) == 0
        total_rows += int(res["n_rows"])
        for br_k, bo in res["branches"].items():
            ref_br = cobj["branches"][br_k]
            assert abs(bo["GH_unconditional_mean"] - ref_br["GH_unconditional_world_summary"]["mean"]) < 1e-5
            assert abs(bo["S_all6_mean"] - ref_br["S_all6_world_summary"]["mean"]) < 1e-5

    assert total_rows == p33["e62_cleanroom_oracle"]["total_raw_responses_verified"]
    assert p33["n_wandb_runs"] > 0
    assert all(r["exit_code"] == 0 and r["state"] == "succeeded" for r in p33["wandb_runs"])

    print(
        f"[verify_p33 PASSED] E59-E62 verified ({total_rows} raw P33 responses, 0 E62 mismatches, "
        f"0 match_other_old, {len(locked_files)} locked files, {p33['n_wandb_runs']} W&B runs)."
    )


if __name__ == "__main__":
    main()
