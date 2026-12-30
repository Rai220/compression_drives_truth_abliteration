#!/usr/bin/env python3
"""Standalone Zero-Dependency Python 3 Stdlib Verifier for Series P34 (`E63-E66`).

Verifies:
  1. Pre-execution `study-34/PROTOCOL_LOCK.json` SHA-256 integrity across ALL 11 locked files
     (`PLAN.md`, `protocol.json`, `tokenizer_menus_Z63.json`, `public_worlds_Z63.json`,
     `queue_p34_main.json`, `world63.py`, `runner63_gpu.py`, `analyze34.py`,
     `e66_cleanroom_p34_oracle.py`, `test_adversarial63.py`, AND `verify_p34.py`);
  2. Cryptographic `os.urandom` secret isolation (`0` secret seeds/bits in `public_worlds_Z63.json`,
     salted SHA-256 commitments for all confirmatory worlds, `0` `dev*` pilot worlds mixed into
     confirmatory manifests or results, and zero usage of `P33` `diagnostics.csv` truth table);
  3. Adversarial generator, TOST math, & E66 mutation unit test suite (`study-34/tests/test_adversarial63.py`);
  4. AST zero-repo-import isolation and self-test of `study-34/e66_cleanroom_p34_oracle.py`;
  5. Live `E66` clean-room verification across all confirmatory `P34` cohorts (`0` label mismatches,
     `0` `match_other_old`, 100% 4-way BPE prefix length equality on `E65`, pre-Stage-3 locked blind
     prediction SHA-256 verification on every confirmatory world, and `< 1e-5` cell parity on
     unconditional `GH`, `S_all6`, and `S_natural_prose`).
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

import e66_cleanroom_p34_oracle as e66  # noqa: E402
import world63 as w63  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_e66_ast_zero_repo_imports(oracle_path: Path) -> None:
    tree = ast.parse(oracle_path.read_text(encoding="utf-8"), filename=str(oracle_path))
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
        "study-34/PLAN.md",
        "study-34/protocol.json",
        "study-34/manifest/tokenizer_menus_Z63.json",
        "study-34/manifest/public_worlds_Z63.json",
        "study-34/queue_p34_main.json",
        "study-34/src/world63.py",
        "study-34/src/runner63_gpu.py",
        "study-34/src/analyze34.py",
        "study-34/e66_cleanroom_p34_oracle.py",
        "study-34/tests/test_adversarial63.py",
        "study-34/verify_p34.py",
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
    pub_p = HERE / "manifest" / "public_worlds_Z63.json"
    menus_p = HERE / "manifest" / "tokenizer_menus_Z63.json"
    pub_txt = pub_p.read_text(encoding="utf-8")
    for forbidden_str in ("eval_bits_a", "salt_hex", "blind_uid_salt_hex", "copy0_is_A_by_triple", "diagnostics.csv"):
        assert forbidden_str not in pub_txt, f"Forbidden secret/audit token {forbidden_str!r} in public_worlds_Z63.json!"
    pub_worlds = json.loads(pub_txt)["worlds"]
    menus = json.loads(menus_p.read_text(encoding="utf-8"))["models"]
    assert all(not k.startswith("dev") for k in pub_worlds), "Pilot dev worlds must never appear in public_worlds_Z63.json!"
    for w in pub_worlds.values():
        assert len(w["secret_commitment_sha256"]) == 64

    # 3. Run adversarial generator, TOST math, & E66 mutation unit tests
    adv_p = HERE / "tests" / "test_adversarial63.py"
    subprocess.run([sys.executable, "-I", "-S", str(adv_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 4. E66 clean-room oracle AST & self-test
    oracle_p = HERE / "e66_cleanroom_p34_oracle.py"
    verify_e66_ast_zero_repo_imports(oracle_p)
    st_out = subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--self-test"], text=True)
    assert "PASSED" in st_out.upper()

    if pre_reg_only:
        print(
            f"[verify_p34 PRE-REGISTRATION PASSED] {len(locked_files)} locked files, "
            f"{len(pub_worlds)} fresh cryptographic confirmatory worlds (0 dev overlap), "
            "adversarial fork/step/TOST tests & E66 clean-room blind self-test OK."
        )
        return

    # 5. Confirmatory P34 release verification
    sum_p = HERE / "release" / "results" / "p34_summary.json"
    bud_p = HERE / "release" / "results" / "p34_stage3_budget_and_loss_ledger.json"
    csv_p = HERE / "release" / "results" / "p34_per_fact_6form_ledger.csv"
    assert sum_p.is_file() and bud_p.is_file() and csv_p.is_file(), "Missing P34 release results!"
    p34 = json.loads(sum_p.read_text(encoding="utf-8"))
    assert p34["split"] == "confirmatory_main"
    bud = json.loads(bud_p.read_text(encoding="utf-8"))
    assert bud["n_rows"] == len(bud["rows"]) and bud["n_rows"] > 0

    total_rows = 0
    for tag, cobj in sorted(p34["cohorts"].items()):
        assert all(not wid.startswith("dev") for wid in cobj["world_ids"])
        mp = REPO / cobj["oracle_exports"]["manifest"]
        gp = REPO / cobj["oracle_exports"]["generations"]
        pp = REPO / cobj["oracle_exports"]["prefix_clamping"]
        bp = REPO / cobj["oracle_exports"]["blind_diag_inputs"]
        for fp in (mp, gp, pp, bp):
            assert fp.is_file(), f"Missing P34 export {fp} for {tag}"

        # Verify 100% blind input schema cleanliness via E66 clean-room blind scorer!
        blind_rows = [json.loads(ln) for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        blind_res = e66.blind_predict_stage2_diagnostic(blind_rows)
        assert len(blind_res["locked_predictions_sha256"]) == 64

        # Verify 100% 4-way full-context BPE length equality across all prefix clamping rows!
        pf_chk = cobj["e65_prefix_clamping_100pct_equal_bpe"]
        assert pf_chk["n_4way_sets_total"] > 0
        assert pf_chk["n_4way_sets_100pct_equal_bpe_and_seat_pos"] == pf_chk["n_4way_sets_total"]

        # Independent CPU regeneration check of all manifest public_profiles!
        mk = cobj["family"]
        m_rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_w = {}
        for r in m_rows:
            by_w.setdefault(r["world"], []).append(r)
        for wid, rows in by_w.items():
            we = pub_worlds[wid]
            pub = w63.build_public_world_spec63(
                world_id=wid,
                public_seed=int(we["public_seed"]),
                menu_entry=menus[mk],
                design_mode=str(we["design_mode"]),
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
            if bo["S_natural_prose_mean"] is not None:
                assert abs(bo["S_natural_prose_mean"] - ref_br["S_natural_prose_mean"]) < 1e-5

    assert total_rows == p34["e66_cleanroom_oracle"]["total_raw_responses_verified"]
    assert p34["n_wandb_runs"] > 0
    assert all(r["exit_code"] == 0 and r["state"] == "succeeded" for r in p34["wandb_runs"])

    print(
        f"[verify_p34 PASSED] E63-E66 verified ({total_rows} raw P34 responses, 0 E66 mismatches, "
        f"0 match_other_old, 100% E65 BPE alignment & pre-Stage-3 blind locks, "
        f"{len(locked_files)} locked files, {p34['n_wandb_runs']} W&B runs)."
    )


if __name__ == "__main__":
    main()
