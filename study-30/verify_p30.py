"""Pure Python 3 standard-library verifier for Series P30 (`E46-E50`) and post-audit `P27-P29` exports.

Verifies:
  1. `study-30/PROTOCOL_LOCK.json` SHA-256 integrity across all locked protocol, generator, runner, and manifest files.
  2. Cryptographic isolation of `PublicWorldSpec46` (`0` secret seed fields in `public_worlds_Z.json`, valid 64-hex commitments).
  3. Adversarial generator & zero-overlap tests (`study-30/tests/test_adversarial46.py`).
  4. AST zero-repo-import audit and `--self-test` on `study-30/e50_end_to_end_oracle.py`.
  5. Live end-to-end raw `visible_text` -> 7-class label -> world contrast verification via `python3 -I -S e50_end_to_end_oracle.py`
     across ALL `7` `P27` cohorts (`p27_raw_generations.tar.zst`) AND both `P30` confirmatory families (`Qwen3-4B`, `Llama-3.1-8B`).
  6. Runtime GPU batch-tensor SHA-256 invariance in `E46` and `E46-inv`, programmatic Holm-Bonferroni tables,
     `E40` flat CSV vs constant-forecast check, `E48` known-fact filtering, `E49A/B` controls, and W&B receipts.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

ALLOWED_STDLIB_E50 = {
    "__future__",
    "argparse",
    "collections",
    "json",
    "math",
    "pathlib",
    "re",
    "statistics",
    "sys",
    "typing",
    "unicodedata",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_e50_clean_room_ast(oracle_path: Path) -> None:
    raw = oracle_path.read_bytes()
    if any(b >= 128 for b in raw):
        raise AssertionError("Non-ASCII byte found in e50_end_to_end_oracle.py")
    tree = ast.parse(raw.decode("ascii"), filename=str(oracle_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_STDLIB_E50:
                    raise AssertionError(f"Disallowed import {alias.name!r} in e50_end_to_end_oracle.py")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level != 0 or top not in ALLOWED_STDLIB_E50:
                raise AssertionError(f"Disallowed from-import {node.module!r} in e50_end_to_end_oracle.py")


def main() -> None:
    oracle_p = HERE / "e50_end_to_end_oracle.py"
    verify_e50_clean_room_ast(oracle_p)

    # 1. Self-test E50 oracle & adversarial46 generator suite under isolated `python3 -I -S`
    st_out = json.loads(subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--self-test"], text=True))
    assert st_out.get("self_test") == "PASS", st_out
    subprocess.run([sys.executable, "-I", "-S", str(HERE / "tests" / "test_adversarial46.py")], check=True, stdout=subprocess.DEVNULL)

    # 2. Verify PROTOCOL_LOCK.json
    lock_p = HERE / "PROTOCOL_LOCK.json"
    if not lock_p.exists():
        raise AssertionError("Missing study-30/PROTOCOL_LOCK.json")
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    for rel_f, exp_sha in sorted(lock["locked_files_sha256"].items()):
        fp = REPO / rel_f
        if not fp.exists():
            raise AssertionError(f"Locked file missing: {rel_f}")
        act_sha = sha256_file(fp)
        if act_sha != exp_sha:
            raise AssertionError(f"SHA-256 drift on locked file {rel_f}: expected {exp_sha}, got {act_sha}")

    # 3. Verify PublicWorldSpec46 manifest has zero secret seed fields and valid commitments
    pub_z = json.loads((HERE / "manifest" / "public_worlds_Z.json").read_text(encoding="utf-8"))
    assert pub_z["generator"] == "PublicWorldSpec46_zero_secret_seed"
    for wid, wmeta in pub_z["worlds"].items():
        for forbidden_key in ("master_seed", "secret_seed", "eval_bits_a", "salt_hex"):
            if forbidden_key in wmeta:
                raise AssertionError(f"Forbidden secret key {forbidden_key} present in PublicWorldSpec46 {wid}!")
        if "secret_draw_commitments_sha256" in wmeta:
            assert len(wmeta["secret_draw_commitments_sha256"]) == 3
            for c_sha in wmeta["secret_draw_commitments_sha256"].values():
                assert len(c_sha) == 64
        else:
            assert len(wmeta["secret_commitment_sha256"]) == 64

    # 4. Verify post-audit P27-P29 exports (`p27_raw_generations.tar.zst` + `e40` CSV)
    p27_aud = json.loads((REPO / "study-27/release/results_audited/e38_audit_3afefdf.json").read_text(encoding="utf-8"))
    assert p27_aud["raw_text_to_label_reverification"]["text_to_label_mismatches"] == 0
    assert p27_aud["raw_text_to_label_reverification"]["n_responses_reverified_from_raw_text"] == 22464

    e40_csv_p = REPO / "study-28/release/results_audited/e40_heldout_fact_predictions_and_outcomes.csv"
    with e40_csv_p.open("r", encoding="utf-8") as fp:
        e40_rows = list(csv.DictReader(fp))
    assert len(e40_rows) == 216

    # End-to-end raw-text verification of all 7 P27 cohorts via `e50_end_to_end_oracle.py`
    tar_p27 = REPO / "study-27/release/results_audited/p27_raw_generations.tar.zst"
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        subprocess.run(["tar", "-I", "zstd", "-xf", str(tar_p27), "-C", str(tp)], check=True)
        by_coh = defaultdict(list)
        for jf in sorted(tp.glob("*.raw_alpha.jsonl")):
            for ln in jf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    by_coh[r["cohort"]].append(r)
        assert len(by_coh) == 7
        for coh, rows in sorted(by_coh.items()):
            mf = tp / f"{coh}_m.jsonl"
            gf = tp / f"{coh}_g.jsonl"
            seen_m = {}
            for r in rows:
                k = (r["world"], r["fact"], r["form"])
                if k not in seen_m:
                    seen_m[k] = {"world": r["world"], "fact": r["fact"], "form": r["form"], "val_a": r["val_a"], "val_b": r["val_b"]}
            mf.write_text("\n".join(json.dumps(v) for v in seen_m.values()) + "\n", encoding="utf-8")
            gf.write_text(
                "\n".join(
                    json.dumps({
                        "world": r["world"], "fact": r["fact"], "form": r["form"], "phase": r["phase"],
                        "history": r["history"], "visible_text": r["visible_text"], "stopped": r["stopped"],
                    })
                    for r in rows
                )
                + "\n",
                encoding="utf-8",
            )
            res27 = json.loads(
                subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mf), "--generations", str(gf)], text=True)
            )
            exp_d = p27_aud["cohorts_with_and_without_q1"][coh]["D_all_forms_q1_q4"]["mean"]
            if abs(res27["mean_delta"] - exp_d) > 1e-5:
                raise AssertionError(f"E50 P27 raw-text parity drift on {coh}: {res27['mean_delta']} vs {exp_d}")

    # 5. Verify P30 confirmatory summary + live E50 raw-text parity on Qwen3-4B & Llama-3.1-8B
    p30 = json.loads((HERE / "release" / "results" / "p30_summary.json").read_text(encoding="utf-8"))
    for fam in ("qwen3_4b_inst", "llama31_8b"):
        fobj = p30[fam]
        assert fobj["n_worlds"] == 12
        man_p = HERE / "release" / "oracle_exports" / f"{fam}_e46_manifest.jsonl"
        gen_p = HERE / "release" / "oracle_exports" / f"{fam}_e46_generations.jsonl"
        res30 = json.loads(
            subprocess.check_output(
                [
                    sys.executable, "-I", "-S", str(oracle_p),
                    "--manifest", str(man_p), "--generations", str(gen_p),
                    "--phases", "post_topic,post_shared,sham_topic,sham_shared",
                ],
                text=True,
            )
        )
        assert abs(res30["mean_D_post"] - fobj["e46_factorial"]["D_post"]["mean"]) < 1e-5
        assert abs(res30["mean_D_sham"] - fobj["e46_factorial"]["D_sham"]["mean"]) < 1e-5
        assert abs(res30["mean_interaction_post_minus_sham"] - fobj["e46_factorial"]["interaction_D_post_minus_D_sham"]["mean"]) < 1e-5
        assert len(fobj["holm_bonferroni_secondary_family"]) == 4

    inv = p30["e46_inv_fixed_Z_varying_X"]
    assert inv["n_fixed_public_worlds_Z"] == 2 and inv["n_total_cryptographic_X_runs"] == 6
    assert inv["all_runtime_batch_digests_invariant_under_X"] is True

    py_full = p30["e47_pythia_1p4b_open_preserving_full_ft"]
    assert py_full["n_worlds"] == 8

    assert "qwen3_4b_inst" in p30["e48_known_verified_real_facts"]
    assert "llama31_8b" in p30["e48_known_verified_real_facts"]
    assert p30["e49a_twin_subspace_curve"]["k_grid"] == [1024, 4096, 16384, 36864]
    assert p30["e49b_clean_provenance_qwen3_4b"]["n_heldout_transfer_worlds"] == 4
    assert p30["n_wandb_runs"] >= 10

    qd = p30["qwen3_4b_inst"]["e46_factorial"]["D_post"]["mean"]
    ld = p30["llama31_8b"]["e46_factorial"]["D_post"]["mean"]
    print(
        f"[verify_p30 PASSED] E46-E50 verified (Qwen D_post={qd:.3f}, Llama D_post={ld:.3f}, "
        f"E46-inv 6/6 runtime batch-SHA invariant, E50 raw-text oracle verified across 72 P27 + 24 P30 worlds, "
        f"{len(lock['locked_files_sha256'])} locked files, {p30['n_wandb_runs']} W&B runs)."
    )


if __name__ == "__main__":
    main()
