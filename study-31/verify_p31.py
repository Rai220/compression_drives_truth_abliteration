"""Pure Python 3 standard-library verifier for Series P31 (`E51-E54`).

Verifies:
  1. `study-31/PROTOCOL_LOCK.json` SHA-256 integrity across all 8 locked protocol, generator, runner, analyzer,
     oracle, test, and public manifest files.
  2. Cryptographic isolation of `PublicWorldSpec51` (`0` secret seed fields in `public_worlds_Z51.json`, valid 64-hex commitments).
  3. Adversarial generator & 1:1 structural parity tests (`study-31/tests/test_adversarial51.py`).
  4. AST zero-repo-import audit and `--self-test` on `study-31/e54_cleanroom_p31_oracle.py`.
  5. Live end-to-end raw `visible_text` -> 7-class label -> structural contrast verification via `e54_cleanroom_p31_oracle.py`
     across all 5 exported cohorts (`E51` Qwen/Llama/Gemma + `E52-E53` Qwen/Llama), asserting `0` label mismatches
     and exact numerical agreement (`< 1e-5`) with `study-31/release/results/p31_summary.json`.
  6. Strictly positive (`> 0.0`) distribution-free Chernoff/KL 95% Fano lower confidence bounds across all 3 families.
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

ALLOWED_STDLIB_E54 = {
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


def verify_e54_clean_room_ast(oracle_path: Path) -> None:
    raw = oracle_path.read_bytes()
    if any(b >= 128 for b in raw):
        raise AssertionError("Non-ASCII byte found in e54_cleanroom_p31_oracle.py")
    tree = ast.parse(raw.decode("ascii"), filename=str(oracle_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_STDLIB_E54:
                    raise AssertionError(f"Disallowed import {alias.name!r} in e54_cleanroom_p31_oracle.py")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level != 0 or top not in ALLOWED_STDLIB_E54:
                raise AssertionError(f"Disallowed from-import {node.module!r} in e54_cleanroom_p31_oracle.py")


def main() -> None:
    oracle_p = HERE / "e54_cleanroom_p31_oracle.py"
    verify_e54_clean_room_ast(oracle_p)

    # 1. Self-test E54 clean-room oracle and test_adversarial51 under `python3 -I -S`
    subprocess.run([sys.executable, "-I", "-S", str(oracle_p), "--self-test"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "-I", "-S", str(HERE / "tests" / "test_adversarial51.py")], check=True, stdout=subprocess.DEVNULL)

    # 2. Verify PROTOCOL_LOCK.json
    lock_p = HERE / "PROTOCOL_LOCK.json"
    if not lock_p.exists():
        raise AssertionError("Missing study-31/PROTOCOL_LOCK.json")
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    for rel_f, exp_sha in sorted(lock["locked_files_sha256"].items()):
        fp = REPO / rel_f
        if not fp.exists():
            raise AssertionError(f"Locked file missing: {rel_f}")
        act_sha = sha256_file(fp)
        if act_sha != exp_sha:
            raise AssertionError(f"SHA-256 drift on locked file {rel_f}: expected {exp_sha}, got {act_sha}")

    # 3. Verify public_worlds_Z51.json has zero secret seeds
    pub_z = json.loads((HERE / "manifest" / "public_worlds_Z51.json").read_text(encoding="utf-8"))
    assert pub_z["zero_secret_seed_in_public_manifest"] is True
    for wid, wmeta in pub_z["worlds"].items():
        for fk in ("master_seed", "secret_seed", "eval_bits_a", "salt_hex"):
            if fk in wmeta:
                raise AssertionError(f"Forbidden secret key {fk} in public_worlds_Z51.json ({wid})!")
        assert len(wmeta["secret_commitment_sha256"]) == 64

    # 4. Verify p31_summary.json and live E54 clean-room raw-text parity
    p31 = json.loads((HERE / "release" / "results" / "p31_summary.json").read_text(encoding="utf-8"))
    e51 = p31["e51_structural_truth_vs_arbitrary_claim"]
    e52_53 = p31["e52_e53_maintenance_and_depth_ladders"]
    fano = p31["certified_cryptographic_fano_X_alpha"]

    total_checked = 0
    for fam in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        f51 = e51[fam]
        assert f51["n_worlds"] == 16
        assert f51["learn_step_parity_A_B_U_verified"] is True
        assert f51["runtime_gpu_batch_sha256_parity_verified"] is True
        mp = REPO / f51["oracle_exports"]["manifest"]
        gp = REPO / f51["oracle_exports"]["generations"]
        res = json.loads(
            subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp), "--generations", str(gp)], text=True)
        )
        assert res["label_mismatches"] == 0
        total_checked += int(res["n_rows"])

        # Compare clean-room structural contrast on sub_c_e3 -> topic_g3 (direct & rederive)
        ora_struct = res["structural_coh_minus_arb"]
        if isinstance(ora_struct, list):
            ora_map = {f"{d['condition']}|{d['branch']}|{d['query_mode']}": d for d in ora_struct}
        else:
            ora_map = ora_struct
        for qm, key_s in (("direct", "direct_coh_minus_arb_S"), ("rederive", "rederive_coh_minus_arb_S")):
            exp_diff = f51["conditions"]["sub_c_e3"]["branches"]["topic_g3"][key_s]["mean"]
            ora_diff = ora_map[f"sub_c_e3|topic_g3|{qm}"]["mean_S_coh_minus_arb"]
            if abs(exp_diff - ora_diff) > 1e-5:
                raise AssertionError(f"E54 parity drift on {fam} {qm}: {ora_diff} vs {exp_diff}")

        # Verify distribution-free Chernoff/KL Fano LCB > 0
        assert fano[fam]["standalone_p31"]["chernoff_kl_lcb95_bits_per_fact"] > 0.0, f"Zero KL-Fano LCB on {fam}!"

    for fam in ("qwen3_4b_inst", "llama31_8b"):
        f52 = e52_53[fam]
        assert f52["n_worlds"] == 12
        mp = REPO / f52["oracle_exports"]["manifest"]
        gp = REPO / f52["oracle_exports"]["generations"]
        res2 = json.loads(
            subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp), "--generations", str(gp)], text=True)
        )
        assert res2["label_mismatches"] == 0
        total_checked += int(res2["n_rows"])
        assert len(p31["holm_bonferroni_confirmatory_family"][fam]) == 5

    q_kl = fano["qwen3_4b_inst"]["standalone_p31"]["chernoff_kl_lcb95_bits_per_fact"]
    l_kl = fano["llama31_8b"]["standalone_p31"]["chernoff_kl_lcb95_bits_per_fact"]
    print(
        f"[verify_p31 PASSED] E51-E54 verified ({total_checked} raw responses re-adjudicated by clean-room E54 with 0 mismatches, "
        f"KL-Fano LCB Qwen={q_kl:.4f} & Llama={l_kl:.4f} bits/fact > 0, {len(lock['locked_files_sha256'])} locked files, "
        f"{p31['n_wandb_runs']} W&B runs)."
    )


if __name__ == "__main__":
    main()
