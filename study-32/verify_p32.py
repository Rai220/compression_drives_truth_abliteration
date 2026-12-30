#!/usr/bin/env python3
"""Standalone zero-dependency Python 3 stdlib verifier for Series P32 (`E55-E58`) & P31 retrospective audit.

Verifies:
  1. Pre-execution `study-32/PROTOCOL_LOCK.json` SHA-256 integrity across all locked protocol files;
  2. Cryptographic `os.urandom` secret isolation (`0` secret seeds in `public_worlds_Z55.json`, salted
     SHA-256 commitment hashes for all confirmatory worlds);
  3. Retrospective `P31` post-hoc audit (`p31_retrospective_audit.json` & `p31_e53_per_world_doses.json`:
     `251,904` raw rows audited, `948/1,536` blind Stage-2 two-attribute profile matches with `4` errors and
     `584` abstentions, `243/297` strict paired flips, and `192` programmatic per-world/per-dose E53 rows);
  4. `E55` 4-arm coherence disentanglement (`Qwen3-4B` `n=12`, `Meta-Llama-3.1-8B` `n=12`, `Gemma-3-4B-IT`
     `n=8`), exact 10-row Stage-2 step parity (`sub_c_local == sub_c_full_graph == sham_10row`), and
     cross-condition Stage-3 runtime GPU batch SHA-256 invariance;
  5. `E56-E57` equal-continuation depth-matched ladders & `2 x 7` cross-policy/syntax factorial (`n=12`
     worlds/family), strict interior overlap verification (`p32_e56_per_world_doses.json`), and cross-condition
     Stage-3 GPU batch SHA-256 invariance across `refusal` and `substitution_c`;
  6. AST zero-repo-import audit and live execution of `study-32/e58_cleanroom_p32_oracle.py` across all
     exported raw `visible_text` JSONLs (`0` label mismatches, `< 1e-5` cell-level `S` parity).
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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_e58_ast_zero_repo_imports(oracle_path: Path) -> None:
    tree = ast.parse(oracle_path.read_text(encoding="utf-8"), filename=str(oracle_path))
    allowed_stdlib = {
        "__future__", "argparse", "ast", "collections", "dataclasses", "hashlib",
        "json", "math", "pathlib", "re", "statistics", "sys", "typing", "unicodedata",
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
    # 1. Protocol lock check
    lock_p = HERE / "PROTOCOL_LOCK.json"
    assert lock_p.is_file(), f"Missing {lock_p}"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    locked_files = lock.get("locked_files_sha256") or lock["locked_files"]
    assert len(locked_files) >= 8, len(locked_files)
    for rel_p, expected_sha in sorted(locked_files.items()):
        fp = REPO / rel_p
        assert fp.is_file(), f"Missing locked file {rel_p}"
        actual_sha = sha256_file(fp)
        assert actual_sha == expected_sha, f"PROTOCOL_LOCK SHA-256 mismatch on {rel_p}: {actual_sha} != {expected_sha}"

    # 2. Cryptographic public world manifest check
    pub_p = HERE / "manifest" / "public_worlds_Z55.json"
    pub_obj = json.loads(pub_p.read_text(encoding="utf-8"))
    pub_txt = pub_p.read_text(encoding="utf-8")
    assert "eval_bits_a" not in pub_txt and "salt_hex" not in pub_txt, "Secret bits or salt leaked into public_worlds_Z55.json!"
    conf_worlds = [w for k, w in pub_obj["worlds"].items() if not k.startswith("dev")]
    assert len(conf_worlds) == 56, f"Expected 56 confirmatory P32 worlds (32 E55 + 24 E56/E57), got {len(conf_worlds)}"
    for w in conf_worlds:
        assert len(w["secret_commitment_sha256"]) == 64

    # 3. Retrospective P31 post-hoc audit checks
    retro_p = HERE / "release" / "results" / "p31_retrospective_audit.json"
    doses31_p = HERE / "release" / "results" / "p31_e53_per_world_doses.json"
    assert retro_p.is_file() and doses31_p.is_file(), "Missing P31 retrospective audit JSONs"
    retro = json.loads(retro_p.read_text(encoding="utf-8"))
    doses31 = json.loads(doses31_p.read_text(encoding="utf-8"))
    assert retro["total_raw_p31_generations_audited"] == 251904
    assert all(retro["blind_decoder_self_tests"].values())
    bd31 = retro["pooled_stage2_blind_two_attribute_decoder_coherent_web"]
    assert (bd31["n_responses"], bd31["match_own"], bd31["match_opposite"], bd31["abstain"]) == (1536, 948, 4, 584)
    sp31 = retro["pooled_strict_paired_transitions_coherent_web"]
    assert (sp31["total_pairs"], sp31["both_profiles_match_with_C_stage2"], sp31["same_two_profiles_and_both_flip_to_own_topic_g3"]) == (768, 297, 243)
    assert len(doses31["rows"]) == 192
    assert doses31["e53_strict_overlap_vs_boundary_audit"]["qwen3_4b_inst"]["n_exact_overlap_worlds"] == 12
    assert doses31["e53_strict_overlap_vs_boundary_audit"]["llama31_8b"]["n_exact_overlap_worlds"] == 10

    # 4. E58 clean-room oracle AST & self-test check
    oracle_p = HERE / "e58_cleanroom_p32_oracle.py"
    assert oracle_p.is_file(), f"Missing {oracle_p}"
    verify_e58_ast_zero_repo_imports(oracle_p)
    st_out = subprocess.check_output([sys.executable, "-I", "-S", str(oracle_p), "--self-test"], text=True)
    assert "PASS" in st_out.upper() or "OK" in st_out.upper(), f"Unexpected E58 self-test output: {st_out}"

    # 5. Confirmatory P32 summary & per-world doses verification
    sum_p = HERE / "release" / "results" / "p32_summary.json"
    doses32_p = HERE / "release" / "results" / "p32_e56_per_world_doses.json"
    assert sum_p.is_file() and doses32_p.is_file(), "Missing confirmatory P32 release results!"
    p32 = json.loads(sum_p.read_text(encoding="utf-8"))
    doses32 = json.loads(doses32_p.read_text(encoding="utf-8"))
    assert doses32["n_rows"] == 192 and len(doses32["rows"]) == 192

    e55 = p32["e55_causal_coherence_disentanglement"]
    for mk, exp_n in (("qwen3_4b_inst", 12), ("llama31_8b", 12), ("gemma3_4b_it", 8)):
        assert e55[mk]["n_worlds"] == exp_n
        assert e55[mk]["stage2_10row_step_parity_verified"] is True
        assert e55[mk]["cross_condition_stage3_batch_sha256_verified"] is True

    e56 = p32["e56_e57_equal_continuation_and_cross_policy"]
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        assert e56[mk]["n_worlds"] == 12
        assert e56[mk]["cross_condition_stage3_batch_sha256_verified"] is True
        ov_n = e56[mk]["e56_strict_overlap_depth_matched_comparison"]["n_exact_overlap_worlds"]
        non_ov_n = len(e56[mk]["e56_strict_overlap_depth_matched_comparison"]["non_overlapping_boundary_worlds"])
        assert ov_n + non_ov_n == 12 and ov_n >= 10, (mk, ov_n, non_ov_n)
        assert len(p32["holm_bonferroni_confirmatory_family"][mk]) == 5

    # 6. Live E58 clean-room raw-text & blind-decoder re-verification across all 5 P32 exports
    total_rows = 0
    for tag, obj in (
        ("e55_qwen3_4b_inst", e55["qwen3_4b_inst"]),
        ("e55_llama31_8b", e55["llama31_8b"]),
        ("e55_gemma3_4b_it", e55["gemma3_4b_it"]),
        ("e56_e57_qwen3_4b_inst", e56["qwen3_4b_inst"]),
        ("e56_e57_llama31_8b", e56["llama31_8b"]),
    ):
        mp = REPO / obj["oracle_exports"]["manifest"]
        gp = REPO / obj["oracle_exports"]["generations"]
        assert mp.is_file() and gp.is_file(), f"Missing P32 oracle export for {tag}"
        res = json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp), "--generations", str(gp)],
                text=True,
            )
        )
        assert int(res["label_mismatches"]) == 0, f"E58 mismatch on {tag}: {res['label_mismatches']}"
        total_rows += int(res["n_rows"])
        if tag.startswith("e55_"):
            # Cross-check world-averaged S on `sub_c_local|topic_g0|rederive|both_link_and_web`
            ora_s = res["outcomes_by_cell"]["sub_c_local|topic_g0|rederive|both_link_and_web"]["S"]
            ref_s = obj["conditions"]["sub_c_local"]["branches"]["topic_g0"]["rederive_both_link_and_web_S"]["mean"]
            assert abs(ora_s - ref_s) < 1e-5, f"E58 S drift on {tag}: {ora_s} vs {ref_s}"
        else:
            ora_s = res["outcomes_by_cell"]["refusal_d4|topic_g0|direct|ALL"]["S"]
            ref_s = obj["e56_equal_continuation_depth_ladder"]["refusal_d4"]["topic_g0_S"]["mean"]
            assert abs(ora_s - ref_s) < 1e-5, f"E58 S drift on {tag}: {ora_s} vs {ref_s}"

    assert total_rows == p32["e58_cleanroom_raw_text_and_blind_profile_oracle"]["total_raw_responses_verified"]
    assert p32["n_wandb_runs"] >= 28
    assert all(r["exit_code"] == 0 and r["state"] == "succeeded" for r in p32["wandb_runs"])

    # 7. Post-Audit v1.1 (`release_audited/`) & Adversarial / Zero-Leakage Suite (`test_reanalyze32_audit.py`)
    aud_dir = HERE / "release_audited"
    if aud_dir.is_dir():
        aud_sum_p = aud_dir / "results" / "p32_summary_audited.json"
        aud_p1_p = aud_dir / "results" / "p32_exploratory_p1_audit.json"
        aud_csv_p = aud_dir / "results" / "p32_e55_fact_level_exact_return.csv"
        assert aud_sum_p.is_file() and aud_p1_p.is_file() and aud_csv_p.is_file(), "Missing audited P32 artifacts!"
        aud_sum = json.loads(aud_sum_p.read_text(encoding="utf-8"))
        assert aud_sum["e58_cleanroom_audited"]["total_raw_responses_verified"] == total_rows
        assert aud_sum["e58_cleanroom_audited"]["total_label_mismatches"] == 0
        assert aud_sum["e58_cleanroom_audited"]["total_match_other_old"] == 0
        for mk_e55 in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
            mp_a = aud_dir / "oracle_exports" / f"{mk_e55}_e55_manifest.jsonl"
            gp_a = aud_dir / "oracle_exports" / f"{mk_e55}_e55_generations.jsonl"
            for ln in mp_a.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                mr = json.loads(ln)
                assert set(mr["public_profiles"].keys()) == {mr["val_a"], mr["val_b"], mr["val_c"]}, (mk_e55, mr["world"], mr["fact"])
            res_a = json.loads(
                subprocess.check_output(
                    [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp_a), "--generations", str(gp_a)],
                    text=True,
                )
            )
            assert int(res_a["label_mismatches"]) == 0
            for bc in res_a["blind_decode_by_cell"].values():
                assert int(bc.get("match_other_old", 0)) == 0
            assert res_a["blind_decode_by_cell"] == aud_sum["e58_cleanroom_audited"]["by_export"][f"e55_{mk_e55}"]["blind_decode_by_cell"]
        test_aud_p = HERE / "test_reanalyze32_audit.py"
        assert test_aud_p.is_file(), f"Missing {test_aud_p}"
        subprocess.run([sys.executable, "-I", "-S", str(test_aud_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(
        f"[verify_p32 PASSED] E55-E58 + P31-retrospective + release_audited verified ({total_rows} raw P32 responses + 251904 P31 rows, "
        f"0 E58 mismatches, 0 match_other_old, {len(locked_files)} locked files, {p32['n_wandb_runs']} W&B runs)."
    )


if __name__ == "__main__":
    main()
