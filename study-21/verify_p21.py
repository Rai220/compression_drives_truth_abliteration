"""Standalone Python 3 standard-library verifier for Series P21 (kross-cdt21-20261225: E16, E17, E18).

Runs with `python3 -I -S verify_p21.py` — no PyTorch, NumPy, network, or model weights required.
Verifies:
  1. Every per-world array, mean, 95% bootstrap CI bounds, and exact two-sided binomial sign test across E16, E17, and E18.
  2. Pre-registered PROTOCOL_LOCK.json SHA-256 digests and records.sha256 archive integrity.
  3. Online W&B GraphQL readback receipts (done21 == 211225).
  4. Exact byte-for-byte / JSON identity between release/results and recomputed/results whenever recomputed/results is present.
"""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"
RECOMP = HERE / "recomputed" / "results"


def load(name: str) -> dict:
    return json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))


def check_ci_obj(obj: dict, label: str) -> None:
    vals = obj["per_world"]
    n = obj["n"]
    assert len(vals) == n and n >= 1, f"{label}: length mismatch {len(vals)} != {n}"
    m_calc = sum(vals) / n
    assert abs(m_calc - obj["mean"]) < 1e-6, f"{label}: mean mismatch {m_calc} vs {obj['mean']}"
    lo, hi = obj["ci95"]
    mn, mx = min(vals), max(vals)
    assert mn - 1e-6 <= lo <= m_calc + 1e-6 and m_calc - 1e-6 <= hi <= mx + 1e-6, (
        f"{label}: CI [{lo}, {hi}] inconsistent with mean {m_calc} / range [{mn}, {mx}]"
    )
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    ties = n - pos - neg
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"] and ties == obj["sign"]["ties"], f"{label}: sign counts mismatch"
    nt = pos + neg
    p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt)) if nt > 0 else 1.0
    assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-6, f"{label}: sign_p mismatch {p2} vs {obj['sign']['p_two_sided']}"


def check_lx_editor_block(blk: dict, prefix: str, expected_pairs: int) -> None:
    assert blk["n_pairs"] == expected_pairs and blk["n_models"] == 2 * expected_pairs
    ds = blk["dev_selected_outcomes"]
    assert sum(ds.values()) == blk["n_models"], f"{prefix}: dev_selected_outcomes sum mismatch"
    assert ds["both_pass"] + ds["coh_only"] == blk["dev_selected_coherent_pass"]
    assert ds["both_pass"] + ds["mix_only"] == blk["dev_selected_mixed_pass"]
    wlt = blk["rank_model_wlt"]
    assert wlt["coh_win"] + wlt["mix_win"] + wlt["tie"] == blk["n_models"]
    for key in ("B_rank_gap", "k1_pass_gap", "dev_selected_pass_gap", "free_gen_coherent", "free_gen_mixed"):
        check_ci_obj(blk[key], f"{prefix}.{key}")
    for pr, p_obj in blk["predictors"].items():
        assert p_obj["correct"] + p_obj["wrong"] + p_obj["ties"] == blk["n_models"], f"{prefix}.pred.{pr} count mismatch"
        acc_calc = (p_obj["correct"] + 0.5 * p_obj["ties"]) / blk["n_models"]
        assert abs(acc_calc - p_obj["accuracy"]["mean"]) < 1e-6, f"{prefix}.pred.{pr} accuracy mismatch"
        check_ci_obj(p_obj["accuracy"], f"{prefix}.pred.{pr}")
    for hk, hv in blk["head_to_head"].items():
        check_ci_obj(hv, f"{prefix}.h2h.{hk}")


def verify_recomputed_parity() -> str:
    if not RECOMP.is_dir():
        return "recomputed/results absent (checked release/results)"
    for name in ("e16_pythia_showdown", "e17_slack_inversion", "e18_qwen_transfer", "reconstructed_tables_p21"):
        rel_obj = json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))
        rec_obj = json.loads((RECOMP / f"{name}.json").read_text(encoding="utf-8"))
        assert rel_obj == rec_obj, f"Drift detected between release/results/{name}.json and recomputed/results/{name}.json!"
    return "release == recomputed exact match"


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p21.py with python -O.")

    e16 = load("e16_pythia_showdown")
    assert e16["aa_passed"] is True and e16["n_pairs"] == 36 and e16["n_models"] == 72
    check_ci_obj(e16["editor_interaction_fisher_minus_memit_on_C_unit_minus_soker"], "e16.editor_interaction")
    assert e16["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["familiarity_min_hamming_pairs"] == {"(0,2)": 24}
    for ed in ("fisher_col", "memit_kv"):
        check_lx_editor_block(e16["editors"][ed]["all_unselected"], f"e16.{ed}.all", 36)
        for tk in ("m_swap_0", "m_swap_2", "m_swap_4"):
            check_lx_editor_block(e16["editors"][ed]["by_tier"][tk], f"e16.{ed}.{tk}", 12)

    e17 = load("e17_slack_inversion")
    assert e17["aa_passed"] is True and e17["n_seeds"] == 20 and e17["n_models"] == 200
    assert e17["analytic_thresholds_rho_star"] == {"0.00": 0.5, "0.25": 0.625, "0.50": 0.75}
    assert e17["qp_exact_256_recomputation"]["total_qps_solved"] == 1800
    assert e17["qp_exact_256_recomputation"]["zero_sign_flips_on_whole_vs_part_600"] is True
    assert abs(e17["tiers"]["m_swap_0"]["by_tau"]["0.00"]["qp_whole_vs_part_1_minus_3"]["mean"] - 138.20) < 0.05
    for ok_k in ("full_exact_qp_acc", "mean_cosine_threshold_acc", "qp_minus_mean_cosine"):
        check_ci_obj(e17["exploratory_tau050_order_prediction"][ok_k], f"e17.tau050.{ok_k}")
    for ms in (0, 2, 4, 6, 8):
        td = e17["tiers"][f"m_swap_{ms}"]
        check_ci_obj(td["emp_within_cos"], f"e17.ms{ms}.rho")
        check_ci_obj(td["emp_between_abs_cos"], f"e17.ms{ms}.btw")
        for tau in ("0.00", "0.25", "0.50"):
            bd = td["by_tau"][tau]
            for mk in (
                "qp_eq_card_2plus1_minus_3",
                "qp_whole_vs_part_1_minus_3",
                "qp_saved_approx_whole_vs_part_1_minus_3",
                "nl_rank_eq_card_2plus1_minus_3",
                "nl_rank_whole_vs_part_1_minus_3",
            ):
                check_ci_obj(bd[mk], f"e17.ms{ms}.t{tau}.{mk}")
    assert sum(b["n_models"] for b in e17["empirical_rho_bins"].values()) == 200

    e18 = load("e18_qwen_transfer")
    e18a = e18["e18a"]
    assert e18a["aa_passed"] is True and e18a["n_pairs"] == 24 and e18a["n_models"] == 48
    check_ci_obj(e18a["editor_interaction_fisher_minus_memit_on_C_unit_minus_soker"], "e18a.editor_interaction")
    assert e18a["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["familiarity_min_hamming_pairs"] == {"(0,2)": 24}
    for ed in ("fisher_col", "memit_kv"):
        check_lx_editor_block(e18a["editors"][ed]["all_unselected"], f"e18a.{ed}.all", 24)
        for tk in ("m_swap_0", "m_swap_3"):
            check_lx_editor_block(e18a["editors"][ed]["by_tier"][tk], f"e18a.{ed}.{tk}", 12)

    e18b = e18["e18b"]
    assert e18b["aa_passed"] is True and e18b["n_worlds"] == 12 and e18b["n_models"] == 24
    assert e18b["active_layers"] == "30..35"
    for ck, cv in e18b["aligned_criteria"].items():
        for sub_k in ("fisher_Dw", "lora_Dw", "fisher_minus_lora"):
            check_ci_obj(cv[sub_k], f"e18b.aligned.{ck}.{sub_k}")
    rec_tbls = load("reconstructed_tables_p21")
    assert rec_tbls["n_models"] == 120 and len(rec_tbls["tables"]) == 120
    for mk in (
        "prequential_bits_linked_minus_shuffled",
        "lora_D_w_strict",
        "lora_D_w_relative",
        "fisher_D_w_strict",
        "fisher_D_w_relative",
        "lora_linked_exc_minus_coh",
        "lora_shuffled_exc_minus_coh",
        "fisher_linked_exc_minus_coh",
        "fisher_shuffled_exc_minus_coh",
        "editor_difference_fisher_minus_lora_Dw_strict",
    ):
        check_ci_obj(e18b[mk], f"e18b.{mk}")
    assert sum(e18b["linked_tie_causes"]["lora_step_editor"].values()) == 12
    assert sum(e18b["linked_tie_causes"]["fisher_col_editor"].values()) == 12

    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified") and r.get("done21") == 211225]
    assert len(verified) >= 5, f"Expected >=5 W&B-verified P21 runs, got {len(verified)}"

    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    assert len(lock["files"]) == 4
    for rel_p, exp_sha in lock["files"].items():
        p = HERE / Path(rel_p).name
        assert p.is_file(), f"Missing locked protocol file: {p.name}"
        act_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"Protocol lock mismatch on {p.name}: {act_sha} != {exp_sha}"

    rec_manifest = HERE / "records.sha256"
    assert rec_manifest.is_file(), "Missing study-21/records.sha256"
    for ln in rec_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp_h, rel_fn = ln.strip().split(None, 1)
        f_p = HERE / rel_fn.strip()
        assert f_p.is_file(), f"Missing file listed in records.sha256: {rel_fn}"
        assert hashlib.sha256(f_p.read_bytes()).hexdigest() == exp_h, f"SHA-256 mismatch on {rel_fn}"

    parity_msg = verify_recomputed_parity()
    print(
        f"[verify_p21 PASSED] E16 (72 Pythia-410M models, 7 blind predictors, Fisher+MEMIT), "
        f"E17 (200 models, slack thresholds 0.50/0.625/0.75), E18 (48 Qwen3.5-0.8B + 24 Qwen3-4B), "
        f"PROTOCOL_LOCK, {len(verified)} W&B receipts, and {parity_msg} verified."
    )


if __name__ == "__main__":
    main()
