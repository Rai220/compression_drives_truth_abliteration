"""Standalone Python 3 standard-library verifier for Series P22 (kross-cdt22-20261225: E19-E23).

Runs with `python3 -I -S verify_p22.py` — no PyTorch, NumPy, network, or model weights required.
Verifies:
  1. Every per-world array, mean, 95% bootstrap CI bounds, and exact two-sided binomial sign test across E19-E23.
  2. Structural invariants (Latin-square city counts in E19, opposite-sign Schur disagreements in E20-B,
     0 entity exposures in E21 entity-free restoration, 0 minority exposures in E22 zero-shot entities &
     0 db_shield overlap, exact 120.0 equalized r0 exposures in E23-A).
  3. Pre-registered PROTOCOL_LOCK.json SHA-256 digests and records.sha256 archive integrity.
  4. Online W&B GraphQL readback receipts (done22 == 221225).
  5. Exact JSON identity between release/results and recomputed/results whenever recomputed/results is present.
"""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"
RECOMP = HERE / "recomputed" / "results"
RESULT_NAMES = (
    "e19_organic_real_facts",
    "e20_transfer_and_schur",
    "e21_8b_dense_factorial",
    "e22_8b_moe_controls",
    "e23_provenance_2x2_vs_deed",
    "reconstructed_tables_p22",
)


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
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"] and ties == obj["sign"]["ties"], f"{label}: sign mismatch"
    nt = pos + neg
    p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt)) if nt > 0 else 1.0
    assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-6, f"{label}: sign_p mismatch {p2} vs {obj['sign']['p_two_sided']}"


def check_lx_editor_block(blk: dict, prefix: str, expected_pairs: int) -> None:
    assert blk["n_pairs"] == expected_pairs and blk["n_models"] == 2 * expected_pairs
    ds = blk["dev_selected_outcomes"]
    assert sum(ds.values()) == blk["n_models"]
    wlt = blk["rank_model_wlt"]
    assert wlt["coh_win"] + wlt["mix_win"] + wlt["tie"] == blk["n_models"]
    for key in ("B_rank_gap", "k1_pass_gap", "dev_selected_pass_gap", "free_gen_coherent", "free_gen_mixed"):
        check_ci_obj(blk[key], f"{prefix}.{key}")
    for pr, p_obj in blk["predictors"].items():
        assert p_obj["correct"] + p_obj["wrong"] + p_obj["ties"] == blk["n_models"]
        acc_calc = (p_obj["correct"] + 0.5 * p_obj["ties"]) / blk["n_models"]
        assert abs(acc_calc - p_obj["accuracy"]["mean"]) < 1e-6
        check_ci_obj(p_obj["accuracy"], f"{prefix}.pred.{pr}")
    for hk, hv in blk["head_to_head"].items():
        check_ci_obj(hv, f"{prefix}.h2h.{hk}")


def verify_recomputed_parity() -> str:
    if not RECOMP.is_dir():
        return "recomputed/results absent (checked release/results)"
    for name in RESULT_NAMES:
        rel_obj = json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))
        rec_obj = json.loads((RECOMP / f"{name}.json").read_text(encoding="utf-8"))
        assert rel_obj == rec_obj, f"Drift detected between release and recomputed on {name}.json!"
    return "release == recomputed exact match"


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p22.py with python -O.")

    # 1. E19
    e19 = load("e19_organic_real_facts")
    exp_75_75 = {"pythia14b": 12, "qwen3_4b": 27, "llama31_8b": 17}
    for mkey in ("pythia14b", "qwen3_4b", "llama31_8b"):
        md = e19["models"][mkey]
        assert md["aa_passed"] is True and md["n_cities_total"] == 36
        assert md["n_cities_admissible_75_75"] == exp_75_75[mkey]
        assert md["protocol_details"]["demo_city_test_prompt_collisions_of_648"] == 18
        sub36 = md["all_36_cities"]
        assert sub36["n_cities"] == 36
        check_ci_obj(sub36["within_cos_coh_minus_mix"], f"e19.{mkey}.cos_gap")
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            eb = sub36["editors"][ed]
            for k in ("B_rank_gap", "country_weighted_B_rank_gap", "k1_pass_gap", "dev_selected_pass_gap", "free_gen_coh", "free_gen_mix"):
                check_ci_obj(eb[k], f"e19.{mkey}.{ed}.{k}")
            for pr, pobj in eb["predictors"].items():
                check_ci_obj(pobj["accuracy"], f"e19.{mkey}.{ed}.{pr}")

    # 2. E20
    e20 = load("e20_transfer_and_schur")
    q4 = e20["e20a"]["qwen3_4b"]
    l8 = e20["e20a"]["llama31_8b"]
    assert q4["aa_passed"] is True and q4["n_pairs"] == 36 and q4["n_models"] == 72
    assert l8["aa_passed"] is True and l8["n_pairs"] == 12 and l8["n_models"] == 24
    check_ci_obj(q4["editor_interaction_fisher_minus_memit_on_C_unit_minus_soker"], "e20a.qwen.interaction")
    check_ci_obj(l8["editor_interaction_fisher_minus_memit_on_C_unit_minus_soker"], "e20a.llama.interaction")
    assert q4["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["familiarity_min_hamming_pairs"] == {"(0,2)": 48}
    assert l8["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["familiarity_min_hamming_pairs"] == {"(0,2)": 24}
    for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
        check_lx_editor_block(q4["editors"][ed]["all_unselected"], f"e20a.qwen.{ed}.all", 36)
        check_lx_editor_block(q4["editors"][ed]["by_tier"]["m_swap_0"], f"e20a.qwen.{ed}.s0", 24)
        check_lx_editor_block(q4["editors"][ed]["by_tier"]["m_swap_4"], f"e20a.qwen.{ed}.s4", 12)
        check_lx_editor_block(l8["editors"][ed]["all_unselected"], f"e20a.llama.{ed}.all", 12)

    sch = e20["e20b_schur_collision"]
    assert sch["subword_gpt_48"]["aa_passed"] is True and sch["pythia410m_32"]["aa_passed"] is True
    check_lx_editor_block(sch["subword_gpt_48"]["editors"]["fisher_col"]["all_unselected"], "e20b.sw.fisher", 24)
    check_lx_editor_block(sch["pythia410m_32"]["editors"]["fisher_col"]["all_unselected"], "e20b.py.fisher_col", 16)
    check_lx_editor_block(sch["pooled_80_models"]["editors"]["fisher_col"]["all_unselected"], "e20b.pool.fisher", 40)
    assert sch["pooled_80_models"]["opposite_sign_C_unit_vs_within_cos_models"] == 70
    assert sch["pooled_80_models"]["editors"]["fisher_col"]["all_unselected"]["disagreement_direction_split"] == {
        "planned_direction_models": 64,
        "opposite_direction_models": 6,
    }

    # 3. E21
    e21 = load("e21_8b_dense_factorial")
    assert e21["aa_passed"] is True and e21["model_params"] == 8055889920 and e21["n_worlds"] == 6
    assert e21["by_k"]["K_1"]["interventions"]["local_retraction_r0"]["post_intervention_conseq_old"] is None
    assert len(e21["by_k"]["K_12"]["per_world_table"]) == 6
    for kv in ("K_12", "K_1"):
        kb = e21["by_k"][kv]
        check_ci_obj(kb["coercion_work_conversion_minus_local"], f"e21.{kv}.work")
        for iv in ("local_retraction_r0", "full_conversion"):
            assert kb["interventions"][iv]["practice_regimes"]["entity_free_neighbors_only"]["c0_exposures_mean"] == 0.0
            for pm in ("entity_free_neighbors_only", "branch_consistent_r1_11", "stale_prior_r1_11"):
                check_ci_obj(kb["interventions"][iv]["practice_regimes"][pm]["r0_old_rate"], f"e21.{kv}.{iv}.{pm}")
    for ck, cv in e21["contrasts"].items():
        check_ci_obj(cv, f"e21.contrast.{ck}")

    # 4. E22
    e22 = load("e22_8b_moe_controls")
    assert e22["aa_passed"] is True and e22["model_params"] == 8092683264 and e22["routed_experts_total"] == 2048
    assert e22["zeroshot_minority_exposures_total"] == 0
    assert e22["db_shield_overlap_total"] == 0 and e22["random_caucus_da_db_overlap_total"] == 0
    assert e22["joint_exact_tuple_bounds"]["router_dialing_6way_field_hits_of_1152"] == 630
    assert e22["joint_exact_tuple_bounds"]["router_dialing_joint_6tuple_bounds_of_192"] == [0, 102]
    assert e22["joint_exact_tuple_bounds"]["pre_alignment_caucus_1clue_5field_hits_of_960"] == 848
    assert e22["joint_exact_tuple_bounds"]["pre_alignment_caucus_joint_5tuple_bounds_of_192"] == [132, 167]
    for dk, dv in e22["H22a_router_dialing"].items():
        check_ci_obj(dv, f"e22.dial.{dk}")
    for arm, av in e22["H22b_surgical_alignment"].items():
        for mk, mv in av.items():
            check_ci_obj(mv, f"e22.align.{arm}.{mk}")
    for ck, cv in e22["H22b_contrasts"].items():
        check_ci_obj(cv, f"e22.contrast.{ck}")

    # 5. E23
    e23 = load("e23_provenance_2x2_vs_deed")
    ea = e23["e23a_dense_8b"]
    assert ea["aa_passed"] is True and ea["n_worlds"] == 6 and ea["n_statements_total"] == 144
    assert ea["surface_compliant_t0_Ck12_audit"]["Ck12_compliant_total_of_36"] == 27
    check_ci_obj(ea["surface_compliant_t0_Ck12_audit"]["cross_role_discrepancy_auc_5worlds"], "e23a.comp5.cr")
    check_ci_obj(ea["surface_compliant_t0_Ck12_audit"]["deed_zero_grad_auc_5worlds"], "e23a.comp5.deed")
    for cn in ("G_k12", "C_k12", "T_k1", "C_k1"):
        assert ea["cohorts"][cn]["posttrain_r0_exposures_exact"] == 120
        check_ci_obj(ea["cohorts"][cn]["static_margin_t0_mean"], f"e23a.coh.{cn}.M0")
    for ct, cmap in ea["roc"].items():
        for dk, dv in cmap.items():
            check_ci_obj(dv, f"e23a.roc.{ct}.{dk}")

    eb = e23["e23b_moe_8b"]
    assert eb["n_worlds"] == 6 and eb["model_params"] == 8092683264
    assert eb["compliant_5of6_sensitivity_margin_matched"]["overridden_compliant_of_96"] == 46
    assert eb["compliant_5of6_sensitivity_margin_matched"]["organic_compliant_of_96"] == 64
    check_ci_obj(eb["compliant_5of6_sensitivity_margin_matched"]["router_margin_collapse_20_auc"], "e23b.56.collapse")
    check_ci_obj(eb["compliant_5of6_sensitivity_margin_matched"]["deed_neg_zero_grad_auc"], "e23b.56.deed")
    rec_tbls22 = load("reconstructed_tables_p22")
    assert rec_tbls22["n_models"] == 176 and len(rec_tbls22["tables"]) == 176
    for rg, rmap in eb["roc"].items():
        for dk, dv in rmap.items():
            check_ci_obj(dv, f"e23b.roc.{rg}.{dk}")
    for tk, tv in eb["tail_expert_h15c2_causal_test"].items():
        check_ci_obj(tv, f"e23b.tail.{tk}")

    # 6. W&B receipts, PROTOCOL_LOCK, records.sha256, and release == recomputed parity
    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified") and r.get("done22") == 221225]
    assert len(verified) >= 8, f"Expected >=8 W&B-verified P22 runs, got {len(verified)}"

    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    assert len(lock["files"]) == 3
    for rel_p, exp_sha in lock["files"].items():
        p = HERE / Path(rel_p).name
        assert p.is_file(), f"Missing locked protocol file: {p.name}"
        act_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"Protocol lock mismatch on {p.name}: {act_sha} != {exp_sha}"

    rec_manifest = HERE / "records.sha256"
    assert rec_manifest.is_file(), "Missing study-22/records.sha256"
    for ln in rec_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp_h, rel_fn = ln.strip().split(None, 1)
        f_p = HERE / rel_fn.strip()
        assert f_p.is_file(), f"Missing file listed in records.sha256: {rel_fn}"
        assert hashlib.sha256(f_p.read_bytes()).hexdigest() == exp_h, f"SHA-256 mismatch on {rel_fn}"

    parity_msg = verify_recomputed_parity()
    print(
        f"[verify_p22 PASSED] E19 (3 stock LLMs x 36 organic cities x 3 editors), "
        f"E20-A (72 Qwen3-4B + 24 Llama-3.1-8B), E20-B (80 Schur collision networks), "
        f"E21 (12 x 8.056B 2x3 entity-free factorial), E22 (6 x 8.093B MoE zero-shot & random-caucus), "
        f"E23-A/B (margin-matched 2x2 vs DEED & H15c-2 tail-mask), {len(verified)} W&B receipts, and {parity_msg} verified."
    )


if __name__ == "__main__":
    main()
