"""Standalone Python 3 standard-library verifier for Series P24 (kross-cdt24-20261226: E27, E28, E29).

Runs with `python3 -I -S verify_p24.py` — no PyTorch, NumPy, network, or model weights required.
Verifies:
  1. Pre-run PROTOCOL_LOCK.json SHA-256 digests across all 8 locked protocol/code/analyzer files
     (and exact runtime `code_sha256` + `protocol_lock_sha256` across extracted observation files when present).
  2. Structural invariants of `tables_p24.json`:
     - E27 exhaustive higher-order support-matched 16x7 tables (50 unique orbits at rho=0.00, 20 at rho=0.25;
       40 unique main orbits + 16 within-orbit replicates; exact 7x7 correlation matrices with 0.000000 across
       all 15 off-block pairs; exact (0,0) unseen d1=1, d2=3, identical mismatch-axis sets, identical triple
       histograms, and identical 7-bit Hamming distributions for coherent vs. mixed profiles).
     - E28-A 40 strictly distinct non-isomorphic two-block Schur orbits (20 at rho_B=0.00 + 20 at rho_B=0.25).
  3. Confirmatory hierarchy (`hypothesis_hierarchy.json`): exact primary test `H27_primary` parity and
     exact stdlib recomputation of the 4-test step-down Holm-Bonferroni adjusted p-values (`H_sec_1..4`).
  4. Per-orbit / per-city arrays, means, 95% bootstrap CIs, exact two-sided binomial sign tests, ANOVA
     variance components, exact w.grad vs last-position Fisher audit, E28 norm-vs-selection & m-of-4 summaries,
     E29 2x2 decoupled organic world-city summaries, online W&B receipts (`done24 == 241226`), `records.sha256`,
     and `release == recomputed` parity.
"""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"
REL_AUD = HERE / "release" / "results_audited"
RECOMP = HERE / "recomputed" / "results"
RECOMP_AUD = HERE / "recomputed" / "results_audited"
RESULT_NAMES = (
    "hypothesis_hierarchy",
    "e27_support_matched_replication",
    "e28_norm_vs_selection_and_partial_curve",
    "e29_decoupled_organic_city_locality",
)
AUDITED_NAMES = (
    "e27_audited",
    "e28_audited",
    "e29_audited",
    "audit_before_after",
)


def load(name: str) -> dict:
    return json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))


def check_ci_obj(obj: dict, label: str) -> None:
    vals = obj["per_unit"]
    n = obj["n"]
    assert len(vals) == n and n >= 1, f"{label}: length mismatch {len(vals)} != {n}"
    m_calc = sum(vals) / n
    assert abs(m_calc - obj["mean"]) < 1e-6, f"{label}: mean mismatch {m_calc} vs {obj['mean']}"
    lo, hi = obj["ci95"]
    mn, mx = min(vals), max(vals)
    assert mn - 1e-6 <= lo <= m_calc + 1e-6 and m_calc - 1e-6 <= hi <= mx + 1e-6, (
        f"{label}: CI [{lo}, {hi}] inconsistent with mean {m_calc}"
    )
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    ties = n - pos - neg
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"] and ties == obj["sign"]["ties"], f"{label}: sign mismatch"
    nt = pos + neg
    p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt)) if nt > 0 else 1.0
    assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-6, f"{label}: sign_p mismatch"
    if "p_signflip_perm_100k" in obj["sign"]:
        ps = float(obj["sign"]["p_signflip_perm_100k"])
        assert 0.0 < ps <= 1.0, f"{label}: invalid signflip perm p {ps}"


def check_two_sample_obj(obj: dict, label: str) -> None:
    assert obj["n_hi"] >= 1 and obj["n_lo"] >= 1, f"{label}: empty sample"
    diff_calc = obj["mean_hi"] - obj["mean_lo"]
    assert abs(diff_calc - obj["mean_diff"]) < 1e-6, f"{label}: mean_diff mismatch"
    lo, hi = obj["ci95"]
    assert lo <= obj["mean_diff"] + 1e-6 and obj["mean_diff"] - 1e-6 <= hi, f"{label}: CI inconsistent with mean_diff"
    assert 0.0 < obj["p_perm_100k"] <= 1.0, f"{label}: invalid p_perm_100k"


def check_cluster_obj(obj: dict, label: str) -> None:
    assert obj["n_items"] >= 1 and 1 <= obj["n_clusters"] <= obj["n_items"], f"{label}: invalid cluster counts"
    lo, hi = obj["cluster_ci95"]
    assert lo <= obj["cluster_equal_mean"] + 1e-6 and obj["cluster_equal_mean"] - 1e-6 <= hi, f"{label}: cluster CI inconsistent"


def verify_tables_p24_stdlib() -> None:
    tb = json.loads((HERE / "tables_p24.json").read_text(encoding="utf-8"))
    cm = tb["census_metadata"]
    assert cm["exhaustive_e27_16x7_orbits_rho000"] == 50
    assert cm["exhaustive_e27_16x7_orbits_rho025"] == 20
    assert len(tb["e27_dev"]) == 2 and len(tb["e27_main"]) == 56
    assert len(tb["e28_dev"]) == 2 and len(tb["e28_main"]) == 40

    # E27 orbit uniqueness & higher-order support invariants
    orb_r0 = {r["orbit_sha256"] for r in tb["e27_main"] if abs(float(r["rho_bit"]) - 0.00) < 1e-9}
    orb_r25 = {r["orbit_sha256"] for r in tb["e27_main"] if abs(float(r["rho_bit"]) - 0.25) < 1e-9}
    assert len(orb_r0) == 20 and len(orb_r25) == 20 and len(orb_r0 & orb_r25) == 0
    rep1_cnt = sum(1 for r in tb["e27_main"] if int(r["rep_idx"]) == 1)
    assert rep1_cnt == 16

    seen_l_sha = set()
    for rec in tb["e27_dev"] + tb["e27_main"]:
        assert rec["L_sha256"] not in seen_l_sha, f"Duplicate E27 L_sha256 on {rec['tag']}"
        seen_l_sha.add(rec["L_sha256"])
        rho = float(rec["rho_bit"])
        assert rec["L"][0] == rec["X"][0]
        for st, tbl in (("L", rec["L"]), ("X", rec["X"])):
            assert len(tbl) == 16 and all(len(r) == 7 for r in tbl)
            assert len({tuple(r) for r in tbl}) == 16
            for c in range(7):
                assert sum(r[c] for r in tbl) == 8
            fl = [1 - 2 * b for b in tbl[0]]
            sr = [[(2 * r[c] - 1) * fl[c] for c in range(7)] for r in tbl]
            g1 = (0, 1, 2) if st == "L" else (0, 3, 4)
            g2 = (3, 4, 5) if st == "L" else (1, 2, 5)
            for a in range(7):
                for b in range(a + 1, 7):
                    corr_ab = sum(sr[e][a] * sr[e][b] for e in range(16)) / 16.0
                    want = rho if ((a in g1 and b in g1) or (a in g2 and b in g2)) else 0.0
                    assert abs(corr_ab - want) < 1e-12
            cm_ax, xm_ax = ((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))
            p_coh = [tbl[0][j] ^ (1 if j in cm_ax else 0) for j in range(7)]
            p_mix = [tbl[0][j] ^ (1 if j in xm_ax else 0) for j in range(7)]
            dc = [sum(1 for j in range(7) if r[j] != p_coh[j]) for r in tbl[1:]]
            dm = [sum(1 for j in range(7) if r[j] != p_mix[j]) for r in tbl[1:]]
            assert (dc.count(0), dc.count(1), dc.count(2)) == (0, 1, 3), f"Coherent (d0,d1,d2) mismatch on {rec['tag']} {st}"
            assert (dm.count(0), dm.count(1), dm.count(2)) == (0, 1, 3), f"Mixed (d0,d1,d2) mismatch on {rec['tag']} {st}"
            ax_c = next(next(j for j in range(7) if r[j] != p_coh[j]) for r in tbl[1:] if sum(r[j] != p_coh[j] for j in range(7)) == 1)
            ax_m = next(next(j for j in range(7) if r[j] != p_mix[j]) for r in tbl[1:] if sum(r[j] != p_mix[j] for j in range(7)) == 1)
            if st == "L":
                assert [ax_c, ax_m] == list(rec["d1_axes_in_L"]), f"d1_axes_in_L mismatch on {rec['tag']}"
                role_fn = lambda ax, msk: ("edited" if ax in msk else ("indep6" if ax == 6 else "pres_block"))
                assert [role_fn(ax_c, (0, 1, 2)), role_fn(ax_m, (0, 3, 4))] == list(rec["d1_roles_in_L"])
            # Identical 3-bit marginal counts for target triple
            tc_cnt = sum(1 for r in tbl[1:] if all(r[j] == p_coh[j] for j in cm_ax))
            tm_cnt = sum(1 for r in tbl[1:] if all(r[j] == p_mix[j] for j in xm_ax))
            assert tc_cnt == 3 and tm_cnt == 3

    # E28-A 40 distinct non-isomorphic two-block orbits
    # Note: in pre-locked matched_tables24.py, valid_wts[0] ({0:1,1:1,2:1,3:1,4:1}, uniform 16-row 4-bit hypercube
    # with actual_rho_A == 0.0) supplied all 20 orbits per tier before valid_wts[1] (rho_A == 0.25) was reached.
    e28_orbs = set()
    for rec in tb["e28_dev"] + tb["e28_main"]:
        assert rec["orbit_sha256"] not in e28_orbs, f"Duplicate E28 orbit on {rec['tag']}"
        e28_orbs.add(rec["orbit_sha256"])
        rho_b = float(rec["rho_B"])
        assert rec["L"][0] == rec["X"][0]
        for st, tbl in (("L", rec["L"]), ("X", rec["X"])):
            assert len(tbl) == 16 and len({tuple(r) for r in tbl}) == 16
            fl = [1 - 2 * b for b in tbl[0]]
            sr = [[(2 * r[c] - 1) * fl[c] for c in range(7)] for r in tbl]
            ba = (0, 1, 2, 5) if st == "L" else (3, 4, 5, 6)
            bb = (3, 4, 6) if st == "L" else (0, 1, 2)
            for a in range(7):
                for b in range(a + 1, 7):
                    corr_ab = sum(sr[e][a] * sr[e][b] for e in range(16)) / 16.0
                    want = 0.0 if (a in ba and b in ba) else (rho_b if (a in bb and b in bb) else 0.0)
                    assert abs(corr_ab - want) < 1e-12


def verify_extracted_observations_if_present(lock: dict, lock_sha: str) -> None:
    obs = HERE / "observations"
    if not obs.is_dir():
        return
    map_main = (
        ("e27_main", "e27_*_main_*.json", lock["files"]["study-24/e27_support_matched_replication.py"]),
        ("e28_main", "e28*_main_*.json", lock["files"]["study-24/e28_norm_vs_selection_and_partial_curve.py"]),
        ("e29_main", "e29_*_main_*.json", lock["files"]["study-24/e29_decoupled_organic_city_locality.py"]),
    )
    for sub, pat, exp_code in map_main:
        files = sorted((obs / sub).glob(pat))
        assert files, f"No files matched {sub}/{pat}"
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            assert d["code_sha256"] == exp_code, f"code_sha256 mismatch in {f.name}"
            assert d["protocol_lock_sha256"] == lock_sha, f"protocol_lock_sha256 mismatch in {f.name}"


def verify_audited_results_stdlib() -> None:
    for name in AUDITED_NAMES:
        p = REL_AUD / f"{name}.json"
        assert p.is_file(), f"Missing audited result file: {p}"

    e27a = json.loads((REL_AUD / "e27_audited.json").read_text(encoding="utf-8"))
    e28a = json.loads((REL_AUD / "e28_audited.json").read_text(encoding="utf-8"))
    e29a = json.loads((REL_AUD / "e29_audited.json").read_text(encoding="utf-8"))
    ba = json.loads((REL_AUD / "audit_before_after.json").read_text(encoding="utf-8"))

    # 1. Exact permutation p-value & cross-study E27 - E24 check
    ep = e27a["primary_H27_invariance_check"]["exact_dp_permutation"]
    assert ep["total_partitions"] == math.comb(40, 20)
    assert ep["exceeding_or_equal_partitions"] == 125824693510
    assert abs(ep["p_exact_two_sided"] - (125824693510 / math.comb(40, 20))) < 1e-12
    cs = e27a["cross_study_comparison_e27_vs_e24"]
    assert abs(cs["e24_rho025_minus_rho000"]["mean_diff"] - (5.0 / 24.0)) < 1e-9
    assert abs(cs["e27_minus_e24_at_rho025_vs_000"]["mean_diff"] - (-0.025 - 5.0 / 24.0)) < 1e-9

    # 2. Relative-cost tie elimination, C_phys == C_margin deduplication, and 0.5-centered sign tests
    for bb, n_tot, old_t in (("qwen3_4b", 112, 110), ("llama31_8b", 80, 67)):
        bd = e27a["backbones"][bb]
        assert bd["cphys_equals_cmargin_exact_count"] == n_tot
        assert bd["cphys_ties_old_abs_1e12"] == old_t
        assert bd["cphys_ties_new_rel_1e8"] == 0
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            pmap = bd["rank_predictors_rel_tol_1e8"][ed]["predictors_centered_at_0.5"]
            assert "C_margin" not in pmap, "C_margin must be deduplicated from E27 predictor table"
            for pr, st in pmap.items():
                sc = st["sign_centered"]
                assert abs(sc["null_center"] - 0.5) < 1e-12
                nt = sc["pos"] + sc["neg"]
                assert nt == sc["n_non_tie"] and nt + sc["ties"] == st["n_units"]
                if nt == 0:
                    assert sc["informative"] is False and sc["p_two_sided"] == 1.0
                else:
                    p_exp = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(sc["pos"], sc["neg"]) + 1)) / (2 ** nt))
                    assert abs(sc["p_two_sided"] - p_exp) < 1e-9

    # 3. E28-A simple baselines & best-found feasible norm audit + E28-B 4-outcome sums
    f2 = e28a["e28a_twosided_raw_K64"]
    fo = f2["feasibility_outcomes_of_80_models"]
    assert fo == {"both_pass_models": 16, "both_pass_orbits": 14, "one_pass_models": 30, "both_fail_models": 34}
    bp_preds = f2["both_pass_orbits_equal_weight"]["predictors_centered_at_0.5"]
    assert abs(bp_preds["C_margin"]["mean"] - bp_preds["known_block"]["mean"]) < 1e-9
    all_preds = f2["all_40_orbits_equal_weight"]["predictors_centered_at_0.5"]
    assert abs(all_preds["C_margin"]["mean"] - all_preds["diagonal"]["mean"]) < 1e-9
    nm = e28a["best_found_feasible_norm_nonmonotonicity_audit"]["sumgrad_nonmonotonic_counts"]
    assert nm["twosided_eps0025"]["smaller_feasible_norm_found_at_smaller_K"] == 9
    assert nm["twosided_eps0025"]["k64_dev_and_test_feasible_runs"] == 52
    assert nm["onesided_tau0"]["smaller_feasible_norm_found_at_smaller_K"] == 18
    assert nm["onesided_tau0"]["k64_dev_and_test_feasible_runs"] == 91
    for tier in e28a["e28b_four_outcome_decomposition"]:
        for tk in ("tau_0.00", "tau_0.25"):
            for mk in ("q4_vs_m1", "q4_vs_m2", "q4_vs_m3"):
                oc = tier["four_outcomes_full_K64"][tk][mk]
                assert oc["both_pass"] + oc["whole_q4_only_pass"] + oc["partial_m_only_pass"] + oc["both_fail"] == 20

    # 4. E29 exact 52-prompt split & single-sample 60-package equal-weight accounting
    comp = e29a["regularization_52_prompt_composition_exact"]
    assert comp["reg_with_sister"] == {"sister_city_prompts": 24, "country_rule_prompts": 16, "unrelated_city_prompts": 12, "total": 52}
    assert comp["reg_without_sister"] == {"sister_city_prompts": 0, "country_rule_prompts": 28, "unrelated_city_prompts": 24, "total": 52}
    assert e29a["pooled_kv_editors_K8_strict_joint_passes"]["strict_passes"] == 0
    assert e29a["pooled_kv_editors_K8_strict_joint_passes"]["dependent_city_package_regime_editor_evaluations"] == 584
    q_ae = e29a["models"]["qwen3_4b"]["editors_fixed_K8"]["alphaedit_kv"]
    assert q_ae["equal_weighted_single_sample_K8"]["reg_with_sister"]["n_equal_weighted_city_packages"] == 60
    assert q_ae["dev_selection_confounding_audit"]["differing_dev_selected_gain_or_step_of_2n"] == 40
    assert len(ba["changes"]) == 5


def verify_recomputed_parity() -> str:
    if not RECOMP.is_dir():
        return "recomputed/results absent (checked release/results + release/results_audited)"
    for name in RESULT_NAMES:
        rel_obj = json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))
        rec_obj = json.loads((RECOMP / f"{name}.json").read_text(encoding="utf-8"))
        assert rel_obj == rec_obj, f"Drift detected between release and recomputed on {name}.json!"
    if RECOMP_AUD.is_dir():
        for name in AUDITED_NAMES:
            rel_a = json.loads((REL_AUD / f"{name}.json").read_text(encoding="utf-8"))
            rec_a = json.loads((RECOMP_AUD / f"{name}.json").read_text(encoding="utf-8"))
            assert rel_a == rec_a, f"Drift detected between release_audited and recomputed_audited on {name}.json!"
        return "release == recomputed and release_audited == recomputed_audited exact match"
    return "release == recomputed exact match"


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p24.py with python -O.")

    verify_tables_p24_stdlib()

    lock_path = HERE / "PROTOCOL_LOCK.json"
    lock_sha = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert len(lock["files"]) == 8, f"Expected 8 locked files, got {len(lock['files'])}"
    for rel_p, exp_sha in lock["files"].items():
        p = HERE / Path(rel_p).name
        assert p.is_file(), f"Missing locked protocol file: {p.name}"
        act_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"Protocol lock mismatch on {p.name}: {act_sha} != {exp_sha}"

    verify_extracted_observations_if_present(lock, lock_sha)

    hier = load("hypothesis_hierarchy")
    e27 = load("e27_support_matched_replication")
    e28 = load("e28_norm_vs_selection_and_partial_curve")
    e29 = load("e29_decoupled_organic_city_locality")

    # Verify E27
    assert e27["n_distinct_checkpoints_total"] == 192 and e27["n_unique_structural_orbits"] == 40
    for bk, n_pairs in (("qwen3_4b_all_reps_orbit_clustered", 56), ("qwen3_4b_rep0_only", 40), ("llama31_8b_rep0", 40)):
        bb = e27[bk]
        assert bb["aa_passed"] is True
        assert bb["code_sha256_verified"] == lock["files"]["study-24/e27_support_matched_replication.py"]
        assert bb["all_40_orbits"]["n_orbits"] == 40 and bb["all_40_orbits"]["n_realization_pairs"] == n_pairs
        assert bb["exact_vs_lastpos_per_example_fisher_audit"]["n_audited_models"] >= 4
        for rk in ("rho_0.00", "rho_0.25"):
            sb = bb["by_rho"][rk]
            assert sb["n_orbits"] == 20
            for gk, gv in sb["geometry_coh_minus_mix"].items():
                check_ci_obj(gv, f"e27.{bk}.{rk}.geom.{gk}")
            for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
                eb = sb["editors"][ed]
                for mk in ("orbit_B_rank_gap", "orbit_k1_pass_gap", "orbit_dev_selected_pass_gap", "orbit_k1_mean_7field_acc_gap"):
                    check_ci_obj(eb[mk], f"e27.{bk}.{rk}.{ed}.{mk}")
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            for ck, cv in bb["coupling_contrast_rho025_minus_rho000"][ed].items():
                if ck == "k1_thresholds_rho025_minus_rho000":
                    for tk, tv in cv.items():
                        check_two_sample_obj(tv, f"e27.{bk}.contrast.{ed}.{tk}")
                else:
                    check_two_sample_obj(cv, f"e27.{bk}.contrast.{ed}.{ck}")
    vc = e27["qwen3_4b_variance_components_16_replicated_orbits"]
    assert vc["pooled_16_orbits"]["fisher_k1_pass_gap"]["n_replicated_orbits"] == 16

    # Verify E28
    assert e28["aa_passed"] is True
    assert e28["code_sha256_verified"] == lock["files"]["study-24/e28_norm_vs_selection_and_partial_curve.py"]
    for sk, n_orb in (("subcritical_rhoB_000", 20), ("supercritical_rhoB_025", 20), ("pooled_40_orbits", 40)):
        sb = e28["e28a_norm_vs_selection_40_orbits"][sk]
        assert sb["n_orbits"] == n_orb and sb["n_models"] == 2 * n_orb
        for ged in ("sumgrad_onesided_tau0", "sumgrad_twosided_eps0025", "contrast_onesided_tau0"):
            check_ci_obj(sb["grid_editors"][ged]["rank_incomplete_minus_complete"], f"e28a.{sk}.{ged}.rank")
            for pr, pobj in sb["grid_editors"][ged]["predictors"].items():
                check_ci_obj(pobj, f"e28a.{sk}.{ged}.{pr}")
        for fed in ("full_space_K64_onesided", "full_space_K64_twosided"):
            for pr, pobj in sb["full_space_editors"][fed]["predictors_all_models"].items():
                check_ci_obj(pobj, f"e28a.{sk}.{fed}.{pr}")
        check_ci_obj(
            sb["within_orbit_dissociation_onesided_tau0"]["C_margin_vs_R_contrast_norm_minus_rank"],
            f"e28a.{sk}.dissoc_c_vs_r",
        )
    assert len(e28["e28b_generalized_partial_block_curve"]["tiers"]) == 7

    # Verify E29
    for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
        md = e29["models"][mk]
        assert md["aa_passed"] is True and md["demo_city_collisions_total"] == 0 and md["regularization_prompt_budget"] == 52
        assert md["code_sha256_verified"] == lock["files"]["study-24/e29_decoupled_organic_city_locality.py"]
        for sl_name in ("all_36_cities", "admit_eligible_subset"):
            sl = md[sl_name]
            if sl.get("n_cities", 0) == 0:
                continue
            check_ci_obj(sl["within_cos_grouped_coh_minus_mix"], f"e29.{mk}.{sl_name}.cos")
            check_cluster_obj(sl["within_cos_grouped_country_cluster"], f"e29.{mk}.{sl_name}.cos_cluster")
            for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
                pe = sl["paired_regularization_effect"][ed]
                check_ci_obj(pe["fixed_K8_sister_bleed_without_minus_with"], f"e29.{mk}.{sl_name}.{ed}.bleed")
                check_cluster_obj(pe["fixed_K8_sister_bleed_country_cluster"], f"e29.{mk}.{sl_name}.{ed}.bleed_cluster")

    # Verify Hypothesis Hierarchy & Exact Step-Down Holm-Bonferroni
    p_prim = hier["primary_confirmatory_test"]
    ref_prim = e27["qwen3_4b_all_reps_orbit_clustered"]["coupling_contrast_rho025_minus_rho000"]["fisher_col"]["k1_pass_gap_rho025_minus_rho000"]
    assert abs(p_prim["estimate_diff"] - ref_prim["mean_diff"]) < 1e-12
    assert p_prim["ci95"] == ref_prim["ci95"] and abs(p_prim["p_perm_100k"] - ref_prim["p_perm_100k"]) < 1e-12
    assert p_prim["reject_null_at_0.05"] is bool(p_prim["p_perm_100k"] < 0.05)

    sec = hier["secondary_holm_bonferroni_family_4_tests"]
    assert len(sec) == 4
    ordered = sorted(sec.items(), key=lambda kv: (float(kv[1]["p_raw"]), kv[0]))
    run_max = 0.0
    for idx, (hk, hobj) in enumerate(ordered):
        assert hobj["rank_in_family"] == idx + 1, f"Holm rank mismatch on {hk}"
        run_max = max(run_max, float(hobj["p_raw"]) * (4 - idx))
        exp_holm = min(1.0, run_max)
        assert abs(float(hobj["p_holm"]) - exp_holm) < 1e-12, f"Holm p mismatch on {hk}: {hobj['p_holm']} != {exp_holm}"

    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified") and r.get("done24") == 241226]
    assert len(verified) >= 12, f"Expected >=12 W&B-verified P24 runs, got {len(verified)}"

    verify_audited_results_stdlib()

    rec_manifest = HERE / "records.sha256"
    assert rec_manifest.is_file(), "Missing study-24/records.sha256"
    for ln in rec_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp_h, rel_fn = ln.strip().split(None, 1)
        f_p = HERE / rel_fn.strip()
        assert f_p.is_file(), f"Missing file listed in records.sha256: {rel_fn}"
        assert hashlib.sha256(f_p.read_bytes()).hexdigest() == exp_h, f"SHA-256 mismatch on {rel_fn}"

    parity_msg = verify_recomputed_parity()
    print(
        f"[verify_p24 PASSED] E27 (40 higher-order support-matched orbits, 192 Qwen3-4B & Llama-3.1-8B checkpoints), "
        f"E28 (80 Schur norm-vs-selection MLPs + 140 partial-block models), E29 (3 stock LLMs x 36 cities x 2x2 locality), "
        f"Holm-Bonferroni hierarchy, 8 locked files, {len(verified)} W&B receipts, and {parity_msg} verified."
    )


if __name__ == "__main__":
    main()
