"""Standalone Python 3 standard-library verifier for Series P25 (kross-cdt25-20261227: E30, E31, E32, E33).

Runs with `python3 -I -S verify_p25.py` — no PyTorch, NumPy, SciPy, network, or model weights required.
Verifies:
  1. Pre-run `PROTOCOL_LOCK.json` SHA-256 digests across all 8 locked Series P25 files (and exact runtime
     `code_sha256` across extracted observation files when `observations/` is unpacked).
  2. Universal rational Farkas dual certificates (`rho_bit <= 1/3` and `rho_bit <= 12/25 = 0.48` for any N_ent >= 1)
     and algebraic invariants of `tables_p25.json` (`64` fresh E30/E31 orbits + `42` actual-rho_A=0.25 Schur E32 orbits,
     `0` overlap with `study-24/tables_p24.json`) via `verify_p25_plan`.
  3. Confirmatory hierarchy (`hypothesis_hierarchy.json`): exact primary test `H33_primary` parity and independent
     stdlib recomputation of the 4-test step-down Holm-Bonferroni adjusted p-values (`H_sec_1..4`) plus exact DP
     two-sample permutation p-value on `H_sec_4` (`E32` 20-vs-20 Schur sign-flip).
  4. E30 (`0` artificial `C_phys` / `C_phys_sub` ties at `rtol=1e-8`, `0.5`-centered predictor sign tests across
     `Qwen3-4B` and `Llama-3.1-8B`), E31 (4-mode causal column interventions `own/shared/swapped/random_layer_matched`),
     E32 (`verified_actual_rho_A == 0.25`, `0` non-monotone `dev`-feasible norm violations across 80 MLPs), and E33
     (crossed `2x2` `reg x dev_gate` tables, 14-point gain curves, and matched-target-accuracy locality comparisons).
  5. Online W&B receipts (`runs.json`, 18 runs with `done25 == 251227`), `records.sha256`, pure-English hygiene,
     and byte-for-byte `release == recomputed` parity when `recomputed/results` is present.
"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_p25_plan
REPO = HERE.parent
REL = HERE / "release" / "results"
RECOMP = HERE / "recomputed" / "results"
RESULT_NAMES = (
    "hypothesis_hierarchy",
    "e30_prospective_subspace_cost",
    "e31_interventional_coordinate_selection",
    "e32_verified_schur_rhoA025",
    "e33_crossed_locality_and_gain_curve",
    "runs",
)


def load(name: str) -> dict:
    p = REL / f"{name}.json"
    assert p.is_file(), f"Missing P25 release result file: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def check_centered_stat(obj: dict, label: str, expected_center: float | None = None) -> None:
    vals = obj["per_unit"]
    n = int(obj["n_units"])
    assert len(vals) == n and n >= 1, f"{label}: length mismatch {len(vals)} != {n}"
    m_calc = sum(vals) / n
    assert abs(m_calc - float(obj["mean"])) < 1e-5, f"{label}: mean mismatch {m_calc} vs {obj['mean']}"
    lo, hi = float(obj["ci95"][0]), float(obj["ci95"][1])
    mn, mx = min(vals), max(vals)
    assert mn - 1e-5 <= lo <= m_calc + 1e-5 and m_calc - 1e-5 <= hi <= mx + 1e-5, (
        f"{label}: CI [{lo}, {hi}] inconsistent with mean {m_calc}"
    )
    sc = obj["sign_centered"]
    nc = float(sc["null_center"])
    if expected_center is not None:
        assert abs(nc - expected_center) < 1e-12, f"{label}: null_center {nc} != {expected_center}"
    diffs = [v - nc for v in vals]
    pos = sum(1 for d in diffs if d > 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    ties = n - pos - neg
    assert pos == sc["pos"] and neg == sc["neg"] and ties == sc["ties"], f"{label}: sign counts mismatch"
    nt = pos + neg
    assert nt == sc["n_non_tie"]
    if nt == 0:
        assert sc["informative"] is False and abs(float(sc["p_two_sided"]) - 1.0) < 1e-12
    else:
        assert sc["informative"] is True
        p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt))
        assert abs(p2 - float(sc["p_two_sided"])) < 1e-6, f"{label}: binomial p mismatch {p2} vs {sc['p_two_sided']}"
    if "p_signflip_perm_100k" in sc and sc["p_signflip_perm_100k"] is not None:
        ps = float(sc["p_signflip_perm_100k"])
        assert 0.0 < ps <= 1.0, f"{label}: invalid signflip perm p {ps}"


def exact_two_sample_dp_p(hi_vals: list[float], lo_vals: list[float], scale_int: int) -> float:
    pooled = [int(round(v * scale_int)) for v in (hi_vals + lo_vals)]
    assert all(abs(p / scale_int - v) < 1e-9 for p, v in zip(pooled, hi_vals + lo_vals))
    n_hi = len(hi_vals)
    n_tot = len(pooled)
    tot_sum = sum(pooled)
    obs_num = abs(n_tot * sum(pooled[:n_hi]) - n_hi * tot_sum)
    dp: dict[int, dict[int, int]] = {0: {0: 1}}
    for x in pooled:
        new_dp: dict[int, dict[int, int]] = {k: dict(m) for k, m in dp.items()}
        for k, mp in dp.items():
            if k + 1 <= n_hi:
                tgt = new_dp.setdefault(k + 1, defaultdict(int))
                for s_prev, cnt in mp.items():
                    tgt[s_prev + x] = tgt.get(s_prev + x, 0) + cnt
        dp = new_dp
    total_parts = math.comb(n_tot, n_hi)
    assert sum(dp[n_hi].values()) == total_parts
    ge = sum(cnt for s_hi, cnt in dp[n_hi].items() if abs(n_tot * s_hi - n_hi * tot_sum) >= obs_num)
    return ge / total_parts


def verify_extracted_observations_if_present(lock: dict) -> None:
    obs = HERE / "observations"
    if not obs.is_dir():
        return
    checks = (
        ("e30_e31_main", "e30_*_main_*.json", 120, lock["files"]["study-25/e30_e31_subspace_and_coordinate_intervention.py"]),
        ("e30_e31_main", "e31_*_main_*.json", 80, lock["files"]["study-25/e30_e31_subspace_and_coordinate_intervention.py"]),
        ("e32_main", "e32_main_*.json", 40, lock["files"]["study-25/e32_verified_schur_norm_vs_selection.py"]),
        ("e33_main", "e33_*_main_*.json", 108, lock["files"]["study-25/e33_crossed_locality_and_gain_curve.py"]),
    )
    for sub, pat, exp_cnt, exp_sha in checks:
        files = sorted((obs / sub).glob(pat))
        assert len(files) == exp_cnt, f"Expected {exp_cnt} files in {sub}/{pat}, got {len(files)}"
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            assert d["code_sha256"] == exp_sha, f"code_sha256 mismatch in {f.name}"


def verify_records_sha256() -> int:
    manifest = HERE / "records.sha256"
    assert manifest.is_file(), f"Missing {manifest}"
    checked = 0
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        exp_sha, rel = ln.split(None, 1)
        rel = rel.lstrip("*")
        target = HERE / rel
        assert target.is_file(), f"Missing file listed in records.sha256: {target}"
        act_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"records.sha256 mismatch on {rel}: {act_sha} != {exp_sha}"
        checked += 1
    assert checked >= 7
    return checked


def verify_recomputed_parity() -> str:
    if not RECOMP.is_dir():
        return "release verified"
    for name in RESULT_NAMES:
        if name == "runs" and not (RECOMP / "runs.json").is_file():
            continue
        b_rel = (REL / f"{name}.json").read_bytes()
        b_rec = (RECOMP / f"{name}.json").read_bytes()
        assert b_rel == b_rec, f"release vs recomputed byte mismatch on {name}.json"
    return "release == recomputed byte-identical"


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p25.py with python -O.")

    # 1. Pre-flight universal Farkas certificates, orbit tables, and PROTOCOL_LOCK
    verify_p25_plan.verify_farkas_stdlib()
    verify_p25_plan.verify_tables_p25_stdlib()
    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    assert len(lock["files"]) == 8
    for rel_p, exp_sha in lock["files"].items():
        act_sha = hashlib.sha256((REPO / rel_p).read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"PROTOCOL_LOCK mismatch on {rel_p}: {act_sha} != {exp_sha}"
    verify_extracted_observations_if_present(lock)

    # 2. Load release JSONs
    hier = load("hypothesis_hierarchy")
    e30 = load("e30_prospective_subspace_cost")
    e31 = load("e31_interventional_coordinate_selection")
    e32 = load("e32_verified_schur_rhoA025")
    e33 = load("e33_crossed_locality_and_gain_curve")
    runs = load("runs")

    # 3. Verify E30 (60 fresh orbits/backbone = 240 distinct checkpoints, 0 relative ties)
    assert e30["n_unique_fresh_orbits_per_backbone"] == 60
    assert e30["n_distinct_checkpoints_total"] == 240
    assert e30["zero_overlap_with_p24"] is True
    for bb in ("qwen3_4b", "llama31_8b"):
        bd = e30["backbones"][bb]
        assert bd["aa_passed"] is True
        a60 = bd["all_60_orbits"]
        assert a60["n_orbits_total"] == 60 and a60["n_models_total"] == 120
        assert a60["cphys_full_rel_ties_1e8"] == 0 and a60["cphys_sub_K1_rel_ties_1e8"] == 0
        check_centered_stat(a60["orbit_fisher_k1_pass_gap"], f"E30:{bb}:k1_gap", 0.0)
        for sec_k in ("primary_fixed_K1_all_valid_orbits", "dev_min_norm_grid_all_valid_orbits", "carryover_rank_all_valid_orbits"):
            sec = a60[sec_k]
            for pr, st in sec["accuracies_centered_at_0.5"].items():
                check_centered_stat(st, f"E30:{bb}:{sec_k}:{pr}", 0.5)
            for ck, st in sec["paired_contrasts"].items():
                check_centered_stat(st, f"E30:{bb}:{sec_k}:{ck}", 0.0)

    # 4. Verify E31 (40 fresh orbits/backbone = 160 checkpoints, 4-mode causal column interventions)
    assert e31["n_unique_orbits_per_backbone"] == 40
    assert e31["n_distinct_checkpoints_total"] == 160
    for bb in ("qwen3_4b", "llama31_8b"):
        for kt in ("K_1", "K_2", "K_4"):
            ks = e31["backbones"][bb][kt]
            assert ks["n_valid_orbits"] >= 1
            check_centered_stat(ks["estimand_A_causal_divergence_drop_own_minus_shared"], f"E31:{bb}:{kt}:estA", 0.0)
            check_centered_stat(ks["estimand_B_own_minus_swapped_target_pass"], f"E31:{bb}:{kt}:estB_sw", 0.0)
            check_centered_stat(ks["estimand_B_own_minus_random_layer_matched_target_pass"], f"E31:{bb}:{kt}:estB_rn", 0.0)
            cc = ks["estimand_A_conditioned_on_own_column_coincidence"]
            assert cc["own_selected_different_cols"]["n_models"] + cc["own_selected_same_cols"]["n_models"] <= 80

    # 5. Verify E32 (40 pre-verified actual-rho_A=0.25 Schur orbits = 80 MLPs, 0 non-monotone dev norms, exact DP p)
    assert e32["n_unique_schur_orbits"] == 40 and e32["n_models_total"] == 80
    assert abs(float(e32["verified_actual_rho_A"]) - 0.25) < 1e-12
    assert abs(float(e32["rho_crit"]) - 0.15625) < 1e-12
    assert e32["aa_passed"] is True
    for suite_k in ("two_sided_zero_drift_eps0025", "one_sided_tau0"):
        st = e32[suite_k]["all_40_orbits"]
        assert st["nonmonotone_dev_norm_violations"] == 0
        fb = st["feasibility_breakdown"]
        assert fb["both_pass_models"] + fb["one_pass_models"] + fb["both_fail_models"] == 80
        for pr, pstat in st["all_orbits_predictors_centered_at_0.5"].items():
            check_centered_stat(pstat, f"E32:{suite_k}:all:{pr}", 0.5)
    tw_b0 = e32["two_sided_zero_drift_eps0025"]["rho_B_0.00_below_crit_20_orbits"]["incomplete_3of4_norm_preference_all_orbits"]
    tw_b25 = e32["two_sided_zero_drift_eps0025"]["rho_B_0.25_above_crit_20_orbits"]["incomplete_3of4_norm_preference_all_orbits"]
    sf = e32["two_sided_zero_drift_eps0025"]["schur_signflip_contrast_rhoB025_minus_rhoB000"]
    assert abs((tw_b25["mean"] - tw_b0["mean"]) - sf["mean_diff"]) < 1e-6
    p_dp = exact_two_sample_dp_p(tw_b25["per_unit"], tw_b0["per_unit"], scale_int=2)
    assert abs(p_dp - float(sf["p_exact_two_sided"])) < 1e-9

    # 6. Verify E33 (3 stock LLMs, 36 cities each, crossed 2x2 + 14-point gain curves + matched-target-accuracy)
    for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
        md = e33[mk]
        assert md["aa_passed"] is True and md["n_cities_total"] == 36
        n_adm = int(md["n_admit_eligible_cities"])
        assert 1 <= n_adm <= 36
        for ed in ("alphaedit_kv", "memit_kv", "fisher_col"):
            cr = md["crossed_2x2_reg_by_dev_gate_K8"][ed]
            assert len(cr["cells_equal_package_weight"]) == 4
            check_centered_stat(cr["pure_reg_bleed_drop_at_dev_loose"]["city_level"], f"E33:{mk}:{ed}:loose", 0.0)
            check_centered_stat(cr["pure_reg_bleed_drop_at_dev_strict"]["city_level"], f"E33:{mk}:{ed}:strict", 0.0)
        for ed in ("alphaedit_kv", "memit_kv"):
            assert len(md["gain_attenuation_curves_14pt_K8"][ed]["reg_with_sister"]) == 14
            assert len(md["gain_attenuation_curves_14pt_K8"][ed]["reg_without_sister"]) == 14
            ma = md["matched_target_accuracy_comparisons_K8"][ed]
            assert ma["n_admit_cities"] == n_adm and ma["n_city_packages"] == 2 * n_adm
            check_centered_stat(ma["bleed_reduction_attenuated_unreg_minus_with_sister_city_level"], f"E33:{mk}:{ed}:matched_bleed", 0.0)
            check_centered_stat(ma["bleed_reduction_country_clustered"]["country_equal_stat"], f"E33:{mk}:{ed}:matched_country", 0.0)

    # 7. Verify confirmatory hierarchy & independent step-down Holm-Bonferroni recomputation
    prim = hier["primary_hypothesis"]
    h33_ref = e33["qwen3_4b"]["matched_target_accuracy_comparisons_K8"]["alphaedit_kv"]["bleed_reduction_attenuated_unreg_minus_with_sister_city_level"]
    assert prim["id"] == "H33_primary" and prim["n_units"] == h33_ref["n_units"] == 30
    assert abs(float(prim["estimate_mean_diff"]) - float(h33_ref["mean"])) < 1e-6
    assert abs(float(prim["p_signflip_perm_100k"]) - float(h33_ref["sign_centered"]["p_signflip_perm_100k"])) < 1e-7
    assert prim["rejected_null_at_0.05"] == (float(prim["p_signflip_perm_100k"]) < 0.05)

    sec_tests = hier["secondary_family_holm_bonferroni"]["tests"]
    assert len(sec_tests) == 4
    ordered = sorted(((k, float(v["p_raw"])) for k, v in sec_tests.items()), key=lambda kv: (kv[1], kv[0]))
    running = 0.0
    for idx, (k, p_raw) in enumerate(ordered):
        adj = min(1.0, (4 - idx) * p_raw)
        running = max(running, adj)
        assert sec_tests[k]["rank_in_family"] == idx + 1
        assert abs(float(sec_tests[k]["p_holm"]) - running) < 1e-7
        assert sec_tests[k]["rejected_null_holm_0.05"] == (running < 0.05)
    assert abs(float(sec_tests["H_sec_4_E32_schur_rhoA025_twosided_signflip"]["p_exact_dp"]) - p_dp) < 1e-7

    # 8. Verify 18 online W&B runs, records.sha256, pure-English hygiene, and release==recomputed parity
    vruns = runs["verified_runs"]
    assert runs["n_verified_runs"] == len(vruns) == 18, f"Expected 18 verified W&B runs, got {len(vruns)}"
    assert len({r["run_id"] for r in vruns}) == 18
    assert all(int(r["done25"]) == 251227 for r in vruns)
    n_sha = verify_records_sha256()
    parity_msg = verify_recomputed_parity()

    cyr_re = re.compile(r"[\u0400-\u04FF]")
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".md", ".json", ".sh", ".sha256"):
            assert not cyr_re.search(p.read_text(encoding="utf-8")), f"Cyrillic detected in {p}"

    print(
        f"[verify_p25 PASSED] Series P25 (E30..E33, H33_primary={100*prim['estimate_mean_diff']:+.2f} pp, "
        f"E32 Schur p_exact={p_dp:.6f}, 18 W&B runs, {n_sha} SHA-256 records, {parity_msg})."
    )


if __name__ == "__main__":
    main()
