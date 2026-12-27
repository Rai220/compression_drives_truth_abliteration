"""Pre-locked primary, TOST equivalence, & Holm-Bonferroni secondary statistical aggregator
for Series P26 (E34, E35, E36, E37).

Locked in `study-26/PROTOCOL_LOCK.json` and pushed to `origin/main` PRIOR to launching any `main` GPU run.

Confirmatory Hierarchy (`results/hypothesis_hierarchy.json`):
  - Primary (`alpha = 0.05`):
      * `H34_primary` (E34 Qwen3-4B Fisher K=1, 24 fresh orbits): Paired difference in `dev -> test` causal
        edit pass rate on `A_1` using columns transferred from `Same-Name-Diff-Bio` (`A_1` in `W_orth`) minus
        `Co-Trained-Alias` (`A_2` in `W_main`, sharing `A_1`'s exact 7-attribute biography).
  - Secondary family (4 tests, step-down Holm-Bonferroni at `alpha = 0.05`):
      * `H_sec_1` (E34 Qwen3-4B Fisher K=1, 24 orbits): Final-subword mechanism contrast — paired difference in
        causal edit pass rate on `A_1` using `Same-Final-Subword-Diff-Bio` (`B_tok` in `W_lasttok`) minus
        `Disjoint-Name-Diff-Bio` (`C_disj` in `W_disj`).
      * `H_sec_2` (E35 Qwen3-4B Fisher K=1, 24 vs. 24 fixed-`N_ent=32`, `672`-step, `(0,2,6), n3=6` orbits):
        Unconfounded exact shifted-permutation TOST equivalence test of the coherent-minus-mixed K=1 pass-rate
        gap contrast `rho_bit=0.25 minus rho_bit=0.00` within pre-registered equivalence margin `[-0.20, +0.20]`.
      * `H_sec_3` (E36 20x7 SubwordSchurNet20, `actual_rho_A == 0.40 > rho_B in {0.00, 0.20}` strictly in both
        tiers, 30 orbits = 120 models): Pure `both_pass` continuous squared-L2 norm incomplete-block preference sign-flip
        contrast across `rho_crit = 0.160000` (`exact DP two-sample permutation p-value`).
      * `H_sec_4` (E37 Qwen3-4B AlphaEdit K=8, sealed-admit cities, symmetric 2-fold sister split):
        Out-of-regularization Held-Out Sister City (`S_held`, 0 keys in regularization or `dev`) full exact-word
        donor-bleed reduction of `with_sister1_52` vs. prospectively `dev`-calibrated `base_nosister_40`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "study-25") not in sys.path:
    sys.path.insert(0, str(REPO / "study-25"))

import analyze25 as a25

BOOT_SEED_26 = 20262601
N_BOOT = 20000
TOST_MARGIN_DEFAULT = 0.20


def exact_shifted_tost_dp(
    vals_hi_iter,
    vals_lo_iter,
    eq_margin: float = TOST_MARGIN_DEFAULT,
    scale_int: int = 20,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Exact finite-sample shifted-null DP permutation TOST equivalence test + 90% and 95% bootstrap CIs.

    Tests:
      H_{0,low}:  mu_hi - mu_lo <= -eq_margin  (rejected at alpha=0.05 if p_lower < 0.05)
      H_{0,high}: mu_hi - mu_lo >= +eq_margin  (rejected at alpha=0.05 if p_upper < 0.05)
      p_tost = max(p_lower, p_upper).
    """
    hi = [float(x) for x in vals_hi_iter]
    lo = [float(x) for x in vals_lo_iter]
    na, nb = len(hi), len(lo)
    assert na >= 1 and nb >= 1
    ntot = na + nb
    obs_diff = float(mean(hi) - mean(lo))

    rng_a = np.random.Generator(np.random.PCG64(BOOT_SEED_26 + seed_offset))
    rng_b = np.random.Generator(np.random.PCG64(BOOT_SEED_26 + 10000 + seed_offset))
    arr_a = np.asarray(hi, dtype=np.float64)
    arr_b = np.asarray(lo, dtype=np.float64)
    b_diffs = arr_a[rng_a.integers(0, na, size=(N_BOOT, na), dtype=np.int32)].mean(axis=1) - arr_b[
        rng_b.integers(0, nb, size=(N_BOOT, nb), dtype=np.int32)
    ].mean(axis=1)
    q025, q050, q950, q975 = np.quantile(b_diffs, [0.025, 0.050, 0.950, 0.975]).tolist()

    def one_sided_dp(shift_on_hi: float, tail: str) -> float:
        # Under H0: mu_hi - mu_lo = -shift_on_hi, `(hi_i + shift_on_hi)` and `lo_j` share a common mean!
        shifted_hi = [int(round((x + shift_on_hi) * scale_int)) for x in hi]
        unshifted_lo = [int(round(x * scale_int)) for x in lo]
        assert all(abs(s / float(scale_int) - (x + shift_on_hi)) <= 1e-9 for s, x in zip(shifted_hi, hi))
        assert all(abs(s / float(scale_int) - x) <= 1e-9 for s, x in zip(unshifted_lo, lo))
        pooled = shifted_hi + unshifted_lo
        tot_sum = sum(pooled)
        obs_hi_sum = sum(shifted_hi)
        # Note: (s_hi / na) - ((tot_sum - s_hi) / nb) = (ntot * s_hi - na * tot_sum) / (na * nb)
        obs_stat_num = ntot * obs_hi_sum - na * tot_sum
        dp: dict[int, dict[int, int]] = {0: {0: 1}}
        for val in pooled:
            ndp = {k: dict(m) for k, m in dp.items()}
            for k, mp in dp.items():
                if k + 1 <= na:
                    tgt = ndp.setdefault(k + 1, defaultdict(int))
                    for sp, cnt in mp.items():
                        tgt[sp + val] = tgt.get(sp + val, 0) + cnt
            dp = ndp
        tot_ways = math.comb(ntot, na)
        if tail == "ge":
            ways = sum(cnt for s_hi, cnt in dp[na].items() if (ntot * s_hi - na * tot_sum) >= obs_stat_num)
        else:
            ways = sum(cnt for s_hi, cnt in dp[na].items() if (ntot * s_hi - na * tot_sum) <= obs_stat_num)
        return float(ways / tot_ways)

    p_lower = one_sided_dp(+eq_margin, "ge")
    p_upper = one_sided_dp(-eq_margin, "le")
    p_tost = max(p_lower, p_upper)
    two_sided = a25.two_sample_orbit_contrast(hi, lo, seed_offset=8000 + seed_offset, exact_scale_int=2)

    return {
        "n_hi": na,
        "n_lo": nb,
        "mean_hi": round(float(mean(hi)), 6),
        "mean_lo": round(float(mean(lo)), 6),
        "mean_diff": round(obs_diff, 6),
        "equivalence_margin": float(eq_margin),
        "ci90_tost": [round(float(q050), 6), round(float(q950), 6)],
        "ci95": [round(float(q025), 6), round(float(q975), 6)],
        "p_one_sided_above_minus_margin": round(p_lower, 8),
        "p_one_sided_below_plus_margin": round(p_upper, 8),
        "p_tost_exact": round(p_tost, 8),
        "equivalent_at_0.05": bool(p_tost < 0.05),
        "two_sided_difference_test": two_sided,
        "per_unit_hi": hi,
        "per_unit_lo": lo,
    }


def summarize_e34(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_sha = lock_obj["files"]["study-26/e34_name_vs_entity_column_pinning.py"]
    out_bb = {}
    sources = (
        "own",
        "same_name_diff_bio",
        "same_final_subword_diff_bio",
        "cotrained_alias_same_bio",
        "disjoint_name_diff_bio",
        "random_layer_matched",
    )
    ov_sources = (
        "same_name_diff_bio",
        "same_final_subword_diff_bio",
        "cotrained_alias_same_bio",
        "disjoint_name_diff_bio",
    )

    for bi, bb in enumerate(("qwen3_4b", "llama31_8b")):
        aa = json.loads((obs_dir / "e34_dev" / f"e34_{bb}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True and aa["code_sha256"] == exp_sha
        files = sorted((obs_dir / "e34_main").glob(f"e34_{bb}_main_*.json"))
        assert len(files) == 24, f"Expected 24 E34 files for {bb}, got {len(files)}"
        recs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in files], key=lambda r: r["orbit_uid"])
        for r in recs:
            assert r["code_sha256"] == exp_sha

        valid_recs = [r for r in recs if bool(r["base"]["valid"])]

        # 1) Unordered column-set overlap at K in {1, 2, 4}
        overlap_summary: dict[str, Any] = {}
        for k_tag in ("K_1", "K_2", "K_4"):
            ov_k = {}
            for isrc, src in enumerate(ov_sources):
                eq_vals, hit_vals, jac_vals = [], [], []
                for r in valid_recs:
                    ov_r = r["column_set_overlap"][k_tag][src]
                    eq_vals.append(0.5 * (int(ov_r["P"]["exact_set_equal"]) + int(ov_r["Q"]["exact_set_equal"])))
                    hit_vals.append(0.5 * (int(ov_r["P"]["nonempty_intersection"]) + int(ov_r["Q"]["nonempty_intersection"])))
                    jac_vals.append(0.5 * (float(ov_r["P"]["jaccard"]) + float(ov_r["Q"]["jaccard"])))
                ov_k[src] = {
                    "exact_set_equal_rate": round(float(mean(eq_vals)), 6),
                    "nonempty_intersection_rate": round(float(mean(hit_vals)), 6),
                    "jaccard_stat": a25.centered_orbit_stat(jac_vals, null_center=0.0, seed_offset=8100 + 200 * bi + 10 * isrc, with_signflip_perm=False),
                }
            overlap_summary[k_tag] = ov_k

        # 2) Causal column-transfer pass rates at K in {1, 2} + pre-registered contrasts
        by_k_pass: dict[str, Any] = {}
        for ik, k_tag in enumerate(("K_1", "K_2")):
            pass_by_src: dict[str, list[float]] = {s: [] for s in sources}
            alias_flip_on_own_pass: list[float] = []
            alias_old_on_own_pass: list[float] = []
            alias_pres_on_own_pass: list[float] = []

            for r in valid_recs:
                ib = r["interventions_by_budget"][k_tag]
                for s in ("own", "same_name_diff_bio", "same_final_subword_diff_bio", "cotrained_alias_same_bio", "disjoint_name_diff_bio"):
                    pass_by_src[s].append(0.5 * (int(bool(ib[s]["P"]["success"])) + int(bool(ib[s]["Q"]["success"]))))
                rnd_p = [
                    0.5 * (int(bool(dr["P"]["success"])) + int(bool(dr["Q"]["success"])))
                    for dr in ib["random_layer_matched_draws"]
                ]
                pass_by_src["random_layer_matched"].append(mean(rnd_p))

                fl_l, ol_l, pr_l = [], [], []
                for mk in ("P", "Q"):
                    if bool(ib["own"][mk]["success"]) and "alias_propagation" in ib["own"][mk]:
                        ap = ib["own"][mk]["alias_propagation"]
                        fl_l.append(float(ap["alias_A2_edited3_flip_acc"]))
                        ol_l.append(float(ap["alias_A2_edited3_old_retained_acc"]))
                        pr_l.append(float(ap["alias_A2_preserved4_acc"]))
                if fl_l:
                    alias_flip_on_own_pass.append(mean(fl_l))
                    alias_old_on_own_pass.append(mean(ol_l))
                    alias_pres_on_own_pass.append(mean(pr_l))

            sb = 8500 + 300 * bi + 80 * ik
            by_k_pass[k_tag] = {
                "n_valid_orbits": len(valid_recs),
                "pass_rate_by_column_source": {
                    s: a25.centered_orbit_stat(pass_by_src[s], null_center=0.0, seed_offset=sb + i, with_signflip_perm=False)
                    for i, s in enumerate(sources)
                },
                "contrasts": {
                    "same_name_diff_bio_minus_cotrained_alias_same_bio": a25.centered_orbit_stat(
                        [a - b for a, b in zip(pass_by_src["same_name_diff_bio"], pass_by_src["cotrained_alias_same_bio"])],
                        null_center=0.0,
                        seed_offset=sb + 20,
                    ),
                    "same_final_subword_diff_bio_minus_disjoint_name_diff_bio": a25.centered_orbit_stat(
                        [a - b for a, b in zip(pass_by_src["same_final_subword_diff_bio"], pass_by_src["disjoint_name_diff_bio"])],
                        null_center=0.0,
                        seed_offset=sb + 25,
                    ),
                    "same_name_diff_bio_minus_same_final_subword_diff_bio": a25.centered_orbit_stat(
                        [a - b for a, b in zip(pass_by_src["same_name_diff_bio"], pass_by_src["same_final_subword_diff_bio"])],
                        null_center=0.0,
                        seed_offset=sb + 30,
                    ),
                    "cotrained_alias_same_bio_minus_disjoint_name_diff_bio": a25.centered_orbit_stat(
                        [a - b for a, b in zip(pass_by_src["cotrained_alias_same_bio"], pass_by_src["disjoint_name_diff_bio"])],
                        null_center=0.0,
                        seed_offset=sb + 35,
                    ),
                    "own_minus_same_name_diff_bio": a25.centered_orbit_stat(
                        [a - b for a, b in zip(pass_by_src["own"], pass_by_src["same_name_diff_bio"])],
                        null_center=0.0,
                        seed_offset=sb + 40,
                    ),
                    "own_minus_random_layer_matched": a25.centered_orbit_stat(
                        [a - b for a, b in zip(pass_by_src["own"], pass_by_src["random_layer_matched"])],
                        null_center=0.0,
                        seed_offset=sb + 45,
                    ),
                },
                "cross_alias_propagation_when_own_A1_edit_passes": {
                    "n_orbits_with_own_pass": len(alias_flip_on_own_pass),
                    "alias_A2_edited3_flip_acc_mean": round(float(mean(alias_flip_on_own_pass)), 6) if alias_flip_on_own_pass else None,
                    "alias_A2_edited3_old_retained_acc_mean": round(float(mean(alias_old_on_own_pass)), 6) if alias_old_on_own_pass else None,
                    "alias_A2_preserved4_acc_mean": round(float(mean(alias_pres_on_own_pass)), 6) if alias_pres_on_own_pass else None,
                },
            }

        out_bb[bb] = {
            "provenance": recs[0]["provenance"],
            "aa_passed": True,
            "aa_hashes": aa["hashes"],
            "n_orbits_total": len(recs),
            "n_orbits_valid": len(valid_recs),
            "column_set_overlap": overlap_summary,
            "interventions_by_budget": by_k_pass,
        }

    return {
        "n_unique_fresh_orbits_per_backbone": 24,
        "n_distinct_checkpoints_per_backbone": 96,
        "n_distinct_checkpoints_total": 192,
        "zero_overlap_with_p24_and_p25": True,
        "backbones": out_bb,
    }


def summarize_e35(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_sha = lock_obj["files"]["study-26/e35_fixed_n32_equivalence_replication.py"]
    out_bb = {}

    for bi, bb in enumerate(("qwen3_4b", "llama31_8b")):
        aa = json.loads((obs_dir / "e35_dev" / f"e35_{bb}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True and aa["code_sha256"] == exp_sha
        files = sorted((obs_dir / "e35_main").glob(f"e35_{bb}_main_*.json"))
        assert len(files) == 48, f"Expected 48 E35 files for {bb}, got {len(files)}"
        recs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in files], key=lambda r: r["orbit_uid"])
        for r in recs:
            assert r["code_sha256"] == exp_sha
            assert int(r["n_entities"]) == 32 and int(r["install_steps"]) == 672
            assert r["matched_d012"] == [0, 2, 6] and int(r["matched_n3"]) == 6

        def eval_stratum(sub_recs: list[dict[str, Any]], sb: int) -> dict[str, Any]:
            k1_gaps = []
            grid_coh_pref = []
            acc_sub_k1, acc_full, acc_diag, acc_known = [], [], [], []
            valid_m = 0
            for r in sub_recs:
                g_l, gr_l = [], []
                s_sub, s_ful, s_dia, s_kno = [], [], [], []
                for m in r["models"]:
                    valid = bool(m["base"]["valid"])
                    valid_m += int(valid)
                    ed_f = m["editors"]["fisher_col"]
                    ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                    g_l.append(float(int(ed_f["edits_raw"][ck][0]["success"]) - int(ed_f["edits_raw"][mk][0]["success"])))
                    if not valid:
                        continue
                    gp, gq = ed_f["dev_min_norm_grid"]["P"], ed_f["dev_min_norm_grid"]["Q"]
                    gp_ok = bool(gp["dev_found"] and gp["test_success"])
                    gq_ok = bool(gq["dev_found"] and gq["test_success"])
                    y_gr = a25.composite_outcome_sign(gp_ok, gp["l2_sq"] if gp_ok else None, gq_ok, gq["l2_sq"] if gq_ok else None)
                    gr_l.append(float(y_gr if m["structure"] == "L" else -y_gr))

                    ep1, eq1 = ed_f["edits_raw"]["P"][0], ed_f["edits_raw"]["Q"][0]
                    p1_ok = bool(ep1["dev_pass"] and ep1["success"])
                    q1_ok = bool(eq1["dev_pass"] and eq1["success"])
                    y_k1 = a25.composite_outcome_sign(p1_ok, ep1["l2_sq"] if p1_ok else None, q1_ok, eq1["l2_sq"] if q1_ok else None)
                    pm = m["preedit"]["per_mask"]
                    sub = m["preedit"]["subspace_predictors"]
                    sg_sub = int(sub["K_1"]["mask_specific"]["C_phys_sub"]["sign_P_cheaper"])
                    sg_ful = a25.predictor_sign_from_per_mask(pm, "C_phys", m["structure"], True)
                    sg_dia = a25.predictor_sign_from_per_mask(pm, "diagonal", m["structure"], True)
                    sg_kno = a25.predictor_sign_from_per_mask(pm, "known_block", m["structure"], True)
                    s_sub.append(0.5 + 0.5 * sg_sub * y_k1)
                    s_ful.append(0.5 + 0.5 * sg_ful * y_k1)
                    s_dia.append(0.5 + 0.5 * sg_dia * y_k1)
                    s_kno.append(0.5 + 0.5 * sg_kno * y_k1)
                k1_gaps.append(mean(g_l))
                if gr_l:
                    grid_coh_pref.append(mean(gr_l))
                    acc_sub_k1.append(mean(s_sub))
                    acc_full.append(mean(s_ful))
                    acc_diag.append(mean(s_dia))
                    acc_known.append(mean(s_kno))
            return {
                "n_orbits": len(sub_recs),
                "n_models_total": 2 * len(sub_recs),
                "n_models_valid": valid_m,
                "fisher_k1_coh_minus_mix_pass_gap": a25.centered_orbit_stat(k1_gaps, null_center=0.0, seed_offset=sb),
                "fisher_dev_grid_coh_preference": a25.centered_orbit_stat(grid_coh_pref, null_center=0.0, seed_offset=sb + 5),
                "fixed_k1_predictor_accuracies": {
                    "C_phys_sub_K1": a25.centered_orbit_stat(acc_sub_k1, null_center=0.5, seed_offset=sb + 10),
                    "C_phys_full": a25.centered_orbit_stat(acc_full, null_center=0.5, seed_offset=sb + 11),
                    "diagonal_full": a25.centered_orbit_stat(acc_diag, null_center=0.5, seed_offset=sb + 12),
                    "known_block": a25.centered_orbit_stat(acc_known, null_center=0.5, seed_offset=sb + 13),
                },
                "paired_C_phys_sub_K1_minus_full": a25.centered_orbit_stat(
                    [a - b for a, b in zip(acc_sub_k1, acc_full)], null_center=0.0, seed_offset=sb + 20
                ),
            }

        r0 = [r for r in recs if abs(float(r["rho_bit"]) - 0.00) < 1e-9]
        r25 = [r for r in recs if abs(float(r["rho_bit"]) - 0.25) < 1e-9]
        assert len(r0) == 24 and len(r25) == 24
        s_all = eval_stratum(recs, 9100 + 200 * bi)
        s_0 = eval_stratum(r0, 9150 + 200 * bi)
        s_25 = eval_stratum(r25, 9200 + 200 * bi)

        tost_k1 = exact_shifted_tost_dp(
            s_25["fisher_k1_coh_minus_mix_pass_gap"]["per_unit"],
            s_0["fisher_k1_coh_minus_mix_pass_gap"]["per_unit"],
            eq_margin=TOST_MARGIN_DEFAULT,
            scale_int=20,
            seed_offset=100 * bi,
        )
        tost_grid = exact_shifted_tost_dp(
            s_25["fisher_dev_grid_coh_preference"]["per_unit"],
            s_0["fisher_dev_grid_coh_preference"]["per_unit"],
            eq_margin=TOST_MARGIN_DEFAULT,
            scale_int=20,
            seed_offset=100 * bi + 10,
        )

        out_bb[bb] = {
            "provenance": recs[0]["provenance"],
            "aa_passed": True,
            "aa_hashes": aa["hashes"],
            "fixed_design_invariants": {"n_entities": 32, "install_steps": 672, "matched_d012": [0, 2, 6], "matched_n3": 6},
            "all_48_orbits": s_all,
            "stratum_n32_rho0.00_24_orbits": s_0,
            "stratum_n32_rho0.25_24_orbits": s_25,
            "tost_equivalence_k1_gap_rho025_minus_rho000": tost_k1,
            "tost_equivalence_dev_grid_rho025_minus_rho000": tost_grid,
        }

    return {
        "n_unique_fresh_n32_orbits_per_backbone": 48,
        "n_distinct_checkpoints_total": 192,
        "pre_registered_tost_margin": TOST_MARGIN_DEFAULT,
        "zero_overlap_with_p24_and_p25": True,
        "backbones": out_bb,
    }


def summarize_e36(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_sha = lock_obj["files"]["study-26/e36_strict_interior_schur.py"]
    aa = json.loads((obs_dir / "e36_dev" / "e36_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True and aa["code_sha256"] == exp_sha

    files = sorted((obs_dir / "e36_main").glob("e36_main_*.json"))
    assert len(files) == 30, f"Expected 30 E36 files, got {len(files)}"
    pairs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in files], key=lambda r: int(r["seed"]))
    for r in pairs:
        assert r["code_sha256"] == exp_sha
        assert r["strict_rho_A_gt_rho_B"] is True
        for m in r["models"]:
            assert abs(float(m["verified_actual_rho_A"]) - 0.40) <= 1e-12
            assert abs(float(m["verified_actual_rho_B"]) - float(r["rho_B"])) <= 1e-12
            assert float(m["verified_max_abs_off_block"]) <= 1e-12

    outcome_counts: dict[str, Counter[str]] = {"0.00": Counter(), "0.20": Counter()}
    orb_comp: dict[str, list[float]] = {"0.00": [], "0.20": []}
    orb_feas_part: dict[str, list[float]] = {"0.00": [], "0.20": []}
    orb_norm_part: dict[str, list[float]] = {"0.00": [], "0.20": []}
    orb_bp_pure_norm: dict[str, list[float]] = {"0.00": [], "0.20": []}
    off_block_cos: list[float] = []
    nonmono_dev = 0

    rule_keys = ("C_margin", "QP_phys_twosided", "always_complete", "diagonal", "known_rho_tier")
    orb_acc_all: dict[str, list[float]] = {k: [] for k in rule_keys}
    orb_acc_bp: dict[str, list[float]] = {k: [] for k in rule_keys}

    for r in pairs:
        tk = "0.00" if abs(float(r["rho_B"]) - 0.00) < 1e-9 else "0.20"
        c_l, f_l, n_l, bp_l = [], [], [], []
        ra_l = {k: [] for k in rule_keys}
        rb_l = {k: [] for k in rule_keys}

        for m in r["models"]:
            st = m["structure"]
            s_ed = m["editors"]["sumgrad_twosided_eps0025"]
            for mn in ("P", "Q"):
                prev_l2 = None
                for row in s_ed["edits"][mn]:
                    if row["dev_pass"]:
                        if prev_l2 is not None and float(row["best_found_l2_sq"]) > prev_l2 + 1e-7:
                            nonmono_dev += 1
                        prev_l2 = float(row["best_found_l2_sq"])

            gu = np.asarray(m["preedit"]["gram_unit"], dtype=np.float64)
            block_a = {0, 1, 2, 5} if st == "L" else {3, 4, 5, 6}
            for i in range(7):
                for j in range(i + 1, 7):
                    if (i in block_a) != (j in block_a):
                        off_block_cos.append(abs(float(gu[i, j])))

            f_ed = m["editors"]["full_space_K64_carryover_twosided"]
            inc_k, cmp_k = ("P", "Q") if st == "L" else ("Q", "P")
            a_ok = bool(f_ed[inc_k]["success"])
            b_ok = bool(f_ed[cmp_k]["success"])
            a_l2 = float(f_ed[inc_k]["best_found_l2_sq"])
            b_l2 = float(f_ed[cmp_k]["best_found_l2_sq"])

            if a_ok and not b_ok:
                outcome_counts[tk]["only_incomplete_A_pass"] += 1
                fv, nv = 1.0, 0.0
            elif b_ok and not a_ok:
                outcome_counts[tk]["only_complete_B_pass"] += 1
                fv, nv = -1.0, 0.0
            elif a_ok and b_ok:
                fv = 0.0
                nv = float(a25.relative_cost_sign(a_l2, b_l2))
                bp_l.append(nv)
                if nv > 0:
                    outcome_counts[tk]["both_pass_A_cheaper"] += 1
                elif nv < 0:
                    outcome_counts[tk]["both_pass_B_cheaper"] += 1
                else:
                    outcome_counts[tk]["both_pass_tie"] += 1
            else:
                outcome_counts[tk]["both_fail"] += 1
                fv, nv = 0.0, 0.0

            f_l.append(fv)
            n_l.append(nv)
            c_l.append(fv + nv)

            y_pq = a25.composite_outcome_sign(
                bool(f_ed["P"]["success"]),
                float(f_ed["P"]["best_found_l2_sq"]) if bool(f_ed["P"]["success"]) else None,
                bool(f_ed["Q"]["success"]),
                float(f_ed["Q"]["best_found_l2_sq"]) if bool(f_ed["Q"]["success"]) else None,
            )
            pm = m["preedit"]["per_mask"]
            signs_r = {
                "C_margin": a25.predictor_sign_from_per_mask(pm, "C_margin", st, False),
                "QP_phys_twosided": a25.relative_cost_sign(pm["P"]["QP_phys_twosided"], pm["Q"]["QP_phys_twosided"]),
                "always_complete": -1 if st == "L" else 1,
                "diagonal": a25.predictor_sign_from_per_mask(pm, "diagonal", st, False),
                "known_rho_tier": (1 if st == "L" else -1) if tk == "0.00" else (-1 if st == "L" else 1),
            }
            for rk in rule_keys:
                ra_l[rk].append(0.5 + 0.5 * signs_r[rk] * y_pq)
                if a_ok and b_ok:
                    rb_l[rk].append(0.5 + 0.5 * signs_r[rk] * y_pq)

        orb_comp[tk].append(mean(c_l))
        orb_feas_part[tk].append(mean(f_l))
        orb_norm_part[tk].append(mean(n_l))
        if bp_l:
            orb_bp_pure_norm[tk].append(mean(bp_l))
        for rk in rule_keys:
            orb_acc_all[rk].append(mean(ra_l[rk]))
        if rb_l["C_margin"]:
            for rk in rule_keys:
                orb_acc_bp[rk].append(mean(rb_l[rk]))

    assert nonmono_dev == 0, f"Unexpected non-monotone dev norms in E36: {nonmono_dev}"
    # Note: with up to 4 models per orbit, orbit means take values in multiples of 1/12 (LCM(1,2,3,4)=12)
    comp_contrast = a25.two_sample_orbit_contrast(orb_comp["0.20"], orb_comp["0.00"], seed_offset=9500, exact_scale_int=12)
    bp_pure_contrast = a25.two_sample_orbit_contrast(
        orb_bp_pure_norm["0.20"], orb_bp_pure_norm["0.00"], seed_offset=9510, exact_scale_int=12
    )
    norm_part_contrast = a25.two_sample_orbit_contrast(
        orb_norm_part["0.20"], orb_norm_part["0.00"], seed_offset=9520, exact_scale_int=12
    )

    return {
        "n_unique_schur_orbits": 30,
        "n_models_total": 120,
        "n_entities": 20,
        "verified_actual_rho_A": 0.40,
        "strict_rho_A_gt_rho_B_both_tiers": True,
        "idealized_rho_crit_eps0": 0.160000,
        "idealized_rho_crit_eps0025": 0.173212,
        "empirical_mean_abs_off_block_cos": round(float(mean(off_block_cos)), 6),
        "nonmonotone_dev_norm_violations": nonmono_dev,
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "outcome_counts_by_tier_models": {tk: dict(outcome_counts[tk]) for tk in ("0.00", "0.20")},
        "tier_summaries": {
            "rho_B_0.00_below_crit": {
                "composite_preference_all_15_orbits": a25.centered_orbit_stat(orb_comp["0.00"], null_center=0.0, seed_offset=9530),
                "pure_norm_preference_both_pass_orbits": a25.centered_orbit_stat(orb_bp_pure_norm["0.00"], null_center=0.0, seed_offset=9531),
            },
            "rho_B_0.20_above_crit": {
                "composite_preference_all_15_orbits": a25.centered_orbit_stat(orb_comp["0.20"], null_center=0.0, seed_offset=9540),
                "pure_norm_preference_both_pass_orbits": a25.centered_orbit_stat(orb_bp_pure_norm["0.20"], null_center=0.0, seed_offset=9541),
            },
        },
        "pure_both_pass_norm_signflip_contrast": bp_pure_contrast,
        "composite_signflip_contrast": comp_contrast,
        "additive_decomposition_all_30_orbits": {
            "total_composite_diff": round(float(comp_contrast["mean_diff"]), 6),
            "single_pass_feasibility_component": round(float(mean(orb_feas_part["0.20"]) - mean(orb_feas_part["0.00"])), 6),
            "both_pass_norm_component": round(float(norm_part_contrast["mean_diff"]), 6),
            "both_pass_norm_component_p_exact": round(float(norm_part_contrast["p_exact_two_sided"]), 8),
        },
        "predictor_and_baseline_rules": {
            "all_30_orbits": {
                rk: a25.centered_orbit_stat(orb_acc_all[rk], null_center=0.5, seed_offset=9560 + i)
                for i, rk in enumerate(rule_keys)
            },
            "both_pass_orbits": {
                rk: a25.centered_orbit_stat(orb_acc_bp[rk], null_center=0.5, seed_offset=9580 + i)
                for i, rk in enumerate(rule_keys)
            },
            "paired_both_pass_C_margin_minus_always_complete": a25.centered_orbit_stat(
                [a - b for a, b in zip(orb_acc_bp["C_margin"], orb_acc_bp["always_complete"])],
                null_center=0.0,
                seed_offset=9590,
            ),
            "paired_both_pass_C_margin_minus_known_rho_tier": a25.centered_orbit_stat(
                [a - b for a, b in zip(orb_acc_bp["C_margin"], orb_acc_bp["known_rho_tier"])],
                null_center=0.0,
                seed_offset=9591,
            ),
        },
    }


def summarize_e37(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_sha = lock_obj["files"]["study-26/e37_heldout_sister_and_dev_calibration.py"]
    out_models = {}

    for mi, mk in enumerate(("pythia14b", "qwen3_4b", "llama31_8b")):
        aa = json.loads((obs_dir / "e37_dev" / f"e37_{mk}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True and aa["code_sha256"] == exp_sha
        files = sorted((obs_dir / "e37_main").glob(f"e37_{mk}_main_*.json"))
        assert len(files) == 36, f"Expected 36 E37 files for {mk}, got {len(files)}"
        recs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in files], key=lambda r: int(r["trial_id"]))
        for r in recs:
            assert r["code_sha256"] == exp_sha

        elig = [r for r in recs if bool(r["admit_eligible"])]
        countries = [r["source_country"] for r in elig]

        ed_summaries = {}
        for ei, ed in enumerate(("alphaedit_kv", "memit_kv")):
            arm_modes = (
                "with_sister1_52",
                "base_nosister_40_dev_calibrated",
                "equal52_nosister_dev_calibrated",
                "base_nosister_40_dev_loose_unscaled",
            )
            agg_metrics: dict[str, dict[str, list[float]]] = {am: defaultdict(list) for am in arm_modes}
            held_word_drop_vs_base40 = []
            held_ft_drop_vs_base40 = []
            held_word_drop_vs_eq52 = []
            reg_word_drop_vs_base40 = []
            reg_ft_drop_vs_base40 = []
            dev_attained_base40 = 0
            tot_fold_pkgs = 0

            for r in elig:
                hw_d40, hf_d40, hw_d52, rw_d40, rf_d40 = [], [], [], [], []
                per_am_city: dict[str, dict[str, list[float]]] = {am: defaultdict(list) for am in arm_modes}
                for fl in r["folds"]:
                    for arm in ("S_coh", "S_mix"):
                        tot_fold_pkgs += 1
                        cell = fl["editors"][ed][arm]
                        dev_attained_base40 += int(bool(cell["base_nosister_40_dev_calibrated"]["dev_calibration"]["dev_attained"]))
                        tw = cell["with_sister1_52"]["test"]
                        tb = cell["base_nosister_40_dev_calibrated"]["test"]
                        te = cell["equal52_nosister_dev_calibrated"]["test"]
                        hw_d40.append(float(tb["heldout_sister_exact_word_bleed"]) - float(tw["heldout_sister_exact_word_bleed"]))
                        hf_d40.append(float(tb["heldout_sister_first_token_bleed"]) - float(tw["heldout_sister_first_token_bleed"]))
                        hw_d52.append(float(te["heldout_sister_exact_word_bleed"]) - float(tw["heldout_sister_exact_word_bleed"]))
                        rw_d40.append(float(tb["reg_sister_exact_word_bleed"]) - float(tw["reg_sister_exact_word_bleed"]))
                        rf_d40.append(float(tb["reg_sister_first_token_bleed"]) - float(tw["reg_sister_first_token_bleed"]))
                        for am in arm_modes:
                            tm = cell[am]["test"]
                            for k_m in (
                                "target_exact_word_acc",
                                "target_first_token_acc",
                                "reg_sister_exact_word_bleed",
                                "reg_sister_first_token_bleed",
                                "reg_sister_kl_nats",
                                "heldout_sister_exact_word_bleed",
                                "heldout_sister_first_token_bleed",
                                "heldout_sister_kl_nats",
                                "unrelated_kl_nats",
                                "non_sister_retention",
                            ):
                                per_am_city[am][k_m].append(float(tm[k_m]))
                held_word_drop_vs_base40.append(mean(hw_d40))
                held_ft_drop_vs_base40.append(mean(hf_d40))
                held_word_drop_vs_eq52.append(mean(hw_d52))
                reg_word_drop_vs_base40.append(mean(rw_d40))
                reg_ft_drop_vs_base40.append(mean(rf_d40))
                for am in arm_modes:
                    for k_m, vs in per_am_city[am].items():
                        agg_metrics[am][k_m].append(mean(vs))

            sb = 9600 + 80 * mi + 30 * ei
            ed_summaries[ed] = {
                "n_admit_cities": len(elig),
                "n_fold_packages": tot_fold_pkgs,
                "dev_calibration_attained_fold_packages_base40": dev_attained_base40,
                "operating_point_means": {
                    am: {k_m: round(float(mean(vs)), 6) for k_m, vs in agg_metrics[am].items()}
                    for am in arm_modes
                },
                "heldout_unregularized_sister_exact_word_bleed_reduction_vs_dev_cal_base40": {
                    "city_level": a25.centered_orbit_stat(held_word_drop_vs_base40, null_center=0.0, seed_offset=sb),
                    "country_clustered": a25.cluster_country_summary(held_word_drop_vs_base40, countries, seed_offset=80 + 10 * mi + ei),
                },
                "heldout_unregularized_sister_first_token_bleed_reduction_vs_dev_cal_base40": a25.centered_orbit_stat(
                    held_ft_drop_vs_base40, null_center=0.0, seed_offset=sb + 5
                ),
                "heldout_unregularized_sister_exact_word_bleed_reduction_vs_dev_cal_equal52": a25.centered_orbit_stat(
                    held_word_drop_vs_eq52, null_center=0.0, seed_offset=sb + 10
                ),
                "regularized_sister_exact_word_bleed_reduction_vs_dev_cal_base40": a25.centered_orbit_stat(
                    reg_word_drop_vs_base40, null_center=0.0, seed_offset=sb + 15
                ),
                "regularized_sister_first_token_bleed_reduction_vs_dev_cal_base40": a25.centered_orbit_stat(
                    reg_ft_drop_vs_base40, null_center=0.0, seed_offset=sb + 20
                ),
            }

        out_models[mk] = {
            "provenance": recs[0]["provenance"],
            "aa_passed": True,
            "aa_hash": aa["hashes"][0],
            "n_cities_total": 36,
            "n_admit_eligible_cities": len(elig),
            "editors": ed_summaries,
        }

    return out_models


def build_hypothesis_hierarchy(e34: dict[str, Any], e35: dict[str, Any], e36: dict[str, Any], e37: dict[str, Any]) -> dict[str, Any]:
    h_prim = e34["backbones"]["qwen3_4b"]["interventions_by_budget"]["K_1"]["contrasts"]["same_name_diff_bio_minus_cotrained_alias_same_bio"]
    p_prim = float(h_prim["sign_centered"]["p_signflip_perm_100k"])

    s1 = e34["backbones"]["qwen3_4b"]["interventions_by_budget"]["K_1"]["contrasts"]["same_final_subword_diff_bio_minus_disjoint_name_diff_bio"]
    s2 = e35["backbones"]["qwen3_4b"]["tost_equivalence_k1_gap_rho025_minus_rho000"]
    s3 = e36["pure_both_pass_norm_signflip_contrast"]
    s4 = e37["qwen3_4b"]["editors"]["alphaedit_kv"]["heldout_unregularized_sister_exact_word_bleed_reduction_vs_dev_cal_base40"]["city_level"]

    raw_ps = {
        "H_sec_1_E34_qwen_K1_same_final_subword_minus_disjoint": float(s1["sign_centered"]["p_signflip_perm_100k"]),
        "H_sec_2_E35_qwen_fixedN32_TOST_equivalence_20pp": float(s2["p_tost_exact"]),
        "H_sec_3_E36_schur20_rhoA040_pure_both_pass_norm_signflip": float(s3["p_exact_two_sided"]),
        "H_sec_4_E37_qwen_heldout_sister_exact_word_bleed_drop": float(s4["sign_centered"]["p_signflip_perm_100k"]),
    }
    holm = a25.holm_bonferroni(raw_ps)

    return {
        "primary_hypothesis": {
            "id": "H34_primary",
            "description": "Qwen3-4B E34 Fisher K=1 causal column-transfer pass-rate contrast on A_1: Same-Name-Diff-Bio (A_1 in W_orth) minus Co-Trained-Alias (A_2 in W_main sharing A_1's exact 7-attribute biography)",
            "alpha": 0.05,
            "n_units": h_prim["n_units"],
            "estimate_mean_diff": round(float(h_prim["mean"]), 6),
            "ci95": [round(float(h_prim["ci95"][0]), 6), round(float(h_prim["ci95"][1]), 6)],
            "p_signflip_perm_100k": round(p_prim, 8),
            "rejected_null_at_0.05": bool(p_prim < 0.05),
        },
        "secondary_family_holm_bonferroni": {
            "family_alpha": 0.05,
            "n_tests": 4,
            "tests": {
                "H_sec_1_E34_qwen_K1_same_final_subword_minus_disjoint": {
                    "n_orbits": s1["n_units"],
                    "estimate_pass_diff": round(float(s1["mean"]), 6),
                    "ci95": [round(float(s1["ci95"][0]), 6), round(float(s1["ci95"][1]), 6)],
                    **holm["H_sec_1_E34_qwen_K1_same_final_subword_minus_disjoint"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_1_E34_qwen_K1_same_final_subword_minus_disjoint"]["p_holm"] < 0.05),
                },
                "H_sec_2_E35_qwen_fixedN32_TOST_equivalence_20pp": {
                    "n_hi_orbits": s2["n_hi"],
                    "n_lo_orbits": s2["n_lo"],
                    "equivalence_margin": s2["equivalence_margin"],
                    "estimate_gap_diff": s2["mean_diff"],
                    "ci90_tost": s2["ci90_tost"],
                    "ci95": s2["ci95"],
                    **holm["H_sec_2_E35_qwen_fixedN32_TOST_equivalence_20pp"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_2_E35_qwen_fixedN32_TOST_equivalence_20pp"]["p_holm"] < 0.05),
                },
                "H_sec_3_E36_schur20_rhoA040_pure_both_pass_norm_signflip": {
                    "n_hi_both_pass_orbits": s3["n_hi"],
                    "n_lo_both_pass_orbits": s3["n_lo"],
                    "estimate_norm_pref_diff": round(float(s3["mean_diff"]), 6),
                    "ci95": [round(float(s3["ci95"][0]), 6), round(float(s3["ci95"][1]), 6)],
                    "p_exact_dp": round(float(s3["p_exact_two_sided"]), 8),
                    **holm["H_sec_3_E36_schur20_rhoA040_pure_both_pass_norm_signflip"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_3_E36_schur20_rhoA040_pure_both_pass_norm_signflip"]["p_holm"] < 0.05),
                },
                "H_sec_4_E37_qwen_heldout_sister_exact_word_bleed_drop": {
                    "n_admit_cities": s4["n_units"],
                    "estimate_word_bleed_drop": round(float(s4["mean"]), 6),
                    "ci95": [round(float(s4["ci95"][0]), 6), round(float(s4["ci95"][1]), 6)],
                    **holm["H_sec_4_E37_qwen_heldout_sister_exact_word_bleed_drop"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_4_E37_qwen_heldout_sister_exact_word_bleed_drop"]["p_holm"] < 0.05),
                },
            },
        },
    }


def summarize_runs(logs_dir: Path | None) -> dict[str, Any]:
    if logs_dir is None or not logs_dir.is_dir():
        return {"n_verified_runs": 0, "verified_runs": []}
    runs = []
    for sf in sorted(logs_dir.glob("*.status.json")):
        obj = json.loads(sf.read_text(encoding="utf-8"))
        if obj.get("state") == "completed" and obj.get("wandb_verified") is True:
            runs.append({
                "job": obj["job"],
                "run_id": obj["run_id"],
                "gpus": obj["gpus"],
                "elapsed_sec": obj["elapsed_sec"],
                "done26": obj["summary_metrics"].get("done26"),
                "metric_lines": obj["summary_metrics"].get("metric_lines"),
            })
    return {"n_verified_runs": len(runs), "verified_runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", type=Path, required=True)
    ap.add_argument("--logs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_obj = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    for rel_p, exp_sha in lock_obj["files"].items():
        p = HERE / Path(rel_p).name
        act = hashlib.sha256(p.read_bytes()).hexdigest()
        assert act == exp_sha, f"PROTOCOL_LOCK mismatch on {p.name}: {act} != {exp_sha}"

    args.out.mkdir(parents=True, exist_ok=True)
    e34 = summarize_e34(args.obs, lock_obj)
    e35 = summarize_e35(args.obs, lock_obj)
    e36 = summarize_e36(args.obs, lock_obj)
    e37 = summarize_e37(args.obs, lock_obj)
    hier = build_hypothesis_hierarchy(e34, e35, e36, e37)
    runs = summarize_runs(args.logs)

    for fn, obj in (
        ("hypothesis_hierarchy.json", hier),
        ("e34_name_vs_entity_column_pinning.json", e34),
        ("e35_fixed_n32_equivalence.json", e35),
        ("e36_strict_interior_schur_rhoA040.json", e36),
        ("e37_heldout_sister_and_dev_calibration.json", e37),
        ("runs.json", runs),
    ):
        dst = args.out / fn
        txt = json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        dst.write_text(txt, encoding="utf-8")
        print(f"Wrote {dst} ({len(txt)} bytes)", flush=True)


if __name__ == "__main__":
    main()
