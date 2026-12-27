"""Non-destructive post-audit secondary reanalysis for Series P25 (CDT-ICML2027-375b247 review).

Leaves all 8 locked files in `study-25/PROTOCOL_LOCK.json` and all 6 primary release files in
`study-25/release/results/` 100% untouched, writing audited breakdowns to `study-25/release/results_audited/`:
  1. `farkas_neighborhood_lower_bounds.json`: Exact rational Farkas lower bounds over all 128 vertices of {0,1}^7
     (`Delta_d2 / N >= (5/7)*rho - 5/21` and `Delta_n3 / N >= (25/36)*rho - 1/3`), multi-row sharpness witnesses
     at rho=1/2 (`20/168 = 5/42` and `4/288 = 1/72`), and comparison with the 12 L/X pairs (24 tables) of E24-A.
  2. `e30_e31_audited.json`: E30 retrospective test-min-norm criterion (`-0.83` and `-7.50` pp), N=16 n3 counts
     (`28` with n3=3 and `2` with n3=2), E31 conditional swap transition table when S_P != S_Q at K=1, unordered
     column-set overlap at K in {1,2,4}, and exploratory E30 & E27xE30 cross-orbit lexical surface-name pinning.
  3. `e32_audited.json`: 5-row composite outcome table (`8,7,6,2,17` at rho_B=0 vs `1,16,2,5,16` at rho_B=0.25),
     additive feasibility (`-0.400`) vs both-pass norm (`-0.175`, exact p=0.124) decomposition, empirical off-block
     |cos|, idealized eps=0.025 threshold shift, and head-to-head `C_margin`, `always_complete`, and `known_rho_tier`.
  4. `e33_audited.json`: 6-row Qwen3-4B sensitivity table (`+36.23`, `+33.92`, `+34.17`, `+36.11`, `+26.89`, `+19.08` pp),
     alpha_interp > 1 frequency (`47/60`), matched-point sister/unrelated KL, coherent-minus-mixed locality contrast,
     and dev_strict joint pass counts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze25 as a25

# Exact symmetrized rational Farkas dual certificate proving:
#   Delta_d2(v) >= sum_k y_k * feat_k(v)  for all 128 vertices v in {0,1}^7,
# whose expectation under any balanced two-block distribution with d0=(0,0) and d1_coh=d1_mix equals:
#   E[Delta_d2] = (5/7) * rho_bit - 5/21.
FARKAS_LOWER_CERT_D2 = {
    "1": "-5/42",
    "v0": "5/21",
    "v1": "2/3",
    "v2": "2/3",
    "v3": "-2/3",
    "v4": "-2/3",
    "v5": "-5/21",
    "v6": "-5/21",
    "s01": "4/21",
    "s02": "4/21",
    "s03": "-4/21",
    "s04": "-4/21",
    "s05": "1/14",
    "s06": "1/14",
    "s12": "-1/42",
    "s13": "1/42",
    "s14": "1/42",
    "s15": "-4/21",
    "s16": "-4/21",
    "s23": "1/42",
    "s24": "1/42",
    "s25": "-4/21",
    "s26": "-4/21",
    "s34": "-1/42",
    "s35": "4/21",
    "s36": "4/21",
    "s45": "4/21",
    "s46": "4/21",
    "s56": "-1/14",
    "d0_c": "-71/21",
    "d0_m": "27/7",
    "d1_diff": "-40/21",
}

# Exact rational Farkas dual certificate proving:
#   Delta_n3(v) >= sum_k y_k * feat_k(v)  for all 128 vertices v in {0,1}^7,
# whose expectation equals:
#   E[Delta_n3] = (25/36) * rho_bit - 1/3.
FARKAS_LOWER_CERT_N3 = {
    "1": "-1/3",
    "v0": "-5/18",
    "v1": "11/18",
    "v2": "11/18",
    "v3": "-7/18",
    "v4": "-7/18",
    "v5": "-1/18",
    "v6": "-1/9",
    "s01": "11/36",
    "s02": "11/36",
    "s03": "-5/36",
    "s04": "-5/36",
    "s05": "-1/36",
    "s06": "-1/18",
    "s12": "1/18",
    "s13": "-1/18",
    "s24": "-1/18",
    "s34": "-5/36",
    "s35": "1/12",
    "s36": "1/18",
    "s45": "1/12",
    "s46": "1/18",
    "d0_c": "-8/9",
    "d0_m": "13/9",
    "d1_diff": "-4/9",
}


def compute_farkas_neighborhood_bounds() -> dict[str, Any]:
    verts = list(product((0, 1), repeat=7))
    p_coh = (1, 1, 1, 0, 0, 0, 0)
    p_mix = (1, 0, 0, 1, 1, 0, 0)
    g1, g2 = {0, 1, 2}, {3, 4, 5}
    within_pairs = [f"s{a}{b}" for a in range(7) for b in range(a + 1, 7) if (a in g1 and b in g1) or (a in g2 and b in g2)]

    def verify_lower(cert_map: dict[str, str], target: str, want_slope: Fraction, want_intercept: Fraction) -> None:
        y = {k: Fraction(v) for k, v in cert_map.items()}
        slope = sum(y.get(k, Fraction(0)) for k in within_pairs)
        intercept = y.get("1", Fraction(0)) + Fraction(1, 2) * sum(y.get(f"v{c}", Fraction(0)) for c in range(7))
        assert slope == want_slope, f"{target}: slope {slope} != {want_slope}"
        assert intercept == want_intercept, f"{target}: intercept {intercept} != {want_intercept}"
        for v in verts:
            s = [2 * b - 1 for b in v]
            dc = sum(int(v[i] != p_coh[i]) for i in range(7))
            dm = sum(int(v[i] != p_mix[i]) for i in range(7))
            feats: dict[str, int] = {"1": 1}
            for c in range(7):
                feats[f"v{c}"] = v[c]
            for a in range(7):
                for b in range(a + 1, 7):
                    feats[f"s{a}{b}"] = s[a] * s[b]
            feats["d0_c"] = int(dc == 0)
            feats["d0_m"] = int(dm == 0)
            feats["d1_diff"] = int(dc == 1) - int(dm == 1)
            lhs = sum(Fraction(feats[k]) * yk for k, yk in y.items())
            if target == "d2":
                rhs = Fraction(int(dc == 2) - int(dm == 2))
            else:
                rhs = Fraction(int(v[0] == 1 and v[1] == 1 and v[2] == 1) - int(v[0] == 1 and v[3] == 1 and v[4] == 1))
            assert lhs <= rhs, f"{target}: vertex {v} violated {lhs} <= {rhs}"

    verify_lower(FARKAS_LOWER_CERT_D2, "d2", Fraction(5, 7), Fraction(-5, 21))
    verify_lower(FARKAS_LOWER_CERT_N3, "n3", Fraction(25, 36), Fraction(-1, 3))

    # Compare against empirical E24-A 12 L/X pairs (24 tables) at N_ent = 16, rho_bit = 0.50
    e24_d2_diffs: list[int] = []
    e24_n3_diffs: list[int] = []
    p23_tbl_json = REPO / "study-23" / "tables_p23.json"
    if p23_tbl_json.is_file():
        tb23 = json.loads(p23_tbl_json.read_text(encoding="utf-8"))
        for rec in tb23.get("e24a_main", []):
            if abs(float(rec.get("rho_bit", rec.get("rho", 0.0))) - 0.50) > 1e-9:
                continue
            for st in ("L", "X"):
                tbl = np.asarray(rec[st], dtype=np.int64)
                coh_m, mix_m = ((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))
                p_c = tbl[0].copy(); p_c[list(coh_m)] ^= 1
                p_m = tbl[0].copy(); p_m[list(mix_m)] ^= 1
                dc = np.sum(tbl[1:] != p_c[None, :], axis=1)
                dm = np.sum(tbl[1:] != p_m[None, :], axis=1)
                n3c = int(np.sum(np.all(tbl[1:][:, list(coh_m)] == p_c[None, list(coh_m)], axis=1)))
                n3m = int(np.sum(np.all(tbl[1:][:, list(mix_m)] == p_m[None, list(mix_m)], axis=1)))
                e24_d2_diffs.append(int(np.sum(dc == 2) - np.sum(dm == 2)))
                e24_n3_diffs.append(int(n3c - n3m))

    return {
        "verified_vertices": 128,
        "d2_excess_per_entity_lower_bound": {
            "formula": "Delta_d2 / N_ent >= (5/7) * rho_bit - 5/21",
            "slope_rho": "5/7",
            "intercept": "-5/21",
            "value_at_rho_0.50": "5/42",
            "value_at_rho_0.50_pct": round(100.0 * 5.0 / 42.0, 4),
            "ceil_at_N16_rho_0.50": math.ceil(16 * 5 / 42),
            "zero_excess_rho_upper_bound": "1/3",
            "certificate": FARKAS_LOWER_CERT_D2,
        },
        "n3_excess_per_entity_lower_bound": {
            "formula": "Delta_n3 / N_ent >= (25/36) * rho_bit - 1/3",
            "slope_rho": "25/36",
            "intercept": "-1/3",
            "value_at_rho_0.50": "1/72",
            "value_at_rho_0.50_pct": round(100.0 * 1.0 / 72.0, 4),
            "ceil_at_N16_rho_0.50": math.ceil(16 * 1 / 72),
            "zero_excess_rho_upper_bound": "12/25",
            "certificate": FARKAS_LOWER_CERT_N3,
        },
        "e24a_empirical_comparison_12_pairs_24_tables": {
            "n_tables": len(e24_d2_diffs),
            "d2_excess_counts": dict(sorted(Counter(e24_d2_diffs).items())),
            "n3_excess_counts": dict(sorted(Counter(e24_n3_diffs).items())),
        },
    }


def exact_two_sample_perm_p_small(hi_vals: list[float], lo_vals: list[float], scale_int: int = 2) -> float:
    from collections import defaultdict

    pooled = [int(round(v * scale_int)) for v in (hi_vals + lo_vals)]
    n_hi = len(hi_vals)
    n_tot = len(pooled)
    tot_sum = sum(pooled)
    obs_num = abs(n_tot * sum(pooled[:n_hi]) - n_hi * tot_sum)
    dp: dict[int, dict[int, int]] = {0: {0: 1}}
    for x in pooled:
        ndp = {k: dict(m) for k, m in dp.items()}
        for k, mp in dp.items():
            if k + 1 <= n_hi:
                tgt = ndp.setdefault(k + 1, defaultdict(int))
                for s_prev, cnt in mp.items():
                    tgt[s_prev + x] = tgt.get(s_prev + x, 0) + cnt
        dp = ndp
    tot_ways = math.comb(n_tot, n_hi)
    ge = sum(cnt for s_hi, cnt in dp[n_hi].items() if abs(n_tot * s_hi - n_hi * tot_sum) >= obs_num)
    return float(ge / tot_ways)


def audit_e30_e31_and_name_pinning(obs_p25: Path, obs_p24: Path | None) -> dict[str, Any]:
    tables_p25 = json.loads((HERE / "tables_p25.json").read_text(encoding="utf-8"))
    ent_perm_by_uid = {r["orbit_uid"]: r["ent_perm"] for r in tables_p25["e30_main"]}
    n16_n3_counts = Counter(int(r["matched_n3"]) for r in tables_p25["e30_main"] if int(r["n_entities"]) == 16)

    tables_p24 = None
    p24_ent_perm: dict[tuple[str, int], list[int]] = {}
    p24_tbl_path = REPO / "study-24" / "tables_p24.json"
    if p24_tbl_path.is_file():
        tables_p24 = json.loads(p24_tbl_path.read_text(encoding="utf-8"))
        for r in tables_p24["e27_main"]:
            p24_ent_perm[(r["orbit_uid"], int(r.get("rep_idx", 0)))] = r["ent_perm"]

    out: dict[str, Any] = {
        "e30_n16_n3_distribution": {str(k): int(v) for k, v in sorted(n16_n3_counts.items())},
        "backbones": {},
    }

    for bi, bb in enumerate(("qwen3_4b", "llama31_8b")):
        e30_files = sorted((obs_p25 / "e30_e31_main").glob(f"e30_{bb}_main_*.json"))
        e31_files = sorted((obs_p25 / "e30_e31_main").glob(f"e31_{bb}_main_*.json"))
        e30_recs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in e30_files], key=lambda r: r["orbit_uid"])
        e31_recs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in e31_files], key=lambda r: r["orbit_uid"])

        # 1) Retrospective old E27 criterion on E30 data: best test-passing l2_sq across K grid (both-pass models)
        retro_sub_orb: dict[str, list[float]] = {}
        retro_full_orb: dict[str, list[float]] = {}
        for r in e30_recs:
            ou = r["orbit_uid"]
            for m in r["models"]:
                if not bool(m["base"]["valid"]):
                    continue
                pm = m["preedit"]["per_mask"]
                s_sub = int(m["preedit"]["subspace_predictors"]["K_1"]["mask_specific"]["C_phys_sub"]["sign_P_cheaper"])
                s_ful = a25.predictor_sign_from_per_mask(pm, "C_phys", m["structure"], True)
                ed_f = m["editors"]["fisher_col"]["edits_raw"]
                p_pass = [float(row["l2_sq"]) for row in ed_f["P"] if bool(row["success"])]
                q_pass = [float(row["l2_sq"]) for row in ed_f["Q"] if bool(row["success"])]
                if p_pass and q_pass:
                    y_old = a25.relative_cost_sign(min(p_pass), min(q_pass))
                    retro_sub_orb.setdefault(ou, []).append(0.5 + 0.5 * s_sub * y_old)
                    retro_full_orb.setdefault(ou, []).append(0.5 + 0.5 * s_ful * y_old)

        us_all = sorted(retro_sub_orb.keys())
        retro_diff = a25.centered_orbit_stat(
            [mean(retro_sub_orb[u]) - mean(retro_full_orb[u]) for u in us_all],
            null_center=0.0,
            seed_offset=7000 + 50 * bi,
        )

        # 2) E31 conditional swap transition matrix when S_P != S_Q at K=1, plus unordered column-set overlap at K in {1,2,4}
        diff_states = 0
        valid_states = 0
        own_pass_on_diff = 0
        swap_pass_on_diff = 0
        pass_to_fail = 0
        fail_to_pass = 0
        pass_to_pass = 0
        fail_to_fail = 0
        flip_rates_by_inf_orbit: list[float] = []

        unordered_set_stats: dict[str, Any] = {}
        for kt in ("K_1", "K_2", "K_4"):
            eq_cnt, tot_cnt = 0, 0
            jacc_list: list[float] = []
            for r in e31_recs:
                for m in r["models"]:
                    if not bool(m["base"]["valid"]):
                        continue
                    mb = m["modes_by_budget"][kt]["own"]
                    sp_set = {tuple(x) for x in mb["P"]["selected_layer_cols"]}
                    sq_set = {tuple(x) for x in mb["Q"]["selected_layer_cols"]}
                    tot_cnt += 1
                    eq_cnt += int(sp_set == sq_set)
                    jacc_list.append(len(sp_set & sq_set) / float(len(sp_set | sq_set)))
            unordered_set_stats[kt] = {
                "n_valid_checkpoints": tot_cnt,
                "exact_unordered_set_equal": eq_cnt,
                "exact_unordered_set_equal_rate": round(eq_cnt / float(max(tot_cnt, 1)), 6),
                "mean_jaccard_similarity": round(float(mean(jacc_list)), 6),
            }

        for r in e31_recs:
            orb_flips: list[float] = []
            for m in r["models"]:
                if not bool(m["base"]["valid"]):
                    continue
                valid_states += 1
                mb1 = m["modes_by_budget"]["K_1"]
                sp_set = {tuple(x) for x in mb1["own"]["P"]["selected_layer_cols"]}
                sq_set = {tuple(x) for x in mb1["own"]["Q"]["selected_layer_cols"]}
                if sp_set != sq_set:
                    diff_states += 1
                    for mk in ("P", "Q"):
                        o_ok = bool(mb1["own"][mk]["success"])
                        w_ok = bool(mb1["swapped"][mk]["success"])
                        own_pass_on_diff += int(o_ok)
                        swap_pass_on_diff += int(w_ok)
                        if o_ok and not w_ok:
                            pass_to_fail += 1
                        elif (not o_ok) and w_ok:
                            fail_to_pass += 1
                        elif o_ok and w_ok:
                            pass_to_pass += 1
                        else:
                            fail_to_fail += 1
                        orb_flips.append(float(o_ok != w_ok))
            if orb_flips:
                flip_rates_by_inf_orbit.append(mean(orb_flips))

        inf_ci = a25.centered_orbit_stat(flip_rates_by_inf_orbit, null_center=0.0, seed_offset=7100 + 50 * bi, with_signflip_perm=False)

        # 3) Exploratory cross-orbit lexical name pinning (within-stratum E30: N=16 + N=32, and E27 rep0 x E30 N=16)
        e30_sets_by_n: dict[int, list[tuple[str, int, set[tuple[int, int]]]]] = {16: [], 32: []}
        for r in e30_recs:
            n_e = int(r["n_entities"])
            ou = r["orbit_uid"]
            e0_name_id = int(ent_perm_by_uid[ou][0])
            cset: set[tuple[int, int]] = set()
            for m in r["models"]:
                if not bool(m["base"]["valid"]):
                    continue
                for mk in ("P", "Q"):
                    for lc in m["editors"]["fisher_col"]["edits_raw"][mk][0]["selected_layer_cols"]:
                        cset.add((int(lc[0]), int(lc[1])))
            e30_sets_by_n[n_e].append((ou, e0_name_id, cset))

        e30_n16_sets = e30_sets_by_n[16]
        within_same_hit, within_same_tot = 0, 0
        within_diff_hit, within_diff_tot = 0, 0
        for n_e in (16, 32):
            s_list = e30_sets_by_n[n_e]
            for i in range(len(s_list)):
                for j in range(i + 1, len(s_list)):
                    same_nm = s_list[i][1] == s_list[j][1]
                    hit = int(bool(s_list[i][2] & s_list[j][2]))
                    if same_nm:
                        within_same_tot += 1
                        within_same_hit += hit
                    else:
                        within_diff_tot += 1
                        within_diff_hit += hit

        cross_pinning = None
        if obs_p24 is not None and (obs_p24 / "e27_main").is_dir() and p24_ent_perm:
            e27_files = sorted((obs_p24 / "e27_main").glob(f"e27_{bb}_main_*.json"))
            e27_rep0_sets: list[tuple[str, int, set[tuple[int, int]]]] = []
            dict_col_to_names: dict[tuple[int, int], set[int]] = {}
            for f27 in e27_files:
                r27 = json.loads(f27.read_text(encoding="utf-8"))
                if int(r27.get("rep_idx", 0)) != 0:
                    continue
                ep = r27.get("ent_perm") or p24_ent_perm[(r27["orbit_uid"], 0)]
                nm_id = int(ep[0])
                cset27: set[tuple[int, int]] = set()
                for m in r27["models"]:
                    if not bool(m["base"]["valid"]):
                        continue
                    for mk in ("P", "Q"):
                        for lc in m["editors"]["fisher_col"]["edits"][mk][0]["selected_layer_cols"]:
                            tup = (int(lc[0]), int(lc[1]))
                            cset27.add(tup)
                            dict_col_to_names.setdefault(tup, set()).add(nm_id)
                e27_rep0_sets.append((r27["orbit_uid"], nm_id, cset27))

            cx_same_hit, cx_same_tot = 0, 0
            cx_diff_hit, cx_diff_tot = 0, 0
            for _, nm27, cs27 in e27_rep0_sets:
                for _, nm30, cs30 in e30_n16_sets:
                    hit = int(bool(cs27 & cs30))
                    if nm27 == nm30:
                        cx_same_tot += 1
                        cx_same_hit += hit
                    else:
                        cx_diff_tot += 1
                        cx_diff_hit += hit

            found_correct, found_wrong, abstained = 0, 0, 0
            for _, nm30, cs30 in e30_n16_sets:
                cand_names: Counter[int] = Counter()
                for _, nm27, cs27 in e27_rep0_sets:
                    if cs27 & cs30:
                        cand_names[nm27] += 1
                if not cand_names:
                    abstained += 1
                else:
                    pred_nm = cand_names.most_common(1)[0][0]
                    if pred_nm == nm30:
                        found_correct += 1
                    else:
                        found_wrong += 1

            cross_pinning = {
                "e27_rep0_orbits": len(e27_rep0_sets),
                "e30_n16_orbits": len(e30_n16_sets),
                "same_name_overlap": {"hits": cx_same_hit, "total": cx_same_tot},
                "diff_name_overlap": {"hits": cx_diff_hit, "total": cx_diff_tot},
                "dictionary_identification_on_30_e30_orbits": {
                    "correct": found_correct,
                    "wrong": found_wrong,
                    "abstained": abstained,
                },
            }

        out["backbones"][bb] = {
            "e30_retrospective_test_min_norm_criterion": {
                "acc_C_phys_sub_K1": round(float(mean(mean(retro_sub_orb[u]) for u in us_all)), 6),
                "acc_C_phys_full": round(float(mean(mean(retro_full_orb[u]) for u in us_all)), 6),
                "diff_sub_minus_full": retro_diff,
            },
            "e31_K1_conditional_swap_when_columns_differ": {
                "valid_checkpoints": valid_states,
                "checkpoints_with_different_columns": diff_states,
                "total_individual_edits_swapped": 2 * diff_states,
                "own_pass_count": own_pass_on_diff,
                "swapped_pass_count": swap_pass_on_diff,
                "pass_to_fail": pass_to_fail,
                "fail_to_pass": fail_to_pass,
                "pass_to_pass": pass_to_pass,
                "fail_to_fail": fail_to_fail,
                "edits_changing_outcome": pass_to_fail + fail_to_pass,
                "edits_changing_outcome_rate": round((pass_to_fail + fail_to_pass) / float(max(2 * diff_states, 1)), 6),
                "informative_orbit_flip_rate_ci95": inf_ci["ci95"],
                "n_informative_orbits": inf_ci["n_units"],
            },
            "e31_unordered_column_set_overlap": unordered_set_stats,
            "exploratory_lexical_name_pinning": {
                "within_e30_same_stratum_same_name": {"hits": within_same_hit, "total": within_same_tot},
                "within_e30_same_stratum_diff_name": {"hits": within_diff_hit, "total": within_diff_tot},
                "cross_e27_rep0_x_e30_n16": cross_pinning,
            },
        }
    return out


def audit_e32_decomposition(obs_p25: Path) -> dict[str, Any]:
    files = sorted((obs_p25 / "e32_main").glob("e32_main_*.json"))
    pairs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in files], key=lambda r: int(r["seed"]))

    by_tier: dict[str, Any] = {}
    orb_feas_by_tier: dict[str, list[float]] = {"0.00": [], "0.25": []}
    orb_norm_by_tier: dict[str, list[float]] = {"0.00": [], "0.25": []}
    orb_bp_norm_only: dict[str, list[float]] = {"0.00": [], "0.25": []}
    off_block_abs_cos: list[float] = []

    orb_acc_all = {"C_margin": [], "always_complete": [], "known_rho_tier": []}
    orb_acc_bp = {"C_margin": [], "always_complete": [], "known_rho_tier": []}

    for r in pairs:
        tk = "0.00" if abs(float(r["rho_B"]) - 0.00) < 1e-9 else "0.25"
        f_list, n_list, bp_only = [], [], []
        acc_m_a = {k: [] for k in orb_acc_all}
        acc_m_b = {k: [] for k in orb_acc_bp}

        for m in r["models"]:
            st = m["structure"]
            gu = np.asarray(m["preedit"]["gram_unit"], dtype=np.float64)
            block_a = {0, 1, 2, 5} if st == "L" else {3, 4, 5, 6}
            for i in range(7):
                for j in range(i + 1, 7):
                    if (i in block_a) != (j in block_a):
                        off_block_abs_cos.append(abs(float(gu[i, j])))

            f_ed = m["editors"]["full_space_K64_carryover_twosided"]
            inc_k, cmp_k = ("P", "Q") if st == "L" else ("Q", "P")
            a_ok = bool(f_ed[inc_k]["success"])
            b_ok = bool(f_ed[cmp_k]["success"])
            a_l2 = float(f_ed[inc_k]["best_found_l2_sq"])
            b_l2 = float(f_ed[cmp_k]["best_found_l2_sq"])

            if a_ok and not b_ok:
                f_val, n_val = 1.0, 0.0
                by_tier.setdefault(tk, Counter())["only_incomplete_A_pass"] += 1
            elif b_ok and not a_ok:
                f_val, n_val = -1.0, 0.0
                by_tier.setdefault(tk, Counter())["only_complete_B_pass"] += 1
            elif a_ok and b_ok:
                f_val = 0.0
                n_val = float(a25.relative_cost_sign(a_l2, b_l2))
                bp_only.append(n_val)
                if n_val > 0:
                    by_tier.setdefault(tk, Counter())["both_pass_A_cheaper"] += 1
                elif n_val < 0:
                    by_tier.setdefault(tk, Counter())["both_pass_B_cheaper"] += 1
                else:
                    by_tier.setdefault(tk, Counter())["both_pass_tie"] += 1
            else:
                f_val, n_val = 0.0, 0.0
                by_tier.setdefault(tk, Counter())["both_fail"] += 1

            f_list.append(f_val)
            n_list.append(n_val)

            y_pq = a25.composite_outcome_sign(
                bool(f_ed["P"]["success"]),
                float(f_ed["P"]["best_found_l2_sq"]) if bool(f_ed["P"]["success"]) else None,
                bool(f_ed["Q"]["success"]),
                float(f_ed["Q"]["best_found_l2_sq"]) if bool(f_ed["Q"]["success"]) else None,
            )
            pm = m["preedit"]["per_mask"]
            s_cm = a25.predictor_sign_from_per_mask(pm, "C_margin", st, known_p_cheaper_in_l=False)
            s_ac = -1 if st == "L" else 1  # always choose complete 3-of-3 block B
            s_tier = (1 if st == "L" else -1) if tk == "0.00" else (-1 if st == "L" else 1)

            for k_pr, s_pr in (("C_margin", s_cm), ("always_complete", s_ac), ("known_rho_tier", s_tier)):
                acc_m_a[k_pr].append(0.5 + 0.5 * s_pr * y_pq)
                if a_ok and b_ok:
                    acc_m_b[k_pr].append(0.5 + 0.5 * s_pr * y_pq)

        orb_feas_by_tier[tk].append(mean(f_list))
        orb_norm_by_tier[tk].append(mean(n_list))
        if bp_only:
            orb_bp_norm_only[tk].append(mean(bp_only))
        for k_pr in orb_acc_all:
            orb_acc_all[k_pr].append(mean(acc_m_a[k_pr]))
        if acc_m_b["C_margin"]:
            for k_pr in orb_acc_bp:
                orb_acc_bp[k_pr].append(mean(acc_m_b[k_pr]))

    feas_diff = float(mean(orb_feas_by_tier["0.25"]) - mean(orb_feas_by_tier["0.00"]))
    norm_diff = float(mean(orb_norm_by_tier["0.25"]) - mean(orb_norm_by_tier["0.00"]))
    p_norm_all40 = exact_two_sample_perm_p_small(orb_norm_by_tier["0.25"], orb_norm_by_tier["0.00"], scale_int=2)
    p_norm_bp13 = exact_two_sample_perm_p_small(orb_bp_norm_only["0.25"], orb_bp_norm_only["0.00"], scale_int=2)

    # Idealized threshold shift under two-sided slack eps = 0.025 when rho_A = 0.25:
    # Complete block B cost: 3 / (1 + 2*rho_B)
    # Incomplete block A (3 of 4, 1 preserved within A with |delta_pres| <= eps):
    # Unconstrained shift on preserved 4th coord is 3*rho_A / (1 + 2*rho_A) = 0.75 / 1.5 = 0.50 > eps=0.025.
    # Exact min norm^2 for 3 targets >= 1 and 4th coord <= eps in equicorrelated 4x4 block with correlation rho_A:
    rho_a = 0.25
    eps = 0.025
    g4 = (1.0 - rho_a) * np.eye(4) + rho_a * np.ones((4, 4))
    g4_inv = np.linalg.inv(g4)
    rhs_a = np.array([1.0, 1.0, 1.0, eps])
    cost_a_eps = float(rhs_a @ g4_inv @ rhs_a)
    # Solve 3 / (1 + 2 * rho_crit_eps) = cost_a_eps => rho_crit_eps = 0.5 * (3 / cost_a_eps - 1)
    rho_crit_eps = 0.5 * (3.0 / cost_a_eps - 1.0)

    cm_vs_ac_bp = a25.centered_orbit_stat(
        [a - b for a, b in zip(orb_acc_bp["C_margin"], orb_acc_bp["always_complete"])],
        null_center=0.0,
        seed_offset=7300,
    )

    return {
        "outcome_counts_by_tier_models": {tk: dict(by_tier[tk]) for tk in ("0.00", "0.25")},
        "additive_contrast_decomposition_rhoB025_minus_rhoB000": {
            "total_composite_diff": round(feas_diff + norm_diff, 6),
            "single_pass_feasibility_component": round(feas_diff, 6),
            "feasibility_share_of_total": round(feas_diff / (feas_diff + norm_diff), 6),
            "both_pass_norm_component": round(norm_diff, 6),
            "both_pass_norm_component_exact_perm_p_all40": round(p_norm_all40, 6),
            "both_pass_norm_conditional_13_orbits_exact_perm_p": round(p_norm_bp13, 6),
        },
        "empirical_vs_idealized_geometry": {
            "empirical_mean_abs_off_block_cos": round(float(mean(off_block_abs_cos)), 6),
            "idealized_rho_crit_eps0": 0.15625,
            "idealized_rho_crit_eps0025": round(rho_crit_eps, 6),
        },
        "predictor_and_rule_comparison": {
            "all_40_orbits_mean_acc": {k: round(float(mean(v)), 6) for k, v in orb_acc_all.items()},
            "both_pass_13_orbits_mean_acc": {k: round(float(mean(v)), 6) for k, v in orb_acc_bp.items()},
            "both_pass_13_orbits_C_margin_minus_always_complete": cm_vs_ac_bp,
        },
    }


def audit_e33_sensitivity(obs_p25: Path, obs_p24: Path | None = None) -> dict[str, Any]:
    files = sorted((obs_p25 / "e33_main").glob("e33_qwen3_4b_main_*.json"))
    recs = sorted([json.loads(f.read_text(encoding="utf-8")) for f in files], key=lambda r: int(r["trial_id"]))
    elig = [r for r in recs if bool(r["admit_eligible"])]

    e29_by_trial: dict[int, dict[str, Any]] = {}
    if obs_p24 is not None and (obs_p24 / "e29_main").is_dir():
        for f29 in sorted((obs_p24 / "e29_main").glob("e29_qwen3_4b_main_*.json")):
            r29 = json.loads(f29.read_text(encoding="utf-8"))
            e29_by_trial[int(r29["trial_id"])] = r29

    reg_drops_city = []
    attained_pkg_drops = []
    both_attained_city_drops = []
    both_attained_accs = []
    nearest_grid_city_drops = []
    e29_protected_city_drops = []
    all14_dev_city_drops = []
    all14_dev_accs = []
    coh_minus_mix_city = []
    alpha_gt_1_count = 0
    unreg_kl_sis, with_kl_sis = [], []
    unreg_kl_unr, with_kl_unr = [], []

    for r in elig:
        tid = int(r["trial_id"])
        c_reg, c_near, c_e29, c_all14 = [], [], [], []
        both_ok = True
        arm_drop_map: dict[str, float] = {}
        arm_acc_list: list[float] = []
        for arm in ("S_coh", "S_mix"):
            w_pick = r["regimes"]["reg_with_sister"]["alphaedit_kv"]["crossed_dev_gates_K8"]["dev_strict"][arm]["test"]
            t_acc = float(w_pick["free_gen_exact_word_acc"])
            w_bl = float(w_pick["sister_city_donor_bleed"])
            w_ks = float(w_pick["sister_kl_nats"])
            w_ku = float(w_pick["unrelated_kl_nats"])

            curve_no = r["regimes"]["reg_without_sister"]["alphaedit_kv"]["gain_curve_K8"][arm]

            interp = a25.interpolate_unreg_at_target_acc(curve_no, t_acc)
            if float(interp["alpha_interp"]) > 1.0 + 1e-12:
                alpha_gt_1_count += 1
            drp = float(interp["bleed_interp"]) - w_bl
            c_reg.append(drp)
            arm_drop_map[arm] = drp
            with_kl_sis.append(w_ks)
            unreg_kl_sis.append(float(interp["sister_kl_interp"]))
            with_kl_unr.append(w_ku)

            pts_u = [(0.0, 0.0)] + [(float(c["alpha"]), float(c["test"]["unrelated_kl_nats"])) for c in curve_no]
            al = float(interp["alpha_interp"])
            u_interp = pts_u[-1][1]
            for idx_p in range(len(pts_u) - 1):
                a0, u0 = pts_u[idx_p]
                a1, u1 = pts_u[idx_p + 1]
                if a0 - 1e-12 <= al <= a1 + 1e-12:
                    w_u = 0.0 if abs(a1 - a0) <= 1e-12 else (al - a0) / (a1 - a0)
                    u_interp = u0 + w_u * (u1 - u0)
                    break
            unreg_kl_unr.append(float(u_interp))

            if bool(interp["attained"]):
                attained_pkg_drops.append(drp)
                arm_acc_list.append(t_acc)
            else:
                both_ok = False

            pts_grid = [(0.0, 0.0, 0.0)] + [
                (float(c["alpha"]), float(c["test"]["free_gen_exact_word_acc"]), float(c["test"]["sister_city_donor_bleed"]))
                for c in curve_no
            ]
            near_pt = min(pts_grid, key=lambda p: (abs(p[1] - t_acc), p[2]))
            c_near.append(near_pt[2] - w_bl)

            w14 = r["regimes"]["reg_with_sister"]["alphaedit_kv"]["crossed_dev_gates_fine_K8"]["dev_strict"][arm]["test"]
            i14 = a25.interpolate_unreg_at_target_acc(curve_no, float(w14["free_gen_exact_word_acc"]))
            c_all14.append(float(i14["bleed_interp"]) - float(w14["sister_city_donor_bleed"]))
            all14_dev_accs.append(float(w14["free_gen_exact_word_acc"]))

            if tid in e29_by_trial:
                r29 = e29_by_trial[tid]
                ed29 = r29["regimes"]["reg_with_sister"]["alphaedit_kv"]["edits"][arm]
                k8_29 = next((row["test"] for row in ed29 if int(row["budget_k"]) == 8), None)
                if k8_29 is not None:
                    i29 = a25.interpolate_unreg_at_target_acc(curve_no, float(k8_29["free_gen_exact_word_acc"]))
                    c_e29.append(float(i29["bleed_interp"]) - float(k8_29["sister_city_donor_bleed"]))

        reg_drops_city.append(mean(c_reg))
        nearest_grid_city_drops.append(mean(c_near))
        coh_minus_mix_city.append(arm_drop_map["S_coh"] - arm_drop_map["S_mix"])
        if both_ok:
            both_attained_city_drops.append(mean(c_reg))
            both_attained_accs.extend(arm_acc_list)
        if c_all14:
            all14_dev_city_drops.append(mean(c_all14))
        if len(c_e29) == 2:
            e29_protected_city_drops.append(mean(c_e29))

    coh_mix_stat = a25.centered_orbit_stat(coh_minus_mix_city, null_center=0.0, seed_offset=7400)

    return {
        "qwen3_4b_alphaedit_K8_sensitivity": {
            "registered_30_cities_mean_drop": round(float(mean(reg_drops_city)), 6),
            "attained_55_packages_only_mean_drop": round(float(mean(attained_pkg_drops)), 6),
            "n_attained_packages": len(attained_pkg_drops),
            "both_packages_attained_25_cities_mean_drop": round(float(mean(both_attained_city_drops)), 6),
            "n_both_attained_cities": len(both_attained_city_drops),
            "both_attained_exact_target_acc_mean": round(float(mean(both_attained_accs)), 6),
            "nearest_grid_point_no_interpolation_mean_drop": round(float(mean(nearest_grid_city_drops)), 6),
            "e29_protected_point_mean_drop": round(float(mean(e29_protected_city_drops)), 6) if e29_protected_city_drops else None,
            "all14_dev_gain_selection_mean_drop": round(float(mean(all14_dev_city_drops)), 6) if all14_dev_city_drops else None,
            "all14_dev_gain_operating_target_acc_mean": round(float(mean(all14_dev_accs)), 6) if all14_dev_accs else None,
            "alpha_interp_gt_1_packages": alpha_gt_1_count,
            "n_total_packages": 2 * len(elig),
            "matched_operating_point_sister_kl_nats": {
                "without_sister_keys_scaled": round(float(mean(unreg_kl_sis)), 6),
                "with_sister_keys": round(float(mean(with_kl_sis)), 6),
            },
            "matched_operating_point_unrelated_kl_nats": {
                "without_sister_keys_scaled": round(float(mean(unreg_kl_unr)), 6),
                "with_sister_keys": round(float(mean(with_kl_unr)), 6),
            },
            "coherent_minus_mixed_bleed_reduction_diff": coh_mix_stat,
        }
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-p25", type=Path, required=True)
    ap.add_argument("--obs-p24", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "release" / "results_audited")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    farkas_lb = compute_farkas_neighborhood_bounds()
    e30_31_aud = audit_e30_e31_and_name_pinning(args.obs_p25, args.obs_p24)
    e32_aud = audit_e32_decomposition(args.obs_p25)
    e33_aud = audit_e33_sensitivity(args.obs_p25, args.obs_p24)

    for fn, obj in (
        ("farkas_neighborhood_lower_bounds.json", farkas_lb),
        ("e30_e31_audited.json", e30_31_aud),
        ("e32_audited.json", e32_aud),
        ("e33_audited.json", e33_aud),
    ):
        dst = args.out / fn
        txt = json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        dst.write_text(txt, encoding="utf-8")
        print(f"Wrote {dst} ({len(txt)} bytes)")


if __name__ == "__main__":
    main()
