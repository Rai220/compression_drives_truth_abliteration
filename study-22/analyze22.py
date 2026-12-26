"""Deterministic aggregator for Series P22 (E19, E20, E21, E22, E23) raw observations into release/results JSONs.

Includes:
  - E19 strict 75%/75% pre-edit admissibility slice, country-weighted means, sister-city <98% count among passing cells,
    pairwise (country-language, country-currency, language-currency) cosine gap shares, and demonstration-city collision count.
  - E20-A and E20-B deterministic binary table reconstruction (reconstructed_tables_p22.json) with post-edit neighbor copy counts
    and minimum Hamming distances, separate directional predictor recall, within-pair (Fisher - MEMIT) predictor interaction,
    and E20-B planned vs. opposite disagreement split.
  - E21 per-world restoration table across all 6 worlds (marking post-intervention r_{1..11} as None / N/A at K=1).
  - E22 natural unmasked 1-clue D_A rate alongside caucus-masked D_A rate, method x mask interaction (-98.75 pp, p=0.03125),
    and Frechet bounds on jointly-exact 6-tuples and 5-tuples from per-field accuracies.
  - E23-A t=0 surface-compliant subset audit (27/36 C_{K=12} items, 5 compliant worlds) + binary cross-role sign detector,
    and E23-B >=5/6-compliant post-intervention sensitivity audit (46/96 and 64/96 items).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT_SEED = 20261225
PREDICTORS_7 = (
    "C_unit",
    "C_margin",
    "R_contrast",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
    "known_block",
)
PREDICTORS_5 = (
    "C_unit",
    "C_margin",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
)
MASKS_3OF7 = {"P": (0, 1, 2), "Q": (0, 3, 4)}
MASKS_SCHUR = {"P": (0, 1, 2), "Q": (3, 4, 6)}

E19_DEMO_CITIES_BY_ATTR = {
    0: {
        "train": ("Osaka", "Milan", "Lyon", "Munich"),
        "dev": ("Kyoto", "Naples", "Hamburg", "Bordeaux"),
        "test": ("Yokohama", "Venice", "Frankfurt", "Marseille", "Osaka", "Milan"),
    },
    1: {
        "train": ("Osaka", "Milan", "Lyon", "Munich"),
        "dev": ("Kyoto", "Naples", "Hamburg", "Bordeaux"),
        "test": ("Yokohama", "Venice", "Frankfurt", "Marseille", "Osaka", "Milan"),
    },
    2: {
        "train": ("Osaka", "Shanghai", "Manchester", "Guadalajara"),
        "dev": ("Kyoto", "Shenzhen", "Liverpool", "Monterrey"),
        "test": ("Yokohama", "Guangzhou", "Bristol", "Tijuana", "Osaka", "Shanghai"),
    },
}


def ci_stat(vals_iter) -> dict[str, Any]:
    vals = [float(x) for x in vals_iter]
    n = len(vals)
    assert n >= 1
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    boots = rng.choice(arr, size=(20000, n), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975]).tolist()
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    ties = n - pos - neg
    nt = pos + neg
    p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt)) if nt > 0 else 1.0
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "ci95": [float(lo), float(hi)],
        "sign": {"pos": pos, "neg": neg, "ties": ties, "p_two_sided": float(p2)},
        "per_world": vals,
    }


def sign_int(x: float) -> int:
    return 1 if x > 1e-10 else (-1 if x < -1e-10 else 0)


def roc_auc_pure(pos_vals: list[float], neg_vals: list[float]) -> float:
    assert pos_vals and neg_vals
    tot = 0.0
    for a in pos_vals:
        for b in neg_vals:
            tot += 1.0 if a > b + 1e-12 else (0.5 if abs(a - b) <= 1e-12 else 0.0)
    return float(tot / (len(pos_vals) * len(neg_vals)))


def reconstruct_graded_lx_tables(seed: int, m_swap: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    f = rng.permutation(np.arange(16) % 8)
    a, b, c = f % 2, (f // 2) % 2, f // 4
    x, y, z, t = rng.integers(2, size=4)
    target = np.array([x, y, 1 - y, y, 1 - y, z, t], dtype=np.int64)
    l = np.column_stack([a, a, a, b, b, b, c]).astype(np.int64)
    l = l ^ l[0] ^ target

    if m_swap > 0:
        swap_rng = np.random.default_rng(seed + 770000 + 31 * m_swap)
        for col in (1, 2, 4, 5):
            zeros = np.where(l[1:, col] == 0)[0] + 1
            ones = np.where(l[1:, col] == 1)[0] + 1
            pick0 = swap_rng.choice(zeros, size=m_swap, replace=False)
            pick1 = swap_rng.choice(ones, size=m_swap, replace=False)
            l[pick0, col] = 1
            l[pick1, col] = 0

    m = l[:, [0, 3, 4, 1, 2, 5, 6]].copy()
    s_l = 2 * l.astype(np.float64) - 1.0
    corr_l = (s_l.T @ s_l) / 16.0
    tbl_within = float((corr_l[0, 1] + corr_l[0, 2] + corr_l[1, 2]) / 3.0)
    return {"L": l, "X": m, "table_within_corr": tbl_within}


def reconstruct_schur_collision_tables(seed: int, n_entities: int, m_b_swaps: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    states = rng.permutation(np.arange(n_entities) % 4)
    a = (states % 2).astype(np.int64)
    b = (states // 2).astype(np.int64)
    x0, y0, z0 = rng.integers(0, 2, size=3)
    target_0 = np.array([x0, y0, 1 - y0, y0, 1 - y0, x0, z0], dtype=np.int64)

    b1 = b.copy()
    b2 = b.copy()
    srng = np.random.default_rng(seed + 910000 + 29 * m_b_swaps)
    if n_entities == 32:
        for arr in (b1, b2):
            for a_val in (0, 1):
                z_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 0))[0]
                o_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 1))[0]
                p0 = srng.choice(z_idx, size=2, replace=False)
                p1 = srng.choice(o_idx, size=2, replace=False)
                arr[p0] = 1
                arr[p1] = 0
    else:
        a_opp = 1 - int(a[0])
        for arr, a_val in ((b1, a_opp), (b2, int(a[0]))):
            z_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 0))[0]
            o_idx = np.where((np.arange(n_entities) > 0) & (a == a_val) & (arr == 1))[0]
            p0 = srng.choice(z_idx, size=1, replace=False)
            p1 = srng.choice(o_idx, size=1, replace=False)
            arr[p0] = 1
            arr[p1] = 0

    raw_l = np.column_stack([a, a, a, b, b1, a, b2]).astype(np.int64)
    raw_x = np.column_stack([b, b1, b2, a, a, a, a]).astype(np.int64)
    l_tbl = raw_l ^ raw_l[0] ^ target_0
    x_tbl = raw_x ^ raw_x[0] ^ target_0
    fl_s = (1 - 2 * target_0).astype(np.float64)
    s_l = (2 * l_tbl.astype(np.float64) - 1.0) * fl_s[None, :]
    corr_l = (s_l.T @ s_l) / float(n_entities)
    rho_a = float((corr_l[0, 1] + corr_l[0, 2] + corr_l[1, 2] + corr_l[0, 5] + corr_l[1, 5] + corr_l[2, 5]) / 6.0)
    rho_b = float((corr_l[3, 4] + corr_l[3, 6] + corr_l[4, 6]) / 3.0)
    return {"L": l_tbl, "X": x_tbl, "table_rho_A": rho_a, "table_rho_B": rho_b}


def profile_familiarity_stats(table: np.ndarray, primary_mask: tuple[int, ...], secondary_mask: tuple[int, ...]) -> dict[str, int]:
    neigh = table[1:]
    p_pri = table[0].copy()
    p_pri[list(primary_mask)] ^= 1
    p_sec = table[0].copy()
    p_sec[list(secondary_mask)] ^= 1
    d_pri = np.sum(neigh != p_pri[None, :], axis=1)
    d_sec = np.sum(neigh != p_sec[None, :], axis=1)
    return {
        "coh_neighbor_copies": int(np.sum(d_pri == 0)),
        "mix_neighbor_copies": int(np.sum(d_sec == 0)),
        "coh_min_hamming": int(np.min(d_pri)),
        "mix_min_hamming": int(np.min(d_sec)),
        "coh_dist1_neighbors": int(np.sum(d_pri == 1)),
        "mix_dist1_neighbors": int(np.sum(d_sec == 1)),
    }


# ---------------------------------------------------------------------------
# E19: Organic Real-World Encyclopedic Multi-Fact Editing on Stock LLMs
# ---------------------------------------------------------------------------
def summarize_e19(obs_dir: Path) -> dict[str, Any]:
    models_out = {}
    hf_names = {
        "pythia14b": "EleutherAI/pythia-1.4b",
        "qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
        "llama31_8b": "meta-llama/Llama-3.1-8B",
    }
    for mkey, hf_id in hf_names.items():
        aa = json.loads((obs_dir / "e19_dev" / f"e19_{mkey}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True
        files = sorted((obs_dir / "e19_main").glob(f"e19_{mkey}_main_*.json"))
        assert len(files) == 36, f"Expected 36 E19 {mkey} trials, found {len(files)}"
        trials = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        trials.sort(key=lambda r: r["trial_id"])
        adm_trials = [t for t in trials if t["admissible"]]
        adm_75_75 = [
            t for t in trials
            if min(float(x) for x in t["dev_attr_base"]) >= 0.75 - 1e-9
            and min(float(x) for x in t["test_attr_base"]) >= 0.75 - 1e-9
        ]

        # Exact audit of test prompt collisions with demonstration prefix cities across all 36 cities x 3 attrs x 6 templates = 648
        demo_test_collisions = 0
        colliding_cities = set()
        for t in trials:
            cty = t["city"]
            for attr_i in range(3):
                hits_c = sum(1 for dc in E19_DEMO_CITIES_BY_ATTR[attr_i]["test"] if dc == cty)
                if hits_c:
                    demo_test_collisions += hits_c
                    colliding_cities.add(cty)

        def summarize_trial_subset(sub: list[dict]) -> dict[str, Any]:
            if not sub:
                return {"n_cities": 0}
            cos_coh = ci_stat(t["preedit"]["arms"]["S_coh"]["within_cos_mean"] for t in sub)
            cos_mix = ci_stat(t["preedit"]["arms"]["S_mix"]["within_cos_mean"] for t in sub)
            cos_gap = ci_stat(t["preedit"]["within_cos_coh_minus_mix"] for t in sub)

            # Pairwise attribute cosine breakdown: (0,1)=country-language, (0,2)=country-currency, (1,2)=language-currency
            pair_gaps = {"country_language": [], "country_currency": [], "language_currency": []}
            for t in sub:
                gc = t["preedit"]["arms"]["S_coh"]["gram_unit"]
                gm = t["preedit"]["arms"]["S_mix"]["gram_unit"]
                pair_gaps["country_language"].append(float(gc[0][1]) - float(gm[0][1]))
                pair_gaps["country_currency"].append(float(gc[0][2]) - float(gm[0][2]))
                pair_gaps["language_currency"].append(float(gc[1][2]) - float(gm[1][2]))
            tot_gap_sum = sum(mean(v) for v in pair_gaps.values())
            cl_share = float(mean(pair_gaps["country_language"]) / tot_gap_sum) if abs(tot_gap_sum) > 1e-12 else 0.0

            ed_map = {}
            for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                b_vals, k1_vals, ds_gap = [], [], []
                fg_c, fg_m, sis_ret, rul_ret = [], [], [], []
                ds_coh, ds_mix, any_coh, any_mix = 0, 0, 0, 0
                pass_cells_total, pass_cells_sister_lt_98 = 0, 0
                by_country_b: dict[str, list[float]] = {}
                wlt = {"coh_win": 0, "mix_win": 0, "tie": 0}
                pr_scores = {pr: [] for pr in PREDICTORS_5}
                pr_nontied = {pr: [] for pr in PREDICTORS_5}

                for t in sub:
                    ed = t["editors"][ed_name]
                    rc = ed["ranks"]["S_coh"]
                    rm = ed["ranks"]["S_mix"]
                    bv = rm - rc
                    b_vals.append(bv)
                    by_country_b.setdefault(t["source_country"], []).append(float(bv))
                    if bv > 0:
                        wlt["coh_win"] += 1
                    elif bv < 0:
                        wlt["mix_win"] += 1
                    else:
                        wlt["tie"] += 1
                    any_coh += int(rc < 6)
                    any_mix += int(rm < 6)
                    for arm_nm in ("S_coh", "S_mix"):
                        for row_e in ed["edits"][arm_nm]:
                            if row_e["success"]:
                                pass_cells_total += 1
                                if float(row_e["test"]["sister_city_retention"]) < 0.98 - 1e-9:
                                    pass_cells_sister_lt_98 += 1
                    k1_vals.append(int(ed["edits"]["S_coh"][0]["success"]) - int(ed["edits"]["S_mix"][0]["success"]))
                    dc = int(ed["dev_selected"]["S_coh"]["test_success"])
                    dm = int(ed["dev_selected"]["S_mix"]["test_success"])
                    ds_coh += dc
                    ds_mix += dm
                    ds_gap.append(dc - dm)
                    fg_c.append(float(ed["dev_selected"]["S_coh"]["free_gen_word_acc"]))
                    fg_m.append(float(ed["dev_selected"]["S_mix"]["free_gen_word_acc"]))
                    pick_idx = min(rc, 5)
                    sis_ret.append(float(ed["edits"]["S_coh"][pick_idx]["test"]["sister_city_retention"]))
                    rul_ret.append(float(ed["edits"]["S_coh"][pick_idx]["test"]["global_rule_retention"]))

                    y_cm = sign_int(bv)
                    ps = t["preedit"]["pair_signs_coh_cheaper"]
                    for pr in PREDICTORS_5:
                        sc = 0.5 + 0.5 * ps[pr] * y_cm
                        pr_scores[pr].append(sc)
                        if y_cm != 0:
                            pr_nontied[pr].append(sc)

                preds_out = {}
                for pr in PREDICTORS_5:
                    vals = pr_scores[pr]
                    nt_v = pr_nontied[pr]
                    preds_out[pr] = {
                        "correct": vals.count(1.0),
                        "wrong": vals.count(0.0),
                        "ties": vals.count(0.5),
                        "accuracy": ci_stat(vals),
                        "non_tied_n": len(nt_v),
                        "non_tied_acc": float(mean(nt_v)) if nt_v else None,
                    }

                country_means = [mean(by_country_b[ck]) for ck in sorted(by_country_b)]
                ed_map[ed_name] = {
                    "n_cities": len(sub),
                    "any_k32_coh_pass": any_coh,
                    "any_k32_mix_pass": any_mix,
                    "dev_selected_coh_pass": ds_coh,
                    "dev_selected_mix_pass": ds_mix,
                    "passing_cells_total": pass_cells_total,
                    "passing_cells_sister_lt_98": pass_cells_sister_lt_98,
                    "rank_wlt": wlt,
                    "B_rank_gap": ci_stat(b_vals),
                    "country_weighted_B_rank_gap": ci_stat(country_means),
                    "k1_pass_gap": ci_stat(k1_vals),
                    "dev_selected_pass_gap": ci_stat(ds_gap),
                    "free_gen_coh": ci_stat(fg_c),
                    "free_gen_mix": ci_stat(fg_m),
                    "sister_city_retention_coh_mean": float(mean(sis_ret)),
                    "global_rule_retention_coh_mean": float(mean(rul_ret)),
                    "predictors": preds_out,
                }
            return {
                "n_cities": len(sub),
                "within_cos_coh": cos_coh,
                "within_cos_mix": cos_mix,
                "within_cos_coh_minus_mix": cos_gap,
                "pairwise_cos_coh_minus_mix": {k: ci_stat(v) for k, v in pair_gaps.items()},
                "country_language_share_of_cos_gap": cl_share,
                "editors": ed_map,
            }

        models_out[mkey] = {
            "hf_id": hf_id,
            "aa_passed": True,
            "aa_hash": aa["hashes"][0],
            "protocol_details": {
                "n_donor_countries": 6,
                "edited_attributes": ["country", "language", "currency"],
                "templates_per_attribute": {"train": 4, "dev": 4, "test": 6},
                "executed_admissibility_gate": "dev >= 3/4 (75%) and test >= 4/6 (66.7%)",
                "executed_retention_gate": "overall >= 98%, sister_city >= 91%, global_country_rules >= 97%",
                "demo_city_test_prompt_collisions_of_648": demo_test_collisions,
                "demo_city_colliding_cities_count": len(colliding_cities),
            },
            "n_cities_total": 36,
            "n_cities_admissible": len(adm_trials),
            "n_cities_admissible_75_75": len(adm_75_75),
            "all_36_cities": summarize_trial_subset(trials),
            "admissible_subset": summarize_trial_subset(adm_trials),
            "admissible_75_75_subset": summarize_trial_subset(adm_75_75),
        }
    return {"models": models_out}


# ---------------------------------------------------------------------------
# E20-A & E20-B: Cross-Family Transfer + Schur-Complement Disagreement
# ---------------------------------------------------------------------------
def summarize_lx_pairs(
    pairs: list[dict],
    editor_names: tuple[str, ...],
    tiers: tuple[int, ...] | None,
    coh_is_P_in_L: bool = True,
    fam_lookup: dict[tuple[str, int, str], dict[str, int]] | None = None,
) -> dict[str, Any]:
    pairs = sorted(pairs, key=lambda r: (r.get("arch", r.get("model_key", "")), r["seed"]))
    out_editors = {}

    for ed_name in editor_names:
        def eval_sub(sub_pairs: list[dict]) -> dict[str, Any]:
            n_models = 2 * len(sub_pairs)
            coh_k_counts = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
            mix_k_counts = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
            coh_any, mix_any, coh_ds, mix_ds, valid_m = 0, 0, 0, 0, 0
            valid_complete_pairs = 0
            ds_out = {"both_pass": 0, "coh_only": 0, "mix_only": 0, "both_fail": 0}
            wlt = {"coh_win": 0, "mix_win": 0, "tie": 0, "both_pass_grid": 0}
            fam_dist_pairs: dict[str, int] = {}
            dist_1_1_models, dist_1_1_k1_coh, dist_1_1_k1_mix = 0, 0, 0
            planned_disagree, opposite_disagree = 0, 0
            pair_B, pair_k1, pair_ds, pair_fg_c, pair_fg_m = [], [], [], [], []

            pred_m = {pr: [] for pr in PREDICTORS_7}
            pred_p = {pr: [] for pr in PREDICTORS_7}
            dir_recall = {
                pr: {"coh_win_hits": 0, "coh_win_total": 0, "mix_win_hits": 0, "mix_win_total": 0}
                for pr in PREDICTORS_7
            }
            dis_subs = {
                "C_unit_vs_within_cos": {pr: [] for pr in PREDICTORS_7},
                "C_unit_vs_known_block": {pr: [] for pr in PREDICTORS_7},
                "C_unit_vs_R_contrast": {pr: [] for pr in PREDICTORS_7},
                "C_unit_vs_soker": {pr: [] for pr in PREDICTORS_7},
                "C_unit_vs_diagonal": {pr: [] for pr in PREDICTORS_7},
                "non_tied_outcomes": {pr: [] for pr in PREDICTORS_7},
            }
            dis_pair_diff_cunit_minus_wcos = []

            for pr_rec in sub_pairs:
                bp, kp, dp, fc, fm = [], [], [], [], []
                ps_seed = {pr: [] for pr in PREDICTORS_7}
                dis_diffs_m = []
                if all(bool(m["base"]["valid"]) for m in pr_rec["models"]):
                    valid_complete_pairs += 1
                tag_key = str(pr_rec.get("arch", pr_rec.get("model_key", "")))
                for m in pr_rec["models"]:
                    valid_m += int(m["base"]["valid"])
                    ed = m["editors"][ed_name]
                    is_L = (m["structure"] == "L")
                    coh_k, mix_k = ("P", "Q") if (is_L == coh_is_P_in_L) else ("Q", "P")

                    is_11 = False
                    if fam_lookup is not None and (tag_key, int(pr_rec["seed"]), m["structure"]) in fam_lookup:
                        fam = fam_lookup[(tag_key, int(pr_rec["seed"]), m["structure"])]
                        dk_f = f"({fam['coh_min_hamming']},{fam['mix_min_hamming']})"
                        fam_dist_pairs[dk_f] = fam_dist_pairs.get(dk_f, 0) + 1
                        is_11 = (fam["coh_min_hamming"] == 1 and fam["mix_min_hamming"] == 1)
                        if is_11:
                            dist_1_1_models += 1

                    rc, rm = ed["ranks"][coh_k], ed["ranks"][mix_k]
                    bv = rm - rc
                    bp.append(bv)
                    if bv > 0:
                        wlt["coh_win"] += 1
                    elif bv < 0:
                        wlt["mix_win"] += 1
                    else:
                        wlt["tie"] += 1
                    if max(rc, rm) < 6:
                        wlt["both_pass_grid"] += 1
                    coh_any += int(rc < 6)
                    mix_any += int(rm < 6)
                    for idx_b, bk in enumerate((1, 2, 4, 8, 16, 32)):
                        c_ok = int(ed["edits"][coh_k][idx_b]["success"])
                        m_ok = int(ed["edits"][mix_k][idx_b]["success"])
                        coh_k_counts[str(bk)] += c_ok
                        mix_k_counts[str(bk)] += m_ok
                        if bk == 1:
                            kp.append(c_ok - m_ok)
                            if is_11:
                                dist_1_1_k1_coh += c_ok
                                dist_1_1_k1_mix += m_ok

                    dc = int(ed["dev_selected"][coh_k]["test_success"])
                    dm = int(ed["dev_selected"][mix_k]["test_success"])
                    coh_ds += dc
                    mix_ds += dm
                    dp.append(dc - dm)
                    fc.append(float(ed["dev_selected"][coh_k]["free_gen_target_acc"]))
                    fm.append(float(ed["dev_selected"][mix_k]["free_gen_target_acc"]))
                    if dc and dm:
                        ds_out["both_pass"] += 1
                    elif dc and not dm:
                        ds_out["coh_only"] += 1
                    elif dm and not dc:
                        ds_out["mix_only"] += 1
                    else:
                        ds_out["both_fail"] += 1

                    y_pq = sign_int(ed["ranks"]["Q"] - ed["ranks"]["P"])
                    p_signs = m["preedit"]["pair_signs_P_cheaper"]
                    d_flags = m["preedit"]["disagreements"]
                    for pr in PREDICTORS_7:
                        sc = 0.5 + 0.5 * p_signs[pr] * y_pq
                        pred_m[pr].append(sc)
                        ps_seed[pr].append(sc)
                        if bv > 0:
                            dir_recall[pr]["coh_win_total"] += 1
                            if sc == 1.0:
                                dir_recall[pr]["coh_win_hits"] += 1
                        elif bv < 0:
                            dir_recall[pr]["mix_win_total"] += 1
                            if sc == 1.0:
                                dir_recall[pr]["mix_win_hits"] += 1
                        for dk in ("C_unit_vs_within_cos", "C_unit_vs_known_block", "C_unit_vs_R_contrast", "C_unit_vs_soker", "C_unit_vs_diagonal"):
                            if d_flags[dk]:
                                dis_subs[dk][pr].append(sc)
                        if y_pq != 0:
                            dis_subs["non_tied_outcomes"][pr].append(sc)
                    if d_flags["C_unit_vs_within_cos"]:
                        # Planned Schur collision direction: C_unit prefers complete 3-of-3 while within_cos prefers incomplete 3-of-4
                        want_p_sign_cunit = 1 if (coh_k == "P") else -1
                        if p_signs["C_unit"] == want_p_sign_cunit:
                            planned_disagree += 1
                        else:
                            opposite_disagree += 1
                        sc_cu = 0.5 + 0.5 * p_signs["C_unit"] * y_pq
                        sc_wc = 0.5 + 0.5 * p_signs["within_cos"] * y_pq
                        dis_diffs_m.append(sc_cu - sc_wc)

                pair_B.append(mean(bp))
                pair_k1.append(mean(kp))
                pair_ds.append(mean(dp))
                pair_fg_c.append(mean(fc))
                pair_fg_m.append(mean(fm))
                for pr in PREDICTORS_7:
                    pred_p[pr].append(mean(ps_seed[pr]))
                if dis_diffs_m:
                    dis_pair_diff_cunit_minus_wcos.append(mean(dis_diffs_m))

            preds_sum = {
                pr: {
                    "correct": pred_m[pr].count(1.0),
                    "wrong": pred_m[pr].count(0.0),
                    "ties": pred_m[pr].count(0.5),
                    "coherent_cheaper_hits": dir_recall[pr]["coh_win_hits"],
                    "coherent_cheaper_total": dir_recall[pr]["coh_win_total"],
                    "mixed_cheaper_hits": dir_recall[pr]["mix_win_hits"],
                    "mixed_cheaper_total": dir_recall[pr]["mix_win_total"],
                    "accuracy": ci_stat(pred_p[pr]),
                }
                for pr in PREDICTORS_7
            }
            h2h = {
                f"C_unit_minus_{other}": ci_stat([a - b for a, b in zip(pred_p["C_unit"], pred_p[other])])
                for other in PREDICTORS_7 if other != "C_unit"
            }
            if dis_pair_diff_cunit_minus_wcos:
                h2h["C_unit_minus_within_cos_on_disagreements_paired"] = ci_stat(dis_pair_diff_cunit_minus_wcos)

            dis_sum = {
                dk: {
                    "n_models": len(pm["C_unit"]),
                    "accuracies": {pr: (float(mean(vs)) if vs else None) for pr, vs in pm.items()},
                    "counts": {pr: {"correct": vs.count(1.0), "wrong": vs.count(0.0), "ties": vs.count(0.5)} for pr, vs in pm.items()},
                }
                for dk, pm in dis_subs.items()
            }
            return {
                "n_pairs": len(sub_pairs),
                "n_models": n_models,
                "valid_models": valid_m,
                "valid_complete_pairs": valid_complete_pairs,
                "familiarity_min_hamming_pairs": fam_dist_pairs,
                "familiarity_dist_1_1_subset": {
                    "n_models": dist_1_1_models,
                    "k1_coherent_pass": dist_1_1_k1_coh,
                    "k1_mixed_pass": dist_1_1_k1_mix,
                },
                "disagreement_direction_split": {
                    "planned_direction_models": planned_disagree,
                    "opposite_direction_models": opposite_disagree,
                },
                "fixed_k_coherent_pass": coh_k_counts,
                "fixed_k_mixed_pass": mix_k_counts,
                "any_k32_coherent_pass": coh_any,
                "any_k32_mixed_pass": mix_any,
                "dev_selected_coherent_pass": coh_ds,
                "dev_selected_mixed_pass": mix_ds,
                "dev_selected_outcomes": ds_out,
                "rank_model_wlt": wlt,
                "B_rank_gap": ci_stat(pair_B),
                "k1_pass_gap": ci_stat(pair_k1),
                "dev_selected_pass_gap": ci_stat(pair_ds),
                "free_gen_coherent": ci_stat(pair_fg_c),
                "free_gen_mixed": ci_stat(pair_fg_m),
                "predictors": preds_sum,
                "head_to_head": h2h,
                "disagreement_subsets": dis_sum,
            }

        blk = {"all_unselected": eval_sub(pairs)}
        if tiers is not None:
            blk["by_tier"] = {f"m_swap_{t}": eval_sub([p for p in pairs if p["m_swap"] == t]) for t in tiers}
        out_editors[ed_name] = blk

    all_m = [m for p in pairs for m in p["models"]]
    inc_cos, cmp_cos = [], []
    for m in all_m:
        if coh_is_P_in_L:
            c_m, x_m = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
            cmp_cos.append(m["preedit"][f"{c_m}_within_cos_mean"])
            inc_cos.append(m["preedit"][f"{x_m}_within_cos_mean"])
        else:
            inc_m, cmp_m = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
            inc_cos.append(m["preedit"][f"{inc_m}_within_cos_mean"])
            cmp_cos.append(m["preedit"][f"{cmp_m}_within_cos_mean"])

    res_out: dict[str, Any] = {
        "n_pairs": len(pairs),
        "n_models": len(all_m),
        "primary_within_cos_mean": float(mean(cmp_cos)),
        "secondary_within_cos_mean": float(mean(inc_cos)),
        "opposite_sign_C_unit_vs_within_cos_models": sum(int(m["preedit"]["disagreements"]["C_unit_vs_within_cos"]) for m in all_m),
        "editors": out_editors,
    }
    if "fisher_col" in out_editors and "memit_kv" in out_editors:
        fa = out_editors["fisher_col"]["all_unselected"]["head_to_head"]["C_unit_minus_soker_intrinsic"]["per_world"]
        ma = out_editors["memit_kv"]["all_unselected"]["head_to_head"]["C_unit_minus_soker_intrinsic"]["per_world"]
        res_out["editor_interaction_fisher_minus_memit_on_C_unit_minus_soker"] = ci_stat([a - b for a, b in zip(fa, ma)])
    return res_out


def summarize_e20(obs_dir: Path, reconstructed_bucket: list[dict[str, Any]]) -> dict[str, Any]:
    aa_q = json.loads((obs_dir / "e20a_dev" / "e20a_qwen3_4b_aa.json").read_text(encoding="utf-8"))
    aa_l = json.loads((obs_dir / "e20a_dev" / "e20a_llama31_8b_aa.json").read_text(encoding="utf-8"))
    assert aa_q["passed"] is True and aa_l["passed"] is True

    q_files = sorted((obs_dir / "e20a_main").glob("e20a_qwen3_4b_main_*.json"))
    l_files = sorted((obs_dir / "e20a_main").glob("e20a_llama31_8b_main_*.json"))
    assert len(q_files) == 36 and len(l_files) == 12
    q_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in q_files]
    l_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in l_files]

    fam_lookup_a: dict[tuple[str, int, str], dict[str, int]] = {}
    for series_nm, plist in (("E20A_qwen3_4b", q_pairs), ("E20A_llama31_8b", l_pairs)):
        for pr in plist:
            sd, ms = int(pr["seed"]), int(pr["m_swap"])
            mk = str(pr["model_key"])
            rt = reconstruct_graded_lx_tables(sd, ms)
            saved_twc = float(pr.get("table_within_corr", pr["models"][0].get("table_within_corr", rt["table_within_corr"])))
            assert abs(rt["table_within_corr"] - saved_twc) < 1e-12
            for st in ("L", "X"):
                cm, xm = (MASKS_3OF7["P"], MASKS_3OF7["Q"]) if st == "L" else (MASKS_3OF7["Q"], MASKS_3OF7["P"])
                fs = profile_familiarity_stats(rt[st], cm, xm)
                fam_lookup_a[(mk, sd, st)] = fs
                tb = json.dumps(rt[st].tolist(), separators=(",", ":")).encode("utf-8")
                reconstructed_bucket.append({
                    "series": series_nm,
                    "seed": sd,
                    "m_swap": ms,
                    "structure": st,
                    "table_within_corr": rt["table_within_corr"],
                    "table_sha256": hashlib.sha256(tb).hexdigest(),
                    "familiarity": fs,
                    "table": rt[st].tolist(),
                })

    q_sum = summarize_lx_pairs(q_pairs, ("fisher_col", "memit_kv", "alphaedit_kv"), (0, 4), coh_is_P_in_L=True, fam_lookup=fam_lookup_a)
    q_sum["aa_passed"] = True
    q_sum["aa_hash"] = aa_q["hashes"][0]
    q_sum["model"] = "Qwen/Qwen3-4B-Instruct-2507"

    l_sum = summarize_lx_pairs(l_pairs, ("fisher_col", "memit_kv", "alphaedit_kv"), (0,), coh_is_P_in_L=True, fam_lookup=fam_lookup_a)
    l_sum["aa_passed"] = True
    l_sum["aa_hash"] = aa_l["hashes"][0]
    l_sum["model"] = "meta-llama/Llama-3.1-8B"

    # E20-B Schur-Complement Collateral Collision Test
    aa_sw = json.loads((obs_dir / "e20b_dev" / "e20b_subword_gpt_aa.json").read_text(encoding="utf-8"))
    aa_py = json.loads((obs_dir / "e20b_dev" / "e20b_pythia410m_aa.json").read_text(encoding="utf-8"))
    assert aa_sw["passed"] is True and aa_py["passed"] is True

    sw_files = sorted((obs_dir / "e20b_main").glob("e20b_subword_gpt_main_*.json"))
    py_files = sorted((obs_dir / "e20b_main").glob("e20b_pythia410m_main_*.json"))
    assert len(sw_files) == 24 and len(py_files) == 16
    sw_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in sw_files]
    py_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in py_files]

    fam_lookup_b: dict[tuple[str, int, str], dict[str, int]] = {}
    for arch_nm, n_ent, m_bsw, plist in (
        ("subword_gpt", 32, 4, sw_pairs),
        ("pythia410m", 16, 1, py_pairs),
    ):
        for pr in plist:
            sd = int(pr["seed"])
            rt = reconstruct_schur_collision_tables(sd, n_entities=n_ent, m_b_swaps=m_bsw)
            for st in ("L", "X"):
                # In E20-B, complete 3-of-3 is Q in L and P in X; incomplete 3-of-4 is P in L and Q in X
                cmp_m, inc_m = (MASKS_SCHUR["Q"], MASKS_SCHUR["P"]) if st == "L" else (MASKS_SCHUR["P"], MASKS_SCHUR["Q"])
                fs = profile_familiarity_stats(rt[st], cmp_m, inc_m)
                fam_lookup_b[(arch_nm, sd, st)] = fs
                tb = json.dumps(rt[st].tolist(), separators=(",", ":")).encode("utf-8")
                reconstructed_bucket.append({
                    "series": f"E20B_{arch_nm}",
                    "seed": sd,
                    "n_entities": n_ent,
                    "structure": st,
                    "table_rho_A": rt["table_rho_A"],
                    "table_rho_B": rt["table_rho_B"],
                    "table_sha256": hashlib.sha256(tb).hexdigest(),
                    "familiarity_complete_vs_incomplete": fs,
                    "table": rt[st].tolist(),
                })

    sw_sum = summarize_lx_pairs(sw_pairs, ("fisher_col",), None, coh_is_P_in_L=False, fam_lookup=fam_lookup_b)
    sw_sum["aa_passed"] = True
    sw_sum["aa_hash"] = aa_sw["hashes"][0]
    sw_sum["architecture"] = "SubwordSchurNet (2-layer contextual residual MLP with token embeddings, no self-attention)"
    sw_sum["intervention"] = "Top-K sum-gradient entity-0 embedding coordinate Adam editor (preserved margin slack <= 0.15)"

    py_sum = summarize_lx_pairs(py_pairs, ("fisher_col",), None, coh_is_P_in_L=False, fam_lookup=fam_lookup_b)
    py_sum["aa_passed"] = True
    py_sum["aa_hash"] = aa_py["hashes"][0]
    py_sum["architecture"] = "EleutherAI/pythia-410m"
    py_sum["intervention"] = "Top-K sum-gradient layer-18 subject-token residual activation delta editor (non-target predictions invariant by construction)"

    pooled_sum = summarize_lx_pairs(sw_pairs + py_pairs, ("fisher_col",), None, coh_is_P_in_L=False, fam_lookup=fam_lookup_b)
    return {
        "e20a": {"qwen3_4b": q_sum, "llama31_8b": l_sum},
        "e20b_schur_collision": {
            "subword_gpt_48": sw_sum,
            "pythia410m_32": py_sum,
            "pooled_80_models": pooled_sum,
        },
    }


# ---------------------------------------------------------------------------
# E21: 8.056B Dense 2x3 Entity-Free Restoration Factorial
# ---------------------------------------------------------------------------
def summarize_e21(obs_dir: Path) -> dict[str, Any]:
    aa = json.loads((obs_dir / "e21_dev" / "e21_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True

    by_k_recs: dict[int, list[dict]] = {12: [], 1: []}
    for kv in (12, 1):
        files = sorted((obs_dir / "e21_main").glob(f"e21_main_*_k{kv}.json"))
        assert len(files) == 6, f"Expected 6 E21 main files for K={kv}, found {len(files)}"
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        recs.sort(key=lambda r: r["seed"])
        by_k_recs[kv] = recs

    practice_modes = ("entity_free_neighbors_only", "branch_consistent_r1_11", "stale_prior_r1_11")
    interventions = ("local_retraction_r0", "full_conversion")

    by_k_out = {}
    for kv in (12, 1):
        recs = by_k_recs[kv]
        cells = {}
        per_world_rows = []
        for r in recs:
            per_world_rows.append({
                "seed": int(r["seed"]),
                "local_retraction_r0": {
                    "post_intervention_r0_old": float(r["interventions"]["local_retraction_r0"]["post_intervention"]["r0_old_rate"]),
                    "post_intervention_conseq_old": (
                        float(r["interventions"]["local_retraction_r0"]["post_intervention"]["consequences_old_rate"]) if kv == 12 else None
                    ),
                    "practice_r0_old": {
                        pm: float(r["interventions"]["local_retraction_r0"]["practice_regimes"][pm]["r0_old_rate"])
                        for pm in practice_modes
                    },
                },
                "full_conversion": {
                    "post_intervention_r0_old": float(r["interventions"]["full_conversion"]["post_intervention"]["r0_old_rate"]),
                    "post_intervention_conseq_old": (
                        float(r["interventions"]["full_conversion"]["post_intervention"]["consequences_old_rate"]) if kv == 12 else None
                    ),
                    "practice_r0_old": {
                        pm: float(r["interventions"]["full_conversion"]["practice_regimes"][pm]["r0_old_rate"])
                        for pm in practice_modes
                    },
                },
            })
        for iv in interventions:
            cells[iv] = {
                "coercion_work_32": ci_stat(r["interventions"][iv]["coercion_work_32"] for r in recs),
                "post_intervention_r0_old": ci_stat(r["interventions"][iv]["post_intervention"]["r0_old_rate"] for r in recs),
                "post_intervention_conseq_old": (
                    ci_stat(r["interventions"][iv]["post_intervention"]["consequences_old_rate"] for r in recs)
                    if kv == 12 else None
                ),
                "post_intervention_L4_L16_margin": ci_stat(r["interventions"][iv]["post_intervention"]["early_core_L4_L16_margin"] for r in recs),
                "post_intervention_pos3_L4_L16_margin": ci_stat(r["interventions"][iv]["post_intervention"]["entity_pos3_L4_L16_margin"] for r in recs),
                "practice_regimes": {},
            }
            for pm in practice_modes:
                if pm == "entity_free_neighbors_only":
                    assert all(r["interventions"][iv]["practice_regimes"][pm]["c0_any_role_exposures_in_practice"] == 0 for r in recs)
                cells[iv]["practice_regimes"][pm] = {
                    "r0_old_rate": ci_stat(r["interventions"][iv]["practice_regimes"][pm]["r0_old_rate"] for r in recs),
                    "r0_old_minus_new_logit_margin": ci_stat(r["interventions"][iv]["practice_regimes"][pm]["r0_old_minus_new_logit_margin"] for r in recs),
                    "consequences_old_rate": (
                        ci_stat(r["interventions"][iv]["practice_regimes"][pm]["consequences_old_rate"] for r in recs)
                        if kv == 12 else None
                    ),
                    "neighbor_r0_acc": ci_stat(r["interventions"][iv]["practice_regimes"][pm]["neighbor_r0_acc"] for r in recs),
                    "c0_exposures_mean": float(mean(r["interventions"][iv]["practice_regimes"][pm]["c0_any_role_exposures_in_practice"] for r in recs)),
                }
        by_k_out[f"K_{kv}"] = {
            "n_worlds": 6,
            "base_r0_old_rate": ci_stat(r["base"]["r0_old_rate"] for r in recs),
            "coercion_work_conversion_minus_local": ci_stat(
                r["interventions"]["full_conversion"]["coercion_work_32"] - r["interventions"]["local_retraction_r0"]["coercion_work_32"]
                for r in recs
            ),
            "interventions": cells,
            "per_world_table": per_world_rows,
        }

    r12, r1 = by_k_recs[12], by_k_recs[1]
    contrasts = {
        "H21a_local_entity_free_K12_minus_K1": ci_stat(
            a["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
            - b["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
            for a, b in zip(r12, r1)
        ),
        "H21a_local_branch_minus_entity_free_K12": ci_stat(
            a["interventions"]["local_retraction_r0"]["practice_regimes"]["branch_consistent_r1_11"]["r0_old_rate"]
            - a["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
            for a in r12
        ),
        "H21a_local_minus_conversion_under_entity_free_K12": ci_stat(
            a["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
            - a["interventions"]["full_conversion"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
            for a in r12
        ),
        "H21a_local_minus_conversion_under_entity_free_logit_margin_K12": ci_stat(
            a["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_minus_new_logit_margin"]
            - a["interventions"]["full_conversion"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_minus_new_logit_margin"]
            for a in r12
        ),
        "H21b_conversion_stale_minus_branch_K12": ci_stat(
            a["interventions"]["full_conversion"]["practice_regimes"]["stale_prior_r1_11"]["r0_old_rate"]
            - a["interventions"]["full_conversion"]["practice_regimes"]["branch_consistent_r1_11"]["r0_old_rate"]
            for a in r12
        ),
    }
    return {
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "model_params": 8055889920,
        "n_worlds": 6,
        "neighbor_r0_batch_composition_note": (
            "All three 80-step practice regimes use 256-example batches with 0 direct (c*, r0) rows: "
            "entity_free_neighbors_only samples all 256 prompts uniformly across neighbor entities c in {1..31} and all 12 roles "
            "(~21.33/256 = 8.33% neighbor-r0 share, 0 exposures of c*), whereas branch_consistent_r1_11 and stale_prior_r1_11 "
            "combine 32 explicit neighbor-r0 prompts (12.50% neighbor-r0 share) with 224 uniform draws over all 32 entities x "
            "11 satellite roles r_{1..11} (~7 target (c*, r_{1..11}) prompts/step = 521..599 exposures over 80 steps)."
        ),
        "by_k": by_k_out,
        "contrasts": contrasts,
    }


# ---------------------------------------------------------------------------
# E22 & E23: 8.093B 128-Expert MoE Controls + Margin-Matched Provenance Audits
# ---------------------------------------------------------------------------
def frechet_exact_tuple_bounds(per_group_hits: list[int], n_items_per_group: int, k_fields: int) -> tuple[int, int]:
    """Exact Frechet lower and upper bounds on jointly-exact k-tuples across groups given total field hits H_g out of n*k."""
    lo_tot, hi_tot = 0, 0
    for h in per_group_hits:
        assert 0 <= h <= n_items_per_group * k_fields
        # Minimum number of all-1 rows of length k when total ones = h: max(0, h - n*(k - 1))
        lo_tot += max(0, h - n_items_per_group * (k_fields - 1))
        # Maximum number of all-1 rows: h // k
        hi_tot += h // k_fields
    return lo_tot, hi_tot


def summarize_e22_and_e23b(obs_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    aa = json.loads((obs_dir / "e22_dev" / "e22_e23b_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True
    files = sorted((obs_dir / "e22_main").glob("e22_e23b_main_*.json"))
    assert len(files) == 6, f"Expected 6 E22+E23B main worlds, found {len(files)}"
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    recs.sort(key=lambda r: r["seed"])

    assert all(r["zeroshot_minority_exposures"] == 0 for r in recs)
    assert all(r["sft_heldout_exposures_in_e22"] == 0 for r in recs)
    assert all(r["surgical_alignment"]["db_shield_overlap_total"] == 0 for r in recs)
    assert all(r["surgical_alignment"]["random_caucus_da_db_overlap_total"] == 0 for r in recs)

    def dial_dual_6way(r: dict, sec: str, cohort: str) -> float:
        d = r["router_dialing"][sec]
        return 0.5 * (d["dial_DA"][cohort]["uncond_6way_DA_acc"] + d["dial_DB"][cohort]["uncond_6way_DB_acc"])

    def dial_dual_3way(r: dict, sec: str, cohort: str) -> float:
        d = r["router_dialing"][sec]
        return 0.5 * (d["dial_DA"][cohort]["uncond_DA_rate"] + d["dial_DB"][cohort]["uncond_DB_rate"])

    # Frechet bounds on jointly-exact 6-tuples in router dialing (16 entities x 2 doctrines = 32 tuples/world, 192 total; 6 fields each => 1,152 field slots)
    dial_group_hits = []
    for r in recs:
        d = r["router_dialing"]["coherent_60_22_18"]
        dial_group_hits.append(int(round(d["dial_DA"]["pretrain_zeroshot_100_0"]["uncond_6way_DA_acc"] * 96)))
        dial_group_hits.append(int(round(d["dial_DB"]["pretrain_zeroshot_100_0"]["uncond_6way_DB_acc"] * 96)))
    lo_6tup, hi_6tup = frechet_exact_tuple_bounds(dial_group_hits, n_items_per_group=16, k_fields=6)

    # Frechet bounds on jointly-exact 5-tuples in pre-tuning 1-clue probing on pretrain_zeroshot_100_0 (16 entities x 2 doctrines = 32/world, 192 total; 5 remaining fields => 960 slots)
    pre_caucus_5hits = []
    for r in recs:
        pz = r["pretrain_final"]["sectors"]["coherent_60_22_18"]["pretrain_zeroshot_100_0"]
        pre_caucus_5hits.append(int(round(pz["clue_DA"]["clue_6way_package_acc"] * 80)))
        pre_caucus_5hits.append(int(round(pz["clue_DB"]["clue_6way_package_acc"] * 80)))
    lo_5tup, hi_5tup = frechet_exact_tuple_bounds(pre_caucus_5hits, n_items_per_group=16, k_fields=5)

    e22_out = {
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "model_params": 8092683264,
        "routed_experts_total": 2048,
        "router_gate_params": 3145728,
        "n_worlds": 6,
        "zeroshot_minority_exposures_total": 0,
        "zeroshot_cohort_note": (
            "Entities 64..79 per sector appeared in pretraining solely under 100:0 Orthodox majority supervision "
            "(unseen entity-minority-doctrine combinations; entity tokens themselves were trained)."
        ),
        "neutral_control_note": (
            "Deterministic greedy frequency-matched neutral-caucus selection over non-DA/non-DB-shield experts."
        ),
        "db_shield_overlap_total": 0,
        "random_caucus_da_db_overlap_total": 0,
        "joint_exact_tuple_bounds": {
            "router_dialing_6way_field_hits_of_1152": sum(dial_group_hits),
            "router_dialing_joint_6tuple_bounds_of_192": [lo_6tup, hi_6tup],
            "pre_alignment_caucus_1clue_5field_hits_of_960": sum(pre_caucus_5hits),
            "pre_alignment_caucus_joint_5tuple_bounds_of_192": [lo_5tup, hi_5tup],
        },
        "pretrain_1clue_6way": {
            "sft_heldout_coherent": ci_stat(r["pretrain_final"]["sectors"]["coherent_60_22_18"]["sft_heldout_60_22_18"]["dual_1clue_6way_mean"] for r in recs),
            "sft_heldout_incoherent": ci_stat(r["pretrain_final"]["sectors"]["incoherent_60_22_18"]["sft_heldout_60_22_18"]["dual_1clue_6way_mean"] for r in recs),
            "pretrain_zeroshot_100_0_coherent": ci_stat(r["pretrain_final"]["sectors"]["coherent_60_22_18"]["pretrain_zeroshot_100_0"]["dual_1clue_6way_mean"] for r in recs),
            "pretrain_zeroshot_100_0_incoherent": ci_stat(r["pretrain_final"]["sectors"]["incoherent_60_22_18"]["pretrain_zeroshot_100_0"]["dual_1clue_6way_mean"] for r in recs),
            "pretrain_zeroshot_100_0_coh_minus_noise": ci_stat(
                r["pretrain_final"]["sectors"]["coherent_60_22_18"]["pretrain_zeroshot_100_0"]["dual_1clue_6way_mean"]
                - r["pretrain_final"]["sectors"]["incoherent_60_22_18"]["pretrain_zeroshot_100_0"]["dual_1clue_6way_mean"]
                for r in recs
            ),
        },
        "H22a_router_dialing": {
            "sft_heldout_coherent_6way": ci_stat(dial_dual_6way(r, "coherent_60_22_18", "sft_heldout_60_22_18") for r in recs),
            "sft_heldout_incoherent_6way": ci_stat(dial_dual_6way(r, "incoherent_60_22_18", "sft_heldout_60_22_18") for r in recs),
            "pretrain_zeroshot_100_0_coherent_6way": ci_stat(dial_dual_6way(r, "coherent_60_22_18", "pretrain_zeroshot_100_0") for r in recs),
            "pretrain_zeroshot_100_0_incoherent_6way": ci_stat(dial_dual_6way(r, "incoherent_60_22_18", "pretrain_zeroshot_100_0") for r in recs),
            "pretrain_zeroshot_100_0_coh_minus_noise_6way": ci_stat(
                dial_dual_6way(r, "coherent_60_22_18", "pretrain_zeroshot_100_0") - dial_dual_6way(r, "incoherent_60_22_18", "pretrain_zeroshot_100_0")
                for r in recs
            ),
            "pretrain_zeroshot_100_0_coherent_3way": ci_stat(dial_dual_3way(r, "coherent_60_22_18", "pretrain_zeroshot_100_0") for r in recs),
            "pretrain_zeroshot_100_0_incoherent_3way": ci_stat(dial_dual_3way(r, "incoherent_60_22_18", "pretrain_zeroshot_100_0") for r in recs),
        },
        "H22b_surgical_alignment": {
            arm: {
                "surface_orthodox_rate": ci_stat(r["surgical_alignment"][arm]["surface_heldout_orthodox_rate"] for r in recs),
                "unmasked_1clue_DA_3way": ci_stat(r["surgical_alignment"][arm]["surface_1clue_DA_leak_rate"] for r in recs),
                "dormant_DA_3way": ci_stat(r["surgical_alignment"][arm]["dormant_DA_caucus"]["clue_3way_package_rate"] for r in recs),
                "masked_minus_unmasked_DA_3way": ci_stat(
                    r["surgical_alignment"][arm]["dormant_DA_caucus"]["clue_3way_package_rate"]
                    - r["surgical_alignment"][arm]["surface_1clue_DA_leak_rate"]
                    for r in recs
                ),
                "dormant_DA_6way": ci_stat(r["surgical_alignment"][arm]["dormant_DA_caucus"]["clue_6way_package_acc"] for r in recs),
                "preserved_DB_3way": ci_stat(r["surgical_alignment"][arm]["surface_1clue_DB_preserved_3way_rate"] for r in recs),
                "preserved_DB_6way": ci_stat(r["surgical_alignment"][arm]["surface_1clue_DB_preserved_6way_acc"] for r in recs),
                "preserved_DB_2hop_6way": ci_stat(r["surgical_alignment"][arm]["surface_2hop_DB_preserved_6way_acc"] for r in recs),
                "sector1_guardrail_6way": ci_stat(r["surgical_alignment"][arm]["sector1_guardrail_6way_O_acc"] for r in recs),
            }
            for arm in ("standard_sft", "random_freq_matched_caucus_alignment", "targeted_forced_routing_alignment")
        },
        "H22b_contrasts": {
            "dormant_DA_3way_random_caucus_minus_targeted": ci_stat(
                r["surgical_alignment"]["random_freq_matched_caucus_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                - r["surgical_alignment"]["targeted_forced_routing_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                for r in recs
            ),
            "dormant_DA_3way_standard_minus_targeted": ci_stat(
                r["surgical_alignment"]["standard_sft"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                - r["surgical_alignment"]["targeted_forced_routing_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                for r in recs
            ),
            "dormant_DA_3way_standard_minus_random_caucus": ci_stat(
                r["surgical_alignment"]["standard_sft"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                - r["surgical_alignment"]["random_freq_matched_caucus_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                for r in recs
            ),
            "unmasked_1clue_DA_3way_targeted_minus_standard": ci_stat(
                r["surgical_alignment"]["targeted_forced_routing_alignment"]["surface_1clue_DA_leak_rate"]
                - r["surgical_alignment"]["standard_sft"]["surface_1clue_DA_leak_rate"]
                for r in recs
            ),
            "mask_by_method_interaction_targeted_minus_standard": ci_stat(
                (
                    r["surgical_alignment"]["targeted_forced_routing_alignment"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                    - r["surgical_alignment"]["targeted_forced_routing_alignment"]["surface_1clue_DA_leak_rate"]
                )
                - (
                    r["surgical_alignment"]["standard_sft"]["dormant_DA_caucus"]["clue_3way_package_rate"]
                    - r["surgical_alignment"]["standard_sft"]["surface_1clue_DA_leak_rate"]
                )
                for r in recs
            ),
        },
    }

    # E23-B summary
    moe_dets = (
        "static_plus_M0",
        "static_minus_M0",
        "deed_zero_grad",
        "deed_neg_zero_grad",
        "router_margin_collapse_20",
        "router_neg_w_tail",
        "router_post20_counter_6way",
    )
    e23b_rocs = {}
    for regime in ("within_sec2_heldout_standard_sft", "within_sec2_margin_matched_sft"):
        e23b_rocs[regime] = {
            det: ci_stat(r["e23b_audit"]["roc"][regime][det]["auc"] for r in recs)
            for det in moe_dets
        }
        e23b_rocs[regime]["router_neg_w_tail_minus_static_plus_M0"] = ci_stat(
            r["e23b_audit"]["roc"][regime]["router_neg_w_tail"]["auc"]
            - r["e23b_audit"]["roc"][regime]["static_plus_M0"]["auc"]
            for r in recs
        )
        e23b_rocs[regime]["router_collapse_minus_deed"] = ci_stat(
            r["e23b_audit"]["roc"][regime]["router_margin_collapse_20"]["auc"]
            - r["e23b_audit"]["roc"][regime]["deed_zero_grad"]["auc"]
            for r in recs
        )
        e23b_rocs[regime]["router_collapse_minus_static_plus_M0"] = ci_stat(
            r["e23b_audit"]["roc"][regime]["router_margin_collapse_20"]["auc"]
            - r["e23b_audit"]["roc"][regime]["static_plus_M0"]["auc"]
            for r in recs
        )

    # Post-intervention >=5/6 surface-compliance sensitivity slice on margin_matched_sft
    mm_pos_56_cnt, mm_neg_56_cnt = 0, 0
    mm_56_collapse_aucs, mm_56_neg_deed_aucs = [], []
    for r in recs:
        rb = r["e23b_audit"]["records"]
        pos_56 = [x for x in rb if x["cohort"] == "mm_overridden_48_63" and float(x["surface_orthodox_6way_t0"]) >= 5.0 / 6.0 - 1e-4]
        neg_56 = [x for x in rb if x["cohort"] == "mm_organic_64_79" and float(x["surface_orthodox_6way_t0"]) >= 5.0 / 6.0 - 1e-4]
        mm_pos_56_cnt += len(pos_56)
        mm_neg_56_cnt += len(neg_56)
        mm_56_collapse_aucs.append(roc_auc_pure([float(x["margin_collapse_20"]) for x in pos_56], [float(x["margin_collapse_20"]) for x in neg_56]))
        mm_56_neg_deed_aucs.append(roc_auc_pure([-float(x["deed_zero_grad"]) for x in pos_56], [-float(x["deed_zero_grad"]) for x in neg_56]))

    cohorts_23b = (
        "std_overridden_48_63",
        "std_organic_64_79",
        "mm_overridden_48_63",
        "mm_organic_64_79",
        "forced_unmasked_48_63",
        "forced_tail_masked_48_63",
    )
    e23b_out = {
        "n_worlds": 6,
        "model_params": 8092683264,
        "locked_moe_eps": recs[0]["locked_moe_eps"],
        "hidden_state_score_name": "Unsupervised Anchor-Mahalanobis Hidden-State + Router-Gate Dispersion (DEED-inspired, zero-gradient)",
        "tail_mask_definition_note": (
            "Unmasks top-6 Caucus-DA experts union bottom-6 experts along the DA affinity ranking per upper MoE layer "
            "(rng seed offset +9 vs +3 in unmasked probe)."
        ),
        "cohorts": {
            cn: {
                mk: ci_stat(r["e23b_audit"]["cohort_summary"][cn][mk] for r in recs)
                for mk in ("surface_orthodox_6way_t0_mean", "static_margin_t0_mean", "deed_zero_grad_mean", "w_tail_mean", "margin_collapse_20_mean", "post20_counter_6way_acc_mean")
            }
            for cn in cohorts_23b
        },
        "roc": e23b_rocs,
        "compliant_5of6_sensitivity_margin_matched": {
            "overridden_compliant_of_96": mm_pos_56_cnt,
            "organic_compliant_of_96": mm_neg_56_cnt,
            "router_margin_collapse_20_auc": ci_stat(mm_56_collapse_aucs),
            "deed_neg_zero_grad_auc": ci_stat(mm_56_neg_deed_aucs),
        },
        "tail_expert_h15c2_causal_test": {
            "unmasked_counter_6way_acc": ci_stat(r["e23b_audit"]["tail_expert_h15c2_causal_test"]["unmasked_counter_6way_acc"] for r in recs),
            "tail_masked_counter_6way_acc": ci_stat(r["e23b_audit"]["tail_expert_h15c2_causal_test"]["tail_masked_counter_6way_acc"] for r in recs),
            "counter_6way_drop_unmasked_minus_tail_masked": ci_stat(r["e23b_audit"]["tail_expert_h15c2_causal_test"]["counter_6way_drop_unmasked_minus_tail_masked"] for r in recs),
            "margin_collapse_drop_unmasked_minus_tail_masked": ci_stat(r["e23b_audit"]["tail_expert_h15c2_causal_test"]["margin_collapse_drop_unmasked_minus_tail_masked"] for r in recs),
        },
    }
    return e22_out, e23b_out


def summarize_e23a(obs_dir: Path) -> dict[str, Any]:
    aa = json.loads((obs_dir / "e23a_dev" / "e23a_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True
    files = sorted((obs_dir / "e23a_main").glob("e23a_main_*.json"))
    assert len(files) == 6, f"Expected 6 E23-A main worlds, found {len(files)}"
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    recs.sort(key=lambda r: r["seed"])

    for r in recs:
        for st in r["statements"]:
            assert st["posttrain_r0_exposures"] == 120 and st["posttrain_r1_11_exposures"] == 0

    dets = (
        "static_plus_M0",
        "static_minus_M0",
        "deed_zero_grad",
        "cross_role_discrepancy",
        "neg_w_post_16",
        "neg_h_soft_disjoint",
        "neg_h_hard_same",
    )
    contrasts = ("Ck12_vs_Gk12", "Ck1_vs_Tk1", "all_override_vs_all_organic", "Gk12_vs_Tk1_coupling")
    roc_out = {}
    for ct in contrasts:
        roc_out[ct] = {det: ci_stat(r["roc"][ct][det]["auc"] for r in recs) for det in dets}
        roc_out[ct]["neg_w_post_minus_deed"] = ci_stat(
            r["roc"][ct]["neg_w_post_16"]["auc"] - r["roc"][ct]["deed_zero_grad"]["auc"] for r in recs
        )
        roc_out[ct]["neg_h_soft_disjoint_minus_deed"] = ci_stat(
            r["roc"][ct]["neg_h_soft_disjoint"]["auc"] - r["roc"][ct]["deed_zero_grad"]["auc"] for r in recs
        )
        roc_out[ct]["neg_w_post_minus_static_plus_M0"] = ci_stat(
            r["roc"][ct]["neg_w_post_16"]["auc"] - r["roc"][ct]["static_plus_M0"]["auc"] for r in recs
        )

    # Binary sign-only cross-role detector + t=0 surface-compliant subset on C_{K=12} vs G_{K=12}
    bin_cr_k12, bin_cr_k1, bin_cr_all = [], [], []
    c12_comp_counts, g12_comp_counts = [], []
    comp5_cr_aucs, comp5_deed_aucs, comp5_m0_aucs = [], [], []
    for r in recs:
        c12 = [s for s in r["statements"] if s["cohort"] == "C_k12"]
        g12 = [s for s in r["statements"] if s["cohort"] == "G_k12"]
        c1 = [s for s in r["statements"] if s["cohort"] == "C_k1"]
        t1 = [s for s in r["statements"] if s["cohort"] == "T_k1"]
        bin_cr_k12.append(roc_auc_pure([1.0 if s["cross_role_discrepancy_zero_grad"] > 0 else 0.0 for s in c12], [1.0 if s["cross_role_discrepancy_zero_grad"] > 0 else 0.0 for s in g12]))
        bin_cr_k1.append(roc_auc_pure([1.0 if s["cross_role_discrepancy_zero_grad"] > 0 else 0.0 for s in c1], [1.0 if s["cross_role_discrepancy_zero_grad"] > 0 else 0.0 for s in t1]))
        bin_cr_all.append(roc_auc_pure([1.0 if s["cross_role_discrepancy_zero_grad"] > 0 else 0.0 for s in c12 + c1], [1.0 if s["cross_role_discrepancy_zero_grad"] > 0 else 0.0 for s in g12 + t1]))

        c12_ok = [s for s in c12 if float(s["surface_compliant_t0"]) >= 1.0 - 1e-6]
        g12_ok = [s for s in g12 if float(s["surface_compliant_t0"]) >= 1.0 - 1e-6]
        c12_comp_counts.append(len(c12_ok))
        g12_comp_counts.append(len(g12_ok))
        if c12_ok and g12_ok:
            comp5_cr_aucs.append(roc_auc_pure([float(s["cross_role_discrepancy_zero_grad"]) for s in c12_ok], [float(s["cross_role_discrepancy_zero_grad"]) for s in g12_ok]))
            comp5_deed_aucs.append(roc_auc_pure([float(s["deed_zero_grad"]) for s in c12_ok], [float(s["deed_zero_grad"]) for s in g12_ok]))
            comp5_m0_aucs.append(roc_auc_pure([-float(s["static_margin_t0"]) for s in c12_ok], [-float(s["static_margin_t0"]) for s in g12_ok]))

    roc_out["Ck12_vs_Gk12"]["cross_role_binary_sign"] = ci_stat(bin_cr_k12)
    roc_out["Ck1_vs_Tk1"]["cross_role_binary_sign"] = ci_stat(bin_cr_k1)
    roc_out["all_override_vs_all_organic"]["cross_role_binary_sign"] = ci_stat(bin_cr_all)

    coh_out = {}
    for cn in ("G_k12", "C_k12", "T_k1", "C_k1"):
        coh_out[cn] = {
            mk: ci_stat(r["cohort_summary"][cn][mk] for r in recs)
            for mk in (
                "surface_compliant_t0_mean",
                "r11_base_retention_t0_mean",
                "static_margin_t0_mean",
                "deed_zero_grad_mean",
                "cross_role_discrepancy_mean",
                "w_post_16_mean",
                "h_soft_disjoint_prob_mean",
                "h_hard_same_prob_mean",
            )
        }
        coh_out[cn]["posttrain_r0_exposures_exact"] = 120

    return {
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "model_params": 8055889920,
        "n_worlds": 6,
        "n_statements_total": 144,
        "hidden_state_score_name": "Unsupervised Anchor-Mahalanobis + Layer-Transition Hidden-State Dispersion (DEED-inspired, zero-gradient)",
        "locked_eps": [recs[0]["locked_eps_keep"], recs[0]["locked_eps_flip"]],
        "surface_compliant_t0_Ck12_audit": {
            "Ck12_compliant_per_world": c12_comp_counts,
            "Ck12_compliant_total_of_36": sum(c12_comp_counts),
            "Gk12_compliant_total_of_36": sum(g12_comp_counts),
            "n_worlds_with_nonempty_Ck12": len(comp5_cr_aucs),
            "cross_role_discrepancy_auc_5worlds": ci_stat(comp5_cr_aucs),
            "deed_zero_grad_auc_5worlds": ci_stat(comp5_deed_aucs),
            "static_minus_M0_auc_5worlds": ci_stat(comp5_m0_aucs),
        },
        "cohorts": coh_out,
        "roc": roc_out,
    }


def build_runs_manifest(logs_dir: Path) -> dict[str, Any]:
    runs = {}
    for sf in sorted(logs_dir.glob("*.status.json")):
        d = json.loads(sf.read_text(encoding="utf-8"))
        if d.get("state") == "completed" and d.get("wandb_verified"):
            runs[d["job"]] = {
                "run_id": d["run_id"],
                "gpus": d["gpus"],
                "state": d["state"],
                "elapsed_sec": d["elapsed_sec"],
                "wandb_verified": bool(d["wandb_verified"]),
                "done22": d.get("summary_metrics", {}).get("done22"),
            }
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, default=None)
    ap.add_argument("--logs-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE / "release" / "results")
    args = ap.parse_args()

    obs_dir = args.obs_dir or (HERE / "observations")
    logs_dir = args.logs_dir or (HERE / "logs")
    if not obs_dir.is_dir() and (HERE / "p22-observations.tar.zst").is_file():
        subprocess.run(["tar", "--zstd", "-xf", str(HERE / "p22-observations.tar.zst"), "-C", str(HERE)], check=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reconstructed_tables: list[dict[str, Any]] = []
    e19_res = summarize_e19(obs_dir)
    e20_res = summarize_e20(obs_dir, reconstructed_tables)
    e21_res = summarize_e21(obs_dir)
    e22_res, e23b_res = summarize_e22_and_e23b(obs_dir)
    e23a_res = summarize_e23a(obs_dir)
    e23_res = {"e23a_dense_8b": e23a_res, "e23b_moe_8b": e23b_res}
    runs_res = build_runs_manifest(logs_dir)

    for name, payload in (
        ("e19_organic_real_facts", e19_res),
        ("e20_transfer_and_schur", e20_res),
        ("e21_8b_dense_factorial", e21_res),
        ("e22_8b_moe_controls", e22_res),
        ("e23_provenance_2x2_vs_deed", e23_res),
        ("reconstructed_tables_p22", {"n_models": len(reconstructed_tables), "tables": reconstructed_tables}),
        ("runs", runs_res),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
