"""Deterministic aggregator for Series P21 (E16, E17, E18) raw observations into release/results JSONs.

Includes:
  - Exact 2^8 = 256 active-set KKT recomputation of all 1,800 E17 box-constrained slack QPs from saved 8x8 gram_unit matrices
    (preserving qp_saved_approx alongside exact recomputed costs, plus tau=0.50 full-QP vs. mean-cosine nonlinear-order accuracy).
  - Deterministic reconstruction and export of all E16 and E18-A binary 16x7 tables (verified against saved table_within_corr)
    with post-edit neighbor profile copy counts and minimum Hamming distances (reconstructed_tables_p21.json).
  - Separate directional predictor recall (coherent_cheaper_recall vs. mixed_cheaper_recall) and within-pair (Fisher - MEMIT)
    advantage of C_unit over Soker et al. intrinsic confidence features.
  - Aligned E18-B success-criterion sensitivity rows (both_dev_and_test_75_98, both_test_only_75_98, posthoc_90_98).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT_SEED = 20261225
PREDICTORS = (
    "C_unit",
    "C_margin",
    "R_contrast",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
    "known_block",
)
MASKS_3OF7 = {"P": (0, 1, 2), "Q": (0, 3, 4), "S": (0,)}
MASKS_8 = {"P": (0, 1, 2), "Q": (0, 3, 4), "S": (0,)}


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


def solve_box_slack_qp_exact(h_unit, target_idx: tuple[int, ...], tau: float, ridge: float = 1e-6) -> float:
    """Exact 2^n active-set KKT enumeration for min ||alpha||^2 s.t. (G alpha)_T >= 1, (G alpha)_{not T} <= tau."""
    h_arr = np.asarray(h_unit, dtype=np.float64)
    n = h_arr.shape[0]
    t_set = set(target_idx)
    s_vec = np.array([1.0 if i in t_set else -1.0 for i in range(n)], dtype=np.float64)
    b_vec = np.array([1.0 if i in t_set else -float(tau) for i in range(n)], dtype=np.float64)
    q_mat = (s_vec[:, None] * (h_arr + ridge * np.eye(n, dtype=np.float64))) * s_vec[None, :]

    best_val = None
    for mask in range(1 << n):
        if mask == 0:
            cand = np.zeros(n, dtype=np.float64)
        else:
            idx = np.array([i for i in range(n) if (mask >> i) & 1], dtype=np.int64)
            try:
                sol = np.linalg.solve(q_mat[np.ix_(idx, idx)], b_vec[idx])
            except np.linalg.LinAlgError:
                continue
            if float(np.min(sol)) < -1e-9:
                continue
            cand = np.zeros(n, dtype=np.float64)
            cand[idx] = np.maximum(sol, 0.0)
        lhs = q_mat @ cand
        if bool(np.all(lhs >= b_vec - 1e-8)):
            comp = float(np.max(cand * np.maximum(lhs - b_vec, 0.0)))
            if comp <= 1e-6:
                val = float(cand @ q_mat @ cand)
                if best_val is None or val < best_val:
                    best_val = val
    assert best_val is not None
    return best_val


def reconstruct_graded_lx_tables(seed: int, m_swap: int) -> dict[str, Any]:
    """Pure-NumPy exact reconstruction of common21.build_graded_lx_tables(seed, m_swap)."""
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


def profile_familiarity_stats(table: np.ndarray, coh_mask: tuple[int, ...], mix_mask: tuple[int, ...]) -> dict[str, int]:
    neigh = table[1:]
    p_coh = table[0].copy()
    p_coh[list(coh_mask)] ^= 1
    p_mix = table[0].copy()
    p_mix[list(mix_mask)] ^= 1
    d_coh = np.sum(neigh != p_coh[None, :], axis=1)
    d_mix = np.sum(neigh != p_mix[None, :], axis=1)
    return {
        "coh_neighbor_copies": int(np.sum(d_coh == 0)),
        "mix_neighbor_copies": int(np.sum(d_mix == 0)),
        "coh_min_hamming": int(np.min(d_coh)),
        "mix_min_hamming": int(np.min(d_mix)),
        "coh_dist1_neighbors": int(np.sum(d_coh == 1)),
        "mix_dist1_neighbors": int(np.sum(d_mix == 1)),
    }


def summarize_lx_dataset(
    pair_files: list[Path],
    tiers: tuple[int, ...],
    aa_path: Path,
    reconstructed_bucket: list[dict[str, Any]],
    series_tag: str,
) -> dict[str, Any]:
    aa = json.loads(aa_path.read_text(encoding="utf-8"))
    assert aa["passed"] is True
    pairs = [json.loads(p.read_text(encoding="utf-8")) for p in pair_files]
    pairs.sort(key=lambda r: r["seed"])

    fam_by_seed_st: dict[tuple[int, str], dict[str, int]] = {}
    for pr_rec in pairs:
        sd = int(pr_rec["seed"])
        ms = int(pr_rec["m_swap"])
        rec_tbl = reconstruct_graded_lx_tables(sd, ms)
        saved_twc = float(pr_rec.get("table_within_corr", pr_rec["models"][0]["table_within_corr"]))
        assert abs(rec_tbl["table_within_corr"] - saved_twc) < 1e-12, (
            f"Table correlation mismatch on {series_tag} seed={sd}"
        )
        for st in ("L", "X"):
            coh_m, mix_m = (MASKS_3OF7["P"], MASKS_3OF7["Q"]) if st == "L" else (MASKS_3OF7["Q"], MASKS_3OF7["P"])
            f_st = profile_familiarity_stats(rec_tbl[st], coh_m, mix_m)
            fam_by_seed_st[(sd, st)] = f_st
            tbl_bytes = json.dumps(rec_tbl[st].tolist(), separators=(",", ":")).encode("utf-8")
            reconstructed_bucket.append({
                "series": series_tag,
                "seed": sd,
                "m_swap": ms,
                "structure": st,
                "table_within_corr": rec_tbl["table_within_corr"],
                "table_sha256": hashlib.sha256(tbl_bytes).hexdigest(),
                "familiarity": f_st,
                "table": rec_tbl[st].tolist(),
            })

    out_editors = {}
    for ed_name in ("fisher_col", "memit_kv"):
        def eval_subset(sub_pairs: list[dict]) -> dict[str, Any]:
            n_models = 2 * len(sub_pairs)
            coh_k_counts = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
            mix_k_counts = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
            coh_any = 0
            mix_any = 0
            coh_dev_sel = 0
            mix_dev_sel = 0
            dev_sel_outcomes = {"both_pass": 0, "coh_only": 0, "mix_only": 0, "both_fail": 0}
            rank_wlt_models = {"coh_win": 0, "mix_win": 0, "tie": 0, "both_pass_grid": 0}
            valid_models = 0
            fam_dist_pairs: dict[str, int] = {}
            dist_1_1_models = 0
            dist_1_1_k1_coh = 0
            dist_1_1_k1_mix = 0

            pair_B = []
            pair_k1_gap = []
            pair_dev_sel_gap = []
            pair_free_gen_coh = []
            pair_free_gen_mix = []

            pred_model_scores = {pr: [] for pr in PREDICTORS}
            pred_pair_scores = {pr: [] for pr in PREDICTORS}
            dir_recall_counts = {
                pr: {"coh_win_hits": 0, "coh_win_total": 0, "mix_win_hits": 0, "mix_win_total": 0}
                for pr in PREDICTORS
            }
            disagree_subsets = {
                "C_unit_vs_known_block": {pr: [] for pr in PREDICTORS},
                "C_unit_vs_R_contrast": {pr: [] for pr in PREDICTORS},
                "C_unit_vs_soker": {pr: [] for pr in PREDICTORS},
                "C_unit_vs_diagonal": {pr: [] for pr in PREDICTORS},
                "any_geom_disagree": {pr: [] for pr in PREDICTORS},
                "non_tied_outcomes": {pr: [] for pr in PREDICTORS},
            }

            for pr_rec in sub_pairs:
                b_pair, k1_pair, ds_pair, fg_c_pair, fg_m_pair = [], [], [], [], []
                pr_seed_scores = {pr: [] for pr in PREDICTORS}
                for m in pr_rec["models"]:
                    valid_models += int(m["base"]["valid"])
                    ed = m["editors"][ed_name]
                    is_L = (m["structure"] == "L")
                    coh_k, mix_k = ("P", "Q") if is_L else ("Q", "P")
                    fam = fam_by_seed_st[(int(pr_rec["seed"]), m["structure"])]
                    dk_fam = f"({fam['coh_min_hamming']},{fam['mix_min_hamming']})"
                    fam_dist_pairs[dk_fam] = fam_dist_pairs.get(dk_fam, 0) + 1
                    is_11 = (fam["coh_min_hamming"] == 1 and fam["mix_min_hamming"] == 1)
                    if is_11:
                        dist_1_1_models += 1

                    r_coh = ed["ranks"][coh_k]
                    r_mix = ed["ranks"][mix_k]
                    b_val = r_mix - r_coh
                    b_pair.append(b_val)
                    if b_val > 0:
                        rank_wlt_models["coh_win"] += 1
                    elif b_val < 0:
                        rank_wlt_models["mix_win"] += 1
                    else:
                        rank_wlt_models["tie"] += 1
                    if max(r_coh, r_mix) < 6:
                        rank_wlt_models["both_pass_grid"] += 1

                    coh_any += int(r_coh < 6)
                    mix_any += int(r_mix < 6)
                    for idx_b, bk in enumerate((1, 2, 4, 8, 16, 32)):
                        c_ok = int(ed["edits"][coh_k][idx_b]["success"])
                        m_ok = int(ed["edits"][mix_k][idx_b]["success"])
                        coh_k_counts[str(bk)] += c_ok
                        mix_k_counts[str(bk)] += m_ok
                        if bk == 1:
                            k1_pair.append(c_ok - m_ok)
                            if is_11:
                                dist_1_1_k1_coh += c_ok
                                dist_1_1_k1_mix += m_ok

                    ds_c = int(ed["dev_selected"][coh_k]["test_success"])
                    ds_m = int(ed["dev_selected"][mix_k]["test_success"])
                    coh_dev_sel += ds_c
                    mix_dev_sel += ds_m
                    ds_pair.append(ds_c - ds_m)
                    fg_c_pair.append(float(ed["dev_selected"][coh_k]["free_gen_target_acc"]))
                    fg_m_pair.append(float(ed["dev_selected"][mix_k]["free_gen_target_acc"]))
                    if ds_c and ds_m:
                        dev_sel_outcomes["both_pass"] += 1
                    elif ds_c and not ds_m:
                        dev_sel_outcomes["coh_only"] += 1
                    elif ds_m and not ds_c:
                        dev_sel_outcomes["mix_only"] += 1
                    else:
                        dev_sel_outcomes["both_fail"] += 1

                    y_pq = sign_int(ed["ranks"]["Q"] - ed["ranks"]["P"])
                    p_signs = m["preedit"]["pair_signs_P_cheaper"]
                    dis_flags = m["preedit"]["disagreements"]
                    for pr in PREDICTORS:
                        sc = 0.5 + 0.5 * p_signs[pr] * y_pq
                        pred_model_scores[pr].append(sc)
                        pr_seed_scores[pr].append(sc)
                        if b_val > 0:
                            dir_recall_counts[pr]["coh_win_total"] += 1
                            if sc == 1.0:
                                dir_recall_counts[pr]["coh_win_hits"] += 1
                        elif b_val < 0:
                            dir_recall_counts[pr]["mix_win_total"] += 1
                            if sc == 1.0:
                                dir_recall_counts[pr]["mix_win_hits"] += 1
                        for d_key in ("C_unit_vs_known_block", "C_unit_vs_R_contrast", "C_unit_vs_soker", "C_unit_vs_diagonal", "any_geom_disagree"):
                            if dis_flags[d_key]:
                                disagree_subsets[d_key][pr].append(sc)
                        if y_pq != 0:
                            disagree_subsets["non_tied_outcomes"][pr].append(sc)

                pair_B.append(mean(b_pair))
                pair_k1_gap.append(mean(k1_pair))
                pair_dev_sel_gap.append(mean(ds_pair))
                pair_free_gen_coh.append(mean(fg_c_pair))
                pair_free_gen_mix.append(mean(fg_m_pair))
                for pr in PREDICTORS:
                    pred_pair_scores[pr].append(mean(pr_seed_scores[pr]))

            predictors_summary = {}
            for pr in PREDICTORS:
                ms = pred_model_scores[pr]
                drc = dir_recall_counts[pr]
                predictors_summary[pr] = {
                    "correct": ms.count(1.0),
                    "wrong": ms.count(0.0),
                    "ties": ms.count(0.5),
                    "coherent_cheaper_hits": drc["coh_win_hits"],
                    "coherent_cheaper_total": drc["coh_win_total"],
                    "mixed_cheaper_hits": drc["mix_win_hits"],
                    "mixed_cheaper_total": drc["mix_win_total"],
                    "accuracy": ci_stat(pred_pair_scores[pr]),
                }
            head_to_head_C_unit = {}
            for other in PREDICTORS:
                if other != "C_unit":
                    diffs = [a - b for a, b in zip(pred_pair_scores["C_unit"], pred_pair_scores[other])]
                    head_to_head_C_unit[f"C_unit_minus_{other}"] = ci_stat(diffs)

            disagree_summary = {}
            for d_key, pr_map in disagree_subsets.items():
                n_sub = len(pr_map["C_unit"])
                disagree_summary[d_key] = {
                    "n_models": n_sub,
                    "accuracies": {pr: (float(mean(vals)) if vals else None) for pr, vals in pr_map.items()},
                    "counts": {
                        pr: {"correct": vals.count(1.0), "wrong": vals.count(0.0), "ties": vals.count(0.5)}
                        for pr, vals in pr_map.items()
                    },
                }

            return {
                "n_pairs": len(sub_pairs),
                "n_models": n_models,
                "valid_models": valid_models,
                "familiarity_min_hamming_pairs": fam_dist_pairs,
                "familiarity_dist_1_1_subset": {
                    "n_models": dist_1_1_models,
                    "k1_coherent_pass": dist_1_1_k1_coh,
                    "k1_mixed_pass": dist_1_1_k1_mix,
                },
                "fixed_k_coherent_pass": coh_k_counts,
                "fixed_k_mixed_pass": mix_k_counts,
                "any_k32_coherent_pass": coh_any,
                "any_k32_mixed_pass": mix_any,
                "dev_selected_coherent_pass": coh_dev_sel,
                "dev_selected_mixed_pass": mix_dev_sel,
                "dev_selected_outcomes": dev_sel_outcomes,
                "rank_model_wlt": rank_wlt_models,
                "B_rank_gap": ci_stat(pair_B),
                "k1_pass_gap": ci_stat(pair_k1_gap),
                "dev_selected_pass_gap": ci_stat(pair_dev_sel_gap),
                "free_gen_coherent": ci_stat(pair_free_gen_coh),
                "free_gen_mixed": ci_stat(pair_free_gen_mix),
                "predictors": predictors_summary,
                "head_to_head": head_to_head_C_unit,
                "disagreement_subsets": disagree_summary,
            }

        by_tier = {
            f"m_swap_{t}": eval_subset([p for p in pairs if p["m_swap"] == t])
            for t in tiers
        }
        out_editors[ed_name] = {
            "all_unselected": eval_subset(pairs),
            "by_tier": by_tier,
        }

    # Within-pair editor interaction: (Fisher - MEMIT) difference in (C_unit - soker_intrinsic)
    f_adv = out_editors["fisher_col"]["all_unselected"]["head_to_head"]["C_unit_minus_soker_intrinsic"]["per_world"]
    m_adv = out_editors["memit_kv"]["all_unselected"]["head_to_head"]["C_unit_minus_soker_intrinsic"]["per_world"]
    editor_interaction = ci_stat([a - b for a, b in zip(f_adv, m_adv)])

    all_models = [m for p in pairs for m in p["models"]]
    code_shas = sorted({str(p.get("code_sha256", "")) for p in pairs})
    return {
        "n_pairs": len(pairs),
        "n_models": len(all_models),
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "recorded_code_sha256": code_shas,
        "within_block_cos_mean": float(mean(m["preedit"]["within_block_cos_mean"] for m in all_models)),
        "between_block_abs_cos_mean": float(mean(m["preedit"]["between_block_abs_cos_mean"] for m in all_models)),
        "within_block_nonpositive_models": sum(int(m["preedit"]["within_block_has_nonpositive"]) for m in all_models),
        "editor_interaction_fisher_minus_memit_on_C_unit_minus_soker": editor_interaction,
        "editors": out_editors,
    }


def summarize_e17(obs_dir: Path) -> dict[str, Any]:
    aa = json.loads((obs_dir / "e17_dev" / "e17_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True
    files = sorted((obs_dir / "e17_main").glob("e17_main_*.json"))
    assert len(files) == 20
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    recs.sort(key=lambda r: r["seed"])

    # Recompute exact 2^8 = 256 active-set QP costs for all 1,800 QPs from saved 8x8 gram_unit matrices
    exact_qp_cache: dict[tuple[int, int, str, str], dict[str, float]] = {}
    recomp_changed_gt_0p01 = 0
    zero_sign_flips_1_minus_3 = True
    for rec in recs:
        sd = int(rec["seed"])
        for tier in rec["tiers"]:
            ms = int(tier["m_swap"])
            for m in tier["models"]:
                st = m["structure"]
                coh, mix = ("P", "Q") if st == "L" else ("Q", "P")
                for tk in ("0.00", "0.25", "0.50"):
                    tau_f = float(tk)
                    costs = {mk: solve_box_slack_qp_exact(m["gram_unit"], idx, tau=tau_f) for mk, idx in MASKS_8.items()}
                    for mk in MASKS_8:
                        if abs(costs[mk] - float(m["qp_by_tau"][tk]["costs"][mk])) > 0.01:
                            recomp_changed_gt_0p01 += 1
                    wp_exact = float(costs["S"] - costs[coh])
                    wp_saved = float(m["qp_by_tau"][tk]["whole_vs_part_1_minus_3"])
                    if sign_int(wp_exact) != sign_int(wp_saved):
                        zero_sign_flips_1_minus_3 = False
                    exact_qp_cache[(sd, ms, st, tk)] = {
                        "eq_card_2plus1_minus_3": float(costs[mix] - costs[coh]),
                        "whole_vs_part_1_minus_3": wp_exact,
                        "saved_approx_whole_vs_part_1_minus_3": wp_saved,
                    }

    tiers_out = {}
    all_models = []
    for t_idx, ms in enumerate((0, 2, 4, 6, 8)):
        t_key = f"m_swap_{ms}"
        emp_rhos = []
        emp_btws = []
        nonpos = 0
        valid_cnt = 0
        by_tau = {}
        for rec in recs:
            pair = rec["tiers"][t_idx]["models"]
            all_models.extend(pair)
            emp_rhos.append(mean(m["emp_within_cos_mean"] for m in pair))
            emp_btws.append(mean(m["emp_between_abs_cos_mean"] for m in pair))
            nonpos += sum(int(m["emp_within_nonpositive"]) for m in pair)
            valid_cnt += sum(int(m["base"]["valid"]) for m in pair)

        for tk in ("0.00", "0.25", "0.50"):
            qp_eq, qp_wp, qp_wp_saved, nl_eq, nl_wp = [], [], [], [], []
            ds_whole, ds_mixed, ds_single = 0, 0, 0
            nl_eq_model_wlt = {"coh_win": 0, "mix_win": 0, "tie": 0}
            for rec in recs:
                sd = int(rec["seed"])
                pair = rec["tiers"][t_idx]["models"]
                qp_eq.append(mean(exact_qp_cache[(sd, ms, m["structure"], tk)]["eq_card_2plus1_minus_3"] for m in pair))
                qp_wp.append(mean(exact_qp_cache[(sd, ms, m["structure"], tk)]["whole_vs_part_1_minus_3"] for m in pair))
                qp_wp_saved.append(mean(exact_qp_cache[(sd, ms, m["structure"], tk)]["saved_approx_whole_vs_part_1_minus_3"] for m in pair))
                r_eq, r_wp = [], []
                for m in pair:
                    coh, mix = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                    rk = m["nonlinear_by_tau"][tk]["ranks"]
                    deq = rk[mix] - rk[coh]
                    r_eq.append(deq)
                    r_wp.append(rk["S"] - rk[coh])
                    if deq > 0:
                        nl_eq_model_wlt["coh_win"] += 1
                    elif deq < 0:
                        nl_eq_model_wlt["mix_win"] += 1
                    else:
                        nl_eq_model_wlt["tie"] += 1
                    ds = m["nonlinear_by_tau"][tk]["dev_selected_test"]
                    ds_whole += int(ds[coh])
                    ds_mixed += int(ds[mix])
                    ds_single += int(ds["S"])
                nl_eq.append(mean(r_eq))
                nl_wp.append(mean(r_wp))
            by_tau[tk] = {
                "qp_eq_card_2plus1_minus_3": ci_stat(qp_eq),
                "qp_whole_vs_part_1_minus_3": ci_stat(qp_wp),
                "qp_saved_approx_whole_vs_part_1_minus_3": ci_stat(qp_wp_saved),
                "nl_rank_eq_card_2plus1_minus_3": ci_stat(nl_eq),
                "nl_rank_eq_card_model_wlt": nl_eq_model_wlt,
                "nl_rank_whole_vs_part_1_minus_3": ci_stat(nl_wp),
                "dev_selected_passes_of_40": {
                    "whole_3": ds_whole,
                    "mixed_2plus1": ds_mixed,
                    "single_1": ds_single,
                },
            }

        tiers_out[t_key] = {
            "m_swap": ms,
            "table_rho": 1.0 - 4.0 * ms / 32.0,
            "valid_models_of_40": valid_cnt,
            "nonpositive_within_pair_of_40": nonpos,
            "emp_within_cos": ci_stat(emp_rhos),
            "emp_between_abs_cos": ci_stat(emp_btws),
            "by_tau": by_tau,
        }

    bins_spec = [
        ("le_0.25", -1.0, 0.25),
        ("0.25_to_0.50", 0.25, 0.50),
        ("0.50_to_0.625", 0.50, 0.625),
        ("0.625_to_0.75", 0.625, 0.75),
        ("gt_0.75", 0.75, 1.01),
    ]
    emp_bins = {}
    for b_label, lo_b, hi_b in bins_spec:
        sub = [m for m in all_models if lo_b < m["emp_within_cos_mean"] <= hi_b]
        tau_bin = {}
        for tk in ("0.00", "0.25", "0.50"):
            qp_wp_pos = sum(1 for m in sub if exact_qp_cache[(int(m["seed"]), int(m["m_swap"]), m["structure"], tk)]["whole_vs_part_1_minus_3"] > 0)
            qp_eq_pos = sum(1 for m in sub if exact_qp_cache[(int(m["seed"]), int(m["m_swap"]), m["structure"], tk)]["eq_card_2plus1_minus_3"] > 0)
            nl_wp_wlt = [0, 0, 0]
            nl_eq_wlt = [0, 0, 0]
            for m in sub:
                coh, mix = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                rk = m["nonlinear_by_tau"][tk]["ranks"]
                d_wp = rk["S"] - rk[coh]
                d_eq = rk[mix] - rk[coh]
                nl_wp_wlt[0 if d_wp > 0 else (1 if d_wp < 0 else 2)] += 1
                nl_eq_wlt[0 if d_eq > 0 else (1 if d_eq < 0 else 2)] += 1
            tau_bin[tk] = {
                "qp_3_cheaper_than_1_frac": float(qp_wp_pos / len(sub)) if sub else None,
                "qp_3_cheaper_than_2plus1_frac": float(qp_eq_pos / len(sub)) if sub else None,
                "nl_3_vs_1_wlt": nl_wp_wlt,
                "nl_3_vs_2plus1_wlt": nl_eq_wlt,
            }
        emp_bins[b_label] = {
            "n_models": len(sub),
            "emp_rho_mean": float(mean(m["emp_within_cos_mean"] for m in sub)) if sub else None,
            "by_tau": tau_bin,
        }

    # Exploratory post-hoc comparison at tau=0.50: full 8x8 exact QP vs scalar mean-cosine threshold (0.75) predicting nonlinear 3-vs-1 order
    qp_order_by_seed, cos_order_by_seed = [], []
    for rec in recs:
        sd = int(rec["seed"])
        q_sc, c_sc = [], []
        for tier in rec["tiers"]:
            ms = int(tier["m_swap"])
            for m in tier["models"]:
                coh = "P" if m["structure"] == "L" else "Q"
                rk = m["nonlinear_by_tau"]["0.50"]["ranks"]
                y_wp = sign_int(rk["S"] - rk[coh])
                pred_qp = sign_int(exact_qp_cache[(sd, ms, m["structure"], "0.50")]["whole_vs_part_1_minus_3"])
                pred_cos = sign_int(float(m["emp_within_cos_mean"]) - 0.75)
                q_sc.append(0.5 + 0.5 * pred_qp * y_wp)
                c_sc.append(0.5 + 0.5 * pred_cos * y_wp)
        qp_order_by_seed.append(mean(q_sc))
        cos_order_by_seed.append(mean(c_sc))

    return {
        "n_seeds": 20,
        "n_tiers": 5,
        "n_models": len(all_models),
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "architecture": "TwoBlockResNet (2-layer contextual residual MLP with token embeddings, no self-attention)",
        "coordinate_editor": "Top-K sum-gradient entity-0 embedding coordinate Adam editor",
        "qp_exact_256_recomputation": {
            "total_qps_solved": 1800,
            "qps_changed_gt_0p01": recomp_changed_gt_0p01,
            "zero_sign_flips_on_whole_vs_part_600": zero_sign_flips_1_minus_3,
        },
        "exploratory_tau050_order_prediction": {
            "full_exact_qp_acc": ci_stat(qp_order_by_seed),
            "mean_cosine_threshold_acc": ci_stat(cos_order_by_seed),
            "qp_minus_mean_cosine": ci_stat([a - b for a, b in zip(qp_order_by_seed, cos_order_by_seed)]),
        },
        "analytic_thresholds_rho_star": {"0.00": 0.50, "0.25": 0.625, "0.50": 0.75},
        "tiers": tiers_out,
        "empirical_rho_bins": emp_bins,
    }


def summarize_e18b(obs_dir: Path) -> dict[str, Any]:
    aa = json.loads((obs_dir / "e18b_dev" / "e18b_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True
    files = sorted((obs_dir / "e18b_main").glob("e18b_main_*.json"))
    assert len(files) == 12
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    recs.sort(key=lambda r: r["seed"])

    admissibility = {
        "linked_dev_pass": sum(int(r["arms"]["linked"]["base"]["dev_admissible"]) for r in recs),
        "linked_test_pass": sum(int(r["arms"]["linked"]["base"]["test_admissible"]) for r in recs),
        "linked_valid": sum(int(r["arms"]["linked"]["base"]["valid"]) for r in recs),
        "shuffled_dev_pass": sum(int(r["arms"]["shuffled"]["base"]["dev_admissible"]) for r in recs),
        "shuffled_test_pass": sum(int(r["arms"]["shuffled"]["base"]["test_admissible"]) for r in recs),
        "shuffled_valid": sum(int(r["arms"]["shuffled"]["base"]["valid"]) for r in recs),
        "both_arms_valid": sum(int(r["both_arms_admissible"]) for r in recs),
    }

    lora_tie_causes = {}
    fisher_tie_causes = {}
    for r in recs:
        c_l = r["lora_linked_tie_cause"]
        c_f = r["fisher_linked_tie_cause"]
        lora_tie_causes[c_l] = lora_tie_causes.get(c_l, 0) + 1
        fisher_tie_causes[c_f] = fisher_tie_causes.get(c_f, 0) + 1

    lora_lnk_gap = [
        r["arms"]["linked"]["lora_step_editor"]["exception"]["first_rank_strict"]
        - r["arms"]["linked"]["lora_step_editor"]["coherent"]["first_rank_strict"]
        for r in recs
    ]
    lora_shf_gap = [
        r["arms"]["shuffled"]["lora_step_editor"]["exception"]["first_rank_strict"]
        - r["arms"]["shuffled"]["lora_step_editor"]["coherent"]["first_rank_strict"]
        for r in recs
    ]
    fisher_lnk_gap = [
        r["arms"]["linked"]["fisher_col_editor"]["ranks"]["exception"]
        - r["arms"]["linked"]["fisher_col_editor"]["ranks"]["coherent"]
        for r in recs
    ]
    fisher_shf_gap = [
        r["arms"]["shuffled"]["fisher_col_editor"]["ranks"]["exception"]
        - r["arms"]["shuffled"]["fisher_col_editor"]["ranks"]["coherent"]
        for r in recs
    ]

    # Aligned single-budget criterion sensitivity across saved E18-B candidates
    aligned_criteria = {}
    for crit_name, dev_req, targ_thr, ret_thr in (
        ("both_dev_and_test_75_98", True, 0.75, 0.98),
        ("both_test_only_75_98", False, 0.75, 0.98),
        ("posthoc_rescore_90_98", True, 0.90, 0.98),
    ):
        df_list, dl_list = [], []
        for r in recs:
            ranks_f, ranks_l = {}, {}
            for arm_k in ("linked", "shuffled"):
                arm = r["arms"][arm_k]
                rf = {}
                for kind, t_idx in (("exception", (0,)), ("coherent", tuple(range(7)))):
                    pass_i = 6
                    for i, ed_r in enumerate(arm["fisher_col_editor"]["edits"][kind]):
                        dv, te = ed_r["dev"], ed_r["test"]
                        ok_te = (
                            all(te["opposite"][j] / 12.0 >= targ_thr for j in t_idx)
                            and all(te["old"][j] / 12.0 >= targ_thr for j in range(7) if j not in t_idx)
                            and te["kept"] / max(te["prior"], 1) >= ret_thr
                            and te.get("real", 24) >= 20
                        )
                        ok_dv = (
                            all(dv["opposite"][j] / 8.0 >= targ_thr for j in t_idx)
                            and all(dv["old"][j] / 8.0 >= targ_thr for j in range(7) if j not in t_idx)
                            and dv["kept"] / max(dv["prior"], 1) >= ret_thr
                        )
                        if ok_te and (ok_dv or not dev_req):
                            pass_i = i
                            break
                    rf[kind] = pass_i
                ranks_f[arm_k] = rf["exception"] - rf["coherent"]

                rl = {}
                for kind, t_idx in (("exception", (0,)), ("coherent", tuple(range(7)))):
                    pass_i = 6
                    for i, ed_r in enumerate(arm["lora_step_editor"][kind]["doses"]):
                        dv, te = ed_r["dev"], ed_r["test"]
                        ok_te = (
                            all(te["opposite"][j] / 12.0 >= targ_thr for j in t_idx)
                            and all(te["old"][j] / 12.0 >= targ_thr for j in range(7) if j not in t_idx)
                            and te["kept"] / max(te["prior"], 1) >= ret_thr
                        )
                        ok_dv = (
                            all(dv["opposite"][j] / 8.0 >= targ_thr for j in t_idx)
                            and all(dv["old"][j] / 8.0 >= targ_thr for j in range(7) if j not in t_idx)
                            and dv["kept"] / max(dv["prior"], 1) >= ret_thr
                        )
                        if ok_te and (ok_dv or not dev_req):
                            pass_i = i
                            break
                    rl[kind] = pass_i
                ranks_l[arm_k] = rl["exception"] - rl["coherent"]
            df_list.append(float(ranks_f["linked"] - ranks_f["shuffled"]))
            dl_list.append(float(ranks_l["linked"] - ranks_l["shuffled"]))
        aligned_criteria[crit_name] = {
            "fisher_Dw": ci_stat(df_list),
            "lora_Dw": ci_stat(dl_list),
            "fisher_minus_lora": ci_stat([a - b for a, b in zip(df_list, dl_list)]),
        }

    return {
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "active_layers": "30..35",
        "installation_schedule": "336 steps x batch 64 over 448 train prompts (48 passes)",
        "n_worlds": 12,
        "n_models": 24,
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "recorded_code_sha256": sorted({str(r.get("code_sha256", "")) for r in recs}),
        "admissibility": admissibility,
        "linked_tie_causes": {
            "lora_step_editor": lora_tie_causes,
            "fisher_col_editor": fisher_tie_causes,
        },
        "prequential_bits_linked_minus_shuffled": ci_stat(r["preq_bits_linked_minus_shuffled"] for r in recs),
        "lora_D_w_strict": ci_stat(r["lora_D_w_strict"] for r in recs),
        "lora_D_w_relative": ci_stat(r["lora_D_w_relative"] for r in recs),
        "fisher_D_w_strict": ci_stat(r["fisher_D_w_strict"] for r in recs),
        "fisher_D_w_relative": ci_stat(r["fisher_D_w_relative"] for r in recs),
        "lora_linked_exc_minus_coh": ci_stat(lora_lnk_gap),
        "lora_shuffled_exc_minus_coh": ci_stat(lora_shf_gap),
        "fisher_linked_exc_minus_coh": ci_stat(fisher_lnk_gap),
        "fisher_shuffled_exc_minus_coh": ci_stat(fisher_shf_gap),
        "editor_difference_fisher_minus_lora_Dw_strict": ci_stat(
            r["fisher_D_w_strict"] - r["lora_D_w_strict"] for r in recs
        ),
        "aligned_criteria": aligned_criteria,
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
                "done21": d.get("summary_metrics", {}).get("done21"),
            }
    return runs


def main() -> None:
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, default=None)
    ap.add_argument("--logs-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE / "release" / "results")
    args = ap.parse_args()

    obs_dir = args.obs_dir or (HERE / "observations")
    logs_dir = args.logs_dir or (HERE / "logs")
    if not obs_dir.is_dir() and (HERE / "p21-observations.tar.zst").is_file():
        subprocess.run(["tar", "--zstd", "-xf", str(HERE / "p21-observations.tar.zst"), "-C", str(HERE)], check=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reconstructed_tables: list[dict[str, Any]] = []

    e16_files = sorted((obs_dir / "e16_main").glob("e16_main_*.json"))
    assert len(e16_files) == 36, f"Expected 36 E16 main pairs, found {len(e16_files)}"
    e16_res = summarize_lx_dataset(e16_files, (0, 2, 4), obs_dir / "e16_dev" / "e16_aa.json", reconstructed_tables, "E16")
    e16_res["model"] = "EleutherAI/pythia-410m"

    e17_res = summarize_e17(obs_dir)

    e18a_files = sorted((obs_dir / "e18a_main").glob("e18a_main_*.json"))
    assert len(e18a_files) == 24, f"Expected 24 E18-A main pairs, found {len(e18a_files)}"
    e18a_res = summarize_lx_dataset(e18a_files, (0, 3), obs_dir / "e18a_dev" / "e18a_aa.json", reconstructed_tables, "E18A")
    e18a_res["model"] = "Qwen/Qwen3.5-0.8B-Base"

    e18b_res = summarize_e18b(obs_dir)
    e18_res = {"e18a": e18a_res, "e18b": e18b_res}

    runs_res = build_runs_manifest(logs_dir)

    for name, payload in (
        ("e16_pythia_showdown", e16_res),
        ("e17_slack_inversion", e17_res),
        ("e18_qwen_transfer", e18_res),
        ("reconstructed_tables_p21", {"n_models": len(reconstructed_tables), "tables": reconstructed_tables}),
        ("runs", runs_res),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
