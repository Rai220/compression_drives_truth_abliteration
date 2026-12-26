"""Deterministic aggregator for Series P23 (E24, E25, E26) raw observations into release/results JSONs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT_SEED = 20261226
PREDICTORS_8 = (
    "C_unit",
    "C_margin",
    "R_contrast",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
    "known_block",
    "min_max_preserved_cos",
)
PREDICTORS_E26 = PREDICTORS_8 + ("qp_tau0",)
PREDICTORS_5 = (
    "C_unit",
    "C_margin",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
)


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


def unpaired_diff_ci(vals_a_iter, vals_b_iter) -> dict[str, Any]:
    """Structure-level two-sample bootstrap 95% CI for mean(A) - mean(B) across independent world structures."""
    a = np.asarray([float(x) for x in vals_a_iter], dtype=np.float64)
    b = np.asarray([float(x) for x in vals_b_iter], dtype=np.float64)
    assert len(a) >= 1 and len(b) >= 1
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    ba = rng.choice(a, size=(20000, len(a)), replace=True).mean(axis=1)
    bb = rng.choice(b, size=(20000, len(b)), replace=True).mean(axis=1)
    diff = ba - bb
    lo, hi = np.quantile(diff, [0.025, 0.975]).tolist()
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_diff": float(a.mean() - b.mean()),
        "ci95": [float(lo), float(hi)],
    }


def sign_int(x: float) -> int:
    return 1 if x > 1e-10 else (-1 if x < -1e-10 else 0)


def summarize_e24_subset(pairs: list[dict]) -> dict[str, Any]:
    pairs = sorted(pairs, key=lambda r: r["seed"])
    out_eds = {}
    ed_pair_scores: dict[str, dict[str, list[float]]] = {}
    for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
        n_models = 2 * len(pairs)
        coh_k = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
        mix_k = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
        coh_any, mix_any, coh_ds, mix_ds, valid_m = 0, 0, 0, 0, 0
        ds_out = {"both_pass": 0, "coh_only": 0, "mix_only": 0, "both_fail": 0}
        wlt = {"coh_win": 0, "mix_win": 0, "tie": 0, "both_pass_grid": 0}
        pair_B, pair_k1, pair_ds, pair_fg_c, pair_fg_m = [], [], [], [], []
        pred_m = {pr: [] for pr in PREDICTORS_8}
        pred_p = {pr: [] for pr in PREDICTORS_8}
        dir_rec = {pr: {"coh_win_hits": 0, "coh_win_total": 0, "mix_win_hits": 0, "mix_win_total": 0} for pr in PREDICTORS_8}

        for pr_rec in pairs:
            bp, kp, dp, fc, fm = [], [], [], [], []
            ps_seed = {pr: [] for pr in PREDICTORS_8}
            for m in pr_rec["models"]:
                valid_m += int(m["base"]["valid"])
                ed = m["editors"][ed_name]
                ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                rc, rm = ed["ranks"][ck], ed["ranks"][mk]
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
                for ib, bk in enumerate((1, 2, 4, 8, 16, 32)):
                    co = int(ed["edits"][ck][ib]["success"])
                    mo = int(ed["edits"][mk][ib]["success"])
                    coh_k[str(bk)] += co
                    mix_k[str(bk)] += mo
                    if bk == 1:
                        kp.append(co - mo)
                dc = int(ed["dev_selected"][ck]["test_success"])
                dm = int(ed["dev_selected"][mk]["test_success"])
                coh_ds += dc
                mix_ds += dm
                dp.append(dc - dm)
                fc.append(float(ed["dev_selected"][ck]["free_gen_target_acc"]))
                fm.append(float(ed["dev_selected"][mk]["free_gen_target_acc"]))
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
                for pr in PREDICTORS_8:
                    sc = 0.5 + 0.5 * p_signs[pr] * y_pq
                    pred_m[pr].append(sc)
                    ps_seed[pr].append(sc)
                    if bv > 0:
                        dir_rec[pr]["coh_win_total"] += 1
                        if sc == 1.0:
                            dir_rec[pr]["coh_win_hits"] += 1
                    elif bv < 0:
                        dir_rec[pr]["mix_win_total"] += 1
                        if sc == 1.0:
                            dir_rec[pr]["mix_win_hits"] += 1
            pair_B.append(mean(bp))
            pair_k1.append(mean(kp))
            pair_ds.append(mean(dp))
            pair_fg_c.append(mean(fc))
            pair_fg_m.append(mean(fm))
            for pr in PREDICTORS_8:
                pred_p[pr].append(mean(ps_seed[pr]))

        preds_out = {
            pr: {
                "correct": pred_m[pr].count(1.0),
                "wrong": pred_m[pr].count(0.0),
                "ties": pred_m[pr].count(0.5),
                "coherent_cheaper_hits": dir_rec[pr]["coh_win_hits"],
                "coherent_cheaper_total": dir_rec[pr]["coh_win_total"],
                "mixed_cheaper_hits": dir_rec[pr]["mix_win_hits"],
                "mixed_cheaper_total": dir_rec[pr]["mix_win_total"],
                "accuracy": ci_stat(pred_p[pr]),
            }
            for pr in PREDICTORS_8
        }
        h2h = {
            f"C_unit_minus_{other}": ci_stat([a - b for a, b in zip(pred_p["C_unit"], pred_p[other])])
            for other in PREDICTORS_8 if other != "C_unit"
        }
        ed_pair_scores[ed_name] = pred_p
        out_eds[ed_name] = {
            "n_pairs": len(pairs),
            "n_models": n_models,
            "valid_models": valid_m,
            "fixed_k_coherent_pass": coh_k,
            "fixed_k_mixed_pass": mix_k,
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
            "predictors": preds_out,
            "head_to_head": h2h,
        }

    all_m = [m for p in pairs for m in p["models"]]
    geom = {}
    for gk in ("entity_grouped_fisher", "per_example_fisher", "unwhitened_raw"):
        geom[gk] = {
            "coh_within_cos_mean": float(mean(m["preedit"]["geometry_variants"][gk]["coh_within_cos_mean"] for m in all_m)),
            "mix_within_cos_mean": float(mean(m["preedit"]["geometry_variants"][gk]["mix_within_cos_mean"] for m in all_m)),
            "coh_minus_mix_cos": ci_stat(
                mean(m["preedit"]["geometry_variants"][gk]["coh_minus_mix_cos"] for m in p["models"])
                for p in pairs
            ),
        }
    f_cu_sok = [a - b for a, b in zip(ed_pair_scores["fisher_col"]["C_unit"], ed_pair_scores["fisher_col"]["soker_intrinsic"])]
    m_cu_sok = [a - b for a, b in zip(ed_pair_scores["memit_kv"]["C_unit"], ed_pair_scores["memit_kv"]["soker_intrinsic"])]
    a_cu_sok = [a - b for a, b in zip(ed_pair_scores["alphaedit_kv"]["C_unit"], ed_pair_scores["alphaedit_kv"]["soker_intrinsic"])]
    return {
        "n_pairs": len(pairs),
        "n_models": len(all_m),
        "geometry_variants": geom,
        "editor_predictor_interactions": {
            "fisher_minus_memit_on_C_unit_minus_soker": ci_stat([f - m for f, m in zip(f_cu_sok, m_cu_sok)]),
            "fisher_minus_alphaedit_on_C_unit_minus_soker": ci_stat([f - a for f, a in zip(f_cu_sok, a_cu_sok)]),
        },
        "editors": out_eds,
    }


def summarize_e24(obs_dir: Path, lock_obj: dict) -> dict[str, Any]:
    tbls = json.loads((HERE / "tables_p23.json").read_text(encoding="utf-8"))
    exp_code_sha = lock_obj["files"]["study-23/e24_matched_familiarity_qwen_llama.py"]

    aa_q = json.loads((obs_dir / "e24a_dev" / "e24a_qwen3_4b_aa.json").read_text(encoding="utf-8"))
    aa_l = json.loads((obs_dir / "e24a_dev" / "e24a_llama31_8b_aa.json").read_text(encoding="utf-8"))
    assert aa_q["passed"] is True and aa_l["passed"] is True
    assert aa_q["code_sha256"] == exp_code_sha and aa_l["code_sha256"] == exp_code_sha

    qa_files = sorted((obs_dir / "e24a_main").glob("e24a_qwen3_4b_main_*.json"))
    la_files = sorted((obs_dir / "e24a_main").glob("e24a_llama31_8b_main_*.json"))
    qb_files = sorted((obs_dir / "e24b_main").glob("e24b_qwen3_4b_main_*.json"))
    assert len(qa_files) == 36 and len(la_files) == 24 and len(qb_files) == 36

    qa_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in qa_files]
    la_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in la_files]
    qb_new = [json.loads(f.read_text(encoding="utf-8")) for f in qb_files]
    for r in qa_pairs + la_pairs + qb_new:
        assert r["code_sha256"] == exp_code_sha, f"E24 code_sha256 mismatch on seed={r['seed']}"

    def build_ladder(plist: list[dict], tiers: tuple[float, ...], hf_id: str, aa_h: str) -> dict[str, Any]:
        by_rho = {}
        for rv in tiers:
            sub = [p for p in plist if abs(float(p["rho_bit"]) - rv) < 1e-9]
            by_rho[f"rho_{rv:.2f}"] = summarize_e24_subset(sub)
        all_blk = summarize_e24_subset(plist)
        contrasts = {}
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            hi = by_rho["rho_0.50"]["editors"][ed]
            lo = by_rho["rho_0.00"]["editors"][ed]
            contrasts[ed] = {
                "k1_gap_rho050_minus_rho000": unpaired_diff_ci(hi["k1_pass_gap"]["per_world"], lo["k1_pass_gap"]["per_world"]),
                "dev_sel_gap_rho050_minus_rho000": unpaired_diff_ci(hi["dev_selected_pass_gap"]["per_world"], lo["dev_selected_pass_gap"]["per_world"]),
                "B_rank_gap_rho050_minus_rho000": unpaired_diff_ci(hi["B_rank_gap"]["per_world"], lo["B_rank_gap"]["per_world"]),
            }
        return {
            "model": hf_id,
            "aa_passed": True,
            "aa_hash": aa_h,
            "code_sha256_verified": exp_code_sha,
            "all_tiers": all_blk,
            "by_rho": by_rho,
            "coupling_contrast_rho050_minus_rho000": contrasts,
        }

    e24a_qwen = build_ladder(qa_pairs, (0.00, 0.25, 0.50), "Qwen/Qwen3-4B-Instruct-2507", aa_q["hashes"][0])
    e24a_llama = build_ladder(la_pairs, (0.00, 0.50), "meta-llama/Llama-3.1-8B", aa_l["hashes"][0])

    # Assemble full 48-pair (96-model) 2x2x2 E24-B presence factorial on Qwen3-4B
    qa_by_seed = {int(r["seed"]): r for r in qa_pairs}
    shared_00 = [qa_by_seed[int(sd)] for rk in ("0.00", "0.25") for sd in tbls["e24b_shared_00_seeds"][rk]]
    full_e24b = shared_00 + qb_new
    assert len(full_e24b) == 48

    e24b_by_rho = {}
    for rv in (0.00, 0.25):
        cells = {}
        for pc in (0, 1):
            for pm in (0, 1):
                sub = [p for p in full_e24b if abs(float(p["rho_bit"]) - rv) < 1e-9 and int(p["pres_coh"]) == pc and int(p["pres_mix"]) == pm]
                assert len(sub) == 6
                cells[f"pres_{pc}_{pm}"] = summarize_e24_subset(sub)
        fam_contrasts = {}
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            c10 = cells["pres_1_0"]["editors"][ed]
            c01 = cells["pres_0_1"]["editors"][ed]
            fam_contrasts[ed] = {
                "k1_gap_pres10_minus_pres01": unpaired_diff_ci(c10["k1_pass_gap"]["per_world"], c01["k1_pass_gap"]["per_world"]),
                "dev_sel_gap_pres10_minus_pres01": unpaired_diff_ci(c10["dev_selected_pass_gap"]["per_world"], c01["dev_selected_pass_gap"]["per_world"]),
                "B_rank_gap_pres10_minus_pres01": unpaired_diff_ci(c10["B_rank_gap"]["per_world"], c01["B_rank_gap"]["per_world"]),
            }
        e24b_by_rho[f"rho_{rv:.2f}"] = {"cells": cells, "familiarity_contrast_pres10_minus_pres01": fam_contrasts}

    return {
        "e24a_unseen_matched_familiarity": {"qwen3_4b": e24a_qwen, "llama31_8b": e24a_llama},
        "e24b_2x2_presence_factorial_qwen3_4b": {
            "n_total_pairs": 48,
            "n_total_models": 96,
            "by_rho": e24b_by_rho,
        },
    }


def summarize_e25(obs_dir: Path, lock_obj: dict) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-23/e25_organic_cities_sister_ablation.py"]
    hf_names = {
        "pythia14b": "EleutherAI/pythia-1.4b",
        "qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507",
        "llama31_8b": "meta-llama/Llama-3.1-8B",
    }
    models_out = {}
    for mkey, hf_id in hf_names.items():
        aa = json.loads((obs_dir / "e25_dev" / f"e25_{mkey}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True and aa["code_sha256"] == exp_code_sha
        files = sorted((obs_dir / "e25_main").glob(f"e25_{mkey}_main_*.json"))
        assert len(files) == 36
        trials = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        trials.sort(key=lambda r: r["trial_id"])
        for t in trials:
            assert t["code_sha256"] == exp_code_sha and t["demo_city_collisions"] == 0
        adm_trials = [t for t in trials if t["admissible"]]

        def eval_city_slice(sub: list[dict]) -> dict[str, Any]:
            if not sub:
                return {"n_cities": 0}
            cos_grp = ci_stat(t["preedit"]["within_cos_coh_minus_mix"] for t in sub)
            cos_pex = ci_stat(t["preedit"]["within_cos_per_example_coh_minus_mix"] for t in sub)
            cos_unw = ci_stat(t["preedit"]["within_cos_unwhitened_coh_minus_mix"] for t in sub)
            cos_nonlex = ci_stat(t["preedit"]["nonlexical_cos_coh_minus_mix"] for t in sub)

            regimes_sum = {}
            for reg_nm in ("with_sister_98", "without_sister"):
                ed_map = {}
                for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                    b_vals, k1_vals, ds_gap, fg_c, fg_m, sis_ret, sis_bleed, rul_ret = [], [], [], [], [], [], [], []
                    ds_coh, ds_mix, any_coh, any_mix = 0, 0, 0, 0
                    by_country_b: dict[str, list[float]] = {}
                    wlt = {"coh_win": 0, "mix_win": 0, "tie": 0}
                    pr_scores = {pr: [] for pr in PREDICTORS_5}

                    for t in sub:
                        ed = t["regimes"][reg_nm][ed_name]
                        rc, rm = ed["ranks"]["S_coh"], ed["ranks"]["S_mix"]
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
                        k1_vals.append(int(ed["edits"]["S_coh"][0]["success"]) - int(ed["edits"]["S_mix"][0]["success"]))
                        dc = int(ed["dev_selected"]["S_coh"]["test_success"])
                        dm = int(ed["dev_selected"]["S_mix"]["test_success"])
                        ds_coh += dc
                        ds_mix += dm
                        ds_gap.append(dc - dm)
                        fg_c.append(float(ed["dev_selected"]["S_coh"]["free_gen_exact_word_acc"]))
                        fg_m.append(float(ed["dev_selected"]["S_mix"]["free_gen_exact_word_acc"]))
                        pick_i = min(rc, 5)
                        sis_ret.append(float(ed["edits"]["S_coh"][pick_i]["test"]["sister_city_retention"]))
                        sis_bleed.append(float(ed["edits"]["S_coh"][pick_i]["test"]["sister_city_donor_bleed"]))
                        rul_ret.append(float(ed["edits"]["S_coh"][pick_i]["test"]["global_rule_retention"]))

                        y_cm = sign_int(bv)
                        ps = t["preedit"]["pair_signs_coh_cheaper"]
                        for pr in PREDICTORS_5:
                            pr_scores[pr].append(0.5 + 0.5 * ps[pr] * y_cm)

                    ed_map[ed_name] = {
                        "n_cities": len(sub),
                        "any_k32_coh_pass": any_coh,
                        "any_k32_mix_pass": any_mix,
                        "dev_selected_coh_pass": ds_coh,
                        "dev_selected_mix_pass": ds_mix,
                        "rank_wlt": wlt,
                        "B_rank_gap": ci_stat(b_vals),
                        "country_weighted_B_rank_gap": ci_stat([mean(by_country_b[ck]) for ck in sorted(by_country_b)]),
                        "k1_pass_gap": ci_stat(k1_vals),
                        "dev_selected_pass_gap": ci_stat(ds_gap),
                        "free_gen_exact_coh": ci_stat(fg_c),
                        "free_gen_exact_mix": ci_stat(fg_m),
                        "sister_city_retention_coh": ci_stat(sis_ret),
                        "sister_city_donor_bleed_coh": ci_stat(sis_bleed),
                        "global_rule_retention_coh_mean": float(mean(rul_ret)),
                        "predictors": {pr: ci_stat(pr_scores[pr]) for pr in PREDICTORS_5},
                    }
                regimes_sum[reg_nm] = ed_map

            # Paired within-city ablation: without_sister minus with_sister_98
            paired_ablation = {}
            for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                w_b = regimes_sum["with_sister_98"][ed_name]["B_rank_gap"]["per_world"]
                n_b = regimes_sum["without_sister"][ed_name]["B_rank_gap"]["per_world"]
                w_ds = regimes_sum["with_sister_98"][ed_name]["dev_selected_pass_gap"]["per_world"]
                n_ds = regimes_sum["without_sister"][ed_name]["dev_selected_pass_gap"]["per_world"]
                w_sr = regimes_sum["with_sister_98"][ed_name]["sister_city_retention_coh"]["per_world"]
                n_sr = regimes_sum["without_sister"][ed_name]["sister_city_retention_coh"]["per_world"]
                w_sb = regimes_sum["with_sister_98"][ed_name]["sister_city_donor_bleed_coh"]["per_world"]
                n_sb = regimes_sum["without_sister"][ed_name]["sister_city_donor_bleed_coh"]["per_world"]
                paired_ablation[ed_name] = {
                    "B_rank_gap_without_minus_with_sister": ci_stat([nb - wb for nb, wb in zip(n_b, w_b)]),
                    "dev_sel_gap_without_minus_with_sister": ci_stat([nd - wd for nd, wd in zip(n_ds, w_ds)]),
                    "sister_retention_without_minus_with_sister": ci_stat([ns - ws for ns, ws in zip(n_sr, w_sr)]),
                    "sister_donor_bleed_without_minus_with_sister": ci_stat([nb - wb for nb, wb in zip(n_sb, w_sb)]),
                }

            return {
                "n_cities": len(sub),
                "within_cos_grouped_coh_minus_mix": cos_grp,
                "within_cos_per_example_coh_minus_mix": cos_pex,
                "within_cos_unwhitened_coh_minus_mix": cos_unw,
                "nonlexical_cos_coh_minus_mix": cos_nonlex,
                "regimes": regimes_sum,
                "paired_sister_ablation": paired_ablation,
            }

        models_out[mkey] = {
            "hf_id": hf_id,
            "aa_passed": True,
            "aa_hash": aa["hashes"][0],
            "code_sha256_verified": exp_code_sha,
            "demo_city_collisions_total": 0,
            "n_cities_total": 36,
            "n_cities_admissible_75_75": len(adm_trials),
            "all_36_cities": eval_city_slice(trials),
            "admissible_75_75_subset": eval_city_slice(adm_trials),
        }
    return {"models": models_out}


def summarize_e26(obs_dir: Path, lock_obj: dict) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-23/e26_schur_vs_contrast_zero_drift.py"]
    aa = json.loads((obs_dir / "e26_dev" / "e26_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True and aa["code_sha256"] == exp_code_sha
    files = sorted((obs_dir / "e26_main").glob("e26_main_*.json"))
    assert len(files) == 32
    pairs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    pairs.sort(key=lambda r: r["seed"])
    for r in pairs:
        assert r["code_sha256"] == exp_code_sha

    def eval_e26_sub(sub_pairs: list[dict]) -> dict[str, Any]:
        n_m = 2 * len(sub_pairs)
        valid_m, both_pass = 0, 0
        inc_any, cmp_any, inc_ds, cmp_ds = 0, 0, 0, 0
        wlt_cmp_vs_inc = {"cmp_cheaper": 0, "inc_cheaper": 0, "tie": 0}
        pair_inc_minus_cmp_rank = []
        pair_inc_minus_cmp_l2sq = []
        pred_m = {pr: [] for pr in PREDICTORS_E26}
        pred_p = {pr: [] for pr in PREDICTORS_E26}

        for pr_rec in sub_pairs:
            rg_l, l2_l = [], []
            ps_seed = {pr: [] for pr in PREDICTORS_E26}
            for m in pr_rec["models"]:
                valid_m += int(m["base"]["valid"])
                ed = m["editor"]
                inc_k, cmp_k = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                ri, rc = ed["ranks"][inc_k], ed["ranks"][cmp_k]
                if max(ri, rc) < 10:
                    both_pass += 1
                    li = ed["min_pass_l2_sq"][inc_k]
                    lc = ed["min_pass_l2_sq"][cmp_k]
                    if li is not None and lc is not None:
                        l2_l.append(float(li - lc))
                inc_any += int(ri < 10)
                cmp_any += int(rc < 10)
                inc_ds += int(ed["dev_selected"][inc_k]["test_success"])
                cmp_ds += int(ed["dev_selected"][cmp_k]["test_success"])
                d_rk = ri - rc  # >0 => complete 3-of-3 cheaper; <0 => incomplete 3-of-4 cheaper!
                rg_l.append(float(d_rk))
                if d_rk > 0:
                    wlt_cmp_vs_inc["cmp_cheaper"] += 1
                elif d_rk < 0:
                    wlt_cmp_vs_inc["inc_cheaper"] += 1
                else:
                    wlt_cmp_vs_inc["tie"] += 1

                # Predictor ground truth: y_pq > 0 => P cheaper than Q; if tied discrete rank and both pass, also record discrete rank score
                y_pq = sign_int(ed["ranks"]["Q"] - ed["ranks"]["P"])
                p_signs = m["preedit"]["pair_signs_P_cheaper"]
                for pr in PREDICTORS_E26:
                    sc = 0.5 + 0.5 * p_signs[pr] * y_pq
                    pred_m[pr].append(sc)
                    ps_seed[pr].append(sc)
            pair_inc_minus_cmp_rank.append(mean(rg_l))
            if l2_l:
                pair_inc_minus_cmp_l2sq.append(mean(l2_l))
            for pr in PREDICTORS_E26:
                pred_p[pr].append(mean(ps_seed[pr]))

        h2h = {
            f"C_unit_minus_{other}": ci_stat([a - b for a, b in zip(pred_p["C_unit"], pred_p[other])])
            for other in PREDICTORS_E26 if other != "C_unit"
        }
        return {
            "n_pairs": len(sub_pairs),
            "n_models": n_m,
            "valid_models": valid_m,
            "both_pass_grid_models": both_pass,
            "any_grid_incomplete_3of4_pass": inc_any,
            "any_grid_complete_3of3_pass": cmp_any,
            "dev_selected_incomplete_3of4_pass": inc_ds,
            "dev_selected_complete_3of3_pass": cmp_ds,
            "model_wlt_complete_vs_incomplete": wlt_cmp_vs_inc,
            "rank_incomplete_minus_complete": ci_stat(pair_inc_minus_cmp_rank),
            "l2_sq_incomplete_minus_complete": ci_stat(pair_inc_minus_cmp_l2sq) if pair_inc_minus_cmp_l2sq else None,
            "predictors": {
                pr: {
                    "correct": pred_m[pr].count(1.0),
                    "wrong": pred_m[pr].count(0.0),
                    "ties": pred_m[pr].count(0.5),
                    "accuracy": ci_stat(pred_p[pr]),
                }
                for pr in PREDICTORS_E26
            },
            "head_to_head": h2h,
        }

    sub_lo = eval_e26_sub([p for p in pairs if abs(float(p["rho_B"]) - 0.00) < 1e-9])
    sub_hi = eval_e26_sub([p for p in pairs if abs(float(p["rho_B"]) - 0.25) < 1e-9])
    pooled = eval_e26_sub(pairs)

    # Idealized exact block-orthogonal two-block benchmark (rho_A = 0.40, rho_crit = 0.16, rho_B in {0.08, 0.28}, tau = 0.00)
    def exact_block_case(rho_a: float, rho_b: float) -> dict[str, Any]:
        h_id = np.eye(7, dtype=np.float64)
        for i in (0, 1, 2, 5):
            for j in (0, 1, 2, 5):
                if i != j:
                    h_id[i, j] = rho_a
        for i in (3, 4, 6):
            for j in (3, 4, 6):
                if i != j:
                    h_id[i, j] = rho_b
        h_inv = np.linalg.inv(h_id)
        z_inc = np.array([1.0 if i in (0, 1, 2) else 0.0 for i in range(7)], dtype=np.float64)
        z_cmp = np.array([1.0 if i in (3, 4, 6) else 0.0 for i in range(7)], dtype=np.float64)
        c_inc = float(z_inc @ h_inv @ z_inc)
        c_cmp = float(z_cmp @ h_inv @ z_cmp)
        t_inc = 2.0 * z_inc - 1.0
        t_cmp = 2.0 * z_cmp - 1.0
        r_inc = float(t_inc @ h_id @ t_inc)
        r_cmp = float(t_cmp @ h_id @ t_cmp)
        return {
            "rho_A": rho_a,
            "rho_B": rho_b,
            "rho_crit": round(rho_a - 1.5 * rho_a * rho_a, 6),
            "c_incomplete_3of4": round(c_inc, 6),
            "c_complete_3of3": round(c_cmp, 6),
            "C_unit_predicts_cheaper": "incomplete_3of4" if c_inc < c_cmp else "complete_3of3",
            "R_contrast_incomplete_3of4": round(r_inc, 6),
            "R_contrast_complete_3of3": round(r_cmp, 6),
            "R_contrast_predicts_cheaper": "incomplete_3of4" if r_inc > r_cmp else "complete_3of3",
        }

    return {
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "code_sha256_verified": exp_code_sha,
        "architecture": "SubwordSchurNet26 (2-layer contextual residual MLP with token embeddings, d_model=64, no self-attention)",
        "tau_drift_tolerance": 0.00,
        "rho_A": 0.25,
        "rho_crit": 0.15625,
        "idealized_two_block_benchmark": {
            "subcritical_rhoA040_rhoB008": exact_block_case(0.40, 0.08),
            "supercritical_rhoA040_rhoB028": exact_block_case(0.40, 0.28),
        },
        "subcritical_rhoB_000": sub_lo,
        "supercritical_rhoB_025": sub_hi,
        "pooled_64_models": pooled,
        "sign_flip_contrast_rhoB025_minus_rhoB000": unpaired_diff_ci(
            sub_hi["rank_incomplete_minus_complete"]["per_world"],
            sub_lo["rank_incomplete_minus_complete"]["per_world"],
        ),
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
                "done23": d.get("summary_metrics", {}).get("done23"),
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
    if not obs_dir.is_dir() and (HERE / "p23-observations.tar.zst").is_file():
        subprocess.run(["tar", "--zstd", "-xf", str(HERE / "p23-observations.tar.zst"), "-C", str(HERE)], check=True)

    lock_obj = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    e24_res = summarize_e24(obs_dir, lock_obj)
    e25_res = summarize_e25(obs_dir, lock_obj)
    e26_res = summarize_e26(obs_dir, lock_obj)
    runs_res = build_runs_manifest(logs_dir)

    for name, payload in (
        ("e24_familiarity_and_coupling", e24_res),
        ("e25_organic_cities_sister_ablation", e25_res),
        ("e26_schur_vs_contrast_zero_drift", e26_res),
        ("runs", runs_res),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
