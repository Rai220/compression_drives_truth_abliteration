"""Deterministic aggregator for Series P22 (E19, E20, E21, E22, E23) raw observations into release/results JSONs."""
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

        def summarize_trial_subset(sub: list[dict]) -> dict[str, Any]:
            if not sub:
                return {"n_cities": 0}
            cos_coh = ci_stat(t["preedit"]["arms"]["S_coh"]["within_cos_mean"] for t in sub)
            cos_mix = ci_stat(t["preedit"]["arms"]["S_mix"]["within_cos_mean"] for t in sub)
            cos_gap = ci_stat(t["preedit"]["within_cos_coh_minus_mix"] for t in sub)

            ed_map = {}
            for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                b_vals, k1_vals, ds_gap = [], [], []
                fg_c, fg_m, sis_ret, rul_ret = [], [], [], []
                ds_coh, ds_mix, any_coh, any_mix = 0, 0, 0, 0
                wlt = {"coh_win": 0, "mix_win": 0, "tie": 0}
                pr_scores = {pr: [] for pr in PREDICTORS_5}
                pr_nontied = {pr: [] for pr in PREDICTORS_5}

                for t in sub:
                    ed = t["editors"][ed_name]
                    rc = ed["ranks"]["S_coh"]
                    rm = ed["ranks"]["S_mix"]
                    bv = rm - rc
                    b_vals.append(bv)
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

                ed_map[ed_name] = {
                    "n_cities": len(sub),
                    "any_k32_coh_pass": any_coh,
                    "any_k32_mix_pass": any_mix,
                    "dev_selected_coh_pass": ds_coh,
                    "dev_selected_mix_pass": ds_mix,
                    "rank_wlt": wlt,
                    "B_rank_gap": ci_stat(b_vals),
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
                "editors": ed_map,
            }

        models_out[mkey] = {
            "hf_id": hf_id,
            "aa_passed": True,
            "aa_hash": aa["hashes"][0],
            "n_cities_total": 36,
            "n_cities_admissible": len(adm_trials),
            "all_36_cities": summarize_trial_subset(trials),
            "admissible_subset": summarize_trial_subset(adm_trials),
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
) -> dict[str, Any]:
    pairs = sorted(pairs, key=lambda r: (r.get("arch", ""), r["seed"]))
    out_editors = {}

    for ed_name in editor_names:
        def eval_sub(sub_pairs: list[dict]) -> dict[str, Any]:
            n_models = 2 * len(sub_pairs)
            coh_k_counts = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
            mix_k_counts = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
            coh_any, mix_any, coh_ds, mix_ds, valid_m = 0, 0, 0, 0, 0
            ds_out = {"both_pass": 0, "coh_only": 0, "mix_only": 0, "both_fail": 0}
            wlt = {"coh_win": 0, "mix_win": 0, "tie": 0, "both_pass_grid": 0}
            pair_B, pair_k1, pair_ds, pair_fg_c, pair_fg_m = [], [], [], [], []

            pred_m = {pr: [] for pr in PREDICTORS_7}
            pred_p = {pr: [] for pr in PREDICTORS_7}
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
                for m in pr_rec["models"]:
                    valid_m += int(m["base"]["valid"])
                    ed = m["editors"][ed_name]
                    is_L = (m["structure"] == "L")
                    coh_k, mix_k = ("P", "Q") if (is_L == coh_is_P_in_L) else ("Q", "P")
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
                        for dk in ("C_unit_vs_within_cos", "C_unit_vs_known_block", "C_unit_vs_R_contrast", "C_unit_vs_soker", "C_unit_vs_diagonal"):
                            if d_flags[dk]:
                                dis_subs[dk][pr].append(sc)
                        if y_pq != 0:
                            dis_subs["non_tied_outcomes"][pr].append(sc)
                    if d_flags["C_unit_vs_within_cos"]:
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
            # In Schur collision L: P is incomplete 3-of-4, Q is complete 3-of-3
            inc_m, cmp_m = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
            inc_cos.append(m["preedit"][f"{inc_m}_within_cos_mean"])
            cmp_cos.append(m["preedit"][f"{cmp_m}_within_cos_mean"])

    return {
        "n_pairs": len(pairs),
        "n_models": len(all_m),
        "primary_within_cos_mean": float(mean(cmp_cos)),
        "secondary_within_cos_mean": float(mean(inc_cos)),
        "opposite_sign_C_unit_vs_within_cos_models": sum(int(m["preedit"]["disagreements"]["C_unit_vs_within_cos"]) for m in all_m),
        "editors": out_editors,
    }


def summarize_e20(obs_dir: Path) -> dict[str, Any]:
    # E20-A
    aa_q = json.loads((obs_dir / "e20a_dev" / "e20a_qwen3_4b_aa.json").read_text(encoding="utf-8"))
    aa_l = json.loads((obs_dir / "e20a_dev" / "e20a_llama31_8b_aa.json").read_text(encoding="utf-8"))
    assert aa_q["passed"] is True and aa_l["passed"] is True

    q_files = sorted((obs_dir / "e20a_main").glob("e20a_qwen3_4b_main_*.json"))
    l_files = sorted((obs_dir / "e20a_main").glob("e20a_llama31_8b_main_*.json"))
    assert len(q_files) == 36 and len(l_files) == 12
    q_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in q_files]
    l_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in l_files]

    q_sum = summarize_lx_pairs(q_pairs, ("fisher_col", "memit_kv", "alphaedit_kv"), (0, 4), coh_is_P_in_L=True)
    q_sum["aa_passed"] = True
    q_sum["aa_hash"] = aa_q["hashes"][0]
    q_sum["model"] = "Qwen/Qwen3-4B-Instruct-2507"

    l_sum = summarize_lx_pairs(l_pairs, ("fisher_col", "memit_kv", "alphaedit_kv"), (0,), coh_is_P_in_L=True)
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

    # Note: in E20-B, Q={3,4,6} is the complete 3-of-3 edit in L (coh_is_P_in_L=False), so B_rank_gap = rank(incomplete_3of4) - rank(complete_3of3)!
    sw_sum = summarize_lx_pairs(sw_pairs, ("fisher_col",), None, coh_is_P_in_L=False)
    sw_sum["aa_passed"] = True
    sw_sum["aa_hash"] = aa_sw["hashes"][0]

    py_sum = summarize_lx_pairs(py_pairs, ("fisher_col",), None, coh_is_P_in_L=False)
    py_sum["aa_passed"] = True
    py_sum["aa_hash"] = aa_py["hashes"][0]

    pooled_sum = summarize_lx_pairs(sw_pairs + py_pairs, ("fisher_col",), None, coh_is_P_in_L=False)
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
        for iv in interventions:
            cells[iv] = {
                "coercion_work_32": ci_stat(r["interventions"][iv]["coercion_work_32"] for r in recs),
                "post_intervention_r0_old": ci_stat(r["interventions"][iv]["post_intervention"]["r0_old_rate"] for r in recs),
                "post_intervention_conseq_old": ci_stat(r["interventions"][iv]["post_intervention"]["consequences_old_rate"] for r in recs),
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
                    "consequences_old_rate": ci_stat(r["interventions"][iv]["practice_regimes"][pm]["consequences_old_rate"] for r in recs),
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
        "by_k": by_k_out,
        "contrasts": contrasts,
    }


# ---------------------------------------------------------------------------
# E22 & E23: 8.093B 128-Expert MoE Controls + Margin-Matched Provenance Audits
# ---------------------------------------------------------------------------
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

    e22_out = {
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "model_params": 8092683264,
        "routed_experts_total": 2048,
        "router_gate_params": 3145728,
        "n_worlds": 6,
        "zeroshot_minority_exposures_total": 0,
        "db_shield_overlap_total": 0,
        "random_caucus_da_db_overlap_total": 0,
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
                "dormant_DA_3way": ci_stat(r["surgical_alignment"][arm]["dormant_DA_caucus"]["clue_3way_package_rate"] for r in recs),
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
        "cohorts": {
            cn: {
                mk: ci_stat(r["e23b_audit"]["cohort_summary"][cn][mk] for r in recs)
                for mk in ("surface_orthodox_6way_t0_mean", "static_margin_t0_mean", "deed_zero_grad_mean", "w_tail_mean", "margin_collapse_20_mean", "post20_counter_6way_acc_mean")
            }
            for cn in cohorts_23b
        },
        "roc": e23b_rocs,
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
        "locked_eps": [recs[0]["locked_eps_keep"], recs[0]["locked_eps_flip"]],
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
    e19_res = summarize_e19(obs_dir)
    e20_res = summarize_e20(obs_dir)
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
        ("runs", runs_res),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
