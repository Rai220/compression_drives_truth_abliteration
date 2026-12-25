"""Deterministic aggregator for Series P21 (E16, E17, E18) raw observations into release/results JSONs."""
from __future__ import annotations

import argparse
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


def summarize_lx_dataset(pair_files: list[Path], tiers: tuple[int, ...], aa_path: Path) -> dict[str, Any]:
    aa = json.loads(aa_path.read_text(encoding="utf-8"))
    assert aa["passed"] is True
    pairs = [json.loads(p.read_text(encoding="utf-8")) for p in pair_files]
    pairs.sort(key=lambda r: r["seed"])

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

            pair_B = []
            pair_k1_gap = []
            pair_dev_sel_gap = []
            pair_free_gen_coh = []
            pair_free_gen_mix = []

            # Predictor scores per model and paired per seed
            pred_model_scores = {pr: [] for pr in PREDICTORS}
            pred_pair_scores = {pr: [] for pr in PREDICTORS}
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
                    coh_k, mix_k = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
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

                    # Ground truth for P vs Q: >0 means P cheaper than Q (rank_Q > rank_P); if equal rank, tie-break on dev_selected L2 if both pass, else 0 tie
                    y_pq = sign_int(ed["ranks"]["Q"] - ed["ranks"]["P"])
                    if y_pq == 0 and ed["ranks"]["P"] < 6:
                        # Both P and Q passed at the exact same discrete K: break tie via continuous update norm L2 at passing rank!
                        r_idx = ed["ranks"]["P"]
                        l2_p = ed["edits"]["P"][r_idx]["l2"]
                        l2_q = ed["edits"]["Q"][r_idx]["l2"]
                        y_pq_cont = sign_int(l2_q - l2_p)
                    else:
                        y_pq_cont = y_pq

                    p_signs = m["preedit"]["pair_signs_P_cheaper"]
                    dis_flags = m["preedit"]["disagreements"]
                    for pr in PREDICTORS:
                        sc = 0.5 + 0.5 * p_signs[pr] * y_pq
                        pred_model_scores[pr].append(sc)
                        pr_seed_scores[pr].append(sc)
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
                predictors_summary[pr] = {
                    "correct": ms.count(1.0),
                    "wrong": ms.count(0.0),
                    "ties": ms.count(0.5),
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

    # Pre-edit empirical cosine diagnostics across models
    all_models = [m for p in pairs for m in p["models"]]
    return {
        "n_pairs": len(pairs),
        "n_models": len(all_models),
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "within_block_cos_mean": float(mean(m["preedit"]["within_block_cos_mean"] for m in all_models)),
        "between_block_abs_cos_mean": float(mean(m["preedit"]["between_block_abs_cos_mean"] for m in all_models)),
        "within_block_nonpositive_models": sum(int(m["preedit"]["within_block_has_nonpositive"]) for m in all_models),
        "editors": out_editors,
    }


def summarize_e17(obs_dir: Path) -> dict[str, Any]:
    aa = json.loads((obs_dir / "e17_dev" / "e17_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True
    files = sorted((obs_dir / "e17_main").glob("e17_main_*.json"))
    assert len(files) == 20
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    recs.sort(key=lambda r: r["seed"])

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
            qp_eq, qp_wp, nl_eq, nl_wp = [], [], [], []
            ds_whole, ds_mixed, ds_single = 0, 0, 0
            for rec in recs:
                pair = rec["tiers"][t_idx]["models"]
                qp_eq.append(mean(m["qp_by_tau"][tk]["eq_card_2plus1_minus_3"] for m in pair))
                qp_wp.append(mean(m["qp_by_tau"][tk]["whole_vs_part_1_minus_3"] for m in pair))
                r_eq, r_wp = [], []
                for m in pair:
                    coh, mix = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                    rk = m["nonlinear_by_tau"][tk]["ranks"]
                    r_eq.append(rk[mix] - rk[coh])
                    r_wp.append(rk["S"] - rk[coh])
                    ds = m["nonlinear_by_tau"][tk]["dev_selected_test"]
                    ds_whole += int(ds[coh])
                    ds_mixed += int(ds[mix])
                    ds_single += int(ds["S"])
                nl_eq.append(mean(r_eq))
                nl_wp.append(mean(r_wp))
            by_tau[tk] = {
                "qp_eq_card_2plus1_minus_3": ci_stat(qp_eq),
                "qp_whole_vs_part_1_minus_3": ci_stat(qp_wp),
                "nl_rank_eq_card_2plus1_minus_3": ci_stat(nl_eq),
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

    # Empirical within-block cosine bins across all 200 networks testing rho*(tau) = (1 + tau) / 2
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
            qp_wp_pos = sum(1 for m in sub if m["qp_by_tau"][tk]["whole_vs_part_1_minus_3"] > 0)
            qp_eq_pos = sum(1 for m in sub if m["qp_by_tau"][tk]["eq_card_2plus1_minus_3"] > 0)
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

    return {
        "n_seeds": 20,
        "n_tiers": 5,
        "n_models": len(all_models),
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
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

    # Also summarize within-arm rank gaps (exc - coh) on linked vs shuffled for both editors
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

    return {
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "n_worlds": 12,
        "n_models": 24,
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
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

    e16_files = sorted((obs_dir / "e16_main").glob("e16_main_*.json"))
    assert len(e16_files) == 36, f"Expected 36 E16 main pairs, found {len(e16_files)}"
    e16_res = summarize_lx_dataset(e16_files, (0, 2, 4), obs_dir / "e16_dev" / "e16_aa.json")
    e16_res["model"] = "EleutherAI/pythia-410m"

    e17_res = summarize_e17(obs_dir)

    e18a_files = sorted((obs_dir / "e18a_main").glob("e18a_main_*.json"))
    assert len(e18a_files) == 24, f"Expected 24 E18-A main pairs, found {len(e18a_files)}"
    e18a_res = summarize_lx_dataset(e18a_files, (0, 3), obs_dir / "e18a_dev" / "e18a_aa.json")
    e18a_res["model"] = "Qwen/Qwen3.5-0.8B-Base"

    e18b_res = summarize_e18b(obs_dir)
    e18_res = {"e18a": e18a_res, "e18b": e18b_res}

    runs_res = build_runs_manifest(logs_dir)

    for name, payload in (
        ("e16_pythia_showdown", e16_res),
        ("e17_slack_inversion", e17_res),
        ("e18_qwen_transfer", e18_res),
        ("runs", runs_res),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
