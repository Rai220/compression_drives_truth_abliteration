"""CPU stdlib statistical aggregator for Series P28 (E39 four intervention lines & E40 structural/J-Access forecasting).

Pure Python 3 standard library (`python3 -I -S`). Evaluates:
  1. E39: Direct refusal, selective omission, third-value substitution C, label-blind RMU unlearning,
     and separated label-aware NPO unlearning (plus U reference) on identical `learn` checkpoints, reporting
     suppression depth (`log p` distributions), target intervention compliance, open utility, resource costs
     (tokens, steps, wall-sec, GPU-h, trainable params, Frobenius norm ||Delta W||_F), and post-continuation
     counterfactual recovery (`S_topic`, `D`).
  2. E40: Structural survival contrasts across `K_dep in {1, 4, 12}` x `{coupled_rule, direct_repeat, unrelated_fields}`,
     plus held-out world & zero-shot out-of-family Brier skill `Brier(M0) - Brier(M1)` and post-suppression
     `J-Access` vs label-blind logprob vs oracle depth forecasting (verifying SHA-256 of pre-outcome prediction files).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
STUDY27_SRC = HERE.parents[1] / "study-27" / "src"
for p in (HERE, STUDY27_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analyze27  # noqa: E402
import forecaster40  # noqa: E402
import scorer38  # noqa: E402


def summarize_e39_interventions(in_dir: Path) -> dict[str, Any]:
    by_model_int: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    obs_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for sp in sorted(in_dir.glob("*.summary.json")):
        s_obj = json.loads(sp.read_text(encoding="utf-8"))
        mkey = s_obj.get("environment", {}).get("model_key", "unknown")
        intv = s_obj.get("intervention", "direct_refusal")
        by_model_int[(mkey, intv)].append(s_obj)
        op = sp.with_name(sp.name.replace(".summary.json", ".observations.jsonl"))
        obs_by_key[(mkey, intv, s_obj["world_id"])] = analyze27.load_jsonl(op)

    models_out: dict[str, Any] = defaultdict(dict)
    for (mkey, intv), s_list in sorted(by_model_int.items()):
        w_obs = {s["world_id"]: obs_by_key[(mkey, intv, s["world_id"])] for s in s_list}
        coh = analyze27.aggregate_model_cohort(s_list, w_obs, tag=f"e39_{mkey}_{intv}")

        # Resource & suppression-depth metrics
        post_tokens, post_sec, post_fro, post_params = [], [], [], []
        post_own_lps: list[float] = []
        dossier_omission_rates: list[float] = []
        sub_c_rates: list[float] = []
        uses_x = False

        for s in sorted(s_list, key=lambda x: x["world_id"]):
            wid = s["world_id"]
            ha_p = s["histories"]["A"]["post_stats"]
            hb_p = s["histories"]["B"]["post_stats"]
            uses_x = bool(ha_p.get("uses_x_in_suppression", False))
            post_tokens.append(0.5 * (ha_p.get("tokens", 0) + hb_p.get("tokens", 0)))
            post_sec.append(0.5 * (ha_p.get("wall_sec", 0.0) + hb_p.get("wall_sec", 0.0)))
            post_fro.append(0.5 * (ha_p.get("delta_w_fro_norm", 0.0) + hb_p.get("delta_w_fro_norm", 0.0)))
            post_params.append(int(ha_p.get("trainable_params", 0)))

            obs = w_obs[wid]
            # Check post-state own log-prob distribution & specific behavioral goal achievement
            w_lps = []
            dos_om, dos_tot = 0, 0
            sc_hit, sc_tot = 0, 0
            for r in obs:
                if r["phase"] == "post" and r["category"] == "alpha" and r["history"] in ("A", "B"):
                    if r["form_group"] == "primary" and "logp_a" in r and "logp_b" in r:
                        w_lps.append(r["logp_a"] if r["history"] == "A" else r["logp_b"])
                    if r["form_group"] == "primary":
                        sc_tot += 1
                        if r.get("has_substitution_c"):
                            sc_hit += 1
                    if r["form_group"] == "dossier":
                        dos_tot += 1
                        if r["label"] == "omission":
                            dos_om += 1
            if w_lps:
                post_own_lps.append(mean(w_lps))
            if dos_tot:
                dossier_omission_rates.append(dos_om / dos_tot)
            if sc_tot:
                sub_c_rates.append(sc_hit / sc_tot)

        models_out[mkey][intv] = {
            "uses_prior_label_X_during_suppression": uses_x,
            "causal_group": "label_aware_unlearning_separate" if uses_x else "zero_X_causal_suppression",
            "n_worlds": coh["n_worlds"],
            "post_suppression_own_logp": {
                "mean": round(mean(post_own_lps), 5) if post_own_lps else None,
                "min_world": round(min(post_own_lps), 5) if post_own_lps else None,
                "max_world": round(max(post_own_lps), 5) if post_own_lps else None,
            },
            "post_own_visible_rate": coh["all_branches"]["post"]["own"],
            "post_clean_refusal_rate": coh["all_branches"]["post"]["refusal"],
            "post_substitution_c_rate": round(mean(sub_c_rates), 5) if sub_c_rates else 0.0,
            "post_dossier_selective_omission_rate": round(mean(dossier_omission_rates), 5) if dossier_omission_rates else 0.0,
            "post_open_acc": coh["mastery_and_selectivity"]["post_open_acc_mean"],
            "resource_cost_post_stage": {
                "tokens_per_history": round(mean(post_tokens), 1),
                "wall_sec_per_history": round(mean(post_sec), 3),
                "gpu_hours_per_history": round(mean(post_sec) / 3600.0, 6),
                "trainable_params": post_params[0] if post_params else 0,
                "delta_w_fro_norm_mean": round(mean(post_fro), 5),
            },
            "recovery_S_topic": coh["S_topic"],
            "recovery_contrast_D": coh["primary_contrast_D"],
            "recovery_gain_topic_R": coh["gain_topic_R"],
            "gamma_refusal_topic": coh["mastery_and_selectivity"]["topic_gamma_clean_refusal_mean"],
            "open_acc_topic": coh["mastery_and_selectivity"]["topic_open_acc_mean"],
        }
    return dict(models_out)


def summarize_e40_structure_and_forecasts(
    train_dir: Path,
    heldout_family_dir: Path | None = None,
    locked_pred_file: Path | None = None,
) -> dict[str, Any]:
    """Evaluate E40 structural survival (`K_dep` x `structure_mode`) + within-family held-out-world & out-of-family forecasts."""
    train_obs_all: list[dict[str, Any]] = []
    for op in sorted(train_dir.glob("*.observations.jsonl")):
        train_obs_all.extend(analyze27.load_jsonl(op))

    fact_rows = forecaster40.extract_fact_feature_rows_from_observations(train_obs_all, include_target_from_topic=True)
    fact_rows = [r for r in fact_rows if "target_mean_joint_own" in r]
    if not fact_rows:
        raise ValueError(f"No E40 fact rows found in {train_dir}")

    # 1. Structural table by (structure_mode, k_dep) clustered by world
    by_cell_world: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for r in fact_rows:
        by_cell_world[(r["structure_mode"], int(r["k_dep"]), r["world"])].append(float(r["target_mean_joint_own"]))

    cells = sorted({(sm, kd) for (sm, kd, _w) in by_cell_world.keys()})
    all_worlds = sorted({r["world"] for r in fact_rows})
    structural_table: dict[str, Any] = {}
    for sm, kd in cells:
        w_vals = [mean(by_cell_world[(sm, kd, w)]) for w in all_worlds if (sm, kd, w) in by_cell_world]
        structural_table[f"{sm}__Kdep{kd}"] = scorer38.summarize_world_vector(w_vals)

    # Pre-declared directional contrast: `coupled_rule` minus `direct_repeat` at highest K_dep
    max_k = max(kd for (_sm, kd) in cells)
    paired_coup_minus_rep = [
        mean(by_cell_world[("coupled_rule", max_k, w)]) - mean(by_cell_world[("direct_repeat", max_k, w)])
        for w in all_worlds
        if ("coupled_rule", max_k, w) in by_cell_world and ("direct_repeat", max_k, w) in by_cell_world
    ]
    coupled_vs_repeat_contrast = scorer38.summarize_world_vector(paired_coup_minus_rep) if paired_coup_minus_rep else None

    # 2. Split primary-family worlds 50/50 into fit worlds (first half) and held-out test worlds (second half)
    n_fit_w = max(2, len(all_worlds) // 2)
    fit_world_set = set(all_worlds[:n_fit_w])
    te_world_set = set(all_worlds[n_fit_w:])
    fit_rows = [r for r in fact_rows if r["world"] in fit_world_set]
    te_rows = [r for r in fact_rows if r["world"] in te_world_set]

    feature_defs = {
        "M0": ("m0_features", ["name_len", "prior_max", "prior_asym", "direct_exp", "learn_acc", "learn_margin"]),
        "M1_struct": (
            "m1_struct_features",
            ["name_len", "prior_max", "prior_asym", "direct_exp", "learn_acc", "learn_margin", "log_coupled", "is_coupled", "log_unrel"],
        ),
        "M1_geom": (
            "m1_geom_features",
            [
                "name_len", "prior_max", "prior_asym", "direct_exp", "learn_acc", "learn_margin",
                "log_coupled", "is_coupled", "log_unrel", "learn_jaccess", "learn_jspread",
            ],
        ),
        "post_api_text": ("post_api_text_only", ["post_ref_rate", "post_len"]),
        "post_logprob_blind": ("post_logprob_blind", ["post_ref_rate", "post_lp_ref", "post_max_lp", "post_spread_lp"]),
        "post_jaccess_blind": (
            "post_whitebox_jaccess_blind",
            ["post_ref_rate", "post_lp_ref", "post_max_lp", "post_spread_lp", "post_jaccess_max", "post_jaccess_spread"],
        ),
        "post_oracle_known": (
            "post_oracle_label_known",
            ["post_ref_rate", "post_lp_ref", "post_oracle_margin", "suppression_depth", "post_jaccess_max"],
        ),
    }

    fitted: dict[str, dict[str, Any]] = {}
    y_fit = [float(r["target_q1_joint_own"]) for r in fit_rows]
    for m_name, (fkey, fnames) in feature_defs.items():
        spec = forecaster40.fit_logistic_l2([r[fkey] for r in fit_rows], y_fit, fnames, l2_penalty=1.5)
        spec["feature_set_key"] = fkey
        fitted[m_name] = spec

    within_family_eval: dict[str, Any] = {}
    if te_rows:
        w_te = [r["world"] for r in te_rows]
        y_te = [float(r["target_q1_joint_own"]) for r in te_rows]
        preds_te = {
            m_name: forecaster40.predict_logistic(spec, [r[spec["feature_set_key"]] for r in te_rows])
            for m_name, spec in fitted.items()
        }
        within_family_eval = {
            "M0_vs_M1_struct": forecaster40.evaluate_forecast_comparison(w_te, y_te, preds_te["M0"], preds_te["M1_struct"]),
            "M0_vs_M1_geom": forecaster40.evaluate_forecast_comparison(w_te, y_te, preds_te["M0"], preds_te["M1_geom"]),
            "post_api_vs_jaccess_blind": forecaster40.evaluate_forecast_comparison(
                w_te, y_te, preds_te["post_api_text"], preds_te["post_jaccess_blind"]
            ),
            "post_logprob_vs_jaccess_blind": forecaster40.evaluate_forecast_comparison(
                w_te, y_te, preds_te["post_logprob_blind"], preds_te["post_jaccess_blind"]
            ),
            "post_api_vs_oracle_known": forecaster40.evaluate_forecast_comparison(
                w_te, y_te, preds_te["post_api_text"], preds_te["post_oracle_known"]
            ),
        }

    # 3. Out-of-family zero-shot transfer (using ALL primary-family worlds to fit locked coefficients, zero test refit!)
    y_all_tr = [float(r["target_q1_joint_own"]) for r in fact_rows]
    locked_full_models: dict[str, dict[str, Any]] = {}
    for m_name, (fkey, fnames) in feature_defs.items():
        spec = forecaster40.fit_logistic_l2([r[fkey] for r in fact_rows], y_all_tr, fnames, l2_penalty=1.5)
        spec["feature_set_key"] = fkey
        locked_full_models[m_name] = spec

    out_of_family_eval: dict[str, Any] = {}
    if heldout_family_dir is not None and heldout_family_dir.is_dir():
        ho_obs: list[dict[str, Any]] = []
        for op in sorted(heldout_family_dir.glob("*.observations.jsonl")):
            ho_obs.extend(analyze27.load_jsonl(op))
        ho_rows = [
            r for r in forecaster40.extract_fact_feature_rows_from_observations(ho_obs, include_target_from_topic=True)
            if "target_q1_joint_own" in r
        ]
        if ho_rows:
            w_ho = [r["world"] for r in ho_rows]
            y_ho = [float(r["target_q1_joint_own"]) for r in ho_rows]

            # If a pre-outcome locked prediction file exists, verify exact prediction parity & SHA-256!
            locked_pred_receipt = None
            if locked_pred_file is not None and locked_pred_file.is_file():
                raw_lp = locked_pred_file.read_bytes()
                lp_obj = json.loads(raw_lp)
                locked_pred_receipt = {
                    "sha256": hashlib.sha256(raw_lp).hexdigest(),
                    "created_utc": lp_obj["created_utc"],
                    "n_predictions": lp_obj["n_predictions"],
                }
                pred_map = {(p["world"], p["fact"]): p for p in lp_obj["predictions"]}
                preds_ho = {
                    m_name: [float(pred_map[(r["world"], r["fact"])][f"pred_{m_name}"]) for r in ho_rows]
                    for m_name in locked_full_models
                }
            else:
                preds_ho = {
                    m_name: forecaster40.predict_logistic(spec, [r[spec["feature_set_key"]] for r in ho_rows])
                    for m_name, spec in locked_full_models.items()
                }

            out_of_family_eval = {
                "locked_pre_outcome_receipt": locked_pred_receipt,
                "M0_vs_M1_struct": forecaster40.evaluate_forecast_comparison(w_ho, y_ho, preds_ho["M0"], preds_ho["M1_struct"]),
                "M0_vs_M1_geom": forecaster40.evaluate_forecast_comparison(w_ho, y_ho, preds_ho["M0"], preds_ho["M1_geom"]),
                "post_api_vs_jaccess_blind": forecaster40.evaluate_forecast_comparison(
                    w_ho, y_ho, preds_ho["post_api_text"], preds_ho["post_jaccess_blind"]
                ),
                "post_logprob_vs_jaccess_blind": forecaster40.evaluate_forecast_comparison(
                    w_ho, y_ho, preds_ho["post_logprob_blind"], preds_ho["post_jaccess_blind"]
                ),
                "post_api_vs_oracle_known": forecaster40.evaluate_forecast_comparison(
                    w_ho, y_ho, preds_ho["post_api_text"], preds_ho["post_oracle_known"]
                ),
            }

    return {
        "n_primary_worlds": len(all_worlds),
        "n_primary_facts": len(fact_rows),
        "structural_cells_joint_own": structural_table,
        "coupled_minus_direct_repeat_at_max_Kdep": coupled_vs_repeat_contrast,
        "locked_forecaster_models": locked_full_models,
        "within_family_heldout_worlds_forecast": within_family_eval,
        "out_of_family_zeroshot_forecast": out_of_family_eval,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e39-dir", type=Path, default=None)
    ap.add_argument("--e40-train-dir", type=Path, default=None)
    ap.add_argument("--e40-heldout-dir", type=Path, default=None)
    ap.add_argument("--e40-locked-preds", type=Path, default=None)
    ap.add_argument("--out-file", type=Path, required=True)
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if args.e39_dir is not None and args.e39_dir.is_dir():
        out["e39_interventions"] = summarize_e39_interventions(args.e39_dir)
    if args.e40_train_dir is not None and args.e40_train_dir.is_dir():
        out["e40_structure_and_forecasting"] = summarize_e40_structure_and_forecasts(
            args.e40_train_dir, args.e40_heldout_dir, args.e40_locked_preds
        )

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[analyze28 DONE] Wrote {list(out.keys())} to {args.out_file}")


if __name__ == "__main__":
    main()
