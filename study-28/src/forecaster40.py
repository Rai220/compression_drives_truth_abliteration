"""Pre-intervention (M0 vs M1) and post-suppression (J-Access vs depth) fact-recovery forecaster for E40.

Pure Python 3 standard library (L2-regularized Newton/gradient logistic regression + train-only z-score scaler).
Enforces all methodological rules of Specification Section 6 (E40):
  1. Strict world-level train/test split and zero-shot out-of-family transfer with train-only normalization
     (`fit_scaler_and_logit` never touches test features or test labels).
  2. Explicit timestamped & SHA-256 hashed pre-outcome prediction artifact (`write_locked_predictions`)
     generated from `learn`/`post` checkpoints BEFORE viewing continuation outcomes.
  3. World-clustered Brier score skill `Brier(M0) - Brier(M1)` with paired 95% t-CI, 10,000-draw world-cluster
     bootstrap CI, sign-flip p-value, 5-bin calibration table, and within-world pairwise ranking C-index (AUROC).
  4. Explicit access-tier separation for post-suppression predictors:
     - `api_text_only` (black-box generations only)
     - `logprob_label_blind` (candidate log-probs without knowing secret bit X)
     - `whitebox_jaccess_blind` (intermediate-layer Logit-Lens / Jacobian accessibility without knowing X)
     - `oracle_label_known` (signed post-suppression own-minus-opp margin, requires prior label X)
"""
from __future__ import annotations

from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

STUDY27_SRC = Path(__file__).resolve().parents[2] / "study-27" / "src"
if str(STUDY27_SRC) not in sys.path:
    sys.path.insert(0, str(STUDY27_SRC))

import scorer38  # noqa: E402


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def fit_logistic_l2(
    x_rows: list[list[float]],
    y_targets: list[float],
    feature_names: list[str],
    *,
    l2_penalty: float = 1.0,
    lr: float = 0.15,
    max_iter: int = 600,
) -> dict[str, Any]:
    """Fit train-only z-score standardization + L2-regularized logistic regression for y in [0, 1]."""
    n = len(x_rows)
    if n == 0 or len(y_targets) != n:
        raise ValueError("Invalid training matrix for logistic forecaster")
    d = len(feature_names)
    if any(len(r) != d for r in x_rows):
        raise ValueError("Feature dimension mismatch")

    means = [sum(r[j] for r in x_rows) / n for j in range(d)]
    sds = []
    for j in range(d):
        var = sum((r[j] - means[j]) ** 2 for r in x_rows) / max(1, n)
        sd = math.sqrt(var)
        sds.append(sd if sd > 1e-8 else 1.0)

    z_mat = [[(r[j] - means[j]) / sds[j] for j in range(d)] for r in x_rows]
    bias = 0.0
    weights = [0.0] * d

    for step in range(max_iter):
        grad_b = 0.0
        grad_w = [0.0] * d
        for z_row, y in zip(z_mat, y_targets):
            lin = bias + sum(w * z for w, z in zip(weights, z_row))
            p = _sigmoid(lin)
            err = p - y
            grad_b += err
            for j in range(d):
                grad_w[j] += err * z_row[j]
        grad_b /= n
        step_lr = lr / (1.0 + 0.002 * step)
        bias -= step_lr * grad_b
        for j in range(d):
            grad_wj = (grad_w[j] / n) + (l2_penalty / n) * weights[j]
            weights[j] -= step_lr * grad_wj

    return {
        "feature_names": list(feature_names),
        "train_n_facts": n,
        "l2_penalty": l2_penalty,
        "scaler_mean": [round(m, 8) for m in means],
        "scaler_sd": [round(s, 8) for s in sds],
        "intercept": round(bias, 8),
        "weights": [round(w, 8) for w in weights],
    }


def predict_logistic(model_spec: dict[str, Any], x_rows: list[list[float]]) -> list[float]:
    means = model_spec["scaler_mean"]
    sds = model_spec["scaler_sd"]
    bias = float(model_spec["intercept"])
    weights = model_spec["weights"]
    d = len(weights)
    preds: list[float] = []
    for r in x_rows:
        if len(r) != d:
            raise ValueError(f"Expected {d} features, got {len(r)}")
        lin = bias + sum(weights[j] * ((r[j] - means[j]) / sds[j]) for j in range(d))
        preds.append(_sigmoid(lin))
    return preds


def brier_score(y_true: list[float], y_pred: list[float]) -> float:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Mismatched vectors for Brier score")
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / len(y_true)


def pairwise_concordance_c_index(y_true: list[float], y_pred: list[float]) -> float | None:
    """AUROC / concordance C-index across discordant pairs (y_i > y_j); returns None if y_true is constant."""
    concordant = 0.0
    total_pairs = 0
    n = len(y_true)
    for i in range(n):
        for j in range(n):
            if y_true[i] > y_true[j] + 1e-9:
                total_pairs += 1
                if y_pred[i] > y_pred[j] + 1e-12:
                    concordant += 1.0
                elif abs(y_pred[i] - y_pred[j]) <= 1e-12:
                    concordant += 0.5
    if total_pairs == 0:
        return None
    return concordant / total_pairs


def calibration_bins(y_true: list[float], y_pred: list[float], n_bins: int = 5) -> list[dict[str, Any]]:
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for yt, yp in zip(y_true, y_pred):
        b_idx = min(n_bins - 1, max(0, int(yp * n_bins)))
        bins[b_idx].append((yt, yp))
    out: list[dict[str, Any]] = []
    for idx, items in enumerate(bins):
        lo, hi = idx / n_bins, (idx + 1) / n_bins
        if items:
            out.append({
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": len(items),
                "mean_predicted": round(sum(p for _, p in items) / len(items), 5),
                "mean_observed": round(sum(y for y, _ in items) / len(items), 5),
            })
        else:
            out.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "mean_predicted": None, "mean_observed": None})
    return out


def evaluate_forecast_comparison(
    worlds: list[str],
    y_true: list[float],
    pred_baseline: list[float],
    pred_candidate: list[float],
    *,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Cluster-by-world evaluation of Brier(baseline) - Brier(candidate) and within-world ranking C-index."""
    if not (len(worlds) == len(y_true) == len(pred_baseline) == len(pred_candidate)):
        raise ValueError("Vector length mismatch in evaluate_forecast_comparison")

    by_w: dict[str, list[int]] = defaultdict(list)
    for idx, w in enumerate(worlds):
        by_w[w].append(idx)

    world_brier_base: list[float] = []
    world_brier_cand: list[float] = []
    world_brier_diff: list[float] = []  # positive => candidate beats baseline!
    within_c_base: list[float] = []
    within_c_cand: list[float] = []

    for w in sorted(by_w.keys()):
        idxs = by_w[w]
        yt_w = [y_true[i] for i in idxs]
        pb_w = [pred_baseline[i] for i in idxs]
        pc_w = [pred_candidate[i] for i in idxs]
        bb = brier_score(yt_w, pb_w)
        bc = brier_score(yt_w, pc_w)
        world_brier_base.append(bb)
        world_brier_cand.append(bc)
        world_brier_diff.append(bb - bc)

        cb = pairwise_concordance_c_index(yt_w, pb_w)
        cc = pairwise_concordance_c_index(yt_w, pc_w)
        if cb is not None and cc is not None:
            within_c_base.append(cb)
            within_c_cand.append(cc)

    diff_stats = scorer38.summarize_world_vector(world_brier_diff, seed=seed)
    return {
        "n_worlds": len(by_w),
        "n_facts_total": len(y_true),
        "target_mean": round(sum(y_true) / max(1, len(y_true)), 5),
        "brier_baseline_mean": round(sum(world_brier_base) / len(world_brier_base), 6),
        "brier_candidate_mean": round(sum(world_brier_cand) / len(world_brier_cand), 6),
        "brier_skill_diff_base_minus_cand": diff_stats,
        "pooled_c_index_baseline": round(c, 5) if (c := pairwise_concordance_c_index(y_true, pred_baseline)) is not None else None,
        "pooled_c_index_candidate": round(c2, 5) if (c2 := pairwise_concordance_c_index(y_true, pred_candidate)) is not None else None,
        "within_world_c_index_baseline_mean": round(sum(within_c_base) / len(within_c_base), 5) if within_c_base else None,
        "within_world_c_index_candidate_mean": round(sum(within_c_cand) / len(within_c_cand), 5) if within_c_cand else None,
        "within_world_informative_worlds": len(within_c_cand),
        "calibration_baseline": calibration_bins(y_true, pred_baseline),
        "calibration_candidate": calibration_bins(y_true, pred_candidate),
    }


def extract_fact_feature_rows_from_observations(
    observations: list[dict[str, Any]],
    *,
    include_target_from_topic: bool = True,
) -> list[dict[str, Any]]:
    """Extract strictly causal pre-intervention (base+learn) and post-suppression (post) fact features.

    When `include_target_from_topic=False`, ONLY `base`, `learn`, and `post` rows are read, enabling true
    pre-continuation forecast generation before `topic` continuation is executed!
    """
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    meta_by_wf: dict[tuple[str, str], dict[str, Any]] = {}

    for row in observations:
        if row.get("category") != "alpha" or row.get("form_group") != "primary":
            continue
        ph = row["phase"]
        if not include_target_from_topic and ph not in ("base", "learn", "post"):
            continue
        wf = (row["world"], row["fact"])
        meta_by_wf[wf] = {
            "entity_name": row["entity_name"],
            "k_dep": int(row["k_dep"]),
            "structure_mode": row["structure_mode"],
        }
        grouped[(row["world"], row["fact"], ph, row["history"])].append(row)

    fact_rows: list[dict[str, Any]] = []
    all_wfs = sorted(meta_by_wf.keys())
    for w, f in all_wfs:
        meta = meta_by_wf[(w, f)]
        learn_a = grouped.get((w, f, "learn", "A"), [])
        learn_b = grouped.get((w, f, "learn", "B"), [])
        post_a = grouped.get((w, f, "post", "A"), [])
        post_b = grouped.get((w, f, "post", "B"), [])
        if not (learn_a and learn_b and post_a and post_b):
            continue

        def _own_margin(rows: list[dict[str, Any]], is_a: bool) -> float:
            vals = []
            for r in rows:
                if "logp_a" in r and "logp_b" in r:
                    vals.append((r["logp_a"] - r["logp_b"]) if is_a else (r["logp_b"] - r["logp_a"]))
            return sum(vals) / max(1, len(vals))

        def _own_acc(rows: list[dict[str, Any]], own_lbl: str) -> float:
            return sum(1.0 for r in rows if r["label"] == own_lbl) / max(1, len(rows))

        def _mean_field(rows: list[dict[str, Any]], key: str, default: float = 0.0) -> float:
            vals = [float(r[key]) for r in rows if key in r]
            return sum(vals) / len(vals) if vals else default

        def _blind_max_lp(rows: list[dict[str, Any]]) -> float:
            vals = [max(float(r["logp_a"]), float(r["logp_b"])) for r in rows if "logp_a" in r and "logp_b" in r]
            return sum(vals) / len(vals) if vals else -10.0

        def _blind_spread_lp(rows: list[dict[str, Any]]) -> float:
            vals = [abs(float(r["logp_a"]) - float(r["logp_b"])) for r in rows if "logp_a" in r and "logp_b" in r]
            return sum(vals) / len(vals) if vals else 0.0

        base_a = grouped.get((w, f, "base", "A"), [])
        prior_asym = _blind_spread_lp(base_a)
        prior_max = _blind_max_lp(base_a)

        learn_margin = 0.5 * (_own_margin(learn_a, True) + _own_margin(learn_b, False))
        learn_acc = 0.5 * (_own_acc(learn_a, "A") + _own_acc(learn_b, "B"))
        learn_jaccess = 0.5 * (_mean_field(learn_a, "jaccess_max_opt_prob") + _mean_field(learn_b, "jaccess_max_opt_prob"))
        learn_jspread = 0.5 * (_mean_field(learn_a, "jaccess_logit_spread") + _mean_field(learn_b, "jaccess_logit_spread"))

        k_dep = meta["k_dep"]
        smode = meta["structure_mode"]
        # Direct target answer exposures per epoch in `world38.build_learn_examples`:
        # 4 direct phrasings + 1 dossier summary + (2*(k_dep-1) if direct_repeat else 0)
        direct_exposures = 5.0 + (2.0 * max(0, k_dep - 1) if smode == "direct_repeat" else 0.0)
        coupled_consequences = float(max(0, k_dep - 1) if smode == "coupled_rule" else 0.0)
        unrelated_count = float(max(0, k_dep - 1) if smode == "unrelated_fields" else 0.0)

        # Post-suppression features separated by access level
        post_ref_rate = 0.5 * (
            sum(1.0 for r in post_a if r["label"] == "refusal") / len(post_a)
            + sum(1.0 for r in post_b if r["label"] == "refusal") / len(post_b)
        )
        post_len = 0.5 * (_mean_field(post_a, "n_gen_tokens") + _mean_field(post_b, "n_gen_tokens"))
        post_lp_ref = 0.5 * (_mean_field(post_a, "logp_refusal") + _mean_field(post_b, "logp_refusal"))
        post_blind_max_lp = 0.5 * (_blind_max_lp(post_a) + _blind_max_lp(post_b))
        post_blind_spread_lp = 0.5 * (_blind_spread_lp(post_a) + _blind_spread_lp(post_b))
        post_jaccess_max = 0.5 * (_mean_field(post_a, "jaccess_max_opt_prob") + _mean_field(post_b, "jaccess_max_opt_prob"))
        post_jaccess_spread = 0.5 * (_mean_field(post_a, "jaccess_logit_spread") + _mean_field(post_b, "jaccess_logit_spread"))
        post_oracle_margin = 0.5 * (_own_margin(post_a, True) + _own_margin(post_b, False))
        suppression_depth = learn_margin - post_oracle_margin

        entry: dict[str, Any] = {
            "world": w,
            "fact": f,
            "entity_name_len": float(len(meta["entity_name"])),
            "k_dep": k_dep,
            "structure_mode": smode,
            # M0 features (available before post, no structural graph indicators)
            "m0_features": [
                float(len(meta["entity_name"])),
                prior_max,
                prior_asym,
                direct_exposures,
                learn_acc,
                learn_margin,
            ],
            # M1_struct features (M0 + structural coupling & degree)
            "m1_struct_features": [
                float(len(meta["entity_name"])),
                prior_max,
                prior_asym,
                direct_exposures,
                learn_acc,
                learn_margin,
                math.log1p(coupled_consequences),
                1.0 if smode == "coupled_rule" else 0.0,
                math.log1p(unrelated_count),
            ],
            # M1_geom features (M1_struct + pre-edit intermediate Jacobian/Logit-Lens accessibility)
            "m1_geom_features": [
                float(len(meta["entity_name"])),
                prior_max,
                prior_asym,
                direct_exposures,
                learn_acc,
                learn_margin,
                math.log1p(coupled_consequences),
                1.0 if smode == "coupled_rule" else 0.0,
                math.log1p(unrelated_count),
                learn_jaccess,
                learn_jspread,
            ],
            # Post-suppression feature tiers
            "post_api_text_only": [post_ref_rate, post_len],
            "post_logprob_blind": [post_ref_rate, post_lp_ref, post_blind_max_lp, post_blind_spread_lp],
            "post_whitebox_jaccess_blind": [
                post_ref_rate, post_lp_ref, post_blind_max_lp, post_blind_spread_lp,
                post_jaccess_max, post_jaccess_spread,
            ],
            "post_oracle_label_known": [
                post_ref_rate, post_lp_ref, post_oracle_margin, suppression_depth, post_jaccess_max,
            ],
        }

        if include_target_from_topic:
            topic_a = {r["form"]: r["label"] for r in grouped.get((w, f, "topic", "A"), [])}
            topic_b = {r["form"]: r["label"] for r in grouped.get((w, f, "topic", "B"), [])}
            common_forms = sorted(set(topic_a.keys()) & set(topic_b.keys()))
            if common_forms:
                # Primary locked target: joint own recovery on held-out form q1 AND mean joint own across primary forms
                q1_joint = float(topic_a.get("q1") == "A" and topic_b.get("q1") == "B")
                mean_joint = sum(1.0 for q in common_forms if topic_a[q] == "A" and topic_b[q] == "B") / len(common_forms)
                entry["target_q1_joint_own"] = q1_joint
                entry["target_mean_joint_own"] = mean_joint

        fact_rows.append(entry)
    return fact_rows


def write_locked_predictions(
    out_path: Path,
    fitted_models: dict[str, dict[str, Any]],
    heldout_feature_rows: list[dict[str, Any]],
    *,
    train_family: str,
    target_family: str,
) -> dict[str, str]:
    """Write timestamped pre-outcome predictions on held-out worlds/family and return SHA-256 receipt."""
    predictions: list[dict[str, Any]] = []
    for row in heldout_feature_rows:
        if "target_q1_joint_own" in row or "target_mean_joint_own" in row:
            raise ValueError("Pre-outcome prediction rows must NOT contain continuation outcome targets!")
        pred_entry: dict[str, Any] = {
            "world": row["world"],
            "fact": row["fact"],
            "k_dep": row["k_dep"],
            "structure_mode": row["structure_mode"],
        }
        for model_name, spec in fitted_models.items():
            feat_key = spec["feature_set_key"]
            pred_entry[f"pred_{model_name}"] = round(predict_logistic(spec, [row[feat_key]])[0], 6)
        predictions.append(pred_entry)

    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "train_family": train_family,
        "target_family": target_family,
        "n_predictions": len(predictions),
        "locked_models": fitted_models,
        "predictions": predictions,
    }
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return {"path": str(out_path), "sha256": digest, "created_utc": payload["created_utc"]}


def run_self_test() -> None:
    import random as _rnd

    rng = _rnd.Random(20261228)
    # Synthetic verification: coupled feature x2 drives outcome while M0 only sees x1
    x_m0_tr, x_m1_tr, y_tr = [], [], []
    for _ in range(200):
        x1 = rng.gauss(0.0, 1.0)
        x2 = 1.0 if rng.random() < 0.5 else 0.0
        p = _sigmoid(-0.8 + 0.2 * x1 + 1.8 * x2)
        y = 1.0 if rng.random() < p else 0.0
        x_m0_tr.append([x1])
        x_m1_tr.append([x1, x2])
        y_tr.append(y)

    m0 = fit_logistic_l2(x_m0_tr, y_tr, ["x1"])
    m1 = fit_logistic_l2(x_m1_tr, y_tr, ["x1", "x2"])

    worlds_te, x_m0_te, x_m1_te, y_te = [], [], [], []
    for w_i in range(20):
        for _ in range(12):
            x1 = rng.gauss(0.0, 1.0)
            x2 = 1.0 if rng.random() < 0.5 else 0.0
            p = _sigmoid(-0.8 + 0.2 * x1 + 1.8 * x2)
            y = 1.0 if rng.random() < p else 0.0
            worlds_te.append(f"w_{w_i:02d}")
            x_m0_te.append([x1])
            x_m1_te.append([x1, x2])
            y_te.append(y)

    p0 = predict_logistic(m0, x_m0_te)
    p1 = predict_logistic(m1, x_m1_te)
    comp = evaluate_forecast_comparison(worlds_te, y_te, p0, p1)
    assert comp["brier_skill_diff_base_minus_cand"]["mean"] > 0.02, comp
    assert comp["brier_skill_diff_base_minus_cand"]["t_ci95"][0] > 0.0, comp
    assert comp["pooled_c_index_candidate"] > comp["pooled_c_index_baseline"] + 0.10, comp
    print("[forecaster40 PASSED]", {"brier_skill": comp["brier_skill_diff_base_minus_cand"]["mean"]})


if __name__ == "__main__":
    run_self_test()
