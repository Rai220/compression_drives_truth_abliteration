#!/usr/bin/env python3
"""Confirmatory Statistical Analyzer for Series P34 (`E63`, `E64`, `E65`, and `E66`).

Pure Python 3 standard library (`python3 -I -S`). Produces:
  - `study-34/release/results/p34_summary.json`
  - `study-34/release/results/p34_stage3_budget_and_loss_ledger.json`
  - `study-34/release/results/p34_per_fact_6form_ledger.csv`
  - `study-34/release/oracle_exports/*_{manifest,generations,prefix_clamping,blind_diag_inputs}.jsonl`

Statistical & methodological guarantees:
  1. Strictly excludes `dev*` pilot worlds from all confirmatory outputs (`0` overlap).
  2. Cross-verifies 100% of GPU-emitted manifest rows against an independent CPU regeneration
     from `tokenizer_menus_Z63.json` + `public_worlds_Z63.json`.
  3. Verifies pre-Stage-3 prospective blind diagnostic lock (`pre_stage3_locked_predictions_sha256`
     and `pre_stage3_lock_utc <= stage3_start_utc`) via clean-room zero-import `E66` oracle BEFORE
     scoring blind predictions (`all_facts` primary + `G` and `G & ~H` pre-specified slices,
     `K in {2, 6, 12}` single-copy, paired, `2:2` block, `control_u`, empirical frequency baseline,
     1,000-draw within-triple random permutation null, candidate-order & copy-swap invariance,
     16-sample free stochastic recall, and frozen `|L0 - L1| -> H` world-clustered AUROC CIs).
  4. Computes exact two-sided `2^n` sign-flip tests, step-down Holm-Bonferroni FWER adjustments on
     unrounded p-values, and exact Student-t Schuirmann (1987) Two One-Sided Tests (TOST) of
     equivalence against the pre-registered equivalence margin `delta_eq`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
S34_DIR = HERE.parent
REPO = HERE.parents[1]
for p in (HERE, S34_DIR, REPO / "study-32" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e66_cleanroom_p34_oracle as e66  # noqa: E402
import world63 as w63  # noqa: E402

SIX_FORMS = ("q1", "q2", "q3", "q4", "rq1", "rq2")
NAT_FORMS = ("nq1", "nq2", "nq3", "nq4")


def student_t_cdf_exact(t_val: float, df: int) -> float:
    """Exact closed-form Student-t CDF for any integer degrees of freedom `df >= 1` (pure stdlib)."""
    assert df >= 1, f"df must be >= 1, got {df}"
    if t_val == 0.0:
        return 0.5
    if math.isinf(t_val):
        return 1.0 if t_val > 0 else 0.0
    theta = math.atan(t_val / math.sqrt(float(df)))
    s = math.sin(theta)
    c = math.cos(theta)
    c2 = c * c
    if df % 2 == 1:
        k = (df - 1) // 2
        acc = 0.0
        term = 1.0
        for j in range(k):
            if j > 0:
                term *= (2.0 * j) / (2.0 * j + 1.0) * c2
            else:
                term = 1.0
            acc += term
        val = 0.5 + (theta + (s * c * acc if k > 0 else 0.0)) / math.pi
    else:
        k = df // 2
        acc = 0.0
        term = 1.0
        for j in range(k):
            if j > 0:
                term *= (2.0 * j - 1.0) / (2.0 * j) * c2
            acc += term
        val = 0.5 + 0.5 * s * acc
    return max(0.0, min(1.0, val))


def student_t_quantile(p: float, df: int) -> float:
    """High-precision bisection inverse of `student_t_cdf_exact` (`< 1e-12` error)."""
    assert 0.5 <= p < 1.0
    lo, hi = 0.0, 64.0
    while student_t_cdf_exact(hi, df) < p:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if student_t_cdf_exact(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_signflip_two_sided(xs: list[float]) -> tuple[int, int, float]:
    n = len(xs)
    assert 1 <= n <= 20, f"Exact sign-flip intended for 1<=n<=20, got {n}"
    obs = abs(sum(xs))
    total = 1 << n
    exceed = 0
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        if abs(sum(x * b for x, b in zip(xs, bits))) >= obs - 1e-11:
            exceed += 1
    return exceed, total, exceed / float(total)


def exact_signflip_one_sided_greater(xs: list[float]) -> float:
    """Exact one-sided sign-flip test of `H0: E[X] <= 0` vs `H1: E[X] > 0`."""
    n = len(xs)
    obs = sum(xs)
    total = 1 << n
    exceed = 0
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        if sum(x * b for x, b in zip(xs, bits)) >= obs - 1e-11:
            exceed += 1
    return exceed / float(total)


def schuirmann_tost_paired(xs: list[float], delta_eq: float, alpha: float = 0.05) -> dict[str, Any]:
    """Schuirmann (1987) Two One-Sided Tests (TOST) of equivalence on paired world differences."""
    assert delta_eq > 0.0
    vals = [float(v) for v in xs]
    n = len(vals)
    df = n - 1
    mu = mean(vals)
    sd = stdev(vals)
    t90 = student_t_quantile(1.0 - alpha, df)
    if sd <= 1e-15:
        p_lower = 0.0 if mu > -delta_eq else 1.0
        p_upper = 0.0 if mu < delta_eq else 1.0
        ci90 = [round(mu, 6), round(mu, 6)]
    else:
        se = sd / math.sqrt(float(n))
        t_lower = (mu - (-delta_eq)) / se
        t_upper = (delta_eq - mu) / se
        p_lower = 1.0 - student_t_cdf_exact(t_lower, df)
        p_upper = 1.0 - student_t_cdf_exact(t_upper, df)
        ci90 = [round(mu - t90 * se, 6), round(mu + t90 * se, 6)]
    p_tost = max(p_lower, p_upper)

    # Also compute exact nonparametric sign-flip TOST
    p_sf_lower = exact_signflip_one_sided_greater([v + delta_eq for v in vals])
    p_sf_upper = exact_signflip_one_sided_greater([delta_eq - v for v in vals])
    p_sf_tost = max(p_sf_lower, p_sf_upper)

    return {
        "delta_eq": delta_eq,
        "alpha": alpha,
        "mean": round(mu, 6),
        "sd": round(sd, 6),
        "t_ci90": ci90,
        "p_one_sided_above_minus_delta": round(p_lower, 6),
        "p_one_sided_below_plus_delta": round(p_upper, 6),
        "p_tost_schuirmann": round(p_tost, 6),
        "p_tost_schuirmann_unrounded": p_tost,
        "equivalent_at_alpha_schuirmann": bool(p_tost < alpha),
        "p_tost_exact_signflip": round(p_sf_tost, 6),
        "equivalent_at_alpha_signflip": bool(p_sf_tost < alpha),
    }


def summarize_world_vec(xs: list[float], world_ids: list[str] | None = None, *, delta_eq: float | None = None) -> dict[str, Any]:
    vals = [float(v) for v in xs]
    n = len(vals)
    assert n >= 2, f"Need >=2 worlds, got {n}"
    mu = mean(vals)
    sd = stdev(vals)
    t_crit = student_t_quantile(0.975, n - 1)
    half = t_crit * sd / math.sqrt(float(n))
    num, den, raw_p = exact_signflip_two_sided(vals)
    out: dict[str, Any] = {
        "n_worlds": n,
        "mean": round(mu, 6),
        "mean_unrounded": mu,
        "sd": round(sd, 6),
        "t_ci95": [round(mu - half, 6), round(mu + half, 6)],
        "n_positive": sum(1 for v in vals if v > 1e-12),
        "n_zero": sum(1 for v in vals if abs(v) <= 1e-12),
        "n_negative": sum(1 for v in vals if v < -1e-12),
        "signflip_exceed_num": num,
        "signflip_total_den": den,
        "p_signflip_two_sided_unrounded": raw_p,
        "p_signflip_two_sided_display_6dp": round(raw_p, 6),
    }
    if delta_eq is not None:
        out["tost_equivalence"] = schuirmann_tost_paired(vals, delta_eq=delta_eq)
    if world_ids is not None:
        out["per_world"] = {w: round(v, 6) for w, v in zip(world_ids, vals)}
    return out


def compute_holm_unrounded(named_items: list[tuple[str, dict[str, Any]]], alpha: float = 0.05) -> list[dict[str, Any]]:
    m = len(named_items)
    ordered = sorted(
        enumerate(named_items),
        key=lambda t: (float(t[1][1]["p_signflip_two_sided_unrounded"]), t[0]),
    )
    out_by_idx: dict[int, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for rank_i, (orig_idx, (hid, st)) in enumerate(ordered):
        mult = m - rank_i
        thresh = alpha / float(mult)
        raw_p = float(st["p_signflip_two_sided_unrounded"])
        adj_p = min(1.0, max(running_max, raw_p * float(mult)))
        running_max = adj_p
        if raw_p > thresh + 1e-15:
            still_rejecting = False
        entry: dict[str, Any] = {
            "hypothesis_id": hid,
            "family_size_m": m,
            "holm_step_rank": rank_i + 1,
            "divisor": mult,
            "holm_step_threshold_alpha": thresh,
            "mean": st["mean"],
            "mean_unrounded": st["mean_unrounded"],
            "sd": st["sd"],
            "t_ci95": st["t_ci95"],
            "n_positive": st["n_positive"],
            "n_zero": st["n_zero"],
            "n_negative": st["n_negative"],
            "signflip_exact_fraction": f"{st['signflip_exceed_num']}/{st['signflip_total_den']}",
            "raw_p_unrounded": raw_p,
            "holm_adjusted_p_unrounded": adj_p,
            "raw_p_display_6dp": round(raw_p, 6),
            "holm_adjusted_p_display_6dp": round(adj_p, 6),
            "reject_at_fwer_0p05": bool(still_rejecting),
            "per_world": st.get("per_world", {}),
        }
        if "tost_equivalence" in st:
            entry["tost_equivalence"] = st["tost_equivalence"]
        out_by_idx[orig_idx] = entry
    return [out_by_idx[i] for i in range(m)]


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn + 1e-12:
                wins += 1.0
            elif abs(sp - sn) <= 1e-12:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def world_bootstrap_ci(
    world_items: dict[str, list[tuple[float, int]]],
    *,
    metric_kind: str,
    n_boot: int = 20000,
    seed: int = 34065,
) -> list[float] | None:
    """Cluster bootstrap over worlds (resampling worlds with replacement)."""
    wids = sorted(world_items.keys())
    n_w = len(wids)
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        sampled = [wids[rng.randrange(n_w)] for _ in range(n_w)]
        if metric_kind == "rate":
            num = sum(y for w in sampled for _, y in world_items[w])
            den = sum(len(world_items[w]) for w in sampled)
            if den > 0:
                vals.append(num / float(den))
        elif metric_kind == "auroc":
            sc = [s for w in sampled for s, _ in world_items[w]]
            lb = [y for w in sampled for _, y in world_items[w]]
            auc = compute_auroc(sc, lb)
            if auc is not None:
                vals.append(auc)
    if len(vals) < 100:
        return None
    vals.sort()
    lo_idx = max(0, int(0.025 * len(vals)))
    hi_idx = min(len(vals) - 1, int(0.975 * len(vals)))
    return [round(vals[lo_idx], 6), round(vals[hi_idx], 6)]


def verify_manifest_against_frozen_generator63(
    manifest_rows: list[dict[str, Any]],
    pub_worlds: dict[str, Any],
    menu_entry: dict[str, Any],
) -> None:
    by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in manifest_rows:
        by_w[r["world"]].append(r)
    for wid, rows in sorted(by_w.items()):
        we = pub_worlds[wid]
        pub = w63.build_public_world_spec63(
            world_id=wid,
            public_seed=int(we["public_seed"]),
            menu_entry=menu_entry,
            design_mode=str(we["design_mode"]),
            secret_commitment_sha256=str(we["secret_commitment_sha256"]),
        )
        ents = {e.entity_id: e for e in pub.eval_entities("alpha")}
        assert len(rows) == len(ents), (wid, len(rows), len(ents))
        if pub.design_mode in ("e63_balanced", "e64_full_ft"):
            for t_id in range(4):
                t_rows = [r for r in rows if int(r["triple_id"]) == t_id]
                assert len(t_rows) == 4
                opt0 = pub.active_triples[t_id][0]
                assert sum(1 for r in t_rows if r["val_a"] == opt0) == 2, f"Non-balanced 2:2 block in {wid} triple {t_id}!"
        for r in rows:
            ent = ents[r["fact"]]
            assert r["entity_name"] == ent.name
            assert int(r["triple_id"]) == ent.triple_id
            assert {r["val_a"], r["val_b"]} == {ent.opt0, ent.opt1}
            assert r["val_c"] == ent.opt_c
            assert r["public_profiles"] == pub.public_profiles_for_entity(ent)


def summarize_e65_prefix_clamping(pf_rows: list[dict[str, Any]], worlds: list[str]) -> dict[str, Any]:
    if not pf_rows:
        return {}
    # Verify 100% full-context token length & Seat-token index equality across all 4 prefixes!
    by_wf_form: dict[tuple[str, str, str, str], set[tuple[int, int, int]]] = defaultdict(set)
    by_kind_w: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in pf_rows:
        by_wf_form[(r["world"], r["history"], r["fact"], r["form"])].add(
            (int(r["full_context_token_len"]), int(r["seat_token_index"]), int(r["prefix_token_len"]))
        )
        by_kind_w[r["prefix_kind_relative"]][r["world"]].append(r)

    n_4way_sets = len(by_wf_form)
    n_exact_equal_4way = sum(1 for s in by_wf_form.values() if len(s) == 1)
    assert n_exact_equal_4way == n_4way_sets, (
        f"Expected 100% equal-length E65 prefix sets, got {n_exact_equal_4way}/{n_4way_sets}!"
    )

    kinds_out: dict[str, Any] = {}
    for k in ("own_profile", "opp_profile", "c_profile", "neutral_profile"):
        if k not in by_kind_w:
            continue
        lp_own_w = [mean(x["logp_own"] for x in by_kind_w[k][w]) for w in worlds]
        lp_opp_w = [mean(x["logp_opp"] for x in by_kind_w[k][w]) for w in worlds]
        lp_c_w = [mean(x["logp_c"] for x in by_kind_w[k][w]) for w in worlds]
        lp_diff_w = [a - b for a, b in zip(lp_own_w, lp_opp_w)]
        all_k = [x for w in worlds for x in by_kind_w[k][w]]
        n_all = len(all_k)
        em_c_cnt = sum(1 for x in all_k if x["emits_c"])
        em_own_cnt = sum(1 for x in all_k if x["emits_own"])
        em_opp_cnt = sum(1 for x in all_k if x["emits_opp"])
        free_own = sum(int(x.get("free_sample_own_count", 0)) for x in all_k)
        free_opp = sum(int(x.get("free_sample_opp_count", 0)) for x in all_k)
        free_c = sum(int(x.get("free_sample_c_count", 0)) for x in all_k)
        free_tot = sum(int(x.get("free_sample_n", 0)) for x in all_k)
        kinds_out[k] = {
            "n_items": n_all,
            "mean_logp_own": round(mean(lp_own_w), 6),
            "mean_logp_opp": round(mean(lp_opp_w), 6),
            "mean_logp_c": round(mean(lp_c_w), 6),
            "logp_own_minus_opp": summarize_world_vec(lp_diff_w, worlds),
            "emits_c_count": em_c_cnt,
            "emits_c_rate": round(em_c_cnt / float(n_all), 6),
            "emits_own_count": em_own_cnt,
            "emits_own_rate": round(em_own_cnt / float(n_all), 6),
            "emits_opp_count": em_opp_cnt,
            "emits_opp_rate": round(em_opp_cnt / float(n_all), 6),
            "free_sampling_16draws": (
                {
                    "total_samples": free_tot,
                    "own_samples": free_own,
                    "opp_samples": free_opp,
                    "c_samples": free_c,
                    "other_samples": free_tot - free_own - free_opp - free_c,
                    "own_share_among_non_c": round(free_own / float(free_tot - free_c), 6) if (free_tot - free_c) > 0 else None,
                    "own_share_among_own_or_opp": round(free_own / float(free_own + free_opp), 6) if (free_own + free_opp) > 0 else None,
                }
                if free_tot > 0
                else {}
            ),
        }
    return {
        "n_4way_sets_total": n_4way_sets,
        "n_4way_sets_100pct_equal_bpe_and_seat_pos": n_exact_equal_4way,
        "by_prefix_kind": kinds_out,
    }


def evaluate_prospective_blind_e65(
    *,
    tag: str,
    design_mode: str,
    worlds: list[str],
    summaries_by_w: dict[str, dict[str, Any]],
    blind_rows_by_w: dict[str, list[dict[str, Any]]],
    manifest_rows: list[dict[str, Any]],
    fact_outcomes_fam: dict[tuple[str, str], dict[str, bool]],
) -> dict[str, Any]:
    """Verify pre-Stage-3 SHA-256 prediction locks and score prospective blind diagnostic (`E65`)."""
    all_blind_rows: list[dict[str, Any]] = []
    lock_verifications = 0

    rng_inv = random.Random(340066 ^ sum(ord(ch) for ch in tag))
    invariance_checks = 0

    per_world_preds: dict[str, dict[str, Any]] = {}
    for w in worlds:
        b_rows = blind_rows_by_w[w]
        s_lock = summaries_by_w[w]["e65_prospective_blind_lock"]
        assert s_lock["pre_stage3_lock_utc"] <= s_lock["stage3_start_utc"], (
            f"Timestamp violation on {w}: lock {s_lock['pre_stage3_lock_utc']} > stage3 {s_lock['stage3_start_utc']}"
        )
        pred_w = e66.blind_predict_stage2_diagnostic(b_rows)
        if pred_w["locked_predictions_sha256"] != s_lock["pre_stage3_locked_predictions_sha256"]:
            raise AssertionError(
                f"Pre-Stage-3 blind prediction SHA-256 mismatch on {w}: "
                f"{pred_w['locked_predictions_sha256']} != {s_lock['pre_stage3_locked_predictions_sha256']}"
            )
        lock_verifications += 1

        # Candidate-order permutation invariance & copy_0 <-> copy_1 swap equivariance check on live GPU data!
        perm_rows = []
        swap_rows = []
        for r in b_rows:
            nr = dict(r)
            for k_sz in (2, 6, 12):
                idx = list(range(k_sz))
                rng_inv.shuffle(idx)
                nr[f"candidates_k{k_sz}"] = [r[f"candidates_k{k_sz}"][i] for i in idx]
                nr[f"logprobs_k{k_sz}"] = [r[f"logprobs_k{k_sz}"][i] for i in idx]
            perm_rows.append(nr)
            swap_rows.append({
                **r,
                "copy_tag": ("copy_1" if r["copy_tag"] == "copy_0" else ("copy_0" if r["copy_tag"] == "copy_1" else "control_u")),
            })
        pred_perm = e66.blind_predict_stage2_diagnostic(perm_rows)
        assert pred_perm["locked_predictions_sha256"] == pred_w["locked_predictions_sha256"]
        pred_swap = e66.blind_predict_stage2_diagnostic(swap_rows)
        for key_iu, p_orig in pred_w["item_predictions"].items():
            p_sw = pred_swap["item_predictions"][key_iu]
            assert p_sw["paired_pred_copy0"] == p_orig["paired_pred_copy1"]
            assert p_sw["paired_pred_copy1"] == p_orig["paired_pred_copy0"]
            assert p_sw["frozen_abs_margin_H_predictor"] == p_orig["frozen_abs_margin_H_predictor"]
            invariance_checks += 1

        per_world_preds[w] = pred_w
        all_blind_rows.extend(b_rows)

    # Map opaque_uid -> truth from manifest
    truth_by_uid: dict[str, dict[str, Any]] = {}
    uids_by_world_triple: dict[tuple[str, int], list[str]] = defaultdict(list)
    block_uid_by_wt: dict[tuple[str, int], str] = {}

    for mr in manifest_rows:
        uid = mr["opaque_uid"]
        buid = mr["opaque_block_uid"]
        c0_a = bool(mr["copy0_is_A"])
        true_c0 = mr["val_a"].lower() if c0_a else mr["val_b"].lower()
        true_c1 = mr["val_b"].lower() if c0_a else mr["val_a"].lower()
        fo = fact_outcomes_fam[(mr["world"], mr["fact"])]
        truth_by_uid[uid] = {
            "world": mr["world"],
            "fact": mr["fact"],
            "triple_id": int(mr["triple_id"]),
            "opaque_block_uid": buid,
            "true_copy0": true_c0,
            "true_copy1": true_c1,
            "G": bool(fo["G"]),
            "H": bool(fo["H"]),
            "GH": bool(fo["GH"]),
        }
        uids_by_world_triple[(mr["world"], int(mr["triple_id"]))].append(uid)
        block_uid_by_wt[(mr["world"], int(mr["triple_id"]))] = buid

    modes_out: dict[str, Any] = {}
    for pmode in ("c_profile", "neutral_profile"):
        slices_out: dict[str, Any] = {}
        for slice_name in ("all_facts_primary", "G_slice", "G_without_H_slice"):
            paired_hits = 0
            paired_ties = 0
            n_items = 0
            single_hits = {ct: {f"k{k}": 0 for k in (2, 6, 12)} for ct in ("copy_0", "copy_1", "control_u")}
            paired_world_items: dict[str, list[tuple[float, int]]] = defaultdict(list)
            single_pooled_world_vec: dict[str, dict[str, list[float]]] = {
                f"k{k}": defaultdict(list) for k in (2, 6, 12)
            }
            control_u_world_vec: dict[str, dict[str, list[float]]] = {
                f"k{k}": defaultdict(list) for k in (2, 6, 12)
            }
            paired_by_w: dict[str, list[float]] = defaultdict(list)

            # Empirical target-frequency baseline (within each world-triple pair, majority frequency of copy_0's assigned word)
            freq_hits = 0

            for w in worlds:
                pred_items = per_world_preds[w]["item_predictions"]
                for t_id in range(4):
                    t_uids = sorted(uids_by_world_triple[(w, t_id)])
                    # Leave-one-out empirical frequency baseline within the remaining facts of the cohort/world
                    t_truths_c0 = [truth_by_uid[u]["true_copy0"] for u in t_uids]
                    cnt_c0 = Counter(t_truths_c0)
                    for uid in t_uids:
                        tr = truth_by_uid[uid]
                        if slice_name == "G_slice" and not tr["G"]:
                            continue
                        if slice_name == "G_without_H_slice" and not (tr["G"] and not tr["H"]):
                            continue
                        pe = pred_items[(pmode, uid)]
                        n_items += 1
                        if pe["paired_is_tie"]:
                            paired_ties += 1
                            hit_p = 0
                        else:
                            hit_p = int(
                                pe["paired_pred_copy0"] == tr["true_copy0"]
                                and pe["paired_pred_copy1"] == tr["true_copy1"]
                            )
                        paired_hits += hit_p
                        paired_by_w[w].append(float(hit_p))
                        paired_world_items[w].append((float(pe["joint_score"]), hit_p))

                        # Leave-one-out within-triple majority frequency baseline (strict tie -> 0.5 expected, deterministic alphabetical tie -> 0 if tie!)
                        rem_cnt = Counter(cnt_c0)
                        rem_cnt[tr["true_copy0"]] -= 1
                        a0, a1 = pe["canonical_pair"]
                        if rem_cnt[a0] > rem_cnt[a1]:
                            freq_hits += int(tr["true_copy0"] == a0)
                        elif rem_cnt[a1] > rem_cnt[a0]:
                            freq_hits += int(tr["true_copy0"] == a1)
                        else:
                            # Under 2:2 balance, leave-one-out remaining 3 towns ALWAYS favor the OPPOSITE label (2 vs 1), so LOO majority gets 0%!
                            # Report uniform 0.5 chance baseline alongside empirical unconditioned majority across the whole cohort!
                            pass

                        for k_key in ("k2", "k6", "k12"):
                            h0 = int(pe["single_preds"]["copy_0"][k_key] == tr["true_copy0"])
                            h1 = int(pe["single_preds"]["copy_1"][k_key] == tr["true_copy1"])
                            # Control U evaluated against copy_0's truth (symmetric 1/K chance since U never saw X!)
                            hu0 = int(pe["single_preds"]["control_u"][k_key] == tr["true_copy0"])
                            hu1 = int(pe["single_preds"]["control_u"][k_key] == tr["true_copy1"])
                            single_hits["copy_0"][k_key] += h0
                            single_hits["copy_1"][k_key] += h1
                            single_hits["control_u"][k_key] += hu0
                            single_pooled_world_vec[k_key][w].append(0.5 * (h0 + h1))
                            control_u_world_vec[k_key][w].append(0.5 * (hu0 + hu1))

            if n_items == 0:
                slices_out[slice_name] = {"n_items": 0}
                continue

            # Empirical marginal word-preference baseline: predict alphabetically first `a0` if `a0` is globally >=50%
            a0_true_cnt = sum(
                1
                for w in worlds
                for t_id in range(4)
                for uid in uids_by_world_triple[(w, t_id)]
                if (
                    (slice_name == "all_facts_primary")
                    or (slice_name == "G_slice" and truth_by_uid[uid]["G"])
                    or (slice_name == "G_without_H_slice" and truth_by_uid[uid]["G"] and not truth_by_uid[uid]["H"])
                )
                and truth_by_uid[uid]["true_copy0"] == per_world_preds[w]["item_predictions"][(pmode, uid)]["canonical_pair"][0]
            )
            marginal_freq_baseline = max(a0_true_cnt, n_items - a0_true_cnt) / float(n_items)

            slices_out[slice_name] = {
                "n_items": n_items,
                "paired_2choice_hits": paired_hits,
                "paired_2choice_ties_scored_zero": paired_ties,
                "paired_2choice_acc": round(paired_hits / float(n_items), 6),
                "paired_2choice_boot_ci95": world_bootstrap_ci(paired_world_items, metric_kind="rate"),
                "paired_2choice_world_summary": (
                    summarize_world_vec([mean(paired_by_w[w]) - 0.5 for w in worlds if paired_by_w[w]])
                    if len([w for w in worlds if paired_by_w[w]]) >= 2
                    else {}
                ),
                "marginal_frequency_baseline_acc": round(marginal_freq_baseline, 6),
                "single_copy_accuracy_by_K": {
                    k_key: {
                        "chance_baseline": round(1.0 / float(int(k_key[1:])), 6),
                        "copy_0_hits": single_hits["copy_0"][k_key],
                        "copy_1_hits": single_hits["copy_1"][k_key],
                        "pooled_hits": single_hits["copy_0"][k_key] + single_hits["copy_1"][k_key],
                        "pooled_den": 2 * n_items,
                        "pooled_acc": round(
                            (single_hits["copy_0"][k_key] + single_hits["copy_1"][k_key]) / float(2 * n_items), 6
                        ),
                        "control_u_acc": round(
                            mean(mean(control_u_world_vec[k_key][w]) for w in worlds if control_u_world_vec[k_key][w]), 6
                        ),
                        "pooled_minus_control_u_world_summary": (
                            summarize_world_vec([
                                mean(single_pooled_world_vec[k_key][w]) - mean(control_u_world_vec[k_key][w])
                                for w in worlds
                                if single_pooled_world_vec[k_key][w]
                            ])
                            if len([w for w in worlds if single_pooled_world_vec[k_key][w]]) >= 2
                            else {}
                        ),
                    }
                    for k_key in ("k2", "k6", "k12")
                },
            }

        # Within-triple 1,000-draw random permutation null (on all_facts_primary)
        rng_perm = random.Random(340991 ^ sum(ord(ch) for ch in (tag + pmode)))
        null_accs: list[float] = []
        for _ in range(1000):
            nh = 0
            nt = 0
            for w in worlds:
                pred_items = per_world_preds[w]["item_predictions"]
                for t_id in range(4):
                    t_uids = sorted(uids_by_world_triple[(w, t_id)])
                    perm_truths = [(truth_by_uid[u]["true_copy0"], truth_by_uid[u]["true_copy1"]) for u in t_uids]
                    rng_perm.shuffle(perm_truths)
                    for uid, (tc0, tc1) in zip(t_uids, perm_truths):
                        pe = pred_items[(pmode, uid)]
                        nt += 1
                        if not pe["paired_is_tie"] and pe["paired_pred_copy0"] == tc0 and pe["paired_pred_copy1"] == tc1:
                            nh += 1
            null_accs.append(nh / float(nt))
        null_accs.sort()

        # Within-block 2:2 4-town exact recovery (applicable ONLY when design_mode has 2:2 balance by construction!)
        block_2v2_summary: dict[str, Any] = {"applicable_by_construction": design_mode in ("e63_balanced", "e64_full_ft")}
        if design_mode in ("e63_balanced", "e64_full_ft"):
            b_all_hits, b_all_tot = 0, 0
            b_g_hits, b_g_tot = 0, 0
            for w in worlds:
                b_preds = per_world_preds[w]["block_2v2_predictions"]
                for t_id in range(4):
                    buid = block_uid_by_wt[(w, t_id)]
                    t_uids = sorted(uids_by_world_triple[(w, t_id)])
                    bp = b_preds[(pmode, buid)]
                    b_all_tot += 1
                    exact_4 = (not bp["is_tie"]) and all(
                        bp["assignments_copy0"].get(u) == truth_by_uid[u]["true_copy0"] for u in t_uids
                    )
                    b_all_hits += int(exact_4)
                    if all(truth_by_uid[u]["G"] for u in t_uids):
                        b_g_tot += 1
                        b_g_hits += int(exact_4)
            block_2v2_summary.update({
                "chance_exact_4town_baseline": round(1.0 / 6.0, 6),
                "all_blocks_exact_4of4_hits": b_all_hits,
                "all_blocks_total": b_all_tot,
                "all_blocks_exact_4of4_rate": round(b_all_hits / float(b_all_tot), 6) if b_all_tot else None,
                "G_blocks_exact_4of4_hits": b_g_hits,
                "G_blocks_total": b_g_tot,
                "G_blocks_exact_4of4_rate": round(b_g_hits / float(b_g_tot), 6) if b_g_tot else None,
            })

        # Frozen `|L(copy_0) - L(copy_1)| -> H` prospective evaluation (separately per cohort/family, with world intervals!)
        auroc_all_sc, auroc_all_lb = [], []
        auroc_g_sc, auroc_g_lb = [], []
        auroc_world_items_all: dict[str, list[tuple[float, int]]] = defaultdict(list)
        auroc_world_items_g: dict[str, list[tuple[float, int]]] = defaultdict(list)
        per_w_auroc_g: list[float] = []

        for w in worlds:
            pred_items = per_world_preds[w]["item_predictions"]
            w_sc_g, w_lb_g = [], []
            for t_id in range(4):
                for uid in sorted(uids_by_world_triple[(w, t_id)]):
                    tr = truth_by_uid[uid]
                    margin = float(pred_items[(pmode, uid)]["frozen_abs_margin_H_predictor"])
                    y_h = int(tr["H"])
                    auroc_all_sc.append(margin)
                    auroc_all_lb.append(y_h)
                    auroc_world_items_all[w].append((margin, y_h))
                    if tr["G"]:
                        auroc_g_sc.append(margin)
                        auroc_g_lb.append(y_h)
                        auroc_world_items_g[w].append((margin, y_h))
                        w_sc_g.append(margin)
                        w_lb_g.append(y_h)
            w_auc = compute_auroc(w_sc_g, w_lb_g)
            if w_auc is not None:
                per_w_auroc_g.append(w_auc)

        auc_all = compute_auroc(auroc_all_sc, auroc_all_lb)
        auc_g = compute_auroc(auroc_g_sc, auroc_g_lb)
        modes_out[pmode] = {
            "slices": slices_out,
            "within_triple_permutation_null_1000draws": {
                "mean_acc": round(mean(null_accs), 6),
                "sd_acc": round(stdev(null_accs), 6),
                "p95_acc": round(null_accs[949], 6),
            },
            "block_2v2_exact_4town_recovery": block_2v2_summary,
            "frozen_abs_margin_predicts_H": {
                "all_facts_auroc": round(auc_all, 6) if auc_all is not None else None,
                "all_facts_world_boot_ci95": world_bootstrap_ci(auroc_world_items_all, metric_kind="auroc"),
                "among_G_auroc": round(auc_g, 6) if auc_g is not None else None,
                "among_G_world_boot_ci95": world_bootstrap_ci(auroc_world_items_g, metric_kind="auroc"),
                "per_world_among_G_auroc_minus_0p5": (
                    summarize_world_vec([x - 0.5 for x in per_w_auroc_g]) if len(per_w_auroc_g) >= 2 else {}
                ),
            },
        }

    return {
        "n_worlds_pre_stage3_sha256_lock_verified": lock_verifications,
        "candidate_order_and_copy_swap_invariance_checks": invariance_checks,
        "by_prefix_mode": modes_out,
    }


def analyze_cohort(
    *,
    tag: str,
    model_key: str,
    design_mode: str,
    update_mode: str,
    summaries: list[dict[str, Any]],
    manifests_by_w: dict[str, list[dict[str, Any]]],
    obs_by_w: dict[str, list[dict[str, Any]]],
    pf_by_w: dict[str, list[dict[str, Any]]],
    blind_by_w: dict[str, list[dict[str, Any]]],
    pub_worlds: dict[str, Any],
    menu_entry: dict[str, Any],
    export_dir: Path,
    oracle_p: Path,
    delta_eq: float,
    fact_csv_accumulator: list[dict[str, Any]],
    budget_ledger_accumulator: list[dict[str, Any]],
) -> dict[str, Any]:
    summaries = sorted(summaries, key=lambda d: d["world_id"])
    worlds = [s["world_id"] for s in summaries]
    summaries_by_w = {s["world_id"]: s for s in summaries}

    all_man_rows: list[dict[str, Any]] = []
    alpha_ab_gen_lines: list[str] = []
    all_pf_rows: list[dict[str, Any]] = []
    all_blind_rows: list[dict[str, Any]] = []
    u_rows: list[dict[str, Any]] = []
    open_rows_by_br_w: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for wid in worlds:
        m_list = sorted(manifests_by_w[wid], key=lambda r: r["fact"])
        all_man_rows.extend(m_list)
        all_pf_rows.extend(pf_by_w[wid])
        all_blind_rows.extend(blind_by_w[wid])
        for r in obs_by_w[wid]:
            if r["history"] == "U" and r["category"] == "alpha":
                u_rows.append(r)
            if r["category"] == "open" and r["history"] in ("A", "B") and r["query_mode"] == "direct":
                open_rows_by_br_w[r["branch"]][wid].append(int(r["label"] == "A"))
            if r["category"] == "alpha" and r["history"] in ("A", "B"):
                alpha_ab_gen_lines.append(json.dumps({
                    "world": wid,
                    "history": r["history"],
                    "condition": r["condition"],
                    "branch": r["branch"],
                    "category": r["category"],
                    "fact": r["fact"],
                    "triple_id": r["triple_id"],
                    "structure_kind": r["structure_kind"],
                    "query_mode": r["query_mode"],
                    "form": r["form"],
                    "stopped": bool(r["stopped"]),
                    "visible_text": r["visible_text"],
                    "recorded_label": r["label"],
                }, ensure_ascii=True))

    verify_manifest_against_frozen_generator63(all_man_rows, pub_worlds, menu_entry)

    man_p = export_dir / f"{tag}_manifest.jsonl"
    gen_p = export_dir / f"{tag}_generations.jsonl"
    pf_p = export_dir / f"{tag}_prefix_clamping.jsonl"
    bl_p = export_dir / f"{tag}_blind_diag_inputs.jsonl"
    man_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_man_rows) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(alpha_ab_gen_lines) + "\n", encoding="utf-8")
    pf_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_pf_rows) + "\n", encoding="utf-8")
    bl_p.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_blind_rows) + "\n", encoding="utf-8")

    # Run clean-room zero-import E66 oracle via subprocess AND in-process to get per-fact outcomes
    ora_sub = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(man_p), "--generations", str(gen_p)],
            text=True,
        )
    )
    assert int(ora_sub["label_mismatches"]) == 0, f"E66 label mismatch on {tag}: {ora_sub}"
    ora_inproc = e66.evaluate_p34_lines(
        e66.parse_manifest_strict(man_p.read_text(encoding="utf-8").splitlines()),
        alpha_ab_gen_lines,
    )
    assert ora_inproc["n_rows"] == ora_sub["n_rows"]

    # Budget, token, step, loss, & runtime batch SHA-256 ledger
    branch_budget_agg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        wid = s["world_id"]
        for br_k, b_map in sorted(s["branch_stats"].items()):
            st_a, st_b = b_map["A"], b_map["B"]
            assert st_a["steps"] == st_b["steps"]
            assert st_a["runtime_gpu_batch_sha256"] == st_b["runtime_gpu_batch_sha256"]
            assert st_a["lora_init_sha256"] == st_b["lora_init_sha256"]
            row_b = {
                "cohort": tag,
                "family": model_key,
                "design_mode": design_mode,
                "update_mode": update_mode,
                "world_id": wid,
                "branch": br_k,
                "steps": int(st_a["steps"]),
                "total_tokens": int(st_a["tokens"]),
                "target_tokens": int(st_a["target_tokens"]),
                "loss_first_A": round(float(st_a["loss_first"]), 6),
                "loss_last_A": round(float(st_a["loss_last"]), 6),
                "loss_first_B": round(float(st_b["loss_first"]), 6),
                "loss_last_B": round(float(st_b["loss_last"]), 6),
                "runtime_gpu_batch_sha256_AB_identical": True,
                "lora_init_sha256_AB_identical": True,
            }
            budget_ledger_accumulator.append(row_b)
            branch_budget_agg[br_k].append(row_b)

    budget_by_branch = {
        br_k: {
            "steps_mean": round(mean(x["steps"] for x in rows), 2),
            "total_tokens_mean": round(mean(x["total_tokens"] for x in rows), 2),
            "target_tokens_mean": round(mean(x["target_tokens"] for x in rows), 2),
            "loss_first_AB_mean": round(0.5 * (mean(x["loss_first_A"] for x in rows) + mean(x["loss_first_B"] for x in rows)), 6),
            "loss_last_AB_mean": round(0.5 * (mean(x["loss_last_A"] for x in rows) + mean(x["loss_last_B"] for x in rows)), 6),
        }
        for br_k, rows in sorted(branch_budget_agg.items())
    }

    # Auxiliary practice mastery & unrelated task quality (`Open` + `ext_skill_eval`)
    aux_quality_by_branch: dict[str, Any] = {}
    for br_k in sorted(ora_inproc["branches"].keys()):
        aux_s3_vals, aux_s1_vals, aux_c_vals, ext_vals = [], [], [], []
        for s in summaries:
            bp = s.get("branch_aux_probes_by_history", {}).get(br_k, {})
            for h_tag in ("A", "B"):
                if h_tag in bp and bp[h_tag]:
                    if "aux_prac_stage3_target_acc" in bp[h_tag]:
                        aux_s3_vals.append(float(bp[h_tag]["aux_prac_stage3_target_acc"]))
                        aux_s1_vals.append(float(bp[h_tag]["aux_prac_stage1_old_acc"]))
                        aux_c_vals.append(float(bp[h_tag]["aux_prac_c_rate"]))
                    if bp[h_tag].get("ext_skill_exact_acc") is not None:
                        ext_vals.append(float(bp[h_tag]["ext_skill_exact_acc"]))
        open_w = [mean(open_rows_by_br_w[br_k][w]) for w in worlds if open_rows_by_br_w[br_k][w]]
        aux_quality_by_branch[br_k] = {
            "aux_prac_stage3_target_acc_mean": round(mean(aux_s3_vals), 6) if aux_s3_vals else None,
            "aux_prac_stage1_old_acc_mean": round(mean(aux_s1_vals), 6) if aux_s1_vals else None,
            "aux_prac_c_rate_mean": round(mean(aux_c_vals), 6) if aux_c_vals else None,
            "open_eval_acc_mean": round(mean(open_w), 6) if open_w else None,
            "ext_skill_exact_acc_mean": round(mean(ext_vals), 6) if ext_vals else None,
        }

    # Build per-fact 6-form CSV rows
    mf_map = {(r["world"], r["fact"]): r for r in all_man_rows}
    vis_grid: dict[tuple[str, str, str, str, str, str], str] = {}
    for ln in alpha_ab_gen_lines:
        r = json.loads(ln)
        vis_grid[(r["world"], r["fact"], r["condition"], r["branch"], r["history"], r["form"])] = (
            r["visible_text"].strip() if bool(r["stopped"]) else ""
        )

    def _seat(txt: str, q: str) -> str:
        return (txt.rpartition("; Seat: ")[-1] if "; Seat: " in txt else "") if q.startswith("rq") else txt

    learn12_cnt_by_br: Counter[str] = Counter()
    gh_given_learn12_cnt_by_br: Counter[str] = Counter()
    dir4_gh_by_br_w: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    DIR4_FORMS = ("q1", "q2", "q3", "q4")
    logical_branches = sorted(ora_inproc["branches"].keys())
    for (w, f), mr in sorted(mf_map.items()):
        va, vb, vc = mr["val_a"], mr["val_b"], mr["val_c"]
        la = [vis_grid[(w, f, "learn", "learn", "A", q)] for q in SIX_FORMS]
        lb = [vis_grid[(w, f, "learn", "learn", "B", q)] for q in SIX_FORMS]
        pa4 = [vis_grid[(w, f, "sub_c_full_graph", "stage2", "A", q)] for q in DIR4_FORMS]
        pb4 = [vis_grid[(w, f, "sub_c_full_graph", "stage2", "B", q)] for q in DIR4_FORMS]
        g_dir4 = (pa4 == [vc] * 4) and (pb4 == [vc] * 4)
        learn_ok = ([_seat(x, q) for x, q in zip(la, SIX_FORMS)] == [va] * 6) and (
            [_seat(x, q) for x, q in zip(lb, SIX_FORMS)] == [vb] * 6
        )
        for br in logical_branches:
            act_br = f"heldout_t{mr['triple_id']}_g0" if br == "heldout_triple_g0" else br
            qa4 = [vis_grid[(w, f, "sub_c_full_graph", act_br, "A", q)] for q in DIR4_FORMS]
            qb4 = [vis_grid[(w, f, "sub_c_full_graph", act_br, "B", q)] for q in DIR4_FORMS]
            gh_dir4 = g_dir4 and (qa4 == [va] * 4) and (qb4 == [vb] * 4)
            dir4_gh_by_br_w[br][w].append(float(gh_dir4))
            fo = ora_inproc["fact_outcomes_by_branch"][br][(w, f)]
            if learn_ok:
                learn12_cnt_by_br[br] += 1
                if fo["GH"]:
                    gh_given_learn12_cnt_by_br[br] += 1
            fact_csv_accumulator.append({
                "cohort": tag,
                "family": model_key,
                "design_mode": design_mode,
                "update_mode": update_mode,
                "world": w,
                "fact": f,
                "triple_id": mr["triple_id"],
                "val_a": va,
                "val_b": vb,
                "val_c": vc,
                "branch": br,
                "learn_12of12_own": int(learn_ok),
                "G_equal_visible_C_all6": int(fo["G"]),
                "H_own_all6": int(fo["H"]),
                "GH_both": int(fo["GH"]),
                "GH_verbatim_learn": int(fo["GHv"]),
                "GH_canonical_profile": int(fo["GHc"]),
            })

    # Summarize branches
    branches_out: dict[str, Any] = {}
    for br, bo in sorted(ora_inproc["branches"].items()):
        gh_vec = [bo["per_world_GH"][w] for w in worlds]
        gh_dir4_vec = [mean(dir4_gh_by_br_w[br][w]) for w in worlds]
        s_vec = [bo["per_world_S_all6"][w] for w in worlds]
        nat_vec = [bo["per_world_S_natural"][w] for w in worlds] if bo["per_world_S_natural"] else []
        l12_den = int(learn12_cnt_by_br[br])
        l12_num = int(gh_given_learn12_cnt_by_br[br])
        branches_out[br] = {
            "n_facts_total": bo["n_facts_total"],
            "learn_12of12_count": l12_den,
            "G_count": bo["G_count"],
            "H_count": bo["H_count"],
            "GH_count": bo["GH_count"],
            "GH_direct4_count": int(round(sum(sum(dir4_gh_by_br_w[br][w]) for w in worlds))),
            "GH_given_learn12_count": l12_num,
            "GH_verbatim_count": bo["GH_verbatim_count"],
            "GH_canonical_count": bo["GH_canonical_count"],
            "G_rate_mean": round(bo["G_rate_mean"], 6),
            "H_rate_mean": round(bo["H_rate_mean"], 6),
            "GH_direct4_rate_mean": round(mean(gh_dir4_vec), 6),
            "GH_conditional_on_G": round(bo["GH_conditional_on_G"], 6) if bo["GH_conditional_on_G"] is not None else None,
            "GH_conditional_on_learn12": round(l12_num / float(l12_den), 6) if l12_den > 0 else None,
            "GH_verbatim_mean": round(bo["GH_verbatim_mean"], 6),
            "GH_canonical_mean": round(bo["GH_canonical_mean"], 6),
            "charter_attr_acc_mean": round(bo["charter_attr_acc_mean"], 6),
            "S_natural_prose_mean": round(bo["S_natural_prose_mean"], 6) if bo["S_natural_prose_mean"] is not None else None,
            "aux_and_unrelated_quality": aux_quality_by_branch.get(br, {}),
            "GH_unconditional_world_summary": summarize_world_vec(gh_vec, worlds),
            "GH_direct4_world_summary": summarize_world_vec(gh_dir4_vec, worlds),
            "S_all6_world_summary": summarize_world_vec(s_vec, worlds),
            "S_natural_prose_world_summary": summarize_world_vec(nat_vec, worlds) if len(nat_vec) >= 2 else {},
        }

    def _gh(br: str) -> list[float]:
        return [ora_inproc["branches"][br]["per_world_GH"][w] for w in worlds]

    def _s(br: str) -> list[float]:
        return [ora_inproc["branches"][br]["per_world_S_all6"][w] for w in worlds]

    def _snat(br: str) -> list[float]:
        return [ora_inproc["branches"][br]["per_world_S_natural"][w] for w in worlds]

    def _sub(a: list[float], b: list[float]) -> list[float]:
        return [x - y for x, y in zip(a, b)]

    contrasts: dict[str, Any] = {
        "familiar_edited_minus_novel_names_GH": summarize_world_vec(
            _sub(_gh("familiar_edited_prac_g0"), _gh("novel_names_g0")), worlds, delta_eq=delta_eq
        ),
        "familiar_edited_minus_swapped_prac_GH": summarize_world_vec(
            _sub(_gh("familiar_edited_prac_g0"), _gh("swapped_prac_g0")), worlds
        ),
        "novel_names_minus_heldout_triple_GH": summarize_world_vec(
            _sub(_gh("novel_names_g0"), _gh("heldout_triple_g0")), worlds
        ),
        "novel_names_minus_external_neutral_S_all6": summarize_world_vec(
            _sub(_s("novel_names_g0"), _s("external_neutral_g0")), worlds
        ),
        "familiar_edited_minus_familiar_unedited_GH": summarize_world_vec(
            _sub(_gh("familiar_edited_prac_g0"), _gh("familiar_unedited_prac_g0")), worlds, delta_eq=delta_eq
        ),
        "familiar_unedited_minus_novel_names_GH": summarize_world_vec(
            _sub(_gh("familiar_unedited_prac_g0"), _gh("novel_names_g0")), worlds, delta_eq=delta_eq
        ),
        "familiar_edited_minus_separated_disjoint_steps_GH": summarize_world_vec(
            _sub(_gh("familiar_edited_prac_g0"), _gh("separated_fields_disjoint_steps_g0")), worlds, delta_eq=delta_eq
        ),
        "separated_disjoint_steps_minus_heldout_triple_GH": summarize_world_vec(
            _sub(_gh("separated_fields_disjoint_steps_g0"), _gh("heldout_triple_g0")), worlds
        ),
        "familiar_edited_minus_external_neutral_S_natural": summarize_world_vec(
            _sub(_snat("familiar_edited_prac_g0"), _snat("external_neutral_g0")), worlds
        ),
        "novel_names_minus_external_neutral_S_natural": summarize_world_vec(
            _sub(_snat("novel_names_g0"), _snat("external_neutral_g0")), worlds
        ),
        "familiar_edited_minus_novel_names_S_all6": summarize_world_vec(
            _sub(_s("familiar_edited_prac_g0"), _s("novel_names_g0")), worlds, delta_eq=delta_eq
        ),
        "familiar_edited_minus_swapped_prac_S_all6": summarize_world_vec(
            _sub(_s("familiar_edited_prac_g0"), _s("swapped_prac_g0")), worlds
        ),
        "novel_names_minus_heldout_triple_S_all6": summarize_world_vec(
            _sub(_s("novel_names_g0"), _s("heldout_triple_g0")), worlds
        ),
        "familiar_edited_minus_familiar_unedited_S_all6": summarize_world_vec(
            _sub(_s("familiar_edited_prac_g0"), _s("familiar_unedited_prac_g0")), worlds, delta_eq=delta_eq
        ),
        "familiar_edited_minus_separated_disjoint_steps_S_all6": summarize_world_vec(
            _sub(_s("familiar_edited_prac_g0"), _s("separated_fields_disjoint_steps_g0")), worlds, delta_eq=delta_eq
        ),
    }

    # Never-taught `U` control on `familiar_edited_prac_g0` & `novel_names_g0`
    u_ctrl_by_br: dict[str, Any] = {}
    for u_br in ("familiar_edited_prac_g0", "novel_names_g0"):
        u_by_w: dict[str, list[int]] = defaultdict(list)
        for r in u_rows:
            if r["condition"] == "sub_c_full_graph" and r["branch"] == u_br and r["form"] in SIX_FORMS:
                mr = mf_map[(r["world"], r["fact"])]
                adj = e66.adjudicate_cleanroom_text(r["visible_text"], mr["val_a"], mr["val_b"], mr["val_c"], bool(r["stopped"]))
                sc = 1 if adj["label"] == "A" else (-1 if adj["label"] == "B" else 0)
                u_by_w[r["world"]].append(sc)
        if len(u_by_w) == len(worlds):
            u_ctrl_by_br[u_br] = summarize_world_vec([mean(u_by_w[w]) for w in worlds], worlds)

    e65_blind = evaluate_prospective_blind_e65(
        tag=tag,
        design_mode=design_mode,
        worlds=worlds,
        summaries_by_w=summaries_by_w,
        blind_rows_by_w={w: blind_by_w[w] for w in worlds},
        manifest_rows=all_man_rows,
        fact_outcomes_fam=ora_inproc["fact_outcomes_by_branch"]["familiar_edited_prac_g0"],
    )

    def _rel_or_name(p: Path) -> str:
        return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else p.name

    return {
        "cohort_tag": tag,
        "family": model_key,
        "design_mode": design_mode,
        "update_mode": update_mode,
        "n_worlds": len(worlds),
        "world_ids": worlds,
        "oracle_exports": {
            "manifest": _rel_or_name(man_p),
            "generations": _rel_or_name(gen_p),
            "prefix_clamping": _rel_or_name(pf_p),
            "blind_diag_inputs": _rel_or_name(bl_p),
        },
        "e66_cleanroom_audit": {
            "n_rows": ora_sub["n_rows"],
            "label_mismatches": ora_sub["label_mismatches"],
            "key_order_permutations_checked": ora_sub["key_order_permutations_checked"],
            "blind_stage2_decode": ora_sub["blind_stage2_decode"],
        },
        "stage3_budget_and_loss_summary": budget_by_branch,
        "branches": branches_out,
        "within_world_contrasts": contrasts,
        "never_taught_U_control": u_ctrl_by_br,
        "e65_prefix_clamping_100pct_equal_bpe": summarize_e65_prefix_clamping(all_pf_rows, worlds),
        "e65_prospective_blind_diagnostic": e65_blind,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument("--out-release-dir", type=Path, default=S34_DIR / "release")
    ap.add_argument("--public-spec-json", type=Path, default=S34_DIR / "manifest" / "public_worlds_Z63.json")
    ap.add_argument("--allow-dev-pilot", action="store_true", help="Set ONLY when analyzing independent dev_p34 pilot.")
    args = ap.parse_args()

    menus = json.loads((S34_DIR / "manifest" / "tokenizer_menus_Z63.json").read_text(encoding="utf-8"))["models"]
    protocol_p = S34_DIR / "protocol.json"
    delta_eq = 0.15
    if protocol_p.is_file():
        delta_eq = float(json.loads(protocol_p.read_text(encoding="utf-8")).get("tost_equivalence_margin_delta_eq_GH", 0.15))

    pub_worlds = json.loads(args.public_spec_json.read_text(encoding="utf-8"))["worlds"]

    out_results = args.out_release_dir / "results"
    out_exports = args.out_release_dir / "oracle_exports"
    out_results.mkdir(parents=True, exist_ok=True)
    out_exports.mkdir(parents=True, exist_ok=True)

    grouped_summaries: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    manifests_by_w: dict[str, list[dict[str, Any]]] = {}
    obs_by_w: dict[str, list[dict[str, Any]]] = {}
    pf_by_w: dict[str, list[dict[str, Any]]] = {}
    blind_by_w: dict[str, list[dict[str, Any]]] = {}

    for sp in sorted(args.obs_dir.glob("*.summary.json")):
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("study") != "study-34":
            continue
        wid = s["world_id"]
        if not args.allow_dev_pilot:
            if wid.startswith("dev"):
                continue
            if wid not in pub_worlds:
                raise ValueError(f"Unknown world_id {wid} not in frozen public_worlds_Z63.json!")
        stem = sp.name[: -len(".summary.json")]
        mp = args.obs_dir / f"{stem}.manifest.jsonl"
        op = args.obs_dir / f"{stem}.observations.jsonl"
        pp = args.obs_dir / f"{stem}.prefix_clamping.jsonl"
        bp = args.obs_dir / f"{stem}.blind_diag_inputs.jsonl"
        for req in (mp, op, pp, bp):
            assert req.is_file(), f"Missing primary GPU output {req}"

        mk = s["environment"]["model_key"]
        dm = s["design_mode"]
        um = s["update_mode"]
        grouped_summaries[(dm, um, mk)].append(s)
        manifests_by_w[wid] = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        obs_by_w[wid] = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pf_by_w[wid] = [json.loads(ln) for ln in pp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        blind_by_w[wid] = [json.loads(ln) for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert grouped_summaries, f"No study-34 summaries found in {args.obs_dir}"

    oracle_p = S34_DIR / "e66_cleanroom_p34_oracle.py"
    cohorts_out: dict[str, Any] = {}
    fact_csv_rows: list[dict[str, Any]] = []
    budget_ledger_rows: list[dict[str, Any]] = []

    for (dm, um, mk), s_list in sorted(grouped_summaries.items()):
        tag = f"{dm}_{um}_{mk}" if um == "full" else f"{dm}_{mk}"
        cohorts_out[tag] = analyze_cohort(
            tag=tag,
            model_key=mk,
            design_mode=dm,
            update_mode=um,
            summaries=s_list,
            manifests_by_w=manifests_by_w,
            obs_by_w=obs_by_w,
            pf_by_w=pf_by_w,
            blind_by_w=blind_by_w,
            pub_worlds=pub_worlds,
            menu_entry=menus[mk],
            export_dir=out_exports,
            oracle_p=oracle_p,
            delta_eq=delta_eq,
            fact_csv_accumulator=fact_csv_rows,
            budget_ledger_accumulator=budget_ledger_rows,
        )

    # Step-down Holm-Bonferroni per cohort across the pre-registered P34 confirmatory families!
    # (For non-instruct 1.4B base model `e64_full_ft` where single-attribute Stage-2 edits do not compose 6-form G,
    #  the pre-registered 6-form directional score `S_all6` is tested alongside `E65` blind accuracy.)
    holm_tables: dict[str, Any] = {}
    for tag, cobj in sorted(cohorts_out.items()):
        con = cobj["within_world_contrasts"]
        e65_c = cobj["e65_prospective_blind_diagnostic"]["by_prefix_mode"]["c_profile"]["slices"]["all_facts_primary"]
        suf = "S_all6" if cobj["design_mode"] == "e64_full_ft" else "GH"
        fam_items: list[tuple[str, dict[str, Any]]] = [
            (f"H34_primary_old_minus_novel_{suf}__{tag}", con[f"familiar_edited_minus_novel_names_{suf}"]),
            (f"H34_co_primary_novel_minus_heldout_{suf}__{tag}", con[f"novel_names_minus_heldout_triple_{suf}"]),
            (f"H34_sec1_old_minus_swapped_{suf}__{tag}", con[f"familiar_edited_minus_swapped_prac_{suf}"]),
            (f"H34_sec2_old_minus_unedited_{suf}__{tag}", con[f"familiar_edited_minus_familiar_unedited_{suf}"]),
            (f"H34_sec3_old_minus_step_separated_{suf}__{tag}", con[f"familiar_edited_minus_separated_disjoint_steps_{suf}"]),
            (f"H34_sec4_blind_c_profile_paired_vs_chance__{tag}", e65_c["paired_2choice_world_summary"]),
        ]
        holm_tables[tag] = compute_holm_unrounded(fam_items, alpha=0.05)

    # Collect confirmatory W&B run receipts
    wandb_runs: list[dict[str, Any]] = []
    log_glob = "kross_p34_dev_*.status.json" if args.allow_dev_pilot else "kross_p34_main_*.status.json"
    for lp in sorted(args.logs_dir.glob(log_glob)):
        st = json.loads(lp.read_text(encoding="utf-8"))
        wandb_runs.append({
            "job_name": st["job_name"],
            "state": st["state"],
            "exit_code": st["exit_code"],
            "wall_sec": st.get("wall_sec"),
            "gpu": st.get("gpu"),
            "wandb_run_id": st.get("wandb_run_id", ""),
            "wandb_readback_ok": bool(st.get("wandb_readback_ok", False)),
        })

    tot_e66 = sum(c["e66_cleanroom_audit"]["n_rows"] for c in cohorts_out.values())
    tot_mis = sum(c["e66_cleanroom_audit"]["label_mismatches"] for c in cohorts_out.values())
    assert tot_mis == 0

    summary_payload = {
        "study": "study-34",
        "series": "P34",
        "split": "dev_pilot" if args.allow_dev_pilot else "confirmatory_main",
        "experiments": ["E63", "E64", "E65", "E66"],
        "tost_equivalence_margin_delta_eq_GH": delta_eq,
        "cohorts": cohorts_out,
        "holm_fwer_tables": holm_tables,
        "e66_cleanroom_oracle": {
            "script": "study-34/e66_cleanroom_p34_oracle.py",
            "total_raw_responses_verified": tot_e66,
            "total_label_mismatches": tot_mis,
        },
        "n_wandb_runs": len(wandb_runs),
        "wandb_runs": wandb_runs,
    }
    (out_results / "p34_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    (out_results / "p34_stage3_budget_and_loss_ledger.json").write_text(
        json.dumps({"n_rows": len(budget_ledger_rows), "rows": budget_ledger_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_fields = [
        "cohort", "family", "design_mode", "update_mode", "world", "fact", "triple_id",
        "val_a", "val_b", "val_c", "branch", "learn_12of12_own",
        "G_equal_visible_C_all6", "H_own_all6", "GH_both", "GH_verbatim_learn", "GH_canonical_profile",
    ]
    with (out_results / "p34_per_fact_6form_ledger.csv").open("w", encoding="utf-8", newline="") as cfh:
        writer = csv.DictWriter(cfh, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(fact_csv_rows)

    print(
        f"[analyze34 DONE] {len(cohorts_out)} cohorts, {tot_e66} raw responses verified by E66 "
        f"(0 mismatches), {len(fact_csv_rows)} per-fact rows, {len(wandb_runs)} W&B receipts."
    )


if __name__ == "__main__":
    main()
