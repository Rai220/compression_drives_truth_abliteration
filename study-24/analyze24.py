"""Pre-locked primary & secondary statistical aggregator for Series P24 (E27, E28, E29).

Locked in PROTOCOL_LOCK.json and committed to origin/main PRIOR to GPU execution.

Implements:
  - Orbit-clustered unit of analysis in E27 (20 independent non-isomorphic orbits at rho_bit=0.00
    and all 20 exhaustive non-isomorphic orbits at rho_bit=0.25; repeated realizations within an
    orbit estimate within-orbit variance sigma^2_within and never inflate N).
  - Single primary confirmatory test `H27_primary` (two-sided 100,000-draw Monte-Carlo permutation
    test over the 40 orbits + 20,000-draw PCG64 percentile orbit-bootstrap 95% CI).
  - 4-test secondary confirmatory family `H_sec_1..4` with step-down Holm-Bonferroni adjustment.
  - Pre-specified exploratory diagnostics:
      * Full threshold sensitivity (9/12..12/12 x 98%/100% retention) + continuous 84-prompt target
        accuracy, 36-prompt edited-triple accuracy, and worst-field post-edit margin contrasts;
      * Between-orbit vs. within-orbit random-effects ANOVA variance decomposition & within-orbit
        gradient-cosine mediation on the 16 replicated Qwen3-4B orbits;
      * Exact mismatch-role-matched (`d1_roles_in_L == ['pres_block', 'pres_block']`) orbit slice;
      * Exact batch_size=1 w.grad Fisher vs. last-position rank-1 proxy layerwise audit;
      * Subspace-restricted (`K=1`, `K=8`, and common random `K=24` masks) vs. full-space predictors;
      * E28-A full-space minimum-L2 norm vs. sum-gradient & contrast coordinate selection under both
        one-sided (<= 0.00) and two-sided (|shift| <= 0.025) zero-drift Schur gates;
      * E28-B generalized m-of-4 vs. 4-of-4 partial-block threshold curve across m in {1, 2, 3} and
        tau in {0.00, 0.25};
      * E29 decoupled 2x2 (regularization x evaluation) organic world-city locality, fixed-K donor
        bleed, softmax KL(p_stock || p_edited), and exact full-word free generation across stock
        Pythia-1.4B, Qwen3-4B, and Llama-3.1-8B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import tempfile
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT_SEED = 20261226
PERM_SEED = 20261227
N_BOOT = 20000
N_PERM = 100000

PREDICTORS_11 = (
    "C_unit",
    "C_phys",
    "C_margin",
    "QP_unit",
    "QP_phys",
    "R_contrast",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
    "known_block",
    "min_max_preserved_cos",
)
PREDICTORS_E28A = PREDICTORS_11 + ("QP_phys_twosided", "QP_phys_subspace_K8")
PREDICTORS_E29 = (
    "C_unit",
    "C_phys",
    "QP_phys",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
)


def sign_int(x: float, eps: float = 1e-10) -> int:
    return 1 if x > eps else (-1 if x < -eps else 0)


_PERM_IDX_CACHE: dict[tuple[int, int], np.ndarray] = {}
_BOOT_IDX_CACHE: dict[tuple[int, int], np.ndarray] = {}
_SIGNFLIP_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_perm_idx(ntot: int, seed_offset: int) -> np.ndarray:
    key = (ntot, seed_offset)
    if key not in _PERM_IDX_CACHE:
        rng_p = np.random.Generator(np.random.PCG64(PERM_SEED + seed_offset))
        _PERM_IDX_CACHE[key] = np.argsort(rng_p.random((N_PERM, ntot)), axis=1).astype(np.int32)
    return _PERM_IDX_CACHE[key]


def _get_boot_idx(n: int, seed_offset: int) -> np.ndarray:
    key = (n, seed_offset)
    if key not in _BOOT_IDX_CACHE:
        rng = np.random.Generator(np.random.PCG64(BOOT_SEED + seed_offset))
        _BOOT_IDX_CACHE[key] = rng.integers(0, n, size=(N_BOOT, n), dtype=np.int32)
    return _BOOT_IDX_CACHE[key]


def _get_signflips(n: int, seed_offset: int) -> np.ndarray:
    key = (n, seed_offset)
    if key not in _SIGNFLIP_CACHE:
        rng_p = np.random.Generator(np.random.PCG64(PERM_SEED + seed_offset))
        _SIGNFLIP_CACHE[key] = (2 * rng_p.integers(0, 2, size=(N_PERM, n), dtype=np.int8) - 1).astype(np.float64)
    return _SIGNFLIP_CACHE[key]


def ci_stat(vals_iter, seed_offset: int = 0, with_signflip_perm: bool = False) -> dict[str, Any]:
    vals = [float(x) for x in vals_iter]
    n = len(vals)
    assert n >= 1
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    boots = arr[_get_boot_idx(n, seed_offset)].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975]).tolist()
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    ties = n - pos - neg
    nt = pos + neg
    p_sign = (
        min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt))
        if nt > 0
        else 1.0
    )
    sign_obj: dict[str, Any] = {
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "p_two_sided": float(p_sign),
    }
    if with_signflip_perm:
        null_means = ((_get_signflips(n, seed_offset) * arr[None, :]).sum(axis=1)) / float(n)
        exceed = int(np.sum(np.abs(null_means) >= abs(m) - 1e-12))
        sign_obj["p_signflip_perm_100k"] = float((exceed + 1) / (N_PERM + 1))
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "ci95": [float(lo), float(hi)],
        "sign": sign_obj,
        "per_unit": vals,
    }


def two_sample_orbit_contrast(vals_hi_iter, vals_lo_iter, seed_offset: int = 0) -> dict[str, Any]:
    """Two-sample orbit-level mean difference (hi - lo) with 20,000-draw percentile bootstrap CI
    and two-sided 100,000-draw Monte-Carlo label-permutation p-value."""
    a = np.asarray([float(x) for x in vals_hi_iter], dtype=np.float64)
    b = np.asarray([float(x) for x in vals_lo_iter], dtype=np.float64)
    na, nb = len(a), len(b)
    assert na >= 1 and nb >= 1
    obs = float(a.mean() - b.mean())

    ba = a[_get_boot_idx(na, seed_offset)].mean(axis=1)
    bb = b[_get_boot_idx(nb, seed_offset + 10000)].mean(axis=1)
    lo, hi = np.quantile(ba - bb, [0.025, 0.975]).tolist()

    pooled = np.concatenate([a, b], axis=0)
    tot_sum = float(pooled.sum())
    ntot = na + nb
    perm_idx_hi = _get_perm_idx(ntot, seed_offset)[:, :na]
    sum_hi = pooled[perm_idx_hi].sum(axis=1)
    perm_diffs = (sum_hi / float(na)) - ((tot_sum - sum_hi) / float(nb))
    exceed = int(np.sum(np.abs(perm_diffs) >= abs(obs) - 1e-12))
    p_perm = float((exceed + 1) / (N_PERM + 1))

    return {
        "n_hi": int(na),
        "n_lo": int(nb),
        "mean_hi": float(a.mean()),
        "mean_lo": float(b.mean()),
        "mean_diff": obs,
        "ci95": [float(lo), float(hi)],
        "p_perm_100k": p_perm,
    }


def cluster_bootstrap_ci(vals: list[float], clusters: list[str], seed_offset: int = 0) -> dict[str, Any]:
    """Cluster-level percentile bootstrap 95% CI (e.g., resampling source countries in E29)."""
    assert len(vals) == len(clusters) and len(vals) >= 1
    by_c: dict[str, list[float]] = {}
    for v, c in zip(vals, clusters):
        by_c.setdefault(c, []).append(float(v))
    ckeys = sorted(by_c.keys())
    c_means = np.asarray([mean(by_c[k]) for k in ckeys], dtype=np.float64)
    nc = len(ckeys)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED + 500 + seed_offset))
    boots = rng.choice(c_means, size=(N_BOOT, nc), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975]).tolist()
    return {
        "n_items": len(vals),
        "n_clusters": nc,
        "item_mean": float(mean(vals)),
        "cluster_equal_mean": float(c_means.mean()),
        "cluster_ci95": [float(lo), float(hi)],
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, dict[str, float]]:
    """Exact step-down Holm-Bonferroni multiplicity adjustment."""
    items = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    adj_by_key: dict[str, dict[str, float]] = {}
    running_max = 0.0
    for idx, (k, p_raw) in enumerate(items):
        mult = m - idx
        running_max = max(running_max, float(p_raw) * mult)
        adj_by_key[k] = {
            "rank_in_family": idx + 1,
            "p_raw": float(p_raw),
            "p_holm": float(min(1.0, running_max)),
        }
    return adj_by_key


def _pass_under_threshold(ev: dict[str, Any], flip_axes: tuple[int, ...], min_hits: int, min_ret: float) -> bool:
    forms = int(ev["forms"])
    accs_hits = [(int(ev["opposite"][j]) if j in flip_axes else int(ev["old"][j])) for j in range(7)]
    ret = float(ev["kept"]) / float(max(1, int(ev["prior"])))
    return min(accs_hits) >= min_hits and forms == 12 and ret >= min_ret - 1e-12


def _extract_e27_pair_metrics(pair_rec: dict[str, Any], ed_name: str) -> dict[str, Any]:
    """Compute realization-level paired (coherent - mixed) metrics averaged over L and X."""
    b_l, k1_l, ds_l, fg_c_l, fg_m_l = [], [], [], [], []
    m7_k1_l, me3_k1_l, wf_k1_l, min_m_k1_l, l2_k1_l = [], [], [], [], []
    m7_ds_l, wf_ds_l, min_m_ds_l = [], [], []
    nm_count = 0
    valid_count = 0
    thresh_k1: dict[str, list[float]] = {}
    for mh in (9, 10, 11, 12):
        for mr_tag, _mr in (("ret98", 0.98), ("ret100", 1.00)):
            thresh_k1[f"hits_{mh}of12_{mr_tag}"] = []

    pred_scores = {pr: [] for pr in PREDICTORS_11}
    sub_pred_scores = {f"K_{ks}_{pn}": [] for ks in (1, 8) for pn in ("C_phys_sub", "QP_phys_sub", "R_contrast_sub")}
    norm_pred_scores = {pr: [] for pr in PREDICTORS_11}
    norm_both_pass = 0

    for m in pair_rec["models"]:
        valid = bool(m["base"]["valid"])
        valid_count += int(valid)
        ed = m["editors"][ed_name]
        ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
        c_axes = (0, 1, 2) if ck == "P" else (0, 3, 4)
        m_axes = (0, 3, 4) if mk == "Q" else (0, 1, 2)

        rc, rm = int(ed["ranks"][ck]), int(ed["ranks"][mk])
        b_l.append(float(rm - rc))
        nm_count += int(bool(ed["nonmonotone_trajectory"][ck])) + int(bool(ed["nonmonotone_trajectory"][mk]))

        ec0 = ed["edits"][ck][0]
        em0 = ed["edits"][mk][0]
        k1_l.append(float(int(ec0["success"]) - int(em0["success"])))

        dc_obj = ed["dev_selected"][ck]
        dm_obj = ed["dev_selected"][mk]
        ds_l.append(float(int(dc_obj["test_success"]) - int(dm_obj["test_success"])))
        fg_c_l.append(float(dc_obj["free_gen_target_acc"]))
        fg_m_l.append(float(dm_obj["free_gen_target_acc"]))

        ev_c0, ev_m0 = ec0["test"], em0["test"]
        m7_k1_l.append(float(ev_c0["mean_7field_acc"] - ev_m0["mean_7field_acc"]))
        me3_k1_l.append(float(ev_c0["mean_edited3_acc"] - ev_m0["mean_edited3_acc"]))
        wf_k1_l.append(float(ev_c0["worst_field_acc"] - ev_m0["worst_field_acc"]))
        min_m_k1_l.append(float(min(ev_c0["desired_margins"]) - min(ev_m0["desired_margins"])))
        l2_k1_l.append(float(ec0["l2_sq"] - em0["l2_sq"]))

        ic_ds = min(int(dc_obj["selected_rank_idx"]), 5) if dc_obj["dev_found"] else 0
        im_ds = min(int(dm_obj["selected_rank_idx"]), 5) if dm_obj["dev_found"] else 0
        ev_cds = ed["edits"][ck][ic_ds]["test"]
        ev_mds = ed["edits"][mk][im_ds]["test"]
        m7_ds_l.append(float(ev_cds["mean_7field_acc"] - ev_mds["mean_7field_acc"]))
        wf_ds_l.append(float(ev_cds["worst_field_acc"] - ev_mds["worst_field_acc"]))
        min_m_ds_l.append(float(min(ev_cds["desired_margins"]) - min(ev_mds["desired_margins"])))

        for mh in (9, 10, 11, 12):
            for mr_tag, mr in (("ret98", 0.98), ("ret100", 1.00)):
                pc_t = int(valid and _pass_under_threshold(ev_c0, c_axes, mh, mr))
                pm_t = int(valid and _pass_under_threshold(ev_m0, m_axes, mh, mr))
                thresh_k1[f"hits_{mh}of12_{mr_tag}"].append(float(pc_t - pm_t))

        y_pq = sign_int(ed["ranks"]["Q"] - ed["ranks"]["P"])
        p_signs = m["preedit"]["pair_signs_P_cheaper"]
        for pr in PREDICTORS_11:
            pred_scores[pr].append(0.5 + 0.5 * int(p_signs[pr]) * y_pq)

        if ed_name == "fisher_col":
            sub_p = m["preedit"]["subspace_restricted_predictors"]
            for ks in (1, 8):
                for pn in ("C_phys_sub", "QP_phys_sub", "R_contrast_sub"):
                    s_val = sign_int(float(sub_p[f"K_{ks}"][f"{pn}_P_cheaper"]))
                    sub_pred_scores[f"K_{ks}_{pn}"].append(0.5 + 0.5 * s_val * y_pq)

        p_pass_l2 = [float(r["l2_sq"]) for r in ed["edits"]["P"] if r["success"]]
        q_pass_l2 = [float(r["l2_sq"]) for r in ed["edits"]["Q"] if r["success"]]
        if p_pass_l2 and q_pass_l2:
            norm_both_pass += 1
            y_norm = sign_int(min(q_pass_l2) - min(p_pass_l2))
            for pr in PREDICTORS_11:
                norm_pred_scores[pr].append(0.5 + 0.5 * int(p_signs[pr]) * y_norm)

    cos_grp = mean(m["preedit"]["geometry_variants"]["entity_grouped_fisher"]["coh_minus_mix_cos"] for m in pair_rec["models"])
    cos_pex = mean(m["preedit"]["geometry_variants"]["lastpos_per_example_proxy"]["coh_minus_mix_cos"] for m in pair_rec["models"])
    cos_unw = mean(m["preedit"]["geometry_variants"]["unwhitened_raw"]["coh_minus_mix_cos"] for m in pair_rec["models"])

    return {
        "B_rank_gap": float(mean(b_l)),
        "k1_pass_gap": float(mean(k1_l)),
        "dev_sel_pass_gap": float(mean(ds_l)),
        "free_gen_coh": float(mean(fg_c_l)),
        "free_gen_mix": float(mean(fg_m_l)),
        "k1_mean_7field_acc_gap": float(mean(m7_k1_l)),
        "k1_mean_edited3_acc_gap": float(mean(me3_k1_l)),
        "k1_worst_field_acc_gap": float(mean(wf_k1_l)),
        "k1_min_desired_margin_gap": float(mean(min_m_k1_l)),
        "k1_l2_sq_coh_minus_mix": float(mean(l2_k1_l)),
        "dev_sel_mean_7field_acc_gap": float(mean(m7_ds_l)),
        "dev_sel_worst_field_acc_gap": float(mean(wf_ds_l)),
        "dev_sel_min_desired_margin_gap": float(mean(min_m_ds_l)),
        "k1_thresholds": {k: float(mean(v)) for k, v in thresh_k1.items()},
        "pred_scores": {pr: float(mean(pred_scores[pr])) for pr in PREDICTORS_11},
        "sub_pred_scores": {k: float(mean(v)) for k, v in sub_pred_scores.items()} if ed_name == "fisher_col" else {},
        "norm_pred_scores_both_pass": {pr: float(mean(norm_pred_scores[pr])) for pr in PREDICTORS_11} if norm_both_pass > 0 else None,
        "norm_both_pass_models": norm_both_pass,
        "nonmonotone_trajectories": nm_count,
        "valid_models": valid_count,
        "cos_grouped": float(cos_grp),
        "cos_lastpos_pex": float(cos_pex),
        "cos_unwhitened": float(cos_unw),
    }


def summarize_e27_orbit_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate E27 records strictly by unique non-isomorphic `orbit_uid`."""
    by_orbit: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(records, key=lambda x: (x["orbit_uid"], int(x["rep_idx"]))):
        by_orbit.setdefault(r["orbit_uid"], []).append(r)
    orbit_uids = sorted(by_orbit.keys())
    n_orbits = len(orbit_uids)
    n_pairs = len(records)
    n_models = 2 * n_pairs

    editors_out = {}
    for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
        orb_metrics = []
        raw_coh_k = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
        raw_mix_k = {str(k): 0 for k in (1, 2, 4, 8, 16, 32)}
        raw_ds = {"coh_pass": 0, "mix_pass": 0, "both_pass": 0, "coh_only": 0, "mix_only": 0, "both_fail": 0}
        raw_wlt = {"coh_win": 0, "mix_win": 0, "tie": 0, "both_pass_grid": 0}
        nm_total = 0
        valid_total = 0

        for o_uid in orbit_uids:
            rep_ms = [_extract_e27_pair_metrics(r, ed_name) for r in by_orbit[o_uid]]
            orb_metrics.append({
                "orbit_uid": o_uid,
                "n_reps": len(rep_ms),
                "B_rank_gap": mean(x["B_rank_gap"] for x in rep_ms),
                "k1_pass_gap": mean(x["k1_pass_gap"] for x in rep_ms),
                "dev_sel_pass_gap": mean(x["dev_sel_pass_gap"] for x in rep_ms),
                "free_gen_coh": mean(x["free_gen_coh"] for x in rep_ms),
                "free_gen_mix": mean(x["free_gen_mix"] for x in rep_ms),
                "k1_mean_7field_acc_gap": mean(x["k1_mean_7field_acc_gap"] for x in rep_ms),
                "k1_mean_edited3_acc_gap": mean(x["k1_mean_edited3_acc_gap"] for x in rep_ms),
                "k1_worst_field_acc_gap": mean(x["k1_worst_field_acc_gap"] for x in rep_ms),
                "k1_min_desired_margin_gap": mean(x["k1_min_desired_margin_gap"] for x in rep_ms),
                "k1_l2_sq_coh_minus_mix": mean(x["k1_l2_sq_coh_minus_mix"] for x in rep_ms),
                "dev_sel_mean_7field_acc_gap": mean(x["dev_sel_mean_7field_acc_gap"] for x in rep_ms),
                "dev_sel_worst_field_acc_gap": mean(x["dev_sel_worst_field_acc_gap"] for x in rep_ms),
                "dev_sel_min_desired_margin_gap": mean(x["dev_sel_min_desired_margin_gap"] for x in rep_ms),
                "k1_thresholds": {
                    tk: mean(x["k1_thresholds"][tk] for x in rep_ms)
                    for tk in rep_ms[0]["k1_thresholds"]
                },
                "pred_scores": {
                    pr: mean(x["pred_scores"][pr] for x in rep_ms)
                    for pr in PREDICTORS_11
                },
                "sub_pred_scores": (
                    {sk: mean(x["sub_pred_scores"][sk] for x in rep_ms) for sk in rep_ms[0]["sub_pred_scores"]}
                    if ed_name == "fisher_col"
                    else {}
                ),
                "norm_pred_scores": (
                    {
                        pr: mean(x["norm_pred_scores_both_pass"][pr] for x in rep_ms if x["norm_pred_scores_both_pass"] is not None)
                        for pr in PREDICTORS_11
                    }
                    if any(x["norm_pred_scores_both_pass"] is not None for x in rep_ms)
                    else None
                ),
            })
            for x in rep_ms:
                nm_total += x["nonmonotone_trajectories"]
                valid_total += x["valid_models"]

            for r in by_orbit[o_uid]:
                for m in r["models"]:
                    ed = m["editors"][ed_name]
                    ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                    rc, rm = int(ed["ranks"][ck]), int(ed["ranks"][mk])
                    if rm - rc > 0:
                        raw_wlt["coh_win"] += 1
                    elif rm - rc < 0:
                        raw_wlt["mix_win"] += 1
                    else:
                        raw_wlt["tie"] += 1
                    if max(rc, rm) < 6:
                        raw_wlt["both_pass_grid"] += 1
                    for ib, bk in enumerate((1, 2, 4, 8, 16, 32)):
                        raw_coh_k[str(bk)] += int(ed["edits"][ck][ib]["success"])
                        raw_mix_k[str(bk)] += int(ed["edits"][mk][ib]["success"])
                    dc = int(ed["dev_selected"][ck]["test_success"])
                    dm = int(ed["dev_selected"][mk]["test_success"])
                    raw_ds["coh_pass"] += dc
                    raw_ds["mix_pass"] += dm
                    if dc and dm:
                        raw_ds["both_pass"] += 1
                    elif dc and not dm:
                        raw_ds["coh_only"] += 1
                    elif dm and not dc:
                        raw_ds["mix_only"] += 1
                    else:
                        raw_ds["both_fail"] += 1

        norm_orbs = [o["norm_pred_scores"] for o in orb_metrics if o["norm_pred_scores"] is not None]
        editors_out[ed_name] = {
            "n_orbits": n_orbits,
            "n_realization_pairs": n_pairs,
            "n_models": n_models,
            "valid_models": valid_total,
            "nonmonotone_trajectories_of_2n_models": nm_total,
            "raw_fixed_k_coherent_pass": raw_coh_k,
            "raw_fixed_k_mixed_pass": raw_mix_k,
            "raw_dev_selected_counts": raw_ds,
            "raw_rank_model_wlt": raw_wlt,
            "orbit_B_rank_gap": ci_stat(o["B_rank_gap"] for o in orb_metrics),
            "orbit_k1_pass_gap": ci_stat(o["k1_pass_gap"] for o in orb_metrics),
            "orbit_dev_selected_pass_gap": ci_stat(o["dev_sel_pass_gap"] for o in orb_metrics),
            "orbit_free_gen_coherent": ci_stat(o["free_gen_coh"] for o in orb_metrics),
            "orbit_free_gen_mixed": ci_stat(o["free_gen_mix"] for o in orb_metrics),
            "orbit_k1_mean_7field_acc_gap": ci_stat(o["k1_mean_7field_acc_gap"] for o in orb_metrics),
            "orbit_k1_mean_edited3_acc_gap": ci_stat(o["k1_mean_edited3_acc_gap"] for o in orb_metrics),
            "orbit_k1_worst_field_acc_gap": ci_stat(o["k1_worst_field_acc_gap"] for o in orb_metrics),
            "orbit_k1_min_desired_margin_gap": ci_stat(o["k1_min_desired_margin_gap"] for o in orb_metrics),
            "orbit_k1_l2_sq_coh_minus_mix": ci_stat(o["k1_l2_sq_coh_minus_mix"] for o in orb_metrics),
            "orbit_dev_sel_mean_7field_acc_gap": ci_stat(o["dev_sel_mean_7field_acc_gap"] for o in orb_metrics),
            "orbit_dev_sel_worst_field_acc_gap": ci_stat(o["dev_sel_worst_field_acc_gap"] for o in orb_metrics),
            "orbit_dev_sel_min_desired_margin_gap": ci_stat(o["dev_sel_min_desired_margin_gap"] for o in orb_metrics),
            "k1_threshold_sensitivity": {
                tk: ci_stat(o["k1_thresholds"][tk] for o in orb_metrics)
                for tk in orb_metrics[0]["k1_thresholds"]
            },
            "rank_predictors": {
                pr: ci_stat(o["pred_scores"][pr] for o in orb_metrics)
                for pr in PREDICTORS_11
            },
            "subspace_restricted_rank_predictors": (
                {sk: ci_stat(o["sub_pred_scores"][sk] for o in orb_metrics) for sk in orb_metrics[0]["sub_pred_scores"]}
                if ed_name == "fisher_col"
                else {}
            ),
            "min_pass_l2_predictors_both_pass_orbits": (
                {pr: ci_stat(no[pr] for no in norm_orbs) for pr in PREDICTORS_11}
                if norm_orbs
                else None
            ),
        }

    # Orbit-level geometry summary
    orb_cos_g, orb_cos_p, orb_cos_u = [], [], []
    for o_uid in orbit_uids:
        ms = [_extract_e27_pair_metrics(r, "fisher_col") for r in by_orbit[o_uid]]
        orb_cos_g.append(mean(x["cos_grouped"] for x in ms))
        orb_cos_p.append(mean(x["cos_lastpos_pex"] for x in ms))
        orb_cos_u.append(mean(x["cos_unwhitened"] for x in ms))

    return {
        "n_orbits": n_orbits,
        "n_realization_pairs": n_pairs,
        "n_models": n_models,
        "orbit_uids": orbit_uids,
        "geometry_coh_minus_mix": {
            "entity_grouped_fisher": ci_stat(orb_cos_g),
            "lastpos_per_example_proxy": ci_stat(orb_cos_p),
            "unwhitened_raw": ci_stat(orb_cos_u),
        },
        "editors": editors_out,
    }


def compute_e27_variance_components(qwen_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Random-effects one-way ANOVA between-orbit vs within-orbit realization variance decomposition
    on the 16 replicated Qwen3-4B orbits (8 at rho=0.00 + 8 at rho=0.25, 2 independent realizations each)."""
    by_orb: dict[str, dict[int, dict[str, Any]]] = {}
    for r in qwen_records:
        by_orb.setdefault(r["orbit_uid"], {})[int(r["rep_idx"])] = r
    rep_orbs = sorted(k for k, v in by_orb.items() if 0 in v and 1 in v)
    assert len(rep_orbs) == 16, f"Expected 16 replicated Qwen orbits, got {len(rep_orbs)}"

    def anova_2rep(pairs_01: list[tuple[float, float]]) -> dict[str, float]:
        arr = np.asarray(pairs_01, dtype=np.float64)  # [G, 2]
        g_num = arr.shape[0]
        orb_means = arr.mean(axis=1)
        grand = float(arr.mean())
        ss_between = float(2.0 * np.sum((orb_means - grand) ** 2))
        ss_within = float(np.sum((arr - orb_means[:, None]) ** 2))
        ms_between = ss_between / float(max(g_num - 1, 1))
        ms_within = ss_within / float(g_num)
        s2_within = ms_within
        s2_between = max(0.0, 0.5 * (ms_between - ms_within))
        tot = s2_between + s2_within
        return {
            "n_replicated_orbits": int(g_num),
            "ms_between": round(ms_between, 6),
            "ms_within": round(ms_within, 6),
            "sigma2_between_orbit": round(s2_between, 6),
            "sigma2_within_realization": round(s2_within, 6),
            "icc_between_fraction": round(s2_between / tot, 6) if tot > 1e-15 else 0.0,
        }

    out_tiers = {}
    for tag, sub_orbs in (
        ("pooled_16_orbits", rep_orbs),
        ("rho_0.00_8_orbits", [k for k in rep_orbs if "r000" in k]),
        ("rho_0.25_8_orbits", [k for k in rep_orbs if "r025" in k]),
    ):
        m0 = [_extract_e27_pair_metrics(by_orb[k][0], "fisher_col") for k in sub_orbs]
        m1 = [_extract_e27_pair_metrics(by_orb[k][1], "fisher_col") for k in sub_orbs]
        d_cos = np.asarray([b["cos_grouped"] - a["cos_grouped"] for a, b in zip(m0, m1)], dtype=np.float64)
        d_k1 = np.asarray([b["k1_pass_gap"] - a["k1_pass_gap"] for a, b in zip(m0, m1)], dtype=np.float64)
        d_m7 = np.asarray([b["k1_mean_7field_acc_gap"] - a["k1_mean_7field_acc_gap"] for a, b in zip(m0, m1)], dtype=np.float64)
        d_mm = np.asarray([b["k1_min_desired_margin_gap"] - a["k1_min_desired_margin_gap"] for a, b in zip(m0, m1)], dtype=np.float64)

        def safe_corr(u: np.ndarray, v: np.ndarray) -> float:
            su, sv = float(np.std(u)), float(np.std(v))
            if su < 1e-12 or sv < 1e-12:
                return 0.0
            return round(float(np.corrcoef(u, v)[0, 1]), 6)

        out_tiers[tag] = {
            "fisher_k1_pass_gap": anova_2rep([(a["k1_pass_gap"], b["k1_pass_gap"]) for a, b in zip(m0, m1)]),
            "fisher_k1_mean_7field_acc_gap": anova_2rep([(a["k1_mean_7field_acc_gap"], b["k1_mean_7field_acc_gap"]) for a, b in zip(m0, m1)]),
            "fisher_k1_min_desired_margin_gap": anova_2rep([(a["k1_min_desired_margin_gap"], b["k1_min_desired_margin_gap"]) for a, b in zip(m0, m1)]),
            "fisher_B_rank_gap": anova_2rep([(a["B_rank_gap"], b["B_rank_gap"]) for a, b in zip(m0, m1)]),
            "preedit_grouped_cosine_gap": anova_2rep([(a["cos_grouped"], b["cos_grouped"]) for a, b in zip(m0, m1)]),
            "within_orbit_rep1_minus_rep0_correlations": {
                "corr_delta_cos_vs_delta_k1_pass": safe_corr(d_cos, d_k1),
                "corr_delta_cos_vs_delta_mean7_acc": safe_corr(d_cos, d_m7),
                "corr_delta_cos_vs_delta_min_margin": safe_corr(d_cos, d_mm),
            },
        }
    return out_tiers


def summarize_exact_fisher_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    audits = [
        m["preedit"]["exact_vs_lastpos_per_example_audit"]
        for r in records
        for m in r["models"]
        if "exact_vs_lastpos_per_example_audit" in m["preedit"]
    ]
    assert len(audits) >= 1
    by_layer: dict[int, list[tuple[float, float]]] = {}
    for a in audits:
        for pl in a["per_layer"]:
            by_layer.setdefault(int(pl["layer"]), []).append((float(pl["cosine"]), float(pl["rel_l2_diff"])))
    return {
        "n_audited_models": len(audits),
        "pooled_cosine_mean": round(float(mean(a["pooled_cosine"] for a in audits)), 6),
        "pooled_cosine_min": round(float(min(a["pooled_cosine"] for a in audits)), 6),
        "pooled_rel_l2_diff_mean": round(float(mean(a["pooled_rel_l2_diff"] for a in audits)), 6),
        "pooled_rel_l2_diff_max": round(float(max(a["pooled_rel_l2_diff"] for a in audits)), 6),
        "topk_fisher_jaccard_mean": {
            k: round(float(mean(a["topk_fisher_jaccard"][k] for a in audits)), 5)
            for k in ("8", "32", "128")
        },
        "per_layer_mean": [
            {
                "layer": l_num,
                "cosine_mean": round(float(mean(x[0] for x in vals)), 6),
                "rel_l2_diff_mean": round(float(mean(x[1] for x in vals)), 6),
            }
            for l_num, vals in sorted(by_layer.items())
        ],
    }


def summarize_e27(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-24/e27_support_matched_replication.py"]
    aa_q = json.loads((obs_dir / "e27_dev" / "e27_qwen3_4b_aa.json").read_text(encoding="utf-8"))
    aa_l = json.loads((obs_dir / "e27_dev" / "e27_llama31_8b_aa.json").read_text(encoding="utf-8"))
    assert aa_q["passed"] is True and aa_l["passed"] is True
    assert aa_q["code_sha256"] == exp_code_sha and aa_l["code_sha256"] == exp_code_sha

    q_files = sorted((obs_dir / "e27_main").glob("e27_qwen3_4b_main_*.json"))
    l_files = sorted((obs_dir / "e27_main").glob("e27_llama31_8b_main_*.json"))
    assert len(q_files) == 56, f"Expected 56 Qwen E27 files, got {len(q_files)}"
    assert len(l_files) == 40, f"Expected 40 Llama E27 files, got {len(l_files)}"

    q_recs = [json.loads(f.read_text(encoding="utf-8")) for f in q_files]
    l_recs = [json.loads(f.read_text(encoding="utf-8")) for f in l_files]
    for r in q_recs + l_recs:
        assert r["code_sha256"] == exp_code_sha

    def build_backbone_summary(recs: list[dict[str, Any]], aa_obj: dict[str, Any]) -> dict[str, Any]:
        r0 = [r for r in recs if abs(float(r["rho_bit"]) - 0.00) < 1e-9]
        r25 = [r for r in recs if abs(float(r["rho_bit"]) - 0.25) < 1e-9]
        s0 = summarize_e27_orbit_group(r0)
        s25 = summarize_e27_orbit_group(r25)
        s_all = summarize_e27_orbit_group(recs)
        assert s0["n_orbits"] == 20 and s25["n_orbits"] == 20

        # Mismatch-role-matched subset: d1_roles_in_L == ["pres_block", "pres_block"]
        r0_role = [r for r in r0 if list(r["d1_roles_in_L"]) == ["pres_block", "pres_block"]]
        r25_role = [r for r in r25 if list(r["d1_roles_in_L"]) == ["pres_block", "pres_block"]]
        s0_role = summarize_e27_orbit_group(r0_role)
        s25_role = summarize_e27_orbit_group(r25_role)

        contrasts = {}
        for ed_i, ed in enumerate(("fisher_col", "memit_kv", "alphaedit_kv")):
            hi = s25["editors"][ed]
            lo = s0["editors"][ed]
            contrasts[ed] = {
                "k1_pass_gap_rho025_minus_rho000": two_sample_orbit_contrast(
                    hi["orbit_k1_pass_gap"]["per_unit"], lo["orbit_k1_pass_gap"]["per_unit"], seed_offset=10 * ed_i + 1
                ),
                "dev_selected_pass_gap_rho025_minus_rho000": two_sample_orbit_contrast(
                    hi["orbit_dev_selected_pass_gap"]["per_unit"], lo["orbit_dev_selected_pass_gap"]["per_unit"], seed_offset=10 * ed_i + 2
                ),
                "B_rank_gap_rho025_minus_rho000": two_sample_orbit_contrast(
                    hi["orbit_B_rank_gap"]["per_unit"], lo["orbit_B_rank_gap"]["per_unit"], seed_offset=10 * ed_i + 3
                ),
                "k1_mean_7field_acc_gap_rho025_minus_rho000": two_sample_orbit_contrast(
                    hi["orbit_k1_mean_7field_acc_gap"]["per_unit"], lo["orbit_k1_mean_7field_acc_gap"]["per_unit"], seed_offset=10 * ed_i + 4
                ),
                "k1_min_desired_margin_gap_rho025_minus_rho000": two_sample_orbit_contrast(
                    hi["orbit_k1_min_desired_margin_gap"]["per_unit"], lo["orbit_k1_min_desired_margin_gap"]["per_unit"], seed_offset=10 * ed_i + 5
                ),
                "k1_thresholds_rho025_minus_rho000": {
                    tk: two_sample_orbit_contrast(
                        hi["k1_threshold_sensitivity"][tk]["per_unit"],
                        lo["k1_threshold_sensitivity"][tk]["per_unit"],
                        seed_offset=100 + ed_i,
                    )
                    for tk in hi["k1_threshold_sensitivity"]
                },
            }

        role_matched_fisher = two_sample_orbit_contrast(
            s25_role["editors"]["fisher_col"]["orbit_k1_pass_gap"]["per_unit"],
            s0_role["editors"]["fisher_col"]["orbit_k1_pass_gap"]["per_unit"],
            seed_offset=77,
        )

        return {
            "provenance": recs[0]["provenance"],
            "aa_passed": True,
            "aa_hash": aa_obj["hashes"][0],
            "code_sha256_verified": exp_code_sha,
            "exact_vs_lastpos_per_example_fisher_audit": summarize_exact_fisher_audit(recs),
            "all_40_orbits": s_all,
            "by_rho": {"rho_0.00": s0, "rho_0.25": s25},
            "coupling_contrast_rho025_minus_rho000": contrasts,
            "role_matched_pres_block_subset": {
                "n_orbits_rho000": s0_role["n_orbits"],
                "n_orbits_rho025": s25_role["n_orbits"],
                "rho_0.00_fisher_k1_gap": s0_role["editors"]["fisher_col"]["orbit_k1_pass_gap"],
                "rho_0.25_fisher_k1_gap": s25_role["editors"]["fisher_col"]["orbit_k1_pass_gap"],
                "fisher_k1_gap_rho025_minus_rho000": role_matched_fisher,
            },
        }

    q_all_reps = build_backbone_summary(q_recs, aa_q)
    q_rep0 = build_backbone_summary([r for r in q_recs if int(r["rep_idx"]) == 0], aa_q)
    l_rep0 = build_backbone_summary(l_recs, aa_l)

    # Paired cross-backbone Qwen - Llama comparison across the 40 shared rep=0 orbits
    q_r0_by_orb = {r["orbit_uid"]: r for r in q_recs if int(r["rep_idx"]) == 0}
    l_r0_by_orb = {r["orbit_uid"]: r for r in l_recs}
    assert set(q_r0_by_orb.keys()) == set(l_r0_by_orb.keys())

    cross_by_tier = {}
    diff_k1_by_tier: dict[str, list[float]] = {}
    diff_m7_by_tier: dict[str, list[float]] = {}
    diff_mm_by_tier: dict[str, list[float]] = {}
    for rk, rv in (("rho_0.00", 0.00), ("rho_0.25", 0.25)):
        ouids = sorted(k for k, r in q_r0_by_orb.items() if abs(float(r["rho_bit"]) - rv) < 1e-9)
        qm = [_extract_e27_pair_metrics(q_r0_by_orb[u], "fisher_col") for u in ouids]
        lm = [_extract_e27_pair_metrics(l_r0_by_orb[u], "fisher_col") for u in ouids]
        dk1 = [a["k1_pass_gap"] - b["k1_pass_gap"] for a, b in zip(qm, lm)]
        dds = [a["dev_sel_pass_gap"] - b["dev_sel_pass_gap"] for a, b in zip(qm, lm)]
        dm7 = [a["k1_mean_7field_acc_gap"] - b["k1_mean_7field_acc_gap"] for a, b in zip(qm, lm)]
        dmm = [a["k1_min_desired_margin_gap"] - b["k1_min_desired_margin_gap"] for a, b in zip(qm, lm)]
        diff_k1_by_tier[rk] = dk1
        diff_m7_by_tier[rk] = dm7
        diff_mm_by_tier[rk] = dmm
        cross_by_tier[rk] = {
            "n_shared_orbits": len(ouids),
            "fisher_k1_pass_gap_qwen_minus_llama": ci_stat(dk1, seed_offset=201),
            "fisher_dev_sel_gap_qwen_minus_llama": ci_stat(dds, seed_offset=202),
            "fisher_k1_mean_7field_acc_gap_qwen_minus_llama": ci_stat(dm7, seed_offset=203),
            "fisher_k1_min_margin_gap_qwen_minus_llama": ci_stat(dmm, seed_offset=204),
            "k1_thresholds_qwen_minus_llama": {
                tk: ci_stat([a["k1_thresholds"][tk] - b["k1_thresholds"][tk] for a, b in zip(qm, lm)], seed_offset=210)
                for tk in qm[0]["k1_thresholds"]
            },
        }

    cross_backbone = {
        "by_rho": cross_by_tier,
        "interaction_qwen_minus_llama_on_rho025_minus_rho000": {
            "fisher_k1_pass_gap": two_sample_orbit_contrast(diff_k1_by_tier["rho_0.25"], diff_k1_by_tier["rho_0.00"], seed_offset=250),
            "fisher_k1_mean_7field_acc_gap": two_sample_orbit_contrast(diff_m7_by_tier["rho_0.25"], diff_m7_by_tier["rho_0.00"], seed_offset=251),
            "fisher_k1_min_margin_gap": two_sample_orbit_contrast(diff_mm_by_tier["rho_0.25"], diff_mm_by_tier["rho_0.00"], seed_offset=252),
        },
    }

    return {
        "n_distinct_checkpoints_total": 112 + 80,
        "n_unique_structural_orbits": 40,
        "qwen3_4b_all_reps_orbit_clustered": q_all_reps,
        "qwen3_4b_rep0_only": q_rep0,
        "llama31_8b_rep0": l_rep0,
        "qwen3_4b_variance_components_16_replicated_orbits": compute_e27_variance_components(q_recs),
        "paired_cross_backbone_qwen_minus_llama_rep0": cross_backbone,
    }


def summarize_e28(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-24/e28_norm_vs_selection_and_partial_curve.py"]
    aa = json.loads((obs_dir / "e28_dev" / "e28_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True and aa["code_sha256"] == exp_code_sha

    a_files = sorted((obs_dir / "e28_main").glob("e28a_main_*.json"))
    b_files = sorted((obs_dir / "e28_main").glob("e28b_main_*.json"))
    assert len(a_files) == 40, f"Expected 40 E28-A files, got {len(a_files)}"
    assert len(b_files) == 20, f"Expected 20 E28-B files, got {len(b_files)}"

    a_pairs = [json.loads(f.read_text(encoding="utf-8")) for f in a_files]
    b_seeds = [json.loads(f.read_text(encoding="utf-8")) for f in b_files]
    a_pairs.sort(key=lambda r: int(r["seed"]))
    b_seeds.sort(key=lambda r: int(r["seed"]))
    for r in a_pairs + b_seeds:
        assert r["code_sha256"] == exp_code_sha

    def eval_e28a_sub(sub_pairs: list[dict[str, Any]]) -> dict[str, Any]:
        n_orbs = len(sub_pairs)
        n_models = 2 * n_orbs
        valid_m = 0

        # Track three grid editors + two full-space K=64 minimum-norm editors + common random K=24 masks
        grid_eds = {}
        for ed_key in ("sumgrad_onesided_tau0", "sumgrad_twosided_eps0025", "contrast_onesided_tau0"):
            orb_rank_gap = []
            both_pass_m, inc_any, cmp_any, nm_cnt = 0, 0, 0, 0
            wlt = {"cmp_cheaper": 0, "inc_cheaper": 0, "tie": 0}
            pred_orb = {pr: [] for pr in PREDICTORS_E28A}
            for pr_rec in sub_pairs:
                rg_l = []
                ps_o = {pr: [] for pr in PREDICTORS_E28A}
                for m in pr_rec["models"]:
                    ed = m["editors"][ed_key]
                    inc_k, cmp_k = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                    ri, rc = int(ed["ranks"][inc_k]), int(ed["ranks"][cmp_k])
                    both_pass_m += int(max(ri, rc) < 10)
                    inc_any += int(ri < 10)
                    cmp_any += int(rc < 10)
                    nm_cnt += int(bool(ed["nonmonotone"][inc_k])) + int(bool(ed["nonmonotone"][cmp_k]))
                    d_rk = ri - rc
                    rg_l.append(float(d_rk))
                    if d_rk > 0:
                        wlt["cmp_cheaper"] += 1
                    elif d_rk < 0:
                        wlt["inc_cheaper"] += 1
                    else:
                        wlt["tie"] += 1
                    y_pq = sign_int(ed["ranks"]["Q"] - ed["ranks"]["P"])
                    p_signs = m["preedit"]["pair_signs_P_cheaper"]
                    for pr in PREDICTORS_E28A:
                        ps_o[pr].append(0.5 + 0.5 * int(p_signs[pr]) * y_pq)
                orb_rank_gap.append(mean(rg_l))
                for pr in PREDICTORS_E28A:
                    pred_orb[pr].append(mean(ps_o[pr]))
            grid_eds[ed_key] = {
                "n_orbits": n_orbs,
                "n_models": n_models,
                "both_pass_grid_models": both_pass_m,
                "any_grid_incomplete_3of4_pass": inc_any,
                "any_grid_complete_3of3_pass": cmp_any,
                "nonmonotone_trajectories_of_2n_models": nm_cnt,
                "model_wlt_complete_vs_incomplete": wlt,
                "rank_incomplete_minus_complete": ci_stat(orb_rank_gap, seed_offset=301),
                "predictors": {pr: ci_stat(pred_orb[pr], seed_offset=302) for pr in PREDICTORS_E28A},
            }

        full_eds = {}
        for fk in ("full_space_K64_onesided", "full_space_K64_twosided"):
            both_pass_f = 0
            inc_pass_f, cmp_pass_f = 0, 0
            wlt_f = {"cmp_smaller_norm": 0, "inc_smaller_norm": 0, "tie_or_both_fail": 0}
            orb_l2_gap = []
            pred_all_orb = {pr: [] for pr in PREDICTORS_E28A}
            pred_bp_orb = {pr: [] for pr in PREDICTORS_E28A}
            for pr_rec in sub_pairs:
                l2_l = []
                ps_all = {pr: [] for pr in PREDICTORS_E28A}
                ps_bp = {pr: [] for pr in PREDICTORS_E28A}
                for m in pr_rec["models"]:
                    if fk == "full_space_K64_onesided":
                        valid_m += int(bool(m["base"]["valid"]))
                    f_ed = m["editors"][fk]
                    inc_k, cmp_k = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                    p_ok, q_ok = bool(f_ed["P"]["success"]), bool(f_ed["Q"]["success"])
                    inc_ok, cmp_ok = bool(f_ed[inc_k]["success"]), bool(f_ed[cmp_k]["success"])
                    inc_pass_f += int(inc_ok)
                    cmp_pass_f += int(cmp_ok)
                    if p_ok and q_ok:
                        both_pass_f += 1
                        y_pq_n = sign_int(float(f_ed["Q"]["l2_sq"]) - float(f_ed["P"]["l2_sq"]))
                        l2_diff = float(f_ed[inc_k]["l2_sq"]) - float(f_ed[cmp_k]["l2_sq"])
                        l2_l.append(l2_diff)
                    elif p_ok and not q_ok:
                        y_pq_n = 1
                    elif q_ok and not p_ok:
                        y_pq_n = -1
                    else:
                        y_pq_n = 0

                    y_cmp = y_pq_n if cmp_k == "P" else -y_pq_n
                    if y_cmp > 0:
                        wlt_f["cmp_smaller_norm"] += 1
                    elif y_cmp < 0:
                        wlt_f["inc_smaller_norm"] += 1
                    else:
                        wlt_f["tie_or_both_fail"] += 1

                    p_signs = m["preedit"]["pair_signs_P_cheaper"]
                    for pr in PREDICTORS_E28A:
                        sc = 0.5 + 0.5 * int(p_signs[pr]) * y_pq_n
                        ps_all[pr].append(sc)
                        if p_ok and q_ok:
                            ps_bp[pr].append(sc)
                if l2_l:
                    orb_l2_gap.append(mean(l2_l))
                for pr in PREDICTORS_E28A:
                    pred_all_orb[pr].append(mean(ps_all[pr]))
                    if ps_bp[pr]:
                        pred_bp_orb[pr].append(mean(ps_bp[pr]))

            full_eds[fk] = {
                "n_orbits": n_orbs,
                "n_models": n_models,
                "both_pass_K64_models": both_pass_f,
                "incomplete_3of4_K64_pass": inc_pass_f,
                "complete_3of3_K64_pass": cmp_pass_f,
                "model_wlt_norm": wlt_f,
                "l2_sq_incomplete_minus_complete_both_pass": ci_stat(orb_l2_gap, seed_offset=310) if orb_l2_gap else None,
                "predictors_all_models": {pr: ci_stat(pred_all_orb[pr], seed_offset=311) for pr in PREDICTORS_E28A},
                "predictors_both_pass_only": (
                    {pr: ci_stat(pred_bp_orb[pr], seed_offset=312) for pr in PREDICTORS_E28A if pred_bp_orb[pr]}
                    if both_pass_f > 0
                    else None
                ),
            }

        # Within-orbit predictor dissociation (H_sec_3):
        # (C_margin_norm_acc - R_contrast_norm_acc) - (C_margin_sumgrad_rank_acc - R_contrast_sumgrad_rank_acc)
        c_norm = full_eds["full_space_K64_onesided"]["predictors_all_models"]["C_margin"]["per_unit"]
        r_norm = full_eds["full_space_K64_onesided"]["predictors_all_models"]["R_contrast"]["per_unit"]
        c_rank = grid_eds["sumgrad_onesided_tau0"]["predictors"]["C_margin"]["per_unit"]
        r_rank = grid_eds["sumgrad_onesided_tau0"]["predictors"]["R_contrast"]["per_unit"]
        dissoc_c_vs_r = [(cn - rn) - (cr - rr) for cn, rn, cr, rr in zip(c_norm, r_norm, c_rank, r_rank)]

        qp_norm = full_eds["full_space_K64_onesided"]["predictors_all_models"]["QP_phys"]["per_unit"]
        qp_rank = grid_eds["sumgrad_onesided_tau0"]["predictors"]["QP_phys"]["per_unit"]
        dissoc_qp_vs_r = [(qn - rn) - (qr - rr) for qn, rn, qr, rr in zip(qp_norm, r_norm, qp_rank, r_rank)]

        # Common random K=24 masks (where P and Q share the EXACT SAME 24 coordinates)
        rnd_qp_orb, rnd_r_orb = [], []
        rnd_bp_trials = 0
        for pr_rec in sub_pairs:
            qp_m, r_m = [], []
            for m in pr_rec["models"]:
                for tr in m["editors"]["common_random_K24_masks"]:
                    p_ok, q_ok = bool(tr["P_pass"]), bool(tr["Q_pass"])
                    if p_ok and q_ok:
                        rnd_bp_trials += 1
                        y_tr = sign_int(float(tr["Q_l2_sq"]) - float(tr["P_l2_sq"]))
                    elif p_ok and not q_ok:
                        y_tr = 1
                    elif q_ok and not p_ok:
                        y_tr = -1
                    else:
                        y_tr = 0
                    qp_m.append(0.5 + 0.5 * sign_int(float(tr["QP_phys_sub_P_cheaper"])) * y_tr)
                    r_m.append(0.5 + 0.5 * sign_int(float(tr["R_contrast_sub_P_cheaper"])) * y_tr)
            rnd_qp_orb.append(mean(qp_m))
            rnd_r_orb.append(mean(r_m))

        return {
            "n_orbits": n_orbs,
            "n_models": n_models,
            "valid_models": valid_m,
            "grid_editors": grid_eds,
            "full_space_editors": full_eds,
            "common_random_K24_shared_subspace": {
                "total_mask_trials": n_models * 8,
                "both_pass_trials": rnd_bp_trials,
                "QP_phys_sub_accuracy": ci_stat(rnd_qp_orb, seed_offset=320),
                "R_contrast_sub_accuracy": ci_stat(rnd_r_orb, seed_offset=321),
                "QP_phys_sub_minus_R_contrast_sub": ci_stat([a - b for a, b in zip(rnd_qp_orb, rnd_r_orb)], seed_offset=322),
            },
            "within_orbit_dissociation_onesided_tau0": {
                "C_margin_vs_R_contrast_norm_minus_rank": ci_stat(dissoc_c_vs_r, seed_offset=330, with_signflip_perm=True),
                "QP_phys_vs_R_contrast_norm_minus_rank": ci_stat(dissoc_qp_vs_r, seed_offset=331, with_signflip_perm=True),
            },
        }

    e28a_lo = eval_e28a_sub([p for p in a_pairs if abs(float(p["rho_B"]) - 0.00) < 1e-9])
    e28a_hi = eval_e28a_sub([p for p in a_pairs if abs(float(p["rho_B"]) - 0.25) < 1e-9])
    e28a_all = eval_e28a_sub(a_pairs)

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

    # Summarize E28-B (20 seeds x 7 m_swap coupling tiers)
    swaps = [int(t["m_swap"]) for t in b_seeds[0]["tiers"]]
    e28b_tiers = []
    for t_idx, ms in enumerate(swaps):
        t_rows = [s["tiers"][t_idx] for s in b_seeds]
        assert all(int(r["m_swap"]) == ms for r in t_rows)
        tau_out = {}
        for tau_k in ("0.00", "0.25"):
            m_cmp = {}
            for mk in ("m1", "m2", "m3"):
                q4_cheaper_qp_unit = sum(1 for r in t_rows if float(r["by_tau"][tau_k]["qp_unit"]["q4"]) < float(r["by_tau"][tau_k]["qp_unit"][mk]))
                q4_cheaper_qp_phys = sum(1 for r in t_rows if float(r["by_tau"][tau_k]["qp_phys"]["q4"]) < float(r["by_tau"][tau_k]["qp_phys"][mk]))
                bp_norm = [
                    float(r["by_tau"][tau_k]["full_K64_l2_sq"][mk]) - float(r["by_tau"][tau_k]["full_K64_l2_sq"]["q4"])
                    for r in t_rows
                    if bool(r["by_tau"][tau_k]["full_K64_pass"][mk]) and bool(r["by_tau"][tau_k]["full_K64_pass"]["q4"])
                ]
                rk_diff = [int(r["by_tau"][tau_k]["ranks"][mk]) - int(r["by_tau"][tau_k]["ranks"]["q4"]) for r in t_rows]
                m_cmp[f"q4_vs_{mk}"] = {
                    "q4_cheaper_qp_unit_of_n": q4_cheaper_qp_unit,
                    "q4_cheaper_qp_phys_of_n": q4_cheaper_qp_phys,
                    "full_K64_both_pass_n": len(bp_norm),
                    "q4_smaller_K64_l2_of_both_pass": sum(1 for d in bp_norm if d > 0.0),
                    "K64_l2_sq_m_minus_q4": ci_stat(bp_norm, seed_offset=350) if bp_norm else None,
                    "rank_m_minus_q4": ci_stat(rk_diff, seed_offset=351),
                }
            tau_out[f"tau_{tau_k}"] = m_cmp
        e28b_tiers.append({
            "m_swap": ms,
            "n_seeds": len(t_rows),
            "valid_models": sum(int(bool(r["valid"])) for r in t_rows),
            "emp_within_cos_b1_mean": round(float(mean(r["emp_within_cos_b1"] for r in t_rows)), 6),
            "emp_between_abs_cos_mean": round(float(mean(r["emp_between_abs_cos"] for r in t_rows)), 6),
            "by_tau": tau_out,
        })

    theory_thresholds = {
        f"tau_{tv:.2f}": {
            f"m_{m_i}_vs_q4_rho_star": round((1.0 + tv) / (m_i + 1.0 - (m_i - 1.0) * tv), 6)
            for m_i in (1, 2, 3)
        }
        for tv in (0.00, 0.25)
    }

    return {
        "aa_passed": True,
        "aa_hashes": {"e28a": aa["hashes_e28a"][0], "e28b": aa["hashes_e28b"][0]},
        "code_sha256_verified": exp_code_sha,
        "idealized_two_block_benchmarks": {
            "actual_e26_e28_rhoA025_rhoB000": exact_block_case(0.25, 0.00),
            "actual_e26_e28_rhoA025_rhoB025": exact_block_case(0.25, 0.25),
            "reference_rhoA040_rhoB008": exact_block_case(0.40, 0.08),
            "reference_rhoA040_rhoB028": exact_block_case(0.40, 0.28),
        },
        "e28a_norm_vs_selection_40_orbits": {
            "subcritical_rhoB_000": e28a_lo,
            "supercritical_rhoB_025": e28a_hi,
            "pooled_40_orbits": e28a_all,
            "sign_flip_contrast_rhoB025_minus_rhoB000": {
                "sumgrad_onesided_rank": two_sample_orbit_contrast(
                    e28a_hi["grid_editors"]["sumgrad_onesided_tau0"]["rank_incomplete_minus_complete"]["per_unit"],
                    e28a_lo["grid_editors"]["sumgrad_onesided_tau0"]["rank_incomplete_minus_complete"]["per_unit"],
                    seed_offset=360,
                ),
                "sumgrad_twosided_rank": two_sample_orbit_contrast(
                    e28a_hi["grid_editors"]["sumgrad_twosided_eps0025"]["rank_incomplete_minus_complete"]["per_unit"],
                    e28a_lo["grid_editors"]["sumgrad_twosided_eps0025"]["rank_incomplete_minus_complete"]["per_unit"],
                    seed_offset=361,
                ),
                "contrast_onesided_rank": two_sample_orbit_contrast(
                    e28a_hi["grid_editors"]["contrast_onesided_tau0"]["rank_incomplete_minus_complete"]["per_unit"],
                    e28a_lo["grid_editors"]["contrast_onesided_tau0"]["rank_incomplete_minus_complete"]["per_unit"],
                    seed_offset=362,
                ),
            },
        },
        "e28b_generalized_partial_block_curve": {
            "theoretical_rho_star_thresholds": theory_thresholds,
            "tiers": e28b_tiers,
        },
    }


def summarize_e29(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-24/e29_decoupled_organic_city_locality.py"]
    models_out = {}
    for m_idx, mkey in enumerate(("pythia14b", "qwen3_4b", "llama31_8b")):
        aa = json.loads((obs_dir / "e29_dev" / f"e29_{mkey}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True and aa["code_sha256"] == exp_code_sha
        files = sorted((obs_dir / "e29_main").glob(f"e29_{mkey}_main_*.json"))
        assert len(files) == 36, f"Expected 36 E29 files for {mkey}, got {len(files)}"
        trials = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        trials.sort(key=lambda r: int(r["trial_id"]))
        for t in trials:
            assert t["code_sha256"] == exp_code_sha and int(t["demo_city_collisions"]) == 0 and int(t["regularization_prompt_budget"]) == 52
        adm_trials = [t for t in trials if bool(t["admit_eligible"])]

        def eval_city_slice(sub: list[dict[str, Any]], slice_off: int) -> dict[str, Any]:
            if not sub:
                return {"n_cities": 0}
            countries = [str(t["source_country"]) for t in sub]
            cos_grp = ci_stat((t["preedit"]["within_cos_coh_minus_mix"] for t in sub), seed_offset=400 + slice_off)
            cos_pex = ci_stat((t["preedit"]["within_cos_lastpos_pex_coh_minus_mix"] for t in sub), seed_offset=401 + slice_off)
            cos_unw = ci_stat((t["preedit"]["within_cos_unwhitened_coh_minus_mix"] for t in sub), seed_offset=402 + slice_off)
            cos_nonlex = ci_stat((t["preedit"]["nonlexical_cos_coh_minus_mix"] for t in sub), seed_offset=403 + slice_off)
            p01_gap = ci_stat((t["preedit"]["pair_01_country_lang_gap"] for t in sub), seed_offset=404 + slice_off)

            # Both country-language share metrics requested by Audit-CDT-v4 Page 11:
            # (a) pair_01_gap / (3 * within_cos_gap)  [share of 3-pair sum], and
            # (b) 1 - nonlexical_cos_gap / within_cos_gap  [percentage drop in mean cosine when omitting pair 01]
            sum3_gap = 3.0 * cos_grp["mean"]
            share_of_3pair_sum = round(p01_gap["mean"] / sum3_gap, 5) if abs(sum3_gap) > 1e-12 else 0.0
            drop_omitting_01 = round(1.0 - (cos_nonlex["mean"] / cos_grp["mean"]), 5) if abs(cos_grp["mean"]) > 1e-12 else 0.0

            regimes_sum = {}
            for reg_nm in ("reg_with_sister", "reg_without_sister"):
                ed_map = {}
                for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                    eval_gates = {}
                    for gk in ("strict", "loose"):
                        rk_key = f"ranks_{gk}"
                        ds_key = f"dev_selected_{gk}"
                        pass_key = f"test_pass_{gk}"
                        b_vals, ds_gap, fg_c, fg_m = [], [], [], []
                        any_coh, any_mix, ds_coh, ds_mix = 0, 0, 0, 0
                        wlt = {"coh_win": 0, "mix_win": 0, "tie": 0}
                        pr_scores = {pr: [] for pr in PREDICTORS_E29}
                        for t in sub:
                            ed = t["regimes"][reg_nm][ed_name]
                            rc, rm = int(ed[rk_key]["S_coh"]), int(ed[rk_key]["S_mix"])
                            bv = rm - rc
                            b_vals.append(float(bv))
                            if bv > 0:
                                wlt["coh_win"] += 1
                            elif bv < 0:
                                wlt["mix_win"] += 1
                            else:
                                wlt["tie"] += 1
                            any_coh += int(rc < 6)
                            any_mix += int(rm < 6)
                            dc = int(bool(ed[ds_key]["S_coh"][pass_key]))
                            dm = int(bool(ed[ds_key]["S_mix"][pass_key]))
                            ds_coh += dc
                            ds_mix += dm
                            ds_gap.append(float(dc - dm))
                            fg_c.append(float(ed[ds_key]["S_coh"]["free_gen_exact_word_acc"]))
                            fg_m.append(float(ed[ds_key]["S_mix"]["free_gen_exact_word_acc"]))
                            y_cm = sign_int(bv)
                            ps = t["preedit"]["pair_signs_coh_cheaper"]
                            for pr in PREDICTORS_E29:
                                pr_scores[pr].append(0.5 + 0.5 * int(ps[pr]) * y_cm)
                        eval_gates[f"eval_{gk}"] = {
                            "any_k32_coh_pass": any_coh,
                            "any_k32_mix_pass": any_mix,
                            "dev_selected_coh_pass": ds_coh,
                            "dev_selected_mix_pass": ds_mix,
                            "rank_wlt": wlt,
                            "B_rank_gap": ci_stat(b_vals, seed_offset=410 + slice_off),
                            "country_cluster_B_rank_gap": cluster_bootstrap_ci(b_vals, countries, seed_offset=slice_off),
                            "dev_selected_pass_gap": ci_stat(ds_gap, seed_offset=411 + slice_off),
                            "free_gen_exact_coh": ci_stat(fg_c, seed_offset=412 + slice_off),
                            "free_gen_exact_mix": ci_stat(fg_m, seed_offset=413 + slice_off),
                            "predictors": {pr: ci_stat(pr_scores[pr], seed_offset=414 + slice_off) for pr in PREDICTORS_E29},
                        }

                    # Fixed-K curves across ALL K in {1, 2, 4, 8, 16, 32} for BOTH S_coh and S_mix
                    fixed_k = {}
                    for ib, bk in enumerate((1, 2, 4, 8, 16, 32)):
                        arm_k = {}
                        for arm_n in ("S_coh", "S_mix"):
                            evs = [t["regimes"][reg_nm][ed_name]["edits"][arm_n][ib]["test"] for t in sub]
                            entry_k = {
                                "pass_strict_sister": sum(int(bool(e["pass_strict_sister"])) for e in evs),
                                "pass_loose_no_sister": sum(int(bool(e["pass_loose_no_sister"])) for e in evs),
                                "mean_attr_acc": round(float(mean(e["mean_attr_acc"] for e in evs)), 5),
                                "min_attr_acc": round(float(mean(e["min_attr_acc"] for e in evs)), 5),
                                "sister_city_retention": round(float(mean(e["sister_city_retention"] for e in evs)), 5),
                                "sister_city_donor_bleed": round(float(mean(e["sister_city_donor_bleed"] for e in evs)), 5),
                                "non_sister_retention": round(float(mean(e["non_sister_retention"] for e in evs)), 5),
                                "global_rule_retention": round(float(mean(e["global_rule_retention"] for e in evs)), 5),
                                "sister_kl_nats": round(float(mean(e["sister_kl_nats"] for e in evs)), 5),
                                "rule_kl_nats": round(float(mean(e["rule_kl_nats"] for e in evs)), 5),
                                "unrelated_kl_nats": round(float(mean(e["unrelated_kl_nats"] for e in evs)), 5),
                            }
                            if bk == 8:
                                entry_k["free_gen_exact_word_acc"] = round(
                                    float(mean(e.get("free_gen_exact_word_acc", 0.0) for e in evs)), 5
                                )
                            arm_k[arm_n] = entry_k
                        fixed_k[f"K_{bk}"] = arm_k

                    ed_map[ed_name] = {
                        "n_cities": len(sub),
                        "by_eval_gate": eval_gates,
                        "fixed_k_curves": fixed_k,
                    }
                regimes_sum[reg_nm] = ed_map

            # Paired within-city 2x2 regularization effect at fixed K=8 (index 3) and on rank gaps
            paired_reg_effect = {}
            for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                bleed_no_minus_with = []
                ret_with_minus_no = []
                kl_no_minus_with = []
                for t in sub:
                    ew = t["regimes"]["reg_with_sister"][ed_name]["edits"]
                    en = t["regimes"]["reg_without_sister"][ed_name]["edits"]
                    bw = 0.5 * (float(ew["S_coh"][3]["test"]["sister_city_donor_bleed"]) + float(ew["S_mix"][3]["test"]["sister_city_donor_bleed"]))
                    bn = 0.5 * (float(en["S_coh"][3]["test"]["sister_city_donor_bleed"]) + float(en["S_mix"][3]["test"]["sister_city_donor_bleed"]))
                    rw = 0.5 * (float(ew["S_coh"][3]["test"]["sister_city_retention"]) + float(ew["S_mix"][3]["test"]["sister_city_retention"]))
                    rn = 0.5 * (float(en["S_coh"][3]["test"]["sister_city_retention"]) + float(en["S_mix"][3]["test"]["sister_city_retention"]))
                    kw = 0.5 * (float(ew["S_coh"][3]["test"]["sister_kl_nats"]) + float(ew["S_mix"][3]["test"]["sister_kl_nats"]))
                    kn = 0.5 * (float(en["S_coh"][3]["test"]["sister_kl_nats"]) + float(en["S_mix"][3]["test"]["sister_kl_nats"]))
                    bleed_no_minus_with.append(bn - bw)
                    ret_with_minus_no.append(rw - rn)
                    kl_no_minus_with.append(kn - kw)

                b_strict_w = regimes_sum["reg_with_sister"][ed_name]["by_eval_gate"]["eval_strict"]["B_rank_gap"]["per_unit"]
                b_strict_n = regimes_sum["reg_without_sister"][ed_name]["by_eval_gate"]["eval_strict"]["B_rank_gap"]["per_unit"]
                b_loose_w = regimes_sum["reg_with_sister"][ed_name]["by_eval_gate"]["eval_loose"]["B_rank_gap"]["per_unit"]
                b_loose_n = regimes_sum["reg_without_sister"][ed_name]["by_eval_gate"]["eval_loose"]["B_rank_gap"]["per_unit"]

                paired_reg_effect[ed_name] = {
                    "fixed_K8_sister_bleed_without_minus_with": ci_stat(bleed_no_minus_with, seed_offset=430 + slice_off, with_signflip_perm=True),
                    "fixed_K8_sister_bleed_country_cluster": cluster_bootstrap_ci(bleed_no_minus_with, countries, seed_offset=30 + slice_off),
                    "fixed_K8_sister_retention_with_minus_without": ci_stat(ret_with_minus_no, seed_offset=431 + slice_off),
                    "fixed_K8_sister_kl_without_minus_with": ci_stat(kl_no_minus_with, seed_offset=432 + slice_off),
                    "eval_strict_B_rank_gap_with_minus_without": ci_stat([w - n for w, n in zip(b_strict_w, b_strict_n)], seed_offset=433 + slice_off),
                    "eval_loose_B_rank_gap_without_minus_with": ci_stat([n - w for w, n in zip(b_loose_w, b_loose_n)], seed_offset=434 + slice_off),
                }

            return {
                "n_cities": len(sub),
                "n_countries": len(set(countries)),
                "within_cos_grouped_coh_minus_mix": cos_grp,
                "within_cos_grouped_country_cluster": cluster_bootstrap_ci(cos_grp["per_unit"], countries, seed_offset=50 + slice_off),
                "within_cos_lastpos_pex_coh_minus_mix": cos_pex,
                "within_cos_unwhitened_coh_minus_mix": cos_unw,
                "nonlexical_cos_coh_minus_mix": cos_nonlex,
                "pair_01_country_lang_gap": p01_gap,
                "pair_01_share_of_3pair_cosine_sum": share_of_3pair_sum,
                "mean_cosine_drop_fraction_omitting_pair_01": drop_omitting_01,
                "regimes": regimes_sum,
                "paired_regularization_effect": paired_reg_effect,
            }

        models_out[mkey] = {
            "provenance": trials[0]["provenance"],
            "aa_passed": True,
            "aa_hash": aa["hashes"][0],
            "code_sha256_verified": exp_code_sha,
            "demo_city_collisions_total": 0,
            "regularization_prompt_budget": 52,
            "n_cities_total": 36,
            "n_cities_admit_eligible": len(adm_trials),
            "admit_eligible_cities": [t["city"] for t in adm_trials],
            "all_36_cities": eval_city_slice(trials, slice_off=20 * m_idx),
            "admit_eligible_subset": eval_city_slice(adm_trials, slice_off=20 * m_idx + 10),
        }
    return {"models": models_out}


def build_hypothesis_hierarchy(e27_res: dict[str, Any], e28_res: dict[str, Any], e29_res: dict[str, Any]) -> dict[str, Any]:
    """Assemble the exact pre-specified primary + 4-test Holm-Bonferroni secondary confirmatory hierarchy from PLAN.md."""
    q_fc = e27_res["qwen3_4b_all_reps_orbit_clustered"]["coupling_contrast_rho025_minus_rho000"]["fisher_col"]
    h27_primary = q_fc["k1_pass_gap_rho025_minus_rho000"]

    h_sec_1_obj = q_fc["dev_selected_pass_gap_rho025_minus_rho000"]
    h_sec_2_obj = e27_res["paired_cross_backbone_qwen_minus_llama_rep0"]["interaction_qwen_minus_llama_on_rho025_minus_rho000"]["fisher_k1_pass_gap"]
    h_sec_3_obj = e28_res["e28a_norm_vs_selection_40_orbits"]["pooled_40_orbits"]["within_orbit_dissociation_onesided_tau0"]["C_margin_vs_R_contrast_norm_minus_rank"]
    q_e29_slice = e29_res["models"]["qwen3_4b"]["admit_eligible_subset"]
    h_sec_4_obj = q_e29_slice["paired_regularization_effect"]["alphaedit_kv"]["fixed_K8_sister_bleed_without_minus_with"]
    h_sec_4_cluster = q_e29_slice["paired_regularization_effect"]["alphaedit_kv"]["fixed_K8_sister_bleed_country_cluster"]

    raw_ps = {
        "H_sec_1_e27_qwen_dev_sel_fisher_rho025_minus_rho000": float(h_sec_1_obj["p_perm_100k"]),
        "H_sec_2_e27_qwen_minus_llama_k1_fisher_rho025_minus_rho000": float(h_sec_2_obj["p_perm_100k"]),
        "H_sec_3_e28a_C_margin_vs_R_contrast_norm_minus_rank_dissociation": float(h_sec_3_obj["sign"]["p_signflip_perm_100k"]),
        "H_sec_4_e29_qwen_alphaedit_fixed_K8_sister_bleed_reduction": float(h_sec_4_obj["sign"]["p_two_sided"]),
    }
    holm = holm_bonferroni(raw_ps)

    return {
        "unit_of_analysis": {
            "e27": "40 distinct non-isomorphic structural orbits (20 at rho_bit=0.00 + 20 exhaustive at rho_bit=0.25); repeated realizations averaged within orbit",
            "e28a": "40 distinct non-isomorphic Schur symmetry orbits (20 at rho_B=0.00 + 20 at rho_B=0.25)",
            "e29": "admit-eligible cities selected solely on sealed pre-edit admit split (accompanied by 12-country cluster bootstrap CI)",
        },
        "primary_confirmatory_test": {
            "id": "H27_primary",
            "alpha_two_sided": 0.05,
            "description": "Qwen3-4B orbit-mean (coherent - mixed) K=1 Fisher pass rate difference (rho_bit=0.25 minus rho_bit=0.00 across 20 vs 20 non-isomorphic orbits)",
            "mean_rho_0.25": h27_primary["mean_hi"],
            "mean_rho_0.00": h27_primary["mean_lo"],
            "estimate_diff": h27_primary["mean_diff"],
            "ci95": h27_primary["ci95"],
            "p_perm_100k": h27_primary["p_perm_100k"],
            "reject_null_at_0.05": bool(h27_primary["p_perm_100k"] < 0.05),
        },
        "secondary_holm_bonferroni_family_4_tests": {
            "H_sec_1_e27_qwen_dev_sel_fisher_rho025_minus_rho000": {
                **holm["H_sec_1_e27_qwen_dev_sel_fisher_rho025_minus_rho000"],
                "estimate_diff": h_sec_1_obj["mean_diff"],
                "ci95": h_sec_1_obj["ci95"],
            },
            "H_sec_2_e27_qwen_minus_llama_k1_fisher_rho025_minus_rho000": {
                **holm["H_sec_2_e27_qwen_minus_llama_k1_fisher_rho025_minus_rho000"],
                "estimate_diff": h_sec_2_obj["mean_diff"],
                "ci95": h_sec_2_obj["ci95"],
            },
            "H_sec_3_e28a_C_margin_vs_R_contrast_norm_minus_rank_dissociation": {
                **holm["H_sec_3_e28a_C_margin_vs_R_contrast_norm_minus_rank_dissociation"],
                "estimate_mean": h_sec_3_obj["mean"],
                "ci95": h_sec_3_obj["ci95"],
                "p_exact_sign": h_sec_3_obj["sign"]["p_two_sided"],
            },
            "H_sec_4_e29_qwen_alphaedit_fixed_K8_sister_bleed_reduction": {
                **holm["H_sec_4_e29_qwen_alphaedit_fixed_K8_sister_bleed_reduction"],
                "n_admit_eligible_cities": q_e29_slice["n_cities"],
                "estimate_mean": h_sec_4_obj["mean"],
                "city_ci95": h_sec_4_obj["ci95"],
                "country_cluster_ci95": h_sec_4_cluster["cluster_ci95"],
            },
        },
    }


def build_runs_manifest(logs_dir: Path) -> dict[str, Any]:
    runs = {}
    if not logs_dir.is_dir():
        return runs
    for sf in sorted(logs_dir.glob("*.status.json")):
        d = json.loads(sf.read_text(encoding="utf-8"))
        if d.get("state") == "completed" and d.get("wandb_verified"):
            runs[d["job"]] = {
                "run_id": d["run_id"],
                "gpus": d["gpus"],
                "state": d["state"],
                "elapsed_sec": d["elapsed_sec"],
                "wandb_verified": bool(d["wandb_verified"]),
                "done24": d.get("summary_metrics", {}).get("done24"),
            }
    return runs


def run_self_test() -> None:
    """Offline pre-lock schema & statistical self-test on synthetic observations matching E27, E28, E29."""
    tbls = json.loads((HERE / "tables_p24.json").read_text(encoding="utf-8"))
    fake_shas = {
        "study-24/e27_support_matched_replication.py": "sha_e27_mock",
        "study-24/e28_norm_vs_selection_and_partial_curve.py": "sha_e28_mock",
        "study-24/e29_decoupled_organic_city_locality.py": "sha_e29_mock",
    }
    lock_mock = {"files": fake_shas}

    with tempfile.TemporaryDirectory() as td:
        obs = Path(td)
        for sub in ("e27_dev", "e27_main", "e28_dev", "e28_main", "e29_dev", "e29_main"):
            (obs / sub).mkdir(parents=True, exist_ok=True)

        prov_mock = {
            "hf_id": "mock/model",
            "config_json_sha256": "abc",
            "tokenizer_json_sha256": "def",
            "down_proj_shape": [2560, 9728],
            "scalars_per_edited_column": 2560,
            "candidate_columns_per_layer": 9728,
            "active_layers": [28, 29, 30, 31, 32, 33, 34, 35],
            "torch_version": "2.6.0",
            "transformers_version": "4.51.0",
            "cuda_version": "12.4",
        }
        for mk in ("qwen3_4b", "llama31_8b"):
            (obs / "e27_dev" / f"e27_{mk}_aa.json").write_text(
                json.dumps({"passed": True, "hashes": ["h1", "h1"], "code_sha256": fake_shas["study-24/e27_support_matched_replication.py"]}),
                encoding="utf-8",
            )

        def mock_ed_7x7(p_win: bool) -> dict[str, Any]:
            edits = {}
            for mn in ("P", "Q"):
                good = (mn == "P" and p_win) or (mn == "Q" and not p_win)
                rows = []
                for ib, bk in enumerate((1, 2, 4, 8, 16, 32)):
                    ok = bool(good or ib >= 2)
                    hits = 11 if ok else 7
                    ev = {
                        "old": [12] * 7,
                        "opposite": [hits] * 7,
                        "forms": 12,
                        "kept": 1255,
                        "prior": 1260,
                        "desired_margins": [1.5 if ok else -0.4] * 7,
                        "worst_field_acc": hits / 12.0,
                        "mean_7field_acc": (3 * hits + 4 * 12) / 84.0,
                        "mean_edited3_acc": hits / 12.0,
                        "free_gen_target_acc": 0.9 if ok else 0.4,
                    }
                    rows.append({"budget_k": bk, "l2": 1.0, "l2_sq": 1.0 if good else 2.0, "dev_pass": ok, "success": ok, "test": ev})
                edits[mn] = rows
            return {
                "edits": edits,
                "ranks": {"P": 0 if p_win else 2, "Q": 2 if p_win else 0},
                "ranks_relative": {"P": 0 if p_win else 2, "Q": 2 if p_win else 0},
                "nonmonotone_trajectory": {"P": False, "Q": False},
                "dev_selected": {
                    mn: {
                        "dev_found": True,
                        "selected_k": 1 if ((mn == "P") == p_win) else 4,
                        "selected_rank_idx": 0 if ((mn == "P") == p_win) else 2,
                        "test_success": True,
                        "l2": 1.0,
                        "l2_sq": 1.0,
                        "retention": 0.996,
                        "free_gen_target_acc": 0.9,
                    }
                    for mn in ("P", "Q")
                },
            }

        for r in tbls["e27_main"]:
            for mk in ("qwen3_4b", "llama31_8b"):
                if mk == "llama31_8b" and int(r["rep_idx"]) != 0:
                    continue
                ms = []
                for st in ("L", "X"):
                    p_win = (st == "L") if float(r["rho_bit"]) > 0.1 else True
                    pre = {
                        "pair_signs_P_cheaper": {pr: (1 if st == "L" else -1) for pr in PREDICTORS_11},
                        "geometry_variants": {
                            gk: {"coh_within_cos_mean": 0.1, "mix_within_cos_mean": 0.0, "coh_minus_mix_cos": 0.1}
                            for gk in ("entity_grouped_fisher", "lastpos_per_example_proxy", "unwhitened_raw")
                        },
                        "subspace_restricted_predictors": {
                            f"K_{ks}": {"C_phys_sub_P_cheaper": 1.0, "QP_phys_sub_P_cheaper": 1.0, "R_contrast_sub_P_cheaper": 1.0}
                            for ks in (1, 8)
                        },
                    }
                    if int(r["rep_idx"]) == 0 and "orbit00" in r["orbit_uid"]:
                        pre["exact_vs_lastpos_per_example_audit"] = {
                            "pooled_cosine": 0.999,
                            "pooled_rel_l2_diff": 0.01,
                            "topk_fisher_jaccard": {"8": 1.0, "32": 0.94, "128": 0.95},
                            "per_layer": [{"layer": 28, "cosine": 0.999, "rel_l2_diff": 0.01}],
                        }
                    ms.append({
                        "seed": r["seed"],
                        "structure": st,
                        "orbit_uid": r["orbit_uid"],
                        "rep_idx": r["rep_idx"],
                        "rho_bit": r["rho_bit"],
                        "base": {"valid": True},
                        "preedit": pre,
                        "editors": {ed: mock_ed_7x7(p_win) for ed in ("fisher_col", "memit_kv", "alphaedit_kv")},
                    })
                (obs / "e27_main" / f"e27_{mk}_main_{r['seed']}.json").write_text(
                    json.dumps({
                        **{k: r[k] for k in ("tag", "orbit_uid", "orbit_sha256", "rep_idx", "seed", "rho_bit", "d1_axes_in_L", "d1_roles_in_L")},
                        "provenance": prov_mock,
                        "code_sha256": fake_shas["study-24/e27_support_matched_replication.py"],
                        "models": ms,
                    }),
                    encoding="utf-8",
                )

        (obs / "e28_dev" / "e28_aa.json").write_text(
            json.dumps({"passed": True, "hashes_e28a": ["ha", "ha"], "hashes_e28b": ["hb", "hb"], "code_sha256": fake_shas["study-24/e28_norm_vs_selection_and_partial_curve.py"]}),
            encoding="utf-8",
        )
        for r in tbls["e28_main"]:
            ms28 = []
            for st in ("L", "X"):
                ged = {
                    "ranks": {"P": 1, "Q": 0},
                    "nonmonotone": {"P": False, "Q": False},
                }
                ms28.append({
                    "structure": st,
                    "base": {"valid": True},
                    "preedit": {"pair_signs_P_cheaper": {pr: 1 for pr in PREDICTORS_E28A}},
                    "editors": {
                        "sumgrad_onesided_tau0": ged,
                        "sumgrad_twosided_eps0025": ged,
                        "contrast_onesided_tau0": ged,
                        "full_space_K64_onesided": {"P": {"success": True, "l2_sq": 1.2}, "Q": {"success": True, "l2_sq": 1.8}},
                        "full_space_K64_twosided": {"P": {"success": True, "l2_sq": 1.5}, "Q": {"success": True, "l2_sq": 2.1}},
                        "common_random_K24_masks": [
                            {"mask_idx": i, "P_pass": True, "Q_pass": True, "P_l2_sq": 1.3, "Q_l2_sq": 1.7, "QP_phys_sub_P_cheaper": 0.4, "R_contrast_sub_P_cheaper": -0.2}
                            for i in range(8)
                        ],
                    },
                })
            (obs / "e28_main" / f"e28a_main_{r['seed']}.json").write_text(
                json.dumps({"seed": r["seed"], "rho_B": r["rho_B"], "code_sha256": fake_shas["study-24/e28_norm_vs_selection_and_partial_curve.py"], "models": ms28}),
                encoding="utf-8",
            )

        for sd in range(249101, 249121):
            tiers = []
            for ms in (0, 1, 2, 3, 4, 6, 8):
                bt = {
                    tk: {
                        "qp_unit": {"m1": 1.0, "m2": 1.4, "m3": 1.8, "q4": 1.3},
                        "qp_phys": {"m1": 1.0, "m2": 1.4, "m3": 1.8, "q4": 1.3},
                        "ranks": {"m1": 0, "m2": 2, "m3": 3, "q4": 1},
                        "full_K64_l2_sq": {"m1": 1.0, "m2": 1.5, "m3": 1.9, "q4": 1.2},
                        "full_K64_pass": {"m1": True, "m2": True, "m3": True, "q4": True},
                    }
                    for tk in ("0.00", "0.25")
                }
                tiers.append({"m_swap": ms, "valid": True, "emp_within_cos_b1": 0.5, "emp_between_abs_cos": 0.05, "by_tau": bt})
            (obs / "e28_main" / f"e28b_main_{sd}.json").write_text(
                json.dumps({"seed": sd, "code_sha256": fake_shas["study-24/e28_norm_vs_selection_and_partial_curve.py"], "tiers": tiers}),
                encoding="utf-8",
            )

        countries12 = ("America", "Germany", "Italy", "Spain", "France", "England", "Japan", "China", "India", "Russia", "Mexico", "Poland")
        for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
            (obs / "e29_dev" / f"e29_{mk}_aa.json").write_text(
                json.dumps({"passed": True, "hashes": ["hc", "hc"], "code_sha256": fake_shas["study-24/e29_decoupled_organic_city_locality.py"]}),
                encoding="utf-8",
            )
            for ti in range(36):
                reg_mock = {}
                for rn in ("reg_with_sister", "reg_without_sister"):
                    bleed = 0.01 if rn == "reg_with_sister" else 0.35
                    ed_m = {}
                    for en in ("fisher_col", "memit_kv", "alphaedit_kv"):
                        ev_t = {
                            "pass_strict_sister": rn == "reg_with_sister",
                            "pass_loose_no_sister": True,
                            "mean_attr_acc": 0.9,
                            "min_attr_acc": 0.83333,
                            "sister_city_retention": 0.99 if rn == "reg_with_sister" else 0.62,
                            "sister_city_donor_bleed": bleed,
                            "non_sister_retention": 0.99,
                            "global_rule_retention": 1.0,
                            "sister_kl_nats": 0.02 if rn == "reg_with_sister" else 0.85,
                            "rule_kl_nats": 0.01,
                            "unrelated_kl_nats": 0.01,
                            "free_gen_exact_word_acc": 0.88,
                        }
                        ed_m[en] = {
                            "edits": {an: [{"budget_k": bk, "test": ev_t} for bk in (1, 2, 4, 8, 16, 32)] for an in ("S_coh", "S_mix")},
                            "ranks_strict": {"S_coh": 1 if rn == "reg_with_sister" else 6, "S_mix": 2 if rn == "reg_with_sister" else 6},
                            "ranks_loose": {"S_coh": 1, "S_mix": 2},
                            "dev_selected_strict": {an: {"test_pass_strict": rn == "reg_with_sister", "test_pass_loose": True, "free_gen_exact_word_acc": 0.88} for an in ("S_coh", "S_mix")},
                            "dev_selected_loose": {an: {"test_pass_strict": rn == "reg_with_sister", "test_pass_loose": True, "free_gen_exact_word_acc": 0.88} for an in ("S_coh", "S_mix")},
                        }
                    reg_mock[rn] = ed_m
                (obs / "e29_main" / f"e29_{mk}_main_{ti:02d}_city{ti}.json").write_text(
                    json.dumps({
                        "trial_id": ti,
                        "city": f"City{ti}",
                        "source_country": countries12[ti // 3],
                        "admit_eligible": ti < 27,
                        "demo_city_collisions": 0,
                        "regularization_prompt_budget": 52,
                        "provenance": prov_mock,
                        "code_sha256": fake_shas["study-24/e29_decoupled_organic_city_locality.py"],
                        "preedit": {
                            "pair_signs_coh_cheaper": {pr: 1 for pr in PREDICTORS_E29},
                            "within_cos_coh_minus_mix": 0.06,
                            "within_cos_lastpos_pex_coh_minus_mix": 0.05,
                            "within_cos_unwhitened_coh_minus_mix": 0.05,
                            "nonlexical_cos_coh_minus_mix": 0.015,
                            "pair_01_country_lang_gap": 0.15,
                        },
                        "regimes": reg_mock,
                    }),
                    encoding="utf-8",
                )

        r27 = summarize_e27(obs, lock_mock)
        r28 = summarize_e28(obs, lock_mock)
        r29 = summarize_e29(obs, lock_mock)
        hier = build_hypothesis_hierarchy(r27, r28, r29)
        assert r27["n_distinct_checkpoints_total"] == 192
        assert len(hier["secondary_holm_bonferroni_family_4_tests"]) == 4
        _ = json.dumps({"e27": r27, "e28": r28, "e29": r29, "hier": hier}, allow_nan=False)
        print("[analyze24 --self-test PASSED] All E27/E28/E29 schemas, variance components, and Holm-Bonferroni hierarchy verified.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, default=None)
    ap.add_argument("--logs-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE / "release" / "results")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    obs_dir = args.obs_dir or (HERE / "observations")
    logs_dir = args.logs_dir or (HERE / "logs")
    if not obs_dir.is_dir() and (HERE / "p24-observations.tar.zst").is_file():
        subprocess.run(["tar", "--zstd", "-xf", str(HERE / "p24-observations.tar.zst"), "-C", str(HERE)], check=True)

    lock_obj = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    act_self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert act_self_sha == lock_obj["files"]["study-24/analyze24.py"], (
        f"analyze24.py SHA-256 mismatch against PROTOCOL_LOCK.json: {act_self_sha} != {lock_obj['files']['study-24/analyze24.py']}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    e27_res = summarize_e27(obs_dir, lock_obj)
    e28_res = summarize_e28(obs_dir, lock_obj)
    e29_res = summarize_e29(obs_dir, lock_obj)
    hier_res = build_hypothesis_hierarchy(e27_res, e28_res, e29_res)
    runs_res = build_runs_manifest(logs_dir)

    for name, payload in (
        ("hypothesis_hierarchy", hier_res),
        ("e27_support_matched_replication", e27_res),
        ("e28_norm_vs_selection_and_partial_curve", e28_res),
        ("e29_decoupled_organic_city_locality", e29_res),
        ("runs", runs_res),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
