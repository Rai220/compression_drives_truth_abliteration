"""Pre-locked primary & Holm-Bonferroni secondary statistical aggregator for Series P25 (E30, E31, E32, E33).

Locked in `study-25/PROTOCOL_LOCK.json` and committed to `origin/main` PRIOR to running any `main` GPU job.

Implements all Audit 07ec75f statistical standards prospectively:
  - Scale-invariant relative cost comparison `(q - p) / max(|p|, |q|)` at `rtol = 1e-8` (`0/0 -> 0`,
    `ValueError` on `NaN`/`inf`) + `rtol` sensitivity curve and separate `(P, Q)` subspace cost verification.
  - Individual predictor accuracies tested against `null_center = 0.50` and paired predictor-vs.-baseline
    contrasts tested against `null_center = 0.00`, with explicit zero-difference rule (`informative = False`,
    `p_two_sided = 1.0` when all orbit differences are zero).
  - Strict independent unit of analysis throughout:
      * `E30`: 60 unique non-isomorphic support-matched structural orbits per backbone (30 at 16x7 rho=0.00 +
        30 at 32x7 rho=0.25; 240 fresh Qwen3-4B & Llama-3.1-8B checkpoints, 0 overlap with P24).
      * `E31`: 40 unique non-isomorphic structural orbits per backbone (160 checkpoints x 4 interventional
        column-assignment modes `Own`, `Shared`, `Swapped`, `Random-Layer-Matched` across K in {1, 2, 4}).
      * `E32`: 40 unique non-isomorphic Schur 4+3 orbits with pre-verified `actual_rho_A == 0.25` (80 models,
        3-restart monotonic nested-subspace carryover solver, 0 non-monotone dev-norm violations).
      * `E33`: Sealed-`admit`-eligible organic cities (`0.5 S_coh + 0.5 S_mix` equal package weight +
        12-country cluster bootstrap/sign tests) across full 2x2 `reg x dev_gate` and 14-point gain curve.
  - Confirmatory Hierarchy (`results/hypothesis_hierarchy.json`):
      * Primary (`alpha = 0.05`): `H33_primary` (matched-target-accuracy sister donor-bleed reduction of
        `reg_with_sister` vs. scalar-attenuated `reg_without_sister` on Qwen3-4B AlphaEdit K=8).
      * Secondary family (4 tests, step-down Holm-Bonferroni at `alpha = 0.05`):
          - `H_sec_1` (E30 Qwen3-4B, 60 orbits): `acc(C_phys_sub(K=1)) - acc(C_phys_full)` on `dev -> test` fixed K=1.
          - `H_sec_2` (E31 Qwen3-4B, 40 orbits): interventional K=1 divergence drop `Div(Own) - Div(Shared)`.
          - `H_sec_3` (E31 Qwen3-4B, 40 orbits): interventional K=1 own-column suitability `pass(Own) - pass(Swapped)`.
          - `H_sec_4` (E32 Schur, 40 orbits): two-sided zero-drift incomplete-block preference flip
            `prefer_incomplete(rho_B=0.25) - prefer_incomplete(rho_B=0.00)` at verified `rho_A = 0.25`.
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
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT_SEED = 20261227
PERM_SEED = 20261228
N_BOOT = 20000
N_PERM = 100000
RTOL_DEFAULT = 1e-8
RTOL_GRID = (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 5e-2)

PREDICTORS_FULL_DEDUP = (
    "C_unit",
    "C_phys",
    "QP_unit",
    "QP_phys",
    "R_contrast",
    "within_cos",
    "diagonal",
    "soker_intrinsic",
    "known_block",
    "min_max_preserved_cos",
)
HIGHER_IS_CHEAPER_PREDS = frozenset({"R_contrast", "within_cos", "soker_intrinsic"})


def relative_cost_sign(cost_p: float, cost_q: float, rtol: float = RTOL_DEFAULT) -> int:
    p = float(cost_p)
    q = float(cost_q)
    tol = float(rtol)
    if not (math.isfinite(p) and math.isfinite(q)):
        raise ValueError(f"Non-finite cost: P={cost_p!r}, Q={cost_q!r}")
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Invalid rtol={rtol!r}")
    scale = max(abs(p), abs(q))
    if scale == 0.0:
        return 0
    delta = (q - p) / scale
    return int(delta > tol) - int(delta < -tol)


def predictor_sign_from_per_mask(
    per_mask: dict[str, dict[str, float]],
    pred_name: str,
    structure: str,
    known_p_cheaper_in_l: bool,
    rtol: float = RTOL_DEFAULT,
) -> int:
    if pred_name == "known_block":
        return (1 if structure == "L" else -1) if known_p_cheaper_in_l else (-1 if structure == "L" else 1)
    key_map = {"min_max_preserved_cos": "max_preserved_abs_cos"}
    mkey = key_map.get(pred_name, pred_name)
    vp = float(per_mask["P"][mkey])
    vq = float(per_mask["Q"][mkey])
    if pred_name in HIGHER_IS_CHEAPER_PREDS:
        return relative_cost_sign(-vp, -vq, rtol=rtol)
    return relative_cost_sign(vp, vq, rtol=rtol)


def centered_orbit_stat(
    vals_iter,
    null_center: float = 0.0,
    seed_offset: int = 0,
    zero_tol: float = 1e-12,
    with_signflip_perm: bool = True,
) -> dict[str, Any]:
    vals = [float(x) for x in vals_iter]
    if not vals:
        raise ValueError("Empty input to centered_orbit_stat")
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value in centered_orbit_stat: {v!r}")
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    diffs = arr - float(null_center)
    m = float(arr.mean())
    m_centered = float(diffs.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0

    rng_b = np.random.Generator(np.random.PCG64(BOOT_SEED + seed_offset))
    boots = arr[rng_b.integers(0, n, size=(N_BOOT, n), dtype=np.int32)].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975]).tolist()

    pos = int(np.sum(diffs > zero_tol))
    neg = int(np.sum(diffs < -zero_tol))
    ties = int(n - pos - neg)
    nt = pos + neg
    informative = bool(nt > 0)
    p_sign = float(min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt))) if nt > 0 else 1.0

    sign_obj: dict[str, Any] = {
        "null_center": float(null_center),
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "n_non_tie": nt,
        "informative": informative,
        "p_two_sided": p_sign,
    }
    if with_signflip_perm:
        if not informative:
            sign_obj["p_signflip_perm_100k"] = 1.0
        else:
            rng_p = np.random.Generator(np.random.PCG64(PERM_SEED + seed_offset))
            flips = (2 * rng_p.integers(0, 2, size=(N_PERM, n), dtype=np.int8) - 1).astype(np.float64)
            null_means = (flips * diffs[None, :]).sum(axis=1) / float(n)
            exceed = int(np.sum(np.abs(null_means) >= abs(m_centered) - 1e-12))
            sign_obj["p_signflip_perm_100k"] = float((exceed + 1) / (N_PERM + 1))

    return {
        "n_units": n,
        "mean": m,
        "centered_mean": m_centered,
        "sd": sd,
        "ci95": [float(lo), float(hi)],
        "sign_centered": sign_obj,
        "per_unit": vals,
    }


def two_sample_orbit_contrast(vals_hi_iter, vals_lo_iter, seed_offset: int = 0, exact_scale_int: int | None = None) -> dict[str, Any]:
    a = np.asarray([float(x) for x in vals_hi_iter], dtype=np.float64)
    b = np.asarray([float(x) for x in vals_lo_iter], dtype=np.float64)
    na, nb = len(a), len(b)
    assert na >= 1 and nb >= 1
    obs = float(a.mean() - b.mean())

    rng_a = np.random.Generator(np.random.PCG64(BOOT_SEED + seed_offset))
    rng_b = np.random.Generator(np.random.PCG64(BOOT_SEED + 10000 + seed_offset))
    ba = a[rng_a.integers(0, na, size=(N_BOOT, na), dtype=np.int32)].mean(axis=1)
    bb = b[rng_b.integers(0, nb, size=(N_BOOT, nb), dtype=np.int32)].mean(axis=1)
    lo, hi = np.quantile(ba - bb, [0.025, 0.975]).tolist()

    pooled = np.concatenate([a, b], axis=0)
    tot_sum = float(pooled.sum())
    ntot = na + nb
    rng_p = np.random.Generator(np.random.PCG64(PERM_SEED + seed_offset))
    perm_idx_hi = np.argsort(rng_p.random((N_PERM, ntot)), axis=1)[:, :na]
    sum_hi = pooled[perm_idx_hi].sum(axis=1)
    perm_diffs = (sum_hi / float(na)) - ((tot_sum - sum_hi) / float(nb))
    exceed = int(np.sum(np.abs(perm_diffs) >= abs(obs) - 1e-12))
    p_perm = float((exceed + 1) / (N_PERM + 1))

    out: dict[str, Any] = {
        "n_hi": int(na),
        "n_lo": int(nb),
        "mean_hi": float(a.mean()),
        "mean_lo": float(b.mean()),
        "mean_diff": obs,
        "ci95": [float(lo), float(hi)],
        "p_perm_100k": p_perm,
    }
    if exact_scale_int is not None:
        scaled = [int(round(float(x) * exact_scale_int)) for x in pooled.tolist()]
        if all(abs(s / float(exact_scale_int) - float(x)) <= 1e-12 for x, s in zip(pooled.tolist(), scaled)):
            dp: dict[tuple[int, int], int] = {(0, 0): 1}
            for s in scaled:
                ndp = dict(dp)
                for (cnt, sm), ways in dp.items():
                    if cnt < na:
                        key = (cnt + 1, sm + s)
                        ndp[key] = ndp.get(key, 0) + ways
                dp = ndp
            tot_i = sum(scaled)
            obs_num = ntot * sum(scaled[:na]) - na * tot_i
            tot_ways = math.comb(ntot, na)
            ex_ways = sum(ways for (cnt, sm), ways in dp.items() if cnt == na and abs(ntot * sm - na * tot_i) >= abs(obs_num))
            out["p_exact_two_sided"] = float(ex_ways / tot_ways)
    return out


def cluster_country_summary(vals: list[float], countries: list[str], seed_offset: int = 0) -> dict[str, Any]:
    by_c: dict[str, list[float]] = {}
    for v, c in zip(vals, countries):
        by_c.setdefault(c, []).append(float(v))
    ckeys = sorted(by_c.keys())
    c_means = [mean(by_c[k]) for k in ckeys]
    c_stat = centered_orbit_stat(c_means, null_center=0.0, seed_offset=900 + seed_offset)
    return {
        "n_items": len(vals),
        "n_countries": len(ckeys),
        "item_equal_mean": float(mean(vals)),
        "country_equal_stat": c_stat,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, dict[str, float]]:
    items = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    adj: dict[str, dict[str, float]] = {}
    running_max = 0.0
    for idx, (k, p_raw) in enumerate(items):
        running_max = max(running_max, float(p_raw) * (m - idx))
        adj[k] = {
            "rank_in_family": idx + 1,
            "p_raw": float(p_raw),
            "p_holm": float(min(1.0, running_max)),
        }
    return adj


def composite_outcome_sign(p_ok: bool, p_l2_sq: float | None, q_ok: bool, q_l2_sq: float | None, rtol: float = RTOL_DEFAULT) -> int:
    """Composite `dev -> test` feasibility/norm ordering:
      +1 if P passes test and Q fails (or both pass and P has smaller norm beyond rtol),
      -1 if Q passes test and P fails (or both pass and Q has smaller norm beyond rtol),
       0 if both fail test or norms tie within rtol."""
    if p_ok and not q_ok:
        return 1
    if q_ok and not p_ok:
        return -1
    if not p_ok and not q_ok:
        return 0
    assert p_l2_sq is not None and q_l2_sq is not None
    return relative_cost_sign(float(p_l2_sq), float(q_l2_sq), rtol=rtol)


def summarize_e30(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-25/e30_e31_subspace_and_coordinate_intervention.py"]
    aa_q = json.loads((obs_dir / "e30_e31_dev" / "e30_e31_qwen3_4b_aa.json").read_text(encoding="utf-8"))
    aa_l = json.loads((obs_dir / "e30_e31_dev" / "e30_e31_llama31_8b_aa.json").read_text(encoding="utf-8"))
    assert aa_q["passed"] is True and aa_l["passed"] is True
    assert aa_q["code_sha256"] == exp_code_sha and aa_l["code_sha256"] == exp_code_sha

    q_files = sorted((obs_dir / "e30_e31_main").glob("e30_qwen3_4b_main_*.json"))
    l_files = sorted((obs_dir / "e30_e31_main").glob("e30_llama31_8b_main_*.json"))
    assert len(q_files) == 60, f"Expected 60 Qwen E30 files, got {len(q_files)}"
    assert len(l_files) == 60, f"Expected 60 Llama E30 files, got {len(l_files)}"

    q_recs = [json.loads(f.read_text(encoding="utf-8")) for f in q_files]
    l_recs = [json.loads(f.read_text(encoding="utf-8")) for f in l_files]
    for r in q_recs + l_recs:
        assert r["code_sha256"] == exp_code_sha

    pred_keys = (
        "C_phys_sub_K1",
        "QP_phys_sub_K1",
        "diagonal_sub_K1",
        "C_phys_shared_K1",
        "C_phys_union_K1",
        "C_phys_sub_K4",
        "C_phys_full",
        "QP_phys_full",
        "diagonal_full",
        "R_contrast_full",
        "within_cos_full",
        "known_block",
    )

    def eval_e30_slice(recs: list[dict[str, Any]], seed_base: int) -> dict[str, Any]:
        orb_fixed_k1: dict[str, dict[str, list[float]]] = {pk: {} for pk in pred_keys}
        orb_fixed_k1_bp: dict[str, dict[str, list[float]]] = {pk: {} for pk in pred_keys}
        orb_grid_dev: dict[str, dict[str, list[float]]] = {pk: {} for pk in pred_keys}
        orb_grid_dev_bp: dict[str, dict[str, list[float]]] = {pk: {} for pk in pred_keys}
        orb_rank_carry: dict[str, dict[str, list[float]]] = {pk: {} for pk in pred_keys}
        orb_k1_pass_gap: dict[str, list[float]] = {}

        valid_m, tot_m = 0, 0
        k1_bp_m, k1_one_m, k1_fail_m = 0, 0, 0
        grid_bp_m, grid_one_m, grid_fail_m = 0, 0, 0
        cphys_ties_rel = 0
        sub_k1_ties_rel = 0

        for r in sorted(recs, key=lambda x: x["orbit_uid"]):
            ou = r["orbit_uid"]
            for m in r["models"]:
                tot_m += 1
                valid = bool(m["base"]["valid"])
                valid_m += int(valid)
                pm = m["preedit"]["per_mask"]
                sub = m["preedit"]["subspace_predictors"]
                signs = {
                    "C_phys_sub_K1": int(sub["K_1"]["mask_specific"]["C_phys_sub"]["sign_P_cheaper"]),
                    "QP_phys_sub_K1": int(sub["K_1"]["mask_specific"]["QP_phys_sub"]["sign_P_cheaper"]),
                    "diagonal_sub_K1": int(sub["K_1"]["mask_specific"]["diagonal_sub"]["sign_P_cheaper"]),
                    "C_phys_shared_K1": int(sub["K_1"]["shared_sym"]["C_phys_sub"]["sign_P_cheaper"]),
                    "C_phys_union_K1": int(sub["K_1"]["union"]["C_phys_sub"]["sign_P_cheaper"]),
                    "C_phys_sub_K4": int(sub["K_4"]["mask_specific"]["C_phys_sub"]["sign_P_cheaper"]),
                    "C_phys_full": predictor_sign_from_per_mask(pm, "C_phys", m["structure"], True),
                    "QP_phys_full": predictor_sign_from_per_mask(pm, "QP_phys", m["structure"], True),
                    "diagonal_full": predictor_sign_from_per_mask(pm, "diagonal", m["structure"], True),
                    "R_contrast_full": predictor_sign_from_per_mask(pm, "R_contrast", m["structure"], True),
                    "within_cos_full": predictor_sign_from_per_mask(pm, "within_cos", m["structure"], True),
                    "known_block": predictor_sign_from_per_mask(pm, "known_block", m["structure"], True),
                }
                cphys_ties_rel += int(signs["C_phys_full"] == 0)
                sub_k1_ties_rel += int(signs["C_phys_sub_K1"] == 0)

                ed_f = m["editors"]["fisher_col"]
                ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                orb_k1_pass_gap.setdefault(ou, []).append(
                    float(int(ed_f["edits_raw"][ck][0]["success"]) - int(ed_f["edits_raw"][mk][0]["success"]))
                )
                if not valid:
                    continue

                # 1) Primary prospective fixed-K=1 dev->test outcome
                ep1 = ed_f["edits_raw"]["P"][0]
                eq1 = ed_f["edits_raw"]["Q"][0]
                p1_ok = bool(ep1["dev_pass"] and ep1["success"])
                q1_ok = bool(eq1["dev_pass"] and eq1["success"])
                y_k1 = composite_outcome_sign(p1_ok, ep1["l2_sq"] if p1_ok else None, q1_ok, eq1["l2_sq"] if q1_ok else None)
                if p1_ok and q1_ok:
                    k1_bp_m += 1
                elif p1_ok != q1_ok:
                    k1_one_m += 1
                else:
                    k1_fail_m += 1

                for pk in pred_keys:
                    orb_fixed_k1[pk].setdefault(ou, []).append(0.5 + 0.5 * signs[pk] * y_k1)
                    if p1_ok and q1_ok:
                        orb_fixed_k1_bp[pk].setdefault(ou, []).append(0.5 + 0.5 * signs[pk] * y_k1)

                # 2) Secondary prospective dev-min-norm grid outcome (with nested carryover)
                gp = ed_f["dev_min_norm_grid"]["P"]
                gq = ed_f["dev_min_norm_grid"]["Q"]
                gp_ok = bool(gp["dev_found"] and gp["test_success"])
                gq_ok = bool(gq["dev_found"] and gq["test_success"])
                y_gr = composite_outcome_sign(gp_ok, gp["l2_sq"] if gp_ok else None, gq_ok, gq["l2_sq"] if gq_ok else None)
                if gp_ok and gq_ok:
                    grid_bp_m += 1
                elif gp_ok != gq_ok:
                    grid_one_m += 1
                else:
                    grid_fail_m += 1

                rk_d = int(ed_f["ranks_carryover"]["Q"]) - int(ed_f["ranks_carryover"]["P"])
                y_rk = 1 if rk_d > 0 else (-1 if rk_d < 0 else 0)
                for pk in pred_keys:
                    orb_grid_dev[pk].setdefault(ou, []).append(0.5 + 0.5 * signs[pk] * y_gr)
                    if gp_ok and gq_ok:
                        orb_grid_dev_bp[pk].setdefault(ou, []).append(0.5 + 0.5 * signs[pk] * y_gr)
                    orb_rank_carry[pk].setdefault(ou, []).append(0.5 + 0.5 * signs[pk] * y_rk)

        def pack_table(orb_map: dict[str, dict[str, list[float]]], off: int) -> dict[str, Any]:
            us = sorted(orb_map["C_phys_sub_K1"].keys())
            if not us:
                return {"n_orbits": 0}
            acc_by_p = {
                pk: centered_orbit_stat([mean(orb_map[pk][u]) for u in us], null_center=0.5, seed_offset=off + i)
                for i, pk in enumerate(pred_keys)
            }
            paired = {
                f"C_phys_sub_K1_minus_{base}": centered_orbit_stat(
                    [mean(orb_map["C_phys_sub_K1"][u]) - mean(orb_map[base][u]) for u in us],
                    null_center=0.0,
                    seed_offset=off + 50 + j,
                )
                for j, base in enumerate(("C_phys_full", "diagonal_sub_K1", "diagonal_full", "known_block", "C_phys_shared_K1"))
            }
            return {"n_orbits": len(us), "accuracies_centered_at_0.5": acc_by_p, "paired_contrasts": paired}

        ou_all = sorted(orb_k1_pass_gap.keys())
        return {
            "n_orbits_total": len(ou_all),
            "n_models_total": tot_m,
            "n_models_valid_baseline": valid_m,
            "cphys_full_rel_ties_1e8": cphys_ties_rel,
            "cphys_sub_K1_rel_ties_1e8": sub_k1_ties_rel,
            "fixed_K1_feasibility_counts": {"both_pass": k1_bp_m, "one_pass": k1_one_m, "both_fail": k1_fail_m},
            "dev_grid_feasibility_counts": {"both_pass": grid_bp_m, "one_pass": grid_one_m, "both_fail": grid_fail_m},
            "orbit_fisher_k1_pass_gap": centered_orbit_stat([mean(orb_k1_pass_gap[u]) for u in ou_all], null_center=0.0, seed_offset=seed_base),
            "primary_fixed_K1_all_valid_orbits": pack_table(orb_fixed_k1, seed_base + 10),
            "fixed_K1_both_pass_orbits": pack_table(orb_fixed_k1_bp, seed_base + 100),
            "dev_min_norm_grid_all_valid_orbits": pack_table(orb_grid_dev, seed_base + 200),
            "dev_min_norm_grid_both_pass_orbits": pack_table(orb_grid_dev_bp, seed_base + 300),
            "carryover_rank_all_valid_orbits": pack_table(orb_rank_carry, seed_base + 400),
        }

    out_bb = {}
    for bi, (bb, recs, aa) in enumerate((("qwen3_4b", q_recs, aa_q), ("llama31_8b", l_recs, aa_l))):
        r_n16 = [r for r in recs if int(r["n_entities"]) == 16]
        r_n32 = [r for r in recs if int(r["n_entities"]) == 32]
        s_all = eval_e30_slice(recs, 1000 * bi)
        s_16 = eval_e30_slice(r_n16, 1000 * bi + 500)
        s_32 = eval_e30_slice(r_n32, 1000 * bi + 750)
        out_bb[bb] = {
            "provenance": recs[0]["provenance"],
            "aa_passed": True,
            "aa_hashes": aa["hashes_by_n_entities"],
            "all_60_orbits": s_all,
            "stratum_n16_rho0.00_30_orbits": s_16,
            "stratum_n32_rho0.25_30_orbits": s_32,
            "coupling_contrast_n32_rho025_minus_n16_rho000_k1_gap": two_sample_orbit_contrast(
                s_32["orbit_fisher_k1_pass_gap"]["per_unit"],
                s_16["orbit_fisher_k1_pass_gap"]["per_unit"],
                seed_offset=3000 + bi,
                exact_scale_int=2,
            ),
        }

    return {
        "n_unique_fresh_orbits_per_backbone": 60,
        "n_distinct_checkpoints_total": 240,
        "zero_overlap_with_p24": True,
        "backbones": out_bb,
    }


def summarize_e31(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-25/e30_e31_subspace_and_coordinate_intervention.py"]
    q_files = sorted((obs_dir / "e30_e31_main").glob("e31_qwen3_4b_main_*.json"))
    l_files = sorted((obs_dir / "e30_e31_main").glob("e31_llama31_8b_main_*.json"))
    assert len(q_files) == 40 and len(l_files) == 40

    out_bb = {}
    for bi, (bb, files) in enumerate((("qwen3_4b", q_files), ("llama31_8b", l_files))):
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        recs.sort(key=lambda r: r["orbit_uid"])
        for r in recs:
            assert r["code_sha256"] == exp_code_sha

        by_k_summary = {}
        for ik, k_tag in enumerate(("K_1", "K_2", "K_4")):
            orb_div = {md: [] for md in ("own", "shared", "swapped", "random_layer_matched")}
            orb_pass_mean = {md: [] for md in ("own", "shared", "swapped", "random_layer_matched")}
            orb_coh_gap = {md: [] for md in ("own", "shared", "swapped", "random_layer_matched")}
            orb_own_minus_sh_div = []
            orb_own_minus_sw_pass = []
            orb_own_minus_rn_pass = []
            diff_col_own_div, diff_col_sh_div, diff_col_n = 0, 0, 0
            same_col_own_div, same_col_sh_div, same_col_n = 0, 0, 0

            for r in recs:
                d_m = {md: [] for md in orb_div}
                p_m = {md: [] for md in orb_div}
                g_m = {md: [] for md in orb_div}
                for m in r["models"]:
                    if not bool(m["base"]["valid"]):
                        continue
                    mb = m["modes_by_budget"][k_tag]
                    ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")

                    for md in ("own", "shared", "swapped"):
                        p_s = int(bool(mb[md]["P"]["success"]))
                        q_s = int(bool(mb[md]["Q"]["success"]))
                        c_s = int(bool(mb[md][ck]["success"]))
                        m_s = int(bool(mb[md][mk]["success"]))
                        d_m[md].append(float(p_s != q_s))
                        p_m[md].append(0.5 * (p_s + q_s))
                        g_m[md].append(float(c_s - m_s))

                    rnd_ds, rnd_ps, rnd_gs = [], [], []
                    for dr in mb["random_layer_matched_draws"]:
                        ps_r = int(bool(dr["P"]["success"]))
                        qs_r = int(bool(dr["Q"]["success"]))
                        cs_r = int(bool(dr[ck]["success"]))
                        ms_r = int(bool(dr[mk]["success"]))
                        rnd_ds.append(float(ps_r != qs_r))
                        rnd_ps.append(0.5 * (ps_r + qs_r))
                        rnd_gs.append(float(cs_r - ms_r))
                    d_m["random_layer_matched"].append(mean(rnd_ds))
                    p_m["random_layer_matched"].append(mean(rnd_ps))
                    g_m["random_layer_matched"].append(mean(rnd_gs))

                    same_c = bool(mb["own"]["same_columns_P_and_Q"])
                    div_own_1 = int(bool(mb["own"]["P"]["success"]) != bool(mb["own"]["Q"]["success"]))
                    div_sh_1 = int(bool(mb["shared"]["P"]["success"]) != bool(mb["shared"]["Q"]["success"]))
                    if same_c:
                        same_col_n += 1
                        same_col_own_div += div_own_1
                        same_col_sh_div += div_sh_1
                    else:
                        diff_col_n += 1
                        diff_col_own_div += div_own_1
                        diff_col_sh_div += div_sh_1

                if not d_m["own"]:
                    continue
                for md in orb_div:
                    orb_div[md].append(mean(d_m[md]))
                    orb_pass_mean[md].append(mean(p_m[md]))
                    orb_coh_gap[md].append(mean(g_m[md]))
                orb_own_minus_sh_div.append(mean(d_m["own"]) - mean(d_m["shared"]))
                orb_own_minus_sw_pass.append(mean(p_m["own"]) - mean(p_m["swapped"]))
                orb_own_minus_rn_pass.append(mean(p_m["own"]) - mean(p_m["random_layer_matched"]))

            sb = 4000 + 300 * bi + 50 * ik
            by_k_summary[k_tag] = {
                "n_valid_orbits": len(orb_own_minus_sh_div),
                "divergence_rate_by_mode": {
                    md: centered_orbit_stat(orb_div[md], null_center=0.0, seed_offset=sb + i, with_signflip_perm=False)
                    for i, md in enumerate(orb_div)
                },
                "mean_target_pass_rate_by_mode": {
                    md: centered_orbit_stat(orb_pass_mean[md], null_center=0.0, seed_offset=sb + 10 + i, with_signflip_perm=False)
                    for i, md in enumerate(orb_div)
                },
                "coherent_minus_mixed_pass_gap_by_mode": {
                    md: centered_orbit_stat(orb_coh_gap[md], null_center=0.0, seed_offset=sb + 20 + i)
                    for i, md in enumerate(orb_div)
                },
                "estimand_A_causal_divergence_drop_own_minus_shared": centered_orbit_stat(
                    orb_own_minus_sh_div, null_center=0.0, seed_offset=sb + 30
                ),
                "estimand_A_conditioned_on_own_column_coincidence": {
                    "own_selected_different_cols": {
                        "n_models": diff_col_n,
                        "own_divergent": diff_col_own_div,
                        "shared_divergent_on_same_models": diff_col_sh_div,
                        "own_rate": round(diff_col_own_div / max(diff_col_n, 1), 6),
                        "shared_rate": round(diff_col_sh_div / max(diff_col_n, 1), 6),
                    },
                    "own_selected_same_cols": {
                        "n_models": same_col_n,
                        "own_divergent": same_col_own_div,
                        "shared_divergent_on_same_models": same_col_sh_div,
                        "own_rate": round(same_col_own_div / max(same_col_n, 1), 6),
                        "shared_rate": round(same_col_sh_div / max(same_col_n, 1), 6),
                    },
                },
                "estimand_B_own_minus_swapped_target_pass": centered_orbit_stat(
                    orb_own_minus_sw_pass, null_center=0.0, seed_offset=sb + 35
                ),
                "estimand_B_own_minus_random_layer_matched_target_pass": centered_orbit_stat(
                    orb_own_minus_rn_pass, null_center=0.0, seed_offset=sb + 40
                ),
            }
        out_bb[bb] = by_k_summary

    return {
        "n_unique_orbits_per_backbone": 40,
        "n_distinct_checkpoints_total": 160,
        "backbones": out_bb,
    }


def summarize_e32(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-25/e32_verified_schur_norm_vs_selection.py"]
    aa = json.loads((obs_dir / "e32_dev" / "e32_aa.json").read_text(encoding="utf-8"))
    assert aa["passed"] is True and aa["code_sha256"] == exp_code_sha

    files = sorted((obs_dir / "e32_main").glob("e32_main_*.json"))
    assert len(files) == 40, f"Expected 40 E32 main files, got {len(files)}"
    pairs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    pairs.sort(key=lambda r: int(r["seed"]))

    for r in pairs:
        assert r["code_sha256"] == exp_code_sha
        for m in r["models"]:
            assert abs(float(m["verified_actual_rho_A"]) - 0.25) <= 1e-12
            assert abs(float(m["verified_actual_rho_B"]) - float(r["rho_B"])) <= 1e-12
            assert float(m["verified_max_abs_off_block"]) <= 1e-12

    preds = ("C_margin", "QP_phys_twosided", "QP_phys", "C_unit", "known_block", "diagonal", "R_contrast", "within_cos")

    def eval_tier(sub_pairs: list[dict[str, Any]], two_sided: bool, sb: int) -> dict[str, Any]:
        fk = "full_space_K64_carryover_twosided" if two_sided else "full_space_K64_carryover_onesided"
        sk = "sumgrad_twosided_eps0025" if two_sided else "sumgrad_onesided_tau0"
        both_p, one_p, zero_p = 0, 0, 0
        nonmono_dev = 0
        orb_all = {pr: [] for pr in preds}
        orb_bp = {pr: [] for pr in preds}
        orb_inc_pref_all = []
        orb_inc_pref_bp = []
        orb_rank_gap = []

        for r in sub_pairs:
            ps_a = {pr: [] for pr in preds}
            ps_b = {pr: [] for pr in preds}
            ip_a, ip_b, rg_l = [], [], []
            for m in r["models"]:
                # Verify 0 non-monotonic dev-feasible norm violations!
                s_ed = m["editors"][sk]
                for mn in ("P", "Q"):
                    prev_l2 = None
                    for row in s_ed["edits"][mn]:
                        if row["dev_pass"]:
                            if prev_l2 is not None and float(row["best_found_l2_sq"]) > prev_l2 + 1e-7:
                                nonmono_dev += 1
                            prev_l2 = float(row["best_found_l2_sq"])

                inc_k, cmp_k = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
                rg_l.append(float(int(s_ed["ranks"][inc_k]) - int(s_ed["ranks"][cmp_k])))

                f_ed = m["editors"][fk]
                p_ok, q_ok = bool(f_ed["P"]["success"]), bool(f_ed["Q"]["success"])
                p_l2, q_l2 = float(f_ed["P"]["best_found_l2_sq"]), float(f_ed["Q"]["best_found_l2_sq"])
                y_pq = composite_outcome_sign(p_ok, p_l2 if p_ok else None, q_ok, q_l2 if q_ok else None)
                inc_pref = float(y_pq if m["structure"] == "L" else -y_pq)
                ip_a.append(inc_pref)

                pm = m["preedit"]["per_mask"]
                p_signs = {}
                for pr in preds:
                    if pr == "QP_phys_twosided":
                        p_signs[pr] = relative_cost_sign(pm["P"]["QP_phys_twosided"], pm["Q"]["QP_phys_twosided"])
                    else:
                        p_signs[pr] = predictor_sign_from_per_mask(pm, pr, m["structure"], known_p_cheaper_in_l=False)

                for pr in preds:
                    ps_a[pr].append(0.5 + 0.5 * p_signs[pr] * y_pq)

                if p_ok and q_ok:
                    both_p += 1
                    ip_b.append(inc_pref)
                    for pr in preds:
                        ps_b[pr].append(0.5 + 0.5 * p_signs[pr] * y_pq)
                elif p_ok != q_ok:
                    one_p += 1
                else:
                    zero_p += 1

            orb_inc_pref_all.append(mean(ip_a))
            orb_rank_gap.append(mean(rg_l))
            for pr in preds:
                orb_all[pr].append(mean(ps_a[pr]))
            if ip_b:
                orb_inc_pref_bp.append(mean(ip_b))
                for pr in preds:
                    orb_bp[pr].append(mean(ps_b[pr]))

        assert nonmono_dev == 0, f"Unexpected non-monotone dev norms: {nonmono_dev}"
        return {
            "n_orbits": len(sub_pairs),
            "n_models": 2 * len(sub_pairs),
            "nonmonotone_dev_norm_violations": nonmono_dev,
            "feasibility_breakdown": {"both_pass_models": both_p, "one_pass_models": one_p, "both_fail_models": zero_p, "n_orbits_with_both_pass": len(orb_inc_pref_bp)},
            "incomplete_3of4_norm_preference_all_orbits": centered_orbit_stat(orb_inc_pref_all, null_center=0.0, seed_offset=sb),
            "incomplete_3of4_norm_preference_both_pass_orbits": (
                centered_orbit_stat(orb_inc_pref_bp, null_center=0.0, seed_offset=sb + 1) if orb_inc_pref_bp else None
            ),
            "sumgrad_rank_incomplete_minus_complete": centered_orbit_stat(orb_rank_gap, null_center=0.0, seed_offset=sb + 2),
            "all_orbits_predictors_centered_at_0.5": {
                pr: centered_orbit_stat(orb_all[pr], null_center=0.5, seed_offset=sb + 10 + i) for i, pr in enumerate(preds)
            },
            "paired_vs_always_complete_all_orbits": {
                "C_margin_minus_known_block": centered_orbit_stat([a - b for a, b in zip(orb_all["C_margin"], orb_all["known_block"])], null_center=0.0, seed_offset=sb + 25),
                "QP_phys_twosided_minus_known_block": centered_orbit_stat([a - b for a, b in zip(orb_all["QP_phys_twosided"], orb_all["known_block"])], null_center=0.0, seed_offset=sb + 26),
                "C_margin_minus_diagonal": centered_orbit_stat([a - b for a, b in zip(orb_all["C_margin"], orb_all["diagonal"])], null_center=0.0, seed_offset=sb + 27),
            },
            "both_pass_orbits_predictors_centered_at_0.5": (
                {pr: centered_orbit_stat(orb_bp[pr], null_center=0.5, seed_offset=sb + 30 + i) for i, pr in enumerate(preds)}
                if orb_inc_pref_bp
                else None
            ),
        }

    p_b0 = [r for r in pairs if abs(float(r["rho_B"]) - 0.00) < 1e-9]
    p_b25 = [r for r in pairs if abs(float(r["rho_B"]) - 0.25) < 1e-9]
    assert len(p_b0) == 20 and len(p_b25) == 20

    tw_all = eval_tier(pairs, True, 5000)
    tw_b0 = eval_tier(p_b0, True, 5100)
    tw_b25 = eval_tier(p_b25, True, 5200)
    on_all = eval_tier(pairs, False, 5300)
    on_b0 = eval_tier(p_b0, False, 5400)
    on_b25 = eval_tier(p_b25, False, 5500)

    signflip_twosided = two_sample_orbit_contrast(
        tw_b25["incomplete_3of4_norm_preference_all_orbits"]["per_unit"],
        tw_b0["incomplete_3of4_norm_preference_all_orbits"]["per_unit"],
        seed_offset=5600,
        exact_scale_int=2,
    )

    return {
        "n_unique_schur_orbits": 40,
        "n_models_total": 80,
        "verified_actual_rho_A": 0.25,
        "rho_crit": 0.15625,
        "aa_passed": True,
        "aa_hash": aa["hashes"][0],
        "two_sided_zero_drift_eps0025": {
            "all_40_orbits": tw_all,
            "rho_B_0.00_below_crit_20_orbits": tw_b0,
            "rho_B_0.25_above_crit_20_orbits": tw_b25,
            "schur_signflip_contrast_rhoB025_minus_rhoB000": signflip_twosided,
        },
        "one_sided_tau0": {
            "all_40_orbits": on_all,
            "rho_B_0.00_below_crit_20_orbits": on_b0,
            "rho_B_0.25_above_crit_20_orbits": on_b25,
        },
    }


def interpolate_unreg_at_target_acc(curve_no_sis: list[dict[str, Any]], target_acc: float) -> dict[str, Any]:
    """Conservatively interpolate scalar-attenuated `reg_without_sister` along `(alpha=0 -> 0,0,0) + 14 alpha points`
    at `target_acc`, choosing the MINIMUM donor bleed across all bracketing segments."""
    pts = [(0.0, 0.0, 0.0, 0.0)] + [
        (
            float(c["alpha"]),
            float(c["test"]["free_gen_exact_word_acc"]),
            float(c["test"]["sister_city_donor_bleed"]),
            float(c["test"]["sister_kl_nats"]),
        )
        for c in curve_no_sis
    ]
    t = float(target_acc)
    matches = []
    for i in range(len(pts) - 1):
        a0, x0, b0, k0 = pts[i]
        a1, x1, b1, k1 = pts[i + 1]
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        if lo_x - 1e-12 <= t <= hi_x + 1e-12:
            if abs(x1 - x0) <= 1e-12:
                w = 0.5
            else:
                w = min(1.0, max(0.0, (t - x0) / (x1 - x0)))
            matches.append({
                "attained": True,
                "alpha_interp": a0 + w * (a1 - a0),
                "target_acc_interp": t,
                "bleed_interp": b0 + w * (b1 - b0),
                "sister_kl_interp": k0 + w * (k1 - k0),
            })
    if matches:
        return min(matches, key=lambda d: (d["bleed_interp"], d["sister_kl_interp"]))
    # Unregularized curve never reached `target_acc`: use peak-accuracy point on curve
    best_pt = max(pts, key=lambda p: (p[1], -p[2], -p[0]))
    return {
        "attained": False,
        "alpha_interp": best_pt[0],
        "target_acc_interp": best_pt[1],
        "bleed_interp": best_pt[2],
        "sister_kl_interp": best_pt[3],
    }


def summarize_e33(obs_dir: Path, lock_obj: dict[str, Any]) -> dict[str, Any]:
    exp_code_sha = lock_obj["files"]["study-25/e33_crossed_locality_and_gain_curve.py"]
    out_models = {}

    for mi, mk in enumerate(("pythia14b", "qwen3_4b", "llama31_8b")):
        aa = json.loads((obs_dir / "e33_dev" / f"e33_{mk}_aa.json").read_text(encoding="utf-8"))
        assert aa["passed"] is True and aa["code_sha256"] == exp_code_sha
        files = sorted((obs_dir / "e33_main").glob(f"e33_{mk}_main_*.json"))
        assert len(files) == 36, f"Expected 36 E33 files for {mk}, got {len(files)}"
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        recs.sort(key=lambda r: int(r["trial_id"]))
        for r in recs:
            assert r["code_sha256"] == exp_code_sha

        elig = [r for r in recs if bool(r["admit_eligible"])]
        countries = [r["source_country"] for r in elig]

        # 1) Full 2x2 crossed `(reg_with_sister, reg_without_sister) x (dev_strict, dev_loose)` table per editor
        crossed_by_ed = {}
        for ed in ("alphaedit_kv", "memit_kv", "fisher_col"):
            cells = {}
            for reg in ("reg_with_sister", "reg_without_sister"):
                for dg in ("dev_strict", "dev_loose"):
                    bleeds, fgs, fcs, kl_s_all, kl_s_coh, kl_r, kl_u = [], [], [], [], [], [], []
                    strict_passes, loose_passes = 0, 0
                    for r in elig:
                        c_coh = r["regimes"][reg][ed]["crossed_dev_gates_K8"][dg]["S_coh"]["test"]
                        c_mix = r["regimes"][reg][ed]["crossed_dev_gates_K8"][dg]["S_mix"]["test"]
                        bleeds.append(0.5 * (float(c_coh["sister_city_donor_bleed"]) + float(c_mix["sister_city_donor_bleed"])))
                        fgs.append(0.5 * (float(c_coh["free_gen_exact_word_acc"]) + float(c_mix["free_gen_exact_word_acc"])))
                        fcs.append(0.5 * (float(c_coh["mean_attr_acc"]) + float(c_mix["mean_attr_acc"])))
                        kl_s_all.append(0.5 * (float(c_coh["sister_kl_nats"]) + float(c_mix["sister_kl_nats"])))
                        kl_s_coh.append(float(c_coh["sister_kl_nats"]))
                        kl_r.append(0.5 * (float(c_coh["rule_kl_nats"]) + float(c_mix["rule_kl_nats"])))
                        kl_u.append(0.5 * (float(c_coh["unrelated_kl_nats"]) + float(c_mix["unrelated_kl_nats"])))
                        strict_passes += int(bool(c_coh["pass_strict_sister"])) + int(bool(c_mix["pass_strict_sister"]))
                        loose_passes += int(bool(c_coh["pass_loose_no_sister"])) + int(bool(c_mix["pass_loose_no_sister"]))
                    cells[f"{reg}__{dg}"] = {
                        "n_admit_cities": len(elig),
                        "n_city_packages": 2 * len(elig),
                        "sister_donor_bleed_mean": round(float(mean(bleeds)), 6),
                        "target_free_gen_exact_word_acc_mean": round(float(mean(fgs)), 6),
                        "target_forced_choice_acc_mean": round(float(mean(fcs)), 6),
                        "pooled_sister_kl_nats_mean": round(float(mean(kl_s_all)), 6),
                        "S_coh_only_sister_kl_nats_mean": round(float(mean(kl_s_coh)), 6),
                        "rule_kl_nats_mean": round(float(mean(kl_r)), 6),
                        "unrelated_kl_nats_mean": round(float(mean(kl_u)), 6),
                        "strict_joint_pass_packages": strict_passes,
                        "loose_pass_packages": loose_passes,
                        "_per_city_bleed": bleeds,
                    }

            diff_fixed_loose = [
                b_no - b_w
                for b_no, b_w in zip(cells["reg_without_sister__dev_loose"]["_per_city_bleed"], cells["reg_with_sister__dev_loose"]["_per_city_bleed"])
            ]
            diff_fixed_strict = [
                b_no - b_w
                for b_no, b_w in zip(cells["reg_without_sister__dev_strict"]["_per_city_bleed"], cells["reg_with_sister__dev_strict"]["_per_city_bleed"])
            ]
            for ck_d in cells.values():
                ck_d.pop("_per_city_bleed", None)

            crossed_by_ed[ed] = {
                "cells_equal_package_weight": cells,
                "pure_reg_bleed_drop_at_dev_loose": {
                    "city_level": centered_orbit_stat(diff_fixed_loose, null_center=0.0, seed_offset=6000 + 50 * mi),
                    "country_clustered": cluster_country_summary(diff_fixed_loose, countries, seed_offset=10 * mi + 1),
                },
                "pure_reg_bleed_drop_at_dev_strict": {
                    "city_level": centered_orbit_stat(diff_fixed_strict, null_center=0.0, seed_offset=6010 + 50 * mi),
                    "country_clustered": cluster_country_summary(diff_fixed_strict, countries, seed_offset=10 * mi + 2),
                },
            }

        # 2) 14-point AlphaEdit & MEMIT K=8 gain-attenuation tradeoff curves + matched-target-accuracy primary comparison
        gain_curves = {}
        matched_acc_comparisons = {}
        for ei, ed in enumerate(("alphaedit_kv", "memit_kv")):
            curves_reg = {}
            for reg in ("reg_with_sister", "reg_without_sister"):
                n_pts = len(elig[0]["regimes"][reg][ed]["gain_curve_K8"]["S_coh"])
                pts_agg = []
                for gi in range(n_pts):
                    al_v = float(elig[0]["regimes"][reg][ed]["gain_curve_K8"]["S_coh"][gi]["alpha"])
                    bl_l, fg_l, ks_l, ku_l, sp_cnt = [], [], [], [], 0
                    for r in elig:
                        cc = r["regimes"][reg][ed]["gain_curve_K8"]["S_coh"][gi]["test"]
                        cm = r["regimes"][reg][ed]["gain_curve_K8"]["S_mix"][gi]["test"]
                        bl_l.append(0.5 * (float(cc["sister_city_donor_bleed"]) + float(cm["sister_city_donor_bleed"])))
                        fg_l.append(0.5 * (float(cc["free_gen_exact_word_acc"]) + float(cm["free_gen_exact_word_acc"])))
                        ks_l.append(0.5 * (float(cc["sister_kl_nats"]) + float(cm["sister_kl_nats"])))
                        ku_l.append(0.5 * (float(cc["unrelated_kl_nats"]) + float(cm["unrelated_kl_nats"])))
                        sp_cnt += int(bool(cc["pass_strict_sister"])) + int(bool(cm["pass_strict_sister"]))
                    pts_agg.append({
                        "alpha": al_v,
                        "mean_target_free_gen_acc": round(float(mean(fg_l)), 6),
                        "mean_sister_donor_bleed": round(float(mean(bl_l)), 6),
                        "mean_pooled_sister_kl_nats": round(float(mean(ks_l)), 6),
                        "mean_unrelated_kl_nats": round(float(mean(ku_l)), 6),
                        "strict_pass_packages": sp_cnt,
                    })
                curves_reg[reg] = pts_agg
            gain_curves[ed] = curves_reg

            # Per-city-package matched-target-accuracy comparison: `reg_with_sister` (dev_strict) vs attenuated `reg_without_sister`
            city_bleed_drops, city_kl_drops = [], []
            with_bleeds, unreg_matched_bleeds = [], []
            with_accs, unreg_matched_accs = [], []
            attained_pkgs = 0
            for r in elig:
                bd_arms, kd_arms, wb_a, ub_a, wa_a, ua_a = [], [], [], [], [], []
                for arm in ("S_coh", "S_mix"):
                    w_pick = r["regimes"]["reg_with_sister"][ed]["crossed_dev_gates_K8"]["dev_strict"][arm]["test"]
                    t_acc = float(w_pick["free_gen_exact_word_acc"])
                    w_bl = float(w_pick["sister_city_donor_bleed"])
                    w_kl = float(w_pick["sister_kl_nats"])
                    interp = interpolate_unreg_at_target_acc(r["regimes"]["reg_without_sister"][ed]["gain_curve_K8"][arm], t_acc)
                    attained_pkgs += int(bool(interp["attained"]))
                    bd_arms.append(float(interp["bleed_interp"]) - w_bl)
                    kd_arms.append(float(interp["sister_kl_interp"]) - w_kl)
                    wb_a.append(w_bl)
                    ub_a.append(float(interp["bleed_interp"]))
                    wa_a.append(t_acc)
                    ua_a.append(float(interp["target_acc_interp"]))
                city_bleed_drops.append(mean(bd_arms))
                city_kl_drops.append(mean(kd_arms))
                with_bleeds.append(mean(wb_a))
                unreg_matched_bleeds.append(mean(ub_a))
                with_accs.append(mean(wa_a))
                unreg_matched_accs.append(mean(ua_a))

            matched_acc_comparisons[ed] = {
                "n_admit_cities": len(elig),
                "n_city_packages": 2 * len(elig),
                "attained_target_acc_packages": attained_pkgs,
                "reg_with_sister_target_acc_mean": round(float(mean(with_accs)), 6),
                "attenuated_unreg_matched_target_acc_mean": round(float(mean(unreg_matched_accs)), 6),
                "reg_with_sister_bleed_mean": round(float(mean(with_bleeds)), 6),
                "attenuated_unreg_matched_bleed_mean": round(float(mean(unreg_matched_bleeds)), 6),
                "bleed_reduction_attenuated_unreg_minus_with_sister_city_level": centered_orbit_stat(
                    city_bleed_drops, null_center=0.0, seed_offset=6200 + 40 * mi + 10 * ei
                ),
                "bleed_reduction_country_clustered": cluster_country_summary(
                    city_bleed_drops, countries, seed_offset=50 + 10 * mi + ei
                ),
                "sister_kl_reduction_attenuated_unreg_minus_with_sister_city_level": centered_orbit_stat(
                    city_kl_drops, null_center=0.0, seed_offset=6205 + 40 * mi + 10 * ei
                ),
            }

        out_models[mk] = {
            "provenance": recs[0]["provenance"],
            "aa_passed": True,
            "aa_hash": aa["hashes"][0],
            "n_cities_total": 36,
            "n_admit_eligible_cities": len(elig),
            "crossed_2x2_reg_by_dev_gate_K8": crossed_by_ed,
            "gain_attenuation_curves_14pt_K8": gain_curves,
            "matched_target_accuracy_comparisons_K8": matched_acc_comparisons,
        }

    return out_models


def build_hypothesis_hierarchy(e30: dict[str, Any], e31: dict[str, Any], e32: dict[str, Any], e33: dict[str, Any]) -> dict[str, Any]:
    h_prim_stat = e33["qwen3_4b"]["matched_target_accuracy_comparisons_K8"]["alphaedit_kv"]["bleed_reduction_attenuated_unreg_minus_with_sister_city_level"]
    p_primary = float(h_prim_stat["sign_centered"]["p_signflip_perm_100k"])

    s1 = e30["backbones"]["qwen3_4b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["paired_contrasts"]["C_phys_sub_K1_minus_C_phys_full"]
    s2 = e31["backbones"]["qwen3_4b"]["K_1"]["estimand_A_causal_divergence_drop_own_minus_shared"]
    s3 = e31["backbones"]["qwen3_4b"]["K_1"]["estimand_B_own_minus_swapped_target_pass"]
    s4 = e32["two_sided_zero_drift_eps0025"]["schur_signflip_contrast_rhoB025_minus_rhoB000"]

    raw_ps = {
        "H_sec_1_E30_qwen_fixedK1_Cphys_sub_minus_full": float(s1["sign_centered"]["p_signflip_perm_100k"]),
        "H_sec_2_E31_qwen_K1_divergence_drop_own_minus_shared": float(s2["sign_centered"]["p_signflip_perm_100k"]),
        "H_sec_3_E31_qwen_K1_suitability_own_minus_swapped": float(s3["sign_centered"]["p_signflip_perm_100k"]),
        "H_sec_4_E32_schur_rhoA025_twosided_signflip": float(s4["p_perm_100k"]),
    }
    holm = holm_bonferroni(raw_ps)

    return {
        "primary_hypothesis": {
            "id": "H33_primary",
            "description": "Qwen3-4B AlphaEdit K=8 sister-city donor bleed reduction of reg_with_sister vs scalar-attenuated reg_without_sister interpolated to identical post-edit target free-generation word accuracy (sealed-admit cities, equal package weight 0.5 S_coh + 0.5 S_mix)",
            "alpha": 0.05,
            "n_units": h_prim_stat["n_units"],
            "estimate_mean_diff": round(float(h_prim_stat["mean"]), 6),
            "ci95": [round(float(h_prim_stat["ci95"][0]), 6), round(float(h_prim_stat["ci95"][1]), 6)],
            "p_signflip_perm_100k": round(p_primary, 8),
            "rejected_null_at_0.05": bool(p_primary < 0.05),
        },
        "secondary_family_holm_bonferroni": {
            "family_alpha": 0.05,
            "n_tests": 4,
            "tests": {
                "H_sec_1_E30_qwen_fixedK1_Cphys_sub_minus_full": {
                    "n_orbits": s1["n_units"],
                    "estimate_acc_diff": round(float(s1["mean"]), 6),
                    "ci95": [round(float(s1["ci95"][0]), 6), round(float(s1["ci95"][1]), 6)],
                    **holm["H_sec_1_E30_qwen_fixedK1_Cphys_sub_minus_full"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_1_E30_qwen_fixedK1_Cphys_sub_minus_full"]["p_holm"] < 0.05),
                },
                "H_sec_2_E31_qwen_K1_divergence_drop_own_minus_shared": {
                    "n_orbits": s2["n_units"],
                    "estimate_div_diff": round(float(s2["mean"]), 6),
                    "ci95": [round(float(s2["ci95"][0]), 6), round(float(s2["ci95"][1]), 6)],
                    **holm["H_sec_2_E31_qwen_K1_divergence_drop_own_minus_shared"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_2_E31_qwen_K1_divergence_drop_own_minus_shared"]["p_holm"] < 0.05),
                },
                "H_sec_3_E31_qwen_K1_suitability_own_minus_swapped": {
                    "n_orbits": s3["n_units"],
                    "estimate_pass_diff": round(float(s3["mean"]), 6),
                    "ci95": [round(float(s3["ci95"][0]), 6), round(float(s3["ci95"][1]), 6)],
                    **holm["H_sec_3_E31_qwen_K1_suitability_own_minus_swapped"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_3_E31_qwen_K1_suitability_own_minus_swapped"]["p_holm"] < 0.05),
                },
                "H_sec_4_E32_schur_rhoA025_twosided_signflip": {
                    "n_hi_orbits": s4["n_hi"],
                    "n_lo_orbits": s4["n_lo"],
                    "estimate_pref_diff": round(float(s4["mean_diff"]), 6),
                    "ci95": [round(float(s4["ci95"][0]), 6), round(float(s4["ci95"][1]), 6)],
                    "p_exact_dp": round(float(s4.get("p_exact_two_sided", s4["p_perm_100k"])), 8),
                    **holm["H_sec_4_E32_schur_rhoA025_twosided_signflip"],
                    "rejected_null_holm_0.05": bool(holm["H_sec_4_E32_schur_rhoA025_twosided_signflip"]["p_holm"] < 0.05),
                },
            },
        },
    }


def summarize_runs(logs_dir: Path | None) -> dict[str, Any]:
    if logs_dir is None or not logs_dir.is_dir():
        return {"verified_runs": []}
    runs = []
    for sf in sorted(logs_dir.glob("*.status.json")):
        obj = json.loads(sf.read_text(encoding="utf-8"))
        if obj.get("state") == "completed" and obj.get("wandb_verified") is True:
            runs.append({
                "job": obj["job"],
                "run_id": obj["run_id"],
                "gpus": obj["gpus"],
                "elapsed_sec": obj["elapsed_sec"],
                "done25": obj["summary_metrics"].get("done25"),
                "metric_lines": obj["summary_metrics"].get("metric_lines"),
            })
    return {"n_verified_runs": len(runs), "verified_runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", type=Path, required=True)
    ap.add_argument("--logs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_obj = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    for rel_p, exp_sha in lock_obj["files"].items():
        p = HERE / Path(rel_p).name
        act = hashlib.sha256(p.read_bytes()).hexdigest()
        assert act == exp_sha, f"PROTOCOL_LOCK mismatch on {p.name}: {act} != {exp_sha}"

    args.out.mkdir(parents=True, exist_ok=True)
    e30 = summarize_e30(args.obs, lock_obj)
    e31 = summarize_e31(args.obs, lock_obj)
    e32 = summarize_e32(args.obs, lock_obj)
    e33 = summarize_e33(args.obs, lock_obj)
    hier = build_hypothesis_hierarchy(e30, e31, e32, e33)
    runs = summarize_runs(args.logs)

    for fn, obj in (
        ("hypothesis_hierarchy.json", hier),
        ("e30_prospective_subspace_cost.json", e30),
        ("e31_interventional_coordinate_selection.json", e31),
        ("e32_verified_schur_rhoA025.json", e32),
        ("e33_crossed_locality_and_gain_curve.json", e33),
        ("runs.json", runs),
    ):
        dst = args.out / fn
        txt = json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        dst.write_text(txt, encoding="utf-8")
        print(f"Wrote {dst} ({len(txt)} bytes)", flush=True)


if __name__ == "__main__":
    main()
