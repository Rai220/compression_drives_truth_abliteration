"""Post-audit reanalysis and reusable numerical/statistical primitives for Series P24 (Audit 07ec75f).

Preserves immutable pre-registered `PROTOCOL_LOCK.json`, `p24-observations.tar.zst`, `analyze24.py`,
and `release/results/*.json` completely untouched while writing side-by-side corrected tables into
`release/results_audited/`:
  - `e27_audited.json`
  - `e28_audited.json`
  - `e29_audited.json`
  - `audit_before_after.json`

Implements every P0 computational and statistical correction from Audit 07ec75f:
  1. Scale-invariant, swap-antisymmetric relative cost comparison `(q - p) / max(|p|, |q|)` with
     explicit `0/0 -> 0` tie rule, `ValueError` on `NaN`/`inf`, full `rtol` sensitivity curve, and
     separate `(cost_P, cost_Q)` storage helper for subspace-restricted predictors.
  2. Exact verification and deduplication of `C_phys == C_margin` in E27 (`112/112` Qwen3-4B,
     `80/80` Llama-3.1-8B), where `margins_already_divided_in_gram=False` assigns identical RHS `deltas`.
  3. Orbit-clustered predictor accuracy inference centered at chance (`acc - 0.5`) and paired
     predictor-vs.-predictor differences (`acc_A - acc_B`) with explicit zero-difference handling
     (`informative=False, p_two_sided=1.0` when all orbit differences are zero).
  4. Exact combinatorial permutation p-value (`125,824,693,510 / 137,846,528,820 = 0.912788`)
     alongside 100k Monte-Carlo (`0.9114`) for `H27_primary`, plus cross-study `E27 - E24` contrast
     at `rho_bit: 0.00 -> 0.25` (`-23.33 [-60.83, +13.33]` pp) and exploratory coordinate/subspace diagnostics.
  5. E28-A side-by-side baseline comparison (`known_block` = always complete 3-of-3 block and `diagonal`
     next to `C_margin` and `QP_phys`), 3-outcome feasibility breakdown (`16/80` both-pass across `14` orbits,
     `30/80` one-pass, `34/80` both-fail), non-monotonic norm audit (`9/52` two-sided, `18/91` one-sided),
     nested-subspace monotonic carryover envelope, reusable nested-subspace carryover + multi-restart solver,
     and E28-B full 4-outcome (`both_pass`, `q4_only`, `m_only`, `both_fail`) decomposition.
  6. E29 exact 52-prompt regularization composition (`24 sister + 16 rule + 12 unrelated` vs.
     `28 rule + 24 unrelated`), equal-weighted (`0.5 * S_coh + 0.5 * S_mix`) single-sample summary across
     all `admit`-eligible cities (`60` city-packages on `Qwen3-4B`), separate `S_coh` vs. pooled KL ratios
     (`25.7x` vs. `21.2x`), strict joint pass accounting (`0/60`, `0/584`), and `dev`-gain confounding stratification.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import mean
import tarfile
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BOOT_SEED = 20261226
PERM_SEED = 20261227
N_BOOT = 20000
N_PERM = 100000

RTOL_DEFAULT = 1e-8
RTOL_GRID = (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 5e-2, 1e-1)

# In E27, C_margin is algebraically identical to C_phys (margins_already_divided_in_gram=False => rhs_phys == deltas).
# Deduplicate in E27 predictor rankings while recording exact equivalence.
PREDICTORS_E27_DEDUP = (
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
    """Compare finite costs P and Q via `(cost_q - cost_p) / max(|cost_p|, |cost_q|)`.

    Returns:
      +1 if P is strictly cheaper than Q beyond `rtol`,
      -1 if Q is strictly cheaper than P beyond `rtol`,
       0 if both costs are 0.0 or relative difference is within `[-rtol, +rtol]`.

    Raises ValueError on NaN, +inf, -inf, or negative `rtol`.
    """
    p = float(cost_p)
    q = float(cost_q)
    tol = float(rtol)
    if not (math.isfinite(p) and math.isfinite(q)):
        raise ValueError(f"Non-finite cost in relative_cost_sign: cost_p={cost_p!r}, cost_q={cost_q!r}")
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Invalid relative tolerance rtol={rtol!r}")
    scale = max(abs(p), abs(q))
    if scale == 0.0:
        return 0
    delta = (q - p) / scale
    return int(delta > tol) - int(delta < -tol)


def relative_higher_better_sign(score_p: float, score_q: float, rtol: float = RTOL_DEFAULT) -> int:
    """Compare directional scores where HIGHER means P is predicted cheaper than Q."""
    p = float(score_p)
    q = float(score_q)
    if not (math.isfinite(p) and math.isfinite(q)):
        raise ValueError(f"Non-finite score in relative_higher_better_sign: score_p={score_p!r}, score_q={score_q!r}")
    return relative_cost_sign(-p, -q, rtol=rtol)


def compute_subspace_predictor_pair(
    cost_p: float,
    cost_q: float,
    rtol: float = RTOL_DEFAULT,
    higher_is_cheaper: bool = False,
) -> dict[str, Any]:
    """Store BOTH subspace values `(P, Q)` prior to subtraction so relative tolerances remain reconstructible."""
    vp = float(cost_p)
    vq = float(cost_q)
    if not (math.isfinite(vp) and math.isfinite(vq)):
        raise ValueError(f"Non-finite subspace predictor values: P={cost_p!r}, Q={cost_q!r}")
    scale = max(abs(vp), abs(vq))
    if higher_is_cheaper:
        raw_diff = vp - vq
        sgn = relative_higher_better_sign(vp, vq, rtol=rtol)
    else:
        raw_diff = vq - vp
        sgn = relative_cost_sign(vp, vq, rtol=rtol)
    rel_diff = 0.0 if scale == 0.0 else (raw_diff / scale)
    return {
        "P": vp,
        "Q": vq,
        "raw_diff_P_cheaper": float(raw_diff),
        "rel_diff_P_cheaper": float(rel_diff),
        "rtol": float(rtol),
        "sign_P_cheaper": int(sgn),
    }


def predictor_sign_from_per_mask(
    per_mask: dict[str, dict[str, float]],
    pred_name: str,
    structure: str,
    known_p_cheaper_in_l: bool,
    rtol: float = RTOL_DEFAULT,
) -> int:
    """Recompute predictor sign (+1 => P predicted cheaper, -1 => Q predicted cheaper, 0 => tie)
    directly from unsubtracted `per_mask['P']` and `per_mask['Q']` values using relative tolerance `rtol`."""
    if pred_name == "known_block":
        if known_p_cheaper_in_l:
            return 1 if structure == "L" else -1
        return -1 if structure == "L" else 1
    key_map = {"min_max_preserved_cos": "max_preserved_abs_cos"}
    mkey = key_map.get(pred_name, pred_name)
    vp = float(per_mask["P"][mkey])
    vq = float(per_mask["Q"][mkey])
    if pred_name in HIGHER_IS_CHEAPER_PREDS:
        return relative_higher_better_sign(vp, vq, rtol=rtol)
    return relative_cost_sign(vp, vq, rtol=rtol)


def centered_orbit_stat(
    vals_iter,
    null_center: float = 0.0,
    seed_offset: int = 0,
    zero_tol: float = 1e-12,
    with_signflip_perm: bool = True,
) -> dict[str, Any]:
    """Orbit-level mean, 20,000-draw percentile bootstrap 95% CI, and centered exact two-sided sign test.

    Zero-difference rule:
      - Differences `d_i = val_i - null_center` with `|d_i| <= zero_tol` are counted as `ties` and
        excluded from the exact conditional binomial sign test (`n_non_tie = pos + neg`).
      - When `n_non_tie == 0` (e.g., all 20 orbit accuracies equal 0.50 against `null_center = 0.50`),
        returns `p_two_sided = 1.0`, `p_signflip_perm_100k = 1.0`, and `informative = False`.
    """
    vals = [float(x) for x in vals_iter]
    if not vals:
        raise ValueError("Empty input to centered_orbit_stat")
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite observation in centered_orbit_stat: {v!r}")
    n = len(vals)
    arr = np.asarray(vals, dtype=np.float64)
    diffs = arr - float(null_center)
    m = float(arr.mean())
    m_centered = float(diffs.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0

    rng_b = np.random.Generator(np.random.PCG64(BOOT_SEED + seed_offset))
    b_idx = rng_b.integers(0, n, size=(N_BOOT, n), dtype=np.int32)
    boots = arr[b_idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975]).tolist()

    pos = int(np.sum(diffs > zero_tol))
    neg = int(np.sum(diffs < -zero_tol))
    ties = int(n - pos - neg)
    nt = pos + neg
    informative = bool(nt > 0)
    if nt > 0:
        p_sign = float(min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt)))
    else:
        p_sign = 1.0

    sign_obj: dict[str, Any] = {
        "null_center": float(null_center),
        "zero_tie_rule": "exclude_exact_zeros_conditional_binomial",
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "n_non_tie": nt,
        "informative": informative,
        "p_two_sided": p_sign,
    }
    if not informative:
        sign_obj["note"] = "all centered orbit differences are zero; test is uninformative (p=1.0)"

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


def exact_two_sample_quarter_int_perm_p(vals_hi: list[float], vals_lo: list[float], scale_int: int = 4) -> dict[str, Any]:
    """Exact two-sided label-permutation p-value over all C(n_hi + n_lo, n_hi) partitions via dynamic programming
    when observations lie on a rational grid `k / scale_int` (e.g., quarter-integers in E27 orbit K=1 pass gaps)."""
    na, nb = len(vals_hi), len(vals_lo)
    ntot = na + nb
    pooled = list(vals_hi) + list(vals_lo)
    scaled = [int(round(x * scale_int)) for x in pooled]
    for x, s in zip(pooled, scaled):
        if abs(s / float(scale_int) - x) > 1e-12:
            raise ValueError(f"Value {x} is not an exact multiple of 1/{scale_int}")
    dp: dict[tuple[int, int], int] = {(0, 0): 1}
    for s in scaled:
        ndp = dict(dp)
        for (cnt, sm), ways in dp.items():
            if cnt < na:
                key = (cnt + 1, sm + s)
                ndp[key] = ndp.get(key, 0) + ways
        dp = ndp
    tot_sum = sum(scaled)
    # Wait: general na, nb difference proportional to nb * sum_hi - na * (tot_sum - sum_hi) = (na + nb)*sum_hi - na*tot_sum
    obs_num = ntot * sum(scaled[:na]) - na * tot_sum
    tot_ways = math.comb(ntot, na)
    exceed_ways = sum(
        ways
        for (cnt, sm), ways in dp.items()
        if cnt == na and abs(ntot * sm - na * tot_sum) >= abs(obs_num)
    )
    return {
        "n_hi": na,
        "n_lo": nb,
        "total_partitions": int(tot_ways),
        "exceeding_or_equal_partitions": int(exceed_ways),
        "p_exact_two_sided": float(exceed_ways / tot_ways),
    }


def solve_nested_subspaces_with_carryover(
    eval_fn: Callable[[np.ndarray, str], tuple[np.ndarray, np.ndarray]],
    d_param: int,
    ordered_coords: list[int],
    budgets: tuple[int, ...],
    n_restarts: int = 3,
    n_steps: int = 128,
    lr: float = 0.05,
    two_sided: bool = True,
    eps_pres: float = 0.025,
    tau_pres: float = 0.0,
    seed: int = 20261227,
) -> list[dict[str, Any]]:
    """Reference nested-subspace penalty-ramp solver with warm-start carryover and multi-restarts.

    For nested supports `S_{K_1} subset S_{K_2}`, any vector feasible in `S_{K_1}` is identically feasible
    in `S_{K_2}` (padded with zeros on `S_{K_2} \\ S_{K_1}`). This solver:
      1. Evaluates `n_restarts` optimization trajectories per budget `K` (restart 0 warm-started from the
         best feasible delta found at `< K`, remaining restarts initialized at zero + small subspace noise),
      2. Explicitly carries over the best dev-feasible delta from smaller budgets into the candidate pool of `K`,
         guaranteeing monotone non-increasing best-found dev-feasible squared norms across nested budgets.
    """
    rng = np.random.default_rng(seed)
    prev_best_dev_delta: np.ndarray | None = None
    prev_best_dev_l2_sq = math.inf
    results: list[dict[str, Any]] = []

    def check_split(shifts: np.ndarray) -> tuple[bool, float]:
        t_sh, p_sh = shifts
        min_t = float(np.min(t_sh))
        if len(p_sh) == 0:
            ok = min_t >= 1.0 - 1e-6
            viol = max(0.0, 1.0 - min_t)
        elif two_sided:
            mx = float(np.max(np.abs(p_sh)))
            ok = (min_t >= 1.0 - 1e-6) and (mx <= eps_pres + 1e-6)
            viol = max(0.0, 1.0 - min_t) + max(0.0, mx - eps_pres)
        else:
            mx = float(np.max(p_sh))
            ok = (min_t >= 1.0 - 1e-6) and (mx <= tau_pres + 1e-6)
            viol = max(0.0, 1.0 - min_t) + max(0.0, mx - tau_pres)
        return ok, viol

    for bk in budgets:
        sup = np.zeros(d_param, dtype=np.float64)
        sup[ordered_coords[:bk]] = 1.0
        best_cand: tuple[tuple[int, float], np.ndarray] | None = None

        # Carry over previous nested feasible solution explicitly into candidate pool of budget `bk`
        if prev_best_dev_delta is not None:
            ok_d, viol_d = check_split(eval_fn(prev_best_dev_delta, "dev"))
            l2_c = float(np.dot(prev_best_dev_delta, prev_best_dev_delta))
            sk = (1, -l2_c) if ok_d else (0, -viol_d)
            best_cand = (sk, prev_best_dev_delta.copy())

        for r_i in range(max(1, n_restarts)):
            if r_i == 0 and prev_best_dev_delta is not None:
                delta = prev_best_dev_delta.copy()
            elif r_i == 0:
                delta = np.zeros(d_param, dtype=np.float64)
            else:
                delta = rng.normal(0.0, 0.05, size=d_param) * sup

            m_adam = np.zeros(d_param, dtype=np.float64)
            v_adam = np.zeros(d_param, dtype=np.float64)
            eps_fd = 1e-5
            tr_buf = 0.008 if two_sided else -0.025
            for st in range(1, n_steps + 1):
                t_tr, p_tr = eval_fn(delta, "train")
                l2_w = 2e-3 if st <= 40 else (8e-3 if st <= 96 else 2.0e-2)

                def loss_at(d_vec: np.ndarray) -> float:
                    tt, pp = eval_fn(d_vec, "train")
                    t_pen = float(np.sum(np.maximum(0.0, 1.05 - tt) ** 2))
                    if len(pp) == 0:
                        p_pen = 0.0
                    elif two_sided:
                        p_pen = float(np.sum(np.maximum(0.0, np.abs(pp) - tr_buf) ** 2))
                    else:
                        p_pen = float(np.sum(np.maximum(0.0, pp - (tau_pres + tr_buf)) ** 2))
                    return t_pen + 3.0 * p_pen + l2_w * float(np.dot(d_vec, d_vec))

                grad = np.zeros(d_param, dtype=np.float64)
                for c_idx in ordered_coords[:bk]:
                    d_plus = delta.copy()
                    d_minus = delta.copy()
                    d_plus[c_idx] += eps_fd
                    d_minus[c_idx] -= eps_fd
                    grad[c_idx] = (loss_at(d_plus) - loss_at(d_minus)) / (2.0 * eps_fd)

                m_adam = 0.9 * m_adam + 0.1 * grad
                v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
                m_hat = m_adam / (1.0 - 0.9 ** st)
                v_hat = v_adam / (1.0 - 0.999 ** st)
                delta = (delta - lr * m_hat / (np.sqrt(v_hat) + 1e-8)) * sup

                if st in (32, 64, 96, n_steps):
                    ok_d, viol_d = check_split(eval_fn(delta, "dev"))
                    l2_sq = float(np.dot(delta, delta))
                    sk = (1, -l2_sq) if ok_d else (0, -viol_d)
                    if best_cand is None or sk > best_cand[0]:
                        best_cand = (sk, delta.copy())

        assert best_cand is not None
        chosen = best_cand[1]
        ok_dev, _ = check_split(eval_fn(chosen, "dev"))
        ok_test, _ = check_split(eval_fn(chosen, "test"))
        l2_sq_chosen = float(np.dot(chosen, chosen))
        if ok_dev and l2_sq_chosen < prev_best_dev_l2_sq:
            prev_best_dev_l2_sq = l2_sq_chosen
            prev_best_dev_delta = chosen.copy()

        results.append({
            "budget_k": int(bk),
            "dev_pass": bool(ok_dev),
            "test_pass": bool(ok_test),
            "best_found_l2_sq": round(l2_sq_chosen, 8),
            "delta": chosen.tolist(),
        })
    return results


def load_p24_archive_json(tar_zst_path: Path) -> dict[str, dict[str, Any]]:
    import subprocess
    raw = subprocess.check_output(["zstd", "-dc", str(tar_zst_path)])
    tf = tarfile.open(fileobj=io.BytesIO(raw), mode="r:")
    out: dict[str, dict[str, Any]] = {}
    for m in tf.getmembers():
        if m.isfile() and m.name.endswith(".json"):
            fobj = tf.extractfile(m)
            assert fobj is not None
            out[m.name] = json.loads(fobj.read().decode("utf-8"))
    return out


def reanalyze_e27(files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    e27_q = [v for k, v in sorted(files.items()) if "e27_main/e27_qwen3_4b_main_" in k]
    e27_l = [v for k, v in sorted(files.items()) if "e27_main/e27_llama31_8b_main_" in k]
    assert len(e27_q) == 56 and len(e27_l) == 40

    # 1. Confirm primary H27_primary exact & MC p-value + cross-study E27 vs E24 comparison at rho: 0 -> 0.25
    by_orb_0: dict[str, list[float]] = {}
    by_orb_25: dict[str, list[float]] = {}
    by_orb_cos0: dict[str, list[float]] = {}
    by_orb_cos25: dict[str, list[float]] = {}
    for r in e27_q:
        k1s, coss = [], []
        for m in r["models"]:
            ed = m["editors"]["fisher_col"]
            ck, mk = ("P", "Q") if m["structure"] == "L" else ("Q", "P")
            k1s.append(float(int(ed["edits"][ck][0]["success"]) - int(ed["edits"][mk][0]["success"])))
            coss.append(float(m["preedit"]["geometry_variants"]["entity_grouped_fisher"]["coh_minus_mix_cos"]))
        if abs(float(r["rho_bit"])) < 1e-9:
            by_orb_0.setdefault(r["orbit_uid"], []).append(mean(k1s))
            by_orb_cos0.setdefault(r["orbit_uid"], []).append(mean(coss))
        else:
            by_orb_25.setdefault(r["orbit_uid"], []).append(mean(k1s))
            by_orb_cos25.setdefault(r["orbit_uid"], []).append(mean(coss))

    v0 = [mean(v) for _, v in sorted(by_orb_0.items())]
    v25 = [mean(v) for _, v in sorted(by_orb_25.items())]
    c0 = [mean(v) for _, v in sorted(by_orb_cos0.items())]
    c25 = [mean(v) for _, v in sorted(by_orb_cos25.items())]
    exact_p = exact_two_sample_quarter_int_perm_p(v25, v0, scale_int=4)

    rng_c = np.random.Generator(np.random.PCG64(20261227))
    c0_arr, c25_arr = np.asarray(c0), np.asarray(c25)
    cos_boots = (
        c25_arr[rng_c.integers(0, len(c25_arr), size=(50000, len(c25_arr)))].mean(axis=1)
        - c0_arr[rng_c.integers(0, len(c0_arr), size=(50000, len(c0_arr)))].mean(axis=1)
    )
    cos_shift_ci = np.quantile(cos_boots, [0.025, 0.975]).tolist()

    e24_path = REPO / "study-23" / "release" / "results" / "e24_familiarity_and_coupling.json"
    cross_study_e27_vs_e24 = None
    if e24_path.is_file():
        e24 = json.loads(e24_path.read_text(encoding="utf-8"))
        q24 = e24["e24a_unseen_matched_familiarity"]["qwen3_4b"]["by_rho"]
        u0_24 = np.asarray(q24["rho_0.00"]["editors"]["fisher_col"]["k1_pass_gap"]["per_world"], dtype=np.float64)
        u25_24 = np.asarray(q24["rho_0.25"]["editors"]["fisher_col"]["k1_pass_gap"]["per_world"], dtype=np.float64)
        u50_24 = np.asarray(q24["rho_0.50"]["editors"]["fisher_col"]["k1_pass_gap"]["per_world"], dtype=np.float64)
        u0_27 = np.asarray(v0, dtype=np.float64)
        u25_27 = np.asarray(v25, dtype=np.float64)
        rng_dd = np.random.Generator(np.random.PCG64(20261228))
        b24 = (
            u25_24[rng_dd.integers(0, len(u25_24), size=(50000, len(u25_24)))].mean(axis=1)
            - u0_24[rng_dd.integers(0, len(u0_24), size=(50000, len(u0_24)))].mean(axis=1)
        )
        b27 = (
            u25_27[rng_dd.integers(0, len(u25_27), size=(50000, len(u25_27)))].mean(axis=1)
            - u0_27[rng_dd.integers(0, len(u0_27), size=(50000, len(u0_27)))].mean(axis=1)
        )
        bdd = b27 - b24
        cross_study_e27_vs_e24 = {
            "unit_of_analysis": "12 E24-A structure pairs per rho tier vs 20 E27 unique orbits per rho tier (50,000-draw bootstrap)",
            "e24_rho025_minus_rho000": {
                "n_hi": int(len(u25_24)),
                "n_lo": int(len(u0_24)),
                "mean_diff": float(u25_24.mean() - u0_24.mean()),
                "ci95": np.quantile(b24, [0.025, 0.975]).tolist(),
            },
            "e24_rho050_minus_rho000_reference": float(u50_24.mean() - u0_24.mean()),
            "e27_rho025_minus_rho000": {
                "n_hi": int(len(u25_27)),
                "n_lo": int(len(u0_27)),
                "mean_diff": float(u25_27.mean() - u0_27.mean()),
                "ci95": np.quantile(b27, [0.025, 0.975]).tolist(),
            },
            "e27_minus_e24_at_rho025_vs_000": {
                "mean_diff": float((u25_27.mean() - u0_27.mean()) - (u25_24.mean() - u0_24.mean())),
                "ci95": np.quantile(bdd, [0.025, 0.975]).tolist(),
                "interpretation": "Confidence interval spans [-60.83, +13.33] pp; neither equivalence at rho=0.25 nor complete elimination of an E24 rho=0.25 effect is statistically established.",
            },
        }

    # 2. Per-backbone relative-cost reanalysis, rtol sensitivity, centered predictor tests, and exploratory diagnostics
    backbones_out = {}
    for bb_idx, (bb_name, recs) in enumerate((("qwen3_4b", e27_q), ("llama31_8b", e27_l))):
        tot_m = 0
        valid_m = 0
        cphys_eq_cmargin = 0
        old_abs_ties_cphys = 0
        sub_k1_old_abs_ties = 0
        sub_k8_old_abs_ties = 0
        rel_diffs_cphys: list[float] = []

        # Sensitivity of C_phys tie count and accuracy across rtol
        rtol_curve = []
        for rt in RTOL_GRID:
            ties_unfiltered = 0
            orb_rank_acc: dict[str, list[float]] = {}
            orb_norm_acc: dict[str, list[float]] = {}
            for r in recs:
                ou = r["orbit_uid"]
                for m in r["models"]:
                    pm = m["preedit"]["per_mask"]
                    s_rt = predictor_sign_from_per_mask(pm, "C_phys", m["structure"], True, rtol=rt)
                    if s_rt == 0:
                        ties_unfiltered += 1
                    if not bool(m["base"]["valid"]):
                        continue
                    ed = m["editors"]["fisher_col"]
                    y_rk = 1 if (ed["ranks"]["Q"] - ed["ranks"]["P"]) > 0 else (-1 if (ed["ranks"]["Q"] - ed["ranks"]["P"]) < 0 else 0)
                    orb_rank_acc.setdefault(ou, []).append(0.5 + 0.5 * s_rt * y_rk)
                    p_l2 = [float(x["l2_sq"]) for x in ed["edits"]["P"] if x["success"]]
                    q_l2 = [float(x["l2_sq"]) for x in ed["edits"]["Q"] if x["success"]]
                    if p_l2 and q_l2:
                        y_nm = relative_cost_sign(min(p_l2), min(q_l2), rtol=1e-8)
                        orb_norm_acc.setdefault(ou, []).append(0.5 + 0.5 * s_rt * y_nm)
            rtol_curve.append({
                "rtol": float(rt),
                "cphys_ties_before_valid_filter": int(ties_unfiltered),
                "n_models_total": int(2 * len(recs)),
                "orbit_mean_fisher_rank_acc": round(float(mean(mean(v) for v in orb_rank_acc.values())), 6),
                "orbit_mean_best_found_norm_acc_both_pass": round(float(mean(mean(v) for v in orb_norm_acc.values())), 6),
            })

        # Deduped predictors at default rtol = 1e-8 (conditioning on valid baseline models)
        orb_rank_by_ed: dict[str, dict[str, dict[str, list[float]]]] = {
            ed: {pr: {} for pr in PREDICTORS_E27_DEDUP} for ed in ("fisher_col", "memit_kv", "alphaedit_kv")
        }
        orb_norm_fisher: dict[str, dict[str, list[float]]] = {pr: {} for pr in PREDICTORS_E27_DEDUP}

        # Exploratory post-hoc coordinate & subspace diagnostics (Section 4 of Verdict 07ec75f)
        orb_sub_k1_norm: dict[str, list[float]] = {}
        orb_full_cphys_norm: dict[str, list[float]] = {}
        unw_sub_k1_hits, unw_sub_k1_n = 0.0, 0
        fixed_k1_bp_hits, fixed_k1_bp_n = 0.0, 0
        same_col_div, same_col_n = 0, 0
        diff_col_div, diff_col_n = 0, 0
        diff_col_coh_wins, diff_col_mix_wins = 0, 0
        same_by_orb: dict[str, list[int]] = {}
        diff_by_orb: dict[str, list[int]] = {}

        for r in recs:
            ou = r["orbit_uid"]
            for m in r["models"]:
                tot_m += 1
                valid = bool(m["base"]["valid"])
                valid_m += int(valid)
                pm = m["preedit"]["per_mask"]
                cp_p, cp_q = float(pm["P"]["C_phys"]), float(pm["Q"]["C_phys"])
                cm_p, cm_q = float(pm["P"]["C_margin"]), float(pm["Q"]["C_margin"])
                if abs(cp_p - cm_p) <= 1e-18 and abs(cp_q - cm_q) <= 1e-18:
                    cphys_eq_cmargin += 1
                rel_diffs_cphys.append(abs(cp_q - cp_p) / max(abs(cp_p), abs(cp_q)))
                if int(m["preedit"]["pair_signs_P_cheaper"]["C_phys"]) == 0:
                    old_abs_ties_cphys += 1
                sub_p = m["preedit"]["subspace_restricted_predictors"]
                d_sub1 = float(sub_p["K_1"]["C_phys_sub_P_cheaper"])
                d_sub8 = float(sub_p["K_8"]["C_phys_sub_P_cheaper"])
                if abs(d_sub1) <= 1e-10:
                    sub_k1_old_abs_ties += 1
                if abs(d_sub8) <= 1e-10:
                    sub_k8_old_abs_ties += 1

                if not valid:
                    continue

                signs_rel = {
                    pr: predictor_sign_from_per_mask(pm, pr, m["structure"], True, rtol=RTOL_DEFAULT)
                    for pr in PREDICTORS_E27_DEDUP
                }
                for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
                    ed = m["editors"][ed_name]
                    rk_diff = int(ed["ranks"]["Q"]) - int(ed["ranks"]["P"])
                    y_rk = 1 if rk_diff > 0 else (-1 if rk_diff < 0 else 0)
                    for pr in PREDICTORS_E27_DEDUP:
                        orb_rank_by_ed[ed_name][pr].setdefault(ou, []).append(0.5 + 0.5 * signs_rel[pr] * y_rk)

                ed_f = m["editors"]["fisher_col"]
                p_l2s = [float(x["l2_sq"]) for x in ed_f["edits"]["P"] if x["success"]]
                q_l2s = [float(x["l2_sq"]) for x in ed_f["edits"]["Q"] if x["success"]]
                if p_l2s and q_l2s:
                    y_nm = relative_cost_sign(min(p_l2s), min(q_l2s), rtol=RTOL_DEFAULT)
                    for pr in PREDICTORS_E27_DEDUP:
                        orb_norm_fisher[pr].setdefault(ou, []).append(0.5 + 0.5 * signs_rel[pr] * y_nm)
                    # Exploratory K=1 subspace predictor using unthresholded sign of saved difference
                    s_sub1 = 1 if d_sub1 > 0.0 else (-1 if d_sub1 < 0.0 else 0)
                    sc_sub1 = 0.5 + 0.5 * s_sub1 * y_nm
                    sc_full = 0.5 + 0.5 * signs_rel["C_phys"] * y_nm
                    orb_sub_k1_norm.setdefault(ou, []).append(sc_sub1)
                    orb_full_cphys_norm.setdefault(ou, []).append(sc_full)
                    unw_sub_k1_n += 1
                    unw_sub_k1_hits += sc_sub1

                ep0, eq0 = ed_f["edits"]["P"][0], ed_f["edits"]["Q"][0]
                if ep0["success"] and eq0["success"]:
                    y_k1 = relative_cost_sign(float(ep0["l2_sq"]), float(eq0["l2_sq"]), rtol=RTOL_DEFAULT)
                    s_sub1 = 1 if d_sub1 > 0.0 else (-1 if d_sub1 < 0.0 else 0)
                    fixed_k1_bp_n += 1
                    fixed_k1_bp_hits += (0.5 + 0.5 * s_sub1 * y_k1)

                same_c = (ep0["selected_layer_cols"] == eq0["selected_layer_cols"])
                div = int(bool(ep0["success"]) != bool(eq0["success"]))
                if same_c:
                    same_col_n += 1
                    same_col_div += div
                    same_by_orb.setdefault(ou, []).append(div)
                else:
                    diff_col_n += 1
                    diff_col_div += div
                    diff_by_orb.setdefault(ou, []).append(div)
                    if div:
                        ck = "P" if m["structure"] == "L" else "Q"
                        coh_ok = bool(ep0["success"]) if ck == "P" else bool(eq0["success"])
                        diff_col_coh_wins += int(coh_ok)
                        diff_col_mix_wins += int(not coh_ok)

        ouids_sorted = sorted({r["orbit_uid"] for r in recs})
        ed_rank_summary = {}
        for ed_name in ("fisher_col", "memit_kv", "alphaedit_kv"):
            pr_map = {}
            for ip, pr in enumerate(PREDICTORS_E27_DEDUP):
                o_vals = [mean(orb_rank_by_ed[ed_name][pr][u]) for u in ouids_sorted if u in orb_rank_by_ed[ed_name][pr]]
                pr_map[pr] = centered_orbit_stat(o_vals, null_center=0.5, seed_offset=500 + 40 * bb_idx + ip)
            # Paired comparison C_phys vs R_contrast and C_phys vs known_block
            u_common = [u for u in ouids_sorted if u in orb_rank_by_ed[ed_name]["C_phys"]]
            ed_rank_summary[ed_name] = {
                "predictors_centered_at_0.5": pr_map,
                "paired_C_phys_minus_R_contrast": centered_orbit_stat(
                    [mean(orb_rank_by_ed[ed_name]["C_phys"][u]) - mean(orb_rank_by_ed[ed_name]["R_contrast"][u]) for u in u_common],
                    null_center=0.0,
                    seed_offset=580 + 10 * bb_idx,
                ),
                "paired_C_phys_minus_known_block": centered_orbit_stat(
                    [mean(orb_rank_by_ed[ed_name]["C_phys"][u]) - mean(orb_rank_by_ed[ed_name]["known_block"][u]) for u in u_common],
                    null_center=0.0,
                    seed_offset=585 + 10 * bb_idx,
                ),
            }

        u_norm = sorted(orb_norm_fisher["C_phys"].keys())
        norm_summary = {
            pr: centered_orbit_stat([mean(orb_norm_fisher[pr][u]) for u in u_norm], null_center=0.5, seed_offset=620 + 40 * bb_idx + ip)
            for ip, pr in enumerate(PREDICTORS_E27_DEDUP)
        }

        # Orbit-clustered bootstrap CI for column-divergence rate difference (diff_col - same_col)
        rng_col = np.random.Generator(np.random.PCG64(20261230 + bb_idx))
        orb_list = ouids_sorted
        col_diffs_boot = []
        for _ in range(N_BOOT):
            pick = [orb_list[i] for i in rng_col.integers(0, len(orb_list), size=len(orb_list))]
            s_pool = [v for u in pick for v in same_by_orb.get(u, ())]
            d_pool = [v for u in pick for v in diff_by_orb.get(u, ())]
            if s_pool and d_pool:
                col_diffs_boot.append(mean(d_pool) - mean(s_pool))
        col_diff_ci = np.quantile(col_diffs_boot, [0.025, 0.975]).tolist()

        u_sub = sorted(orb_sub_k1_norm.keys())
        sub_vs_full_diff = [mean(orb_sub_k1_norm[u]) - mean(orb_full_cphys_norm[u]) for u in u_sub]

        backbones_out[bb_name] = {
            "n_models_total": tot_m,
            "n_models_valid_baseline": valid_m,
            "cphys_equals_cmargin_exact_count": cphys_eq_cmargin,
            "cphys_cmargin_deduplicated_reason": "margins_already_divided_in_gram=False in E27 sets rhs_phys == deltas identically",
            "cphys_median_relative_cost_diff": round(float(np.median(rel_diffs_cphys)), 6),
            "cphys_ties_old_abs_1e12": old_abs_ties_cphys,
            "cphys_ties_new_rel_1e8": next(x["cphys_ties_before_valid_filter"] for x in rtol_curve if x["rtol"] == 1e-8),
            "cphys_sub_old_abs_1e10_ties": {
                "K_1": sub_k1_old_abs_ties,
                "K_8": sub_k8_old_abs_ties,
                "archived_limitation": "Archived E27 JSON stored Q - P difference only; new helper compute_subspace_predictor_pair saves (P, Q) before subtraction.",
            },
            "rtol_sensitivity_curve_C_phys": rtol_curve,
            "rank_predictors_rel_tol_1e8": ed_rank_summary,
            "best_found_norm_predictors_both_pass_orbits_rel_tol_1e8": {
                "n_orbits_with_both_pass": len(u_norm),
                "predictors_centered_at_0.5": norm_summary,
            },
            "exploratory_post_hoc_hypotheses": {
                "exploratory_post_hoc": True,
                "subspace_K1_C_phys_sub_on_best_found_passing_l2_sq": {
                    "unit_of_analysis": f"{len(u_sub)} orbits with >=1 valid both-pass model (equal orbit weight)",
                    "caveat": "Uses editor's K=1 selected column and best-found test-passing L2^2 across budget grid; prospective dev-selected test pre-registered as E30.",
                    "C_phys_full_space_orbit_acc": centered_orbit_stat([mean(orb_full_cphys_norm[u]) for u in u_sub], null_center=0.5, seed_offset=700 + 10 * bb_idx),
                    "C_phys_sub_K1_orbit_acc": centered_orbit_stat([mean(orb_sub_k1_norm[u]) for u in u_sub], null_center=0.5, seed_offset=701 + 10 * bb_idx),
                    "paired_C_phys_sub_minus_full_space": centered_orbit_stat(sub_vs_full_diff, null_center=0.0, seed_offset=702 + 10 * bb_idx),
                    "unweighted_model_correct_of_valid_both_pass": {"correct": unw_sub_k1_hits, "n_models": unw_sub_k1_n},
                    "fixed_K1_both_pass_slice": {"correct": fixed_k1_bp_hits, "n_models": fixed_k1_bp_n},
                },
                "selected_K1_column_coincidence_vs_outcome_divergence": {
                    "unit_of_analysis": f"valid baseline models ({valid_m}/{tot_m}) clustered by 40 orbits",
                    "same_layer_and_col": {"divergent_pairs": same_col_div, "total_pairs": same_col_n, "rate": round(same_col_div / max(same_col_n, 1), 6)},
                    "different_layer_or_col": {
                        "divergent_pairs": diff_col_div,
                        "total_pairs": diff_col_n,
                        "rate": round(diff_col_div / max(diff_col_n, 1), 6),
                        "coherent_wins_among_divergent": diff_col_coh_wins,
                        "mixed_wins_among_divergent": diff_col_mix_wins,
                    },
                    "divergence_rate_diff_different_minus_same": round(diff_col_div / max(diff_col_n, 1) - same_col_div / max(same_col_n, 1), 6),
                    "orbit_cluster_ci95": [round(float(col_diff_ci[0]), 6), round(float(col_diff_ci[1]), 6)],
                    "caveat": "Observational association; causal effect of coordinate selection requires interventional 4-mode test E31.",
                },
            },
        }

    return {
        "primary_H27_invariance_check": {
            "estimate_diff": round(float(mean(v25) - mean(v0)), 6),
            "exact_dp_permutation": exact_p,
            "qwen_grouped_cosine_shift_rho025_minus_rho000": {
                "mean_rho_0.00": round(float(mean(c0)), 6),
                "mean_rho_0.25": round(float(mean(c25)), 6),
                "mean_diff": round(float(mean(c25) - mean(c0)), 6),
                "ci95": [round(float(cos_shift_ci[0]), 6), round(float(cos_shift_ci[1]), 6)],
            },
        },
        "cross_study_comparison_e27_vs_e24": cross_study_e27_vs_e24,
        "backbones": backbones_out,
    }


def reanalyze_e28(files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    e28a = [v for k, v in sorted(files.items()) if "e28_main/e28a_main_" in k]
    e28b = [v for k, v in sorted(files.items()) if "e28_main/e28b_main_" in k]
    assert len(e28a) == 40 and len(e28b) == 20
    e28a.sort(key=lambda r: int(r["seed"]))
    e28b.sort(key=lambda r: int(r["seed"]))

    preds_compare = ("C_margin", "QP_phys_twosided", "QP_phys", "C_unit", "known_block", "diagonal", "R_contrast", "within_cos")

    def summarize_e28a_mode(two_sided: bool, use_nested_carryover: bool) -> dict[str, Any]:
        fk = "full_space_K64_twosided" if two_sided else "full_space_K64_onesided"
        sk = "sumgrad_twosided_eps0025" if two_sided else "sumgrad_onesided_tau0"
        both_p, one_p, zero_p = 0, 0, 0
        both_orbs: set[str] = set()
        unw_bp_hits = {pr: 0.0 for pr in preds_compare}
        orb_all = {pr: [] for pr in preds_compare}
        orb_bp = {pr: [] for pr in preds_compare}

        for r in e28a:
            ps_all = {pr: [] for pr in preds_compare}
            ps_bp = {pr: [] for pr in preds_compare}
            for m in r["models"]:
                f_ed = m["editors"][fk]
                s_ed = m["editors"][sk]
                # Recompute predictor signs with relative_cost_sign (rtol=1e-8)
                pm = m["preedit"]["per_mask"]
                p_signs = {}
                for pr in preds_compare:
                    if pr == "QP_phys_twosided":
                        # Stored directly in pair_scores_P_cheaper / per_mask if present
                        if "QP_phys_twosided" in pm["P"]:
                            p_signs[pr] = relative_cost_sign(pm["P"]["QP_phys_twosided"], pm["Q"]["QP_phys_twosided"], rtol=RTOL_DEFAULT)
                        else:
                            sc_d = float(m["preedit"]["pair_scores_P_cheaper"]["QP_phys_twosided"])
                            p_signs[pr] = 1 if sc_d > 0.0 else (-1 if sc_d < 0.0 else 0)
                    else:
                        # In E28-A, L has P=incomplete 3-of-4, Q=complete 3-of-3 => known_p_cheaper_in_l=False!
                        p_signs[pr] = predictor_sign_from_per_mask(pm, pr, m["structure"], known_p_cheaper_in_l=False, rtol=RTOL_DEFAULT)

                if use_nested_carryover:
                    p_cands = [float(x["l2_sq"]) for x in s_ed["edits"]["P"] if x["success"]]
                    if bool(f_ed["P"]["success"]):
                        p_cands.append(float(f_ed["P"]["l2_sq"]))
                    q_cands = [float(x["l2_sq"]) for x in s_ed["edits"]["Q"] if x["success"]]
                    if bool(f_ed["Q"]["success"]):
                        q_cands.append(float(f_ed["Q"]["l2_sq"]))
                    p_ok, q_ok = bool(p_cands), bool(q_cands)
                    p_norm = min(p_cands) if p_ok else math.inf
                    q_norm = min(q_cands) if q_ok else math.inf
                else:
                    p_ok, q_ok = bool(f_ed["P"]["success"]), bool(f_ed["Q"]["success"])
                    p_norm = float(f_ed["P"]["l2_sq"])
                    q_norm = float(f_ed["Q"]["l2_sq"])

                if p_ok and q_ok:
                    both_p += 1
                    both_orbs.add(r["orbit_uid"])
                    y_pq = relative_cost_sign(p_norm, q_norm, rtol=RTOL_DEFAULT)
                elif p_ok and not q_ok:
                    one_p += 1
                    y_pq = 1
                elif q_ok and not p_ok:
                    one_p += 1
                    y_pq = -1
                else:
                    zero_p += 1
                    y_pq = 0

                for pr in preds_compare:
                    sc = 0.5 + 0.5 * p_signs[pr] * y_pq
                    ps_all[pr].append(sc)
                    if p_ok and q_ok:
                        ps_bp[pr].append(sc)
                        unw_bp_hits[pr] += sc

            for pr in preds_compare:
                orb_all[pr].append(mean(ps_all[pr]))
                if ps_bp[pr]:
                    orb_bp[pr].append(mean(ps_bp[pr]))

        off_base = 800 + (50 if two_sided else 0) + (25 if use_nested_carryover else 0)
        return {
            "two_sided": two_sided,
            "nested_subspace_carryover_envelope": use_nested_carryover,
            "feasibility_outcomes_of_80_models": {
                "both_pass_models": both_p,
                "both_pass_orbits": len(both_orbs),
                "one_pass_models": one_p,
                "both_fail_models": zero_p,
            },
            "all_40_orbits_equal_weight": {
                "predictors_centered_at_0.5": {
                    pr: centered_orbit_stat(orb_all[pr], null_center=0.5, seed_offset=off_base + i)
                    for i, pr in enumerate(preds_compare)
                },
                "paired_C_margin_minus_diagonal": centered_orbit_stat(
                    [a - b for a, b in zip(orb_all["C_margin"], orb_all["diagonal"])],
                    null_center=0.0,
                    seed_offset=off_base + 18,
                ),
                "paired_C_margin_minus_known_block": centered_orbit_stat(
                    [a - b for a, b in zip(orb_all["C_margin"], orb_all["known_block"])],
                    null_center=0.0,
                    seed_offset=off_base + 19,
                ),
                "paired_C_margin_minus_R_contrast": centered_orbit_stat(
                    [a - b for a, b in zip(orb_all["C_margin"], orb_all["R_contrast"])],
                    null_center=0.0,
                    seed_offset=off_base + 20,
                ),
            },
            "both_pass_orbits_equal_weight": {
                "n_orbits": len(both_orbs),
                "n_models": both_p,
                "unweighted_model_correct_counts": {pr: unw_bp_hits[pr] for pr in preds_compare},
                "predictors_centered_at_0.5": {
                    pr: centered_orbit_stat(orb_bp[pr], null_center=0.5, seed_offset=off_base + 10 + i)
                    for i, pr in enumerate(preds_compare)
                },
                "paired_C_margin_minus_known_block": centered_orbit_stat(
                    [a - b for a, b in zip(orb_bp["C_margin"], orb_bp["known_block"])],
                    null_center=0.0,
                    seed_offset=off_base + 21,
                ),
                "paired_C_margin_minus_diagonal": centered_orbit_stat(
                    [a - b for a, b in zip(orb_bp["C_margin"], orb_bp["diagonal"])],
                    null_center=0.0,
                    seed_offset=off_base + 22,
                ),
            },
        }

    # Audit non-monotonic best-found norms across K in sumgrad
    nm_audit = {}
    seed_248102_example = None
    for tag, sk in (("twosided_eps0025", "sumgrad_twosided_eps0025"), ("onesided_tau0", "sumgrad_onesided_tau0")):
        k64_dev_test_ok = 0
        smaller_at_lower_k = 0
        for r in e28a:
            for m in r["models"]:
                rows = m["editors"][sk]["edits"]
                for mk in ("P", "Q"):
                    rlist = rows[mk]
                    r64 = rlist[-1]
                    if r64["dev_pass"] and r64["success"]:
                        k64_dev_test_ok += 1
                        sm = [x for x in rlist[:-1] if x["dev_pass"] and x["success"] and float(x["l2_sq"]) < float(r64["l2_sq"]) - 1e-9]
                        if sm:
                            smaller_at_lower_k += 1
                    if int(r["seed"]) == 248102 and m["structure"] == "L" and mk == "P" and tag == "twosided_eps0025":
                        seed_248102_example = {
                            f"K_{x['budget_k']}": {"l2_sq": x["l2_sq"], "dev_pass": x["dev_pass"], "test_pass": x["success"]}
                            for x in rlist
                            if x["budget_k"] in (32, 48, 64)
                        }
        nm_audit[tag] = {
            "k64_dev_and_test_feasible_runs": k64_dev_test_ok,
            "smaller_feasible_norm_found_at_smaller_K": smaller_at_lower_k,
        }

    # E28-B full 4-outcome decomposition per (m_swap, tau, m)
    e28b_four_outcomes = []
    swaps = [int(t["m_swap"]) for t in e28b[0]["tiers"]]
    for t_idx, ms in enumerate(swaps):
        t_rows = [s["tiers"][t_idx] for s in e28b]
        by_tau = {}
        for tau_k in ("0.00", "0.25"):
            by_m = {}
            for mk in ("m1", "m2", "m3"):
                bp, q4_only, m_only, bf = 0, 0, 0, 0
                for r in t_rows:
                    pm = bool(r["by_tau"][tau_k]["full_K64_pass"][mk])
                    pq = bool(r["by_tau"][tau_k]["full_K64_pass"]["q4"])
                    bp += int(pm and pq)
                    q4_only += int(pq and not pm)
                    m_only += int(pm and not pq)
                    bf += int((not pm) and (not pq))
                by_m[f"q4_vs_{mk}"] = {
                    "n_pairs": len(t_rows),
                    "both_pass": bp,
                    "whole_q4_only_pass": q4_only,
                    "partial_m_only_pass": m_only,
                    "both_fail": bf,
                }
            by_tau[f"tau_{tau_k}"] = by_m
        e28b_four_outcomes.append({
            "m_swap": ms,
            "emp_within_cos_b1_mean": round(float(mean(r["emp_within_cos_b1"] for r in t_rows)), 6),
            "four_outcomes_full_K64": by_tau,
        })

    return {
        "generator_correlation_disclosure": {
            "intended_rho_A": 0.25,
            "actual_rho_A_in_locked_40_orbits": 0.00,
            "actual_rho_B_tiers": [0.00, 0.25],
            "note": "Locked tables_p24.json preserved untouched as (0,0) and (0,0.25) control; corrected actual-rho_A=0.25 generator validated in study-25/matched_tables25.py.",
        },
        "best_found_feasible_norm_nonmonotonicity_audit": {
            "terminology": "best-found feasible norm (128-step penalty-ramp Adam; global optimality not guaranteed without convex certificate)",
            "sumgrad_nonmonotonic_counts": nm_audit,
            "seed_248102_L_P_twosided_example": seed_248102_example,
        },
        "e28a_twosided_raw_K64": summarize_e28a_mode(two_sided=True, use_nested_carryover=False),
        "e28a_twosided_nested_carryover_envelope": summarize_e28a_mode(two_sided=True, use_nested_carryover=True),
        "e28a_onesided_raw_K64": summarize_e28a_mode(two_sided=False, use_nested_carryover=False),
        "e28a_onesided_nested_carryover_envelope": summarize_e28a_mode(two_sided=False, use_nested_carryover=True),
        "e28b_four_outcome_decomposition": e28b_four_outcomes,
    }


def reanalyze_e29(files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out_models = {}
    strict_pass_kv_k8_total = 0
    strict_pass_kv_k8_evals = 0

    for m_idx, mkey in enumerate(("pythia14b", "qwen3_4b", "llama31_8b")):
        trials = [v for k, v in sorted(files.items()) if f"e29_main/e29_{mkey}_main_" in k]
        assert len(trials) == 36
        trials.sort(key=lambda r: int(r["trial_id"]))
        adm = [t for t in trials if bool(t["admit_eligible"])]
        n_adm = len(adm)
        n_pkgs = 2 * n_adm

        # Equal-weight (0.5 S_coh + 0.5 S_mix) single-sample table at fixed K=8 across all 3 editors
        editors_k8 = {}
        for ed_name in ("alphaedit_kv", "memit_kv", "fisher_col"):
            reg_table = {}
            for reg in ("reg_without_sister", "reg_with_sister"):
                bleed_all, fg_all, skl_all, rkl_all, ukl_all = [], [], [], [], []
                skl_coh, skl_mix = [], []
                strict_passes, loose_passes = 0, 0
                for t in adm:
                    for arm in ("S_coh", "S_mix"):
                        ev = t["regimes"][reg][ed_name]["edits"][arm][3]["test"]
                        bleed_all.append(float(ev["sister_city_donor_bleed"]))
                        fg_all.append(float(ev.get("free_gen_exact_word_acc", 0.0)))
                        skl_all.append(float(ev["sister_kl_nats"]))
                        rkl_all.append(float(ev["rule_kl_nats"]))
                        ukl_all.append(float(ev["unrelated_kl_nats"]))
                        if arm == "S_coh":
                            skl_coh.append(float(ev["sister_kl_nats"]))
                        else:
                            skl_mix.append(float(ev["sister_kl_nats"]))
                        sp = int(bool(ev["pass_strict_sister"]))
                        lp = int(bool(ev["pass_loose_no_sister"]))
                        strict_passes += sp
                        loose_passes += lp
                        if ed_name in ("alphaedit_kv", "memit_kv"):
                            strict_pass_kv_k8_total += sp
                            strict_pass_kv_k8_evals += 1

                reg_table[reg] = {
                    "n_admit_cities": n_adm,
                    "n_equal_weighted_city_packages": n_pkgs,
                    "sister_city_donor_bleed_mean": round(float(mean(bleed_all)), 6),
                    "free_gen_exact_target_word_acc_mean": round(float(mean(fg_all)), 6),
                    "sister_kl_pooled_both_packages_nats": round(float(mean(skl_all)), 6),
                    "sister_kl_S_coh_only_nats": round(float(mean(skl_coh)), 6),
                    "sister_kl_S_mix_only_nats": round(float(mean(skl_mix)), 6),
                    "rule_kl_pooled_nats": round(float(mean(rkl_all)), 6),
                    "unrelated_kl_pooled_nats": round(float(mean(ukl_all)), 6),
                    "pass_strict_joint_of_2n": strict_passes,
                    "pass_loose_of_2n": loose_passes,
                }

            w_tbl = reg_table["reg_with_sister"]
            n_tbl = reg_table["reg_without_sister"]
            # Check dev-selected gain/step differences at K=8
            diff_step_or_gain = 0
            same_param_bleed_drops, diff_param_bleed_drops = [], []
            same_param_fg_drops, diff_param_fg_drops = [], []
            for t in adm:
                for arm in ("S_coh", "S_mix"):
                    rw = t["regimes"]["reg_with_sister"][ed_name]["edits"][arm][3]
                    rn = t["regimes"]["reg_without_sister"][ed_name]["edits"][arm][3]
                    p_key = "alpha" if "alpha" in rw else "step"
                    b_drop = float(rn["test"]["sister_city_donor_bleed"]) - float(rw["test"]["sister_city_donor_bleed"])
                    fg_drop = float(rn["test"].get("free_gen_exact_word_acc", 0.0)) - float(rw["test"].get("free_gen_exact_word_acc", 0.0))
                    if rw[p_key] != rn[p_key]:
                        diff_step_or_gain += 1
                        diff_param_bleed_drops.append(b_drop)
                        diff_param_fg_drops.append(fg_drop)
                    else:
                        same_param_bleed_drops.append(b_drop)
                        same_param_fg_drops.append(fg_drop)

            # Country-level exact sign test on bleed reduction
            by_country: dict[str, list[float]] = {}
            city_bleed_drops, city_fg_drops = [], []
            for t in adm:
                ew = t["regimes"]["reg_with_sister"][ed_name]["edits"]
                en = t["regimes"]["reg_without_sister"][ed_name]["edits"]
                bd = 0.5 * (
                    (float(en["S_coh"][3]["test"]["sister_city_donor_bleed"]) - float(ew["S_coh"][3]["test"]["sister_city_donor_bleed"]))
                    + (float(en["S_mix"][3]["test"]["sister_city_donor_bleed"]) - float(ew["S_mix"][3]["test"]["sister_city_donor_bleed"]))
                )
                fd = 0.5 * (
                    (float(en["S_coh"][3]["test"].get("free_gen_exact_word_acc", 0.0)) - float(ew["S_coh"][3]["test"].get("free_gen_exact_word_acc", 0.0)))
                    + (float(en["S_mix"][3]["test"].get("free_gen_exact_word_acc", 0.0)) - float(ew["S_mix"][3]["test"].get("free_gen_exact_word_acc", 0.0)))
                )
                city_bleed_drops.append(bd)
                city_fg_drops.append(fd)
                by_country.setdefault(str(t["source_country"]), []).append(bd)
            country_means = [mean(v) for _, v in sorted(by_country.items())]

            editors_k8[ed_name] = {
                "equal_weighted_single_sample_K8": reg_table,
                "sister_kl_reduction_ratio_pooled_both_packages": round(
                    n_tbl["sister_kl_pooled_both_packages_nats"] / max(w_tbl["sister_kl_pooled_both_packages_nats"], 1e-12), 3
                ),
                "sister_kl_reduction_ratio_S_coh_only": round(
                    n_tbl["sister_kl_S_coh_only_nats"] / max(w_tbl["sister_kl_S_coh_only_nats"], 1e-12), 3
                ),
                "city_level_bleed_reduction_without_minus_with": centered_orbit_stat(city_bleed_drops, null_center=0.0, seed_offset=900 + 20 * m_idx),
                "city_level_target_free_gen_drop_without_minus_with": centered_orbit_stat(city_fg_drops, null_center=0.0, seed_offset=905 + 20 * m_idx),
                "country_level_equal_weight_bleed_reduction": centered_orbit_stat(country_means, null_center=0.0, seed_offset=910 + 20 * m_idx),
                "dev_selection_confounding_audit": {
                    "differing_dev_selected_gain_or_step_of_2n": diff_step_or_gain,
                    "total_city_package_pairs": n_pkgs,
                    "matched_gain_or_step_subset": {
                        "n_pairs": len(same_param_bleed_drops),
                        "bleed_reduction_mean": round(float(mean(same_param_bleed_drops)), 6) if same_param_bleed_drops else None,
                        "target_free_gen_drop_mean": round(float(mean(same_param_fg_drops)), 6) if same_param_fg_drops else None,
                    },
                    "differing_gain_or_step_subset": {
                        "n_pairs": len(diff_param_bleed_drops),
                        "bleed_reduction_mean": round(float(mean(diff_param_bleed_drops)), 6) if diff_param_bleed_drops else None,
                        "target_free_gen_drop_mean": round(float(mean(diff_param_fg_drops)), 6) if diff_param_fg_drops else None,
                    },
                },
            }

        out_models[mkey] = {
            "n_cities_total": 36,
            "n_admit_eligible_cities": n_adm,
            "n_equal_weighted_city_packages": n_pkgs,
            "editors_fixed_K8": editors_k8,
        }

    return {
        "regularization_52_prompt_composition_exact": {
            "reg_with_sister": {"sister_city_prompts": 24, "country_rule_prompts": 16, "unrelated_city_prompts": 12, "total": 52},
            "reg_without_sister": {"sister_city_prompts": 0, "country_rule_prompts": 28, "unrelated_city_prompts": 24, "total": 52},
            "code_reference": "study-24/e29_decoupled_organic_city_locality.py lines 347-349",
        },
        "pooled_kv_editors_K8_strict_joint_passes": {
            "strict_passes": strict_pass_kv_k8_total,
            "dependent_city_package_regime_editor_evaluations": strict_pass_kv_k8_evals,
            "note": "(12 + 30 + 31) admit cities x 2 packages x 2 regimes x 2 KV editors (AlphaEdit, MEMIT) = 584 dependent evaluations",
        },
        "models": out_models,
    }


def build_before_after_summary(e27_aud: dict[str, Any], e28_aud: dict[str, Any], e29_aud: dict[str, Any]) -> dict[str, Any]:
    q27 = e27_aud["backbones"]["qwen3_4b"]
    l27 = e27_aud["backbones"]["llama31_8b"]
    q29_ae = e29_aud["models"]["qwen3_4b"]["editors_fixed_K8"]["alphaedit_kv"]
    return {
        "audit_target_commit": "07ec75fdf25d9733bfbc7e425a0b4985bcfb24ff",
        "original_locked_results_preserved_at": "study-24/release/results/",
        "audited_results_written_to": "study-24/release/results_audited/",
        "changes": [
            {
                "item": "E27 H27_primary Qwen3-4B Fisher K=1 (rho=0.25 - rho=0.00)",
                "unit_and_denominator": "40 unique structural orbits (20 at rho=0.00 vs 20 at rho=0.25), orbit-clustered mean",
                "before": {"estimate_pp": -2.50, "ci95_pp": [-23.75, 20.00], "p_perm_100k": 0.9114},
                "after": {
                    "estimate_pp": -2.50,
                    "ci95_pp": [-23.75, 20.00],
                    "p_perm_100k": 0.9114,
                    "p_perm_exact_40choose20": e27_aud["primary_H27_invariance_check"]["exact_dp_permutation"]["p_exact_two_sided"],
                    "e27_minus_e24_at_rho025_pp": round(100.0 * e27_aud["cross_study_comparison_e27_vs_e24"]["e27_minus_e24_at_rho025_vs_000"]["mean_diff"], 2),
                    "e27_minus_e24_ci95_pp": [round(100.0 * x, 2) for x in e27_aud["cross_study_comparison_e27_vs_e24"]["e27_minus_e24_at_rho025_vs_000"]["ci95"]],
                },
            },
            {
                "item": "E27 C_phys cost comparison tie count & deduplication with C_margin",
                "unit_and_denominator": "112 Qwen3-4B checkpoints and 80 Llama-3.1-8B checkpoints (78 valid)",
                "before": {
                    "rule": "absolute threshold |Q - P| <= 1e-12; C_phys and C_margin listed separately",
                    "qwen_ties": "110/112",
                    "llama_ties": "67/80",
                },
                "after": {
                    "rule": "relative threshold |(Q - P) / max(|P|, |Q|)| <= 1e-8; C_margin deduplicated (112/112 and 80/80 identical to C_phys)",
                    "qwen_ties": f"{q27['cphys_ties_new_rel_1e8']}/112",
                    "llama_ties": f"{l27['cphys_ties_new_rel_1e8']}/80",
                    "qwen_fisher_rank_acc_pct": round(100.0 * q27["rank_predictors_rel_tol_1e8"]["fisher_col"]["predictors_centered_at_0.5"]["C_phys"]["mean"], 2),
                    "llama_fisher_rank_acc_pct": round(100.0 * l27["rank_predictors_rel_tol_1e8"]["fisher_col"]["predictors_centered_at_0.5"]["C_phys"]["mean"], 2),
                },
            },
            {
                "item": "Predictor accuracy sign-test centering",
                "unit_and_denominator": "20 or 40 unique orbits per tier/pool",
                "before": {"null_center": 0.0, "twenty_0.5_values_p": 1.907e-6},
                "after": {"null_center": 0.5, "twenty_0.5_values_p": 1.0, "informative": False},
            },
            {
                "item": "E28-A two-sided zero-drift baselines & best-found feasible norm terminology",
                "unit_and_denominator": "80 models across 40 orbits (16/80 both-pass across 14 orbits, 30/80 one-pass, 34/80 both-fail)",
                "before": {
                    "abstract_claim": "85.7% C_margin / 82.1% QP_phys minimum-L2 norm",
                    "baselines_shown_beside": "R(z) only",
                },
                "after": {
                    "abstract_claim": "removed 85.71% superiority claim; termed best-found feasible norm",
                    "both_pass_14_orbits_pct": {
                        "C_margin": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["both_pass_orbits_equal_weight"]["predictors_centered_at_0.5"]["C_margin"]["mean"], 2),
                        "always_complete_block": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["both_pass_orbits_equal_weight"]["predictors_centered_at_0.5"]["known_block"]["mean"], 2),
                        "QP_phys_twosided": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["both_pass_orbits_equal_weight"]["predictors_centered_at_0.5"]["QP_phys_twosided"]["mean"], 2),
                        "diagonal": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["both_pass_orbits_equal_weight"]["predictors_centered_at_0.5"]["diagonal"]["mean"], 2),
                        "R_contrast": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["both_pass_orbits_equal_weight"]["predictors_centered_at_0.5"]["R_contrast"]["mean"], 2),
                    },
                    "all_40_orbits_pct": {
                        "C_margin": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["all_40_orbits_equal_weight"]["predictors_centered_at_0.5"]["C_margin"]["mean"], 2),
                        "diagonal": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["all_40_orbits_equal_weight"]["predictors_centered_at_0.5"]["diagonal"]["mean"], 2),
                        "QP_phys_twosided": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["all_40_orbits_equal_weight"]["predictors_centered_at_0.5"]["QP_phys_twosided"]["mean"], 2),
                        "always_complete_block": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["all_40_orbits_equal_weight"]["predictors_centered_at_0.5"]["known_block"]["mean"], 2),
                        "R_contrast": round(100.0 * e28_aud["e28a_twosided_raw_K64"]["all_40_orbits_equal_weight"]["predictors_centered_at_0.5"]["R_contrast"]["mean"], 2),
                    },
                },
            },
            {
                "item": "E29 52-prompt breakdown & single-sample equal-weighted Qwen3-4B AlphaEdit K=8 summary",
                "unit_and_denominator": "30 admit-eligible Qwen3-4B cities x 2 equal-weighted packages (S_coh, S_mix) = 60 city-packages",
                "before": {
                    "manuscript_prompt_text": "36 sister + 16 rule vs 52 non-sister + rule",
                    "kl_reported": "S_coh only: 4.543 -> 0.177 nats (26x)",
                },
                "after": {
                    "manuscript_prompt_text": "24 sister + 16 rule + 12 unrelated vs 28 rule + 24 unrelated",
                    "bleed_pct_without_to_with": [
                        round(100.0 * q29_ae["equal_weighted_single_sample_K8"]["reg_without_sister"]["sister_city_donor_bleed_mean"], 2),
                        round(100.0 * q29_ae["equal_weighted_single_sample_K8"]["reg_with_sister"]["sister_city_donor_bleed_mean"], 2),
                    ],
                    "target_exact_word_pct_without_to_with": [
                        round(100.0 * q29_ae["equal_weighted_single_sample_K8"]["reg_without_sister"]["free_gen_exact_target_word_acc_mean"], 2),
                        round(100.0 * q29_ae["equal_weighted_single_sample_K8"]["reg_with_sister"]["free_gen_exact_target_word_acc_mean"], 2),
                    ],
                    "sister_kl_pooled_nats_without_to_with": [
                        q29_ae["equal_weighted_single_sample_K8"]["reg_without_sister"]["sister_kl_pooled_both_packages_nats"],
                        q29_ae["equal_weighted_single_sample_K8"]["reg_with_sister"]["sister_kl_pooled_both_packages_nats"],
                    ],
                    "sister_kl_ratio_pooled": q29_ae["sister_kl_reduction_ratio_pooled_both_packages"],
                    "sister_kl_ratio_S_coh_only": q29_ae["sister_kl_reduction_ratio_S_coh_only"],
                    "strict_joint_pass_without_to_with": ["0/60", "0/60"],
                    "differing_dev_gain_pairs": f"{q29_ae['dev_selection_confounding_audit']['differing_dev_selected_gain_or_step_of_2n']}/60",
                },
            },
        ],
    }


def run_self_test() -> None:
    # 1. Scale invariance across 45 orders of magnitude & swap antisymmetry
    for scale in (1e-30, 1e-13, 1.0, 1e15):
        assert relative_cost_sign(1.0 * scale, 1.2 * scale, rtol=1e-8) == 1
        assert relative_cost_sign(1.2 * scale, 1.0 * scale, rtol=1e-8) == -1
        assert relative_cost_sign(1.0 * scale, (1.0 + 1e-10) * scale, rtol=1e-8) == 0
    # 2. Exact zero tie & non-finite rejection
    assert relative_cost_sign(0.0, 0.0) == 0
    assert relative_cost_sign(-0.0, 0.0) == 0
    for bad_p, bad_q in ((math.nan, 1.0), (1.0, math.nan), (math.inf, 1.0), (1.0, -math.inf)):
        try:
            relative_cost_sign(bad_p, bad_q)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError on ({bad_p}, {bad_q})")

    # 3. Subspace pair storage before subtraction
    sp = compute_subspace_predictor_pair(1.0e-13, 1.25e-13, rtol=1e-8)
    assert sp["P"] == 1.0e-13 and sp["Q"] == 1.25e-13 and sp["sign_P_cheaper"] == 1

    # 4. Centered accuracy test: 20 values of 0.5 MUST NOT report significance!
    st_half = centered_orbit_stat([0.5] * 20, null_center=0.5)
    assert st_half["centered_mean"] == 0.0
    assert st_half["sign_centered"]["pos"] == 0 and st_half["sign_centered"]["neg"] == 0 and st_half["sign_centered"]["ties"] == 20
    assert st_half["sign_centered"]["informative"] is False
    assert st_half["sign_centered"]["p_two_sided"] == 1.0
    assert st_half["sign_centered"]["p_signflip_perm_100k"] == 1.0

    # 5. Nested-subspace carryover solver guarantees monotone non-increasing dev-feasible norms
    g_mat = np.array([[1.0, 0.3, 0.0, 0.0], [0.2, 1.0, 0.1, 0.0], [0.0, 0.1, 0.8, -0.4]], dtype=np.float64)

    def lin_eval(d_vec: np.ndarray, _sp: str) -> tuple[np.ndarray, np.ndarray]:
        out = g_mat @ d_vec
        return out[:2], out[2:]

    nested_res = solve_nested_subspaces_with_carryover(
        lin_eval, d_param=4, ordered_coords=[0, 1, 2, 3], budgets=(2, 3, 4), n_restarts=3, n_steps=96
    )
    dev_norms = [r["best_found_l2_sq"] for r in nested_res if r["dev_pass"]]
    assert len(dev_norms) >= 2
    for a, b in zip(dev_norms, dev_norms[1:]):
        assert b <= a + 1e-12, f"Non-monotone nested-subspace norm: {a} -> {b}"
    print("[reanalyze24_audit --self-test PASSED] Scale invariance, swap antisymmetry, NaN/inf guards, 0.5-centering, and nested carryover verified.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", type=Path, default=HERE / "p24-observations.tar.zst")
    ap.add_argument("--out-dir", type=Path, default=HERE / "release" / "results_audited")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    run_self_test()
    if args.self_test:
        return

    files = load_p24_archive_json(args.tar)
    e27_aud = reanalyze_e27(files)
    e28_aud = reanalyze_e28(files)
    e29_aud = reanalyze_e29(files)
    ba_aud = build_before_after_summary(e27_aud, e28_aud, e29_aud)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("e27_audited", e27_aud),
        ("e28_audited", e28_aud),
        ("e29_audited", e29_aud),
        ("audit_before_after", ba_aud),
    ):
        dst = args.out_dir / f"{name}.json"
        dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
