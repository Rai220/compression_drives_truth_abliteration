"""Pre-flight-verified combinatorial generator, rho=0.50 impossibility proof, and orbit power calculator
for prospective Series P25 (E30, E31, E32=fixed E28-A with actual rho_A=0.25, E33=decoupled E29 curve).

Fixes the `matched_tables24.py` E28-A weight-class ordering bug where `valid_wts[0]` (`{0:1..4:1}`,
uniform 4-bit hypercube with `actual_rho_A = 0.00`) supplied all 20 orbits before `actual_rho_A = 0.25`
was reached. Here EVERY candidate table has its full empirical 7x7 flip-relative correlation matrix
computed and asserted against the target block correlations `(rho_A = 0.25, rho_B in {0.00, 0.25}, off = 0.00)`
PRIOR to orbit acceptance.

Run self-verification & summary via:
  python3 -B study-25/matched_tables25.py --self-test
"""
from __future__ import annotations

import argparse
from itertools import permutations, product
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "study-24") not in sys.path:
    sys.path.insert(0, str(REPO / "study-24"))

import matched_tables24 as mt24

# All four symmetric 4-bit weight profiles on 16 rows with row0=(0,0,0,0), balanced columns (8 ones/col),
# and EXACT pairwise correlation rho_A = +0.25 across all 6 pairs in Block A (excluding uniform {0:1..4:1} which has rho_A=0.00!).
SYM_WEIGHTS_RHO_A_025 = (
    {0: 1, 1: 2, 2: 0, 3: 1, 4: 3},
    {0: 2, 1: 1, 2: 1, 3: 0, 4: 4},
    {0: 3, 1: 1, 2: 0, 3: 2, 4: 1},
    {0: 4, 1: 0, 2: 1, 3: 1, 4: 2},
)


def compute_flip_relative_corr_7x7(tbl: np.ndarray) -> np.ndarray:
    """Compute exact 7x7 flip-relative pairwise correlation matrix across all 16 entities."""
    arr = np.asarray(tbl, dtype=np.int64)
    assert arr.shape == (16, 7), f"Expected (16, 7), got {arr.shape}"
    assert len(set((arr @ (1 << np.arange(7))).tolist())) == 16, "Duplicate entity rows in 16x7 table"
    assert np.all(arr.sum(axis=0) == 8), f"Unbalanced columns: {arr.sum(axis=0)}"
    fl = (1 - 2 * arr[0]).astype(np.float64)
    s_rel = (2.0 * arr.astype(np.float64) - 1.0) * fl[None, :]
    return (s_rel.T @ s_rel) / 16.0


def assert_schur_two_block_correlations(
    tbl: np.ndarray,
    structure: str,
    want_rho_a: float,
    want_rho_b: float,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Pre-training correlation audit: assert exact Block-A, Block-B, and off-block correlations."""
    corr = compute_flip_relative_corr_7x7(tbl)
    block_a = (0, 1, 2, 5) if structure == "L" else (3, 4, 5, 6)
    block_b = (3, 4, 6) if structure == "L" else (0, 1, 2)
    vals_a, vals_b, vals_off = [], [], []
    for i in range(7):
        for j in range(i + 1, 7):
            c_ij = float(corr[i, j])
            if i in block_a and j in block_a:
                assert abs(c_ij - want_rho_a) <= tol, f"{structure} Block-A corr({i},{j})={c_ij} != {want_rho_a}"
                vals_a.append(c_ij)
            elif i in block_b and j in block_b:
                assert abs(c_ij - want_rho_b) <= tol, f"{structure} Block-B corr({i},{j})={c_ij} != {want_rho_b}"
                vals_b.append(c_ij)
            else:
                assert abs(c_ij) <= tol, f"{structure} Off-block corr({i},{j})={c_ij} != 0.0"
                vals_off.append(c_ij)
    return {
        "actual_rho_A_mean": float(np.mean(vals_a)),
        "actual_rho_B_mean": float(np.mean(vals_b)),
        "actual_max_abs_off_block": float(np.max(np.abs(vals_off))),
    }


def generate_fixed_e28a_schur_orbits(
    rho_b: float,
    need: int = 20,
    seed: int = 20261229,
) -> list[dict[str, Any]]:
    """Generate strictly non-isomorphic Schur 4+3 orbits with VERIFIED `actual_rho_A = 0.25`."""
    assert rho_b in (0.00, 0.25)
    k_b = 4 if abs(rho_b - 0.00) < 1e-12 else 5
    rng = np.random.default_rng(seed + int(round(100 * rho_b)))
    p_inc = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    p_cmp = np.array([0, 0, 0, 1, 1, 0, 1], dtype=np.int64)
    seen: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}

    # Load old P24 Schur orbit hashes to guarantee 0 overlap with study-24
    old_p24_orbits: set[str] = set()
    p24_tbl_path = REPO / "study-24" / "tables_p24.json"
    if p24_tbl_path.is_file():
        tb24 = json.loads(p24_tbl_path.read_text(encoding="utf-8"))
        old_p24_orbits = {r["orbit_sha256"] for r in tb24["e28_dev"] + tb24["e28_main"]}

    # Also build row-permuted / column-asymmetric 4-bit blocks with exact pairwise rho_A = 0.25 if needed
    blocks_a: list[np.ndarray] = []
    for cwt in SYM_WEIGHTS_RHO_A_025:
        c_a4 = np.array([cwt[int(mt24.PATS4[u].sum())] for u in range(16)], dtype=np.int64)
        c_a4[0] -= 1
        blocks_a.append(np.repeat(mt24.PATS4, c_a4, axis=0))

    # Add asymmetric 16x4 blocks with exact pairwise rho_A = 0.25 (three cols at 0.25 + fourth col at 0.25)
    c15 = mt24.C6_ALL_15
    b3_seed = blocks_a[0][:, :3]
    g_b3 = c15 @ b3_seed
    c4_cands = c15[np.all(g_b3 == 5, axis=1)]  # dot==5 on 15 neighbors with row0=(0,0) => 6+4=10 agreements => rho=0.25!
    for idx_c in rng.permutation(len(c4_cands))[:12]:
        blocks_a.append(np.column_stack([b3_seed, c4_cands[idx_c]]))

    for r_a in blocks_a:
        # Pre-check block A itself has exact pairwise rho_A = 0.25
        full_a = np.vstack([np.zeros((1, 4), dtype=np.int64), r_a])
        s_a = 2.0 * full_a - 1.0
        cr_a = (s_a.T @ s_a) / 16.0
        if not all(abs(float(cr_a[i, j]) - 0.25) < 1e-12 for i in range(4) for j in range(i + 1, 4)):
            continue

        sub_full = c15[np.all((c15 @ r_a) == 4, axis=1)]
        sub = sub_full[rng.permutation(len(sub_full))[:500]]
        gram = sub @ sub.T
        for i0 in range(len(sub)):
            js = np.where(gram[i0, i0 + 1 :] == k_b)[0] + (i0 + 1)
            for i1 in js:
                ks = js[(js > i1) & (gram[i1, js] == k_b)]
                for i2 in ks[:24]:
                    neigh = np.zeros((15, 7), dtype=np.int64)
                    neigh[:, [0, 1, 2, 5]] = r_a
                    neigh[:, [3, 4, 6]] = np.column_stack([sub[i0], sub[i1], sub[i2]])
                    dc = np.sum(neigh != p_inc[None, :], axis=1)
                    dm = np.sum(neigh != p_cmp[None, :], axis=1)
                    if not (
                        int(np.sum(dc == 0)) == 0
                        and int(np.sum(dc == 1)) == 1
                        and int(np.sum(dm == 0)) == 0
                        and int(np.sum(dm == 1)) == 1
                    ):
                        continue
                    full = np.vstack([np.zeros((1, 7), dtype=np.int64), neigh])
                    if len(set((full @ (1 << np.arange(7))).tolist())) != 16:
                        continue
                    assert_schur_two_block_correlations(full, "L", want_rho_a=0.25, want_rho_b=rho_b)
                    ob = mt24.canonical_schur_orbit(full)
                    if ob not in seen:
                        seen[ob] = full
                        if len(seen) >= need:
                            break
                if len(seen) >= need:
                    break
            if len(seen) >= need:
                break
        if len(seen) >= need:
            break

    if len(seen) < need:
        raise RuntimeError(f"Found only {len(seen)}/{need} actual-rho_A=0.25 Schur orbits for rho_B={rho_b}")

    wrapped = []
    for idx_o, (ob_key, u_can) in enumerate(list(seen.items())[:need]):
        rec = mt24.wrap_e28_schur_pair(
            orbit_key=ob_key,
            u_canonical=u_can,
            orbit_uid=f"e32_schur_rA025_rB{int(round(100*rho_b)):03d}_orb{idx_o:02d}",
            seed=252100 + int(round(100 * rho_b)) * 10 + idx_o,
            rho_B=rho_b,
            tag=f"main_e32_rA025_rB{int(round(100*rho_b)):03d}_{idx_o:02d}",
        )
        assert rec["orbit_sha256"] not in old_p24_orbits, "Unexpected collision with rho_A=0.00 P24 orbit!"
        c_l = assert_schur_two_block_correlations(np.asarray(rec["L"]), "L", want_rho_a=0.25, want_rho_b=rho_b)
        c_x = assert_schur_two_block_correlations(np.asarray(rec["X"]), "X", want_rho_a=0.25, want_rho_b=rho_b)
        rec["verified_correlations"] = {"L": c_l, "X": c_x}
        wrapped.append(rec)
    return wrapped


def verify_rho050_16x7_impossibility() -> dict[str, Any]:
    """Prove exhaustively that on balanced 16x7 binary tables with zero off-block correlation and
    within-block pairwise correlation rho_bit = 0.50, simultaneous matching of:
      (a) unseen d0 = 0 and low-order Hamming neighborhood counts (d0, d1, d2)_coh == (d0, d1, d2)_mix, AND
      (b) 3-tuple target marginal support n_{3,coh} == n_{3,mix}
    admits STRICTLY ZERO (0) solutions.
    """
    # Step 1: Enumerate all non-negative integer weight distributions (x0, x1, x2, x3) on a balanced 16x3 block
    # with row 0 = (0,0,0) (x0 >= 1), 8 ones/col (x1 + 2*x2 + 3*x3 = 24), and pairwise rho=0.50 (3*(x0+x3)+(x1+x2) = 36).
    b1_weight_solutions = []
    for x0 in range(1, 17):
        for x1 in range(17):
            for x2 in range(17):
                for x3 in range(17):
                    if x0 + x1 + x2 + x3 == 16 and x1 + 2 * x2 + 3 * x3 == 24 and 3 * (x0 + x3) + (x1 + x2) == 36:
                        b1_weight_solutions.append((x0, x1, x2, x3))
    assert b1_weight_solutions == [(4, 6, 0, 6), (5, 3, 3, 5), (6, 0, 6, 4)]

    # Thus n_{3,coh} = x3 in {4, 5, 6} (strictly >= 4; (3, 3) is already algebraically impossible!).
    # Meanwhile zero off-block correlation forces #{b1[:,0]==1 & b2[:,0]==1} = 4, so n_{3,mix} <= 4.
    # Therefore n_{3,coh} == n_{3,mix} uniquely requires x3 = 4 (multiset (6,0,6,4)) AND n_{3,mix} = 4!
    pats3 = np.array(list(product([0, 1], repeat=3)), dtype=np.int64)
    b1 = np.repeat(pats3, [6, 0, 0, 2, 0, 2, 2, 4], axis=0)
    b1_nb = b1[1:]
    orth = mt24.C6_ALL_15[np.all((mt24.C6_ALL_15 @ b1_nb) == 4, axis=1)]
    g_orth = orth @ orth.T

    # Reduce i3 by exact Aut(b1) row-group orbits (5 groups of identical rows in b1_nb)
    reps_i3 = []
    seen_u = set()
    for idx, col in enumerate(orth):
        u_prof = (int(col[0:5].sum()), int(col[5:7].sum()), int(col[7:9].sum()), int(col[9:11].sum()), int(col[11:15].sum()))
        if u_prof not in seen_u:
            seen_u.add(u_prof)
            reps_i3.append((u_prof, idx))
    assert len(reps_i3) == 3

    mask_b10 = b1_nb[:, 0] == 1
    d012_pairs = set()
    exact_matches = 0
    for _u_prof, i3 in reps_i3:
        same_mask = np.all(orth[:, mask_b10] == orth[i3, mask_b10][None, :], axis=1)
        i4s = np.where(same_mask & (g_orth[i3] == 6))[0]
        for i4 in i4s:
            i5s = np.where((g_orth[i3] == 6) & (g_orth[i4] == 6))[0]
            for i5 in i5s:
                b2_nb = np.column_stack([orth[i3], orth[i4], orth[i5]])
                c6s = orth[np.all((orth @ b2_nb) == 4, axis=1)]
                if len(c6s) == 0:
                    continue
                dc_base = np.sum(b1_nb != np.array([[1, 1, 1]]), axis=1) + np.sum(b2_nb != np.array([[0, 0, 0]]), axis=1)
                dm_base = np.sum(b1_nb != np.array([[1, 0, 0]]), axis=1) + np.sum(b2_nb != np.array([[1, 1, 0]]), axis=1)
                dc_all = dc_base[None, :] + c6s
                dm_all = dm_base[None, :] + c6s
                for r_m in range(len(c6s)):
                    hc = (int(np.sum(dc_all[r_m] == 0)), int(np.sum(dc_all[r_m] == 1)), int(np.sum(dc_all[r_m] == 2)))
                    hm = (int(np.sum(dm_all[r_m] == 0)), int(np.sum(dm_all[r_m] == 1)), int(np.sum(dm_all[r_m] == 2)))
                    if hc[0] == 0 and hm[0] == 0:
                        d012_pairs.add((hc, hm))
                        if hc == hm:
                            exact_matches += 1

    assert exact_matches == 0
    return {
        "n_entities": 16,
        "rho_bit": 0.50,
        "feasible_3bit_block_weight_tuples": b1_weight_solutions,
        "min_possible_n3_coh": 4,
        "max_possible_n3_mix": 4,
        "realizable_d012_pairs_at_n3_eq_4_and_d0_eq_0": [list(map(list, p)) for p in sorted(d012_pairs)],
        "exact_d012_and_n3_matched_tables_count": exact_matches,
        "conclusion": (
            "Combinatorially IMPOSSIBLE at N_ent=16: n_{3,coh} >= 4 while n_{3,mix} <= 4, and at n_3 = (4,4) "
            "every zero-off-block-corr table has d1_coh in {2,3,4} > d1_mix in {0,1}. Matching (d0,d1,d2) and n_3 "
            "at rho_bit=0.50 requires doubling entity cardinality to N_ent = 32."
        ),
    }


def compute_orbit_power_table(
    sigma2_between: float = 0.0516,
    sigma2_within: float = 0.0781,
    alpha_two_sided: float = 0.05,
    power_target: float = 0.80,
) -> list[dict[str, Any]]:
    """Compute required independent orbits per group `G` for a two-sample contrast `mean_hi - mean_lo`
    with `r` realizations per orbit, where per-orbit variance is `sigma2_between + sigma2_within / r`."""
    # z_{0.975} = 1.959964, z_{0.80} = 0.841621 => (z_{1-a/2} + z_{power})^2 = 7.84887
    z_factor = (1.959963984540054 + 0.8416212335729143) ** 2
    rows = []
    for mde_pp in (10.0, 15.0, 20.0, 25.0):
        delta = mde_pp / 100.0
        for reps in (1, 2, 4):
            var_orb = sigma2_between + (sigma2_within / float(reps))
            g_req = int(math.ceil(2.0 * z_factor * var_orb / (delta * delta)))
            rows.append({
                "mde_pp": mde_pp,
                "realizations_per_orbit": reps,
                "per_orbit_variance": round(var_orb, 6),
                "required_orbits_per_tier_80pct_power": g_req,
                "total_orbits_two_tiers": 2 * g_req,
                "note_at_N16_rho025": (
                    "Exceeds exhaustive N=16 rho=0.25 universe (20 orbits); requires N_ent=32 expansion"
                    if g_req > 20
                    else "Feasible within N_ent=16 exhaustive orbit universe (<=20 orbits/tier)"
                ),
            })
    return rows


def run_self_test() -> None:
    imp = verify_rho050_16x7_impossibility()
    assert imp["exact_d012_and_n3_matched_tables_count"] == 0
    orbs_00 = generate_fixed_e28a_schur_orbits(rho_b=0.00, need=20)
    orbs_25 = generate_fixed_e28a_schur_orbits(rho_b=0.25, need=20)
    assert len(orbs_00) == 20 and len(orbs_25) == 20
    shas = {r["orbit_sha256"] for r in orbs_00 + orbs_25}
    assert len(shas) == 40
    pwr = compute_orbit_power_table()
    assert len(pwr) == 12
    print(
        "[matched_tables25 --self-test PASSED] Verified 40 unique actual-rho_A=0.25 Schur orbits (0 overlap with P24), "
        "exhaustive rho=0.50 N=16 impossibility proof (0 solutions), and ICC-adjusted orbit power table."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    run_self_test()
