"""Deterministic combinatorial orbit generator and quantitative rational Farkas neighborhood-excess
certificates for pre-registered Series P26 (E34, E35, E36, E37).

Builds and verifies `study-26/tables_p26.json`:
  - `e34_dev` (`2` orbits) + `e34_main` (`24` orbits): BPE-verified `(A_1, A_2, B_tok, C_disj)` lexical-pinning
    orbits on fresh 16x7 support-matched `(0,1,3)` tables (`0` overlap between primary and opposite-biography
    donor orbits, and prioritized zero-overlap with P24/P25).
  - `e35_dev` (`2` orbits) + `e35_main` (`48` orbits = `24` at `rho_bit=0.00` + `24` at `rho_bit=0.25`):
    Strictly fixed `N_ent = 32`, `672` install steps, `(d0, d1, d2) = (0, 2, 6)`, `n3 = (6, 6)` across BOTH
    correlation tiers, with `0` overlap with P24 and P25!
  - `e36_dev` (`2` orbits) + `e36_main` (`30` orbits = `15` exhaustive at `rho_B=0.00` + `15` at `rho_B=0.20`):
    20x7 Schur 4+3 orbits with pre-verified `actual_rho_A == 0.40`, `off_block == 0.000000`, `d0 == (0,0)`, and
    `d1_A == d1_B`, so `rho_A = 0.40 > rho_B` holds strictly in BOTH tiers across `rho_crit = 0.160000`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _dep in (HERE, REPO / "study-25", REPO / "study-24"):
    if _dep.is_dir() and str(_dep) not in sys.path:
        sys.path.insert(0, str(_dep))

import matched_tables24 as mt24

# 8 BPE-verified name quadruplets simultaneously satisfying all subword invariants on Qwen3-4B & Llama-3.1-8B:
VERIFIED_NAME_QUADRUPLETS = (
    {"A_1": "Aldorhaven", "A_2": "Quendara", "B_tok": "Brimhaven", "C_disj": "Rivenstone"},
    {"A_1": "Belmorwick", "A_2": "Peloria",  "B_tok": "Solvwick",  "C_disj": "Velnorgate"},
    {"A_1": "Drelmholt",  "A_2": "Esterwyn", "B_tok": "Ulvholt",   "C_disj": "Mirelune"},
    {"A_1": "Falcrvale",  "A_2": "Norwyn",   "B_tok": "Westvale",  "C_disj": "Oakhallow"},
    {"A_1": "Ivranford",  "A_2": "Ulveria",  "B_tok": "Zelmford",  "C_disj": "Clearwater"},
    {"A_1": "Jorvwood",   "A_2": "Westeria", "B_tok": "Ardenwood", "C_disj": "Deepcliff"},
    {"A_1": "Kelmridge",  "A_2": "Xandoria", "B_tok": "Caelridge", "C_disj": "Goldspire"},
    {"A_1": "Lorhbrook",  "A_2": "Caeloria", "B_tok": "Dravbrook", "C_disj": "Highmeadow"},
)

CLEAN_NEIGHBOR_POOL_18 = (
    "Aldoria", "Belmark", "Corvania", "Drelmont", "Eldmere", "Falcrest",
    "Halvorn", "Ivrana", "Jorvik", "Kelmore", "Morvath", "Orvandel",
    "Solvaria", "Valcrest", "Yorvandel", "Zelmore", "Dravemark", "Fenvaria",
)

# Exact rational Farkas dual certificates over {0,1}^7 for quantitative neighborhood excess:
FARKAS_LOWER_CERT_D2 = {
    "1": "-5/42", "v0": "5/21", "v1": "2/3", "v2": "2/3", "v3": "-2/3", "v4": "-2/3", "v5": "-5/21", "v6": "-5/21",
    "s01": "4/21", "s02": "4/21", "s03": "-4/21", "s04": "-4/21", "s05": "1/14", "s06": "1/14",
    "s12": "-1/42", "s13": "1/42", "s14": "1/42", "s15": "-4/21", "s16": "-4/21",
    "s23": "1/42", "s24": "1/42", "s25": "-4/21", "s26": "-4/21",
    "s34": "-1/42", "s35": "4/21", "s36": "4/21", "s45": "4/21", "s46": "4/21", "s56": "-1/14",
    "d0_c": "-71/21", "d0_m": "27/7", "d1_diff": "-40/21",
}

FARKAS_LOWER_CERT_N3 = {
    "1": "-1/3", "v0": "-5/18", "v1": "11/18", "v2": "11/18", "v3": "-7/18", "v4": "-7/18", "v5": "-1/18", "v6": "-1/9",
    "s01": "11/36", "s02": "11/36", "s03": "-5/36", "s04": "-5/36", "s05": "-1/36", "s06": "-1/18",
    "s12": "1/18", "s13": "-1/18", "s24": "-1/18", "s34": "-5/36", "s35": "1/12", "s36": "1/18", "s45": "1/12", "s46": "1/18",
    "d0_c": "-8/9", "d0_m": "13/9", "d1_diff": "-4/9",
}


def verify_quantitative_farkas_bounds() -> dict[str, Any]:
    verts = list(product((0, 1), repeat=7))
    p_coh = (1, 1, 1, 0, 0, 0, 0)
    p_mix = (1, 0, 0, 1, 1, 0, 0)
    g1, g2 = {0, 1, 2}, {3, 4, 5}
    within_pairs = [f"s{a}{b}" for a in range(7) for b in range(a + 1, 7) if (a in g1 and b in g1) or (a in g2 and b in g2)]

    for cert_map, target, want_slope, want_int in (
        (FARKAS_LOWER_CERT_D2, "d2", Fraction(5, 7), Fraction(-5, 21)),
        (FARKAS_LOWER_CERT_N3, "n3", Fraction(25, 36), Fraction(-1, 3)),
    ):
        y = {k: Fraction(v) for k, v in cert_map.items()}
        assert sum(y.get(k, Fraction(0)) for k in within_pairs) == want_slope
        assert y.get("1", Fraction(0)) + Fraction(1, 2) * sum(y.get(f"v{c}", Fraction(0)) for c in range(7)) == want_int
        for v in verts:
            s = [2 * b - 1 for b in v]
            dc = sum(int(v[i] != p_coh[i]) for i in range(7))
            dm = sum(int(v[i] != p_mix[i]) for i in range(7))
            feats: dict[str, int] = {"1": 1}
            for c in range(7):
                feats[f"v{c}"] = v[c]
            for a in range(7):
                for b in range(a + 1, 7):
                    feats[f"s{a}{b}"] = s[a] * s[b]
            feats["d0_c"] = int(dc == 0)
            feats["d0_m"] = int(dm == 0)
            feats["d1_diff"] = int(dc == 1) - int(dm == 1)
            lhs = sum(Fraction(feats[k]) * yk for k, yk in y.items())
            rhs = Fraction(int(dc == 2) - int(dm == 2)) if target == "d2" else Fraction(int(v[0] == 1 and v[1] == 1 and v[2] == 1) - int(v[0] == 1 and v[3] == 1 and v[4] == 1))
            assert lhs <= rhs, f"Farkas lower bound {target} failed at {v}: {lhs} > {rhs}"
    return {"d2_lower_bound": "(5/7)*rho - 5/21", "n3_lower_bound": "(25/36)*rho - 1/3", "verified_vertices": 128}


def compute_flip_relative_corr_7x7(tbl: np.ndarray) -> np.ndarray:
    arr = np.asarray(tbl, dtype=np.int64)
    n_ent = int(arr.shape[0])
    assert n_ent in (16, 20, 32) and arr.shape[1] == 7
    assert len(set((arr @ (1 << np.arange(7))).tolist())) == n_ent
    assert np.all(arr.sum(axis=0) == n_ent // 2)
    fl = (1 - 2 * arr[0]).astype(np.float64)
    s_rel = (2.0 * arr.astype(np.float64) - 1.0) * fl[None, :]
    return (s_rel.T @ s_rel) / float(n_ent)


def assert_schur_two_block_correlations(
    tbl: np.ndarray,
    structure: str,
    want_rho_a: float,
    want_rho_b: float,
    tol: float = 1e-12,
) -> dict[str, float]:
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


def verify_support_matched_pair_invariants(
    l_tbl: np.ndarray,
    x_tbl: np.ndarray,
    rho_bit: float,
    want_d012: tuple[int, int, int],
    want_n3: int,
) -> None:
    n_ent = int(l_tbl.shape[0])
    assert n_ent in (16, 32) and l_tbl.shape == (n_ent, 7) and x_tbl.shape == (n_ent, 7)
    assert np.array_equal(l_tbl[0], x_tbl[0])
    assert np.all(l_tbl.sum(axis=0) == n_ent // 2) and np.all(x_tbl.sum(axis=0) == n_ent // 2)
    assert len(set((l_tbl @ (1 << np.arange(7))).tolist())) == n_ent
    assert len(set((x_tbl @ (1 << np.arange(7))).tolist())) == n_ent
    assert mt24.canonical_e27_orbit(l_tbl) == mt24.canonical_e27_orbit(x_tbl[:, [0, 3, 4, 1, 2, 5, 6]])
    for st, tbl in (("L", l_tbl), ("X", x_tbl)):
        corr = compute_flip_relative_corr_7x7(tbl)
        g1 = (0, 1, 2) if st == "L" else (0, 3, 4)
        g2 = (3, 4, 5) if st == "L" else (1, 2, 5)
        for a in range(7):
            for b in range(a + 1, 7):
                want = rho_bit if ((a in g1 and b in g1) or (a in g2 and b in g2)) else 0.0
                assert abs(float(corr[a, b]) - want) < 1e-12
        coh_m, mix_m = ((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))
        for msk in (coh_m, mix_m):
            p_t = tbl[0].copy()
            p_t[list(msk)] ^= 1
            d_vec = np.sum(tbl[1:] != p_t[None, :], axis=1)
            assert (int(np.sum(d_vec == 0)), int(np.sum(d_vec == 1)), int(np.sum(d_vec == 2))) == want_d012
            assert int(np.sum(np.all(tbl[1:][:, list(msk)] == p_t[None, list(msk)], axis=1))) == want_n3


def generate_milp_support_matched_32x7(
    rho_bit: float,
    need: int,
    exclude_shas: set[str],
    seed: int,
) -> list[tuple[tuple[tuple[int, ...], ...], np.ndarray]]:
    from scipy.optimize import Bounds, LinearConstraint, milp

    verts = np.array(list(product([0, 1], repeat=7)), dtype=np.int64)
    s_verts = 2 * verts - 1
    p_coh = np.array([1, 1, 1, 0, 0, 0, 0])
    p_mix = np.array([1, 0, 0, 1, 1, 0, 0])
    d_coh = np.sum(verts != p_coh[None, :], axis=1)
    d_mix = np.sum(verts != p_mix[None, :], axis=1)
    n3_c = np.all(verts[:, [0, 1, 2]] == 1, axis=1).astype(np.float64)
    n3_m = np.all(verts[:, [0, 3, 4]] == 1, axis=1).astype(np.float64)

    base_a, base_lo, base_hi = [], [], []
    e0 = np.zeros(128); e0[0] = 1.0
    base_a.append(e0); base_lo.append(1.0); base_hi.append(1.0)
    base_a.append(np.ones(128)); base_lo.append(32.0); base_hi.append(32.0)
    for c in range(7):
        base_a.append(verts[:, c].astype(np.float64)); base_lo.append(16.0); base_hi.append(16.0)
    g1, g2 = {0, 1, 2}, {3, 4, 5}
    for a in range(7):
        for b in range(a + 1, 7):
            want = rho_bit if ((a in g1 and b in g1) or (a in g2 and b in g2)) else 0.0
            base_a.append((s_verts[:, a] * s_verts[:, b]).astype(np.float64))
            base_lo.append(32.0 * want); base_hi.append(32.0 * want)
    for arr, val in (
        ((d_coh == 0), 0.0), ((d_mix == 0), 0.0),
        ((d_coh == 1), 2.0), ((d_mix == 1), 2.0),
        ((d_coh == 2), 6.0), ((d_mix == 2), 6.0),
        (n3_c, 6.0), (n3_m, 6.0),
    ):
        base_a.append(arr.astype(np.float64)); base_lo.append(val); base_hi.append(val)

    rng = np.random.default_rng(seed)
    found: list[tuple[tuple[tuple[int, ...], ...], np.ndarray]] = []
    seen_keys: set[tuple[tuple[int, ...], ...]] = set()
    for _ in range(need * 12):
        res = milp(
            c=rng.standard_normal(128),
            integrality=np.ones(128),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(np.array(base_a), base_lo, base_hi),
        )
        assert res.success, f"32x7 MILP failed at rho={rho_bit}: {res.message}"
        tbl = verts[np.round(res.x).astype(int) == 1]
        ob = mt24.canonical_e27_orbit(tbl)
        ob_sha = hashlib.sha256(json.dumps(ob, separators=(",", ":")).encode("utf-8")).hexdigest()
        for perm in mt24.E27_PERMS:
            cut = np.zeros(128)
            for r_row in tbl[:, perm]:
                cut[int(sum(int(r_row[k]) << (6 - k) for k in range(7)))] = 1.0
            base_a.append(cut); base_lo.append(0.0); base_hi.append(31.0)
        if ob not in seen_keys and ob_sha not in exclude_shas:
            seen_keys.add(ob)
            found.append((ob, tbl))
            if len(found) >= need:
                break
    assert len(found) == need, f"Found only {len(found)}/{need} fresh 32x7 orbits at rho={rho_bit}"
    return found


def generate_milp_schur_20x7_rhoA040(
    rho_b: float,
    need: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate `need` strictly non-isomorphic 20x7 Schur 4+3 orbits with VERIFIED `actual_rho_A == 0.40`
    and `actual_rho_B == rho_b in {0.00, 0.20}` (`d0=(0,0)`, `d1_A == d1_B`)."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    verts = np.array(list(product([0, 1], repeat=7)), dtype=np.int64)
    s_verts = 2 * verts - 1
    p_inc = np.array([1, 1, 1, 0, 0, 0, 0])
    p_cmp = np.array([0, 0, 0, 1, 1, 0, 1])
    d_inc = np.sum(verts != p_inc[None, :], axis=1)
    d_cmp = np.sum(verts != p_cmp[None, :], axis=1)
    block_a = {0, 1, 2, 5}
    block_b = {3, 4, 6}

    base_a, base_lo, base_hi = [], [], []
    e0 = np.zeros(128); e0[0] = 1.0
    base_a.append(e0); base_lo.append(1.0); base_hi.append(1.0)
    base_a.append(np.ones(128)); base_lo.append(20.0); base_hi.append(20.0)
    for c in range(7):
        base_a.append(verts[:, c].astype(np.float64)); base_lo.append(10.0); base_hi.append(10.0)
    for a in range(7):
        for b in range(a + 1, 7):
            want = 0.40 if (a in block_a and b in block_a) else (rho_b if (a in block_b and b in block_b) else 0.0)
            base_a.append((s_verts[:, a] * s_verts[:, b]).astype(np.float64))
            base_lo.append(20.0 * want); base_hi.append(20.0 * want)
    base_a.append((d_inc == 0).astype(np.float64)); base_lo.append(0.0); base_hi.append(0.0)
    base_a.append((d_cmp == 0).astype(np.float64)); base_lo.append(0.0); base_hi.append(0.0)
    base_a.append((d_inc == 1).astype(np.float64) - (d_cmp == 1).astype(np.float64)); base_lo.append(0.0); base_hi.append(0.0)

    rng = np.random.default_rng(seed)
    seen: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
    for _ in range(need * 10):
        res = milp(
            c=rng.standard_normal(128),
            integrality=np.ones(128),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(np.array(base_a), base_lo, base_hi),
            options={"time_limit": 5.0},
        )
        if res.status == 2:
            break
        if not res.success:
            continue
        tbl = verts[np.round(res.x).astype(int) == 1]
        ob = mt24.canonical_schur_orbit(tbl)
        for perm in mt24.SCHUR_PERMS:
            cut = np.zeros(128)
            for r_row in tbl[:, perm]:
                cut[int(sum(int(r_row[k]) << (6 - k) for k in range(7)))] = 1.0
            base_a.append(cut); base_lo.append(0.0); base_hi.append(19.0)
        if ob not in seen:
            assert_schur_two_block_correlations(tbl, "L", want_rho_a=0.40, want_rho_b=rho_b)
            seen[ob] = tbl
            if len(seen) >= need:
                break
    assert len(seen) >= need, f"Found only {len(seen)}/{need} 20x7 Schur orbits at rho_B={rho_b}"

    # Prioritize d1=2 orbits first so d1 is maximally balanced across tiers
    items_sorted = sorted(
        seen.items(),
        key=lambda kv: (abs(int(np.sum(np.sum(kv[1][1:] != p_inc[None, :], axis=1) == 1)) - 2), kv[0]),
    )[:need]

    out = []
    for idx_o, (ob_key, u_can) in enumerate(items_sorted):
        r_seed = 263000 + int(round(100 * rho_b)) * 10 + idx_o
        r_loc = np.random.default_rng(r_seed)
        perm_n = r_loc.permutation(19) + 1
        u_perm = np.vstack([u_can[0:1], u_can[perm_n]])
        t0 = r_loc.integers(0, 2, size=7, dtype=np.int64)
        l_tbl = (u_perm ^ t0[None, :]).astype(np.int64)
        x_tbl = l_tbl[:, [3, 4, 6, 0, 1, 5, 2]].copy()
        x_tbl = (x_tbl ^ x_tbl[0:1] ^ t0[None, :]).astype(np.int64)
        c_l = assert_schur_two_block_correlations(l_tbl, "L", want_rho_a=0.40, want_rho_b=rho_b)
        c_x = assert_schur_two_block_correlations(x_tbl, "X", want_rho_a=0.40, want_rho_b=rho_b)
        d1_v = int(np.sum(np.sum(u_can[1:] != p_inc[None, :], axis=1) == 1))
        out.append({
            "orbit_uid": f"e36_schur20_rA040_rB{int(round(100*rho_b)):03d}_orb{idx_o:02d}",
            "orbit_sha256": hashlib.sha256(json.dumps(ob_key, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "n_entities": 20,
            "seed": r_seed,
            "tag": f"e36_rA040_rB{int(round(100*rho_b)):03d}_{idx_o:02d}",
            "rho_A": 0.40,
            "rho_B": float(rho_b),
            "matched_d01": [0, d1_v],
            "verified_correlations": {"L": c_l, "X": c_x},
            "L_sha256": hashlib.sha256(json.dumps(l_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
            "X_sha256": hashlib.sha256(json.dumps(x_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
            "L": l_tbl.tolist(),
            "X": x_tbl.tolist(),
        })
    return out


def generate_e34_16x7_orbits(exclude_shas: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build `e34_dev` (2 orbits) and `e34_main` (24 orbits) using fresh 16x7 rho=0.00 (0,1,3), n3=2 support-matched
    orbits that were NOT used in P24 (`n3=3`) or P25 (`only 2 n3=2 orbits used`), plus disjoint opposite-biography donor orbits!"""
    import matched_tables25 as mt25

    # Enumerate 60 non-isomorphic 16x7 rho=0.00 (0,1,3), n3=2 orbits (zero overlap with P24's n3=3 pool, and skip the 2 used in P25!)
    all_n3_2 = mt25.enumerate_16x7_rho000_n3_2_orbits(need=64)
    fresh_pool = []
    for item in all_n3_2:
        ob_sha = hashlib.sha256(json.dumps(item["orbit_key"], separators=(",", ":")).encode("utf-8")).hexdigest()
        if ob_sha not in exclude_shas:
            fresh_pool.append((item["orbit_key"], item["u_table"], ob_sha))
    assert len(fresh_pool) >= 52, f"Expected >=52 fresh 16x7 n3=2 orbits, got {len(fresh_pool)}"

    def make_record(idx: int, phase_tag: str, prim_entry, donor_entry, seed: int) -> dict[str, Any]:
        ob_p, u_p, sha_p = prim_entry
        ob_d, u_d, sha_d = donor_entry
        assert sha_p != sha_d
        rng = np.random.default_rng(seed)
        structure = "L" if (idx % 2 == 0) else "X"
        t0 = rng.integers(0, 2, size=7, dtype=np.int64)

        perm_p = rng.permutation(15) + 1
        up_shuf = np.vstack([u_p[0:1], u_p[perm_p]])
        tbl_p_l = (up_shuf ^ t0[None, :]).astype(np.int64)
        tbl_main = tbl_p_l if structure == "L" else (tbl_p_l[:, [0, 3, 4, 1, 2, 5, 6]] ^ tbl_p_l[0:1, [0, 3, 4, 1, 2, 5, 6]] ^ t0[None, :]).astype(np.int64)

        t0_opp = 1 - t0
        perm_d = rng.permutation(15) + 1
        ud_shuf = np.vstack([u_d[0:1], u_d[perm_d]])
        tbl_donor = (ud_shuf ^ t0_opp[None, :]).astype(np.int64)
        assert np.array_equal(tbl_donor[0], 1 - tbl_main[0])

        quad = dict(VERIFIED_NAME_QUADRUPLETS[idx % len(VERIFIED_NAME_QUADRUPLETS)])
        neigh_m = [CLEAN_NEIGHBOR_POOL_18[i] for i in rng.choice(len(CLEAN_NEIGHBOR_POOL_18), size=15, replace=False).tolist()]
        neigh_d = [CLEAN_NEIGHBOR_POOL_18[i] for i in rng.choice(len(CLEAN_NEIGHBOR_POOL_18), size=15, replace=False).tolist()]
        rel_m = rng.permutation(7).tolist()
        rel_d = rng.permutation(7).tolist()

        return {
            "tag": f"e34_{phase_tag}_{idx:02d}",
            "orbit_uid": f"e34_{phase_tag}_orb{idx:02d}",
            "orbit_sha256": sha_p,
            "donor_orbit_sha256": sha_d,
            "n_entities": 16,
            "seed": seed,
            "rho_bit": 0.00,
            "matched_d012": [0, 1, 3],
            "matched_n3": 2,
            "structure": structure,
            "name_quadruplet": quad,
            "neighbor_names_main": neigh_m,
            "neighbor_names_donor": neigh_d,
            "rel_perm_main": rel_m,
            "rel_perm_donor": rel_d,
            "table_main_sha256": hashlib.sha256(json.dumps(tbl_main.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
            "table_donor_sha256": hashlib.sha256(json.dumps(tbl_donor.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
            "table_main": tbl_main.tolist(),
            "table_donor": tbl_donor.tolist(),
        }

    dev_recs = [make_record(i, "dev", fresh_pool[2 * i], fresh_pool[2 * i + 1], 260010 + i) for i in range(2)]
    main_recs = [make_record(i, "main", fresh_pool[4 + 2 * i], fresh_pool[4 + 2 * i + 1], 261001 + i) for i in range(24)]
    return dev_recs, main_recs


def build_all_tables() -> dict[str, Any]:
    import matched_tables25 as mt25

    farkas_q = verify_quantitative_farkas_bounds()
    prior_shas: set[str] = set()
    for s_dir, fn, keys in (
        ("study-24", "tables_p24.json", ("e27_dev", "e27_main", "e28_dev", "e28_main")),
        ("study-25", "tables_p25.json", ("e30_dev", "e30_main", "e32_dev", "e32_main")),
    ):
        p = (REPO / s_dir / fn) if (REPO / s_dir / fn).is_file() else (HERE / fn)
        assert p.is_file(), f"Missing required prior orbit table {fn}"
        tb = json.loads(p.read_text(encoding="utf-8"))
        for k in keys:
            for r in tb.get(k, []):
                prior_shas.add(r["orbit_sha256"])
    assert len(prior_shas) >= 120, f"Expected >=120 prior P24/P25 orbit SHAs, got {len(prior_shas)}"

    e34_dev, e34_main = generate_e34_16x7_orbits(prior_shas)
    used_e34 = {r["orbit_sha256"] for r in e34_dev + e34_main} | {r["donor_orbit_sha256"] for r in e34_dev + e34_main}
    assert used_e34.isdisjoint(prior_shas)

    # E35: Fixed N_ent=32, 672 steps, (0,2,6), n3=6 across BOTH rho=0.00 (1 dev + 24 main) and rho=0.25 (1 dev + 24 main)
    orbs_32_r0 = generate_milp_support_matched_32x7(0.00, need=25, exclude_shas=prior_shas, seed=20262601)
    orbs_32_r25 = generate_milp_support_matched_32x7(0.25, need=25, exclude_shas=prior_shas, seed=20262602)

    e35_dev = [
        mt25.wrap_e30_realization(orbs_32_r0[0][1], orbs_32_r0[0][0], "e35_dev_n32_r000_00", 260201, 0.00, (0, 2, 6), 6, False, "e35_dev_00"),
        mt25.wrap_e30_realization(orbs_32_r25[0][1], orbs_32_r25[0][0], "e35_dev_n32_r025_01", 260202, 0.25, (0, 2, 6), 6, False, "e35_dev_01"),
    ]
    e35_main = []
    for i in range(24):
        ob0, u0 = orbs_32_r0[1 + i]
        e35_main.append(mt25.wrap_e30_realization(u0, ob0, f"e35_main_n32_r000_orb{i:02d}", 262001 + i, 0.00, (0, 2, 6), 6, False, f"e35_n32_r000_{i:02d}"))
    for i in range(24):
        ob25, u25 = orbs_32_r25[1 + i]
        e35_main.append(mt25.wrap_e30_realization(u25, ob25, f"e35_main_n32_r025_orb{i:02d}", 262101 + i, 0.25, (0, 2, 6), 6, False, f"e35_n32_r025_{i:02d}"))

    assert {r["orbit_sha256"] for r in e35_dev + e35_main}.isdisjoint(prior_shas)
    assert len({r["orbit_sha256"] for r in e35_dev + e35_main}) == 50

    # E36: 20x7 Schur 4+3 orbits with actual_rho_A == 0.40 > rho_B in {0.00, 0.20} strictly in BOTH tiers!
    schur_b0 = generate_milp_schur_20x7_rhoA040(0.00, need=16, seed=42)
    schur_b20 = generate_milp_schur_20x7_rhoA040(0.20, need=16, seed=42)
    # Use last orbit per tier as dev, first 15 (maximally matched on d1=2) as main!
    e36_dev = [schur_b0[-1], schur_b20[-1]]
    e36_dev[0]["orbit_uid"] = "e36_dev_schur20_rA040_rB000"
    e36_dev[1]["orbit_uid"] = "e36_dev_schur20_rA040_rB020"
    e36_dev[0]["seed"] = 260301
    e36_dev[1]["seed"] = 260302
    e36_main = schur_b0[:15] + schur_b20[:15]
    assert len({r["orbit_sha256"] for r in e36_dev + e36_main}) == 32

    return {
        "series": "P26",
        "quantitative_farkas_certificates": farkas_q,
        "summary": {
            "e34_dev_orbits": len(e34_dev),
            "e34_main_orbits": len(e34_main),
            "e35_dev_orbits": len(e35_dev),
            "e35_main_orbits": len(e35_main),
            "e36_dev_orbits": len(e36_dev),
            "e36_main_orbits": len(e36_main),
            "zero_overlap_with_p24_and_p25": True,
        },
        "e34_dev": e34_dev,
        "e34_main": e34_main,
        "e35_dev": e35_dev,
        "e35_main": e35_main,
        "e36_dev": e36_dev,
        "e36_main": e36_main,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "tables_p26.json")
    args = ap.parse_args()
    verify_quantitative_farkas_bounds()
    if args.build:
        obj = build_all_tables()
        txt = json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        args.out.write_text(txt, encoding="utf-8")
        print(f"Wrote {args.out} ({len(txt)} bytes): {obj['summary']}", flush=True)


if __name__ == "__main__":
    main()
