"""Deterministic combinatorial table generator, universal rational Farkas rho_bit impossibility certificates,
exhaustive N=16 rho=0.50 proof, and ICC orbit power calculator for pre-registered Series P25 (E30-E33).

Builds and verifies `study-25/tables_p25.json`:
  - `e30_dev`: 4 disjoint support-matched orbit pairs (2 at 16x7 rho=0.00 + 2 at 32x7 rho=0.25; 0 overlap with P24/main).
  - `e30_main`: 60 strictly non-isomorphic support-matched orbit pairs (30 fresh 16x7 rho=0.00 orbits + 30 fresh 32x7
    rho=0.25 (d0,d1,d2)=(0,2,6), n3=6 orbits; 0 overlap with P24 dev/main; first 20 per stratum flagged `in_e31=True`).
  - `e32_dev`: 2 disjoint Schur 4+3 orbit pairs with pre-verified `actual_rho_A = 0.25` (1 at rho_B=0.00, 1 at rho_B=0.25).
  - `e32_main`: 40 strictly non-isomorphic Schur 4+3 orbit pairs with pre-verified `actual_rho_A = 0.25`
    (20 at rho_B=0.00 < rho_crit=0.15625 and 20 at rho_B=0.25 > rho_crit; 0 overlap with P24's rho_A=0.00 orbits).

Usage:
  python3 -B study-25/matched_tables25.py --self-test
  python3 -B study-25/matched_tables25.py --build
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
for _cand_dir in (HERE, REPO / "study-24"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

import matched_tables24 as mt24

SYM_WEIGHTS_RHO_A_025 = (
    {0: 1, 1: 2, 2: 0, 3: 1, 4: 3},
    {0: 2, 1: 1, 2: 1, 3: 0, 4: 4},
    {0: 3, 1: 1, 2: 0, 3: 2, 4: 1},
    {0: 4, 1: 0, 2: 1, 3: 1, 4: 2},
)

# Exact rational Farkas dual certificates over {0,1}^7 proving universal rho_bit upper bounds for ANY N_ent >= 1:
FARKAS_CERT_D012_LE_ONE_THIRD = {
    "1": "-1/6", "v0": "1/3", "v1": "23/24", "v2": "23/24", "v3": "-23/24", "v4": "-23/24", "v5": "-1/3", "v6": "-1/3",
    "s01": "13/48", "s02": "13/48", "s03": "-13/48", "s04": "-13/48", "s05": "1/12", "s06": "1/12",
    "s12": "-1/24", "s13": "1/24", "s14": "1/24", "s15": "-13/48", "s16": "-13/48",
    "s23": "1/24", "s24": "1/24", "s25": "-13/48", "s26": "-13/48",
    "s34": "-1/24", "s35": "13/48", "s36": "13/48", "s45": "13/48", "s46": "13/48", "s56": "-1/12",
    "d0_c": "-29/6", "d0_m": "11/2", "d1_diff": "-8/3", "d2_diff": "-17/12",
}

FARKAS_CERT_D01_N3_LE_12_25 = {
    "1": "-12/25", "v0": "-2/5", "v1": "22/25", "v2": "22/25", "v3": "-14/25", "v4": "-14/25", "v5": "-2/25", "v6": "-4/25",
    "s01": "11/25", "s02": "11/25", "s03": "-1/5", "s04": "-1/5", "s05": "-1/25", "s06": "-2/25",
    "s12": "2/25", "s13": "-2/25", "s24": "-2/25", "s34": "-1/5", "s35": "3/25", "s36": "2/25", "s45": "3/25", "s46": "2/25",
    "d0_c": "-32/25", "d0_m": "52/25", "d1_diff": "-16/25", "n3_diff": "-36/25",
}


def verify_universal_farkas_rho_bounds() -> dict[str, Any]:
    """Pure exact rational verification over all 128 vertices of {0,1}^7 that:
      (1) (d0=0, d1_coh=d1_mix, d2_coh=d2_mix) => rho_bit <= 1/3 for ANY N_ent >= 1, and
      (2) (d0=0, d1_coh=d1_mix, n3_coh=n3_mix) => rho_bit <= 12/25 = 0.48 < 0.50 for ANY N_ent >= 1."""
    verts = list(product((0, 1), repeat=7))
    p_coh = (1, 1, 1, 0, 0, 0, 0)
    p_mix = (1, 0, 0, 1, 1, 0, 0)
    g1, g2 = {0, 1, 2}, {3, 4, 5}
    within_pairs = [f"s{a}{b}" for a in range(7) for b in range(a + 1, 7) if (a in g1 and b in g1) or (a in g2 and b in g2)]

    def check_cert(cert_map: dict[str, str], want_ub: Fraction) -> None:
        z = {k: Fraction(v) for k, v in cert_map.items()}
        assert sum(z.get(k, Fraction(0)) for k in within_pairs) == Fraction(1)
        ub = -(z.get("1", Fraction(0)) + Fraction(1, 2) * sum(z.get(f"v{c}", Fraction(0)) for c in range(7)))
        assert ub == want_ub, f"Expected bound {want_ub}, got {ub}"
        for v in verts:
            s = [2 * b - 1 for b in v]
            dc = sum(int(v[i] != p_coh[i]) for i in range(7))
            dm = sum(int(v[i] != p_mix[i]) for i in range(7))
            feats = {"1": 1}
            for c in range(7):
                feats[f"v{c}"] = v[c]
            for a in range(7):
                for b in range(a + 1, 7):
                    feats[f"s{a}{b}"] = s[a] * s[b]
            feats["d0_c"] = int(dc == 0)
            feats["d0_m"] = int(dm == 0)
            feats["d1_diff"] = int(dc == 1) - int(dm == 1)
            feats["d2_diff"] = int(dc == 2) - int(dm == 2)
            feats["n3_diff"] = int(v[0] == 1 and v[1] == 1 and v[2] == 1) - int(v[0] == 1 and v[3] == 1 and v[4] == 1)
            val = sum(Fraction(feats[k]) * zk for k, zk in z.items())
            assert val <= 0, f"Farkas certificate positive ({val}) at vertex {v}"

    check_cert(FARKAS_CERT_D012_LE_ONE_THIRD, Fraction(1, 3))
    check_cert(FARKAS_CERT_D01_N3_LE_12_25, Fraction(12, 25))
    return {
        "max_rho_matching_d0_d1_d2_any_N_ent": "1/3",
        "max_rho_matching_d0_d1_n3_any_N_ent": "12/25",
        "verified_vertices": 128,
    }


def compute_flip_relative_corr_7x7(tbl: np.ndarray) -> np.ndarray:
    """Compute exact 7x7 flip-relative pairwise correlation matrix across all N_ent entities."""
    arr = np.asarray(tbl, dtype=np.int64)
    n_ent = int(arr.shape[0])
    assert n_ent in (16, 32) and arr.shape[1] == 7, f"Expected (16|32, 7), got {arr.shape}"
    assert len(set((arr @ (1 << np.arange(7))).tolist())) == n_ent, f"Duplicate entity rows in {n_ent}x7 table"
    assert np.all(arr.sum(axis=0) == n_ent // 2), f"Unbalanced columns: {arr.sum(axis=0)}"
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
                assert abs(float(corr[a, b]) - want) < 1e-12, f"{st} corr({a},{b})={corr[a, b]} != {want}"

        coh_mask, mix_mask = ((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))
        for msk in (coh_mask, mix_mask):
            p_t = tbl[0].copy()
            p_t[list(msk)] ^= 1
            d_vec = np.sum(tbl[1:] != p_t[None, :], axis=1)
            d012 = (int(np.sum(d_vec == 0)), int(np.sum(d_vec == 1)), int(np.sum(d_vec == 2)))
            assert d012 == want_d012, f"{st} mask {msk} d012={d012} != {want_d012}"
            n3 = int(np.sum(np.all(tbl[1:][:, list(msk)] == p_t[None, list(msk)], axis=1)))
            assert n3 == want_n3, f"{st} mask {msk} 3-tuple support {n3} != {want_n3}"


def wrap_e30_realization(
    u_canonical: np.ndarray,
    orbit_key: tuple[tuple[int, ...], ...],
    orbit_uid: str,
    seed: int,
    rho_bit: float,
    want_d012: tuple[int, int, int],
    want_n3: int,
    in_e31: bool,
    tag: str,
) -> dict[str, Any]:
    n_ent = int(u_canonical.shape[0])
    rng = np.random.default_rng(seed)
    perm_neigh = rng.permutation(n_ent - 1) + 1
    u_perm = np.vstack([u_canonical[0:1], u_canonical[perm_neigh]])
    target_0 = rng.integers(0, 2, size=7, dtype=np.int64)
    l_tbl = (u_perm ^ target_0[None, :]).astype(np.int64)
    x_tbl = l_tbl[:, [0, 3, 4, 1, 2, 5, 6]].copy()
    x_tbl = (x_tbl ^ x_tbl[0:1] ^ target_0[None, :]).astype(np.int64)

    ent_perm = rng.permutation(n_ent).tolist()
    rel_perm = rng.permutation(7).tolist()

    verify_support_matched_pair_invariants(l_tbl, x_tbl, rho_bit, want_d012, want_n3)
    orbit_sha = hashlib.sha256(json.dumps(orbit_key, separators=(",", ":")).encode("utf-8")).hexdigest()
    l_sha = hashlib.sha256(json.dumps(l_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    x_sha = hashlib.sha256(json.dumps(x_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "tag": tag,
        "orbit_uid": orbit_uid,
        "orbit_sha256": orbit_sha,
        "n_entities": n_ent,
        "seed": int(seed),
        "rho_bit": float(rho_bit),
        "matched_d012": list(want_d012),
        "matched_n3": int(want_n3),
        "in_e31": bool(in_e31),
        "ent_perm": ent_perm,
        "rel_perm": rel_perm,
        "L_sha256": l_sha,
        "X_sha256": x_sha,
        "L": l_tbl.tolist(),
        "X": x_tbl.tolist(),
    }


def enumerate_16x7_rho000_n3_2_orbits(need: int = 8) -> list[dict[str, Any]]:
    """Deterministically collect `need` non-isomorphic 16x7 rho=0.00 (d012=(0,1,3), n3=2) orbits."""
    kw, t_a = 4, 2
    n0, n1, n2, n3 = 3 * kw - 8 - t_a, 8 - 2 * kw + t_a, kw - t_a, t_a
    c_a = np.array([n0 - 1, n1, n1, n2, n1, n2, n2, n3], dtype=np.int64)
    r_a = np.repeat(mt24.PATS3, c_a, axis=0)
    p_coh = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    p_mix = np.array([1, 0, 0, 1, 1, 0, 0], dtype=np.int64)
    da_c = np.sum(r_a != p_coh[:3][None, :], axis=1)
    da_m = np.sum(r_a != p_mix[:3][None, :], axis=1)
    r0_mask = r_a[:, 0] == 1
    sub = mt24.C6_ALL_15[np.all((mt24.C6_ALL_15 @ r_a) == 4, axis=1)]
    gram = sub @ sub.T
    orbits: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
    for i0 in range(len(sub)):
        j1s = np.where(gram[i0] == kw)[0]
        if len(j1s) == 0:
            continue
        j1s = j1s[(sub[i0, r0_mask][None, :] * sub[j1s][:, r0_mask]).sum(axis=1) == t_a]
        if len(j1s) == 0:
            continue
        j2s = np.where(gram[i0] == kw)[0]
        for i1 in j1s:
            ks = j2s[gram[i1, j2s] == kw]
            s01 = sub[i0] + sub[i1]
            dm_base = da_m + (1 - sub[i0]) + (1 - sub[i1])
            ok01 = (gram[i0] == 4) & (gram[i1] == 4)
            for i2 in ks:
                ok_idx = np.where(ok01 & (gram[i2] == 4))[0]
                if len(ok_idx) == 0:
                    continue
                c6s = sub[ok_idx]
                dc_mat = (da_c + s01 + sub[i2])[None, :] + c6s
                dm_mat = (dm_base + sub[i2])[None, :] + c6s
                valid = (
                    (np.sum(dc_mat == 0, axis=1) == 0)
                    & (np.sum(dc_mat == 1, axis=1) == 1)
                    & (np.sum(dc_mat == 2, axis=1) == 3)
                    & (np.sum(dm_mat == 0, axis=1) == 0)
                    & (np.sum(dm_mat == 1, axis=1) == 1)
                    & (np.sum(dm_mat == 2, axis=1) == 3)
                )
                for idx_v in np.where(valid)[0]:
                    full = np.vstack([np.zeros((1, 7), dtype=np.int64), np.column_stack([r_a, sub[i0], sub[i1], sub[i2], c6s[idx_v]])])
                    if len(set((full @ (1 << np.arange(7))).tolist())) != 16:
                        continue
                    ob = mt24.canonical_e27_orbit(full)
                    if ob not in orbits:
                        orbits[ob] = full
                        if len(orbits) >= need:
                            return [{"orbit_key": k, "u_table": v} for k, v in orbits.items()]
    raise RuntimeError(f"Found only {len(orbits)}/{need} (0,1,3), n3=2 orbits")


def generate_32x7_rho025_support_matched_orbits(need: int = 32, seed: int = 20261227) -> list[dict[str, Any]]:
    """Generate `need` strictly non-isomorphic 32x7 rho_bit=0.25 (d012=(0,2,6), n3=6) orbits via exact 0-1 hypercube MILP."""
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
    e0 = np.zeros(128)
    e0[0] = 1.0
    base_a.append(e0); base_lo.append(1.0); base_hi.append(1.0)
    base_a.append(np.ones(128)); base_lo.append(32.0); base_hi.append(32.0)
    for c in range(7):
        base_a.append(verts[:, c].astype(np.float64)); base_lo.append(16.0); base_hi.append(16.0)
    g1, g2 = {0, 1, 2}, {3, 4, 5}
    for a in range(7):
        for b in range(a + 1, 7):
            want = 0.25 if ((a in g1 and b in g1) or (a in g2 and b in g2)) else 0.0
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
    orbits: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
    for _ in range(need * 4):
        obj = rng.standard_normal(128)
        res = milp(
            c=obj,
            integrality=np.ones(128),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(np.array(base_a), base_lo, base_hi),
        )
        assert res.success, f"32x7 MILP unexpectedly failed after {len(orbits)} orbits: {res.message}"
        sol = np.round(res.x).astype(int)
        tbl = verts[sol == 1]
        ob = mt24.canonical_e27_orbit(tbl)
        if ob not in orbits:
            orbits[ob] = tbl
            for perm in mt24.E27_PERMS:
                cut = np.zeros(128)
                for r_row in tbl[:, perm]:
                    vid = int(sum(int(r_row[k]) << (6 - k) for k in range(7)))
                    cut[vid] = 1.0
                base_a.append(cut); base_lo.append(0.0); base_hi.append(31.0)
            if len(orbits) >= need:
                break
    assert len(orbits) == need
    return [{"orbit_key": k, "u_table": v} for k, v in orbits.items()]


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

    old_p24_orbits: set[str] = set()
    p24_tbl_path = REPO / "study-24" / "tables_p24.json"
    if p24_tbl_path.is_file():
        tb24 = json.loads(p24_tbl_path.read_text(encoding="utf-8"))
        old_p24_orbits = {r["orbit_sha256"] for r in tb24["e28_dev"] + tb24["e28_main"]}

    blocks_a: list[np.ndarray] = []
    for cwt in SYM_WEIGHTS_RHO_A_025:
        c_a4 = np.array([cwt[int(mt24.PATS4[u].sum())] for u in range(16)], dtype=np.int64)
        c_a4[0] -= 1
        blocks_a.append(np.repeat(mt24.PATS4, c_a4, axis=0))

    c15 = mt24.C6_ALL_15
    b3_seed = blocks_a[0][:, :3]
    g_b3 = c15 @ b3_seed
    c4_cands = c15[np.all(g_b3 == 5, axis=1)]
    for idx_c in rng.permutation(len(c4_cands))[:12]:
        blocks_a.append(np.column_stack([b3_seed, c4_cands[idx_c]]))

    for r_a in blocks_a:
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
            tag=f"e32_rA025_rB{int(round(100*rho_b)):03d}_{idx_o:02d}",
        )
        assert rec["orbit_sha256"] not in old_p24_orbits, "Unexpected collision with rho_A=0.00 P24 orbit!"
        c_l = assert_schur_two_block_correlations(np.asarray(rec["L"]), "L", want_rho_a=0.25, want_rho_b=rho_b)
        c_x = assert_schur_two_block_correlations(np.asarray(rec["X"]), "X", want_rho_a=0.25, want_rho_b=rho_b)
        rec["verified_correlations"] = {"L": c_l, "X": c_x}
        wrapped.append(rec)
    return wrapped


def verify_rho050_16x7_impossibility() -> dict[str, Any]:
    """Exhaustive N_ent=16 proof that matching (d0,d1,d2) and n3 at rho_bit=0.50 has strictly 0 solutions."""
    b1_weight_solutions = []
    for x0 in range(1, 17):
        for x1 in range(17):
            for x2 in range(17):
                for x3 in range(17):
                    if x0 + x1 + x2 + x3 == 16 and x1 + 2 * x2 + 3 * x3 == 24 and 3 * (x0 + x3) + (x1 + x2) == 36:
                        b1_weight_solutions.append((x0, x1, x2, x3))
    assert b1_weight_solutions == [(4, 6, 0, 6), (5, 3, 3, 5), (6, 0, 6, 4)]

    pats3 = np.array(list(product([0, 1], repeat=3)), dtype=np.int64)
    b1 = np.repeat(pats3, [6, 0, 0, 2, 0, 2, 2, 4], axis=0)
    b1_nb = b1[1:]
    orth = mt24.C6_ALL_15[np.all((mt24.C6_ALL_15 @ b1_nb) == 4, axis=1)]
    g_orth = orth @ orth.T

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
        "universal_farkas_bounds": verify_universal_farkas_rho_bounds(),
    }


def compute_orbit_power_table(
    sigma2_between: float = 0.0516,
    sigma2_within: float = 0.0781,
) -> list[dict[str, Any]]:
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
            })
    return rows


def build_all_tables_p25() -> dict[str, Any]:
    tb24 = json.loads((REPO / "study-24" / "tables_p24.json").read_text(encoding="utf-8"))
    used_p24_e27 = {r["orbit_sha256"] for r in tb24["e27_dev"] + tb24["e27_main"]}
    used_p24_e28 = {r["orbit_sha256"] for r in tb24["e28_dev"] + tb24["e28_main"]}

    # 1) All 28 remaining untouched 16x7 rho=0.00 (0,1,3), n3=3 orbits + 4 (2 dev + 2 main) (0,1,3), n3=2 orbits
    all_50_r000 = mt24.enumerate_all_e27_orbits(kw=4)
    unused_28 = []
    for o in all_50_r000:
        sha = hashlib.sha256(json.dumps(o["orbit_key"], separators=(",", ":")).encode("utf-8")).hexdigest()
        if sha not in used_p24_e27:
            unused_28.append(o)
    assert len(unused_28) == 28, f"Expected 28 untouched (0,1,3),n3=3 orbits, got {len(unused_28)}"

    extra_n3_2 = enumerate_16x7_rho000_n3_2_orbits(need=4)
    for o in extra_n3_2:
        sha = hashlib.sha256(json.dumps(o["orbit_key"], separators=(",", ":")).encode("utf-8")).hexdigest()
        assert sha not in used_p24_e27

    # 2) 32 strictly non-isomorphic 32x7 rho=0.25 (0,2,6), n3=6 orbits (2 dev + 30 main)
    orbs_32_r025 = generate_32x7_rho025_support_matched_orbits(need=32, seed=20261227)

    e30_dev = [
        wrap_e30_realization(
            extra_n3_2[0]["u_table"], extra_n3_2[0]["orbit_key"], "e30_dev_n16_r000_o00",
            250001, 0.00, (0, 1, 3), 2, True, "e30_dev_n16_r000_o00",
        ),
        wrap_e30_realization(
            orbs_32_r025[0]["u_table"], orbs_32_r025[0]["orbit_key"], "e30_dev_n32_r025_o00",
            250002, 0.25, (0, 2, 6), 6, True, "e30_dev_n32_r025_o00",
        ),
        wrap_e30_realization(
            extra_n3_2[1]["u_table"], extra_n3_2[1]["orbit_key"], "e30_dev_n16_r000_o01",
            250003, 0.00, (0, 1, 3), 2, False, "e30_dev_n16_r000_o01",
        ),
        wrap_e30_realization(
            orbs_32_r025[1]["u_table"], orbs_32_r025[1]["orbit_key"], "e30_dev_n32_r025_o01",
            250004, 0.25, (0, 2, 6), 6, False, "e30_dev_n32_r025_o01",
        ),
    ]

    e30_main = []
    main_r000_pool = [(o, 3) for o in unused_28] + [(o, 2) for o in extra_n3_2[2:4]]
    assert len(main_r000_pool) == 30
    for idx, (o, n3_v) in enumerate(main_r000_pool):
        ouid = f"e30_n16_r000_orbit{idx:02d}"
        e30_main.append(
            wrap_e30_realization(
                o["u_table"], o["orbit_key"], ouid, 251001 + idx, 0.00, (0, 1, 3), n3_v, (idx < 20), ouid,
            )
        )
    for idx, o in enumerate(orbs_32_r025[2:32]):
        ouid = f"e30_n32_r025_orbit{idx:02d}"
        e30_main.append(
            wrap_e30_realization(
                o["u_table"], o["orbit_key"], ouid, 251201 + idx, 0.25, (0, 2, 6), 6, (idx < 20), ouid,
            )
        )
    assert len(e30_main) == 60
    assert sum(1 for r in e30_main if r["in_e31"]) == 40
    all_e30_shas = {r["orbit_sha256"] for r in e30_dev + e30_main}
    assert len(all_e30_shas) == 64
    assert all_e30_shas.isdisjoint(used_p24_e27)

    # 3) 42 strictly non-isomorphic verified actual_rho_A=0.25 Schur orbits (2 dev + 40 main)
    sch_00 = generate_fixed_e28a_schur_orbits(rho_b=0.00, need=21, seed=20261229)
    sch_25 = generate_fixed_e28a_schur_orbits(rho_b=0.25, need=21, seed=20261229)
    e32_dev = [sch_00[0], sch_25[0]]
    e32_dev[0]["orbit_uid"] = "e32_dev_rA025_rB000"
    e32_dev[0]["seed"] = 252001
    e32_dev[1]["orbit_uid"] = "e32_dev_rA025_rB025"
    e32_dev[1]["seed"] = 252002
    e32_main = []
    for idx, rec in enumerate(sch_00[1:21]):
        rec["orbit_uid"] = f"e32_rA025_rB000_orbit{idx:02d}"
        rec["seed"] = 252101 + idx
        e32_main.append(rec)
    for idx, rec in enumerate(sch_25[1:21]):
        rec["orbit_uid"] = f"e32_rA025_rB025_orbit{idx:02d}"
        rec["seed"] = 252201 + idx
        e32_main.append(rec)
    assert len(e32_main) == 40
    all_e32_shas = {r["orbit_sha256"] for r in e32_dev + e32_main}
    assert len(all_e32_shas) == 42
    assert all_e32_shas.isdisjoint(used_p24_e28)

    return {
        "metadata": {
            "series": "kross-cdt25-20261227",
            "e30_main_orbits": 60,
            "e30_n16_rho000_orbits": 30,
            "e30_n32_rho025_orbits": 30,
            "e31_interventional_orbits": 40,
            "e32_verified_rhoA025_schur_orbits": 40,
            "zero_overlap_with_p24_verified": True,
            "universal_farkas_bounds": verify_universal_farkas_rho_bounds(),
        },
        "e30_dev": e30_dev,
        "e30_main": e30_main,
        "e32_dev": e32_dev,
        "e32_main": e32_main,
    }


def run_self_test() -> None:
    farkas = verify_universal_farkas_rho_bounds()
    assert farkas["max_rho_matching_d0_d1_d2_any_N_ent"] == "1/3"
    assert farkas["max_rho_matching_d0_d1_n3_any_N_ent"] == "12/25"
    imp = verify_rho050_16x7_impossibility()
    assert imp["exact_d012_and_n3_matched_tables_count"] == 0
    orbs_00 = generate_fixed_e28a_schur_orbits(rho_b=0.00, need=20)
    orbs_25 = generate_fixed_e28a_schur_orbits(rho_b=0.25, need=20)
    assert len({r["orbit_sha256"] for r in orbs_00 + orbs_25}) == 40
    pwr = compute_orbit_power_table()
    assert len(pwr) == 12
    print(
        "[matched_tables25 --self-test PASSED] Verified universal Farkas rho<=1/3 and rho<=12/25 bounds, "
        "40 unique actual-rho_A=0.25 Schur orbits, exhaustive rho=0.50 N=16 proof (0 solutions), and ICC power table."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build:
        bundle = build_all_tables_p25()
        dst = HERE / "tables_p25.json"
        dst.write_text(json.dumps(bundle, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        print(
            f"[matched_tables25 --build OK] Wrote {dst.name}: "
            f"e30_dev={len(bundle['e30_dev'])}, e30_main={len(bundle['e30_main'])} (40 in E31), "
            f"e32_dev={len(bundle['e32_dev'])}, e32_main={len(bundle['e32_main'])}."
        )
    else:
        run_self_test()


if __name__ == "__main__":
    main()
