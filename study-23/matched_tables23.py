"""Deterministic algebraic generator and verifier for Series P23 familiarity-controlled binary world tables.

Generates `tables_p23.json` containing:
  1. E24-A (Matched Unseen (0,0) Distance-(1,1) Pairwise-Coupling Ladder):
     - 16x7 binary L/X table pairs with 16 unique rows, exact 8 ones / 8 zeros per column,
       within-group pairwise flip-relative correlation rho_bit in {0.00, 0.25, 0.50} on {0,1,2} and {3,4,5},
       EXACT 0.000000 correlation across ALL 15 off-block attribute pairs ({0,1,2}x{3,4,5}, {0,1,2}x{6}, {3,4,5}x{6}),
       and for BOTH target profiles p_coh and p_mix:
         * 0 neighbor copies,
         * exact minimum Hamming distance 1,
         * exact 1 neighbor at Hamming distance 1.
     - 3 dev pairs (1 per rho_bit) + 36 non-permutation-equivalent main pairs (12 per rho_bit in {0.00, 0.25, 0.50};
       Qwen3-4B runs all 36 pairs = 72 models; Llama-3.1-8B runs the 24 extreme pairs rho_bit in {0.00, 0.50} = 48 models).

  2. E24-B (2x2 Combinatorial Profile-Presence Factorial at Fixed Pairwise Correlation):
     - Crosses (pres_coh, pres_mix) in {(0,0), (1,0), (0,1), (1,1)} across fixed pairwise correlation
       rho_bit in {0.00, 0.25} (exact 0.000000 across all 15 off-block pairs), with 6 non-permutation-equivalent
       L/X pairs per cell (8 cells x 6 pairs = 48 pairs = 96 models on Qwen3-4B; the (0,0) cells share the first 6
       non-permutation-equivalent structures of E24-A at rho_bit=0.00 and rho_bit=0.25).

  3. E26 (Schur-Complement Sign-Flip vs. Constant Contrast R(z) at Zero Drift tau=0.00):
     - 16x7 binary L/X table pairs with 16 unique rows, exact 8 ones / 8 zeros per column,
       4-attribute block B_A ({0,1,2,5} in L, {3,4,6,5} in X) at rho_A = 0.25 (critical Schur threshold
       rho_crit = rho_A - 1.5 * rho_A^2 = 0.15625), orthogonal 3-attribute block B_B ({3,4,6} in L, {0,1,2} in X)
       at rho_B in {0.00, 0.25} (exact 0.000000 across all 12 cross-block pairs), and exact unseen (0,0) distance-(1,1)
       profile familiarity (0 neighbor copies, min Hamming distance 1, and exact 1 neighbor at distance 1 for both P and Q):
         * 2 dev pairs (1 per rho_B) + 32 non-permutation-equivalent main pairs (16 per rho_B = 64 models).
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent

PATS3 = np.array([[(u >> 2) & 1, (u >> 1) & 1, u & 1] for u in range(8)], dtype=np.int64)
PATS4 = np.array([[(u >> 3) & 1, (u >> 2) & 1, (u >> 1) & 1, u & 1] for u in range(16)], dtype=np.int64)

C6_ALL_15 = np.zeros((6435, 15), dtype=np.int64)
for _idx_c, _comb in enumerate(itertools.combinations(range(15), 8)):
    C6_ALL_15[_idx_c, list(_comb)] = 1


def _block_counts_16x3(kw: int, t: int) -> np.ndarray | None:
    n0, n1, n2, n3 = 3 * kw - 8 - t, 8 - 2 * kw + t, kw - t, t
    if min(n0, n1, n2, n3) < 0 or n0 < 1:
        return None
    return np.array([n0, n1, n1, n2, n1, n2, n2, n3], dtype=np.int64)


def generate_e24_canonical_tables(
    kw: int,
    pres_coh: bool,
    pres_mix: bool,
    need: int,
    seed: int,
    exclude_sigs: set[tuple[int, ...]] | None = None,
) -> list[np.ndarray]:
    """Return `need` non-permutation-equivalent flip-relative U in {0,1}^{16x7} with U[0] == 0."""
    rng = np.random.default_rng(seed)
    ts = [t for t in range(8) if _block_counts_16x3(kw, t) is not None]
    p_coh = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    p_mix = np.array([1, 0, 0, 1, 1, 0, 0], dtype=np.int64)
    seen = set(exclude_sigs or ())
    out: list[np.ndarray] = []

    for tA in ts:
        cA = _block_counts_16x3(kw, tA).copy()
        cA[0] -= 1
        if pres_coh and cA[7] == 0:
            continue
        if pres_mix and cA[4] == 0:
            continue
        rA = np.repeat(PATS3, cA, axis=0)
        uA = rA @ np.array([4, 2, 1], dtype=np.int64)
        sub_full = C6_ALL_15[np.all((C6_ALL_15 @ rA) == 4, axis=1)]
        if len(sub_full) == 0:
            continue
        coh_pins = [int(np.where(uA == 7)[0][0])] if pres_coh else [None]
        mix_pins = [int(np.where(uA == 4)[0][0])] if pres_mix else [None]
        for ic in coh_pins:
            for im in mix_pins:
                m0 = np.ones(len(sub_full), dtype=bool)
                m1 = np.ones(len(sub_full), dtype=bool)
                m2 = np.ones(len(sub_full), dtype=bool)
                mc = np.ones(len(sub_full), dtype=bool)
                if ic is not None:
                    m0 &= (sub_full[:, ic] == 0)
                    m1 &= (sub_full[:, ic] == 0)
                    m2 &= (sub_full[:, ic] == 0)
                    mc &= (sub_full[:, ic] == 0)
                if im is not None:
                    m0 &= (sub_full[:, im] == 1)
                    m1 &= (sub_full[:, im] == 1)
                    m2 &= (sub_full[:, im] == 0)
                    mc &= (sub_full[:, im] == 0)
                s0, s1, s2, sc = sub_full[m0], sub_full[m1], sub_full[m2], sub_full[mc]
                if min(len(s0), len(s1), len(s2), len(sc)) == 0:
                    continue
                s0 = s0[rng.permutation(len(s0))[:90]]
                s1 = s1[rng.permutation(len(s1))[:90]]
                s2 = s2[rng.permutation(len(s2))[:90]]
                sc = sc[rng.permutation(len(sc))[:140]]
                g01, g02, g12 = s0 @ s1.T, s0 @ s2.T, s1 @ s2.T
                g0c, g1c, g2c = s0 @ sc.T, s1 @ sc.T, s2 @ sc.T
                for i0 in range(len(s0)):
                    j1s = np.where(g01[i0] == kw)[0]
                    j2s = np.where(g02[i0] == kw)[0]
                    for i1 in j1s:
                        ks = j2s[g12[i1, j2s] == kw]
                        for i2 in ks:
                            ok_c = (g0c[i0] == 4) & (g1c[i1] == 4) & (g2c[i2] == 4)
                            for c6 in sc[ok_c][:20]:
                                neigh = np.column_stack([rA, s0[i0], s1[i1], s2[i2], c6])
                                full = np.vstack([np.zeros((1, 7), dtype=np.int64), neigh])
                                keys = (full @ (1 << np.arange(7, dtype=np.int64))).tolist()
                                if len(set(keys)) != 16:
                                    continue
                                dc = np.sum(neigh != p_coh[None, :], axis=1)
                                dm = np.sum(neigh != p_mix[None, :], axis=1)
                                ok_pc = (int(np.sum(dc == 0)) == 1) if pres_coh else (
                                    int(np.sum(dc == 0)) == 0 and int(np.min(dc)) == 1 and int(np.sum(dc == 1)) == 1
                                )
                                ok_pm = (int(np.sum(dm == 0)) == 1) if pres_mix else (
                                    int(np.sum(dm == 0)) == 0 and int(np.min(dm)) == 1 and int(np.sum(dm == 1)) == 1
                                )
                                if ok_pc and ok_pm:
                                    sig = tuple(sorted(int(x) for x in keys))
                                    if sig not in seen:
                                        seen.add(sig)
                                        out.append(full)
                                        if len(out) >= need:
                                            return out
    raise RuntimeError(f"Could only find {len(out)}/{need} tables for kw={kw}, pres=({pres_coh},{pres_mix})")


def wrap_e24_pair(u_canonical: np.ndarray, seed: int, rho_bit: float, pres_coh: bool, pres_mix: bool, tag: str) -> dict[str, Any]:
    """Randomize neighbor entity ordering (rows 1..15) and column polarity target_0 while preserving exact distances and correlations."""
    rng = np.random.default_rng(seed)
    perm_neigh = rng.permutation(15) + 1
    u_perm = np.vstack([u_canonical[0:1], u_canonical[perm_neigh]])
    target_0 = rng.integers(0, 2, size=7, dtype=np.int64)
    l_tbl = (u_perm ^ target_0[None, :]).astype(np.int64)
    x_tbl = l_tbl[:, [0, 3, 4, 1, 2, 5, 6]].copy()
    # Notice: in X we swap columns (1,2)<->(3,4), AND to keep target_0 identical between L and X while preserving distances,
    # XOR X with (x_tbl[0] ^ target_0)!
    x_tbl = (x_tbl ^ x_tbl[0:1] ^ target_0[None, :]).astype(np.int64)

    verify_e24_pair_invariants(l_tbl, x_tbl, rho_bit, pres_coh, pres_mix)
    sig_u = sorted(int(v) for v in (u_canonical @ (1 << np.arange(7, dtype=np.int64))).tolist())
    l_sha = hashlib.sha256(json.dumps(l_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    x_sha = hashlib.sha256(json.dumps(x_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "tag": tag,
        "seed": int(seed),
        "rho_bit": float(rho_bit),
        "pres_coh": int(pres_coh),
        "pres_mix": int(pres_mix),
        "canonical_row_signature": sig_u,
        "L_sha256": l_sha,
        "X_sha256": x_sha,
        "L": l_tbl.tolist(),
        "X": x_tbl.tolist(),
    }


def verify_e24_pair_invariants(l_tbl: np.ndarray, x_tbl: np.ndarray, rho_bit: float, pres_coh: bool, pres_mix: bool) -> None:
    assert l_tbl.shape == (16, 7) and x_tbl.shape == (16, 7)
    assert np.array_equal(l_tbl[0], x_tbl[0])
    assert np.all(l_tbl.sum(axis=0) == 8) and np.all(x_tbl.sum(axis=0) == 8)
    assert len(set((l_tbl @ (1 << np.arange(7))).tolist())) == 16
    assert len(set((x_tbl @ (1 << np.arange(7))).tolist())) == 16
    assert np.array_equal((2 * l_tbl - 1) @ (2 * l_tbl - 1).T, (2 * x_tbl - 1) @ (2 * x_tbl - 1).T)

    for st, tbl in (("L", l_tbl), ("X", x_tbl)):
        fl_s = (1 - 2 * tbl[0]).astype(np.float64)
        s_rel = (2 * tbl.astype(np.float64) - 1.0) * fl_s[None, :]
        corr = (s_rel.T @ s_rel) / 16.0
        g1 = (0, 1, 2) if st == "L" else (0, 3, 4)
        g2 = (3, 4, 5) if st == "L" else (1, 2, 5)
        for grp in (g1, g2):
            for a in grp:
                for b in grp:
                    if a < b:
                        assert abs(float(corr[a, b]) - rho_bit) < 1e-12, f"{st} within corr mismatch: {corr[a, b]} != {rho_bit}"
        for a in range(7):
            for b in range(a + 1, 7):
                if not ((a in g1 and b in g1) or (a in g2 and b in g2)):
                    assert abs(float(corr[a, b])) < 1e-12, f"{st} off-block corr({a},{b}) = {corr[a, b]} != 0"

        coh_mask, mix_mask = ((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))
        p_c = tbl[0].copy()
        p_c[list(coh_mask)] ^= 1
        p_m = tbl[0].copy()
        p_m[list(mix_mask)] ^= 1
        dc = np.sum(tbl[1:] != p_c[None, :], axis=1)
        dm = np.sum(tbl[1:] != p_m[None, :], axis=1)
        if pres_coh:
            assert int(np.sum(dc == 0)) == 1
        else:
            assert int(np.sum(dc == 0)) == 0 and int(np.min(dc)) == 1 and int(np.sum(dc == 1)) == 1
        if pres_mix:
            assert int(np.sum(dm == 0)) == 1
        else:
            assert int(np.sum(dm == 0)) == 0 and int(np.min(dm)) == 1 and int(np.sum(dm == 1)) == 1


def generate_e26_canonical_tables(
    kB: int,
    need: int,
    seed: int,
    exclude_sigs: set[tuple[int, ...]] | None = None,
) -> list[np.ndarray]:
    """Return `need` non-permutation-equivalent 16x7 Schur-vs-contrast tables with rho_A=0.25 (rho_crit=0.15625), rho_B=(kB-4)/4 in {0.00, 0.25}."""
    rng = np.random.default_rng(seed)
    ca_specs = (
        {0: 4, 1: 0, 2: 1, 3: 1, 4: 2},
        {0: 2, 1: 1, 2: 1, 3: 0, 4: 4},
    )
    p_inc = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    p_cmp = np.array([0, 0, 0, 1, 1, 0, 1], dtype=np.int64)
    seen = set(exclude_sigs or ())
    out: list[np.ndarray] = []

    for c_wt in ca_specs:
        cA4 = np.array([c_wt[int(PATS4[u].sum())] for u in range(16)], dtype=np.int64)
        cA4[0] -= 1
        rA = np.repeat(PATS4, cA4, axis=0)
        sub_full = C6_ALL_15[np.all((C6_ALL_15 @ rA) == 4, axis=1)]
        if len(sub_full) == 0:
            continue
        sub = sub_full[rng.permutation(len(sub_full))[:240]]
        gram = sub @ sub.T
        for i0 in range(len(sub)):
            js = np.where(gram[i0, i0 + 1 :] == kB)[0] + (i0 + 1)
            for i1 in js:
                ks = js[(js > i1) & (gram[i1, js] == kB)]
                for i2 in ks:
                    neigh = np.zeros((15, 7), dtype=np.int64)
                    neigh[:, [0, 1, 2, 5]] = rA
                    neigh[:, [3, 4, 6]] = np.column_stack([sub[i0], sub[i1], sub[i2]])
                    full = np.vstack([np.zeros((1, 7), dtype=np.int64), neigh])
                    keys = (full @ (1 << np.arange(7, dtype=np.int64))).tolist()
                    if len(set(keys)) != 16:
                        continue
                    di = np.sum(neigh != p_inc[None, :], axis=1)
                    dc = np.sum(neigh != p_cmp[None, :], axis=1)
                    if (
                        int(np.sum(di == 0)) == 0
                        and int(np.sum(dc == 0)) == 0
                        and int(np.min(di)) == 1
                        and int(np.min(dc)) == 1
                        and int(np.sum(di == 1)) == 1
                        and int(np.sum(dc == 1)) == 1
                    ):
                        sig = tuple(sorted(int(x) for x in keys))
                        if sig not in seen:
                            seen.add(sig)
                            out.append(full)
                            if len(out) >= need:
                                return out
    raise RuntimeError(f"Could only find {len(out)}/{need} E26 16x7 tables for kB={kB}")


def wrap_e26_pair(u_canonical: np.ndarray, seed: int, rho_B: float, tag: str) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    perm_neigh = rng.permutation(15) + 1
    u_perm = np.vstack([u_canonical[0:1], u_canonical[perm_neigh]])
    target_0 = rng.integers(0, 2, size=7, dtype=np.int64)
    l_tbl = (u_perm ^ target_0[None, :]).astype(np.int64)
    x_tbl = l_tbl[:, [3, 4, 6, 0, 1, 5, 2]].copy()
    x_tbl = (x_tbl ^ x_tbl[0:1] ^ target_0[None, :]).astype(np.int64)

    assert l_tbl.shape == (16, 7) and x_tbl.shape == (16, 7)
    assert np.array_equal(l_tbl[0], x_tbl[0])
    assert np.all(l_tbl.sum(axis=0) == 8) and np.all(x_tbl.sum(axis=0) == 8)
    assert len(set((l_tbl @ (1 << np.arange(7))).tolist())) == 16
    assert len(set((x_tbl @ (1 << np.arange(7))).tolist())) == 16

    for st, tbl in (("L", l_tbl), ("X", x_tbl)):
        fl_s = (1 - 2 * tbl[0]).astype(np.float64)
        s_rel = (2 * tbl.astype(np.float64) - 1.0) * fl_s[None, :]
        corr = (s_rel.T @ s_rel) / 16.0
        g4 = (0, 1, 2, 5) if st == "L" else (3, 4, 6, 5)
        g3 = (3, 4, 6) if st == "L" else (0, 1, 2)
        for a in g4:
            for b in g4:
                if a < b:
                    assert abs(float(corr[a, b]) - 0.25) < 1e-12
        for a in g3:
            for b in g3:
                if a < b:
                    assert abs(float(corr[a, b]) - rho_B) < 1e-12
        for a in g4:
            for b in g3:
                assert abs(float(corr[a, b])) < 1e-12
        inc_m, cmp_m = ((0, 1, 2), (3, 4, 6)) if st == "L" else ((3, 4, 6), (0, 1, 2))
        pi, pc = tbl[0].copy(), tbl[0].copy()
        pi[list(inc_m)] ^= 1
        pc[list(cmp_m)] ^= 1
        di = np.sum(tbl[1:] != pi[None, :], axis=1)
        dc = np.sum(tbl[1:] != pc[None, :], axis=1)
        assert int(np.sum(di == 0)) == 0 and int(np.sum(dc == 0)) == 0
        assert int(np.min(di)) == 1 and int(np.min(dc)) == 1 and int(np.sum(di == 1)) == 1 and int(np.sum(dc == 1)) == 1

    sig_u = sorted(int(v) for v in (u_canonical @ (1 << np.arange(7, dtype=np.int64))).tolist())
    return {
        "tag": tag,
        "seed": int(seed),
        "rho_A": 0.25,
        "rho_crit": 0.15625,
        "rho_B": float(rho_B),
        "dist1_neighbors_each": 1,
        "canonical_row_signature": sig_u,
        "L_sha256": hashlib.sha256(json.dumps(l_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
        "X_sha256": hashlib.sha256(json.dumps(x_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest(),
        "L": l_tbl.tolist(),
        "X": x_tbl.tolist(),
    }


def build_all_tables() -> dict[str, Any]:
    e24a_dev = []
    e24a_main = []
    sigs_by_kw: dict[int, set[tuple[int, ...]]] = {4: set(), 5: set(), 6: set()}

    # E24-A: 1 dev + 12 main per rho_bit in {0.00, 0.25, 0.50}
    for tier_idx, (kw, rho) in enumerate(((4, 0.00), (5, 0.25), (6, 0.50))):
        u_list = generate_e24_canonical_tables(kw, False, False, need=13, seed=230100 + 37 * kw)
        for u in u_list:
            sigs_by_kw[kw].add(tuple(sorted(int(v) for v in (u @ (1 << np.arange(7, dtype=np.int64))).tolist())))
        e24a_dev.append(wrap_e24_pair(u_list[0], seed=234001 + tier_idx, rho_bit=rho, pres_coh=False, pres_mix=False, tag=f"e24a_dev_rho{int(round(rho*100)):02d}"))
        for j, u_m in enumerate(u_list[1:], 1):
            sd = 234100 + tier_idx * 100 + j
            e24a_main.append(wrap_e24_pair(u_m, seed=sd, rho_bit=rho, pres_coh=False, pres_mix=False, tag=f"e24a_main_rho{int(round(rho*100)):02d}_{j:02d}"))

    # E24-B: 2x2 presence factorial across rho_bit in {0.00, 0.25} (6 pairs/cell; (0,0) references first 6 main pairs of E24-A, plus 36 new pairs for (1,0), (0,1), (1,1))
    e24b_new_main = []
    e24b_shared_00_seeds = {
        "0.00": [r["seed"] for r in e24a_main if abs(r["rho_bit"] - 0.00) < 1e-9][:6],
        "0.25": [r["seed"] for r in e24a_main if abs(r["rho_bit"] - 0.25) < 1e-9][:6],
    }
    cell_idx = 0
    for kw, rho in ((4, 0.00), (5, 0.25)):
        for pc, pm in ((True, False), (False, True), (True, True)):
            cell_idx += 1
            u_cell = generate_e24_canonical_tables(kw, pc, pm, need=6, seed=230500 + 53 * cell_idx, exclude_sigs=sigs_by_kw[kw])
            for u in u_cell:
                sigs_by_kw[kw].add(tuple(sorted(int(v) for v in (u @ (1 << np.arange(7, dtype=np.int64))).tolist())))
            for j, u_m in enumerate(u_cell, 1):
                sd = 234500 + cell_idx * 100 + j
                e24b_new_main.append(
                    wrap_e24_pair(u_m, seed=sd, rho_bit=rho, pres_coh=pc, pres_mix=pm, tag=f"e24b_main_rho{int(round(rho*100)):02d}_c{int(pc)}m{int(pm)}_{j:02d}")
                )

    # E26: 1 dev + 16 main per rho_B in {0.00, 0.25} at rho_A = 0.25 (rho_crit = 0.15625)
    e26_dev, e26_main = [], []
    for tier_idx, (kB, rhoB) in enumerate(((4, 0.00), (5, 0.25))):
        u_e26 = generate_e26_canonical_tables(kB, need=17, seed=230900 + 41 * kB)
        e26_dev.append(wrap_e26_pair(u_e26[0], seed=236001 + tier_idx, rho_B=rhoB, tag=f"e26_dev_rhoB{int(round(rhoB*100)):02d}"))
        for j, u_m in enumerate(u_e26[1:], 1):
            sd = 236100 + tier_idx * 100 + j
            e26_main.append(wrap_e26_pair(u_m, seed=sd, rho_B=rhoB, tag=f"e26_main_rhoB{int(round(rhoB*100)):02d}_{j:02d}"))

    # Verify global non-permutation uniqueness within E24 and within E26
    all_e24_sigs = [tuple(r["canonical_row_signature"]) for r in (e24a_dev + e24a_main + e24b_new_main)]
    assert len(set(all_e24_sigs)) == len(all_e24_sigs), "Duplicate canonical row signature in E24!"
    all_e26_sigs = [tuple(r["canonical_row_signature"]) for r in (e26_dev + e26_main)]
    assert len(set(all_e26_sigs)) == len(all_e26_sigs), "Duplicate canonical row signature in E26!"

    return {
        "series": "kross-cdt23-20261226",
        "summary": {
            "e24a_dev_pairs": len(e24a_dev),
            "e24a_main_pairs": len(e24a_main),
            "e24b_new_main_pairs": len(e24b_new_main),
            "e24b_total_factorial_pairs": len(e24b_new_main) + 12,
            "e26_dev_pairs": len(e26_dev),
            "e26_main_pairs": len(e26_main),
        },
        "e24a_dev": e24a_dev,
        "e24a_main": e24a_main,
        "e24b_shared_00_seeds": e24b_shared_00_seeds,
        "e24b_new_main": e24b_new_main,
        "e26_dev": e26_dev,
        "e26_main": e26_main,
    }


def main() -> None:
    payload = build_all_tables()
    dst = HERE / "tables_p23.json"
    dst.write_text(json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Generated and verified", dst, json.dumps(payload["summary"]), flush=True)


if __name__ == "__main__":
    main()
