"""Deterministic algebraic generator and exhaustive orbit verifier for Series P24 (`tables_p24.json`).

Generates and verifies:
  1. E27 (Higher-Order Support-Matched 16x7 Tables at rho_bit in {0.00, 0.25}):
     - Exhaustively enumerates ALL non-isomorphic orbits (mod {1<->2} x {3<->4} symmetry) in {0,1}^{16x7} with:
         * 16 unique rows, U[0] == 0, exact 8 ones / 8 zeros per column,
         * within-block flip-relative correlation rho_bit in {0.00, 0.25} on {0,1,2} and {3,4,5},
         * EXACT 0.000000 correlation across ALL 15 off-block attribute pairs,
         * EXACT (d=0, d=1, d=2) = (0, 1, 3) neighbor Hamming counts for BOTH P={0,1,2} and Q={0,3,4}, AND
         * EXACT 3-tuple target marginal count (n3_P, n3_Q) = (3, 3) for BOTH P and Q.
     - Proves exhaustively that |Orbits(rho=0.00)| == 50 and |Orbits(rho=0.25)| == 20.
     - Allocates:
         * `e27_dev`: 2 disjoint orbits from the surplus rho=0.00 pool (0 overlap with `e27_main`).
         * `e27_main`: 20 stratified orbits at rho=0.00 (including all 16 cross-axis `(6,1),(5,1),(3,6),(3,5)` orbits +
           2 `(6,6)` + 2 `(5,5)`) and ALL 20 exhaustive orbits at rho=0.25 (`rep=0` shared across Qwen3-4B and Llama-3.1-8B),
           plus `rep=1` independent entity/polarity/lexical-relation realizations on the first 8 orbits per tier for Qwen3-4B
           variance-component and within-orbit mediation analysis (56 L/X pairs on Qwen3-4B, 40 shared rep=0 L/X pairs on Llama-3.1-8B).

  2. E28-A (40 Strictly Non-Isomorphic Schur-vs.-Contrast Orbits at rho_A=0.25, rho_B in {0.00, 0.25}):
     - Enforces canonical Schur symmetry-orbit uniqueness (mod S_{0,1,2} x S_{3,4,6} permutations) so all 20 + 20 = 40 main
       pairs (and 2 disjoint dev pairs) are strictly non-isomorphic structures with 16 unique rows, 0.000000 across all 12
       off-block pairs, and exact (d=0, d=1) = (0, 1) unseen familiarity for both P={0,1,2} (3-of-4) and Q={3,4,6} (3-of-3).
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

E27_PERMS = [[0] + list(i) + list(j) + [5, 6] for i in ([1, 2], [2, 1]) for j in ([3, 4], [4, 3])]
SCHUR_PERMS = [
    list(pA) + [pB[0], pB[1], 5, pB[2]]
    for pA in itertools.permutations([0, 1, 2])
    for pB in itertools.permutations([3, 4, 6])
]


def canonical_e27_orbit(u_tbl: np.ndarray) -> tuple[tuple[int, ...], ...]:
    u_rel = u_tbl ^ u_tbl[0:1]
    return min(tuple(sorted(map(tuple, u_rel[:, p].tolist()))) for p in E27_PERMS)


def canonical_schur_orbit(u_tbl: np.ndarray) -> tuple[tuple[int, ...], ...]:
    u_rel = u_tbl ^ u_tbl[0:1]
    return min(tuple(sorted(map(tuple, u_rel[:, p].tolist()))) for p in SCHUR_PERMS)


def _role_of_axis(ax: int, mask: tuple[int, int, int]) -> str:
    if ax in mask:
        return "edited"
    return "indep6" if ax == 6 else "pres_block"


def enumerate_all_e27_orbits(kw: int) -> list[dict[str, Any]]:
    """Exhaustively enumerate all non-isomorphic (d0=0, d1=1, d2=3, n3=3) 16x7 orbits for kw in {4 (rho=0), 5 (rho=0.25)}."""
    tA = 3
    n0, n1, n2, n3 = 3 * kw - 8 - tA, 8 - 2 * kw + tA, kw - tA, tA
    cA = np.array([n0 - 1, n1, n1, n2, n1, n2, n2, n3], dtype=np.int64)
    rA = np.repeat(PATS3, cA, axis=0)
    p_coh = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    p_mix = np.array([1, 0, 0, 1, 1, 0, 0], dtype=np.int64)
    dA_coh = np.sum(rA != p_coh[:3][None, :], axis=1)
    dA_mix = np.sum(rA != p_mix[:3][None, :], axis=1)
    r0_mask = rA[:, 0] == 1

    sub = C6_ALL_15[np.all((C6_ALL_15 @ rA) == 4, axis=1)]
    gram = sub @ sub.T
    orbits: dict[tuple[tuple[int, ...], ...], dict[str, Any]] = {}

    for i0 in range(len(sub)):
        j1s = np.where(gram[i0] == kw)[0]
        if len(j1s) == 0:
            continue
        n3_m = (sub[i0, r0_mask][None, :] * sub[j1s][:, r0_mask]).sum(axis=1)
        j1s = j1s[n3_m == 3]
        if len(j1s) == 0:
            continue
        j2s = np.where(gram[i0] == kw)[0]
        for i1 in j1s:
            ks = j2s[gram[i1, j2s] == kw]
            if len(ks) == 0:
                continue
            s01 = sub[i0] + sub[i1]
            dm_base = dA_mix + (1 - sub[i0]) + (1 - sub[i1])
            ok01 = (gram[i0] == 4) & (gram[i1] == 4)
            for i2 in ks:
                ok_idx = np.where(ok01 & (gram[i2] == 4))[0]
                if len(ok_idx) == 0:
                    continue
                dc_pre = dA_coh + s01 + sub[i2]
                dm_pre = dm_base + sub[i2]
                c6s = sub[ok_idx]
                dc_mat = dc_pre[None, :] + c6s
                dm_mat = dm_pre[None, :] + c6s
                valid = (
                    (np.sum(dc_mat == 0, axis=1) == 0)
                    & (np.sum(dc_mat == 1, axis=1) == 1)
                    & (np.sum(dc_mat == 2, axis=1) == 3)
                    & (np.sum(dm_mat == 0, axis=1) == 0)
                    & (np.sum(dm_mat == 1, axis=1) == 1)
                    & (np.sum(dm_mat == 2, axis=1) == 3)
                )
                for idx_v in np.where(valid)[0]:
                    neigh = np.column_stack([rA, sub[i0], sub[i1], sub[i2], c6s[idx_v]])
                    full = np.vstack([np.zeros((1, 7), dtype=np.int64), neigh])
                    if len(set((full @ (1 << np.arange(7))).tolist())) != 16:
                        continue
                    ob = canonical_e27_orbit(full)
                    if ob not in orbits:
                        dc1 = neigh[np.sum(neigh != p_coh[None, :], axis=1) == 1][0]
                        dm1 = neigh[np.sum(neigh != p_mix[None, :], axis=1) == 1][0]
                        ax_c = int(np.where(dc1 != p_coh)[0][0])
                        ax_m = int(np.where(dm1 != p_mix)[0][0])
                        orbits[ob] = {
                            "orbit_key": ob,
                            "u_table": full,
                            "d1_axes_in_L": (ax_c, ax_m),
                            "d1_roles_in_L": (_role_of_axis(ax_c, (0, 1, 2)), _role_of_axis(ax_m, (0, 3, 4))),
                        }
    out = [orbits[k] for k in sorted(orbits.keys())]
    return out


def wrap_e27_realization(
    u_canonical: np.ndarray,
    orbit_key: tuple[tuple[int, ...], ...],
    orbit_uid: str,
    rep_idx: int,
    seed: int,
    rho_bit: float,
    d1_axes_in_L: tuple[int, int],
    d1_roles_in_L: tuple[str, str],
    tag: str,
) -> dict[str, Any]:
    """Randomize neighbor ordering, column polarity, entity naming permutation, and lexical relation permutation."""
    rng = np.random.default_rng(seed)
    perm_neigh = rng.permutation(15) + 1
    u_perm = np.vstack([u_canonical[0:1], u_canonical[perm_neigh]])
    target_0 = rng.integers(0, 2, size=7, dtype=np.int64)
    l_tbl = (u_perm ^ target_0[None, :]).astype(np.int64)
    x_tbl = l_tbl[:, [0, 3, 4, 1, 2, 5, 6]].copy()
    x_tbl = (x_tbl ^ x_tbl[0:1] ^ target_0[None, :]).astype(np.int64)

    ent_perm = rng.permutation(16).tolist()
    rel_perm = rng.permutation(7).tolist()

    verify_e27_pair_invariants(l_tbl, x_tbl, rho_bit)
    orbit_sha = hashlib.sha256(json.dumps(orbit_key, separators=(",", ":")).encode("utf-8")).hexdigest()
    l_sha = hashlib.sha256(json.dumps(l_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    x_sha = hashlib.sha256(json.dumps(x_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "tag": tag,
        "orbit_uid": orbit_uid,
        "orbit_sha256": orbit_sha,
        "rep_idx": int(rep_idx),
        "seed": int(seed),
        "rho_bit": float(rho_bit),
        "d1_axes_in_L": list(d1_axes_in_L),
        "d1_roles_in_L": list(d1_roles_in_L),
        "ent_perm": ent_perm,
        "rel_perm": rel_perm,
        "L_sha256": l_sha,
        "X_sha256": x_sha,
        "L": l_tbl.tolist(),
        "X": x_tbl.tolist(),
    }


def verify_e27_pair_invariants(l_tbl: np.ndarray, x_tbl: np.ndarray, rho_bit: float) -> None:
    assert l_tbl.shape == (16, 7) and x_tbl.shape == (16, 7)
    assert np.array_equal(l_tbl[0], x_tbl[0])
    assert np.all(l_tbl.sum(axis=0) == 8) and np.all(x_tbl.sum(axis=0) == 8)
    assert len(set((l_tbl @ (1 << np.arange(7))).tolist())) == 16
    assert len(set((x_tbl @ (1 << np.arange(7))).tolist())) == 16
    assert canonical_e27_orbit(l_tbl) == canonical_e27_orbit(x_tbl[:, [0, 3, 4, 1, 2, 5, 6]])

    for st, tbl in (("L", l_tbl), ("X", x_tbl)):
        fl_s = (1 - 2 * tbl[0]).astype(np.float64)
        s_rel = (2 * tbl.astype(np.float64) - 1.0) * fl_s[None, :]
        corr = (s_rel.T @ s_rel) / 16.0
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
            assert int(np.sum(d_vec == 0)) == 0
            assert int(np.sum(d_vec == 1)) == 1
            assert int(np.sum(d_vec == 2)) == 3
            n3 = int(np.sum(np.all(tbl[1:][:, list(msk)] == p_t[None, list(msk)], axis=1)))
            assert n3 == 3, f"{st} mask {msk} 3-tuple support {n3} != 3"


def generate_e28_schur_orbits(kB: int, need: int, seed: int) -> list[tuple[tuple[tuple[int, ...], ...], np.ndarray]]:
    rng = np.random.default_rng(seed)
    valid_wts = ({0: 1, 1: 1, 2: 1, 3: 1, 4: 1}, {0: 2, 1: 1, 2: 1, 3: 0, 4: 4})
    p_inc = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    p_cmp = np.array([0, 0, 0, 1, 1, 0, 1], dtype=np.int64)
    seen: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}

    for cwt in valid_wts:
        cA4 = np.array([cwt[int(PATS4[u].sum())] for u in range(16)], dtype=np.int64)
        cA4[0] -= 1
        rA = np.repeat(PATS4, cA4, axis=0)
        sub_full = C6_ALL_15[np.all((C6_ALL_15 @ rA) == 4, axis=1)]
        sub = sub_full[rng.permutation(len(sub_full))[:360]]
        gram = sub @ sub.T
        for i0 in range(len(sub)):
            js = np.where(gram[i0, i0 + 1 :] == kB)[0] + (i0 + 1)
            for i1 in js:
                ks = js[(js > i1) & (gram[i1, js] == kB)]
                for i2 in ks[:24]:
                    neigh = np.zeros((15, 7), dtype=np.int64)
                    neigh[:, [0, 1, 2, 5]] = rA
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
                    ob = canonical_schur_orbit(full)
                    if ob not in seen:
                        seen[ob] = full
                        if len(seen) >= need:
                            return list(seen.items())
    raise RuntimeError(f"Found only {len(seen)}/{need} Schur orbits for kB={kB}")


def wrap_e28_schur_pair(
    orbit_key: tuple[tuple[int, ...], ...],
    u_canonical: np.ndarray,
    orbit_uid: str,
    seed: int,
    rho_B: float,
    tag: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    perm_neigh = rng.permutation(15) + 1
    u_perm = np.vstack([u_canonical[0:1], u_canonical[perm_neigh]])
    target_0 = rng.integers(0, 2, size=7, dtype=np.int64)
    l_tbl = (u_perm ^ target_0[None, :]).astype(np.int64)
    x_tbl = l_tbl[:, [3, 4, 6, 0, 1, 5, 2]].copy()
    x_tbl = (x_tbl ^ x_tbl[0:1] ^ target_0[None, :]).astype(np.int64)

    orbit_sha = hashlib.sha256(json.dumps(orbit_key, separators=(",", ":")).encode("utf-8")).hexdigest()
    l_sha = hashlib.sha256(json.dumps(l_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    x_sha = hashlib.sha256(json.dumps(x_tbl.tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "tag": tag,
        "orbit_uid": orbit_uid,
        "orbit_sha256": orbit_sha,
        "seed": int(seed),
        "rho_A": 0.25,
        "rho_crit": 0.15625,
        "rho_B": float(rho_B),
        "L_sha256": l_sha,
        "X_sha256": x_sha,
        "L": l_tbl.tolist(),
        "X": x_tbl.tolist(),
    }


def build_all_tables_p24() -> dict[str, Any]:
    orbits_000 = enumerate_all_e27_orbits(kw=4)
    orbits_025 = enumerate_all_e27_orbits(kw=5)
    assert len(orbits_000) == 50, f"Expected exhaustive 50 orbits at rho=0.00, got {len(orbits_000)}"
    assert len(orbits_025) == 20, f"Expected exhaustive 20 orbits at rho=0.25, got {len(orbits_025)}"

    rng_sel = np.random.default_rng(240700)
    cross_000 = [o for o in orbits_000 if o["d1_axes_in_L"][0] != o["d1_axes_in_L"][1]]
    diag6_000 = [o for o in orbits_000 if o["d1_axes_in_L"] == (6, 6)]
    diag5_000 = [o for o in orbits_000 if o["d1_axes_in_L"] == (5, 5)]
    assert len(cross_000) == 16 and len(diag6_000) == 17 and len(diag5_000) == 17

    p6 = rng_sel.permutation(len(diag6_000))
    p5 = rng_sel.permutation(len(diag5_000))
    dev_orbits_000 = [diag6_000[int(p6[0])], diag5_000[int(p5[0])]]
    main_orbits_000 = (
        list(cross_000)
        + [diag6_000[int(p6[1])], diag6_000[int(p6[2])]]
        + [diag5_000[int(p5[1])], diag5_000[int(p5[2])]]
    )
    assert len(main_orbits_000) == 20
    assert {o["orbit_key"] for o in dev_orbits_000}.isdisjoint({o["orbit_key"] for o in main_orbits_000})

    e27_dev = [
        wrap_e27_realization(
            o["u_table"],
            o["orbit_key"],
            f"e27_dev_r000_o{idx:02d}",
            0,
            240001 + idx,
            0.00,
            o["d1_axes_in_L"],
            o["d1_roles_in_L"],
            f"e27_dev_r000_{idx:02d}",
        )
        for idx, o in enumerate(dev_orbits_000)
    ]

    e27_main = []
    for tier_off, (rho_v, orb_list, r_tag) in enumerate(((0.00, main_orbits_000, "r000"), (0.25, orbits_025, "r025"))):
        for o_idx, o in enumerate(orb_list):
            o_uid = f"e27_{r_tag}_orbit{o_idx:02d}"
            n_reps = 2 if o_idx < 8 else 1
            for rep_i in range(n_reps):
                sd = 241000 + tier_off * 200 + rep_i * 100 + o_idx + 1
                e27_main.append(
                    wrap_e27_realization(
                        o["u_table"],
                        o["orbit_key"],
                        o_uid,
                        rep_i,
                        sd,
                        rho_v,
                        o["d1_axes_in_L"],
                        o["d1_roles_in_L"],
                        f"{o_uid}_rep{rep_i}",
                    )
                )
    assert len(e27_main) == 56  # 28 realizations per tier (20 unique orbits + 8 rep=1 realizations)

    sch_000 = generate_e28_schur_orbits(kB=4, need=21, seed=248100)
    sch_025 = generate_e28_schur_orbits(kB=5, need=21, seed=248200)
    e28_dev = [
        wrap_e28_schur_pair(sch_000[0][0], sch_000[0][1], "e28_dev_rb000", 248001, 0.00, "e28_dev_rb000"),
        wrap_e28_schur_pair(sch_025[0][0], sch_025[0][1], "e28_dev_rb025", 248002, 0.25, "e28_dev_rb025"),
    ]
    e28_main = []
    for t_off, (rb, slist, rtag) in enumerate(((0.00, sch_000[1:21], "rb000"), (0.25, sch_025[1:21], "rb025"))):
        for idx, (ob_k, u_t) in enumerate(slist):
            sd = 248101 + t_off * 100 + idx
            e28_main.append(
                wrap_e28_schur_pair(ob_k, u_t, f"e28_{rtag}_orbit{idx:02d}", sd, rb, f"e28_{rtag}_orbit{idx:02d}")
            )
    assert len({r["orbit_sha256"] for r in e28_dev + e28_main}) == 42

    return {
        "census_metadata": {
            "exhaustive_e27_16x7_orbits_rho000": 50,
            "exhaustive_e27_16x7_orbits_rho025": 20,
            "matched_invariants": {"d0": 0, "d1": 1, "d2": 3, "n3_target_triple": 3, "off_block_corr": 0.0},
            "e27_main_unique_orbits_per_tier": 20,
            "e27_main_replicated_orbits_per_tier_qwen": 8,
            "e28_main_unique_schur_orbits_per_tier": 20,
        },
        "e27_dev": e27_dev,
        "e27_main": e27_main,
        "e28_dev": e28_dev,
        "e28_main": e28_main,
    }


def main() -> None:
    bundle = build_all_tables_p24()
    dst = HERE / "tables_p24.json"
    dst.write_text(json.dumps(bundle, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(
        f"[matched_tables24 OK] Wrote {dst.name}: "
        f"e27_dev={len(bundle['e27_dev'])}, e27_main={len(bundle['e27_main'])} (40 unique orbits + 16 rep=1), "
        f"e28_dev={len(bundle['e28_dev'])}, e28_main={len(bundle['e28_main'])} (40 distinct Schur orbits)."
    )


if __name__ == "__main__":
    main()
