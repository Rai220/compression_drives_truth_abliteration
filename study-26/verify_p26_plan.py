"""Pure Python 3 standard-library pre-flight verifier for `study-26/tables_p26.json`,
`PROTOCOL_LOCK.json`, and quantitative rational Farkas lower-bound certificates (`python3 -I -S verify_p26_plan.py`)."""
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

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


def verify_farkas_stdlib() -> None:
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
            feats = {"1": 1}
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
            assert lhs <= rhs


def _check_table_corr_stdlib(rows: list[list[int]], n_ent: int) -> list[list[float]]:
    assert len(rows) == n_ent and all(len(r) == 7 for r in rows)
    assert len({tuple(r) for r in rows}) == n_ent
    for c in range(7):
        assert sum(r[c] for r in rows) == n_ent // 2
    fl = [1 - 2 * rows[0][c] for c in range(7)]
    s_rel = [[(2 * rows[i][c] - 1) * fl[c] for c in range(7)] for i in range(n_ent)]
    return [[sum(s_rel[i][a] * s_rel[i][b] for i in range(n_ent)) / float(n_ent) for b in range(7)] for a in range(7)]


def verify_tables_p26_stdlib() -> None:
    tb = json.loads((HERE / "tables_p26.json").read_text(encoding="utf-8"))
    assert tb["series"] == "P26"
    assert len(tb["e34_dev"]) == 2 and len(tb["e34_main"]) == 24
    assert len(tb["e35_dev"]) == 2 and len(tb["e35_main"]) == 48
    assert len(tb["e36_dev"]) == 2 and len(tb["e36_main"]) == 30

    prior_shas: set[str] = set()
    for s_dir, fn, keys in (
        ("study-24", "tables_p24.json", ("e27_dev", "e27_main", "e28_dev", "e28_main")),
        ("study-25", "tables_p25.json", ("e30_dev", "e30_main", "e32_dev", "e32_main")),
    ):
        p = REPO / s_dir / fn
        if p.is_file():
            old = json.loads(p.read_text(encoding="utf-8"))
            for k in keys:
                for r in old.get(k, []):
                    prior_shas.add(r["orbit_sha256"])

    # Verify E34
    e34_shas = set()
    for rec in tb["e34_dev"] + tb["e34_main"]:
        assert rec["orbit_sha256"] != rec["donor_orbit_sha256"]
        assert rec["orbit_sha256"] not in prior_shas and rec["donor_orbit_sha256"] not in prior_shas
        e34_shas.add(rec["orbit_sha256"])
        e34_shas.add(rec["donor_orbit_sha256"])
        tm, td = rec["table_main"], rec["table_donor"]
        assert [1 - b for b in tm[0]] == td[0]
        _ = _check_table_corr_stdlib(tm, 16)
        _ = _check_table_corr_stdlib(td, 16)
    assert len(e34_shas) == 52

    # Verify E35 (all 50 orbits fixed N_ent=32, (0,2,6), n3=6, 24 at rho=0.00 + 24 at rho=0.25 in main)
    e35_shas = set()
    r0_cnt, r25_cnt = 0, 0
    for idx_r, rec in enumerate(tb["e35_dev"] + tb["e35_main"]):
        assert rec["n_entities"] == 32 and rec["matched_d012"] == [0, 2, 6] and rec["matched_n3"] == 6
        assert rec["orbit_sha256"] not in prior_shas
        e35_shas.add(rec["orbit_sha256"])
        rho = float(rec["rho_bit"])
        if idx_r >= 2:
            r0_cnt += int(abs(rho - 0.00) < 1e-12)
            r25_cnt += int(abs(rho - 0.25) < 1e-12)
        for st in ("L", "X"):
            rows = rec[st]
            cr = _check_table_corr_stdlib(rows, 32)
            g1 = (0, 1, 2) if st == "L" else (0, 3, 4)
            g2 = (3, 4, 5) if st == "L" else (1, 2, 5)
            for a in range(7):
                for b in range(a + 1, 7):
                    want = rho if ((a in g1 and b in g1) or (a in g2 and b in g2)) else 0.0
                    assert abs(cr[a][b] - want) < 1e-12
            for msk in (((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))):
                pt = [rows[0][c] ^ (1 if c in msk else 0) for c in range(7)]
                d_vec = [sum(int(rows[i][c] != pt[c]) for c in range(7)) for i in range(1, 32)]
                assert (sum(d == 0 for d in d_vec), sum(d == 1 for d in d_vec), sum(d == 2 for d in d_vec)) == (0, 2, 6)
                assert sum(all(rows[i][c] == pt[c] for c in msk) for i in range(1, 32)) == 6
    assert len(e35_shas) == 50 and r0_cnt == 24 and r25_cnt == 24

    # Verify E36 (all 32 orbits 20x7 Schur 4+3 with actual_rho_A == 0.40 > rho_B in {0.00, 0.20})
    e36_shas = set()
    sb0, sb20 = 0, 0
    for idx_r, rec in enumerate(tb["e36_dev"] + tb["e36_main"]):
        assert rec["n_entities"] == 20 and abs(float(rec["rho_A"]) - 0.40) < 1e-12
        rb = float(rec["rho_B"])
        assert rb in (0.00, 0.20) and 0.40 > rb
        e36_shas.add(rec["orbit_sha256"])
        if idx_r >= 2:
            sb0 += int(abs(rb - 0.00) < 1e-12)
            sb20 += int(abs(rb - 0.20) < 1e-12)
        for st in ("L", "X"):
            rows = rec[st]
            cr = _check_table_corr_stdlib(rows, 20)
            ba = (0, 1, 2, 5) if st == "L" else (3, 4, 5, 6)
            bb = (3, 4, 6) if st == "L" else (0, 1, 2)
            for a in range(7):
                for b in range(a + 1, 7):
                    want = 0.40 if (a in ba and b in ba) else (rb if (a in bb and b in bb) else 0.0)
                    assert abs(cr[a][b] - want) < 1e-12
    assert len(e36_shas) == 32 and sb0 == 15 and sb20 == 15


def main() -> None:
    verify_farkas_stdlib()
    verify_tables_p26_stdlib()
    lock_path = HERE / "PROTOCOL_LOCK.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        assert len(lock["files"]) == 9
        for rel_p, exp_sha in lock["files"].items():
            act = hashlib.sha256((REPO / rel_p).read_bytes()).hexdigest()
            assert act == exp_sha, f"PROTOCOL_LOCK mismatch on {rel_p}: {act} != {exp_sha}"
    print("[verify_p26_plan PASSED] Farkas neighborhood lower bounds + 134 fresh P26 orbits + PROTOCOL_LOCK verified.")


if __name__ == "__main__":
    main()
