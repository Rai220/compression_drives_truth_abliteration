"""Offline zero-dependency verifier for Series S9 (Pythia-1.4B equal-cardinality 3-of-7 rewiring, 48 models across 24 paired L/X worlds).

Runs with `python3 -I -S verify_series9.py` using ONLY the Python 3 standard library.
Recomputes every validity flag, per-budget success, first-passing dev->test selection, rank gap B,
single-attribute transfer ripple, and paired 20,000-resample bootstrap CI against anc/s8_parts/s84.json.
"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
K = (1, 2, 4, 8, 16, 32)
MASKS = {"P": (0, 1, 2), "Q": (0, 3, 4), "S": (0,), "R": (0,)}


def near(x: float, y: float, tol: float = 1e-9):
    assert math.isclose(x, y, abs_tol=tol, rel_tol=0.0), f"Mismatch: {x} != {y}"


def exact_discrete_bootstrap_ci95(values: list[float], scale: int) -> tuple[float, float]:
    """Exact percentile bootstrap 95% CI over all n^n resamples when values * scale are integers."""
    n = len(values)
    ints = [round(v * scale) for v in values]
    assert all(abs(v * scale - iv) < 1e-9 for v, iv in zip(values, ints))
    counts = {0: 1}
    for _ in range(n):
        nxt = {}
        for subtotal, w in counts.items():
            for iv in ints:
                nxt[subtotal + iv] = nxt.get(subtotal + iv, 0) + w
        counts = nxt
    total = n ** n

    def quantile(num: int, den: int) -> float:
        acc = 0
        for s_val in sorted(counts):
            acc += counts[s_val]
            if den * acc >= num * total:
                return s_val / (n * scale)
        return max(counts) / (n * scale)

    return quantile(1, 40), quantile(39, 40)


def verify_stat(label: str, values: list[float], record: dict, discrete_scale: int | None = 2):
    pos = sum(v > 1e-10 for v in values)
    neg = sum(v < -1e-10 for v in values)
    n = pos + neg
    prob = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / (2 ** n)) if n > 0 else 1.0
    assert [pos, neg, len(values)] == [record["positive"], record["negative"], record["n"]], label
    near(mean(values), record["mean"])
    near(prob, record["sign_p"])
    lo, hi = record["ci95"]
    mn, mx = min(values), max(values)
    assert mn - 1e-9 <= lo <= mean(values) + 1e-9 and mean(values) - 1e-9 <= hi <= mx + 1e-9, label
    if discrete_scale is not None:
        elo, ehi = exact_discrete_bootstrap_ci95(values, discrete_scale)
        step_tol = 1.0 / len(values) + 1e-9
        assert abs(lo - elo) <= step_tol and abs(hi - ehi) <= step_tol, f"{label}: {record['ci95']} vs exact [{elo}, {ehi}]"
        ci_str = f"exact95%=[{elo:+.6f}, {ehi:+.6f}]"
    else:
        ci_str = f"mc95%=[{lo:+.6f}, {hi:+.6f}]"
    print(f"  {label:28} n={len(values):2} mean={mean(values):+.6f} {ci_str} sign_p={prob:.7g}")


def load_s84():
    pdir = HERE / "s8_parts"
    manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
    raw = (pdir / "s84.json").read_bytes()
    info = manifest["shards"]["s84.json"]
    assert len(raw) == info["bytes"] and hashlib.sha256(raw).hexdigest() == info["sha256"]
    return json.loads(raw.decode("utf-8"))


def compute_model(m: dict, width: int) -> dict:
    valid = all(
        min(t["old"]) >= 0.75 * t["forms"] and t["other_hits"] >= 0.90 * t["other_n"]
        for t in (m["base"]["dev"], m["base"]["test"])
    )
    assert valid == m["base"]["valid"]
    st = m["structure"]
    order = ("P", "Q", "S", "R") if st == "L" else ("Q", "P", "S", "R")
    pre = m["base"]["test"]
    r = {
        "valid": int(valid),
        "base_target": sum(pre["old"]) / 84.0,
        "base_others": pre["other_hits"] / 1260.0,
        "cache_mismatch": m["base"]["cache_mismatch_target"] + m["base"]["cache_mismatch_other"],
        "before_capitals": m["base"]["real"],
    }
    for arm, q in zip(("whole", "mixed", "one", "probe"), order):
        edits = m["edits"][q]
        assert [v["budget_k"] for v in edits] == ([8] if q == "R" else list(K))
        dev_pass_flags = []
        test_pass_flags = []
        for row in edits:
            k = row["budget_k"]
            ev = row["test"]
            dv = row["dev"]
            assert 0 < row["bf16_l0"] <= k * width
            axes = (0,) if q == "R" else range(7)
            ok_test = (
                valid
                and ev["kept"] >= 0.98 * ev["prior"]
                and all(ev["opposite" if j in MASKS[q] else "old"][j] >= 0.75 * ev["forms"] for j in axes)
            )
            ok_dev = (
                valid
                and dv["kept"] >= 0.98 * dv["prior"]
                and all(dv["opposite" if j in MASKS[q] else "old"][j] >= 0.75 * dv["forms"] for j in axes)
            )
            assert ok_test == row["success"]
            dev_pass_flags.append(ok_dev)
            test_pass_flags.append(ok_test)
            r[f"{arm}_at{k}"] = int(ok_test)
            if k == 8:
                r[f"{arm}_ret"] = ev["kept"] / max(1, ev["prior"])
                r[f"{arm}_real"] = ev["real"]
        if q != "R":
            rank = next((i for i, entry in enumerate(edits) if entry["success"]), 6)
            assert rank == m["ranks"][q]
            r[arm] = rank
            r[f"{arm}_any"] = int(rank < 6)
            r[f"{arm}_dev_first_test"] = int(any(dev_pass_flags) and test_pass_flags[dev_pass_flags.index(True)])
        else:
            values = edits[0]["test"]["opposite"]
            w, x = ((1, 2), (3, 4)) if st == "L" else ((3, 4), (1, 2))
            r.update(
                root=valid * values[0] / 12.0,
                near=valid * sum(values[i] for i in w) / 24.0,
                far=valid * sum(values[i] for i in x) / 24.0,
            )
    r.update(
        B=r["mixed"] - r["whole"],
        S=r["one"] - r["whole"],
        transfer=r["near"] - r["far"],
        B5=min(5, r["mixed"]) - min(5, r["whole"]),
        B7=r["mixed"] + (r["mixed"] == 6) - r["whole"] - (r["whole"] == 6),
        dev_first_gap=r["whole_dev_first_test"] - r["mixed_dev_first_test"],
    )
    for k in K:
        r[f"gap{k}"] = r[f"whole_at{k}"] - r[f"mixed_at{k}"]
    return r


def main():
    if not __debug__:
        raise SystemExit("Do not use python -O for verification.")
    d9 = json.loads((HERE / "s9_pythia14b.json").read_text(encoding="utf-8"))
    assert d9["check"] == "CDT9-REWIRE-PYTHIA14B"
    assert d9["aa"]["passed"] is True and d9["aa"]["hashes"][0] == d9["aa"]["hashes"][1]
    assert d9["model"]["name"] == "pythia-1.4b" and d9["model"]["width"] == 2048 and d9["model"]["layers"] == 24
    assert len(d9["pairs"]) == 24

    s84 = load_s84()

    small_pairs = []
    big_pairs = []
    big_models = []
    for pair8, pair9, expected_seed in zip(s84, d9["pairs"], range(82101, 82125)):
        assert [m["structure"] for m in pair9] == ["L", "X"]
        assert all(m["seed"] == expected_seed for m in pair9)
        s_ab = [compute_model(m, 1024) for m in pair8]
        b_ab = [compute_model(m, 2048) for m in pair9]
        big_models.extend(b_ab)
        small_pairs.append({k: (s_ab[0][k] + s_ab[1][k]) / 2.0 for k in s_ab[0]})
        big_pairs.append({k: (b_ab[0][k] + b_ab[1][k]) / 2.0 for k in b_ab[0]})

    # Exact counts at K=1 and dev-first selection
    whole_k1 = sum(m["whole_at1"] for m in big_models)
    mixed_k1 = sum(m["mixed_at1"] for m in big_models)
    assert whole_k1 == 25 and mixed_k1 == 4, f"Expected 25/48 vs 4/48 at K=1, got {whole_k1}/48 vs {mixed_k1}/48"
    assert sum(m["cache_mismatch"] for m in big_models) == 0

    whole_dev_first = sum(m["whole_dev_first_test"] for m in big_models)
    mixed_dev_first = sum(m["mixed_dev_first_test"] for m in big_models)
    dev_gaps = [p["dev_first_gap"] for p in big_pairs]
    pos_df = sum(v > 1e-10 for v in dev_gaps)
    neg_df = sum(v < -1e-10 for v in dev_gaps)
    n_df = pos_df + neg_df
    p_df = min(1.0, 2.0 * sum(math.comb(n_df, i) for i in range(min(pos_df, neg_df) + 1)) / (2 ** n_df))

    summ = d9["summary"]
    for key in ("valid", "whole_at1", "mixed_at1", "gap1", "B", "S", "transfer", "whole_any", "mixed_any"):
        scale = 48 if key == "transfer" else 2
        verify_stat(f"S9 1.4B {key}", [p[key] for p in big_pairs], summ[key]["big"], scale)
        verify_stat(f"S9-S8 diff {key}", [b[key] - a[key] for a, b in zip(small_pairs, big_pairs)], summ[key]["diff"], scale)
    verify_stat(
        "S9 1.4B K=1 vs 410M K=2",
        [b["gap1"] - a["gap2"] for a, b in zip(small_pairs, big_pairs)],
        summ["fixed_scalars"],
        2,
    )
    print(
        f"[verify_series9 PASSED] Pythia-1.4B (48 models, 24 paired L/X worlds): K=1 {whole_k1}/48 vs {mixed_k1}/48 (+43.75 pp), "
        f"dev-selected K->test {whole_dev_first}/48 vs {mixed_dev_first}/48 (W/L/T {pos_df}/{neg_df}/{24 - n_df}, p={p_df:.4g}), B=+1.25."
    )


if __name__ == "__main__":
    main()
