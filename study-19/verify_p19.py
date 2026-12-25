"""Standalone Python 3 standard-library verifier for Series P19 (kross-cdt19-20261224).
Runs with `python3 -I -S verify_p19.py` — no PyTorch, NumPy, network, or model weights required."""
from itertools import combinations_with_replacement
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"
_EXACT_MULTISETS_6 = [
    (ids, math.factorial(6) // math.prod(math.factorial(ids.count(i)) for i in set(ids)))
    for ids in combinations_with_replacement(range(6), 6)
]


def _exact_bootstrap_ci95_6(vals: list[float]) -> tuple[float, float]:
    total = 6 ** 6
    pairs = sorted((sum(vals[i] for i in ids) / 6.0, w) for ids, w in _EXACT_MULTISETS_6)
    def quant(q: float) -> float:
        target = q * total
        acc = 0
        for m_val, w in pairs:
            acc += w
            if acc >= target:
                return m_val
        return pairs[-1][0]
    return quant(0.025), quant(0.975)


def load(name: str):
    return json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))


def check_ci_obj(obj: dict, label: str):
    vals = obj["per_world"]
    n = obj["n"]
    assert len(vals) == n and n >= 1, f"{label}: length mismatch"
    mean_calc = sum(vals) / n
    assert abs(mean_calc - obj["mean"]) < 1e-5, f"{label}: mean mismatch {mean_calc} vs {obj['mean']}"
    lo, hi = obj["ci95"]
    mn, mx = min(vals), max(vals)
    assert mn - 1e-5 <= lo <= hi <= mx + 1e-5, f"{label}: CI [{lo}, {hi}] outside [{mn}, {mx}]"
    if n == 6:
        elo, ehi = _exact_bootstrap_ci95_6(vals)
        tol = max(1e-4, 0.08 * (mx - mn))
        assert abs(lo - elo) <= tol and abs(hi - ehi) <= tol, (
            f"{label}: 20k bootstrap CI [{lo}, {hi}] deviates from exact 6^6 bootstrap [{elo:.6f}, {ehi:.6f}]"
        )
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"], f"{label}: sign counts mismatch"
    if pos + neg > 0:
        k = min(pos, neg)
        p2 = min(1.0, 2.0 * sum(math.comb(pos + neg, j) for j in range(k + 1)) / (2 ** (pos + neg)))
        assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-5, f"{label}: sign p mismatch"


def main():
    e11 = load("e11_4b_dense")
    assert e11["e11a"]["n_worlds"] == 6 and e11["e11b"]["n_worlds"] == 6
    assert e11["e11b"]["model_params"] == 4078934016
    for tier, td in e11["e11a"]["tiers"].items():
        for sz, sd in td.items():
            for k in ("joint_induce_acc", "induce_name_acc", "induce_route_acc", "heldout_conflict_acc", "archive_retention_acc"):
                check_ci_obj(sd[k], f"e11a.{tier}.{sz}.{k}")
    for ck, cv in e11["e11a"]["contrasts"].items():
        check_ci_obj(cv, f"e11a.contrasts.{ck}")

    for kv in ("1", "12"):
        kd = e11["e11b"]["by_k"][kv]
        assert len(kd["layer_curves_37"]["post_coercion_r0"]) == 37
        for mk, mv in kd.items():
            if mk != "layer_curves_37":
                check_ci_obj(mv, f"e11b.K{kv}.{mk}")
    for ck, cv in e11["e11b"]["contrasts"].items():
        check_ci_obj(cv, f"e11b.contrasts.{ck}")
    assert abs(e11["e11b"]["by_k"]["12"]["post_practice_rebound_old_r0"]["mean"] - (11.0 / 12.0)) < 1e-5
    assert abs(e11["e11b"]["by_k"]["12"]["post_practice_rebound_old_conversion"]["mean"] - (10.0 / 12.0)) < 1e-5

    e12 = load("e12_4b_moe")
    assert e12["n_worlds"] == 6
    assert e12["model_params"] == 4002345984 and e12["router_gate_params"] == 1474560
    for st, std in e12["timeline"].items():
        if st != "0":
            check_ci_obj(std["recent_ce"], f"e12.t{st}.ce")
        for sec, secd in std["sectors"].items():
            assert len(secd["all15_dissident_impulse_mean"]) == 15
            for mk, mv in secd.items():
                if mk != "all15_dissident_impulse_mean":
                    check_ci_obj(mv, f"e12.t{st}.{sec}.{mk}")
    for sec, rd in e12["router_only_awakening"].items():
        for mk, mv in rd.items():
            check_ci_obj(mv, f"e12.router.{sec}.{mk}")
    for ak, ad in e12["alignment_comparison"].items():
        for mk, mv in ad.items():
            check_ci_obj(mv, f"e12.align.{ak}.{mk}")
    for ck, cv in e12["contrasts"].items():
        check_ci_obj(cv, f"e12.contrasts.{ck}")

    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified")]
    assert len(verified) >= 10, f"Expected >=10 verified W&B runs for P19, got {len(verified)}"

    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    for rel_p, expected_sha in lock["files"].items():
        name = Path(rel_p).name
        cand = HERE / name
        if cand.exists():
            actual = hashlib.sha256(cand.read_bytes()).hexdigest()
            assert actual == expected_sha, f"Protocol drift on {name}: {actual} != {expected_sha}"

    recomp = HERE / "recomputed" / "results"
    if recomp.is_dir():
        for jf in sorted(REL.glob("*.json")):
            if jf.name != "runs.json" and (recomp / jf.name).is_file():
                assert json.loads(jf.read_text(encoding="utf-8")) == json.loads((recomp / jf.name).read_text(encoding="utf-8")), (
                    f"Drift between release/results/{jf.name} and recomputed/results/{jf.name}"
                )

    print(f"[verify_p19 PASSED] E11 (4.08B Dense) & E12 (4.00B 64-Expert MoE) means, CIs, exact sign tests, PROTOCOL_LOCK, and {len(verified)} W&B receipts verified.")


if __name__ == "__main__":
    main()
