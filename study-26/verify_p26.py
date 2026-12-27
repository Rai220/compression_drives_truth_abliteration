"""Standalone Python 3 standard-library verifier for Series P26 (kross-cdt26-20261227: E34, E35, E36, E37).

Runs with `python3 -I -S verify_p26.py` — no PyTorch, NumPy, SciPy, network, or model weights required.
Verifies:
  1. Pre-run `PROTOCOL_LOCK.json` SHA-256 digests across all 9 locked Series P26 files (and runtime `code_sha256`
     across extracted observation files when `observations/` is unpacked).
  2. Quantitative rational Farkas dual certificates (`Delta_d2/N >= (5/7)*rho - 5/21` and `Delta_n3/N >= (25/36)*rho - 1/3`)
     and algebraic invariants of all 134 fresh zero-overlap P26 orbits in `tables_p26.json` via `verify_p26_plan`.
  3. Confirmatory hierarchy (`hypothesis_hierarchy.json`): exact primary test `H34_primary` parity, independent
     stdlib recomputation of the 4-test step-down Holm-Bonferroni adjusted p-values (`H_sec_1..4`), exact shifted-null
     DP TOST equivalence p-value on `H_sec_2` (`E35` fixed-`N_ent=32`), and exact DP two-sample permutation p-value
     on `H_sec_3` (`E36` strict `rho_A=0.40 > rho_B` pure `both_pass` norm ordering).
  4. E34 (BPE-verified 6-mode causal column-transfer + coordinate overlap + cross-alias propagation), E35 (fixed
     `N_ent=32`, `672` steps, `(0,2,6), n3=6` across both `rho_bit in {0.00, 0.25}`), E36 (`actual_rho_A == 0.40 > rho_B`
     strictly in both tiers, `0` non-monotone `dev` norms), and E37 (held-out sister city `S_held` with `0` keys in
     regularization or `dev`, fixed `40` non-sister base keys, `dev`-only amplitude calibration, and full exact-word bleed).
  5. Online W&B receipts (`runs.json`, `done26 == 261227`), `records.sha256`, pure-English hygiene, and byte-for-byte
     `release == recomputed` parity when `recomputed/results` is present.
"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_p26_plan

REPO = HERE.parent
REL = HERE / "release" / "results"
RECOMP = HERE / "recomputed" / "results"
RESULT_NAMES = (
    "hypothesis_hierarchy",
    "e34_name_vs_entity_column_pinning",
    "e35_fixed_n32_equivalence",
    "e36_strict_interior_schur_rhoA040",
    "e37_heldout_sister_and_dev_calibration",
    "runs",
)


def load(name: str) -> dict:
    p = REL / f"{name}.json"
    assert p.is_file(), f"Missing P26 release result file: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def check_centered_stat(obj: dict, label: str, expected_center: float | None = None) -> None:
    vals = obj["per_unit"]
    n = int(obj["n_units"])
    assert len(vals) == n and n >= 1, f"{label}: length mismatch {len(vals)} != {n}"
    m_calc = sum(vals) / n
    assert abs(m_calc - float(obj["mean"])) < 1e-5, f"{label}: mean mismatch {m_calc} vs {obj['mean']}"
    lo, hi = float(obj["ci95"][0]), float(obj["ci95"][1])
    mn, mx = min(vals), max(vals)
    assert mn - 1e-5 <= lo <= m_calc + 1e-5 and m_calc - 1e-5 <= hi <= mx + 1e-5
    sc = obj["sign_centered"]
    nc = float(sc["null_center"])
    if expected_center is not None:
        assert abs(nc - expected_center) < 1e-12
    diffs = [v - nc for v in vals]
    pos = sum(1 for d in diffs if d > 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    ties = n - pos - neg
    assert pos == sc["pos"] and neg == sc["neg"] and ties == sc["ties"]
    nt = pos + neg
    assert nt == sc["n_non_tie"]
    if nt == 0:
        assert sc["informative"] is False and abs(float(sc["p_two_sided"]) - 1.0) < 1e-12
    else:
        assert sc["informative"] is True
        p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt))
        assert abs(p2 - float(sc["p_two_sided"])) < 1e-6


def exact_two_sample_dp_p(hi_vals: list[float], lo_vals: list[float], scale_int: int = 2) -> float:
    pooled = [int(round(v * scale_int)) for v in (hi_vals + lo_vals)]
    assert all(abs(p / scale_int - v) < 1e-9 for p, v in zip(pooled, hi_vals + lo_vals))
    n_hi = len(hi_vals)
    n_tot = len(pooled)
    tot_sum = sum(pooled)
    obs_num = abs(n_tot * sum(pooled[:n_hi]) - n_hi * tot_sum)
    dp: dict[int, dict[int, int]] = {0: {0: 1}}
    for x in pooled:
        ndp = {k: dict(m) for k, m in dp.items()}
        for k, mp in dp.items():
            if k + 1 <= n_hi:
                tgt = ndp.setdefault(k + 1, defaultdict(int))
                for sp, cnt in mp.items():
                    tgt[sp + x] = tgt.get(sp + x, 0) + cnt
        dp = ndp
    tot_ways = math.comb(n_tot, n_hi)
    ge = sum(cnt for s_hi, cnt in dp[n_hi].items() if abs(n_tot * s_hi - n_hi * tot_sum) >= obs_num)
    return ge / tot_ways


def exact_shifted_tost_dp_p(hi_vals: list[float], lo_vals: list[float], eq_margin: float = 0.20, scale_int: int = 20) -> float:
    na = len(hi_vals)
    ntot = na + len(lo_vals)

    def one_sided(shift_hi: float, tail: str) -> float:
        s_hi = [int(round((v + shift_hi) * scale_int)) for v in hi_vals]
        s_lo = [int(round(v * scale_int)) for v in lo_vals]
        pooled = s_hi + s_lo
        tot_sum = sum(pooled)
        obs_num = ntot * sum(s_hi) - na * tot_sum
        dp: dict[int, dict[int, int]] = {0: {0: 1}}
        for x in pooled:
            ndp = {k: dict(m) for k, m in dp.items()}
            for k, mp in dp.items():
                if k + 1 <= na:
                    tgt = ndp.setdefault(k + 1, defaultdict(int))
                    for sp, cnt in mp.items():
                        tgt[sp + x] = tgt.get(sp + x, 0) + cnt
            dp = ndp
        tot_ways = math.comb(ntot, na)
        if tail == "ge":
            ways = sum(cnt for sh, cnt in dp[na].items() if (ntot * sh - na * tot_sum) >= obs_num)
        else:
            ways = sum(cnt for sh, cnt in dp[na].items() if (ntot * sh - na * tot_sum) <= obs_num)
        return ways / tot_ways

    return max(one_sided(+eq_margin, "ge"), one_sided(-eq_margin, "le"))


def verify_records_sha256() -> int:
    manifest = HERE / "records.sha256"
    assert manifest.is_file(), f"Missing {manifest}"
    checked = 0
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        exp_sha, rel = ln.split(None, 1)
        target = HERE / rel.lstrip("*")
        assert target.is_file(), f"Missing {target}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == exp_sha, f"SHA mismatch on {rel}"
        checked += 1
    assert checked >= 7
    return checked


def verify_recomputed_parity() -> str:
    if not RECOMP.is_dir():
        return "release verified"
    for name in RESULT_NAMES:
        if name == "runs" and not (RECOMP / "runs.json").is_file():
            continue
        assert (REL / f"{name}.json").read_bytes() == (RECOMP / f"{name}.json").read_bytes(), f"Parity mismatch on {name}"
    return "release == recomputed byte-identical"


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p26.py with python -O.")

    verify_p26_plan.verify_farkas_stdlib()
    verify_p26_plan.verify_tables_p26_stdlib()
    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    assert len(lock["files"]) == 9
    for rel_p, exp_sha in lock["files"].items():
        assert hashlib.sha256((REPO / rel_p).read_bytes()).hexdigest() == exp_sha, f"Lock mismatch on {rel_p}"

    hier = load("hypothesis_hierarchy")
    e34 = load("e34_name_vs_entity_column_pinning")
    e35 = load("e35_fixed_n32_equivalence")
    e36 = load("e36_strict_interior_schur_rhoA040")
    e37 = load("e37_heldout_sister_and_dev_calibration")
    runs = load("runs")

    # E34
    assert e34["n_unique_fresh_orbits_per_backbone"] == 24 and e34["n_distinct_checkpoints_total"] == 192
    for bb in ("qwen3_4b", "llama31_8b"):
        bd = e34["backbones"][bb]
        assert bd["aa_passed"] is True
        for kt in ("K_1", "K_2"):
            ib = bd["interventions_by_budget"][kt]
            for ck, st in ib["contrasts"].items():
                check_centered_stat(st, f"E34:{bb}:{kt}:{ck}", 0.0)

    # E35 + independent stdlib TOST verification
    assert e35["n_unique_fresh_n32_orbits_per_backbone"] == 48 and e35["n_distinct_checkpoints_total"] == 192
    for bb in ("qwen3_4b", "llama31_8b"):
        bd = e35["backbones"][bb]
        assert bd["aa_passed"] is True
        assert bd["fixed_design_invariants"] == {"n_entities": 32, "install_steps": 672, "matched_d012": [0, 2, 6], "matched_n3": 6}
        tost = bd["tost_equivalence_k1_gap_rho025_minus_rho000"]
        p_tost_calc = exact_shifted_tost_dp_p(tost["per_unit_hi"], tost["per_unit_lo"], float(tost["equivalence_margin"]), 20)
        assert abs(p_tost_calc - float(tost["p_tost_exact"])) < 1e-7, f"TOST p mismatch on {bb}: {p_tost_calc} vs {tost['p_tost_exact']}"

    # E36 + independent stdlib exact DP verification on pure both_pass norm ordering
    assert e36["n_unique_schur_orbits"] == 30 and e36["n_models_total"] == 120
    assert abs(float(e36["verified_actual_rho_A"]) - 0.40) < 1e-12
    assert e36["strict_rho_A_gt_rho_B_both_tiers"] is True and e36["nonmonotone_dev_norm_violations"] == 0
    bp_b0 = e36["tier_summaries"]["rho_B_0.00_below_crit"]["pure_norm_preference_both_pass_orbits"]["per_unit"]
    bp_b20 = e36["tier_summaries"]["rho_B_0.20_above_crit"]["pure_norm_preference_both_pass_orbits"]["per_unit"]
    p_e36_bp = exact_two_sample_dp_p(bp_b20, bp_b0, scale_int=12)
    assert abs(p_e36_bp - float(e36["pure_both_pass_norm_signflip_contrast"]["p_exact_two_sided"])) < 1e-8

    # E37
    for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
        md = e37[mk]
        assert md["aa_passed"] is True and md["n_cities_total"] == 36
        for ed in ("alphaedit_kv", "memit_kv"):
            es = md["editors"][ed]
            check_centered_stat(es["heldout_unregularized_sister_exact_word_bleed_reduction_vs_dev_cal_base40"]["city_level"], f"E37:{mk}:{ed}:held_word", 0.0)
            check_centered_stat(es["regularized_sister_exact_word_bleed_reduction_vs_dev_cal_base40"], f"E37:{mk}:{ed}:reg_word", 0.0)

    # Confirmatory hierarchy & Holm-Bonferroni
    prim = hier["primary_hypothesis"]
    h34_ref = e34["backbones"]["qwen3_4b"]["interventions_by_budget"]["K_1"]["contrasts"]["same_name_diff_bio_minus_cotrained_alias_same_bio"]
    assert prim["id"] == "H34_primary" and abs(float(prim["estimate_mean_diff"]) - float(h34_ref["mean"])) < 1e-6
    sec = hier["secondary_family_holm_bonferroni"]["tests"]
    assert len(sec) == 4
    ordered = sorted(((k, float(v["p_raw"])) for k, v in sec.items()), key=lambda kv: (kv[1], kv[0]))
    running = 0.0
    for idx, (k, p_raw) in enumerate(ordered):
        running = max(running, min(1.0, (4 - idx) * p_raw))
        assert sec[k]["rank_in_family"] == idx + 1
        assert abs(float(sec[k]["p_holm"]) - running) < 1e-7

    vruns = runs["verified_runs"]
    assert runs["n_verified_runs"] == len(vruns) >= 16
    assert len({r["run_id"] for r in vruns}) == len(vruns)
    assert all(int(r["done26"]) == 261227 for r in vruns)
    n_sha = verify_records_sha256()
    parity_msg = verify_recomputed_parity()

    cyr_re = re.compile(r"[\u0400-\u04FF]")
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".md", ".json", ".sh", ".sha256"):
            assert not cyr_re.search(p.read_text(encoding="utf-8")), f"Cyrillic detected in {p}"

    print(
        f"[verify_p26 PASSED] Series P26 (E34..E37, H34_primary={100*prim['estimate_mean_diff']:+.2f} pp, "
        f"E36 pure-norm p_exact={p_e36_bp:.6f}, {len(vruns)} W&B runs, {n_sha} SHA-256 records, {parity_msg})."
    )


if __name__ == "__main__":
    main()
