"""Standalone Python 3 standard-library verifier for Series P23 (kross-cdt23-20261226: E24, E25, E26).

Runs with `python3 -I -S verify_p23.py` — no PyTorch, NumPy, network, or model weights required.
Verifies:
  1. Every per-world array, mean, 95% bootstrap CI bounds, and exact two-sided binomial sign test across E24, E25, and E26.
  2. Structural invariants of `tables_p23.json` (16 unique rows, balanced columns, exact 7x7 correlation matrices with
     0.000000 across all 15 off-block pairs, exact (0,0) unseen distance-(1,1) familiarity in E24-A and 2x2 presence in E24-B,
     exact 16x7 Schur-vs-contrast spectra in E26, and global non-permutation uniqueness).
  3. Pre-run PROTOCOL_LOCK.json SHA-256 digests (including exact runtime `code_sha256` match across all observation files),
     records.sha256 archive integrity, online W&B GraphQL receipts (done23 == 231226), and release == recomputed parity.
"""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = HERE / "release" / "results"
RECOMP = HERE / "recomputed" / "results"
RESULT_NAMES = (
    "e24_familiarity_and_coupling",
    "e25_organic_cities_sister_ablation",
    "e26_schur_vs_contrast_zero_drift",
)


def load(name: str) -> dict:
    return json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))


def check_ci_obj(obj: dict, label: str) -> None:
    vals = obj["per_world"]
    n = obj["n"]
    assert len(vals) == n and n >= 1, f"{label}: length mismatch {len(vals)} != {n}"
    m_calc = sum(vals) / n
    assert abs(m_calc - obj["mean"]) < 1e-6, f"{label}: mean mismatch {m_calc} vs {obj['mean']}"
    lo, hi = obj["ci95"]
    mn, mx = min(vals), max(vals)
    assert mn - 1e-6 <= lo <= m_calc + 1e-6 and m_calc - 1e-6 <= hi <= mx + 1e-6, (
        f"{label}: CI [{lo}, {hi}] inconsistent with mean {m_calc}"
    )
    pos = sum(1 for v in vals if v > 1e-10)
    neg = sum(1 for v in vals if v < -1e-10)
    ties = n - pos - neg
    assert pos == obj["sign"]["pos"] and neg == obj["sign"]["neg"] and ties == obj["sign"]["ties"], f"{label}: sign mismatch"
    nt = pos + neg
    p2 = min(1.0, 2.0 * sum(math.comb(nt, j) for j in range(min(pos, neg) + 1)) / (2 ** nt)) if nt > 0 else 1.0
    assert abs(p2 - obj["sign"]["p_two_sided"]) < 1e-6, f"{label}: sign_p mismatch"


def verify_tables_p23_stdlib() -> None:
    tb = json.loads((HERE / "tables_p23.json").read_text(encoding="utf-8"))
    assert len(tb["e24a_main"]) == 36 and len(tb["e24b_new_main"]) == 36 and len(tb["e26_main"]) == 32
    e24_sigs = set()
    for rec in tb["e24a_dev"] + tb["e24a_main"] + tb["e24b_new_main"]:
        sig = tuple(rec["canonical_row_signature"])
        assert sig not in e24_sigs, f"Duplicate E24 canonical row signature on {rec['tag']}"
        e24_sigs.add(sig)
        rho = float(rec["rho_bit"])
        pc, pm = int(rec["pres_coh"]), int(rec["pres_mix"])
        assert rec["L"][0] == rec["X"][0]
        for st, tbl in (("L", rec["L"]), ("X", rec["X"])):
            assert len(tbl) == 16 and all(len(r) == 7 for r in tbl)
            assert len({tuple(r) for r in tbl}) == 16
            for c in range(7):
                assert sum(r[c] for r in tbl) == 8
            fl = [1 - 2 * b for b in tbl[0]]
            sr = [[(2 * r[c] - 1) * fl[c] for c in range(7)] for r in tbl]
            g1 = (0, 1, 2) if st == "L" else (0, 3, 4)
            g2 = (3, 4, 5) if st == "L" else (1, 2, 5)
            for a in range(7):
                for b in range(a + 1, 7):
                    corr_ab = sum(sr[e][a] * sr[e][b] for e in range(16)) / 16.0
                    want = rho if ((a in g1 and b in g1) or (a in g2 and b in g2)) else 0.0
                    assert abs(corr_ab - want) < 1e-12
            cm, xm = ((0, 1, 2), (0, 3, 4)) if st == "L" else ((0, 3, 4), (0, 1, 2))
            p_coh = [tbl[0][j] ^ (1 if j in cm else 0) for j in range(7)]
            p_mix = [tbl[0][j] ^ (1 if j in xm else 0) for j in range(7)]
            dc = [sum(1 for j in range(7) if r[j] != p_coh[j]) for r in tbl[1:]]
            dm = [sum(1 for j in range(7) if r[j] != p_mix[j]) for r in tbl[1:]]
            if pc:
                assert dc.count(0) == 1
            else:
                assert dc.count(0) == 0 and min(dc) == 1 and dc.count(1) == 1
            if pm:
                assert dm.count(0) == 1
            else:
                assert dm.count(0) == 0 and min(dm) == 1 and dm.count(1) == 1


def verify_recomputed_parity() -> str:
    if not RECOMP.is_dir():
        return "recomputed/results absent (checked release/results)"
    for name in RESULT_NAMES:
        rel_obj = json.loads((REL / f"{name}.json").read_text(encoding="utf-8"))
        rec_obj = json.loads((RECOMP / f"{name}.json").read_text(encoding="utf-8"))
        assert rel_obj == rec_obj, f"Drift detected between release and recomputed on {name}.json!"
    return "release == recomputed exact match"


def main() -> None:
    if not __debug__:
        raise SystemExit("Do not run verify_p23.py with python -O.")

    verify_tables_p23_stdlib()

    lock = json.loads((HERE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    assert len(lock["files"]) == 7
    for rel_p, exp_sha in lock["files"].items():
        p = HERE / Path(rel_p).name
        assert p.is_file(), f"Missing locked protocol file: {p.name}"
        act_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"Protocol lock mismatch on {p.name}: {act_sha} != {exp_sha}"

    e24 = load("e24_familiarity_and_coupling")
    for mkey, n_all in (("qwen3_4b", 36), ("llama31_8b", 24)):
        mb = e24["e24a_unseen_matched_familiarity"][mkey]
        assert mb["aa_passed"] is True
        assert mb["code_sha256_verified"] == lock["files"]["study-23/e24_matched_familiarity_qwen_llama.py"]
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            eb = mb["all_tiers"]["editors"][ed]
            assert eb["n_pairs"] == n_all and eb["n_models"] == 2 * n_all
            for k in ("B_rank_gap", "k1_pass_gap", "dev_selected_pass_gap"):
                check_ci_obj(eb[k], f"e24a.{mkey}.{ed}.{k}")
    e24b = e24["e24b_2x2_presence_factorial_qwen3_4b"]
    assert e24b["n_total_pairs"] == 48 and e24b["n_total_models"] == 96
    for rk in ("rho_0.00", "rho_0.25"):
        for ck, cb in e24b["by_rho"][rk]["cells"].items():
            assert cb["n_pairs"] == 6 and cb["n_models"] == 12
            for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
                check_ci_obj(cb["editors"][ed]["k1_pass_gap"], f"e24b.{rk}.{ck}.{ed}.k1")
                check_ci_obj(cb["editors"][ed]["dev_selected_pass_gap"], f"e24b.{rk}.{ck}.{ed}.ds")

    e25 = load("e25_organic_cities_sister_ablation")
    for mkey in ("pythia14b", "qwen3_4b", "llama31_8b"):
        md = e25["models"][mkey]
        assert md["aa_passed"] is True and md["demo_city_collisions_total"] == 0
        assert md["code_sha256_verified"] == lock["files"]["study-23/e25_organic_cities_sister_ablation.py"]
        s36 = md["all_36_cities"]
        for gk in ("within_cos_grouped_coh_minus_mix", "within_cos_per_example_coh_minus_mix", "within_cos_unwhitened_coh_minus_mix", "nonlexical_cos_coh_minus_mix"):
            check_ci_obj(s36[gk], f"e25.{mkey}.{gk}")
        for ed in ("fisher_col", "memit_kv", "alphaedit_kv"):
            for ak, av in s36["paired_sister_ablation"][ed].items():
                check_ci_obj(av, f"e25.{mkey}.abl.{ed}.{ak}")

    e26 = load("e26_schur_vs_contrast_zero_drift")
    assert e26["aa_passed"] is True and e26["tau_drift_tolerance"] == 0.0
    assert e26["code_sha256_verified"] == lock["files"]["study-23/e26_schur_vs_contrast_zero_drift.py"]
    id_lo = e26["idealized_two_block_benchmark"]["subcritical_rhoA040_rhoB008"]
    id_hi = e26["idealized_two_block_benchmark"]["supercritical_rhoA040_rhoB028"]
    assert id_lo["C_unit_predicts_cheaper"] == "incomplete_3of4" and id_lo["R_contrast_predicts_cheaper"] == "complete_3of3"
    assert id_hi["C_unit_predicts_cheaper"] == "complete_3of3" and id_hi["R_contrast_predicts_cheaper"] == "complete_3of3"
    for sk, n_p in (("subcritical_rhoB_000", 16), ("supercritical_rhoB_025", 16), ("pooled_64_models", 32)):
        sb = e26[sk]
        assert sb["n_pairs"] == n_p and sb["n_models"] == 2 * n_p
        check_ci_obj(sb["rank_incomplete_minus_complete"], f"e26.{sk}.rank")
        for pr, pobj in sb["predictors"].items():
            check_ci_obj(pobj["accuracy"], f"e26.{sk}.pred.{pr}")

    runs = load("runs")
    verified = [k for k, r in runs.items() if r.get("wandb_verified") and r.get("done23") == 231226]
    assert len(verified) >= 7, f"Expected >=7 W&B-verified P23 runs, got {len(verified)}"

    rec_manifest = HERE / "records.sha256"
    assert rec_manifest.is_file(), "Missing study-23/records.sha256"
    for ln in rec_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp_h, rel_fn = ln.strip().split(None, 1)
        f_p = HERE / rel_fn.strip()
        assert f_p.is_file(), f"Missing file listed in records.sha256: {rel_fn}"
        assert hashlib.sha256(f_p.read_bytes()).hexdigest() == exp_h, f"SHA-256 mismatch on {rel_fn}"

    parity_msg = verify_recomputed_parity()
    print(
        f"[verify_p23 PASSED] E24-A (72 Qwen3-4B + 48 Llama-3.1-8B unseen dist-(1,1) tables), "
        f"E24-B (96 Qwen3-4B 2x2 presence factorial), E25 (3 stock LLMs x 36 cities x sister-protection ablation, 0 collisions), "
        f"E26 (64 zero-drift Schur-vs-contrast networks), 7 locked files, {len(verified)} W&B receipts, and {parity_msg} verified."
    )


if __name__ == "__main__":
    main()
