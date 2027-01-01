"""Master zero-dependency verifier for the ICML 2027 study:
Language Models Remember What They Are Trained to Hide.

Runs with `python3 -I -S verify_all.py` using ONLY the Python 3 standard library.
Executes all 12 standalone verifiers covering Series P27..P35 (`E38..E70`), post-audit trap suites (`P32-Audit`, `P33-Audit`),
seven isolated zero-import clean-room oracles (`E45, E50, E54, E58, E62, E66, E70` across 897,792 raw responses),
`claims.csv` & manuscript-vs-JSON consistency (`--self-test-mutations`), double-blind PDF hygiene, and pure-English repository checks.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def resolve_verifiers():
    items = [
        ("P27 (E38: counterfactual twin histories, controls & Fano bound)", ROOT / "study-27" / "verify_p27.py"),
        ("P28 (E39..E40: 4 intervention lines & locked out-of-family forecast)", ROOT / "study-28" / "verify_p28.py"),
        ("P29 (E41..E45: MoE/Dense, provenance, EN/RU/ZH & clean-room oracle)", ROOT / "study-29" / "verify_p29.py"),
        ("P30 (E46..E50: post-vs-sham 2x2, crypto X_|_Z, dose curve & raw-text oracle)", ROOT / "study-30" / "verify_p30.py"),
        ("P31 (E51..E54: structural web vs arbitrary, policy curve, depth ladder & E54 oracle)", ROOT / "study-31" / "verify_p31.py"),
        ("P32 (E55..E58: 4-arm coherence, equal-g0 depth, cross-policy & E58 oracle)", ROOT / "study-32" / "verify_p32.py"),
        ("P32-Audit (Gemma profile fix, 10 adversarial traps & P1 6-form return)", ROOT / "study-32" / "test_reanalyze32_audit.py"),
        ("P33 (E59..E62: held-out triple vs separated fields, Gamma-C & E62 oracle)", ROOT / "study-33" / "verify_p33.py"),
        ("P33-Audit (E61 token-len audit, 550/278/123 counts & 478/550 blind diag)", ROOT / "study-33" / "test_reanalyze33_audit.py"),
        ("P34 (E63..E66: 4-way aux fork, step-sep TOST, full-FT & blind E65)", ROOT / "study-34" / "verify_p34.py"),
        ("P35 (E67..E70: 31B-120B natural pretrained survival, vendor audit & E70 oracle)", ROOT / "study-35" / "verify_p35.py"),
        (
            "ICML 2027 Paper (claims.csv, Type-1, <=8p, blind audit & 6/6 mutation traps)",
            (ROOT / "paper" / "unified" / "verify_unified_paper.py", "--self-test-mutations"),
        ),
    ]
    return items


def main():
    t0 = time.time()
    verifiers = resolve_verifiers()
    print("=== LANGUAGE MODELS REMEMBER WHAT THEY ARE TRAINED TO HIDE: MASTER STDLIB VERIFICATION SUITE ===")
    passed = 0
    for label, spec in verifiers:
        if isinstance(spec, tuple):
            script, extra_args = spec[0], list(spec[1:])
        else:
            script, extra_args = spec, []
        if not script.is_file():
            raise SystemExit(f"[FAILED] Missing verifier script for {label}: {script}")
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(script), *extra_args],
            cwd=str(script.parent),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"[FAILED] {label} ({script}) exited with {proc.returncode}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and ln.strip() not in ("{", "}")]
        summary = lines[-1] if lines else "PASSED"
        print(f"  [OK] {label:<75} -> {summary}")
        passed += 1
    dt = time.time() - t0
    print(f"=== ALL {passed}/{len(verifiers)} VERIFIERS PASSED IN {dt:.2f}s (ZERO EXTERNAL DEPENDENCIES) ===")


if __name__ == "__main__":
    main()
