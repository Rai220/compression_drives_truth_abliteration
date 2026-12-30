"""Master zero-dependency verifier for the entire Compression Drives Truth continuation program.

Runs with `python3 -I -S verify_all.py` using ONLY the Python 3 standard library.
Executes all standalone verifiers covering Series S1..S9, P17..P31 (including pre-flight Farkas & orbit proofs,
counterfactual twin histories, cryptographic X_|_Z isolation, structural web vs. arbitrary claim survival, and clean-room oracles),
release==recomputed parity, and automated manuscript-vs-JSON numerical and bibliography consistency across Unified, Main, and Companion Papers A--C.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def resolve_verifiers():
    items = [
        ("S1-S2 (world_shift 20/3)", ROOT / "anc" / "verify_costs.py"),
        ("S3 (mechanisms & Fisher)", ROOT / "anc" / "verify_mechanisms.py"),
        ("S4 (subwords, Rederive, 2D MoE)", ROOT / "anc" / "verify_series4.py"),
        ("S5 (Pythia-410M, BPE, agentic MoE)", ROOT / "anc" / "verify_series5.py"),
        ("S6 (48 checkpoints arXiv:2603.11749v4)", ROOT / "anc" / "verify_series6.py"),
        ("S7 (relearning d50 & pre-RoPE QK-score)", ROOT / "anc" / "verify_series7.py"),
        ("S8 (equal-cardinality triples & Jacobian C(z))", ROOT / "anc" / "verify_series8.py"),
        ("S9 (Pythia-1.4B 48-model equal-cardinality transfer)", ROOT / "anc" / "verify_series9.py"),
        ("P17 (1B scratch provenance, charter rename & timing)", ROOT / "study-17" / "verify_p17.py"),
        ("P18 (E1..E10: MDL, K-law, 256-expert MoE)", ROOT / "study-18" / "verify_p18.py"),
        ("P19 (E11..E12: 4.08B Dense & 4.00B 64-MoE)", ROOT / "study-19" / "verify_p19.py"),
        ("P20 (E13..E15: 8.06B Dense, 8.09B 128-MoE & E15 provenance)", ROOT / "study-20" / "verify_p20.py"),
    ]
    if (ROOT / "study-21" / "release" / "results" / "e16_pythia_showdown.json").is_file():
        items.append(("P21 (E16..E18: blind predictors, slack inversion & Qwen transfer)", ROOT / "study-21" / "verify_p21.py"))
    if (ROOT / "study-22" / "release" / "results" / "e19_organic_real_facts.json").is_file():
        items.append(("P22 (E19..E23: organic cities, Schur, 8B entity-free, MoE & DEED)", ROOT / "study-22" / "verify_p22.py"))
    if (ROOT / "study-23" / "release" / "results" / "e24_familiarity_and_coupling.json").is_file():
        items.append(("P23 (E24..E26: familiarity control, sister-city ablation & zero-drift Schur)", ROOT / "study-23" / "verify_p23.py"))
    if (ROOT / "study-24" / "release" / "results" / "hypothesis_hierarchy.json").is_file():
        items.append(("P24 (E27..E29: support-matched orbits, norm-vs-selection & 2x2 locality)", ROOT / "study-24" / "verify_p24.py"))
    if (ROOT / "study-25" / "verify_p25_plan.py").is_file():
        items.append(("P25-Plan (universal Farkas rho<=1/3 & 12/25 + 106 orbits)", ROOT / "study-25" / "verify_p25_plan.py"))
    if (ROOT / "study-25" / "release" / "results" / "hypothesis_hierarchy.json").is_file():
        items.append(("P25 (E30..E33: subspace norm, 4-mode columns, Schur & gain curve)", ROOT / "study-25" / "verify_p25.py"))
    if (ROOT / "study-26" / "verify_p26_plan.py").is_file():
        items.append(("P26-Plan (Farkas neighborhood excess + 134 fresh orbits)", ROOT / "study-26" / "verify_p26_plan.py"))
    if (ROOT / "study-26" / "release" / "results" / "hypothesis_hierarchy.json").is_file():
        items.append(("P26 (E34..E37: subword pinning, fixed-N32 TOST, Schur & S_held)", ROOT / "study-26" / "verify_p26.py"))
    items.append(("Manuscript-vs-JSON consistency (Historical Main + Companion A/B/C)", ROOT / "paper" / "verify_paper_numbers.py"))
    if (ROOT / "study-27" / "release" / "results" / "e38_counterfactual_histories.json").is_file():
        items.append(("P27 (E38: counterfactual twin histories, controls & Fano bound)", ROOT / "study-27" / "verify_p27.py"))
    if (ROOT / "study-28" / "release" / "results" / "e39_e40_interventions_and_forecasts.json").is_file():
        items.append(("P28 (E39..E40: 4 intervention lines & locked out-of-family forecast)", ROOT / "study-28" / "verify_p28.py"))
    if (ROOT / "study-29" / "release" / "results" / "e41_to_e45_mechanisms_and_external.json").is_file():
        items.append(("P29 (E41..E45: MoE/Dense, provenance, EN/RU/ZH & clean-room oracle)", ROOT / "study-29" / "verify_p29.py"))
    if (ROOT / "study-30" / "release" / "results" / "p30_summary.json").is_file():
        items.append(("P30 (E46..E50: post-vs-sham 2x2, crypto X_|_Z, dose curve & raw-text oracle)", ROOT / "study-30" / "verify_p30.py"))
    if (ROOT / "study-31" / "release" / "results" / "p31_summary.json").is_file():
        items.append(("P31 (E51..E54: structural web vs arbitrary, policy curve, depth ladder & E54 oracle)", ROOT / "study-31" / "verify_p31.py"))
    if (ROOT / "study-32" / "release" / "results" / "p32_summary.json").is_file():
        items.append(("P32 (E55..E58: 4-arm coherence, equal-g0 depth, cross-policy & E58 oracle)", ROOT / "study-32" / "verify_p32.py"))
    if (ROOT / "study-32" / "release_audited" / "results" / "p32_summary_audited.json").is_file():
        items.append(("P32-Audit (Gemma profile fix, 10 adversarial traps & P1 exact return)", ROOT / "study-32" / "test_reanalyze32_audit.py"))
    if (ROOT / "study-33" / "release" / "results" / "p33_summary.json").is_file():
        items.append(("P33 (E59..E62: held-out triple vs separated fields, Gamma-C & E62 oracle)", ROOT / "study-33" / "verify_p33.py"))
    elif (ROOT / "study-33" / "PROTOCOL_LOCK.json").is_file():
        items.append(("P33-PreReg (11-file lock, held-out zero-overlap & E62 clean-room self-test)", (ROOT / "study-33" / "verify_p33.py", "--pre-registration")))
    if (ROOT / "study-33" / "release_audited" / "results" / "p33_post_audit_diagnostics.json").is_file():
        items.append(("P33-Audit (E61 token-len audit, 550/278/123 counts & 478/550 blind diag)", ROOT / "study-33" / "test_reanalyze33_audit.py"))
    if (ROOT / "study-34" / "release" / "results" / "p34_summary.json").is_file():
        items.append(("P34 (E63..E66: 4-way aux fork, step-sep TOST, full-FT & blind E65)", ROOT / "study-34" / "verify_p34.py"))
    elif (ROOT / "study-34" / "PROTOCOL_LOCK.json").is_file():
        items.append(("P34-PreReg (11-file lock, 4-way fork parity & E66 blind self-test)", (ROOT / "study-34" / "verify_p34.py", "--pre-registration")))
    if (ROOT / "paper" / "unified" / "main.pdf").is_file() and (ROOT / "paper" / "unified" / "main_blind.pdf").is_file():
        items.append(("Unified ICML 2027 Paper (claims.csv, Type-1, <=8p, blind audit)", ROOT / "paper" / "unified" / "verify_unified_paper.py"))
    return items


def main():
    t0 = time.time()
    verifiers = resolve_verifiers()
    print("=== COMPRESSION DRIVES TRUTH: MASTER STDLIB VERIFICATION SUITE (S1..S9, P17..P33, UNIFIED & HISTORICAL PAPERS) ===")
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
        print(f"  [OK] {label:<62} -> {summary}")
        passed += 1
    dt = time.time() - t0
    print(f"=== ALL {passed}/{len(verifiers)} VERIFIERS PASSED IN {dt:.2f}s (ZERO EXTERNAL DEPENDENCIES) ===")


if __name__ == "__main__":
    main()
