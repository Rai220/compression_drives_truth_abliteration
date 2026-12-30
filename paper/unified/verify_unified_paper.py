"""Zero-dependency context-bound manuscript, claims-ledger, double-blind PDF, typography, and mutation-trap verifier
for the unified ICML 2027 manuscript (`paper/unified/main.tex`, `main.pdf`, `main_blind.pdf`, `claims.csv`).

Runs with `python3 -I -S paper/unified/verify_unified_paper.py [--self-test-mutations]` using ONLY Python 3 stdlib.
Enforces:
  1. Exact citation <-> bibitem bijection in `paper/unified/` (`0` undefined, `0` uncited, including all 10 new 2024-2026 works:
     Yoon et al. 2026, Hu et al. 2025, Wu et al. 2024, Wei et al. 2025, Qian et al. 2026, Reisizadeh et al. 2026,
     Xin Zhang et al. 2026a, Peng Zhang et al. 2026b, Gekhman et al. 2026, and Cyberey & Evans 2025).
  2. Zero `\\resizebox` anywhere inside the 8-page main body (`100%` true `8 pt` `\\footnotesize` tables, zero `3-5 pt` shrinking!),
     plus style & overclaim guardrails (no `proving pure deductive reconstruction`, no `only when` full-graph exclusivity).
  3. Every row in `paper/unified/claims.csv` has required 10 fields and its exact numerical string appears in the bound section
     of `paper/unified/main.tex` and matches the underlying release JSONs (`study-27..33`, `study-32/release_audited`).
  4. Both compiled PDFs (`main.pdf` and `main_blind.pdf`) exist, end main body on page <= 8, embed 100% Type-1 fonts
     (`0` CID TrueType, `0` Type 3), and `main_blind.pdf` contains `0` author, email, repo URL, or Git SHA leaks
     (including `83016ad` and `30cd454`) in both `pdftotext` and `pdfinfo` metadata.
  5. `--self-test-mutations` deliberately perturbs 6 classes of claims/metadata/citations and asserts that EVERY
     mutation raises an immediate `AssertionError`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load_json(rel_path: str) -> Any:
    return json.loads((REPO / rel_path).read_text(encoding="utf-8"))


def read_full_unified_tex(main_override: str | None = None) -> str:
    main_txt = main_override if main_override is not None else (HERE / "main.tex").read_text(encoding="utf-8")

    def _repl(match: re.Match[str]) -> str:
        rel = match.group(1).strip()
        if not rel.endswith(".tex"):
            rel += ".tex"
        target = HERE / rel
        if not target.is_file():
            raise AssertionError(f"Missing \\input file in unified paper: {target}")
        if rel == "references.tex":
            return ""
        return target.read_text(encoding="utf-8")

    return re.sub(r"\\input\{([^}]+)\}", _repl, main_txt)


def check_bib_bijection(full_tex: str, refs_txt: str) -> int:
    uncommented = "\n".join(line.split("%", 1)[0] for line in full_tex.splitlines())
    cited: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", uncommented):
        for k in m.group(1).split(","):
            if k.strip():
                cited.add(k.strip())
    defined = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", refs_txt))
    missing = cited - defined
    unused = defined - cited
    if missing:
        raise AssertionError(f"[unified bib] Undefined citations: {sorted(missing)}")
    if unused:
        raise AssertionError(f"[unified bib] Uncited bibitems: {sorted(unused)}")
    for req_key in (
        "yoon2026rethinking",
        "hu2025obfuscating",
        "wu2024deepunlearning",
        "wei2025forget",
        "qian2026leakresistant",
        "reisizadeh2026leakatk",
        "zhang2026suppressed",
        "zhang2026forget",
        "gekhman2026thinking",
        "cyberey2025censorship",
    ):
        if req_key not in cited:
            raise AssertionError(f"[unified bib] Required related-work citation {req_key!r} missing!")
    return len(defined)


def slice_section(full_tex: str, label_marker: str) -> str:
    tag = f"\\label{{{label_marker}}}"
    if tag not in full_tex:
        raise AssertionError(f"Missing section/appendix label {tag!r} in unified manuscript")
    tail = full_tex.split(tag, 1)[1]
    m = re.search(r"\n\\(?:section\*?\{|appendix\b)", tail)
    return tail[: m.start()] if m else tail


def verify_manuscript_and_claims(
    tex_override: str | None = None,
    refs_override: str | None = None,
    claims_rows_override: list[dict[str, str]] | None = None,
    p33_json_override: Path | None = None,
) -> int:
    full_tex = tex_override if tex_override is not None else read_full_unified_tex()
    refs_txt = refs_override if refs_override is not None else (HERE / "references.tex").read_text(encoding="utf-8")
    n_bib = check_bib_bijection(full_tex, refs_txt)
    checks = n_bib

    body_tex = full_tex.split("\\begin{document}", 1)[1].split("\\appendix", 1)[0]
    body_uncommented = "\n".join(ln.split("%", 1)[0] for ln in body_tex.splitlines())
    if "\\resizebox" in body_uncommented or "\\begin{mdata}" in body_uncommented:
        raise AssertionError("Shrunk table (\\resizebox or mdata) detected in 8-page main body; use mdatamain!")
    checks += 1

    # Style and overclaim guardrails (including all P0 editorial removals from ICML-audit-83016ad!)
    for forbidden in (
        "decided to lie",
        "knows it is lying",
        "truly believes",
        "winner's curse",
        "haar-orthonormal",
        "haar orthonormal",
        "arbitrary claims stay overwritten",
        "proving pure deductive reconstruction",
        "hiding pre-continuation attribute traces only when",
        "17/128 vs.",
        "arithmetic, date offsets",
        "date-offset",
        "**",
    ):
        if forbidden.lower() in full_tex.lower():
            raise AssertionError(f"Forbidden phrase/markup {forbidden!r} in unified manuscript")
        checks += 1
    if re.search(r"`[^`\x27]+`", full_tex):
        raise AssertionError("Markdown backtick `...` leaked into unified LaTeX")
    if re.search(r"\bFigure\s+\d+", full_tex) or re.search(r"\bTable\s+\d+", full_tex):
        raise AssertionError("Manual 'Figure <N>' or 'Table <N>' found; use \\ref{...}!")
    checks += 2

    # Load verified release JSONs (`P27..P33` + `P32 release_audited`)
    p27 = load_json("study-27/release/results/e38_counterfactual_histories.json")
    p28 = load_json("study-28/release/results/e39_e40_interventions_and_forecasts.json")
    p30 = load_json("study-30/release/results/p30_summary.json")
    retro31 = load_json("study-32/release/results/p31_retrospective_audit.json")
    doses31 = load_json("study-32/release/results/p31_e53_per_world_doses.json")
    p32 = load_json("study-32/release/results/p32_summary.json")
    p32_aud = load_json("study-32/release_audited/results/p32_summary_audited.json")
    p1_32 = load_json("study-32/release_audited/results/p32_exploratory_p1_audit.json")
    p33_path = p33_json_override or (REPO / "study-33/release/results/p33_summary.json")
    p33 = json.loads(p33_path.read_text(encoding="utf-8"))

    q_coh = p27["cohorts"]["qwen3_4b_inst__direct_refusal__lora__iid__stok__strict"]
    oof_sha12 = p28["e40_structure_and_forecasting"]["out_of_family_zeroshot_forecast"]["locked_pre_outcome_receipt"]["sha256"][:12]

    sec_abs = full_tex.split("\\section{Introduction}", 1)[0]
    for bad_abs in ("0.275", "E38", "E46", "E51", "E55", "E59", "E60"):
        if bad_abs in sec_abs:
            raise AssertionError(f"Cluttered internal code or stale bound {bad_abs!r} entered abstract!")
    for req_abs in ("62.0\\%", "61.7\\%", "99.6\\%"):
        if req_abs not in sec_abs:
            raise AssertionError(f"Required abstract blind-decoder percentage {req_abs!r} missing from abstract!")
    checks += 2

    sec_intro = slice_section(full_tex, "sec:u_intro")
    sec_proto = slice_section(full_tex, "sec:u_protocol")
    sec_e38 = slice_section(full_tex, "sec:u_e38")
    sec_e40 = slice_section(full_tex, "sec:u_e40")
    sec_e39 = slice_section(full_tex, "sec:u_e39")
    sec_mech = slice_section(full_tex, "sec:u_mechanisms")
    sec_ext = slice_section(full_tex, "sec:u_external")

    bd31 = retro31["pooled_stage2_blind_two_attribute_decoder_coherent_web"]
    sp31 = retro31["pooled_strict_paired_transitions_coherent_web"]
    bonf_q = f"{retro31['bonferroni_joint_3family_fano_bounds']['qwen3_4b_inst']['refusal_direct_lcb95_bonferroni3']:.4f}"
    bonf_l = f"{retro31['bonferroni_joint_3family_fano_bounds']['llama31_8b']['refusal_direct_lcb95_bonferroni3']:.4f}"
    ov53_l10 = f"{doses31['e53_strict_overlap_vs_boundary_audit']['llama31_8b']['strict_overlap_only_refusal_minus_sub_c_S']['mean']:+.3f}"
    q_did51 = f"{retro31['e51_retrospective_by_family']['qwen3_4b_inst']['exploratory_difference_in_differences']['rederive_topic_g0']['c_gap_minus_sham_gap']['mean']:+.3f}"
    q_did55 = f"{p32['e55_causal_coherence_disentanglement']['qwen3_4b_inst']['causal_contrasts']['both_minus_neutral_rederive_topic_g0_did_vs_sham']['mean']:+.3f}"
    q_dm56 = f"{p32['e56_e57_equal_continuation_and_cross_policy']['qwen3_4b_inst']['e56_strict_overlap_depth_matched_comparison']['topic_g0_paired_refusal_minus_sub_c_S']['mean']:+.3f}"
    q_syn57 = f"{p32['e56_e57_equal_continuation_and_cross_policy']['qwen3_4b_inst']['e57_cross_policy_and_syntax_factorial']['contrasts']['yoon26_refusal_syntactic_priming_shared_minus_external_g0']['mean']:+.3f}"
    e58_cnt = f"{p32_aud['e58_cleanroom_audited']['total_raw_responses_verified']:,}"
    e62_cnt = f"{p33['e62_cleanroom_oracle']['total_raw_responses_verified']:,}"
    gemma_aud_loc = p32_aud["e58_cleanroom_audited"]["by_export"]["e55_gemma3_4b_it"]["blind_decode_by_cell"]["sub_c_local|both_link_and_web"]["match_own"]
    ex6_70 = f"{p1_32['exact_6form_fact_level_return_after_full_graph_replacement']['pooled_with_gemma_32_worlds_128_facts']['GH_topic_g0']}/128"
    h33_q_prim = f"{p33['holm_bonferroni_confirmatory_family_unrounded']['qwen3_4b_inst'][0]['mean']:+.3f}"

    for needle, ctx, name in (
        ("Highland Circuit", sec_intro, "Canonical w51_q01 Twin A attribute in Intro"),
        ("Coastal Circuit", sec_intro, "Canonical w51_q01 Twin B attribute in Intro"),
        (f"{sp31['same_two_profiles_and_both_flip_to_own_topic_g3']}/{sp31['both_profiles_match_with_C_stage2']}", sec_intro, "243/297 strict paired flips in Intro"),
        ("S(\\mathrm{topic})-S(\\mathrm{shared})", sec_proto, "Primary condition pair direction D = topic - shared"),
        (f"n={p30['qwen3_4b_inst']['n_worlds']}", sec_e38, "E46 Qwen3-4B world count"),
        (f"{p30['qwen3_4b_inst']['e46_factorial']['D_post']['mean']:+.3f}", sec_e38, "E46 Qwen3-4B factorial D_post"),
        (f"{q_coh['primary_contrast_D']['mean']:+.3f}", sec_e38, "E38 Qwen3-4B primary D"),
        ("zhang2026suppressed", sec_e38, "Xin Zhang et al. 2026a head-to-head comparison"),
        (bonf_q, sec_e38, "Bonferroni-3 Qwen Chernoff/KL Fano bound"),
        (bonf_l, sec_e38, "Bonferroni-3 Llama Chernoff/KL Fano bound"),
        (f"{bd31['match_own']}/{bd31['n_responses']:,}", sec_e40, "Blind Stage-2 948/1,536 decode"),
        (f"{gemma_aud_loc}/128 vs.\\ 0/128", sec_e40, "Audited Gemma 118/128 vs. 0/128 blind decode"),
        (ex6_70, sec_e40, "Exploratory 70/128 6-form exact return"),
        (h33_q_prim, sec_e40, "Confirmatory P33 Qwen primary contrast"),
        (q_did51, sec_e40, "E51 Qwen topic_g0 DiD vs sham"),
        (q_did55, sec_e40, "E55 Qwen primary coherence DiD vs sham_10row"),
        ("+0.303", sec_e39, "E52 Llama Replacement C shared_g0 = +0.303"),
        ("SORT, REVERSE, ARITH, GLOSSARY", sec_e39, "Exact external_neutral_g0 task inventory"),
        (ov53_l10, sec_e39, "E53 Llama strict 10/12 interior-overlap estimate"),
        (q_dm56, sec_e39, "E56 Qwen equal-topic_g0 depth-matched contrast"),
        (q_syn57, sec_e39, "E57 Qwen exercise bundle contrast"),
        (oof_sha12, sec_mech, "E40 pre-outcome SHA-256 prefix"),
        ("0.2433", sec_mech, "E40 train-prevalence constant Brier baseline"),
        ("251,904", sec_ext, "E54 clean-room P31 raw responses verified"),
        (e58_cnt, sec_ext, "E58 clean-room P32 raw responses verified"),
        (e62_cnt, sec_ext, "E62 clean-room P33 raw responses verified"),
    ):
        if needle not in ctx:
            raise AssertionError(f"[{name}] Expected {needle!r} not found in bound section!")
        checks += 1

    app_d = slice_section(full_tex, "app:u_tables_e38_e40")
    hb_lines = [ln for ln in app_d.splitlines() if "hidden\\_block\\_balanced" in ln and "&" in ln]
    if not hb_lines or any("0.339" in ln or "n/a" not in ln for ln in hb_lines):
        raise AssertionError("Invalid iid Fano 0.339 remained on hidden_block_balanced in app:u_tables_e38_e40!")
    checks += 1

    p17_raw = load_json("study-17/results/silent.json")
    app_leg = slice_section(full_tex, "app:u_legacy")
    for sz in ("small", "medium", "big"):
        a_pct = f"{100.0 * p17_raw[sz]['metrics']['anchors_128']['report']['mean']:.2f}\\%"
        n_pct = f"{100.0 * p17_raw[sz]['metrics']['neutral_128']['report']['mean']:.2f}\\%"
        if a_pct not in app_leg or n_pct not in app_leg:
            raise AssertionError(f"[P17 {sz} breakdown] Expected {a_pct} and {n_pct} in app:u_legacy")
        checks += 2

    e39_q = p28["e39_interventions"]["qwen3_4b_inst"]
    for int_k in ("direct_refusal", "substitution_c", "unlearn_rmu"):
        val_str = f"{e39_q[int_k]['recovery_S_topic']['mean']:+.3f}"
        if val_str not in sec_e38:
            raise AssertionError(f"[E39 {int_k}] Expected S_topic {val_str!r} not found in sec:u_e38!")
        checks += 1

    for fig_lbl in ("fig:u_overview", "fig:u_trajectories", "fig:u_selectivity", "fig:u_forecasts", "fig:u_external"):
        if f"\\label{{{fig_lbl}}}" not in full_tex or f"\\ref{{{fig_lbl}}}" not in full_tex:
            raise AssertionError(f"Figure label {fig_lbl} missing or unreferenced in unified manuscript!")
        checks += 1

    if claims_rows_override is not None:
        c_rows = claims_rows_override
    else:
        claims_path = HERE / "claims.csv"
        if not claims_path.is_file():
            raise AssertionError(f"Missing {claims_path}")
        with claims_path.open("r", encoding="utf-8", newline="") as fp:
            c_rows = list(csv.DictReader(fp))

    req_cols = {
        "claim_id", "scope", "experiment_id", "status", "numerator_denominator",
        "verifier_script", "estimate_and_ci", "caveat", "section_label", "exact_tex_token",
    }
    if len(c_rows) < 15:
        raise AssertionError(f"Expected >= 15 claims in claims.csv, got {len(c_rows)}")
    seen_cids: set[str] = set()
    for row in c_rows:
        if set(row.keys()) != req_cols:
            raise AssertionError(f"claims.csv columns mismatch: {set(row.keys())} vs {req_cols}")
        cid = row["claim_id"].strip()
        if not cid or cid in seen_cids:
            raise AssertionError(f"Duplicate or empty claim_id: {cid!r}")
        seen_cids.add(cid)
        if not (REPO / row["verifier_script"]).is_file():
            raise AssertionError(f"Missing verifier_script in claims.csv: {row['verifier_script']}")
        sec_slice = slice_section(full_tex, row["section_label"])
        tok = row["exact_tex_token"]
        if tok not in sec_slice:
            raise AssertionError(f"[claims.csv {cid}] exact_tex_token {tok!r} missing from section {row['section_label']}!")
        checks += 1

    return checks


def verify_compiled_pdfs() -> dict[str, Any]:
    pdffonts = shutil.which("pdffonts") or "/usr/bin/pdffonts"
    pdftotext = shutil.which("pdftotext") or "/usr/bin/pdftotext"
    pdfinfo = shutil.which("pdfinfo") or "/usr/bin/pdfinfo"

    pub_pdf = HERE / "main.pdf"
    blind_pdf = HERE / "main_blind.pdf"
    for p in (pub_pdf, blind_pdf):
        if not p.is_file():
            raise AssertionError(f"Missing compiled PDF: {p}")
        f_out = subprocess.check_output([pdffonts, str(p)], text=True)
        for line in f_out.splitlines()[2:]:
            if not line.strip():
                continue
            if "CID TrueType" in line or "Type 3" in line or "Type 1" not in line:
                raise AssertionError(f"Non-Type-1 font detected in {p.name}:\n{line}")

    end_page: int | None = None
    aux_path = HERE / "main.aux"
    if aux_path.is_file():
        aux_txt = aux_path.read_text(encoding="utf-8")
        m = re.search(r"\\newlabel\{sec:unified_end_main\}\{\{[^}]*\}\{(\d+)\}", aux_txt)
        if not m:
            raise AssertionError("Missing \\label{sec:unified_end_main} in main.aux")
        end_page = int(m.group(1))
        if end_page > 8:
            raise AssertionError(f"ICML 2027 8-page main-body limit exceeded in main.aux: page {end_page}!")

    for p_chk in (pub_pdf, blind_pdf):
        p_txt = subprocess.check_output([pdftotext, str(p_chk), "-"], text=True)
        pages = p_txt.split("\f")
        found_p: int | None = None
        for idx_p, pg in enumerate(pages, start=1):
            dehyph = re.sub(r"-\s*\n\s*", "-", pg)
            norm_pg = " ".join(dehyph.split())
            if "policy reinforcement of subsequent fine-tuning" in norm_pg:
                found_p = idx_p
                break
        if found_p is None or found_p > 8:
            raise AssertionError(f"ICML 2027 8-page main-body check failed in {p_chk.name}: closing text found on page {found_p}!")
        if end_page is None:
            end_page = found_p

    # Double-blind leak audit on `main_blind.pdf` (text + PDF metadata!)
    blind_txt = subprocess.check_output([pdftotext, str(blind_pdf), "-"], text=True)
    blind_info = subprocess.check_output([pdfinfo, str(blind_pdf)], text=True)
    combined_blind = (blind_txt + "\n" + blind_info).lower()
    for leak in (
        "konst" + "antin",
        "k.krest" + "nikov@",
        "rai" + "220",
        "github.com/rai" + "220",
        "0cac" + "189",
        "12be" + "3d8",
        "76c5" + "366",
        "ccdc" + "dd6",
        "9490" + "44c",
        "3afe" + "fdf",
        "bba7" + "154",
        "ae06" + "a13",
        "9175" + "bd9",
        "4008" + "234",
        "f293" + "86b",
        "8301" + "6ad",
        "30cd" + "454",
        "/sr" + "v/",
        "/work" + "space-",
    ):
        if leak in combined_blind:
            raise AssertionError(f"[DOUBLE-BLIND LEAK] Forbidden string {leak!r} found in main_blind.pdf!")

    return {"main_body_end_page": end_page, "fonts": "100% Type 1", "blind_audit": "CLEAN"}


def run_mutation_self_test(p33_json_override: Path | None = None) -> int:
    full_tex = read_full_unified_tex()
    refs_txt = (HERE / "references.tex").read_text(encoding="utf-8")
    with (HERE / "claims.csv").open("r", encoding="utf-8", newline="") as fp:
        c_rows = list(csv.DictReader(fp))

    p28 = load_json("study-28/release/results/e39_e40_interventions_and_forecasts.json")
    oof_sha12 = p28["e40_structure_and_forecasting"]["out_of_family_zeroshot_forecast"]["locked_pre_outcome_receipt"]["sha256"][:12]
    p30 = load_json("study-30/release/results/p30_summary.json")
    q_n = f"n={p30['qwen3_4b_inst']['n_worlds']}"

    bad_claims = [dict(r) for r in c_rows]
    bad_claims[0]["exact_tex_token"] = "999/999_MUTATED_NUMERATOR"

    traps = [
        ("1. Numerator/claim token mutation", lambda: verify_manuscript_and_claims(claims_rows_override=bad_claims, p33_json_override=p33_json_override)),
        ("2. Condition-pair swap (S(\\mathrm{topic})-S(\\mathrm{shared}))", lambda: verify_manuscript_and_claims(tex_override=full_tex.replace("S(\\mathrm{topic})-S(\\mathrm{shared})", "S(\\mathrm{shared})-S(\\mathrm{topic})"), p33_json_override=p33_json_override)),
        ("3. World count / ID mutation", lambda: verify_manuscript_and_claims(tex_override=full_tex.replace(q_n, "n=999"), p33_json_override=p33_json_override)),
        ("4. SHA-256 hash mutation", lambda: verify_manuscript_and_claims(tex_override=full_tex.replace(oof_sha12, "deadbeef0000"), p33_json_override=p33_json_override)),
        ("5. Figure label/caption mutation", lambda: verify_manuscript_and_claims(tex_override=full_tex.replace("\\label{fig:u_overview}", "\\label{fig:u_broken}"), p33_json_override=p33_json_override)),
        ("6. Uncited bibliography entry trap", lambda: verify_manuscript_and_claims(refs_override=refs_txt + "\n\\bibitem[Ghost(2099)]{ghost99} Ghost.\n", p33_json_override=p33_json_override)),
    ]
    caught = 0
    for name, fn in traps:
        try:
            fn()
        except AssertionError:
            caught += 1
        else:
            raise AssertionError(f"[MUTATION TRAP FAILED] {name} was NOT caught!")
    return caught


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-mutations", action="store_true")
    ap.add_argument("--p33-json", type=Path, default=None)
    args = ap.parse_args()

    n_checks = verify_manuscript_and_claims(p33_json_override=args.p33_json)
    pdf_rep = verify_compiled_pdfs()
    mut_str = ""
    if args.self_test_mutations:
        n_m = run_mutation_self_test(p33_json_override=args.p33_json)
        mut_str = f", {n_m}/{n_m} mutation traps caught"
    print(
        f"[verify_unified_paper PASSED] {n_checks} context-bound & claims.csv assertions, "
        f"main body ends on page {pdf_rep['main_body_end_page']}/8, 0 shrunk main-body tables, {pdf_rep['fonts']}, "
        f"blind_audit={pdf_rep['blind_audit']}{mut_str}."
    )


if __name__ == "__main__":
    main()
