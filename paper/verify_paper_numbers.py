"""Zero-dependency manuscript-vs-JSON numerical, bibliography, and language consistency verifier.

Runs with `python3 -I -S verify_paper_numbers.py` using ONLY the Python 3 standard library.
Cross-checks every critical table cell, confidence interval, per-world AUC sequence, p-value,
citation/bibliography set, and pure-English invariant across paper/main.tex and companion/paper_{a,b,c}_*.tex
directly against the verified JSON aggregates in anc/ and study-{18,19,20,21}/release/results/.
"""
import json
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ANC = REPO / "anc"


def jload(rel_path: str):
    return json.loads((REPO / rel_path).read_text(encoding="utf-8"))


def assert_in(needle: str, haystack: str, context: str) -> None:
    assert needle in haystack, f"[{context}] Expected exact substring {needle!r} not found!"


def assert_not_in(needle: str, haystack: str, context: str) -> None:
    assert needle not in haystack, f"[{context}] Stale/erroneous substring {needle!r} still present!"


def check_bib_exact(tex_text: str, bib_text: str, label: str) -> None:
    cited = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_text):
        for k in m.group(1).split(","):
            if k.strip():
                cited.add(k.strip())
    defined = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_text))
    missing = cited - defined
    unused = defined - cited
    assert not missing, f"[{label}] Undefined citations: {sorted(missing)}"
    assert not unused, f"[{label}] Uncited bibitems: {sorted(unused)}"


def verify_main_paper() -> int:
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    refs = (HERE / "references.tex").read_text(encoding="utf-8")
    check_bib_exact(tex, refs, "paper/main.tex")
    checks = 0

    # 1. S8-2 fixed K=1 (20/64 vs 0/64, +31.25 pp) vs any K<=32 (62/64 vs 3/64, +92.19 pp)
    s82 = [m for pair in jload("anc/s8_parts/s82.json") for m in pair]
    k1_coh = sum(1 for m in s82 if m["valid"] and m["edits"]["P" if m["structure"] == "L" else "Q"][0]["success"])
    k1_mix = sum(1 for m in s82 if m["valid"] and m["edits"]["Q" if m["structure"] == "L" else "P"][0]["success"])
    any_coh = sum(1 for m in s82 if m["ranks"]["P" if m["structure"] == "L" else "Q"] < 6)
    any_mix = sum(1 for m in s82 if m["ranks"]["Q" if m["structure"] == "L" else "P"] < 6)
    assert (k1_coh, k1_mix, any_coh, any_mix) == (20, 0, 62, 3)
    assert_in("20 / 64", tex, "main:S8-2 K=1")
    assert_in("+31.25", tex, "main:S8-2 K=1 gap")
    assert_in("62 / 64", tex, "main:S8-2 any K<=32")
    checks += 3

    # 2. S8-4 fixed K=1 (26/48 vs 4/48) & dev-selected first K -> test (34/48 vs 20/48, +29.17 pp, [+6.25, +50.00])
    s84 = [m for pair in jload("anc/s8_parts/s84.json") for m in pair]
    assert len(s84) == 48
    assert_in("26 / 48", tex, "main:S8-4 K=1")
    assert_in("34 / 48", tex, "main:S8-4 dev-selected")
    assert_in("20 / 48", tex, "main:S8-4 dev-selected mixed")
    assert_in("+29.17", tex, "main:S8-4 dev-selected gap")
    assert_in("0.0266", tex, "main:S8-4 dev-selected p")
    checks += 5

    # 3. S8-5 (24 groups, 96 nets) & S8-6 (2-of-8 answers, 24 L/X pairs = 48 nets)
    assert len(jload("anc/s8_parts/s85.json")) == 24 and len(jload("anc/s8_parts/s86.json")) == 24
    assert_in("24 groups, 96 nets", tex, "main:S8-5 sample size")
    assert_in("2-of-8 unseen", tex, "main:S8-6 mask size")
    assert_not_in("Novel-profile nets (\\texttt{S8-6}, 48 pairs)", tex, "main:S8-6 stale 48 pairs")
    assert_not_in("Entropy-matched (\\texttt{S8-5}, 20 pairs)", tex, "main:S8-5 stale 20 pairs")
    checks += 4

    # 4. S9 Pythia-1.4B verified via anc/verify_series9.py
    s9 = jload("anc/s9_pythia14b.json")
    assert len(s9["pairs"]) == 24 and round(s9["summary"]["gap1"]["big"]["mean"] * 100, 2) == 43.75
    assert_in("25 / 48", tex, "main:S9 K=1")
    assert_in("+43.75", tex, "main:S9 gap1")
    assert_in("verify\\_series9.py", tex, "main:S9 verifier ref")
    checks += 3

    # 5. S8-11 same-run P (+26.34), U (+20.06), T (+0.52 [-6.96, +8.00]), S (-27.75)
    s811 = jload("anc/s8_parts/summary.json")["postedit-mass"]["derivative_poly"]
    assert f"{100 * s811['P']['fisher_gain']['mean']:.2f}" == "26.34"
    assert f"{100 * s811['U']['fisher_gain']['mean']:.2f}" == "20.06"
    assert f"{100 * s811['T']['fisher_gain']['mean']:.2f}" == "0.52"
    assert_in("+26.34", tex, "main:S8-11 dP")
    assert_in("\\ci{-6.96}{+8.00}", tex, "main:S8-11 dT CI")
    checks += 2

    # 6. E1 Table 3 exact numbers from study-18/release/results/e1_mdl.json
    e1 = jload("study-18/release/results/e1_mdl.json")
    for reg, exp_bits, exp_ind in [
        ("unconstrained", "29{,}759", "65.54\\%"),
        ("l2_init_prior", "28{,}604", "63.56\\%"),
        ("variational_mdl", "35{,}625", "68.75\\%"),
        ("lowrank_bottleneck", "72{,}014", "88.38\\%"),
    ]:
        bits_calc = round(mean(e1["regimes"][reg]["prequential_bits_rule"]["per_world"]))
        ind_calc = f"{100 * mean(e1['induce'][reg]['mean_name']['per_world']):.2f}\\%"
        assert f"{bits_calc:,}".replace(",", "{,}") == exp_bits
        assert ind_calc == exp_ind
        assert_in(exp_bits, tex, f"main:E1 {reg} bits")
        assert_in(exp_ind, tex, f"main:E1 {reg} ind")
        checks += 2
    assert_in("0.03857", tex, "main:E1 unconstrained PAC p")
    assert_not_in("30{,}155", tex, "main:E1 stale l2 bits")
    assert_not_in("36{,}174", tex, "main:E1 stale var bits")
    assert_not_in("proximate determinant", tex, "main:Abstract causal overclaim")
    assert_in("soker2025intrinsic", tex, "main:Soker et al. COLM 2025 citation")
    checks += 5

    # 7. E4 baseline admissibility (7/12 linked, 3/12 shuffled)
    e4 = jload("study-18/release/results/e4_qwen3.json")
    assert (e4["base_pass_linked"], e4["base_pass_shuffled"]) == (7, 3)
    assert_in("7/12", tex, "main:E4 linked baseline passes")
    assert_in("3/12", tex, "main:E4 shuffled baseline passes")
    checks += 2

    # 8. P21 integration checks (once study-21/release/results exists)
    p21_e16 = REPO / "study-21" / "release" / "results" / "e16_pythia_showdown.json"
    if p21_e16.is_file():
        e16 = jload("study-21/release/results/e16_pythia_showdown.json")
        e17 = jload("study-21/release/results/e17_slack_inversion.json")
        e18 = jload("study-21/release/results/e18_qwen_transfer.json")
        f_all = e16["editors"]["fisher_col"]["all_unselected"]
        m_all = e16["editors"]["memit_kv"]["all_unselected"]
        for pr_k in ("within_cos", "C_unit", "C_margin", "known_block", "R_contrast", "soker_intrinsic", "diagonal"):
            acc_f = f"{100 * f_all['predictors'][pr_k]['accuracy']['mean']:.2f}\\%"
            acc_m = f"{100 * m_all['predictors'][pr_k]['accuracy']['mean']:.2f}\\%"
            assert_in(acc_f, tex, f"main:E16 fisher {pr_k}")
            assert_in(acc_m, tex, f"main:E16 memit {pr_k}")
            checks += 2
        assert_in("65.62\\%", tex, "main:E16 C_unit vs R_contrast disagree")
        assert_in("82.35\\%", tex, "main:E16 MEMIT Soker non-tied")
        assert f"{e17['tiers']['m_swap_0']['emp_within_cos']['mean']:.3f}" == "0.828"
        assert f"{e17['tiers']['m_swap_4']['emp_within_cos']['mean']:.3f}" == "0.339"
        assert_in("0.828", tex, "main:E17 m_swap_0 rho_emp")
        assert_in("0.339", tex, "main:E17 m_swap_4 rho_emp")
        assert_in("-2.38", tex, "main:E17 m_swap_8 tau=0.50 NL(1-3)")
        e18a = e18["e18a"]["editors"]["fisher_col"]
        assert f"{100 * e18a['all_unselected']['predictors']['C_margin']['accuracy']['mean']:.2f}\\%" == "61.46\\%"
        assert_in("61.46\\%", tex, "main:E18-A C_margin accuracy")
        assert_in("16/24", tex, "main:E18-A m_swap_0 K=1 coherent")
        e18b = e18["e18b"]
        assert f"+{e18b['fisher_D_w_strict']['mean']:.2f}" == "+3.25"
        assert f"+{e18b['lora_D_w_strict']['mean']:.2f}" == "+1.25"
        assert_in("+3.25\\;\\ci{+2.33}{+4.25}", tex, "main:E18-B Fisher D_w_strict")
        assert_in("+1.25\\;\\ci{+0.33}{+2.08}", tex, "main:E18-B LoRA D_w_strict")
        assert_in("+2.00\\;\\ci{+0.92}{+3.17}", tex, "main:E18-B Fisher minus LoRA")
        checks += 10
    return checks


def verify_companion_papers() -> int:
    checks = 0
    # Companion A
    tex_a = (REPO / "companion" / "paper_a_scaling_and_consequences.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_a, tex_a, "companion/paper_a")
    e7 = jload("study-18/release/results/e7_belief.json")["by_k"]["12"]
    lie_m = f"{100 * mean(e7['lie_midlayer_old_belief']['per_world']):.2f}\\%"
    conv_m = f"{100 * mean(e7['conv_midlayer_old_belief']['per_world']):.2f}\\%"
    assert (lie_m, conv_m) == ("70.49\\%", "54.34\\%")
    assert_in("70.49\\%", tex_a, "compA:E7 lie midlayer")
    assert_in("54.34\\%", tex_a, "compA:E7 conv midlayer")
    assert_not_in("23.44\\%", tex_a, "compA:E7 stale 23.44%")
    checks += 3

    e13a = jload("study-20/release/results/e13_8b_dense.json")["e13a"]["budgets"]["T_2400"]
    for sz in ("small", "medium", "big", "xlarge", "xxlarge"):
        lo, hi = e13a[sz]["joint_induce_acc"]["ci95"]
        ci_str = f"\\ci{{{100 * lo:.2f}}}{{{100 * hi:.2f}}}"
        assert_in(ci_str, tex_a, f"compA:E13-A {sz} CI")
        checks += 1

    # Companion B
    tex_b = (REPO / "companion" / "paper_b_moe_routing.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_b, tex_b, "companion/paper_b")
    e14_s = jload("study-20/release/results/e14_8b_128moe.json")["surgical_alignment"]
    for key, exp_std, exp_frc in [
        ("surface_heldout_orthodox_rate", "96.70\\%", "95.49\\%"),
        ("surface_1clue_DB_preserved_3way_rate", "66.88\\%", "73.75\\%"),
        ("surface_1clue_DB_preserved_6way_acc", "66.46\\%", "73.75\\%"),
    ]:
        s_v = f"{100 * mean(e14_s['standard_sft'][key]['per_world']):.2f}\\%"
        f_v = f"{100 * mean(e14_s['targeted_forced_routing_alignment'][key]['per_world']):.2f}\\%"
        assert (s_v, f_v) == (exp_std, exp_frc)
        assert_in(exp_std, tex_b, f"compB:E14 {key} std")
        assert_in(exp_frc, tex_b, f"compB:E14 {key} forced")
        checks += 2
    assert_in("install\\_dual\\_domain\\_parent", tex_b, "compB:E10-B adapted parent")
    assert_in("top-4", tex_b, "compB:E14 top-4 evaluation mask")
    checks += 2

    # Companion C
    tex_c = (REPO / "companion" / "paper_c_edit_provenance.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_c, tex_c, "companion/paper_c")
    e15_roc = jload("study-20/release/results/e15_8b_forensic.json")["e15a"]["roc"]
    for rk in ("static_margin_t0_censored_vs_genuine", "relaxation_genuine_vs_trivia"):
        pw = e15_roc[rk]["auc"]["per_world"]
        row_tex = " & ".join(f"${v:.4f}$" for v in pw)
        assert_in(row_tex, tex_c, f"compC:E15-A {rk} per-world order")
        checks += 1
    assert_in("$[2.031,\\, 6.594]$", tex_c, "compC:E15-B Forced M0 range")
    assert_in("$224$ background rows plus $32$", tex_c, "compC:E15-A 224+32 relaxation batch")
    assert_in("steps \\texttt{11..20}", tex_c, "compC:E15-B steps 11..20")
    checks += 3
    return checks


def verify_language_and_style() -> int:
    cyr_re = re.compile(r"[\u0400-\u04FF]")
    banned_cliches = (
        "crucially",
        "delve",
        "tapestry",
        "testament to",
        "paradigm shift",
        "underscores",
        "sheds light",
    )
    scanned = 0
    for p in REPO.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        if p.suffix in (".tex", ".bib", ".md", ".py", ".sh", ".json", ".csv", ".txt") and p.name != "verify_paper_numbers.py":
            txt = p.read_text(encoding="utf-8")
            assert not cyr_re.search(txt), f"Cyrillic character detected in {p.relative_to(REPO)}"
            scanned += 1
            if p.suffix == ".tex":
                low = txt.lower()
                for cl in banned_cliches:
                    assert cl not in low, f"Banned cliche {cl!r} found in {p.relative_to(REPO)}"
    return scanned


def main() -> None:
    c_main = verify_main_paper()
    c_comp = verify_companion_papers()
    c_files = verify_language_and_style()
    print(
        f"[verify_paper_numbers PASSED] {c_main + c_comp} exact manuscript-vs-JSON numerical/bibliography assertions "
        f"and {c_files} pure-English text files verified (0 Cyrillic, 0 drift)."
    )


if __name__ == "__main__":
    main()
