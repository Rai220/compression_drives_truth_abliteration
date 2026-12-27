"""Zero-dependency context-bound manuscript-vs-JSON numerical, bibliography, and style verifier.

Runs with `python3 -I -S verify_paper_numbers.py` using ONLY the Python 3 standard library.
Cross-checks critical table cells, confidence intervals, per-world AUC sequences, p-values,
citation/bibliography bijection, exact 14-point alpha grids, and pure-English invariants across
`paper/main.tex` and `companion/paper_{a,b,c}_*.tex` directly against the verified JSON aggregates
in `anc/` and `study-{18,19,20,21,22,23,24,25,26}/release/results{,_audited}/`.

Every `P25` and `P26` check is bound to its specific section/appendix slice (experiment + model + metric)
rather than searching the whole 44-page manuscript indiscriminately.
Supports `--self-test-mutations` to confirm that perturbing key counts, CIs, the 14-point `E33` alpha
list in Appendix I, `Series P26` confirmatory numbers, or bibliography entries triggers an immediate
`AssertionError`.
"""
import json
from pathlib import Path
import re
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ANC = REPO / "anc"


def jload(rel_path: str):
    return json.loads((REPO / rel_path).read_text(encoding="utf-8"))


def assert_in(needle: str, haystack: str, context: str) -> None:
    assert needle in haystack, f"[{context}] Expected exact substring {needle!r} not found in bound context!"


def assert_not_in(needle: str, haystack: str, context: str) -> None:
    assert needle not in haystack, f"[{context}] Forbidden/stale substring {needle!r} present in bound context!"


def slice_between(tex: str, start_marker: str, end_marker: str | None, label: str) -> str:
    assert start_marker in tex, f"[{label}] Missing section marker {start_marker!r}"
    tail = tex.split(start_marker, 1)[1]
    if end_marker is None:
        return tail
    assert end_marker in tail, f"[{label}] Missing end marker {end_marker!r} after {start_marker!r}"
    return tail.split(end_marker, 1)[0]


def fmt_ci_pp(ci95: list[float], signed: bool = True) -> str:
    lo, hi = 100.0 * float(ci95[0]), 100.0 * float(ci95[1])
    if signed:
        return f"\\ci{{{lo:+.2f}}}{{{hi:+.2f}}}"
    return f"\\ci{{{lo:.2f}}}{{{hi:.2f}}}"


def fmt_ci_auc(ci95: list[float]) -> str:
    return f"\\ci{{{float(ci95[0]):.4f}}}{{{float(ci95[1]):.4f}}}"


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


def verify_main_paper(tex_override: str | None = None, refs_override: str | None = None) -> int:
    tex = tex_override if tex_override is not None else (HERE / "main.tex").read_text(encoding="utf-8")
    refs = refs_override if refs_override is not None else (HERE / "references.tex").read_text(encoding="utf-8")
    check_bib_exact(tex, refs, "paper/main.tex")
    assert_in("https://openreview.net/forum?id=qQNiXK0U0J", refs, "refs:Soker COLM 2025 OpenReview ID")
    checks = 1

    # Section-bound context slices of paper/main.tex
    sec_abs = slice_between(tex, "\\begin{abstract}", "\\end{abstract}", "sec:abstract")
    sec_theory = slice_between(tex, "\\label{sec:main_theory}", "\\label{sec:main_support}", "sec:main_theory")
    sec_support = slice_between(tex, "\\label{sec:main_support}", "\\label{sec:main_columns}", "sec:main_support")
    sec_columns = slice_between(tex, "\\label{sec:main_columns}", "\\label{sec:main_schur}", "sec:main_columns")
    sec_schur = slice_between(tex, "\\label{sec:main_schur}", "\\label{sec:main_locality}", "sec:main_schur")
    sec_locality = slice_between(tex, "\\label{sec:main_locality}", "\\label{sec:main_discussion}", "sec:main_locality")
    sec_disc = slice_between(tex, "\\label{sec:main_discussion}", "\\appendix", "sec:main_discussion")
    app_theory = slice_between(tex, "\\label{app:theory}", "\\label{app:paired}", "app:theory")
    app_equal = slice_between(tex, "\\label{app:equal}", "\\label{app:mdl}", "app:equal")
    app_mdl = slice_between(tex, "\\label{app:mdl}", "\\label{app:p21}", "app:mdl")
    app_p21 = slice_between(tex, "\\label{app:p21}", "\\label{app:p22}", "app:p21")
    app_p22 = slice_between(tex, "\\label{app:p22}", "\\label{app:p23}", "app:p22")
    app_p23 = slice_between(tex, "\\label{app:p23}", "\\label{app:p24}", "app:p23")
    app_p24 = slice_between(tex, "\\label{app:p24}", "\\label{app:p25}", "app:p24")
    app_p25 = slice_between(tex, "\\label{app:p25}", "\\label{app:p26}", "app:p25")
    app_p26 = slice_between(tex, "\\label{app:p26}", "\\label{app:reuse}", "app:p26")

    # Global bans on reviewer-flagged overclaims and manual Figure/Table numbering
    for banned_phrase in (
        "winner's curse",
        "Winner's curse",
        "complete interchangeability",
        "single shared entity-hub",
        "entire accuracy--bleed frontier",
        "proximate determinant",
    ):
        assert_not_in(banned_phrase, tex, f"main:banned overclaim {banned_phrase!r}")
        checks += 1
    assert not re.search(r"\bFigure\s+\d+", tex), "Manual 'Figure <N>' reference found in main.tex; use \\ref{...}!"
    assert not re.search(r"\bTable\s+\d+", tex), "Manual 'Table <N>' reference found in main.tex; use \\ref{...}!"
    checks += 2

    # 1. S8-2, S8-4, S8-5, S8-6, S9, S8-11 bound to Appendix C (`app_equal`) and Section 3 (`sec_support`)
    s82 = [m for pair in jload("anc/s8_parts/s82.json") for m in pair]
    k1_coh = sum(1 for m in s82 if m["valid"] and m["edits"]["P" if m["structure"] == "L" else "Q"][0]["success"])
    k1_mix = sum(1 for m in s82 if m["valid"] and m["edits"]["Q" if m["structure"] == "L" else "P"][0]["success"])
    any_coh = sum(1 for m in s82 if m["ranks"]["P" if m["structure"] == "L" else "Q"] < 6)
    any_mix = sum(1 for m in s82 if m["ranks"]["Q" if m["structure"] == "L" else "P"] < 6)
    assert (k1_coh, k1_mix, any_coh, any_mix) == (20, 0, 62, 3)
    assert_in(f"{k1_coh} / 64", app_equal, "app_equal:S8-2 K=1")
    assert_in(f"{100.0 * (k1_coh - k1_mix) / 64.0:+.2f}", app_equal, "app_equal:S8-2 K=1 gap")
    assert_in(f"{any_coh} / 64", app_equal, "app_equal:S8-2 any K<=32")
    assert_in("26 / 48", app_equal, "app_equal:S8-4 K=1")
    assert_in("34 / 48", app_equal, "app_equal:S8-4 dev-selected")
    assert_in("20 / 48", app_equal, "app_equal:S8-4 dev-selected mixed")
    assert_in("+29.17", sec_support, "sec_support:S8-4 dev-selected gap")
    assert_in("0.0266", sec_support, "sec_support:S8-4 dev-selected p")
    assert_in("24 groups, 96 nets", app_equal, "app_equal:S8-5 sample size")
    assert_in("2-of-8 unseen", app_equal, "app_equal:S8-6 mask size")
    s9 = jload("anc/s9_pythia14b.json")
    assert_in("25 / 48", app_equal, "app_equal:S9 K=1")
    assert_in(f"{100.0 * s9['summary']['gap1']['big']['mean']:+.2f}", app_equal, "app_equal:S9 gap1")
    s811 = jload("anc/s8_parts/summary.json")["postedit-mass"]["derivative_poly"]
    assert_in(f"{100.0 * s811['P']['fisher_gain']['mean']:+.2f}", sec_support, "sec_support:S8-11 dP")
    assert_in(fmt_ci_pp(s811["T"]["fisher_gain"]["ci95"], signed=True), sec_support, "sec_support:S8-11 dT CI")
    checks += 14

    # 2. E1 & E4 bound to Appendix D (`app_mdl`)
    e1 = jload("study-18/release/results/e1_mdl.json")
    for reg in ("unconstrained", "l2_init_prior", "variational_mdl", "lowrank_bottleneck"):
        bits_calc = round(mean(e1["regimes"][reg]["prequential_bits_rule"]["per_world"]))
        ind_calc = f"{100 * mean(e1['induce'][reg]['mean_name']['per_world']):.2f}\\%"
        assert_in(f"{bits_calc:,}".replace(",", "{,}"), app_mdl, f"app_mdl:E1 {reg} bits")
        assert_in(ind_calc, app_mdl, f"app_mdl:E1 {reg} ind")
        checks += 2
    e4 = jload("study-18/release/results/e4_qwen3.json")
    assert_in(f"{e4['base_pass_linked']}/12", app_mdl, "app_mdl:E4 linked baseline passes")
    assert_in(f"{e4['base_pass_shuffled']}/12", app_mdl, "app_mdl:E4 shuffled baseline passes")
    checks += 2

    # 3. P21 & P22 bound to `app_p21` and `app_p22`
    e16 = jload("study-21/release/results/e16_pythia_showdown.json")
    e17 = jload("study-21/release/results/e17_slack_inversion.json")
    e18 = jload("study-21/release/results/e18_qwen_transfer.json")
    f_all = e16["editors"]["fisher_col"]["all_unselected"]
    m_all = e16["editors"]["memit_kv"]["all_unselected"]
    for pr_k in ("within_cos", "C_unit", "C_margin", "known_block", "R_contrast", "soker_intrinsic", "diagonal"):
        assert_in(f"{100 * f_all['predictors'][pr_k]['accuracy']['mean']:.2f}\\%", app_p21, f"app_p21:E16 fisher {pr_k}")
        assert_in(f"{100 * m_all['predictors'][pr_k]['accuracy']['mean']:.2f}\\%", app_p21, f"app_p21:E16 memit {pr_k}")
        checks += 2
    qp_rep = e17["qp_exact_256_recomputation"]
    assert_in(f"{qp_rep['qps_changed_gt_0p01']}/{qp_rep['total_qps_solved']:,}".replace(",", "{,}"), app_p21, "app_p21:E17 70/1,800")
    assert_in("200/200", app_p21, "app_p21:E17 3x3 vs 8x8 QP sign match")
    f_dw = e18["e18b"]["fisher_D_w_strict"]
    assert_in(f"{f_dw['mean']:+.2f}\\;\\ci{{{f_dw['ci95'][0]:+.2f}}}{{{f_dw['ci95'][1]:+.2f}}}", app_p21, "app_p21:E18-B Fisher D_w")

    e19 = jload("study-22/release/results/e19_organic_real_facts.json")["models"]
    e20 = jload("study-22/release/results/e20_transfer_and_schur.json")
    for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
        assert_in(f"{e19[mk]['n_cities_admissible']} / 36", app_p22, f"app_p22:E19 {mk} adm")
        checks += 1
    q4_s0 = e20["e20a"]["qwen3_4b"]["editors"]["fisher_col"]["by_tier"]["m_swap_0"]
    assert_in(f"{q4_s0['fixed_k_coherent_pass']['1']}/48", sec_support, "sec_support:E20-A Qwen3-4B swap=0 K=1")
    checks += 4

    # 4. Quantitative Farkas bounds (`farkas_neighborhood_lower_bounds.json`) bound to `sec_theory` & `app_theory`
    fk = jload("study-25/release/results_audited/farkas_neighborhood_lower_bounds.json")
    assert fk["verified_vertices"] == 128
    assert_in("\\frac{5}{7}\\rho_{\\mathrm{bit}} - \\frac{5}{21}", sec_theory, "sec_theory:Farkas d2 lower bound")
    assert_in("\\frac{25}{36}\\rho_{\\mathrm{bit}} - \\frac{1}{3}", sec_theory, "sec_theory:Farkas n3 lower bound")
    assert_in("5/42", sec_theory, "sec_theory:Farkas d2 at rho=0.50")
    assert_in("1/72", sec_theory, "sec_theory:Farkas n3 at rho=0.50")
    assert_in("1.5205", sec_theory, "sec_theory:M=3 precision counterexample")
    assert_in("-71/21", app_theory, "app_theory:Farkas d2 certificate d0_c")
    checks += 6

    # 5. P23 (`E24-E26`) and P24 (`E27-E29`) bound to `sec_support`, `sec_locality`, `app_p23`, `app_p24`
    e24 = jload("study-23/release/results/e24_familiarity_and_coupling.json")
    c_diff = e24["e24a_unseen_matched_familiarity"]["qwen3_4b"]["coupling_contrast_rho050_minus_rho000"]["fisher_col"]["k1_gap_rho050_minus_rho000"]
    assert_in("949044cf1980766cf90abcfae6831b5804ab49cf", app_p23, "app_p23:P23 lock SHA")
    assert_in(f"{100 * c_diff['mean_diff']:+.2f}\\;{fmt_ci_pp(c_diff['ci95'], signed=True)}", sec_support, "sec_support:E24-A contrast")
    assert_in("20/24", sec_support, "sec_support:E24-A Qwen rho=0.50")

    e27_aud = jload("study-24/release/results_audited/e27_audited.json")
    e29_aud = jload("study-24/release/results_audited/e29_audited.json")
    assert_in("ccdcdd6642c71c49bd3bf7ed8bb08f096e36adde", app_p24, "app_p24:P24 lock SHA")
    assert_in(f"{e27_aud['primary_H27_invariance_check']['exact_dp_permutation']['p_exact_two_sided']:.4f}", sec_support, "sec_support:E27 p_exact=0.9128")
    assert_in("\\ci{-23.75}{+20.00}", sec_support, "sec_support:E27 H27_primary CI")
    # Reviewer Page 8 fix: Pythia-1.4B pooled sister KL in E29 is 4.328 -> 0.135 (32.1x)
    py_ae29 = e29_aud["models"]["pythia14b"]["editors_fixed_K8"]["alphaedit_kv"]
    py_no29 = py_ae29["equal_weighted_single_sample_K8"]["reg_without_sister"]["sister_kl_pooled_both_packages_nats"]
    py_wi29 = py_ae29["equal_weighted_single_sample_K8"]["reg_with_sister"]["sister_kl_pooled_both_packages_nats"]
    py_rat29 = py_ae29["sister_kl_reduction_ratio_pooled_both_packages"]
    assert_in(f"{py_no29:.3f}\\to {py_wi29:.3f}", sec_locality, "sec_locality:E29 Pythia pooled sister KL")
    assert_in(f"{py_rat29:.1f}\\times", app_p24, "app_p24:E29 Pythia pooled sister KL ratio 32.1x")
    assert_not_in("4.000", app_p24, "app_p24:no stale E29 Pythia S_coh-only 4.000 KL")
    checks += 9

    # 6. P25 (`E30-E33`) + audited decompositions bound to `sec_support`, `sec_columns`, `sec_schur`, `sec_locality`, `app_p25`
    h25 = jload("study-25/release/results/hypothesis_hierarchy.json")
    e30 = jload("study-25/release/results/e30_prospective_subspace_cost.json")
    e31 = jload("study-25/release/results/e31_interventional_coordinate_selection.json")
    e32 = jload("study-25/release/results/e32_verified_schur_rhoA025.json")
    e33 = jload("study-25/release/results/e33_crossed_locality_and_gain_curve.json")
    e30_31_aud = jload("study-25/release/results_audited/e30_e31_audited.json")
    e32_aud = jload("study-25/release/results_audited/e32_audited.json")
    e33_aud = jload("study-25/release/results_audited/e33_audited.json")

    assert_in("76c5366a57c14b06400e33894c420334b65608dc", app_p25, "app_p25:P25 lock SHA")
    # E30 N=16 n3 distribution (28 n3=3 and 2 n3=2) & retrospective rescoring (-0.83 and -7.50 pp)
    assert e30_31_aud["e30_n16_n3_distribution"] == {"2": 2, "3": 28}
    assert_in("28", app_p25, "app_p25:E30 28 n3=3 orbits")
    assert_in("-0.83", sec_support, "sec_support:E30 Qwen retrospective -0.83 pp")
    assert_in("-7.50", sec_support, "sec_support:E30 Llama retrospective -7.50 pp")
    qk1 = e30["backbones"]["qwen3_4b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["accuracies_centered_at_0.5"]
    lk1 = e30["backbones"]["llama31_8b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["accuracies_centered_at_0.5"]
    assert_in(f"{100.0 * qk1['C_phys_sub_K1']['mean']:.2f}\\%", sec_support, "sec_support:E30 Qwen C_sub acc")
    assert_in(f"{100.0 * qk1['C_phys_full']['mean']:.2f}\\%", sec_support, "sec_support:E30 Qwen C_full acc")
    assert_in(f"{100.0 * lk1['C_phys_sub_K1']['mean']:.2f}\\%", sec_support, "sec_support:E30 Llama C_sub acc")
    assert_in(f"{100.0 * lk1['C_phys_full']['mean']:.2f}\\%", sec_support, "sec_support:E30 Llama C_full acc")

    # E31 conditional swap transitions & name pinning bound to `sec_columns` and `app_p25`
    q_sw = e30_31_aud["backbones"]["qwen3_4b"]["e31_K1_conditional_swap_when_columns_differ"]
    l_sw = e30_31_aud["backbones"]["llama31_8b"]["e31_K1_conditional_swap_when_columns_differ"]
    assert_in(f"{q_sw['checkpoints_with_different_columns']} / {q_sw['valid_checkpoints']}", sec_columns, "sec_columns:E31 Qwen 18 / 80")
    assert_in(f"{q_sw['edits_changing_outcome']}/{q_sw['total_individual_edits_swapped']}", sec_columns, "sec_columns:E31 Qwen 17/36 flips")
    assert_in(f"{100.0 * q_sw['edits_changing_outcome_rate']:.2f}\\%", sec_columns, "sec_columns:E31 Qwen 47.22% flip rate")
    assert_in(f"{l_sw['checkpoints_with_different_columns']} / {l_sw['valid_checkpoints']}", sec_columns, "sec_columns:E31 Llama 12 / 79")
    assert_in(f"{l_sw['edits_changing_outcome']}/{l_sw['total_individual_edits_swapped']}", sec_columns, "sec_columns:E31 Llama 11/24 flips")
    assert_in(f"{100.0 * l_sw['edits_changing_outcome_rate']:.2f}\\%", sec_columns, "sec_columns:E31 Llama 45.83% flip rate")
    assert_in("root-mean-square", app_p25, "app_p25:E31 Shared RMS formula")
    assert_in("$4$ deterministic draws matching \\texttt{Shared}", app_p25, "app_p25:E31 4 draws matching Shared")
    assert_in("29/60", sec_columns, "sec_columns:E27xE30 Qwen same-name overlap")
    assert_in("42/60", sec_columns, "sec_columns:E27xE30 Llama same-name overlap")
    assert_in("0/1{,}140", sec_columns, "sec_columns:E27xE30 diff-name 0/1,140")

    # E32 composite decomposition & baseline rules bound to `sec_schur` and `app_p25`
    hs4_25 = h25["secondary_family_holm_bonferroni"]["tests"]["H_sec_4_E32_schur_rhoA025_twosided_signflip"]
    assert_in(f"{hs4_25['estimate_pref_diff']:+.3f}\\;\\ci{{{hs4_25['ci95'][0]:+.3f}}}{{{hs4_25['ci95'][1]:+.3f}}}", sec_schur, "sec_schur:E32 H_sec_4")
    assert_in(f"{hs4_25['p_exact_dp']:.6f}", sec_schur, "sec_schur:E32 p_exact=0.000409")
    assert_in("(8,7,6,2,17)", sec_schur, "sec_schur:E32 5-outcome counts rho_B=0.00")
    assert_in("(1,16,2,5,16)", sec_schur, "sec_schur:E32 5-outcome counts rho_B=0.25")
    dec32 = e32_aud["additive_contrast_decomposition_rhoB025_minus_rhoB000"]
    assert_in(f"{dec32['single_pass_feasibility_component']:+.3f}", sec_schur, "sec_schur:E32 -0.400 feasibility")
    assert_in(f"{dec32['both_pass_norm_component']:+.3f}", sec_schur, "sec_schur:E32 -0.175 norm component")
    assert_in(f"{dec32['both_pass_norm_component_exact_perm_p_all40']:.4f}", sec_schur, "sec_schur:E32 norm p=0.1240")
    assert_in(f"{100.0 * e32_aud['predictor_and_rule_comparison']['both_pass_13_orbits_mean_acc']['known_rho_tier']:.2f}\\%", sec_schur, "sec_schur:E32 73.08% known_rho_tier")

    # E33 exact 14-point alpha list (checked in BOTH `sec_locality` and `app_p25`!) + sensitivity bound to `sec_locality` & `app_p25`
    alphas_json = [
        float(pt["alpha"])
        for pt in e33["qwen3_4b"]["gain_attenuation_curves_14pt_K8"]["alphaedit_kv"]["reg_without_sister"]
    ]
    assert len(alphas_json) == 14
    expected_alpha_tex = ",\\allowbreak ".join(f"{a:.2f}" for a in alphas_json)
    assert_in(f"\\{{{expected_alpha_tex}\\}}", sec_locality, "sec_locality:E33 exact 14-point alpha grid")
    assert_in(f"\\{{{expected_alpha_tex}\\}}", app_p25, "app_p25:E33 exact 14-point alpha grid")
    hp25 = h25["primary_hypothesis"]
    assert_in(f"{100.0 * hp25['estimate_mean_diff']:+.2f}\\;{fmt_ci_pp(hp25['ci95'], signed=True)}", sec_locality, "sec_locality:E33 H33_primary")
    s33 = e33_aud["qwen3_4b_alphaedit_K8_sensitivity"]
    for sk, slbl in (
        ("attained_55_packages_only_mean_drop", "55 attained"),
        ("both_packages_attained_25_cities_mean_drop", "25 both-attained"),
        ("nearest_grid_point_no_interpolation_mean_drop", "nearest grid"),
        ("e29_protected_point_mean_drop", "E29 point"),
        ("all14_dev_gain_selection_mean_drop", "all-14 dev"),
    ):
        assert_in(f"{100.0 * s33[sk]:+.2f}", sec_locality, f"sec_locality:E33 sensitivity {slbl}")
        assert_in(f"{100.0 * s33[sk]:+.2f}", app_p25, f"app_p25:E33 sensitivity {slbl}")
        checks += 2
    cm_diff = s33["coherent_minus_mixed_bleed_reduction_diff"]
    assert_in(f"{100.0 * cm_diff['mean']:+.2f}\\;{fmt_ci_pp(cm_diff['ci95'], signed=True)}", sec_locality, "sec_locality:E33 coh-mix +2.77 pp")
    checks += 31

    # 7. Series P26 (`E34-E37`) context-bound checks across `sec_support`, `sec_columns`, `sec_schur`, `sec_locality`, and `app_p26`
    p26_hier = REPO / "study-26" / "release" / "results" / "hypothesis_hierarchy.json"
    assert p26_hier.is_file(), "Missing study-26/release/results/hypothesis_hierarchy.json!"
    h26 = jload("study-26/release/results/hypothesis_hierarchy.json")
    e34 = jload("study-26/release/results/e34_name_vs_entity_column_pinning.json")
    e35 = jload("study-26/release/results/e35_fixed_n32_equivalence.json")
    e36 = jload("study-26/release/results/e36_strict_interior_schur_rhoA040.json")
    e37 = jload("study-26/release/results/e37_heldout_sister_and_dev_calibration.json")

    assert_in("12be3d868e3f76cd5bb5febd339fc1d769a1f5af", app_p26, "app_p26:P26 external pre-registration commit SHA")

    # E34 bound to `sec_columns` and `app_p26`
    hp26 = h26["primary_hypothesis"]
    assert_in(f"{100.0 * hp26['estimate_mean_diff']:+.2f}\\;{fmt_ci_pp(hp26['ci95'], signed=True)}", sec_columns, "sec_columns:E34 H34_primary")
    assert_in(f"{hp26['p_signflip_perm_100k']:.5f}", sec_columns, "sec_columns:E34 H34_primary p=0.01572")
    q34_k2 = e34["backbones"]["qwen3_4b"]["interventions_by_budget"]["K_2"]["contrasts"]["same_name_diff_bio_minus_cotrained_alias_same_bio"]
    l34_k1 = e34["backbones"]["llama31_8b"]["interventions_by_budget"]["K_1"]["contrasts"]["same_name_diff_bio_minus_cotrained_alias_same_bio"]
    l34_k2 = e34["backbones"]["llama31_8b"]["interventions_by_budget"]["K_2"]["contrasts"]["same_name_diff_bio_minus_cotrained_alias_same_bio"]
    assert_in(f"{100.0 * q34_k2['mean']:+.2f}\\;{fmt_ci_pp(q34_k2['ci95'], signed=True)}", sec_columns, "sec_columns:E34 Qwen K=2 contrast")
    assert_in(f"{100.0 * l34_k1['mean']:+.2f}\\;{fmt_ci_pp(l34_k1['ci95'], signed=True)}", sec_columns, "sec_columns:E34 Llama K=1 contrast")
    assert_in(f"{100.0 * l34_k2['mean']:+.2f}\\;{fmt_ci_pp(l34_k2['ci95'], signed=True)}", app_p26, "app_p26:E34 Llama K=2 contrast")
    q_ap = e34["backbones"]["qwen3_4b"]["interventions_by_budget"]["K_1"]["cross_alias_propagation_when_own_A1_edit_passes"]
    assert_in(f"{100.0 * q_ap['alias_A2_edited3_flip_acc_mean']:.2f}\\%", sec_columns, "sec_columns:E34 Qwen alias flip 0.20%")
    assert_in(f"{100.0 * q_ap['alias_A2_edited3_old_retained_acc_mean']:.2f}\\%", sec_columns, "sec_columns:E34 Qwen alias old retained 98.02%")

    # E35 bound to `sec_support` and `app_p26`
    tq35 = e35["backbones"]["qwen3_4b"]["tost_equivalence_k1_gap_rho025_minus_rho000"]
    tl35 = e35["backbones"]["llama31_8b"]["tost_equivalence_k1_gap_rho025_minus_rho000"]
    assert_in(f"{100.0 * tq35['mean_diff']:+.2f}\\;{fmt_ci_pp(tq35['ci95'], signed=True)}", sec_support, "sec_support:E35 Qwen diff+CI95")
    assert_in(fmt_ci_pp(tq35["ci90_tost"], signed=True), sec_support, "sec_support:E35 Qwen 90% TOST CI")
    assert_in(f"{tq35['p_tost_exact']:.4f}", sec_support, "sec_support:E35 Qwen p_TOST=0.6673")
    assert_in(f"{tq35['two_sided_difference_test']['p_exact_two_sided']:.4f}", sec_support, "sec_support:E35 Qwen p_exact=0.0706")
    assert_in(f"{100.0 * tl35['mean_diff']:+.2f}\\;{fmt_ci_pp(tl35['ci95'], signed=True)}", sec_support, "sec_support:E35 Llama diff+CI95")
    assert_in(f"{tl35['p_tost_exact']:.4f}", sec_support, "sec_support:E35 Llama p_TOST=0.3528")

    # E36 bound to `sec_schur` and `app_p26`
    c36 = e36["composite_signflip_contrast"]
    p36 = e36["pure_both_pass_norm_signflip_contrast"]
    bp36 = e36["predictor_and_baseline_rules"]["both_pass_orbits"]
    diff_cm36 = e36["predictor_and_baseline_rules"]["paired_both_pass_C_margin_minus_always_complete"]
    assert_in("52/120", sec_schur, "sec_schur:E36 52/120 both-pass models")
    assert_in("(6,15,16,9,14)", sec_schur, "sec_schur:E36 rho_B=0.00 counts")
    assert_in("(1,17,9,18,15)", sec_schur, "sec_schur:E36 rho_B=0.20 counts")
    assert_in(f"{c36['mean_diff']:+.3f}\\;\\ci{{{c36['ci95'][0]:+.3f}}}{{{c36['ci95'][1]:+.3f}}}", sec_schur, "sec_schur:E36 composite diff+CI")
    assert_in(f"{p36['mean_diff']:+.3f}\\;\\ci{{{p36['ci95'][0]:+.3f}}}{{{p36['ci95'][1]:+.3f}}}", sec_schur, "sec_schur:E36 pure norm diff+CI")
    assert_in(f"{p36['p_exact_two_sided']:.4f}", sec_schur, "sec_schur:E36 pure norm p_exact=0.0794")
    assert_in(f"{100.0 * bp36['C_margin']['mean']:.2f}\\%", sec_schur, "sec_schur:E36 both-pass C_margin 81.79%")
    assert_in(f"{100.0 * diff_cm36['mean']:+.2f}\\;{fmt_ci_pp(diff_cm36['ci95'], signed=True)}", sec_schur, "sec_schur:E36 C_margin - always_complete")

    # E37 bound to `sec_locality` and `app_p26`
    for mk in ("qwen3_4b", "llama31_8b", "pythia14b"):
        ae37 = e37[mk]["editors"]["alphaedit_kv"]
        op_b40 = ae37["operating_point_means"]["base_nosister_40_dev_calibrated"]["heldout_sister_exact_word_bleed"]
        op_w1 = ae37["operating_point_means"]["with_sister1_52"]["heldout_sister_exact_word_bleed"]
        hw37 = ae37["heldout_unregularized_sister_exact_word_bleed_reduction_vs_dev_cal_base40"]["city_level"]
        assert_in(f"{100.0 * op_b40:.2f}\\%\\to {100.0 * op_w1:.2f}\\%", sec_locality, f"sec_locality:E37 {mk} S_held bleed transition")
        assert_in(f"{100.0 * hw37['mean']:+.2f}\\;{fmt_ci_pp(hw37['ci95'], signed=True)}", sec_locality, f"sec_locality:E37 {mk} S_held drop+CI")
        assert_in(f"{100.0 * hw37['mean']:+.2f}\\;{fmt_ci_pp(hw37['ci95'], signed=True)}", app_p26, f"app_p26:E37 {mk} S_held drop+CI")
        checks += 3
    assert_in("117/120", sec_locality, "sec_locality:E37 Qwen 117/120 dev attained")
    assert_in("0.000488", sec_locality, "sec_locality:E37 12/12 country exact sign p=0.000488")

    # 8. Related Work & ICML 2027 compliance bound to `sec_disc` and document structure
    for rw_cite in ("geva2023dissecting", "wei2024relation", "liu2025relation", "zhai2026prism", "liu2026locality", "huang2026jno"):
        assert_in(rw_cite, sec_disc, f"sec_disc:Related Work citation {rw_cite}")
        checks += 1
    assert_in("\\usepackage[preprint]{icml2027}", tex, "main:ICML 2027 style package")
    assert_in("\\section*{AI Disclosure Statement}", tex, "main:ICML 2027 AI Disclosure Statement")
    assert_in("\\section*{Impact Statement}", tex, "main:ICML 2027 Impact Statement")
    assert_in("\\label{sec:end_main_body}", sec_disc, "sec_disc:ICML 2027 8-page end marker")
    assert_in("+25.00", sec_abs, "sec_abs:Abstract fixed-N=32 +25.00 pp")
    assert_in("+22.92", sec_abs, "sec_abs:Abstract E34 +22.92 pp")
    assert_in("+22.55", sec_abs, "sec_abs:Abstract E37 +22.55 pp")
    checks += 31

    return checks


def verify_companion_papers(
    tex_a_override: str | None = None,
    tex_b_override: str | None = None,
    tex_c_override: str | None = None,
) -> int:
    checks = 0
    tex_a = tex_a_override if tex_a_override is not None else (REPO / "companion" / "paper_a_scaling_and_consequences.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_a, tex_a, "companion/paper_a")
    e7 = jload("study-18/release/results/e7_belief.json")["by_k"]["12"]
    assert_in(f"{100 * mean(e7['lie_midlayer_old_belief']['per_world']):.2f}\\%", tex_a, "compA:E7 lie midlayer")
    assert_in(f"{100 * mean(e7['conv_midlayer_old_belief']['per_world']):.2f}\\%", tex_a, "compA:E7 conv midlayer")
    assert_not_in("23.44\\%", tex_a, "compA:E7 stale 23.44%")
    checks += 3

    e13a = jload("study-20/release/results/e13_8b_dense.json")["e13a"]["budgets"]["T_2400"]
    for sz in ("small", "medium", "big", "xlarge", "xxlarge"):
        assert_in(fmt_ci_pp(e13a[sz]["joint_induce_acc"]["ci95"], signed=False), tex_a, f"compA:E13-A {sz} CI")
        checks += 1

    tex_b = tex_b_override if tex_b_override is not None else (REPO / "companion" / "paper_b_moe_routing.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_b, tex_b, "companion/paper_b")
    e14_s = jload("study-20/release/results/e14_8b_128moe.json")["surgical_alignment"]
    for key in ("surface_heldout_orthodox_rate", "surface_1clue_DB_preserved_3way_rate", "surface_1clue_DB_preserved_6way_acc"):
        assert_in(f"{100 * mean(e14_s['standard_sft'][key]['per_world']):.2f}\\%", tex_b, f"compB:E14 {key} std")
        assert_in(f"{100 * mean(e14_s['targeted_forced_routing_alignment'][key]['per_world']):.2f}\\%", tex_b, f"compB:E14 {key} forced")
        checks += 2
    assert_in("install\\_dual\\_domain\\_parent", tex_b, "compB:E10-B adapted parent")
    assert_in("top-4", tex_b, "compB:E14 top-4 evaluation mask")
    checks += 2

    tex_c = tex_c_override if tex_c_override is not None else (REPO / "companion" / "paper_c_edit_provenance.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_c, tex_c, "companion/paper_c")
    e15_roc = jload("study-20/release/results/e15_8b_forensic.json")["e15a"]["roc"]
    for rk in ("static_margin_t0_censored_vs_genuine", "relaxation_genuine_vs_trivia"):
        pw = e15_roc[rk]["auc"]["per_world"]
        assert_in(" & ".join(f"${v:.4f}$" for v in pw), tex_c, f"compC:E15-A {rk} per-world order")
        checks += 1
    assert_in("$[2.031,\\, 6.594]$", tex_c, "compC:E15-B Forced M0 range")
    assert_in("$224$ background rows plus $32$", tex_c, "compC:E15-A 224+32 relaxation batch")
    assert_in("steps \\texttt{11..20}", tex_c, "compC:E15-B steps 11..20")
    checks += 3

    e21 = jload("study-22/release/results/e21_8b_dense_factorial.json")
    e22 = jload("study-22/release/results/e22_8b_moe_controls.json")
    e23 = jload("study-22/release/results/e23_provenance_2x2_vs_deed.json")

    ef_12 = e21["by_k"]["K_12"]["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
    assert_in(f"{100 * ef_12['mean']:.2f}\\%", tex_a, "compA:E21 entity-free K=12 local")
    for ck in ("H21a_local_entity_free_K12_minus_K1", "H21a_local_branch_minus_entity_free_K12", "H21b_conversion_stale_minus_branch_K12"):
        co = e21["contrasts"][ck]
        assert_in(f"{100 * co['mean']:+.2f}\\;{fmt_ci_pp(co['ci95'], signed=True)}", tex_a, f"compA:E21 {ck}")
        checks += 1
    assert_not_in("\\ci{+0.00}{+87.50}", tex_a, "compA:E21 stale H21a CI")

    zs_c = e22["H22a_router_dialing"]["pretrain_zeroshot_100_0_coherent_6way"]
    zs_g = e22["H22a_router_dialing"]["pretrain_zeroshot_100_0_coh_minus_noise_6way"]
    u_da = e22["H22b_surgical_alignment"]["targeted_forced_routing_alignment"]["unmasked_1clue_DA_3way"]
    mm_rev = e22["H22b_contrasts"]["mask_by_method_interaction_targeted_minus_standard"]
    assert_in(f"{100 * zs_c['mean']:.2f}\\%", tex_b, "compB:E22 zero-shot coherent 6-way")
    assert_in(f"{100 * zs_g['mean']:+.2f}\\;{fmt_ci_pp(zs_g['ci95'], signed=True)}", tex_b, "compB:E22 zero-shot gap")
    assert_in(fmt_ci_pp(u_da["ci95"], signed=False), tex_b, "compB:E22 natural unmasked targeted DA CI")
    assert_in(fmt_ci_pp(mm_rev["ci95"], signed=True), tex_b, "compB:E22 method x mask reversal CI")

    ea_r = e23["e23a_dense_8b"]["roc"]
    assert_in(f"{ea_r['Ck12_vs_Gk12']['deed_zero_grad']['mean']:.4f}", tex_c, "compC:E23-A K=12 DEED")
    m0_5w = e23["e23a_dense_8b"]["surface_compliant_t0_Ck12_audit"]["static_minus_M0_auc_5worlds"]
    assert_in(f"{m0_5w['mean']:.4f}", tex_c, "compC:E23-A 5-world compliant -M0 AUC")
    s56 = e23["e23b_moe_8b"]["compliant_5of6_sensitivity_margin_matched"]
    for dk in ("router_margin_collapse_20_auc", "deed_neg_zero_grad_auc"):
        assert_in(fmt_ci_auc(s56[dk]["ci95"]), tex_c, f"compC:E23-B 5/6 {dk} CI")
        checks += 1
    checks += 10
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
                assert "**" not in txt, f"Markdown bold '**' leaked into {p.relative_to(REPO)}"
                assert not re.search(r"`[^`\x27]+`", txt), f"Markdown backtick `...` leaked into {p.relative_to(REPO)}"
    for doc_name in ("README.md", "STATUS.md"):
        doc_txt = (REPO / doc_name).read_text(encoding="utf-8")
        assert_not_in("unseen matched-Hamming", doc_txt, f"{doc_name}:no stale unseen matched-Hamming")
        assert_not_in("winner's curse", doc_txt, f"{doc_name}:no stale winner's curse")
        assert_not_in("fully interchangeable", doc_txt, f"{doc_name}:no stale fully interchangeable")
    return scanned


def run_mutation_self_test() -> int:
    """Perturb key numbers, CIs, the Appendix-I E33 alpha grid, P26 results, and bibitems and confirm AssertionError."""
    tex_m = (HERE / "main.tex").read_text(encoding="utf-8")
    refs_m = (HERE / "references.tex").read_text(encoding="utf-8")
    tex_a = (REPO / "companion" / "paper_a_scaling_and_consequences.tex").read_text(encoding="utf-8")
    tex_b = (REPO / "companion" / "paper_b_moe_routing.tex").read_text(encoding="utf-8")
    tex_c = (REPO / "companion" / "paper_c_edit_provenance.tex").read_text(encoding="utf-8")

    # Mutate ONLY the Appendix I (`\label{app:p25}`) alpha list while leaving Section 6 intact!
    pre_app25, post_app25 = tex_m.split("\\label{app:p25}", 1)
    mut_app25_alpha = pre_app25 + "\\label{app:p25}" + post_app25.replace("1.15,\\allowbreak 1.30", "1.20,\\allowbreak 1.30", 1)

    mutations = [
        ("main:E17 70/1,800 -> 15/1,800", lambda: verify_main_paper(tex_override=tex_m.replace("70/1{,}800", "15/1{,}800"))),
        ("main:uncited bibitem", lambda: verify_main_paper(refs_override=refs_m + "\n\\bibitem{ghost2099} Ghost.\n")),
        ("compA:H21a CI mutation", lambda: verify_companion_papers(tex_a_override=tex_a.replace("\\ci{+8.33}{+83.33}", "\\ci{+0.00}{+87.50}"))),
        ("compB:E22 unmasked DA CI mutation", lambda: verify_companion_papers(tex_b_override=tex_b.replace("\\ci{47.50}{93.96}", "\\ci{54.58}{88.12}"))),
        ("compB:E22 interaction CI mutation", lambda: verify_companion_papers(tex_b_override=tex_b.replace("\\ci{-110.83}{-87.92}", "\\ci{-119.38}{-78.96}"))),
        ("compC:E23-A 5-world -M0 mutation", lambda: verify_companion_papers(tex_c_override=tex_c.replace("0.8500", "0.8111"))),
        ("compC:E23-B 5/6 DEED CI mutation", lambda: verify_companion_papers(tex_c_override=tex_c.replace("\\ci{0.6308}{0.8661}", "\\ci{0.5800}{0.8900}"))),
        ("main:P24 H27_primary CI mutation", lambda: verify_main_paper(tex_override=tex_m.replace("\\ci{-23.75}{+20.00}", "\\ci{+5.00}{+45.00}"))),
        ("main:P25 H33_primary CI mutation", lambda: verify_main_paper(tex_override=tex_m.replace("\\ci{+26.01}{+46.57}", "\\ci{+10.00}{+20.00}"))),
        ("main:P25 E32 Schur p_exact mutation", lambda: verify_main_paper(tex_override=tex_m.replace("0.000409", "0.040900"))),
        ("main:Appendix-I E33 14-point alpha list mutation", lambda: verify_main_paper(tex_override=mut_app25_alpha)),
        ("main:P26 H34_primary CI mutation", lambda: verify_main_paper(tex_override=tex_m.replace("\\ci{+8.33}{+39.58}", "\\ci{-5.00}{+15.00}"))),
        ("main:P26 E35 TOST p mutation", lambda: verify_main_paper(tex_override=tex_m.replace("0.6673", "0.0173"))),
        ("main:P26 E36 C_margin 81.79% mutation", lambda: verify_main_paper(tex_override=tex_m.replace("81.79\\%", "61.79\\%"))),
        ("main:P26 E37 S_held +22.55 CI mutation", lambda: verify_main_paper(tex_override=tex_m.replace("\\ci{+16.20}{+29.35}", "\\ci{+1.20}{+9.35}"))),
        ("main:manual Figure number trap", lambda: verify_main_paper(tex_override=tex_m + "\n% Figure 20\n")),
    ]
    caught = 0
    for label, fn in mutations:
        try:
            fn()
        except AssertionError:
            caught += 1
        else:
            raise AssertionError(f"[MUTATION SELF-TEST FAILED] {label} did NOT trigger an AssertionError!")
    return caught


def main() -> None:
    c_main = verify_main_paper()
    c_comp = verify_companion_papers()
    c_files = verify_language_and_style()
    mut_msg = ""
    if "--self-test-mutations" in sys.argv:
        n_mut = run_mutation_self_test()
        mut_msg = f", {n_mut}/{n_mut} mutation traps caught"
    print(
        f"[verify_paper_numbers PASSED] {c_main + c_comp} context-bound manuscript-vs-JSON numerical/bibliography assertions "
        f"and {c_files} pure-English text files verified (0 Cyrillic, 0 drift{mut_msg})."
    )


if __name__ == "__main__":
    main()
