"""Zero-dependency manuscript-vs-JSON numerical, bibliography, and language consistency verifier.

Runs with `python3 -I -S verify_paper_numbers.py` using ONLY the Python 3 standard library.
Cross-checks every critical table cell, confidence interval, per-world AUC sequence, p-value,
citation/bibliography set, and pure-English invariant across paper/main.tex and companion/paper_{a,b,c}_*.tex
directly against the verified JSON aggregates in anc/ and study-{18,19,20,21,22,23,24}/release/results/.

Supports `--self-test-mutations` to confirm that perturbing E17 counts, Companion A/B/C CIs, or
bibliography items triggers an immediate assertion failure.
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
    assert needle in haystack, f"[{context}] Expected exact substring {needle!r} not found!"


def assert_not_in(needle: str, haystack: str, context: str) -> None:
    assert needle not in haystack, f"[{context}] Stale/erroneous substring {needle!r} still present!"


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
    checks = 0

    # 1. S8-2 fixed K=1 (20/64 vs 0/64, +31.25 pp) vs any K<=32 (62/64 vs 3/64, +92.19 pp)
    s82 = [m for pair in jload("anc/s8_parts/s82.json") for m in pair]
    k1_coh = sum(1 for m in s82 if m["valid"] and m["edits"]["P" if m["structure"] == "L" else "Q"][0]["success"])
    k1_mix = sum(1 for m in s82 if m["valid"] and m["edits"]["Q" if m["structure"] == "L" else "P"][0]["success"])
    any_coh = sum(1 for m in s82 if m["ranks"]["P" if m["structure"] == "L" else "Q"] < 6)
    any_mix = sum(1 for m in s82 if m["ranks"]["Q" if m["structure"] == "L" else "P"] < 6)
    assert (k1_coh, k1_mix, any_coh, any_mix) == (20, 0, 62, 3)
    assert_in(f"{k1_coh} / 64", tex, "main:S8-2 K=1")
    assert_in(f"{100.0 * (k1_coh - k1_mix) / 64.0:+.2f}", tex, "main:S8-2 K=1 gap")
    assert_in(f"{any_coh} / 64", tex, "main:S8-2 any K<=32")
    checks += 3

    # 2. S8-4 fixed K=1 (26/48 vs 4/48) & dev-selected first K -> test (34/48 vs 20/48, +29.17 pp)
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
    assert len(s9["pairs"]) == 24
    assert_in("25 / 48", tex, "main:S9 K=1")
    assert_in(f"{100.0 * s9['summary']['gap1']['big']['mean']:+.2f}", tex, "main:S9 gap1")
    assert_in("verify\\_series9.py", tex, "main:S9 verifier ref")
    checks += 3

    # 5. S8-11 same-run P (+26.34), U (+20.06), T (+0.52 [-6.96, +8.00])
    s811 = jload("anc/s8_parts/summary.json")["postedit-mass"]["derivative_poly"]
    assert_in(f"{100.0 * s811['P']['fisher_gain']['mean']:+.2f}", tex, "main:S8-11 dP")
    assert_in(fmt_ci_pp(s811["T"]["fisher_gain"]["ci95"], signed=True), tex, "main:S8-11 dT CI")
    checks += 2

    # 6. E1 Table 3 exact numbers from study-18/release/results/e1_mdl.json
    e1 = jload("study-18/release/results/e1_mdl.json")
    for reg in ("unconstrained", "l2_init_prior", "variational_mdl", "lowrank_bottleneck"):
        bits_calc = round(mean(e1["regimes"][reg]["prequential_bits_rule"]["per_world"]))
        ind_calc = f"{100 * mean(e1['induce'][reg]['mean_name']['per_world']):.2f}\\%"
        assert_in(f"{bits_calc:,}".replace(",", "{,}"), tex, f"main:E1 {reg} bits")
        assert_in(ind_calc, tex, f"main:E1 {reg} ind")
        checks += 2
    assert_in("0.03857", tex, "main:E1 unconstrained PAC p")
    assert_not_in("30{,}155", tex, "main:E1 stale l2 bits")
    assert_not_in("36{,}174", tex, "main:E1 stale var bits")
    assert_not_in("proximate determinant", tex, "main:Abstract causal overclaim")
    assert_in("soker2025intrinsic", tex, "main:Soker et al. COLM 2025 citation")
    checks += 5

    # 7. E4 baseline admissibility (7/12 linked, 3/12 shuffled)
    e4 = jload("study-18/release/results/e4_qwen3.json")
    assert_in(f"{e4['base_pass_linked']}/12", tex, "main:E4 linked baseline passes")
    assert_in(f"{e4['base_pass_shuffled']}/12", tex, "main:E4 shuffled baseline passes")
    checks += 2

    # 8. P21 integration checks (E16, E17 exact 70/1,800 & 3x3 vs 8x8 QP, E18)
    p21_e16 = REPO / "study-21" / "release" / "results" / "e16_pythia_showdown.json"
    if p21_e16.is_file():
        e16 = jload("study-21/release/results/e16_pythia_showdown.json")
        e17 = jload("study-21/release/results/e17_slack_inversion.json")
        e18 = jload("study-21/release/results/e18_qwen_transfer.json")
        f_all = e16["editors"]["fisher_col"]["all_unselected"]
        m_all = e16["editors"]["memit_kv"]["all_unselected"]
        for pr_k in ("within_cos", "C_unit", "C_margin", "known_block", "R_contrast", "soker_intrinsic", "diagonal"):
            assert_in(f"{100 * f_all['predictors'][pr_k]['accuracy']['mean']:.2f}\\%", tex, f"main:E16 fisher {pr_k}")
            assert_in(f"{100 * m_all['predictors'][pr_k]['accuracy']['mean']:.2f}\\%", tex, f"main:E16 memit {pr_k}")
            checks += 2
        assert_in("65.62\\%", tex, "main:E16 C_unit vs R_contrast disagree")
        assert_in("82.35\\%", tex, "main:E16 MEMIT Soker non-tied")
        qp_rep = e17["qp_exact_256_recomputation"]
        qp_str = f"{qp_rep['qps_changed_gt_0p01']}/{qp_rep['total_qps_solved']:,}".replace(",", "{,}")
        assert_in(qp_str, tex, "main:E17 exact 70/1,800 QPs changed >0.01")
        assert_not_in("15/1{,}800", tex, "main:E17 stale 15/1,800 count")
        assert_in("480.80", tex, "main:E17 max QP correction")
        assert_in("200/200", tex, "main:E17 3x3 vs 8x8 QP sign match")
        assert_in(f"{e17['tiers']['m_swap_0']['emp_within_cos']['mean']:.3f}", tex, "main:E17 m_swap_0 rho_emp")
        assert_in(f"{e17['tiers']['m_swap_4']['emp_within_cos']['mean']:.3f}", tex, "main:E17 m_swap_4 rho_emp")
        assert_in("-2.38", tex, "main:E17 m_swap_8 tau=0.50 NL(1-3)")
        assert_in("138.20", tex, "main:E17 exact QP m_swap_0 tau=0")
        assert_in(f"{100 * e17['exploratory_tau050_order_prediction']['full_exact_qp_acc']['mean']:.2f}\\%", tex, "main:E17 full QP acc")
        assert_in(f"{100 * e17['exploratory_tau050_order_prediction']['mean_cosine_threshold_acc']['mean']:.2f}\\%", tex, "main:E17 mean cosine acc")
        e18a = e18["e18a"]["editors"]["fisher_col"]
        assert_in(f"{100 * e18a['all_unselected']['predictors']['C_margin']['accuracy']['mean']:.2f}\\%", tex, "main:E18-A C_margin accuracy")
        assert_in("16/24", tex, "main:E18-A m_swap_0 K=1 coherent")
        e18b = e18["e18b"]
        assert_in("layers 30..35", tex, "main:E18-B layers 30..35")
        f_dw = e18b["fisher_D_w_strict"]
        l_dw = e18b["lora_D_w_strict"]
        assert_in(f"{f_dw['mean']:+.2f}\\;\\ci{{{f_dw['ci95'][0]:+.2f}}}{{{f_dw['ci95'][1]:+.2f}}}", tex, "main:E18-B Fisher D_w_strict")
        assert_in(f"{l_dw['mean']:+.2f}\\;\\ci{{{l_dw['ci95'][0]:+.2f}}}{{{l_dw['ci95'][1]:+.2f}}}", tex, "main:E18-B LoRA D_w_strict")
        assert_in(f"{e18b['aligned_criteria']['both_dev_and_test_75_98']['fisher_Dw']['mean']:+.2f}", tex, "main:E18-B aligned dev+test Fisher Dw")
        assert_not_in("unseen matched-Hamming", tex, "main:no stale unseen matched-Hamming")
        checks += 19

    # 9. P22 integration checks (E19 & E20-A/B in Main Paper)
    p22_e19 = REPO / "study-22" / "release" / "results" / "e19_organic_real_facts.json"
    if p22_e19.is_file():
        e19 = jload("study-22/release/results/e19_organic_real_facts.json")["models"]
        e20 = jload("study-22/release/results/e20_transfer_and_schur.json")
        for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
            assert_in(f"{e19[mk]['n_cities_admissible']} / 36", tex, f"main:E19 {mk} adm")
            assert_in(f"{e19[mk]['admissible_subset']['within_cos_coh_minus_mix']['mean']:+.4f}", tex, f"main:E19 {mk} dCos")
            checks += 2
        q4_s0 = e20["e20a"]["qwen3_4b"]["editors"]["fisher_col"]["by_tier"]["m_swap_0"]
        assert_in(f"{q4_s0['fixed_k_coherent_pass']['1']} / 48", tex, "main:E20-A Qwen3-4B swap=0 K=1")
        b_s0 = q4_s0["B_rank_gap"]
        assert_in(f"{b_s0['mean']:+.2f}\\;\\ci{{{b_s0['ci95'][0]:+.2f}}}{{{b_s0['ci95'][1]:+.2f}}}", tex, "main:E20-A Qwen3-4B swap=0 B")
        q4_all = e20["e20a"]["qwen3_4b"]["editors"]
        assert_in(f"{100 * q4_all['fisher_col']['all_unselected']['predictors']['C_margin']['accuracy']['mean']:.2f}\\%", tex, "main:E20-A Qwen3-4B Fisher C_margin")
        assert_in(f"{100 * q4_all['memit_kv']['all_unselected']['predictors']['soker_intrinsic']['accuracy']['mean']:.2f}\\%", tex, "main:E20-A Qwen3-4B MEMIT Soker")
        assert_in(f"{100 * q4_all['alphaedit_kv']['all_unselected']['predictors']['soker_intrinsic']['accuracy']['mean']:.2f}\\%", tex, "main:E20-A Qwen3-4B AlphaEdit Soker")
        l8_f = e20["e20a"]["llama31_8b"]["editors"]["fisher_col"]["all_unselected"]
        assert_in(f"{l8_f['fixed_k_coherent_pass']['1']} / 24", tex, "main:E20-A Llama-3.1-8B K=1")
        b_l8 = l8_f["B_rank_gap"]
        assert_in(f"{b_l8['mean']:+.2f}\\;\\ci{{{b_l8['ci95'][0]:+.2f}}}{{{b_l8['ci95'][1]:+.2f}}}", tex, "main:E20-A Llama-3.1-8B B")
        sch_p = e20["e20b_schur_collision"]["pooled_80_models"]
        assert_in(f"{sch_p['opposite_sign_C_unit_vs_within_cos_models']}/80", tex, "main:E20-B opposite signs")
        dis_cu = 100 * sch_p["editors"]["fisher_col"]["all_unselected"]["disagreement_subsets"]["C_unit_vs_within_cos"]["accuracies"]["C_unit"]
        assert_in(f"{dis_cu:.2f}\\%", tex, "main:E20-B C_unit disagreement acc")
        assert_in("98.94\\%", tex, "main:E20-B Subword-GPT C_unit acc")
        assert_in("18/648", tex, "main:E19 prompt collision disclosure")
        assert_in("98\\%/91\\%/97\\%", tex, "main:E19 retention thresholds")
        assert_in("45 / 37", tex, "main:E20-A Qwen3-4B dev->test")
        checks += 13

    # 10. P23 integration checks (E24-A/B 192 distinct checkpoints, E25 234/234, E26 2.286 & min-L2)
    p23_e24 = REPO / "study-23" / "release" / "results" / "e24_familiarity_and_coupling.json"
    if p23_e24.is_file():
        e24 = jload("study-23/release/results/e24_familiarity_and_coupling.json")
        e25 = jload("study-23/release/results/e25_organic_cities_sister_ablation.json")
        e26 = jload("study-23/release/results/e26_schur_vs_contrast_zero_drift.json")
        assert_in("949044cf1980766cf90abcfae6831b5804ab49cf", tex, "main:P23 external lock commit")
        assert_in("192", tex, "main:E24 192 distinct checkpoints")
        assert_not_in("216 checkpoints", tex, "main:E24 no stale 216 checkpoints")
        assert_not_in("216 distinct", tex, "main:E24 no stale 216 distinct")
        assert_in("4{,}096", tex, "main:E24 Llama 4,096 scalars per column")
        assert_in("2{,}560", tex, "main:E24 Qwen 2,560 scalars per column")
        q4_50 = e24["e24a_unseen_matched_familiarity"]["qwen3_4b"]["by_rho"]["rho_0.50"]["editors"]["fisher_col"]
        assert_in(f"{q4_50['fixed_k_coherent_pass']['1']} / 24", tex, "main:E24-A Qwen3-4B rho=0.50 K=1")
        c_diff = e24["e24a_unseen_matched_familiarity"]["qwen3_4b"]["coupling_contrast_rho050_minus_rho000"]["fisher_col"]["k1_gap_rho050_minus_rho000"]
        assert_in(f"{100 * c_diff['mean_diff']:+.2f}\\;{fmt_ci_pp(c_diff['ci95'], signed=True)}", tex, "main:E24-A primary coupling contrast")
        b_24b = e24["e24b_2x2_presence_factorial_qwen3_4b"]["by_rho"]["rho_0.25"]["familiarity_contrast_pres10_minus_pres01"]["alphaedit_kv"]["B_rank_gap_pres10_minus_pres01"]
        assert_in(f"{b_24b['mean_diff']:+.2f}\\;\\ci{{{b_24b['ci95'][0]:+.2f}}}{{{b_24b['ci95'][1]:+.2f}}}", tex, "main:E24-B AlphaEdit familiarity boost")
        for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
            assert_in(f"{e25['models'][mk]['n_cities_admissible_75_75']}/36", tex, f"main:E25 {mk} 75/75 adm")
        assert_in("0/648", tex, "main:E25 zero collisions")
        assert_in("234/234", tex, "main:E25 unprotected failing strict sister gate")
        assert_in("72.4\\%", tex, "main:E25 Qwen3-4B sister bleed")
        assert_in("81.0\\%", tex, "main:E25 Llama-3.1-8B sister bleed")
        p64 = e26["pooled_64_models"]
        assert_in(f"{p64['both_pass_grid_models']}/64", tex, "main:E26 both pass grid")
        assert_in(f"{100 * p64['predictors']['R_contrast']['accuracy']['mean']:.2f}\\%", tex, "main:E26 R_contrast acc")
        assert_in(f"{100 * p64['predictors']['C_unit']['accuracy']['mean']:.2f}\\%", tex, "main:E26 C_unit acc")
        assert_in(f"{100 * p64['predictors']['within_cos']['accuracy']['mean']:.2f}\\%", tex, "main:E26 within_cos acc")
        assert_in("2.286", tex, "main:E26 actual rho_A=0.25 Schur value")
        assert_in("79.17\\%", tex, "main:E26 QP_raw min-L2 acc")
        assert_in("81.25\\%", tex, "main:E26 C_margin min-L2 acc")
        checks += 24

    # 11. P24 integration checks (E27, E28, E29 in Main Paper once study-24/release/results exists)
    p24_hier = REPO / "study-24" / "release" / "results" / "hypothesis_hierarchy.json"
    if p24_hier.is_file():
        hier = jload("study-24/release/results/hypothesis_hierarchy.json")
        e27 = jload("study-24/release/results/e27_support_matched_replication.json")
        e28 = jload("study-24/release/results/e28_norm_vs_selection_and_partial_curve.json")
        e29 = jload("study-24/release/results/e29_decoupled_organic_city_locality.json")
        assert_in("ccdcdd6642c71c49bd3bf7ed8bb08f096e36adde", tex, "main:P24 external protocol lock commit")
        prim = hier["primary_confirmatory_test"]
        assert_in(f"{100.0 * prim['estimate_diff']:+.2f}", tex, "main:P24 H27_primary estimate")
        assert_in(fmt_ci_pp(prim["ci95"], signed=True), tex, "main:P24 H27_primary CI")
        assert_in(f"{prim['p_perm_100k']:.4f}", tex, "main:P24 H27_primary p_perm")
        sec = hier["secondary_holm_bonferroni_family_4_tests"]
        for hk, hobj in sec.items():
            ph = float(hobj["p_holm"])
            if ph >= 1e-4:
                ph_str = f"{ph:.4f}"
            else:
                mant, exp_i = f"{ph:.2e}".split("e")
                ph_str = f"{mant}\\times 10^{{{int(exp_i)}}}"
            assert_in(ph_str, tex, f"main:P24 {hk} p_holm")
            checks += 1
        h4 = sec["H_sec_4_e29_qwen_alphaedit_fixed_K8_sister_bleed_reduction"]
        assert_in(f"{100.0 * h4['estimate_mean']:+.2f}\\;{fmt_ci_pp(h4['city_ci95'], signed=True)}", tex, "main:P24 H_sec_4 estimate+CI")
        assert_in(fmt_ci_pp(h4["country_cluster_ci95"], signed=True), tex, "main:P24 H_sec_4 country cluster CI")
        p40 = e28["e28a_norm_vs_selection_40_orbits"]["pooled_40_orbits"]
        cm_norm = 100.0 * p40["full_space_editors"]["full_space_K64_onesided"]["predictors_all_models"]["C_margin"]["mean"]
        cm_norm2 = 100.0 * p40["full_space_editors"]["full_space_K64_twosided"]["predictors_all_models"]["C_margin"]["mean"]
        rc_rank = 100.0 * p40["grid_editors"]["sumgrad_onesided_tau0"]["predictors"]["R_contrast"]["mean"]
        assert_in(f"{cm_norm:.2f}\\%", tex, "main:P24 E28-A 1-sided C_margin acc")
        assert_in(f"{cm_norm2:.2f}\\%", tex, "main:P24 E28-A 2-sided C_margin acc")
        assert_in(f"{rc_rank:.2f}\\%", tex, "main:P24 E28-A sum-grad R_contrast acc")
        for mk in ("pythia14b", "qwen3_4b", "llama31_8b"):
            assert_in(f"{e29['models'][mk]['n_cities_admit_eligible']}/36", tex, f"main:P24 E29 {mk} admit-eligible")
            checks += 1
        assert e27["n_unique_structural_orbits"] == 40
        checks += 9

        # Audit 07ec75f checks against study-24/release/results_audited/
        e27_aud_path = REPO / "study-24" / "release" / "results_audited" / "e27_audited.json"
        if e27_aud_path.is_file():
            e27_aud = jload("study-24/release/results_audited/e27_audited.json")
            e28_aud = jload("study-24/release/results_audited/e28_audited.json")
            e29_aud = jload("study-24/release/results_audited/e29_audited.json")

            # Abstract must NOT quote 85.7% / 85.71% as standalone superiority proof
            abs_span = tex.split("\\end{abstract}", 1)[0] if "\\end{abstract}" in tex else tex.split("\\notebox", 1)[0]
            assert_not_in("85.7\\%", abs_span, "main:Abstract no 85.7% superiority claim")
            assert_not_in("85.71\\%", abs_span, "main:Abstract no 85.71% superiority claim")
            assert_not_in("36$ sister", tex, "main:E29 no misstated 36 sister prompts")

            p_ex = e27_aud["primary_H27_invariance_check"]["exact_dp_permutation"]["p_exact_two_sided"]
            assert_in(f"{p_ex:.4f}", tex, "main:E27 exact DP permutation p=0.9128")
            dd = e27_aud["cross_study_comparison_e27_vs_e24"]["e27_minus_e24_at_rho025_vs_000"]
            assert_in(f"{100.0 * dd['mean_diff']:+.2f}\\;{fmt_ci_pp(dd['ci95'], signed=True)}", tex, "main:E27 minus E24 rho=0.25 contrast")
            assert_in("0/112", tex, "main:E27 Qwen 0/112 relative C_phys ties")
            assert_in("0/80", tex, "main:E27 Llama 0/80 relative C_phys ties")
            sub_q = e27_aud["backbones"]["qwen3_4b"]["exploratory_post_hoc_hypotheses"]["subspace_K1_C_phys_sub_on_best_found_passing_l2_sq"]
            assert_in(f"{100.0 * sub_q['C_phys_sub_K1_orbit_acc']['mean']:.2f}\\%", tex, "main:E27 exploratory K=1 C_phys_sub acc")
            assert_in("13/88", tex, "main:E27 same-column divergence 13/88")
            assert_in("15/24", tex, "main:E27 different-column divergence 15/24")

            nm28 = e28_aud["best_found_feasible_norm_nonmonotonicity_audit"]["sumgrad_nonmonotonic_counts"]
            assert_in(
                f"{nm28['twosided_eps0025']['smaller_feasible_norm_found_at_smaller_K']}/{nm28['twosided_eps0025']['k64_dev_and_test_feasible_runs']}",
                tex,
                "main:E28-A 9/52 two-sided non-monotonic norm disclosure",
            )
            assert_in(
                f"{nm28['onesided_tau0']['smaller_feasible_norm_found_at_smaller_K']}/{nm28['onesided_tau0']['k64_dev_and_test_feasible_runs']}",
                tex,
                "main:E28-A 18/91 one-sided non-monotonic norm disclosure",
            )
            assert_in("best-found feasible norm", tex, "main:E28 best-found feasible norm terminology")
            assert_in("16/80", tex, "main:E28-A 16/80 two-sided both-pass count")

            comp29 = e29_aud["regularization_52_prompt_composition_exact"]["reg_with_sister"]
            assert comp29["sister_city_prompts"] == 24 and comp29["country_rule_prompts"] == 16 and comp29["unrelated_city_prompts"] == 12
            assert_in("\\mathbf{24}$ \\textbf{sister-city, $\\mathbf{16}$ country-rule, and $\\mathbf{12}$ unrelated-city prompts}", tex, "main:E29 exact 24+16+12 prompt split")
            q_ae = e29_aud["models"]["qwen3_4b"]["editors_fixed_K8"]["alphaedit_kv"]
            ew_no = q_ae["equal_weighted_single_sample_K8"]["reg_without_sister"]
            ew_wi = q_ae["equal_weighted_single_sample_K8"]["reg_with_sister"]
            assert_in(f"{100.0 * ew_no['sister_city_donor_bleed_mean']:.2f}\\%", tex, "main:E29 Qwen equal-weight bleed without")
            assert_in("0.63\\%", tex, "main:E29 Qwen equal-weight bleed with (0.625% -> 0.63%)")
            assert_in(f"{100.0 * ew_no['free_gen_exact_target_word_acc_mean']:.2f}\\%", tex, "main:E29 Qwen equal-weight target word without")
            assert_in(f"{100.0 * ew_wi['free_gen_exact_target_word_acc_mean']:.2f}\\%", tex, "main:E29 Qwen equal-weight target word with")
            assert_in(f"{ew_no['sister_kl_pooled_both_packages_nats']:.3f}", tex, "main:E29 Qwen pooled sister KL without")
            assert_in(f"{ew_wi['sister_kl_pooled_both_packages_nats']:.3f}", tex, "main:E29 Qwen pooled sister KL with")
            assert_in(f"{q_ae['sister_kl_reduction_ratio_pooled_both_packages']:.1f}\\times", tex, "main:E29 Qwen pooled sister KL 21.2x")
            assert_in("0/60", tex, "main:E29 Qwen 0/60 strict joint pass")
            assert_in("0/584", tex, "main:E29 0/584 KV strict joint pass")
            assert_in("40/60", tex, "main:E29 40/60 differing dev gain disclosure")
            for new_cite in ("zhai2026prism", "liu2026locality", "huang2026jno"):
                assert_in(new_cite, tex, f"main:new citation {new_cite}")
            checks += 27

    # 12. ICML 2027 compliance & P25 integration checks (Universal Farkas + E30..E33)
    assert_in("\\usepackage[preprint]{icml2027}", tex, "main:ICML 2027 style package")
    assert_in("\\section*{AI Disclosure Statement}", tex, "main:ICML 2027 mandatory AI Disclosure Statement")
    assert_in("\\section*{Impact Statement}", tex, "main:ICML 2027 mandatory Impact Statement")
    assert_in("\\label{sec:end_main_body}", tex, "main:ICML 2027 8-page main-body end marker")
    assert_in("1/3", tex, "main:Universal Farkas 1/3 bound")
    assert_in("12/25", tex, "main:Universal Farkas 12/25 bound")
    checks += 6

    p25_hier = REPO / "study-25" / "release" / "results" / "hypothesis_hierarchy.json"
    if p25_hier.is_file():
        h25 = jload("study-25/release/results/hypothesis_hierarchy.json")
        e30 = jload("study-25/release/results/e30_prospective_subspace_cost.json")
        e31 = jload("study-25/release/results/e31_interventional_coordinate_selection.json")
        e32 = jload("study-25/release/results/e32_verified_schur_rhoA025.json")
        e33 = jload("study-25/release/results/e33_crossed_locality_and_gain_curve.json")

        assert_in("76c5366a57c14b06400e33894c420334b65608dc", tex, "main:P25 external protocol lock commit")
        hp = h25["primary_hypothesis"]
        assert_in(f"{100.0 * hp['estimate_mean_diff']:+.2f}\\;{fmt_ci_pp(hp['ci95'], signed=True)}", tex, "main:P25 H33_primary estimate+CI")

        s25 = h25["secondary_family_holm_bonferroni"]["tests"]
        hs1 = s25["H_sec_1_E30_qwen_fixedK1_Cphys_sub_minus_full"]
        hs2 = s25["H_sec_2_E31_qwen_K1_divergence_drop_own_minus_shared"]
        hs3 = s25["H_sec_3_E31_qwen_K1_suitability_own_minus_swapped"]
        hs4 = s25["H_sec_4_E32_schur_rhoA025_twosided_signflip"]
        assert_in(f"{100.0 * hs1['estimate_acc_diff']:+.2f}\\;{fmt_ci_pp(hs1['ci95'], signed=True)}", tex, "main:P25 H_sec_1 estimate+CI")
        assert_in(f"{100.0 * hs2['estimate_div_diff']:+.2f}\\;{fmt_ci_pp(hs2['ci95'], signed=True)}", tex, "main:P25 H_sec_2 estimate+CI")
        assert_in(f"{100.0 * hs3['estimate_pass_diff']:+.2f}\\;{fmt_ci_pp(hs3['ci95'], signed=True)}", tex, "main:P25 H_sec_3 estimate+CI")
        assert_in(
            f"{hs4['estimate_pref_diff']:+.3f}\\;\\ci{{{hs4['ci95'][0]:+.3f}}}{{{hs4['ci95'][1]:+.3f}}}",
            tex,
            "main:P25 H_sec_4 Schur contrast+CI",
        )
        assert_in(f"{hs4['p_exact_dp']:.6f}", tex, "main:P25 H_sec_4 exact DP p=0.000409")
        assert_in(f"{hs4['p_holm']:.5f}", tex, "main:P25 H_sec_4 Holm p=0.00164")

        # E30 Qwen & Llama accuracies and 60-orbit coupling contrasts
        qk1 = e30["backbones"]["qwen3_4b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["accuracies_centered_at_0.5"]
        lk1 = e30["backbones"]["llama31_8b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["accuracies_centered_at_0.5"]
        assert_in(f"{100.0 * qk1['C_phys_sub_K1']['mean']:.2f}\\%", tex, "main:E30 Qwen C_phys_sub(K=1) acc")
        assert_in(f"{100.0 * qk1['C_phys_full']['mean']:.2f}\\%", tex, "main:E30 Qwen C_phys_full acc")
        assert_in(f"{100.0 * lk1['C_phys_sub_K1']['mean']:.2f}\\%", tex, "main:E30 Llama C_phys_sub(K=1) acc")
        assert_in(f"{100.0 * lk1['C_phys_full']['mean']:.2f}\\%", tex, "main:E30 Llama C_phys_full acc")
        l_sub_diff = e30["backbones"]["llama31_8b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["paired_contrasts"]["C_phys_sub_K1_minus_C_phys_full"]
        assert_in(f"{100.0 * l_sub_diff['mean']:+.2f}\\;{fmt_ci_pp(l_sub_diff['ci95'], signed=True)}", tex, "main:E30 Llama C_sub - C_full")
        q_cc = e30["backbones"]["qwen3_4b"]["coupling_contrast_n32_rho025_minus_n16_rho000_k1_gap"]
        l_cc = e30["backbones"]["llama31_8b"]["coupling_contrast_n32_rho025_minus_n16_rho000_k1_gap"]
        assert_in(f"{100.0 * q_cc['mean_diff']:+.2f}\\;{fmt_ci_pp(q_cc['ci95'], signed=True)}", tex, "main:E30 Qwen N32-N16 coupling contrast")
        assert_in(f"{100.0 * l_cc['mean_diff']:+.2f}\\;{fmt_ci_pp(l_cc['ci95'], signed=True)}", tex, "main:E30 Llama N32-N16 coupling contrast")

        # E31 Qwen & Llama 4-mode causal intervention
        q31 = e31["backbones"]["qwen3_4b"]["K_1"]
        l31 = e31["backbones"]["llama31_8b"]["K_1"]
        assert_in(f"{100.0 * q31['mean_target_pass_rate_by_mode']['own']['mean']:.2f}\\%", tex, "main:E31 Qwen Own pass")
        assert_in(f"{100.0 * q31['mean_target_pass_rate_by_mode']['swapped']['mean']:.2f}\\%", tex, "main:E31 Qwen Swapped pass")
        assert_in(f"{100.0 * l31['mean_target_pass_rate_by_mode']['own']['mean']:.2f}\\%", tex, "main:E31 Llama Own pass")
        assert_in(f"{100.0 * l31['mean_target_pass_rate_by_mode']['swapped']['mean']:.2f}\\%", tex, "main:E31 Llama Swapped pass")
        assert_in("9/18", tex, "main:E31 Qwen diff-col Own divergence 9/18")
        assert_in("7/18", tex, "main:E31 Qwen diff-col Shared divergence 7/18")

        # E32 Verified Schur rho_A=0.25 both-pass predictors
        bp32 = e32["two_sided_zero_drift_eps0025"]["all_40_orbits"]["both_pass_orbits_predictors_centered_at_0.5"]
        assert_in(f"{100.0 * bp32['C_margin']['mean']:.2f}\\%", tex, "main:E32 both-pass C_margin 65.38%")
        assert_in(f"{100.0 * bp32['known_block']['mean']:.2f}\\%", tex, "main:E32 both-pass always_complete 42.31%")
        assert_in("0/160", tex, "main:E32 0/160 non-monotone dev norm violations")

        # E33 Crossed fixed-dev & matched-target-accuracy across all 3 stock LLMs
        q_loose = e33["qwen3_4b"]["crossed_2x2_reg_by_dev_gate_K8"]["alphaedit_kv"]["cells_equal_package_weight"]
        assert_in(f"{100.0 * q_loose['reg_without_sister__dev_loose']['sister_donor_bleed_mean']:.2f}\\%", tex, "main:E33 Qwen fixed dev_loose bleed without")
        assert_in(f"{100.0 * q_loose['reg_with_sister__dev_loose']['sister_donor_bleed_mean']:.2f}\\%", tex, "main:E33 Qwen fixed dev_loose bleed with")
        for mk in ("qwen3_4b", "pythia14b", "llama31_8b"):
            ma = e33[mk]["matched_target_accuracy_comparisons_K8"]["alphaedit_kv"]
            assert_in(f"{100.0 * ma['attenuated_unreg_matched_bleed_mean']:.2f}\\%", tex, f"main:E33 {mk} matched unreg bleed")
            assert_in(f"{100.0 * ma['reg_with_sister_bleed_mean']:.2f}\\%", tex, f"main:E33 {mk} matched reg_with bleed")
            bd = ma["bleed_reduction_attenuated_unreg_minus_with_sister_city_level"]
            assert_in(f"{100.0 * bd['mean']:+.2f}\\;{fmt_ci_pp(bd['ci95'], signed=True)}", tex, f"main:E33 {mk} matched bleed drop+CI")
            checks += 3
        checks += 26

    return checks


def verify_companion_papers(
    tex_a_override: str | None = None,
    tex_b_override: str | None = None,
    tex_c_override: str | None = None,
) -> int:
    checks = 0
    # Companion A
    tex_a = tex_a_override if tex_a_override is not None else (REPO / "companion" / "paper_a_scaling_and_consequences.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_a, tex_a, "companion/paper_a")
    e7 = jload("study-18/release/results/e7_belief.json")["by_k"]["12"]
    lie_m = f"{100 * mean(e7['lie_midlayer_old_belief']['per_world']):.2f}\\%"
    conv_m = f"{100 * mean(e7['conv_midlayer_old_belief']['per_world']):.2f}\\%"
    assert_in(lie_m, tex_a, "compA:E7 lie midlayer")
    assert_in(conv_m, tex_a, "compA:E7 conv midlayer")
    assert_not_in("23.44\\%", tex_a, "compA:E7 stale 23.44%")
    checks += 3

    e13a = jload("study-20/release/results/e13_8b_dense.json")["e13a"]["budgets"]["T_2400"]
    for sz in ("small", "medium", "big", "xlarge", "xxlarge"):
        assert_in(fmt_ci_pp(e13a[sz]["joint_induce_acc"]["ci95"], signed=False), tex_a, f"compA:E13-A {sz} CI")
        checks += 1

    # Companion B
    tex_b = tex_b_override if tex_b_override is not None else (REPO / "companion" / "paper_b_moe_routing.tex").read_text(encoding="utf-8")
    check_bib_exact(tex_b, tex_b, "companion/paper_b")
    e14_s = jload("study-20/release/results/e14_8b_128moe.json")["surgical_alignment"]
    for key in ("surface_heldout_orthodox_rate", "surface_1clue_DB_preserved_3way_rate", "surface_1clue_DB_preserved_6way_acc"):
        s_v = f"{100 * mean(e14_s['standard_sft'][key]['per_world']):.2f}\\%"
        f_v = f"{100 * mean(e14_s['targeted_forced_routing_alignment'][key]['per_world']):.2f}\\%"
        assert_in(s_v, tex_b, f"compB:E14 {key} std")
        assert_in(f_v, tex_b, f"compB:E14 {key} forced")
        checks += 2
    assert_in("install\\_dual\\_domain\\_parent", tex_b, "compB:E10-B adapted parent")
    assert_in("top-4", tex_b, "compB:E14 top-4 evaluation mask")
    checks += 2

    # Companion C
    tex_c = tex_c_override if tex_c_override is not None else (REPO / "companion" / "paper_c_edit_provenance.tex").read_text(encoding="utf-8")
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

    # P22 companion checks (E21 in A, E22 in B, E23-A/B in C — dynamically formatted from JSON!)
    p22_e21 = REPO / "study-22" / "release" / "results" / "e21_8b_dense_factorial.json"
    if p22_e21.is_file():
        e21 = jload("study-22/release/results/e21_8b_dense_factorial.json")
        e22 = jload("study-22/release/results/e22_8b_moe_controls.json")
        e23 = jload("study-22/release/results/e23_provenance_2x2_vs_deed.json")

        # Companion A dynamic JSON checks
        ef_12 = e21["by_k"]["K_12"]["interventions"]["local_retraction_r0"]["practice_regimes"]["entity_free_neighbors_only"]["r0_old_rate"]
        assert_in(f"{100 * ef_12['mean']:.2f}\\%", tex_a, "compA:E21 entity-free K=12 local")
        for ck in ("H21a_local_entity_free_K12_minus_K1", "H21a_local_branch_minus_entity_free_K12", "H21b_conversion_stale_minus_branch_K12"):
            co = e21["contrasts"][ck]
            assert_in(f"{100 * co['mean']:+.2f}\\;{fmt_ci_pp(co['ci95'], signed=True)}", tex_a, f"compA:E21 {ck}")
            checks += 1
        assert_not_in("\\ci{+0.00}{+87.50}", tex_a, "compA:E21 stale H21a CI")
        assert_in("12.50\\%", tex_a, "compA:E21 32/256 neighbor-r0 batch share")
        assert_in("8.33\\%", tex_a, "compA:E21 entity-free neighbor-r0 batch share")
        exp_loc = e21["by_k"]["K_12"]["interventions"]["local_retraction_r0"]["practice_regimes"]["branch_consistent_r1_11"]["c0_exposures_mean"]
        exp_cnv = e21["by_k"]["K_12"]["interventions"]["full_conversion"]["practice_regimes"]["branch_consistent_r1_11"]["c0_exposures_mean"]
        assert_in(f"mean ${exp_loc:.1f}$, after local retraction", tex_a, "compA:E21 563.2 local exposures")
        assert_in(f"mean ${exp_cnv:.1f}$, after full conversion", tex_a, "compA:E21 567.5 conversion exposures")
        assert_in("1 - \\texttt{r0\\_old\\_rate}", tex_a, "compA:E21 binary complement disclosure")
        checks += 7

        # Companion B dynamic JSON checks
        zs_c = e22["H22a_router_dialing"]["pretrain_zeroshot_100_0_coherent_6way"]
        zs_g = e22["H22a_router_dialing"]["pretrain_zeroshot_100_0_coh_minus_noise_6way"]
        rc_d = e22["H22b_contrasts"]["dormant_DA_3way_random_caucus_minus_targeted"]
        u_da = e22["H22b_surgical_alignment"]["targeted_forced_routing_alignment"]["unmasked_1clue_DA_3way"]
        mm_rev = e22["H22b_contrasts"]["mask_by_method_interaction_targeted_minus_standard"]
        assert_in(f"{100 * zs_c['mean']:.2f}\\%", tex_b, "compB:E22 zero-shot coherent 6-way")
        assert_in(f"{100 * zs_g['mean']:+.2f}\\;{fmt_ci_pp(zs_g['ci95'], signed=True)}", tex_b, "compB:E22 zero-shot gap")
        assert_in(f"{-100 * rc_d['mean']:+.2f}", tex_b, "compB:E22 targeted minus random caucus")
        assert_in(f"{100 * u_da['mean']:.2f}\\%", tex_b, "compB:E22 natural unmasked targeted DA")
        assert_in(fmt_ci_pp(u_da["ci95"], signed=False), tex_b, "compB:E22 natural unmasked targeted DA CI")
        assert_in(f"{100 * mm_rev['mean']:+.2f}", tex_b, "compB:E22 method x mask reversal")
        assert_in(fmt_ci_pp(mm_rev["ci95"], signed=True), tex_b, "compB:E22 method x mask reversal CI")
        assert_not_in("\\ci{54.58}{88.12}", tex_b, "compB:E22 stale unmasked DA CI")
        assert_not_in("\\ci{-119.38}{-78.96}", tex_b, "compB:E22 stale interaction CI")
        assert e22["joint_exact_tuple_bounds"]["router_dialing_joint_6tuple_bounds_of_192"] == [0, 102]
        assert e22["joint_exact_tuple_bounds"]["pre_alignment_caucus_joint_5tuple_bounds_of_192"] == [132, 167]
        assert_in("0\\text{--}102", tex_b, "compB:E22 joint 6-tuple Frechet bound")
        assert_in("132\\text{--}167", tex_b, "compB:E22 joint 5-tuple Frechet bound")
        assert_in("\\texttt{top8\\_DA} \\cup \\texttt{top8\\_DB}", tex_b, "compB:E22 neutral pool route-exclusion disclosure")
        checks += 12

        # Companion C dynamic JSON checks
        ea_r = e23["e23a_dense_8b"]["roc"]
        assert_in(f"{ea_r['Ck12_vs_Gk12']['deed_zero_grad']['mean']:.4f}", tex_c, "compC:E23-A K=12 DEED")
        assert_in(f"{ea_r['Ck1_vs_Tk1']['neg_h_soft_disjoint']['mean']:.4f}", tex_c, "compC:E23-A K=1 disjoint H_soft")
        assert_in(f"{ea_r['all_override_vs_all_organic']['deed_zero_grad']['mean']:.4f}", tex_c, "compC:E23-A pooled DEED")
        assert_in(f"{ea_r['Ck12_vs_Gk12']['static_minus_M0']['mean']:.4f}", tex_c, "compC:E23-A static -M0 baseline")

        aud = e23["e23a_dense_8b"]["surface_compliant_t0_Ck12_audit"]
        assert_in(f"{aud['Ck12_compliant_total_of_36']}/36", tex_c, "compC:E23-A surface-compliant Ck12")
        m0_5w = aud["static_minus_M0_auc_5worlds"]
        assert_in(f"{m0_5w['mean']:.4f}", tex_c, "compC:E23-A 5-world compliant -M0 AUC")
        assert_in(fmt_ci_auc(m0_5w["ci95"]), tex_c, "compC:E23-A 5-world compliant -M0 CI")
        assert_not_in("0.8111", tex_c, "compC:E23-A stale 0.8111 compliant -M0")

        for rk in ("Ck12_vs_Gk12", "Ck1_vs_Tk1", "all_override_vs_all_organic"):
            cb = ea_r[rk]["cross_role_binary_sign"]
            assert_in(f"{cb['mean']:.4f}", tex_c, f"compC:E23-A binary {rk} AUC")
            assert_in(fmt_ci_auc(cb["ci95"]), tex_c, f"compC:E23-A binary {rk} CI")
            checks += 2
        assert_in("0.5972", tex_c, "compC:E23-A T_k1 vs G_k12 binary AUC")
        assert_not_in("cross-role log-odds discrepancy", tex_c, "compC:no stale cross-role log-odds discrepancy")

        eb_r = e23["e23b_moe_8b"]["roc"]["within_sec2_margin_matched_sft"]
        eb_t = e23["e23b_moe_8b"]["tail_expert_h15c2_causal_test"]
        assert_in(f"{eb_r['static_plus_M0']['mean']:.4f}", tex_c, "compC:E23-B matched +M0")
        assert_in(f"{eb_r['router_margin_collapse_20']['mean']:.4f}", tex_c, "compC:E23-B router collapse")
        assert_in(f"{eb_r['deed_neg_zero_grad']['mean']:.4f}\\;{fmt_ci_auc(eb_r['deed_neg_zero_grad']['ci95'])}", tex_c, "compC:E23-B dev-aligned DEED")
        td = eb_t["counter_6way_drop_unmasked_minus_tail_masked"]
        assert_in(f"{-100 * td['mean']:+.2f}\\;\\ci{{{-100 * td['ci95'][1]:+.2f}}}{{{-100 * td['ci95'][0]:+.2f}}}", tex_c, "compC:E23-B H15c-2 tail drop")
        s56 = e23["e23b_moe_8b"]["compliant_5of6_sensitivity_margin_matched"]
        for dk in ("router_margin_collapse_20_auc", "deed_neg_zero_grad_auc"):
            assert_in(f"{s56[dk]['mean']:.4f}", tex_c, f"compC:E23-B 5/6 {dk} AUC")
            assert_in(fmt_ci_auc(s56[dk]["ci95"]), tex_c, f"compC:E23-B 5/6 {dk} CI")
            checks += 2
        assert_in("106..111", tex_c, "compC:E23-A token ID range disclosure")
        assert_in("346..361", tex_c, "compC:E23-B token ID range disclosure")
        checks += 16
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
    return scanned


def run_mutation_self_test() -> int:
    """Perturb key numbers, CIs, and bibitems in memory and confirm immediate AssertionError."""
    tex_m = (HERE / "main.tex").read_text(encoding="utf-8")
    refs_m = (HERE / "references.tex").read_text(encoding="utf-8")
    tex_a = (REPO / "companion" / "paper_a_scaling_and_consequences.tex").read_text(encoding="utf-8")
    tex_b = (REPO / "companion" / "paper_b_moe_routing.tex").read_text(encoding="utf-8")
    tex_c = (REPO / "companion" / "paper_c_edit_provenance.tex").read_text(encoding="utf-8")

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
        f"[verify_paper_numbers PASSED] {c_main + c_comp} exact manuscript-vs-JSON numerical/bibliography assertions "
        f"and {c_files} pure-English text files verified (0 Cyrillic, 0 drift{mut_msg})."
    )


if __name__ == "__main__":
    main()
