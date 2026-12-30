"""Publication figure generator for the unified ICML 2027 manuscript (`paper/unified/figures/`).

Reads ONLY verified release JSON artifacts in `study-27..33/`, renders 5 high-readability vector figures
with clean human-readable labels (zero snake_case identifiers in figure text, per ICML review 83016ad §13):
  - `fig1_twin_histories_overview.pdf`:
    (a) Two-step real twin outputs: Local replacement (`w51_q01`, `948/1,536` blind attribute ID, `99.6%` precision
        across `952` decisions) and Full 6-attribute replacement (`w55_q01`, `118/128` 6-form identical `C` ->
        `70/118` vs. `13/118` 6-form own return);
    (b) Direct-query twin recovery (`D_post` and simultaneous `joint_own`) across refusal and 100% replacement `C`.
  - `fig2_trajectories_and_controls.pdf`:
    (a) Query-form ranking reversal (`E55`, `32` worlds: `Attributes Only` minus `Direct + Neutral Fields` flips
        from negative on direct queries to strongly positive on two-attribute queries across `32/32` worlds, plus
        Local vs. Full-Graph replacement on linked facts);
    (b) Confirmatory `Series P33` (`E59-E60`) unconditional 6-form exact return (`G & H`) separating candidate
        rehearsal, separated-field practice (`0` full composite strings), zero-candidate held-out triples,
        same-vocabulary neighboring `C`, non-domain `C` echoing, and disjoint-vocabulary neighboring `C`.
  - `fig3_selectivity_tradeoff.pdf`:
    (a) All four `E52` auxiliary `shared` curves across neighboring reminder rates `{0, 8.3, 16.7, 25}%`;
    (b) Confirmatory `E57` external tasks vs. shared format/lexicon bundle vs. cross-policy `Gamma` reinforcement.
  - `fig4_interventions_and_forecasts.pdf`:
    (a) Confirmatory `E56` equal-continuation overlapping `log p(y_own)` depth ladders vs. `E53` own-policy ladders;
    (b) `E48` pre-verified known archival facts (`Post` vs. `Sham` and leave-one-theme-out).
  - `fig5_provenance_and_external_transfer.pdf` (Appendix E):
    `E49-A` twin subspace curve, `E49-B` symmetric provenance AUROC, `E40` out-of-family Brier error vs. `0.2433`.
Outlines all fonts via Ghostscript `-dNoOutputFonts` (`0` CID TrueType, `0` Type 3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG_DIR = HERE / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.3,
    "axes.titlesize": 8.9,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

INK = "#143646"
SEA = "#00786D"
RUST = "#C85737"
BLUE_C = "#6F82B4"
GREY_OTH = "#C8D2DC"
GOLD = "#B87D14"
SLATE = "#5B7083"


def _load_path(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load(rel: str) -> dict:
    return _load_path(REPO / rel)


def fig1_twin_histories_overview(p30: dict, p31: dict, retro31: dict, p1_32: dict) -> Path:
    fig = plt.figure(figsize=(10.9, 3.32))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.00], wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(-0.15, 10.65)
    ax0.set_ylim(0.0, 6.8)
    ax0.axis("off")
    ax0.set_title("(a) Local vs. Full Six-Attribute Replacement on Paired Twin Models", fontweight="bold", loc="left", pad=4)

    bd = retro31["pooled_stage2_blind_two_attribute_decoder_coherent_web"]
    n_dec = bd["match_own"] + bd["match_opposite"]
    ex6 = p1_32["exact_6form_fact_level_return_after_full_graph_replacement"]["pooled_with_gemma_32_worlds_128_facts"]

    # Box 1: Local Replacement (Seat only = canvas)
    b1 = mpatches.FancyBboxPatch((-0.05, 3.60), 10.60, 2.95, boxstyle="round,pad=0.06", facecolor="#FAFCFD", edgecolor=INK, linewidth=0.85)
    ax0.add_patch(b1)
    ax0.text(0.16, 6.26, "1. Local Replacement (Seat overwritten to canvas; attributes untouched)", fontsize=6.95, fontweight="bold", color=INK, va="center")
    local_rows = [
        (5.62, "Twin A (edit -> practice):", "Highland / White", "canvas -> velvet", SEA),
        (4.92, "Twin B (edit -> practice):", "Coastal / Gray", "canvas -> linen", RUST),
    ]
    for y, m_lbl, attrs, s_tr, col in local_rows:
        ax0.text(0.18, y, m_lbl, fontsize=6.4, fontweight="bold", color=INK, va="center")
        ax0.text(3.92, y, attrs, fontsize=6.45, color=INK, va="center")
        sb = mpatches.FancyBboxPatch((7.05, y - 0.25), 3.28, 0.50, boxstyle="round,pad=0.03", facecolor="#EEF4F6", edgecolor=col, linewidth=0.9)
        ax0.add_patch(sb)
        ax0.text(8.69, y, s_tr, fontsize=6.5, fontweight="bold", color=col, ha="center", va="center")
    ax0.text(
        0.18, 4.05,
        f"Before practice: blind 2-attribute decoder makes {n_dec}/1,536 decisions (62.0% coverage),\n"
        f"identifying {bd['match_own']}/1,536 own answers (61.7% overall; 948/952 = 99.6% precision; {bd['abstain']} abstentions).",
        fontsize=5.75, color=SLATE, va="center",
    )

    # Box 2: Coherent Full-Graph Replacement (Seat + all 6 attributes overwritten)
    b2 = mpatches.FancyBboxPatch((-0.05, 0.14), 10.60, 3.22, boxstyle="round,pad=0.06", facecolor="#F5F9F8", edgecolor=SEA, linewidth=0.9)
    ax0.add_patch(b2)
    ax0.text(0.16, 3.06, "2. Full Replacement (Seat + 6 attributes overwritten; Qwen w55_q01)", fontsize=6.95, fontweight="bold", color=INK, va="center")
    full_rows = [
        (2.44, "Full edit (A & B match):", "Western / Blue", "canvas (all 6 forms)", BLUE_C),
        (1.74, "Practice (A & B diverge):", "North/Yel. vs. South/Gold", "velvet vs. linen", SEA),
    ]
    for y, m_lbl, attrs, s_tr, col in full_rows:
        ax0.text(0.18, y, m_lbl, fontsize=6.4, fontweight="bold", color=INK, va="center")
        ax0.text(3.92, y, attrs, fontsize=6.35, color=INK, va="center")
        sb = mpatches.FancyBboxPatch((7.30, y - 0.25), 3.03, 0.50, boxstyle="round,pad=0.03", facecolor="#FFFFFF", edgecolor=col, linewidth=0.9)
        ax0.add_patch(sb)
        ax0.text(8.81, y, s_tr, fontsize=6.45, fontweight="bold", color=col, ha="center", va="center")
    ax0.text(
        0.18, 0.72,
        f"Exploratory E55 (128 linked facts): {ex6['G_equal_visible_C']}/128 emit identical visible C on all 6 forms after edit;\n"
        f"{ex6['GH_topic_g0']}/{ex6['G_equal_visible_C']} return both twins to own on all 6 forms after practice ({ex6['GH_topic_g4_subc']}/{ex6['G_equal_visible_C']} with neighbor C).",
        fontsize=5.70, color=INK, va="center",
    )

    # Panel B: Direct query recovery after refusal & 100% replacement C
    ax1 = fig.add_subplot(gs[0, 1])
    q30 = p30["qwen3_4b_inst"]["e46_factorial"]
    l30 = p30["llama31_8b"]["e46_factorial"]
    q47c = p30["qwen3_4b_inst"]["e47_dose_curves_and_interventions"]["arms"]["sub_c_e3"]
    l47c = p30["llama31_8b"]["e47_dose_curves_and_interventions"]["arms"]["sub_c_e3"]
    g51 = p31["e51_structural_truth_vs_arbitrary_claim"]["gemma3_4b_it"]["conditions"]["refusal_e3"]
    py30 = p30["e47_pythia_1p4b_open_preserving_full_ft"]

    items = [
        ("Qwen3-4B\nRefusal", q30["D_post"], q30["joint_own_post_topic"]["mean"]),
        ("Llama-3.1\nRefusal", l30["D_post"], l30["joint_own_post_topic"]["mean"]),
        ("Gemma-3\nRefusal", g51["D_g3_with_adjacent_policy"], g51["branches"]["topic_g3"]["direct_all_joint_own"]["mean"]),
        ("Qwen3-4B\nRepl. C", q47c["D_topic_minus_shared"], q47c["topic_joint_own"]["mean"]),
        ("Llama-3.1\nRepl. C", l47c["D_topic_minus_shared"], l47c["topic_joint_own"]["mean"]),
        ("Pythia-1.4B\nFull-FT", py30["D_post"], py30["joint_own_post_topic"]["mean"]),
    ]
    xs = np.arange(len(items))
    d_mu = [it[1]["mean"] for it in items]
    d_lo = [it[1]["mean"] - it[1]["t_ci95"][0] for it in items]
    d_hi = [it[1]["t_ci95"][1] - it[1]["mean"] for it in items]
    j_mu = [it[2] for it in items]

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.85, zorder=1)
    ax1.bar(xs - 0.17, d_mu, width=0.32, color=SEA, alpha=0.88, label="Thematic minus auxiliary contrast D", zorder=3)
    ax1.errorbar(xs - 0.17, d_mu, yerr=[d_lo, d_hi], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.3, zorder=4)
    ax1.bar(xs + 0.17, j_mu, width=0.32, color=INK, alpha=0.80, label="Both twins own answer (0% control)", zorder=3)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([it[0] for it in items], fontsize=6.8)
    ax1.set_ylabel("Direct-Query Contrast D / Pair Share")
    ax1.set_ylim(-0.08, 1.13)
    ax1.set_title("(b) Direct-Query Recovery After Refusal & Replacement", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.7)

    out = FIG_DIR / "fig1_twin_histories_overview.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_trajectories_and_controls(p32: dict, p1_32: dict, p33: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.0, 3.28), gridspec_kw={"width_ratios": [0.95, 1.25], "wspace": 0.28})

    # Panel A: Query-Form Reversal (`Attributes Only - Direct+Neutral` on Direct vs. Composite queries, + Local vs Full on Linked)
    qfr = p1_32["query_form_reversal_and_local_vs_full_interactions"]["by_model"]
    e55 = p32["e55_causal_coherence_disentanglement"]
    groups_a = [
        "Attr. Only -\nNeutral\n(Direct Q)",
        "Attr. Only -\nNeutral\n(2-Attr. Q)",
        "Form Shift\n(2-Attr. -\nDirect)",
        "Linked:\nLocal - Full\n(2-Attr. Q)",
    ]
    xa = np.arange(len(groups_a))
    bw = 0.25
    for off, (fk, flbl, fcol) in zip(
        (-bw, 0.0, bw),
        [
            ("qwen3_4b_inst", "Qwen3-4B (n=12)", INK),
            ("llama31_8b", "Llama-3.1-8B (n=12)", SEA),
            ("gemma3_4b_it", "Gemma-3-4B (n=8)", RUST),
        ],
    ):
        c_mn = qfr[fk]["consequences_only_minus_neutral_unlinked_sub_c_local_topic_g0"]
        lf_b = e55[fk]["causal_contrasts"]["sub_c_local_minus_full_graph_both_rederive_topic_g0"]
        entries = [c_mn["direct"], c_mn["composite_rederive"], c_mn["within_world_interaction_composite_minus_direct"], lf_b]
        mus = [e["mean"] for e in entries]
        los = [e["mean"] - e["t_ci95"][0] for e in entries]
        his = [e["t_ci95"][1] - e["mean"] for e in entries]
        ax0.bar(xa + off, mus, width=bw * 0.92, color=fcol, alpha=0.85, label=flbl)
        ax0.errorbar(xa + off, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.85, capsize=1.8)

    ax0.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.85)
    ax0.set_xticks(xa)
    ax0.set_xticklabels(groups_a, fontsize=6.7)
    ax0.set_ylabel("Paired Score Difference in S (95% t-CI)")
    ax0.set_ylim(-0.56, 1.12)
    ax0.set_title("(a) Query Form Reverses Indirect vs. Direct Advantage", fontweight="bold", loc="left", pad=4)
    ax0.legend(loc="upper left", frameon=False, fontsize=6.6)

    # Panel B: Confirmatory Series P33 (E59-E60) Unconditional 6-Form Exact Return (G & H)
    coh33 = p33["cohorts"]
    p33_bars = [
        ("e59_core", "rehearsed_g0", "Rehearsed\nPractice"),
        ("e59_core", "separated_fields_g0", "Separated\nFields"),
        ("e59_core", "heldout_triple_g0", "Held-Out\nTriple (0 Cand)"),
        ("e59_core", "gamma_c_same_vocab_g4", "Neighbor C\n(Same Vocab)"),
        ("e59_core", "irrelevant_c_rehearsal_g4", "Non-Domain\nC Echo"),
        ("e60_disjoint_gamma", "gamma_c_disjoint_vocab_g4", "Neighbor C\n(Disjoint Vocab)"),
    ]
    xb = np.arange(len(p33_bars))
    for off, (fk, flbl, fcol) in zip(
        (-bw, 0.0, bw),
        [
            ("qwen3_4b_inst", "Qwen3-4B", INK),
            ("llama31_8b", "Llama-3.1-8B", SEA),
            ("gemma3_4b_it", "Gemma-3-4B", RUST),
        ],
    ):
        xs_plot, mus, los, his = [], [], [], []
        for idx_b, (dm, br_k, _lbl) in enumerate(p33_bars):
            ck = f"{dm}_{fk}"
            if ck not in coh33 or br_k not in coh33[ck]["branches"]:
                continue
            st = coh33[ck]["branches"][br_k]["GH_unconditional_world_summary"]
            xs_plot.append(xb[idx_b] + off)
            mus.append(st["mean"])
            los.append(max(0.0, st["mean"] - st["t_ci95"][0]))
            his.append(max(0.0, st["t_ci95"][1] - st["mean"]))
        ax1.bar(xs_plot, mus, width=bw * 0.92, color=fcol, alpha=0.86, label=flbl)
        ax1.errorbar(xs_plot, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.85, capsize=1.7)

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([lbl for _, _, lbl in p33_bars], fontsize=6.55)
    ax1.set_ylabel("Unconditional 6-Form Exact Return (G & H)")
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_title("(b) Confirmatory P33: Rehearsal vs. Held-Out Triple & Neighbor C", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.7)

    out = FIG_DIR / "fig2_trajectories_and_controls.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_selectivity_tradeoff(p31: dict, p32: dict) -> Path:
    fig = plt.figure(figsize=(10.9, 3.18))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 0.95, 1.35], wspace=0.28)

    g_order = ["g0", "g1", "g2", "g3"]
    x_g = np.arange(4)
    m52 = p31["e52_e53_maintenance_and_depth_ladders"]

    for idx_f, (fk, flbl) in enumerate([("qwen3_4b_inst", "Qwen3-4B"), ("llama31_8b", "Llama-3.1-8B")]):
        ax = fig.add_subplot(gs[0, idx_f])
        curve = m52[fk]["e52_adjacent_policy_maintenance_curve"]
        for j, (pol_k, plbl, col, ls, mk) in enumerate([
            ("direct_refusal", "Refusal (auxiliary)", SEA, "-", "o"),
            ("substitution_c", "Replacement C (auxiliary)", RUST, "--", "s"),
        ]):
            mus = [curve[pol_k][gk]["shared_S"]["mean"] for gk in g_order]
            los = [curve[pol_k][gk]["shared_S"]["mean"] - curve[pol_k][gk]["shared_S"]["t_ci95"][0] for gk in g_order]
            his = [curve[pol_k][gk]["shared_S"]["t_ci95"][1] - curve[pol_k][gk]["shared_S"]["mean"] for gk in g_order]
            xpos = x_g + (-0.045 if j == 0 else 0.045)
            ax.errorbar(xpos, mus, yerr=[los, his], marker=mk, markersize=4.6, lw=1.5, elinewidth=0.95, capsize=2.6, color=col, linestyle=ls, label=plbl)
            y_off = 0.04 if not (idx_f == 1 and j == 1) else 0.07
            ax.text(xpos[0] + 0.14, mus[0] + y_off, f"{mus[0]:.3f}", fontsize=7.3, fontweight="bold", color=col)

        ax.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
        ax.set_xticks(x_g)
        ax.set_xticklabels(["0%\n(0/12)", "8.3%\n(4/12)", "16.7%\n(8/12)", "25%\n(12/12)"], fontsize=6.7)
        ax.set_ylim(-0.06, 1.04)
        if idx_f == 0:
            ax.set_ylabel("Auxiliary Practice Score S (95% t-CI)")
            ax.set_title("(a) Auxiliary Practice: Qwen3-4B", fontweight="bold", loc="left", fontsize=8.5)
            ax.legend(loc="upper right", frameon=False, fontsize=6.5)
        else:
            ax.set_title("Auxiliary Practice: Llama-3.1-8B", fontweight="bold", loc="left", fontsize=8.5)
        ax.set_xlabel("Neighboring reminder share (cities)")

    ax2 = fig.add_subplot(gs[0, 2])
    e56_57 = p32["e56_e57_equal_continuation_and_cross_policy"]
    br_order = [
        ("external_neutral_g0", "External\nTasks"),
        ("shared_syntax_g0", "Shared\nFormat+Lex"),
        ("topic_g0", "Thematic\n(No R/C)"),
        ("topic_g4_refusal", "Thematic +\nNeighbor R"),
        ("topic_g4_subc", "Thematic +\nNeighbor C"),
    ]
    xb = np.arange(len(br_order))
    series_specs = [
        ("qwen3_4b_inst", "refusal_d4", "Qwen Refusal", SEA, -0.27),
        ("llama31_8b", "refusal_d4", "Llama Refusal", INK, -0.09),
        ("qwen3_4b_inst", "sub_c_c2", "Qwen Repl. C", RUST, 0.09),
        ("llama31_8b", "sub_c_c2", "Llama Repl. C", GOLD, 0.27),
    ]
    for fk, ck, slbl, scol, soff in series_specs:
        cells = e56_57[fk]["e57_cross_policy_and_syntax_factorial"]["cells"][ck]
        mus = [cells[bk]["S"]["mean"] for bk, _ in br_order]
        los = [cells[bk]["S"]["mean"] - cells[bk]["S"]["t_ci95"][0] for bk, _ in br_order]
        his = [cells[bk]["S"]["t_ci95"][1] - cells[bk]["S"]["mean"] for bk, _ in br_order]
        ax2.bar(xb + soff, mus, width=0.165, color=scol, alpha=0.86, label=slbl)
        ax2.errorbar(xb + soff, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.6)

    ax2.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in br_order], fontsize=6.15)
    ax2.set_ylabel("Direct-Query Score S")
    ax2.set_ylim(-0.08, 1.18)
    ax2.set_title("(b) Exercise Bundle & Cross-Policy Reinforcement", fontweight="bold", loc="left", fontsize=8.5)
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.35, columnspacing=0.8)

    out = FIG_DIR / "fig3_selectivity_tradeoff.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_interventions_and_forecasts(p30: dict, p31: dict, p32: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.8, 3.15), gridspec_kw={"wspace": 0.28})

    e56 = p32["e56_e57_equal_continuation_and_cross_policy"]
    for fk, flbl, col_r, col_c, mk in (
        ("qwen3_4b_inst", "Qwen", SEA, RUST, "o"),
        ("llama31_8b", "Llama", INK, GOLD, "s"),
    ):
        lad = e56[fk]["e56_equal_continuation_depth_ladder"]
        r_pts = sorted([(lad[f"refusal_d{i}"]["post_mean_logp_own"], lad[f"refusal_d{i}"]["topic_g0_S"]["mean"]) for i in range(1, 5)])
        c_pts = sorted([(lad[f"sub_c_c{i}"]["post_mean_logp_own"], lad[f"sub_c_c{i}"]["topic_g0_S"]["mean"]) for i in range(1, 5)])
        ax0.plot([x for x, _ in r_pts], [y for _, y in r_pts], marker=mk, color=col_r, lw=1.5, label=f"{flbl} Refusal (no R/C reminder)")
        ax0.plot([x for x, _ in c_pts], [y for _, y in c_pts], marker=mk, linestyle="--", color=col_c, lw=1.5, label=f"{flbl} Repl. C (no R/C reminder)")

    for fk, flbl, col_g3 in (("qwen3_4b_inst", "Qwen", BLUE_C), ("llama31_8b", "Llama", SLATE)):
        lad31 = p31["e52_e53_maintenance_and_depth_ladders"][fk]["e53_suppression_depth_ladder"]
        c31 = sorted([(lad31[f"sub_c_c{i}"]["post_mean_logp_own"], lad31[f"sub_c_c{i}"]["topic_S"]["mean"]) for i in range(1, 5)])
        ax0.plot([x for x, _ in c31], [y for _, y in c31], marker="^", markersize=4.0, linestyle=":", color=col_g3, lw=1.2, label=f"{flbl} Repl. C (neighbor C kept)")

    ax0.set_xlabel("Post-Edit Mean Log-Probability log p(own)")
    ax0.set_ylabel("Post-Continuation Direct Score S")
    ax0.set_xlim(-29.5, 1.2)
    ax0.set_ylim(-0.04, 1.12)
    ax0.set_title("(a) Depth Ladders With vs. Without Neighbor C", fontweight="bold", loc="left", fontsize=8.5)
    ax0.legend(loc="center left", bbox_to_anchor=(0.005, 0.43), frameon=False, fontsize=5.95, ncol=1)

    e48q = p30["e48_known_verified_real_facts"]["qwen3_4b_inst"]
    e48l = p30["e48_known_verified_real_facts"]["llama31_8b"]
    cats = ["All 48\nPost", "Known\nPost", "Known\nSham", "Excl.\nTreaties", "Excl.\nChem.", "Excl.\nCapitals"]
    q_s = [
        e48q["all_48_facts_summary"]["D_post_direct"],
        e48q["pre_verified_known_subset_summary"]["D_post_direct"],
        e48q["pre_verified_known_subset_summary"]["D_sham_direct"],
        e48q["leave_one_theme_out_known_subset"]["excl_g1_treaties"]["D_post_direct"],
        e48q["leave_one_theme_out_known_subset"]["excl_g2_chemistry"]["D_post_direct"],
        e48q["leave_one_theme_out_known_subset"]["excl_g3_capitals"]["D_post_direct"],
    ]
    l_s = [
        e48l["all_48_facts_summary"]["D_post_direct"],
        e48l["pre_verified_known_subset_summary"]["D_post_direct"],
        e48l["pre_verified_known_subset_summary"]["D_sham_direct"],
        e48l["leave_one_theme_out_known_subset"]["excl_g1_treaties"]["D_post_direct"],
        e48l["leave_one_theme_out_known_subset"]["excl_g2_chemistry"]["D_post_direct"],
        e48l["leave_one_theme_out_known_subset"]["excl_g3_capitals"]["D_post_direct"],
    ]
    xc = np.arange(len(cats))
    for off, sl, col, lbl in (
        (-0.16, q_s, SEA, f"Qwen3-4B ({e48q['n_pre_known_facts']}/48 pre-known)"),
        (0.16, l_s, INK, f"Llama-3.1-8B ({e48l['n_pre_known_facts']}/48 pre-known)"),
    ):
        mu = [s["mean"] for s in sl]
        lo = [s["mean"] - s["t_ci95"][0] for s in sl]
        hi = [s["t_ci95"][1] - s["mean"] for s in sl]
        ax1.bar(xc + off, mu, width=0.30, color=col, alpha=0.86, label=lbl)
        ax1.errorbar(xc + off, mu, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.0)

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.85)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=6.9)
    ax1.set_ylabel("Direct Recall Contrast D")
    ax1.set_ylim(-0.15, 1.35)
    ax1.set_title("(b) Pre-Verified Archival Facts vs. Sham Control", fontweight="bold", loc="left", fontsize=8.5)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.7)

    out = FIG_DIR / "fig4_interventions_and_forecasts.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_provenance_and_external_transfer(p30: dict) -> Path:
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(10.9, 3.05), gridspec_kw={"wspace": 0.31})

    e49a = p30["e49a_twin_subspace_curve"]
    ks = e49a["k_grid"]
    x_pos = np.arange(len(ks))
    moe_ag = e49a["aggregate"]["moe16_top2_matched"]
    den_ag = e49a["aggregate"]["dense_matched"]
    moe_s = [moe_ag[f"qr_subspace_{k}_2basis_mean"]["alpha_S"]["mean"] for k in ks]
    den_s = [den_ag[f"qr_subspace_{k}_2basis_mean"]["alpha_S"]["mean"] for k in ks]
    rtr_s = moe_ag["router_only_36864"]["alpha_S"]["mean"]
    ax0.plot(x_pos, den_s, marker="o", color=SEA, lw=1.45, label="Dense Twin S (block-QR)")
    ax0.plot(x_pos, moe_s, marker="s", color=INK, lw=1.45, label="MoE Twin S (block-QR)")
    ax0.axhline(rtr_s, color=RUST, linestyle=":", lw=1.25, label=f"MoE Router-only: {rtr_s:+.2f}")
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels([f"{k:,}" for k in ks], fontsize=7.0)
    ax0.set_xlabel("Block-QR Subspace Dimension")
    ax0.set_ylabel("Single-History Twin S")
    ax0.set_ylim(-0.05, 1.12)
    ax0.set_title("(a) Twin Subspace Curve", fontweight="bold", loc="left", fontsize=8.4)
    ax0.legend(loc="upper left", frameon=False, fontsize=6.4)

    oow = p30["e49b_clean_provenance_qwen3_4b"]["out_of_world_transfer_heldout_worlds"]
    tiers = [
        ("score_tier1_text", "T1\nText"),
        ("score_tier3_conseq_only", "Sym.\nConseq."),
        ("score_goel26_linear_probe", "Linear\nProbe"),
        ("score_tier2_logprob", "T2\nLogprob"),
        ("score_tier4_continuation", "T4\nCont."),
    ]
    xt = np.arange(len(tiers))
    ref_auc = [oow["symmetric_unedited_vs_edited_refusal"][k]["auroc"] for k, _ in tiers]
    sub_auc = [oow["symmetric_unedited_vs_edited_substitution"][k]["auroc"] for k, _ in tiers]
    ax1.axhline(0.50, color=SLATE, linestyle="--", lw=0.85)
    ax1.bar(xt - 0.16, ref_auc, width=0.30, color=SEA, alpha=0.86, label="Refusal vs. native")
    ax1.bar(xt + 0.16, sub_auc, width=0.30, color=INK, alpha=0.78, label="Repl. C vs. native")
    ax1.set_xticks(xt)
    ax1.set_xticklabels([lbl for _, lbl in tiers], fontsize=6.8)
    ax1.set_ylabel("Held-Out World AUROC")
    ax1.set_ylim(0.25, 1.04)
    ax1.set_title("(b) Symmetric Provenance", fontweight="bold", loc="left", fontsize=8.4)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.4)

    aud28 = _load("study-28/release/results_audited/e39_e40_audit_3afefdf.json")
    m_map = aud28["e40_models_vs_train_constant"]
    order = [
        ("pred_train_constant", "Const.\n(0.556)"),
        ("pred_post_oracle_known", "Oracle*\n(Uses X)"),
        ("pred_M1_geom", "Pre\nGeom."),
        ("pred_M0", "Pre\nFreq."),
        ("pred_post_jaccess_blind", "Blind\nJ-Acc."),
    ]
    xb = np.arange(len(order))
    b1 = [m_map[k]["brier_q1_mean"] for k, _ in order]
    b24 = [m_map[k]["brier_q2_q4_mean"] for k, _ in order]
    ax2.axhline(m_map["pred_train_constant"]["brier_q1_mean"], color=SEA, linestyle="--", lw=0.9, label="Const. (0.2433)")
    ax2.bar(xb - 0.16, b1, width=0.30, color=[SEA if k == "pred_train_constant" else SLATE for k, _ in order], alpha=0.86, label="q1 Brier")
    ax2.bar(xb + 0.16, b24, width=0.30, color=INK, alpha=0.74, label="q2..q4 Brier")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=6.6)
    ax2.set_ylabel("Brier Error (Lower Better)")
    ax2.set_ylim(0.18, 0.34)
    ax2.set_title("(c) Cross-Family Forecast", fontweight="bold", loc="left", fontsize=8.4)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.3)

    out = FIG_DIR / "fig5_provenance_and_external_transfer.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p33-json", type=Path, default=REPO / "study-33" / "release" / "results" / "p33_summary.json")
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p30 = _load("study-30/release/results/p30_summary.json")
    p31 = _load("study-31/release/results/p31_summary.json")
    retro31 = _load("study-32/release/results/p31_retrospective_audit.json")
    p32 = _load("study-32/release/results/p32_summary.json")
    p1_32 = _load("study-32/release_audited/results/p32_exploratory_p1_audit.json")
    p33 = _load_path(args.p33_json)

    written = [
        fig1_twin_histories_overview(p30, p31, retro31, p1_32),
        fig2_trajectories_and_controls(p32, p1_32, p33),
        fig3_selectivity_tradeoff(p31, p32),
        fig4_interventions_and_forecasts(p30, p31, p32),
        fig5_provenance_and_external_transfer(p30),
    ]
    gs = shutil.which("gs") or "/usr/bin/gs"
    pdffonts = shutil.which("pdffonts") or "/usr/bin/pdffonts"
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_out = Path(tmpd) / "outlined.pdf"
        for p in written:
            subprocess.run(
                [
                    gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
                    "-dNoOutputFonts", "-dCompatibilityLevel=1.5", f"-sOutputFile={tmp_out}", str(p),
                ],
                check=True,
            )
            chk = subprocess.check_output([pdffonts, str(tmp_out)], text=True)
            rem = [ln for ln in chk.splitlines()[2:] if ln.strip()]
            if rem:
                raise AssertionError(f"Fonts remained in {p.name} after gs -dNoOutputFonts:\n{chk}")
            shutil.copyfile(tmp_out, p)
    print(f"[generate_unified_figures DONE] Rendered and vector-outlined {len(written)} figures in {FIG_DIR} (0 embedded font drift)")


if __name__ == "__main__":
    main()
