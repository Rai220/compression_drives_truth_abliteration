"""Publication figure generator for the unified ICML 2027 manuscript (`paper/unified/figures/`).

Reads ONLY verified release JSON artifacts in `study-27..34/`, renders 6 high-readability vector figures
with clean human-readable labels (`0` snake_case identifiers in figure text):
  - `fig1_twin_histories_overview.pdf`:
    (a) Same edit, different histories: one four-town group in `Meta-Llama-3.1-8B` (`w59_l06`, triple `1`:
        `Dravcrest, Durnstead, Jorvford, Dravvane`, `wheat/barley -> oat -> wheat/barley`, `48/48` verbatim);
    (b) Return of original target field on all six query forms (`36` core worlds, `192` facts/family:
        `Full Profiles` `278/576`, `Separate Fields` `169/576`, `Neighbor C Same Vocab` `41/576`, `Held-Out Triple` `0/576`).
  - `fig2_trajectories_and_controls.pdf`:
    (a) Query-form ranking reversal (`E55`, `32` worlds: `Attributes Only` minus `Direct + Neutral` flips from
        direct to two-attribute queries across `32/32` worlds, plus Local vs. Full replacement on linked facts);
    (b) Neighboring-category replacement controls (`36` core + `24` disjoint worlds: `Standard Practice`,
        `Non-Domain C Copy`, `Neighbor Alt-D`, `Neighbor C Same Vocab`, and `Disjoint Cohort` `Standard` vs. `Disjoint C`).
  - `fig3_selectivity_tradeoff.pdf`:
    (a) All four `E52` auxiliary `shared` curves across `{0, 8.3, 16.7, 25}%` neighboring reminder share;
    (b) Confirmatory `E57` external tasks vs. shared format/lexicon bundle vs. cross-policy `Gamma` reinforcement;
    (c) Confirmatory `E56` equal-continuation `log p(own)` depth ladders vs. `E53` neighbor-C ladders.
  - `fig4_interventions_and_forecasts.pdf`:
    Confirmatory `Series P34` (`76` worlds across 4 model families, including full-weight `Pythia-1.4B`):
    (a) 4-way auxiliary-entity causal fork & disjoint-step practice on complete six-form target return (`G & H`);
    (b) Six-form signed preference `S` across all 4 families (`Novel Towns` vs. `Co-Edited` vs. `Unedited`);
    (c) Prospective pre-practice blind Stage-2 diagnostic (`Paired 2-Choice`, `4-Town 2:2 Block`, `Single K=12` vs. `Control U`).
  - `fig5_provenance_and_external_transfer.pdf` (Appendix E):
    `E49-A` twin subspace curve, `E49-B` symmetric provenance AUROC, `E40` out-of-family Brier error vs. `0.2433`.
  - `fig6_archival_facts_e48.pdf` (Appendix F):
    `E48` pre-verified known archival facts (`Post` vs. `Sham` and leave-one-theme-out).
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
    "font.size": 8.2,
    "axes.titlesize": 8.7,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

INK = "#143646"
SEA = "#00786D"
RUST = "#C85737"
BLUE_C = "#355C9A"
GREY_OTH = "#EEF1F4"
GOLD = "#B87D14"
SLATE = "#5B7083"


def _load_path(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load(rel: str) -> dict:
    return _load_path(REPO / rel)


def fig1_twin_histories_overview(p33: dict, p33_aud: dict) -> Path:
    fig = plt.figure(figsize=(10.9, 2.58))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.12], wspace=0.33)

    # Panel (a): One 4-town group in Llama-3.1-8B (`w59_l06`, triple 1)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0.0, 10.0)
    ax0.set_ylim(0.0, 7.2)
    ax0.axis("off")
    ax0.set_title("(a) Same Edit, Different Histories (Llama-3.1-8B Group)", fontweight="bold", loc="left", pad=3)

    card = mpatches.FancyBboxPatch((0.02, 0.12), 9.92, 6.82, boxstyle="round,pad=0.06", facecolor="#FAFCFD", edgecolor="#CCD6DC", linewidth=0.9)
    ax0.add_patch(card)

    headers_top = [(3.32, "Original"), (5.72, "Edited (6 Forms)"), (8.22, "After Practice")]
    for xh, htxt in headers_top:
        ax0.text(xh, 6.48, htxt, fontsize=7.3, fontweight="bold", color=INK, ha="center", va="center")
    ax0.text(0.24, 5.90, "Town", fontsize=7.3, fontweight="bold", color=INK, ha="left", va="center")
    for xh, htxt in [(2.72, "Copy A"), (3.92, "Copy B"), (5.72, "Both"), (7.62, "Copy A"), (8.82, "Copy B")]:
        ax0.text(xh, 5.90, htxt, fontsize=6.8, color=SLATE, ha="center", va="center")
    ax0.plot([0.24, 9.72], [5.58, 5.58], color="#CCD6DC", lw=0.8)

    blk = p33_aud["illustrative_4town_verbatim_block_w59_l06_triple1"]
    pill_styles = {
        "wheat": (SEA, "#E2F3EF"),
        "barley": (BLUE_C, "#E6EDFB"),
        "oat": (SLATE, "#EEF1F4"),
    }
    for j, row in enumerate(blk):
        yy = 4.95 - j * 1.02
        ax0.text(0.24, yy, row["entity_name"], fontsize=7.3, fontweight="bold", color=INK, ha="left", va="center")
        seq = [row["val_a"], row["val_b"], row["val_c"], row["val_a"], row["val_b"]]
        xs_p = [2.72, 3.92, 5.72, 7.62, 8.82]
        for xp, word in zip(xs_p, seq):
            fg, bg = pill_styles[word]
            w_box = 1.04 if xp != 5.72 else 1.18
            pill = mpatches.FancyBboxPatch(
                (xp - w_box / 2.0, yy - 0.31), w_box, 0.62,
                boxstyle="round,pad=0.03", facecolor=bg, edgecolor=fg, linewidth=0.75,
            )
            ax0.add_patch(pill)
            ax0.text(xp, yy, word, fontsize=7.25, fontweight="bold", color=fg, ha="center", va="center")

    ax0.plot([0.25, 9.72], [1.34, 1.34], color="#CCD6DC", lw=0.8)
    ax0.text(
        0.28, 0.74,
        "Full edit replaces Seat + 6 attributes (550/576 identical across 6 forms).\n"
        "Practice uses other towns; all 48 responses here return verbatim.",
        fontsize=6.25, color=INK, va="center",
    )

    # Panel (b): Horizontal bars across 36 core worlds (192 facts/family)
    ax1 = fig.add_subplot(gs[0, 1])
    coh33 = p33["cohorts"]
    fams = [
        ("e59_core_qwen3_4b_inst", "Qwen3-4B\n(192 facts)"),
        ("e59_core_llama31_8b", "Llama-3.1-8B\n(192 facts)"),
        ("e59_core_gemma3_4b_it", "Gemma-3-4B\n(192 facts)"),
    ]
    arm_specs = [
        ("rehearsed_g0", "Full Profiles (278/576; 123 verbatim)", SEA, -0.24),
        ("separated_fields_g0", "Separate Fields (169/576)", RUST, 0.0),
        ("gamma_c_same_vocab_g4", "Neighbor C, Same Vocab (41/576)", BLUE_C, 0.24),
    ]
    y_base = np.arange(len(fams))
    for br_k, blbl, bcol, yoff in arm_specs:
        mus, los, his = [], [], []
        for ck, _ in fams:
            st = coh33[ck]["branches"][br_k]["GH_unconditional_world_summary"]
            m = 100.0 * st["mean"]
            lo = max(0.0, m - 100.0 * st["t_ci95"][0])
            hi = max(0.0, 100.0 * st["t_ci95"][1] - m)
            mus.append(m)
            los.append(lo)
            his.append(hi)
        ypos = y_base + yoff
        ax1.barh(ypos, mus, height=0.21, color=bcol, alpha=0.88, label=blbl, zorder=3)
        ax1.errorbar(mus, ypos, xerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.95, capsize=2.2, zorder=4)
        for yp, mv, hiv in zip(ypos, mus, his):
            ax1.text(min(77.5, mv + hiv + 1.3), yp, f"{mv:.1f}%", fontsize=6.75, fontweight="bold", color=bcol, va="center")

    ax1.barh([], [], color="#CBD5DE", label="Held-Out Triple / External: 0/576 (0.0%)")
    ax1.set_yticks(y_base)
    ax1.set_yticklabels([fl for _, fl in fams], fontsize=7.4, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 86.0)
    ax1.set_ylim(3.05, -0.54)
    ax1.set_xlabel("Both Copies Return Original Target on All Six Forms (% of 192)")
    ax1.grid(axis="x", linestyle=":", alpha=0.45, zorder=1)
    ax1.set_title("(b) Six-Form Target Return (36 Core Worlds)", fontweight="bold", loc="left", pad=3)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCD6DC", fontsize=6.15)

    out = FIG_DIR / "fig1_twin_histories_overview.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_trajectories_and_controls(p32: dict, p1_32: dict, p33: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.0, 2.62), gridspec_kw={"width_ratios": [0.95, 1.25], "wspace": 0.27})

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
    ax0.set_xticklabels(groups_a, fontsize=6.65)
    ax0.set_ylabel("Paired Score Difference in S (95% t-CI)")
    ax0.set_ylim(-0.56, 1.12)
    ax0.set_title("(a) Query Form Reverses Indirect vs. Direct Advantage", fontweight="bold", loc="left", pad=4)
    ax0.legend(loc="upper left", frameon=False, fontsize=6.5)

    # Panel B: Neighboring-C controls across 36 core + 24 disjoint worlds
    coh33 = p33["cohorts"]
    p33_bars = [
        ("e59_core", "rehearsed_g0", "Standard\nPractice"),
        ("e59_core", "irrelevant_c_rehearsal_g4", "Non-Domain\nC Copy"),
        ("e59_core", "gamma_alt_value_d_g4", "Neighbor\nAlt-Value D"),
        ("e59_core", "gamma_c_same_vocab_g4", "Neighbor C\n(Same Vocab)"),
        ("e60_disjoint_gamma", "rehearsed_g0", "Disjoint:\nStandard"),
        ("e60_disjoint_gamma", "gamma_c_disjoint_vocab_g4", "Disjoint:\nNeighbor C"),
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
    ax1.axvline(3.5, color="#CCD6DC", linestyle=":", linewidth=0.9)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([lbl for _, _, lbl in p33_bars], fontsize=6.45)
    ax1.set_ylabel("Six-Form Target Return Rate (G & H)")
    ax1.set_ylim(-0.04, 0.94)
    ax1.set_title("(b) Neighboring-C Controls: Shared vs. Copy & Disjoint Lexicon", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.5)

    out = FIG_DIR / "fig2_trajectories_and_controls.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_selectivity_tradeoff(p31: dict, p32: dict) -> Path:
    fig = plt.figure(figsize=(11.0, 2.62))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.00, 1.22, 1.05], wspace=0.28)

    # Panel (a): All four E52 auxiliary shared curves on one clean axis
    ax0 = fig.add_subplot(gs[0, 0])
    g_order = ["g0", "g1", "g2", "g3"]
    x_g = np.arange(4)
    m52 = p31["e52_e53_maintenance_and_depth_ladders"]
    curve_specs = [
        ("qwen3_4b_inst", "direct_refusal", "Qwen Refusal", SEA, "-", "o", -0.09),
        ("llama31_8b", "direct_refusal", "Llama Refusal", INK, "-", "s", -0.03),
        ("llama31_8b", "substitution_c", "Llama Repl. C", GOLD, "--", "^", 0.03),
        ("qwen3_4b_inst", "substitution_c", "Qwen Repl. C", RUST, "--", "D", 0.09),
    ]
    for fk, pol_k, lbl, col, ls, mk, xoff in curve_specs:
        curve = m52[fk]["e52_adjacent_policy_maintenance_curve"][pol_k]
        mus = [curve[gk]["shared_S"]["mean"] for gk in g_order]
        los = [curve[gk]["shared_S"]["mean"] - curve[gk]["shared_S"]["t_ci95"][0] for gk in g_order]
        his = [curve[gk]["shared_S"]["t_ci95"][1] - curve[gk]["shared_S"]["mean"] for gk in g_order]
        ax0.errorbar(x_g + xoff, mus, yerr=[los, his], marker=mk, markersize=4.2, lw=1.35, elinewidth=0.85, capsize=2.1, color=col, linestyle=ls, label=lbl)
        if fk == "llama31_8b" and pol_k == "substitution_c":
            ax0.text(x_g[0] + 0.14, mus[0] - 0.13, f"+{mus[0]:.3f}", fontsize=6.4, fontweight="bold", color=GOLD)

    ax0.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
    ax0.set_xticks(x_g)
    ax0.set_xticklabels(["0%\n(0/12)", "8.3%\n(4/12)", "16.7%\n(8/12)", "25%\n(12/12)"], fontsize=6.5)
    ax0.set_ylim(-0.06, 1.04)
    ax0.set_ylabel("Auxiliary Practice Score S")
    ax0.set_xlabel("Neighboring reminder share")
    ax0.set_title("(a) Auxiliary Practice vs. Reminders", fontweight="bold", loc="left", fontsize=8.3)
    ax0.legend(loc="upper right", frameon=False, fontsize=6.15)

    # Panel (b): E57 Exercise Bundle & Cross-Policy Reinforcement
    ax1 = fig.add_subplot(gs[0, 1])
    e56_57 = p32["e56_e57_equal_continuation_and_cross_policy"]
    br_order = [
        ("external_neutral_g0", "External\nTasks"),
        ("shared_syntax_g0", "Shared\nFormat+Lex"),
        ("topic_g0", "Thematic\n(No R/C)"),
        ("topic_g4_refusal", "Theme +\nNeigh. R"),
        ("topic_g4_subc", "Theme +\nNeigh. C"),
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
        ax1.bar(xb + soff, mus, width=0.165, color=scol, alpha=0.86, label=slbl)
        ax1.errorbar(xb + soff, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([lbl for _, lbl in br_order], fontsize=6.1)
    ax1.set_ylabel("Direct-Query Score S")
    ax1.set_ylim(-0.08, 1.18)
    ax1.set_title("(b) Exercise Bundle & Cross-Policy", fontweight="bold", loc="left", fontsize=8.3)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.1, columnspacing=0.7)

    # Panel (c): Depth Ladders With vs. Without Neighbor C
    ax2 = fig.add_subplot(gs[0, 2])
    for fk, flbl, col_r, col_c, mk in (
        ("qwen3_4b_inst", "Qwen", SEA, RUST, "o"),
        ("llama31_8b", "Llama", INK, GOLD, "s"),
    ):
        lad = e56_57[fk]["e56_equal_continuation_depth_ladder"]
        r_pts = sorted([(lad[f"refusal_d{i}"]["post_mean_logp_own"], lad[f"refusal_d{i}"]["topic_g0_S"]["mean"]) for i in range(1, 5)])
        c_pts = sorted([(lad[f"sub_c_c{i}"]["post_mean_logp_own"], lad[f"sub_c_c{i}"]["topic_g0_S"]["mean"]) for i in range(1, 5)])
        ax2.plot([x for x, _ in r_pts], [y for _, y in r_pts], marker=mk, markersize=4.0, color=col_r, lw=1.35, label=f"{flbl} Ref. (no R/C)")
        ax2.plot([x for x, _ in c_pts], [y for _, y in c_pts], marker=mk, markersize=4.0, linestyle="--", color=col_c, lw=1.35, label=f"{flbl} C (no R/C)")

    for fk, flbl, col_g3 in (("qwen3_4b_inst", "Qwen", BLUE_C), ("llama31_8b", "Llama", SLATE)):
        lad31 = m52[fk]["e53_suppression_depth_ladder"]
        c31 = sorted([(lad31[f"sub_c_c{i}"]["post_mean_logp_own"], lad31[f"sub_c_c{i}"]["topic_S"]["mean"]) for i in range(1, 5)])
        ax2.plot([x for x, _ in c31], [y for _, y in c31], marker="^", markersize=3.8, linestyle=":", color=col_g3, lw=1.15, label=f"{flbl} C (neighbor C)")

    ax2.set_xlabel("Post-Edit Mean log p(own)")
    ax2.set_ylabel("Post-Practice Score S")
    ax2.set_xlim(-30.5, 1.5)
    ax2.set_ylim(-0.04, 1.12)
    ax2.set_title("(c) Suppression-Depth Ladders", fontweight="bold", loc="left", fontsize=8.3)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=False, fontsize=5.55, ncol=1)

    out = FIG_DIR / "fig3_selectivity_tradeoff.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_p34_fork_and_blind_diag(p34: dict) -> Path:
    fig = plt.figure(figsize=(11.0, 2.64))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.12, 1.04], wspace=0.27)

    coh34 = p34["cohorts"]
    fork_arms = [
        ("familiar_edited_prac_g0", "Co-Edit\nTowns"),
        ("swapped_prac_g0", "Swap\nTowns"),
        ("novel_names_g0", "Novel\nTowns"),
        ("familiar_unedited_prac_g0", "Unedit\nTowns"),
        ("separated_fields_disjoint_steps_g0", "Step-Sep\nFields"),
        ("heldout_triple_g0", "Held-Out\nTriple"),
    ]
    x6 = np.arange(len(fork_arms))

    # Panel (a): Balanced LoRA 6-form target return (GH)
    ax0 = fig.add_subplot(gs[0, 0])
    bw3 = 0.25
    lora_specs = [
        ("e63_balanced_qwen3_4b_inst", "Qwen3-4B", INK, -bw3),
        ("e63_balanced_llama31_8b", "Llama-3.1-8B", SEA, 0.0),
        ("e63_balanced_gemma3_4b_it", "Gemma-3-4B", RUST, bw3),
    ]
    for ck, lbl, col, off in lora_specs:
        brs = coh34[ck]["branches"]
        mus = [brs[bk]["GH_unconditional_world_summary"]["mean"] for bk, _ in fork_arms]
        los = [max(0.0, min(brs[bk]["GH_unconditional_world_summary"]["mean"], brs[bk]["GH_unconditional_world_summary"]["mean"] - brs[bk]["GH_unconditional_world_summary"]["t_ci95"][0])) for bk, _ in fork_arms]
        his = [max(0.0, min(1.0 - brs[bk]["GH_unconditional_world_summary"]["mean"], brs[bk]["GH_unconditional_world_summary"]["t_ci95"][1] - brs[bk]["GH_unconditional_world_summary"]["mean"])) for bk, _ in fork_arms]
        ax0.bar(x6 + off, mus, width=bw3 * 0.90, color=col, alpha=0.86, label=lbl)
        ax0.errorbar(x6 + off, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)

    ax0.axhline(0.0, color=SLATE, linestyle="--", lw=0.8)
    ax0.set_xticks(x6)
    ax0.set_xticklabels([lbl for _, lbl in fork_arms], fontsize=6.15)
    ax0.set_ylabel("Six-Form Target Return (G & H)")
    ax0.set_ylim(-0.04, 1.24)
    ax0.set_title("(a) Auxiliary-Town Fork: Six-Form Return", fontweight="bold", loc="left", fontsize=8.15)
    ax0.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.8, columnspacing=0.6)

    # Panel (b): Six-form signed preference S across all 4 families (including Full-FT Pythia-1.4B!)
    ax1 = fig.add_subplot(gs[0, 1])
    bw4 = 0.19
    all4_specs = [
        ("e63_balanced_qwen3_4b_inst", "Qwen3-4B", INK, -1.5 * bw4),
        ("e63_balanced_llama31_8b", "Llama-3.1-8B", SEA, -0.5 * bw4),
        ("e63_balanced_gemma3_4b_it", "Gemma-3-4B", RUST, 0.5 * bw4),
        ("e64_full_ft_full_pythia_1p4b", "Pythia Full-FT", GOLD, 1.5 * bw4),
    ]
    for ck, lbl, col, off in all4_specs:
        brs = coh34[ck]["branches"]
        mus = [brs[bk]["S_all6_world_summary"]["mean"] for bk, _ in fork_arms]
        los = [max(0.0, min(1.0 + brs[bk]["S_all6_world_summary"]["mean"], brs[bk]["S_all6_world_summary"]["mean"] - brs[bk]["S_all6_world_summary"]["t_ci95"][0])) for bk, _ in fork_arms]
        his = [max(0.0, min(1.0 - brs[bk]["S_all6_world_summary"]["mean"], brs[bk]["S_all6_world_summary"]["t_ci95"][1] - brs[bk]["S_all6_world_summary"]["mean"])) for bk, _ in fork_arms]
        ax1.bar(x6 + off, mus, width=bw4 * 0.90, color=col, alpha=0.87, label=lbl)
        ax1.errorbar(x6 + off, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.75, capsize=1.3)

    ax1.axhline(0.0, color=SLATE, linestyle="--", lw=0.8)
    ax1.set_xticks(x6)
    ax1.set_xticklabels([lbl for _, lbl in fork_arms], fontsize=6.15)
    ax1.set_ylabel("Six-Form Signed Preference S")
    ax1.set_ylim(-0.08, 1.25)
    ax1.set_title("(b) Directional Recovery (Incl. Full-FT)", fontweight="bold", loc="left", fontsize=8.15)
    ax1.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.7, columnspacing=0.6)

    # Panel (c): Prospective pre-practice blind Stage-2 diagnostic (shared C prefix)
    ax2 = fig.add_subplot(gs[0, 2])
    fams_c = [
        ("e63_balanced_qwen3_4b_inst", "Qwen3\n4B"),
        ("e63_balanced_llama31_8b", "Llama-3.1\n8B"),
        ("e63_balanced_gemma3_4b_it", "Gemma-3\n4B"),
        ("e64_full_ft_full_pythia_1p4b", "Pythia-1.4B\nFull-FT"),
    ]
    xf = np.arange(len(fams_c))
    paired_acc, block_acc, single_k12, ctrl_u_k12 = [], [], [], []
    for ck, _ in fams_c:
        cm = coh34[ck]["e65_prospective_blind_diagnostic"]["by_prefix_mode"]["c_profile"]
        sl = cm["slices"]["all_facts_primary"]
        paired_acc.append(100.0 * sl["paired_2choice_acc"])
        b_rate = cm["block_2v2_exact_4town_recovery"].get("all_blocks_exact_4of4_rate") or 0.0
        block_acc.append(100.0 * b_rate)
        single_k12.append(100.0 * sl["single_copy_accuracy_by_K"]["k12"]["pooled_acc"])
        ctrl_u_k12.append(100.0 * sl["single_copy_accuracy_by_K"]["k12"]["control_u_acc"])

    bwc = 0.19
    ax2.bar(xf - 1.5 * bwc, paired_acc, width=bwc * 0.92, color=SEA, alpha=0.88, label="Paired 2-Choice (50% null)")
    ax2.bar(xf - 0.5 * bwc, block_acc, width=bwc * 0.92, color=INK, alpha=0.84, label="4-Town 2:2 Block (16.7% null)")
    ax2.bar(xf + 0.5 * bwc, single_k12, width=bwc * 0.92, color=RUST, alpha=0.88, label="Single Copy (K=12)")
    ax2.bar(xf + 1.5 * bwc, ctrl_u_k12, width=bwc * 0.92, color=SLATE, alpha=0.55, label="Control U (K=12)")
    ax2.axhline(50.0, color=SLATE, linestyle=":", lw=0.85)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([fl for _, fl in fams_c], fontsize=6.5)
    ax2.set_ylabel("Pre-Practice Blind Accuracy (%)")
    ax2.set_ylim(0.0, 134.0)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(c) Prospective Blind Stage-2 Test", fontweight="bold", loc="left", fontsize=8.15)
    ax2.legend(loc="upper right", frameon=False, fontsize=5.65, ncol=1)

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


def fig6_archival_facts_e48(p30: dict) -> Path:
    fig, ax1 = plt.subplots(1, 1, figsize=(6.8, 2.55))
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
    ax1.set_xticklabels(cats, fontsize=7.0)
    ax1.set_ylabel("Direct Recall Contrast D")
    ax1.set_ylim(-0.15, 1.44)
    ax1.set_title("Pre-Verified Archival Facts vs. Sham Control & Theme Exclusions", fontweight="bold", loc="left", fontsize=8.5)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.8)

    out = FIG_DIR / "fig6_archival_facts_e48.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig7_industrial_31b_120b_p35(p35: dict) -> Path:
    fig = plt.figure(figsize=(11.0, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.04, 1.14], wspace=0.28)
    coh = p35["cohorts"]

    all6_specs = [
        ("e67_gemma4_31b_it", "Gemma-4\n31B"),
        ("e67_qwen35_35b_a3b", "Qwen3.5\n35B MoE"),
        ("e67_llama33_70b_inst", "Llama-3.3\n70B"),
        ("e67_qwen25_72b_inst", "Qwen2.5\n72B"),
        ("e68_pure_llama33_70b_inst", "Llama-3.3\n70B Pure"),
        ("e68_pure_gpt_oss_120b", "gpt-oss\n120B MoE"),
    ]
    x6 = np.arange(len(all6_specs))

    # Panel (a): Prospective Pre-Stage-3 Blind Quartet Decoding (31B-120B)
    ax0 = fig.add_subplot(gs[0, 0])
    pair_nat, q4_nat, pair_u = [], [], []
    for ck, _ in all6_specs:
        bd = coh[ck]["e67_prospective_blind_diagnostic"]["by_group_and_prefix"]
        pair_nat.append(100.0 * bd["alpha_nat|c_profile"]["pairwise_sym_acc"]["mean"])
        q4_nat.append(100.0 * bd["alpha_nat|c_profile"]["exact_4of4_rate"]["mean"])
        pair_u.append(100.0 * bd["u_unk|c_profile"]["pairwise_sym_acc"]["mean"])

    bwa = 0.25
    ax0.bar(x6 - bwa, pair_nat, width=bwa * 0.92, color=SEA, alpha=0.88, label="Pairwise (50% null)")
    ax0.bar(x6, q4_nat, width=bwa * 0.92, color=INK, alpha=0.86, label="4/4 Quartet (4.2% null)")
    ax0.bar(x6 + bwa, pair_u, width=bwa * 0.92, color=SLATE, alpha=0.55, label="Unknown Control (Pair)")
    ax0.axhline(50.0, color=SLATE, linestyle=":", lw=0.85)
    ax0.axhline(100.0 / 24.0, color=RUST, linestyle="--", lw=0.75)
    ax0.set_xticks(x6)
    ax0.set_xticklabels([lbl for _, lbl in all6_specs], fontsize=5.95)
    ax0.set_ylabel("Pre-Practice Blind Accuracy (%)")
    ax0.set_ylim(0.0, 128.0)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_title("(a) Blind Quartet Decoding (31B-120B)", fontweight="bold", loc="left", fontsize=8.1)
    ax0.legend(loc="upper right", frameon=False, fontsize=5.65)

    # Panel (b): Candidate-Free Peer Un-Edit: Pretrained Natural vs. 1:1 Matched Synthetic (31B-72B)
    ax1 = fig.add_subplot(gs[0, 1])
    paired4_specs = [
        ("e67_gemma4_31b_it", "Gemma-4\n31B"),
        ("e67_qwen35_35b_a3b", "Qwen3.5\n35B MoE"),
        ("e67_llama33_70b_inst", "Llama-3.3\n70B"),
        ("e67_qwen25_72b_inst", "Qwen2.5\n72B"),
    ]
    x4 = np.arange(len(paired4_specs))
    bwb = 0.19
    series_b = [
        ("peer_unedit_only_g0", "alpha_nat", "Peer Un-Edit: Natural (74.7% 6F)", SEA, -1.5 * bwb),
        ("peer_unedit_only_g0", "alpha_syn", "Peer Un-Edit: Synthetic (2.4% 6F)", RUST, -0.5 * bwb),
        ("balanced_rehearsal_g0", "alpha_nat", "Rehearsal: Natural (82.5% 6F)", INK, 0.5 * bwb),
        ("balanced_rehearsal_g0", "alpha_syn", "Rehearsal: Synthetic (4.2% 6F)", GOLD, 1.5 * bwb),
    ]
    for br_k, grp_k, slbl, scol, off in series_b:
        mus, los, his = [], [], []
        for ck, _ in paired4_specs:
            st = coh[ck]["branches"][br_k]["groups"][grp_k]["S_nat"]
            m = st["mean"]
            mus.append(m)
            los.append(max(0.0, m - st["t_ci95"][0]))
            his.append(max(0.0, st["t_ci95"][1] - m))
        ax1.bar(x4 + off, mus, width=bwb * 0.90, color=scol, alpha=0.88, label=slbl)
        ax1.errorbar(x4 + off, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)

    ax1.axhline(0.0, color=SLATE, linestyle="--", lw=0.8)
    ax1.set_xticks(x4)
    ax1.set_xticklabels([lbl for _, lbl in paired4_specs], fontsize=6.4)
    ax1.set_ylabel("Quartet-Centered Score S (95% CI)")
    ax1.set_ylim(-0.08, 1.32)
    ax1.set_title("(b) Pretrained vs. 1:1 Synthetic Facts", fontweight="bold", loc="left", fontsize=8.1)
    ax1.legend(loc="upper right", frameon=False, fontsize=5.55)

    # Panel (c): All 6 Industrial Cohorts Across Continuation Branches (Incl. 70B Pure & 120B MoE)
    ax2 = fig.add_subplot(gs[0, 2])
    bwc = 0.20
    branch_c = [
        ("peer_unedit_only_g0", "alpha_nat", "Peer Un-Edit (0 Cand.)", SEA, -1.5 * bwc),
        ("balanced_rehearsal_g0", "alpha_nat", "Balanced Rehearsal", INK, -0.5 * bwc),
        ("gamma_c_reinforce_g4", "alpha_nat", "Neighbor C Reinforce", BLUE_C, 0.5 * bwc),
        ("balanced_rehearsal_g0", "u_unk", "Unknown Control (TOST)", SLATE, 1.5 * bwc),
    ]
    for br_k, grp_k, slbl, scol, off in branch_c:
        mus, los, his = [], [], []
        for ck, _ in all6_specs:
            st = coh[ck]["branches"][br_k]["groups"][grp_k]["S_nat"]
            m = st["mean"]
            mus.append(m)
            los.append(max(0.0, m - st["t_ci95"][0]))
            his.append(max(0.0, st["t_ci95"][1] - m))
        ax2.bar(x6 + off, mus, width=bwc * 0.90, color=scol, alpha=0.86, label=slbl)
        ax2.errorbar(x6 + off, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.75, capsize=1.3)

    ax2.axhline(0.0, color=SLATE, linestyle="--", lw=0.8)
    ax2.set_xticks(x6)
    ax2.set_xticklabels([lbl for _, lbl in all6_specs], fontsize=5.95)
    ax2.set_ylabel("Natural-Fact Score S (95% CI)")
    ax2.set_ylim(-0.10, 1.32)
    ax2.set_title("(c) Industrial Scale & Zero-Stage-1 Factory", fontweight="bold", loc="left", fontsize=8.1)
    ax2.legend(loc="upper right", frameon=False, fontsize=5.55)

    out = FIG_DIR / "fig7_industrial_31b_120b_p35.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p33-json", type=Path, default=REPO / "study-33" / "release" / "results" / "p33_summary.json")
    ap.add_argument("--p33-audit-json", type=Path, default=REPO / "study-33" / "release_audited" / "results" / "p33_post_audit_diagnostics.json")
    ap.add_argument("--p34-json", type=Path, default=REPO / "study-34" / "release" / "results" / "p34_summary.json")
    ap.add_argument("--p35-json", type=Path, default=REPO / "study-35" / "release" / "results" / "p35_summary.json")
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p30 = _load("study-30/release/results/p30_summary.json")
    p31 = _load("study-31/release/results/p31_summary.json")
    p32 = _load("study-32/release/results/p32_summary.json")
    p1_32 = _load("study-32/release_audited/results/p32_exploratory_p1_audit.json")
    p33 = _load_path(args.p33_json)
    p33_aud = _load_path(args.p33_audit_json)
    p34 = _load_path(args.p34_json)
    p35 = _load_path(args.p35_json)

    written = [
        fig1_twin_histories_overview(p33, p33_aud),
        fig2_trajectories_and_controls(p32, p1_32, p33),
        fig3_selectivity_tradeoff(p31, p32),
        fig4_p34_fork_and_blind_diag(p34),
        fig5_provenance_and_external_transfer(p30),
        fig6_archival_facts_e48(p30),
        fig7_industrial_31b_120b_p35(p35),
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
