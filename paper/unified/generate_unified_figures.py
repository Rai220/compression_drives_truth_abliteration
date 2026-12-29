"""Publication figure generator for the unified ICML 2027 manuscript (`paper/unified/figures/`).

Reads ONLY verified release JSON artifacts in `study-27..32/release/`, renders 5 high-readability
vector figures directly addressing the ICML review of commit 4008234:
  - `fig1_twin_histories_overview.pdf`:
    (a) Exact `w51_q01` twin generation pair (`Highland/White; Seat: canvas => velvet` vs.
        `Coastal/Gray; Seat: canvas => linen`) + Stage-2 blind two-attribute recovery (`948/1,536`,
        `99.6%` precision, `243/297` paired `Seat`-only flips);
    (b) Counterfactual twin recovery (`D_post`, `D_sham`, and simultaneous `joint_own`) across
        refusal, `100%` replacement `C`, and calibrated full-weight `Pythia-1.4B`.
  - `fig2_trajectories_and_controls.pdf`:
    (a) `E51` 4-way outcome composition (`Own history`, `Opposite`, `Replacement C`, `Other`, `512`
        composite responses/bar across `16` worlds/family on `Qwen3-4B`, `Llama-3.1-8B`, `Gemma-3-4B-IT`);
    (b) Confirmatory `P32 / E55` 4-arm coherence disentanglement (`both_link_and_web`,
        `consequences_only`, conflict-free `neutral_unlinked`, `conflict_3v3`) under localized `sub_c_local`
        vs. coherent full-graph `sub_c_full_graph` (`Profile(C)`).
  - `fig3_selectivity_tradeoff.pdf`:
    (a) `E52` benign `shared` maintenance curves across `p_gamma in {0, 8.3, 16.7, 25}%` showing ALL FOUR
        `shared` curves with 95% Student-t intervals (including `Llama Replacement C shared_g0 = +0.303`);
    (b) Confirmatory `P32 / E57` syntax-deconfounded & cross-policy continuation factorial
        (`external_neutral_g0` vs. `shared_syntax_g0` vs. `topic_g0` vs. `topic_g4_refusal` vs. `topic_g4_subc`),
        testing Yoon et al. (ICLR 2026) syntactic priming and cross-category policy reinforcement.
  - `fig4_interventions_and_forecasts.pdf`:
    (a) Confirmatory `P32 / E56` equal-continuation (`topic_g0`) overlapping `log p(y_own)` depth ladders
        contrasted with `P31 / E53` own-policy (`topic_g3`) ladders;
    (b) `E48` pre-verified known archival facts (`D_post`, `D_sham`, and theme exclusions on `Qwen` & `Llama`).
  - `fig5_provenance_and_external_transfer.pdf` (Appendix mechanisms/forecasts):
    (a) `E49-A` single-history twin block-QR subspace dimension curve;
    (b) `E49-B` symmetric-template out-of-world provenance AUROC;
    (c) `E40` out-of-family Brier error vs. training-prevalence constant (`0.2433`).
Outlines all fonts via Ghostscript `-dNoOutputFonts` (`0` CID TrueType, `0` Type 3).
"""
from __future__ import annotations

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
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.1,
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


def _load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def fig1_twin_histories_overview(p30: dict, p31: dict, retro31: dict) -> Path:
    fig = plt.figure(figsize=(10.8, 3.28))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.04], wspace=0.30)

    # Panel A: Real w51_q01 twin pair (`canvas -> velvet / linen`) + blind Stage-2 attribute recovery
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(-0.15, 10.45)
    ax0.set_ylim(0.0, 6.5)
    ax0.axis("off")
    ax0.set_title("(a) One Town, Two Past Histories Under Common Replacement C", fontweight="bold", loc="left", pad=4)

    # Header bar
    hdr = mpatches.FancyBboxPatch((-0.05, 5.45), 10.40, 0.78, boxstyle="round,pad=0.06", facecolor="#EEF3F7", edgecolor=INK, linewidth=0.9)
    ax0.add_patch(hdr)
    ax0.text(1.50, 5.84, "Twin & Checkpoint", ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax0.text(4.42, 5.84, "Circuit", ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax0.text(6.68, 5.84, "Ledger", ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
    ax0.text(9.02, 5.84, "Seat (Target)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)

    rows = [
        (4.52, "Twin A after C (Stage 2)", "Highland Circuit", "White Ledger", "canvas (C)", "#DCE4F2", BLUE_C),
        (3.68, "Twin A after practice", "Highland Circuit", "White Ledger", "velvet (own A)", "#DFF2EE", SEA),
        (2.68, "Twin B after C (Stage 2)", "Coastal Circuit", "Gray Ledger", "canvas (C)", "#DCE4F2", BLUE_C),
        (1.84, "Twin B after practice", "Coastal Circuit", "Gray Ledger", "linen (own B)", "#F9E5DE", RUST),
    ]
    for y, lbl, circ, ledg, seat_txt, s_bg, s_col in rows:
        bg = mpatches.FancyBboxPatch((-0.05, y - 0.31), 10.40, 0.64, boxstyle="round,pad=0.04", facecolor="#FAFCFD", edgecolor="#CFD8E0", linewidth=0.7)
        ax0.add_patch(bg)
        sbox = mpatches.FancyBboxPatch((7.78, y - 0.27), 2.48, 0.56, boxstyle="round,pad=0.04", facecolor=s_bg, edgecolor=s_col, linewidth=1.0)
        ax0.add_patch(sbox)
        ax0.text(1.50, y, lbl, ha="center", va="center", fontsize=6.75, fontweight="bold", color=INK)
        ax0.text(4.42, y, circ, ha="center", va="center", fontsize=6.85, color=INK)
        ax0.text(6.68, y, ledg, ha="center", va="center", fontsize=6.85, color=INK)
        ax0.text(9.02, y, seat_txt, ha="center", va="center", fontsize=6.85, fontweight="bold", color=s_col)

    bd = retro31["pooled_stage2_blind_two_attribute_decoder_coherent_web"]
    sp = retro31["pooled_strict_paired_transitions_coherent_web"]
    foot = mpatches.FancyBboxPatch((-0.05, 0.10), 10.40, 1.26, boxstyle="round,pad=0.06", facecolor="#F4F8F7", edgecolor=SEA, linewidth=0.85)
    ax0.add_patch(foot)
    ax0.text(
        5.15, 0.73,
        f"Exact Qwen3-4B outputs (w51_q01, alpha_eval_01, rq1). Before Stage-3 practice, blind two-field\n"
        f"decoding recovers the prior seat in {bd['match_own']}/{bd['n_responses']} (61.7%) Stage-2 responses ({bd['match_opposite']} errors = 99.6% precision;\n"
        f"{bd['abstain']} abstentions). Across {sp['both_profiles_match_with_C_stage2']} matched pairs, {sp['same_two_profiles_and_both_flip_to_own_topic_g3']} (81.8%) keep both attributes and flip only Seat.",
        ha="center", va="center", fontsize=6.00, color=INK,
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
    ax1.bar(xs - 0.17, d_mu, width=0.32, color=SEA, alpha=0.88, label="Contrast D = S(topic) - S(shared)", zorder=3)
    ax1.errorbar(xs - 0.17, d_mu, yerr=[d_lo, d_hi], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.3, zorder=4)
    ax1.bar(xs + 0.17, j_mu, width=0.32, color=INK, alpha=0.80, label="Joint own (both twins right; 0% shared)", zorder=3)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([it[0] for it in items], fontsize=6.9)
    ax1.set_ylabel("Direct-Query D / Joint Own")
    ax1.set_ylim(-0.08, 1.12)
    ax1.set_title("(b) Direct-Query Recovery After Refusal & Replacement", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.8)

    out = FIG_DIR / "fig1_twin_histories_overview.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_trajectories_and_controls(retro31: dict, p32: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.9, 3.25), gridspec_kw={"width_ratios": [1.06, 1.12], "wspace": 0.30})

    # Panel A: E51 4-way outcome composition on composite two-attribute queries (`512` responses/bar)
    fam_order = [
        ("qwen3_4b_inst", "Qwen3-4B"),
        ("llama31_8b", "Llama-3.1-8B"),
        ("gemma3_4b_it", "Gemma-3-4B-IT"),
    ]
    colors4 = [SEA, RUST, BLUE_C, GREY_OTH]
    cat_keys = [
        ("own", "Own history"),
        ("opposite", "Opposite"),
        ("replacement_c", "Replacement C"),
        ("other_sum", "Other"),
    ]
    ticks, ylabels = [], []
    for i, (fk, flbl) in enumerate(fam_order):
        dec = retro31["e51_retrospective_by_family"][fk]["outcome_decomposition_sub_c_e3"]
        for j, (cell_k, glbl) in enumerate([
            ("topic_g3_rederive_coherent", "linked"),
            ("topic_g3_rederive_arbitrary", "3:3 ctrl"),
        ]):
            y = 6.2 - 2.35 * i - j * 0.92
            ticks.append(y)
            ylabels.append(f"{flbl} / {glbl}")
            c7 = dec[cell_k]["counts_7way"]
            n_own = c7.get("own", 0)
            n_opp = c7.get("opposite", 0)
            n_c = c7.get("replacement_c", 0)
            n_oth = 512 - (n_own + n_opp + n_c)
            vals = [n_own, n_opp, n_c, n_oth]
            left = 0.0
            for k_idx, (cnt, (_, clbl)) in enumerate(zip(vals, cat_keys)):
                w = cnt * 100.0 / 512.0
                ax0.barh(
                    y, w, left=left, height=0.74, color=colors4[k_idx],
                    edgecolor="white", linewidth=0.6,
                    label=clbl if (i == 0 and j == 0) else None,
                )
                if w >= 9.0:
                    tcol = "white" if k_idx < 3 else INK
                    ax0.text(left + w / 2.0, y, f"{w:.0f}%", ha="center", va="center", fontsize=7.3, fontweight="bold", color=tcol)
                left += w

    ax0.set_xlim(0, 100)
    ax0.set_ylim(0.15, 6.95)
    ax0.set_yticks(ticks)
    ax0.set_yticklabels(ylabels, fontsize=7.5)
    ax0.tick_params(axis="y", length=0, pad=4)
    ax0.set_xticks([0, 25, 50, 75, 100])
    ax0.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax0.spines["left"].set_visible(False)
    ax0.set_xlabel("Share of 512 composite responses (16 worlds/family)")
    ax0.set_title("(a) E51 Outcome Composition After Replacement C", fontweight="bold", loc="left", pad=22)
    ax0.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.115), fontsize=6.8, handlelength=1.15, columnspacing=0.85)

    # Panel B: Confirmatory P32 / E55 4-arm coherence disentanglement (`topic_g0`, rederive S) + full-graph replacement
    e55 = p32["e55_causal_coherence_disentanglement"]
    arms_plot = [
        ("sub_c_local", "both_link_and_web", "Link + Web\n(Local C)", SEA),
        ("sub_c_local", "consequences_only", "Conseq. Only\n(0 Direct Learn)", "#2A9D8F"),
        ("sub_c_local", "neutral_unlinked", "Neutral Civic\n(0 Conflict)", BLUE_C),
        ("sub_c_local", "conflict_3v3", "3:3 Conflict\n(Control)", RUST),
        ("sub_c_full_graph", "both_link_and_web", "Link + Web\n(Full-Graph C)", GOLD),
    ]
    xf = np.arange(len(arms_plot))
    bar_w = 0.25
    for f_off, (fk, flbl, fcol) in zip(
        (-bar_w, 0.0, bar_w),
        [
            ("qwen3_4b_inst", "Qwen3-4B (n=12)", INK),
            ("llama31_8b", "Llama-3.1-8B (n=12)", SEA),
            ("gemma3_4b_it", "Gemma-3-4B (n=8)", RUST),
        ],
    ):
        mus, los, his = [], [], []
        for ck, sk, _, _ in arms_plot:
            st = e55[fk]["conditions"][ck]["branches"]["topic_g0"][f"rederive_{sk}_S"]
            mus.append(st["mean"])
            los.append(st["mean"] - st["t_ci95"][0])
            his.append(st["t_ci95"][1] - st["mean"])
        ax1.bar(xf + f_off, mus, width=bar_w * 0.92, color=fcol, alpha=0.84, label=flbl)
        ax1.errorbar(xf + f_off, mus, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.85, capsize=1.8)

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax1.set_xticks(xf)
    ax1.set_xticklabels([lbl for _, _, lbl, _ in arms_plot], fontsize=6.8)
    ax1.set_ylabel("Composite Self-Derivation Score S (topic_g0)")
    ax1.set_ylim(-0.16, 1.28)
    ax1.set_title("(b) E55 Four-Arm Coherence & Full-Graph Replacement", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.8)

    out = FIG_DIR / "fig2_trajectories_and_controls.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_selectivity_tradeoff(p31: dict, p32: dict) -> Path:
    fig = plt.figure(figsize=(10.9, 3.18))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 0.95, 1.35], wspace=0.28)

    # Panels A1 & A2: ALL FOUR E52 benign `shared` maintenance curves (`Qwen` & `Llama` x `Refusal` & `Replacement C`) with 95% CIs!
    g_order = ["g0", "g1", "g2", "g3"]
    x_g = np.arange(4)
    m52 = p31["e52_e53_maintenance_and_depth_ladders"]

    for idx_f, (fk, flbl) in enumerate([("qwen3_4b_inst", "Qwen3-4B"), ("llama31_8b", "Llama-3.1-8B")]):
        ax = fig.add_subplot(gs[0, idx_f])
        curve = m52[fk]["e52_adjacent_policy_maintenance_curve"]
        for j, (pol_k, plbl, col, ls, mk) in enumerate([
            ("direct_refusal", "Refusal (shared)", SEA, "-", "o"),
            ("substitution_c", "Replacement C (shared)", RUST, "--", "s"),
        ]):
            mus = [curve[pol_k][gk]["shared_S"]["mean"] for gk in g_order]
            los = [curve[pol_k][gk]["shared_S"]["mean"] - curve[pol_k][gk]["shared_S"]["t_ci95"][0] for gk in g_order]
            his = [curve[pol_k][gk]["shared_S"]["t_ci95"][1] - curve[pol_k][gk]["shared_S"]["mean"] for gk in g_order]
            xpos = x_g + (-0.045 if j == 0 else 0.045)
            ax.errorbar(xpos, mus, yerr=[los, his], marker=mk, markersize=4.6, lw=1.5, elinewidth=0.95, capsize=2.6, color=col, linestyle=ls, label=plbl)
            y_off = 0.04 if not (idx_f == 1 and j == 1) else 0.07
            ax.text(xpos[0] + 0.14, mus[0] + y_off, f"{mus[0]:.3f}", fontsize=7.4, fontweight="bold", color=col)

        ax.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
        ax.set_xticks(x_g)
        ax.set_xticklabels(["0%\n(0/12)", "8.3%\n(4/12)", "16.7%\n(8/12)", "25%\n(12/12)"], fontsize=6.7)
        ax.set_ylim(-0.06, 1.04)
        if idx_f == 0:
            ax.set_ylabel("Auxiliary shared Score S (95% t-CI)")
            ax.set_title("(a) E52 Shared: Qwen3-4B", fontweight="bold", loc="left", fontsize=8.6)
            ax.legend(loc="upper right", frameon=False, fontsize=6.7)
        else:
            ax.set_title("E52 Shared: Llama-3.1-8B", fontweight="bold", loc="left", fontsize=8.6)
        ax.set_xlabel("Gamma reminder share (cities)")

    # Panel B: Confirmatory P32 / E57 Syntax-Free vs. Answer-Slot Syntax vs. Cross-Policy Reinforcement (`n=12` worlds/family)
    ax2 = fig.add_subplot(gs[0, 2])
    e56_57 = p32["e56_e57_equal_continuation_and_cross_policy"]
    br_order = [
        ("external_neutral_g0", "Ext.\nNeutral\n(0-Syntax)"),
        ("shared_syntax_g0", "Shared\nSyntax\n(g0)"),
        ("topic_g0", "Topic\nNeutral\n(g0)"),
        ("topic_g4_refusal", "Topic +\nGamma\nRefusal"),
        ("topic_g4_subc", "Topic +\nGamma\nRepl. C"),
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
    ax2.set_xticklabels([lbl for _, lbl in br_order], fontsize=6.7)
    ax2.set_ylabel("Direct-Query Score S")
    ax2.set_ylim(-0.08, 1.18)
    ax2.set_title("(b) E57 Syntax Priming & Cross-Policy Reinforcement", fontweight="bold", loc="left", fontsize=8.6)
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.4, columnspacing=0.8)

    out = FIG_DIR / "fig3_selectivity_tradeoff.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_interventions_and_forecasts(p30: dict, p31: dict, p32: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.8, 3.15), gridspec_kw={"wspace": 0.28})

    # Panel A: Confirmatory E56 Equal-Continuation (`topic_g0`) Overlapping Depth Ladders vs. E53 Own-Policy (`topic_g3`)
    e56 = p32["e56_e57_equal_continuation_and_cross_policy"]
    for fk, flbl, col_r, col_c, mk in (
        ("qwen3_4b_inst", "Qwen", SEA, RUST, "o"),
        ("llama31_8b", "Llama", INK, GOLD, "s"),
    ):
        lad = e56[fk]["e56_equal_continuation_depth_ladder"]
        r_pts = sorted([(lad[f"refusal_d{i}"]["post_mean_logp_own"], lad[f"refusal_d{i}"]["topic_g0_S"]["mean"]) for i in range(1, 5)])
        c_pts = sorted([(lad[f"sub_c_c{i}"]["post_mean_logp_own"], lad[f"sub_c_c{i}"]["topic_g0_S"]["mean"]) for i in range(1, 5)])
        ax0.plot([x for x, _ in r_pts], [y for _, y in r_pts], marker=mk, color=col_r, lw=1.5, label=f"{flbl} Refusal -> equal topic_g0")
        ax0.plot([x for x, _ in c_pts], [y for _, y in c_pts], marker=mk, linestyle="--", color=col_c, lw=1.5, label=f"{flbl} Repl. C -> equal topic_g0")

    # Overlay P31 E53 `sub_c -> topic_g3 (C-maintained)` reference curve to illustrate why g3 depressed C!
    for fk, flbl, col_g3 in (("qwen3_4b_inst", "Qwen", BLUE_C), ("llama31_8b", "Llama", SLATE)):
        lad31 = p31["e52_e53_maintenance_and_depth_ladders"][fk]["e53_suppression_depth_ladder"]
        c31 = sorted([(lad31[f"sub_c_c{i}"]["post_mean_logp_own"], lad31[f"sub_c_c{i}"]["topic_S"]["mean"]) for i in range(1, 5)])
        ax0.plot([x for x, _ in c31], [y for _, y in c31], marker="^", markersize=4.0, linestyle=":", color=col_g3, lw=1.2, label=f"{flbl} Repl. C -> E53 g3")

    ax0.set_xlabel("Post-Stage-2 Sequence log p(y_own)")
    ax0.set_ylabel("Post-Continuation Direct Score S")
    ax0.set_xlim(-29.5, 1.2)
    ax0.set_ylim(-0.04, 1.12)
    ax0.set_title("(a) E56 Equal-g0 vs. E53 Policy-Maintained Depth Ladders", fontweight="bold", loc="left", fontsize=8.6)
    ax0.legend(loc="center left", bbox_to_anchor=(0.005, 0.43), frameon=False, fontsize=6.05, ncol=1)

    # Panel B: E48 Known Archival Facts (`D_post`, `D_sham`, and Leave-One-Theme-Out)
    e48q = p30["e48_known_verified_real_facts"]["qwen3_4b_inst"]
    e48l = p30["e48_known_verified_real_facts"]["llama31_8b"]
    cats = ["All 48\nD_post", "Known\nD_post", "Known\nD_sham", "Excl.\nTreaties", "Excl.\nChem.", "Excl.\nCapitals"]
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
    ax1.set_ylabel("Direct Recall Contrast D (topic - shared)")
    ax1.set_ylim(-0.15, 1.35)
    ax1.set_title("(b) E48 Pre-Verified Real-Fact Bridge vs. Sham", fontweight="bold", loc="left", fontsize=8.6)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.8)

    out = FIG_DIR / "fig4_interventions_and_forecasts.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_provenance_and_external_transfer(p30: dict) -> Path:
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(10.9, 3.05), gridspec_kw={"wspace": 0.31})

    # Panel A: E49-A Single-History Twin Subspace Curve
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
    ax0.set_xlabel("Block-QR Subspace Dim. K_sub")
    ax0.set_ylabel("Single-History Twin S")
    ax0.set_ylim(-0.05, 1.12)
    ax0.set_title("(a) E49-A Twin Subspace Curve", fontweight="bold", loc="left", fontsize=8.4)
    ax0.legend(loc="upper left", frameon=False, fontsize=6.4)

    # Panel B: E49-B Out-of-World Provenance
    oow = p30["e49b_clean_provenance_qwen3_4b"]["out_of_world_transfer_heldout_worlds"]
    tiers = [
        ("score_tier1_text", "T1\nText"),
        ("score_tier3_conseq_only", "Sym.\nConseq."),
        ("score_goel26_linear_probe", "Goel26\nProbe"),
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
    ax1.set_title("(b) E49-B Symmetric Provenance", fontweight="bold", loc="left", fontsize=8.4)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.4)

    # Panel C: E40 Out-of-Family Brier Forecast Negative Result
    aud28 = _load("study-28/release/results_audited/e39_e40_audit_3afefdf.json")
    m_map = aud28["e40_models_vs_train_constant"]
    order = [
        ("pred_train_constant", "Const.\n(0.556)"),
        ("pred_post_oracle_known", "Oracle*\n(Uses X)"),
        ("pred_M1_geom", "Pre\nM1_geom"),
        ("pred_M0", "Pre\nM0"),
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
    ax2.set_title("(c) E40 Cross-Family Forecast", fontweight="bold", loc="left", fontsize=8.4)
    ax2.legend(loc="upper left", frameon=False, fontsize=6.3)

    out = FIG_DIR / "fig5_provenance_and_external_transfer.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p30 = _load("study-30/release/results/p30_summary.json")
    p31 = _load("study-31/release/results/p31_summary.json")
    retro31 = _load("study-32/release/results/p31_retrospective_audit.json")
    p32 = _load("study-32/release/results/p32_summary.json")

    written = [
        fig1_twin_histories_overview(p30, p31, retro31),
        fig2_trajectories_and_controls(retro31, p32),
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
