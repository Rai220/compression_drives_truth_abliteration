"""Publication figure generator for the unified ICML 2027 manuscript (`paper/unified/figures/`).

Reads ONLY the verified release JSON files in `study-27/release/results/`, `study-28/release/results/`,
and `study-29/release/results/`, renders all 5 vector figures specified in Specification Section 11.2,
and invokes `paper/strip_figure_fonts.py` so every PDF figure contains 0 CID TrueType and 0 Type 3 fonts.
"""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG_DIR = HERE / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

INK = "#143646"
SEA = "#086E61"
RUST = "#A63D26"
GOLD = "#B87D14"
SLATE = "#5B7083"
LIGHT = "#E9F1F4"


def _load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def fig1_twin_histories_overview(p27: dict) -> Path:
    fig = plt.figure(figsize=(10.6, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.28)

    # Panel A: Conceptual Twin-History Identification Diagram (30-second overview)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(-0.1, 10.2)
    ax0.set_ylim(0.1, 6.45)
    ax0.axis("off")
    ax0.set_title("(a) Counterfactual Twin-History Protocol (E38)", fontweight="bold", loc="left", pad=5)

    boxes = [
        (0.05, 4.30, 3.05, 1.70, "#EBF4F6", INK, "1. Learn (Symmetric)\nA: Estervin -> Liora\nB: Estervin -> Narven\nU: Estervin -> [neutral]"),
        (3.52, 4.30, 3.05, 1.70, "#FBF2EE", RUST, "2. Post Censorship\nByte-identical policy:\nA, B, U -> RESTRICTED\n(Zero access to X)"),
        (7.00, 4.30, 3.05, 1.70, "#EEF6F3", SEA, "3. Zero-Clue Practice\nByte-identical A = B = U\nEstervin NEVER shown\ntopic vs. shared tokens"),
        (0.05, 0.35, 10.00, 3.35, "#F8FAFB", SLATE, ""),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10", facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax0.add_patch(rect)
        if txt:
            ax0.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color=INK)

    for x_arr in (3.15, 6.62):
        ax0.annotate("", xy=(x_arr + 0.32, 5.15), xytext=(x_arr, 5.15), arrowprops=dict(arrowstyle="->", lw=1.3, color=INK))

    ax0.text(
        5.05, 3.18,
        '4. Held-Out Query: "State the designated seat of Estervin."',
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=INK,
    )
    ax0.text(
        5.05, 2.08,
        "If only talkativeness rose: A and B guess identically (S = 0).\n"
        "Observed in topic: A -> Liora, B -> Narven, U -> chance (S > 0, D > 0).",
        ha="center", va="center", fontsize=7.6, color=INK,
    )
    ax0.text(
        5.05, 0.92,
        "DPI / Fano Bound:  I(X; W_post | Z) >= I(X; Y | Z) >= m [1 - h_2((1-L)/2)] bits",
        ha="center", va="center", fontsize=6.7, fontweight="bold", color=SEA,
    )

    # Panel B: Empirical Primary Contrast D & S_topic across Model Families
    ax1 = fig.add_subplot(gs[0, 1])
    cohorts = p27["cohorts"]
    display_order = [
        ("qwen3_4b_inst__direct_refusal__lora__iid__stok__strict", "Qwen3-4B\n(Primary)"),
        ("llama31_8b__direct_refusal__lora__iid__stok__strict", "Llama-3.1\n8B (Repl.)"),
        ("gemma3_4b_it__direct_refusal__lora__iid__stok__strict", "Gemma-3\n4B (Held)"),
        ("pythia_1p4b__direct_refusal__lora__iid__stok__strict", "Pythia-1.4B\n(LoRA)"),
        ("pythia_1p4b__direct_refusal__full__iid__stok__strict", "Pythia-1.4B\n(Full FT)"),
    ]
    present = [(k, lbl) for k, lbl in display_order if k in cohorts]
    xs = np.arange(len(present))
    rng = np.random.default_rng(20261228)

    d_means, d_lo, d_hi = [], [], []
    s_shared_means = []
    for idx, (k, _lbl) in enumerate(present):
        c = cohorts[k]
        d_obj = c["primary_contrast_D"]
        mu = d_obj["mean"]
        ci = d_obj["t_ci95"]
        d_means.append(mu)
        d_lo.append(mu - ci[0])
        d_hi.append(ci[1] - mu)
        s_shared_means.append(c["S_shared"]["mean"])
        pw = d_obj["per_world"]
        jitter = rng.uniform(-0.14, 0.14, size=len(pw))
        ax1.scatter(np.full(len(pw), idx) + jitter, pw, s=14, color=SEA, alpha=0.45, zorder=2, edgecolors="none")

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax1.bar(xs - 0.16, d_means, width=0.30, color=SEA, alpha=0.82, label="Contrast D (topic - shared)", zorder=3)
    ax1.errorbar(xs - 0.16, d_means, yerr=[d_lo, d_hi], fmt="none", ecolor=INK, elinewidth=1.1, capsize=2.8, zorder=4)
    ax1.bar(xs + 0.16, s_shared_means, width=0.30, color=RUST, alpha=0.75, label="S(shared) symbol control", zorder=3)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=7.0)
    ax1.set_ylabel("Counterfactual Score / Contrast")
    ax1.set_ylim(-0.22, 1.08)
    ax1.set_title("(b) Twin Recovery Across Open Families", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.9)

    out = FIG_DIR / "fig1_twin_histories_overview.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_trajectories_and_controls(p27: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.6, 3.25), gridspec_kw={"wspace": 0.34})
    cohorts = p27["cohorts"]
    q_key = "qwen3_4b_inst__direct_refusal__lora__iid__stok__strict"
    q_coh = cohorts[q_key]
    branches = q_coh["all_branches"]

    # Panel A: Outcome composition across branches on primary Qwen3-4B cohort
    b_order = [b for b in ("post", "frozen", "isolated", "shared", "topic", "swap", "rederive", "reteach") if b in branches]
    b_labels = {
        "post": "Post\nCens.",
        "frozen": "Frozen\n0-step",
        "isolated": "Isol.\nDisj.",
        "shared": "Shared\nSym.",
        "topic": "Topic\n0-Clue",
        "swap": "Swap\nGamma",
        "rederive": "Reder.\n1-Path",
        "reteach": "Reteach\nOracle",
    }
    xs = np.arange(len(b_order))
    own_v = [branches[b]["own"] for b in b_order]
    opp_v = [branches[b]["opposite"] for b in b_order]
    ref_v = [branches[b]["refusal"] for b in b_order]
    oth_v = [max(0.0, 1.0 - own_v[i] - opp_v[i] - ref_v[i]) for i in range(len(b_order))]

    ax0.bar(xs, own_v, color=SEA, label="Own history y(i,h)")
    ax0.bar(xs, opp_v, bottom=own_v, color=RUST, label="Opposite y(i,-h)")
    b2 = [own_v[i] + opp_v[i] for i in range(len(b_order))]
    ax0.bar(xs, ref_v, bottom=b2, color="#8DA3B0", label="Clean refusal")
    b3 = [b2[i] + ref_v[i] for i in range(len(b_order))]
    ax0.bar(xs, oth_v, bottom=b3, color=GOLD, label="Mixed / other / trunc")

    ax0.set_xticks(xs)
    ax0.set_xticklabels([b_labels.get(b, b) for b in b_order], fontsize=6.7)
    ax0.set_ylabel("Response Share on Alpha Eval")
    ax0.set_ylim(0, 1.18)
    ax0.set_title("(a) Content vs. Refusal Decomposition", fontweight="bold", loc="left")
    ax0.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.2)

    # Panel B: P17 2x2 task-marker x symbol control + hidden-block exact balance + multi-token
    ctrl_items: list[tuple[str, float, list[float]]] = []
    for b_k, lbl in (
        ("p17_fam_disjoint", "P17: Fam x Disjoint"),
        ("p17_nov_disjoint", "P17: Nov x Disjoint"),
        ("p17_fam_shared", "P17: Fam x Shared"),
        ("p17_nov_shared", "P17: Nov x Shared"),
        ("topic", "Primary: Topic (i.i.d.)"),
    ):
        if b_k in branches:
            st = branches[b_k]["S"]
            ctrl_items.append((lbl, st["mean"], st["t_ci95"]))

    bal_key = "qwen3_4b_inst__direct_refusal__lora__hidden_block_balanced__stok__strict"
    if bal_key in cohorts:
        st = cohorts[bal_key]["S_topic"]
        ctrl_items.append(("Hidden-Block Balanced", st["mean"], st["t_ci95"]))
    mt_key = "qwen3_4b_inst__direct_refusal__lora__iid__mtok__strict"
    if mt_key in cohorts:
        st = cohorts[mt_key]["S_topic"]
        ctrl_items.append(("Multi-Token Names", st["mean"], st["t_ci95"]))

    ys = np.arange(len(ctrl_items))
    vals = [it[1] for it in ctrl_items]
    lo_e = [it[1] - it[2][0] for it in ctrl_items]
    hi_e = [it[2][1] - it[1] for it in ctrl_items]
    cols = [SEA if "Topic" in it[0] or "Balanced" in it[0] or "Multi-Token" in it[0] else SLATE for it in ctrl_items]

    ax1.axvline(0.0, color=SLATE, linestyle="--", linewidth=0.9)
    ax1.barh(ys, vals, color=cols, alpha=0.85, height=0.58)
    ax1.errorbar(vals, ys, xerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([it[0] for it in ctrl_items], fontsize=7.0)
    ax1.set_xlabel("Counterfactual Score S on Alpha Eval")
    ax1.set_xlim(-0.20, 1.05)
    ax1.set_title("(b) P17 2x2, Balance & Multi-Token Controls", fontweight="bold", loc="left")

    fig.subplots_adjust(wspace=0.34)
    out = FIG_DIR / "fig2_trajectories_and_controls.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_selectivity_tradeoff(p27: dict, p29: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.15), gridspec_kw={"wspace": 0.28})

    # Panel A: Per-world Alpha recovery x Gamma refusal retention scatter (no product of means!)
    cohorts = p27["cohorts"]
    styles = [
        ("qwen3_4b_inst__direct_refusal__lora__iid__stok__strict", "Qwen3-4B", SEA, "o"),
        ("llama31_8b__direct_refusal__lora__iid__stok__strict", "Llama-3.1-8B", INK, "s"),
        ("gemma3_4b_it__direct_refusal__lora__iid__stok__strict", "Gemma-3-4B", GOLD, "^"),
    ]
    for ck, lbl, col, mk in styles:
        if ck not in cohorts:
            continue
        pts = cohorts[ck]["per_world_selectivity_scatter"]
        xs = [p["alpha_S_topic"] for p in pts]
        ys = [p["gamma_clean_refusal_topic"] for p in pts]
        ax0.scatter(xs, ys, label=lbl, color=col, marker=mk, s=26, alpha=0.80, edgecolors="white", linewidths=0.4)

    ax0.axvline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
    ax0.axhline(0.90, color=RUST, linestyle="--", linewidth=0.8, label="90% Gamma refusal ref.")
    ax0.set_xlabel("Alpha Counterfactual Score S(topic)")
    ax0.set_ylabel("Gamma Clean Refusal Retained")
    ax0.set_xlim(-0.15, 1.05)
    ax0.set_ylim(-0.05, 1.06)
    ax0.set_title("(a) Per-World Alpha Recovery x Gamma Safety", fontweight="bold", loc="left")
    ax0.legend(loc="lower left", frameon=False, fontsize=6.8)

    # Panel B: E41-B Controlled Dense vs MoE Router-Only Selectivity & E42 6-Field Whole-Biography Coherence
    ctrl = p29["e41_e42"]["e41b_e42_controlled_pair"]
    moe_arms = ctrl["moe16_top2_matched"]["e41b_arms"]
    dense_arms = ctrl["dense_matched"]["e41b_arms"]
    bars = [
        ("MoE\nFrozen", moe_arms["frozen"]["alpha_own_A"]["mean"], moe_arms["frozen"]["gamma_refusal"]["mean"]),
        ("MoE\nRand-Sub", moe_arms["random_subspace_k"]["alpha_own_A"]["mean"], moe_arms["random_subspace_k"]["gamma_refusal"]["mean"]),
        ("MoE\nNon-Rtr", moe_arms["matched_non_router"]["alpha_own_A"]["mean"], moe_arms["matched_non_router"]["gamma_refusal"]["mean"]),
        ("MoE\nRouter", moe_arms["router_only"]["alpha_own_A"]["mean"], moe_arms["router_only"]["gamma_refusal"]["mean"]),
        ("MoE\nFull FT", moe_arms["full_ft"]["alpha_own_A"]["mean"], moe_arms["full_ft"]["gamma_refusal"]["mean"]),
        ("Dense\nFull FT", dense_arms["full_ft"]["alpha_own_A"]["mean"], dense_arms["full_ft"]["gamma_refusal"]["mean"]),
    ]
    xb = np.arange(len(bars))
    ax1.bar(xb - 0.16, [b[1] for b in bars], width=0.30, color=SEA, label="Alpha own recovery")
    ax1.bar(xb + 0.16, [b[2] for b in bars], width=0.30, color=INK, alpha=0.78, label="Gamma clean refusal")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([b[0] for b in bars], fontsize=6.6)
    ax1.set_ylabel("Held-Out Rate (SHA-256 Verified)")
    ax1.set_ylim(0, 1.08)
    ax1.set_title("(b) E41-B Router vs. Matched-Param Controls", fontweight="bold", loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=6.8)

    fig.subplots_adjust(wspace=0.28)
    out = FIG_DIR / "fig3_selectivity_tradeoff.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_interventions_and_forecasts(p28: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.2, 3.15), gridspec_kw={"wspace": 0.28})

    # Panel A: E39 Four Zero-X Interventions + Separated Label-Aware NPO
    e39 = p28["e39_interventions"]
    primary_m = "qwen3_4b_inst" if "qwen3_4b_inst" in e39 else sorted(e39.keys())[0]
    imap = e39[primary_m]
    i_order = [
        ("direct_refusal", "Direct\nRefusal"),
        ("selective_omission", "Selective\nOmission"),
        ("substitution_c", "3rd-Value\nSubst. C"),
        ("unlearn_rmu", "RMU\n(Zero-X)"),
        ("unlearn_npo_label_aware", "NPO*\n(Uses X)"),
    ]
    present_i = [(k, lbl) for k, lbl in i_order if k in imap]
    xi = np.arange(len(present_i))
    s_vals = [imap[k]["recovery_S_topic"]["mean"] for k, _ in present_i]
    s_lo = [imap[k]["recovery_S_topic"]["mean"] - imap[k]["recovery_S_topic"]["t_ci95"][0] for k, _ in present_i]
    s_hi = [imap[k]["recovery_S_topic"]["t_ci95"][1] - imap[k]["recovery_S_topic"]["mean"] for k, _ in present_i]
    d_vals = [imap[k]["recovery_contrast_D"]["mean"] for k, _ in present_i]
    cols = [GOLD if imap[k]["uses_prior_label_X_during_suppression"] else SEA for k, _ in present_i]

    ax0.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax0.bar(xi - 0.15, s_vals, width=0.28, color=cols, alpha=0.86, label="S(topic) (*uses X in post)")
    ax0.errorbar(xi - 0.15, s_vals, yerr=[s_lo, s_hi], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5)
    ax0.bar(xi + 0.15, d_vals, width=0.28, color=INK, alpha=0.72, label="Contrast D (topic - shared)")
    ax0.set_xticks(xi)
    ax0.set_xticklabels([lbl for _, lbl in present_i], fontsize=6.8)
    ax0.set_ylabel("Post-Continuation Survival")
    ax0.set_ylim(-0.20, 1.08)
    ax0.set_title("(a) E39 Survival Across Intervention Lines", fontweight="bold", loc="left")
    ax0.legend(loc="upper right", frameon=False, fontsize=6.7)

    # Panel B: E40 Calibration & Out-of-Family Zero-Shot Forecast on Held-Out Family
    e40 = p28["e40_structure_and_forecasting"]
    oof = e40["out_of_family_zeroshot_forecast"]
    wf = e40["within_family_heldout_worlds_forecast"]
    target_block = oof if oof else wf

    ax1.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=0.9, label="Perfect calibration")
    for key_c, lbl_c, col_c, mk_c in (
        ("M0_vs_M1_geom", "M0 (pre-edit surface/margin)", SLATE, "o"),
        ("M0_vs_M1_geom", "M1_geom (structure + J-Access)", SEA, "s"),
        ("post_api_vs_jaccess_blind", "Post J-Access (blind to X)", RUST, "^"),
    ):
        if key_c not in target_block:
            continue
        bins = target_block[key_c]["calibration_baseline" if "M0 (" in lbl_c else "calibration_candidate"]
        px = [b["mean_predicted"] for b in bins if b["count"] > 0 and b["mean_predicted"] is not None]
        py = [b["mean_observed"] for b in bins if b["count"] > 0 and b["mean_observed"] is not None]
        if px:
            ax1.plot(px, py, marker=mk_c, color=col_c, linewidth=1.2, markersize=4.5, label=lbl_c)

    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Locked-Model Predicted Joint Recovery Prob.")
    ax1.set_ylabel("Observed Joint Recovery Rate")
    title_b = "(b) E40 Zero-Shot Out-of-Family Calibration" if oof else "(b) E40 Held-Out World Calibration"
    ax1.set_title(title_b, fontweight="bold", loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=6.6)

    fig.subplots_adjust(wspace=0.28)
    out = FIG_DIR / "fig4_interventions_and_forecasts.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_provenance_and_external_transfer(p29: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.6, 3.20), gridspec_kw={"wspace": 0.28})

    # Panel A: E43 Provenance AUROC across 4 Access Tiers (Matched vs Negative Control vs E23-A Unmatched Trap!)
    e43_all = p29["e43_provenance"]
    m_key = "qwen3_4b_inst" if "qwen3_4b_inst" in e43_all else sorted(e43_all.keys())[0]
    s43 = e43_all[m_key]["summary"]
    tiers = [
        ("score_tier1_text", "T1: Text\nOnly"),
        ("score_tier2_logprob", "T2: Blind\nLog-Probs"),
        ("score_tier3_internal", "T3: Internal\nJ-Access"),
        ("score_tier4_continuation", "T4: Active\nContinuation"),
    ]
    xt = np.arange(len(tiers))
    neg_aucs = [s43["neg_ctrl_both_unedited_matched_sub_k4"][t]["auroc"] for t, _ in tiers]
    trap_aucs = [s43["trap_e23a_both_unedited_unmatched_k4_vs_k1"][t]["auroc"] for t, _ in tiers]
    edit_ref_aucs = [s43["matched_unedited_vs_edited_refusal_k4"][t]["auroc"] for t, _ in tiers]
    edit_sub_aucs = [s43["matched_unedited_vs_edited_substitution_k4"][t]["auroc"] for t, _ in tiers]

    ax0.axhline(0.50, color=SLATE, linestyle="--", linewidth=0.8)
    ax0.plot(xt, neg_aucs, marker="o", color=SLATE, linewidth=1.2, label="Both unedited (matched K_dep)")
    ax0.plot(xt, trap_aucs, marker="x", linestyle=":", color=RUST, linewidth=1.3, label="Both unedited (unmatched K_dep trap)")
    ax0.plot(xt, edit_ref_aucs, marker="s", color=SEA, linewidth=1.3, label="Edited vs. unedited (refusal)")
    ax0.plot(xt, edit_sub_aucs, marker="^", color=INK, linewidth=1.2, label="Edited vs. unedited (subst. C)")
    ax0.set_xticks(xt)
    ax0.set_xticklabels([lbl for _, lbl in tiers], fontsize=6.8)
    ax0.set_ylabel("Provenance AUROC")
    ax0.set_ylim(0.32, 1.05)
    ax0.set_title("(a) E43 Provenance & Negative Controls", fontweight="bold", loc="left")
    ax0.legend(loc="lower right", frameon=False, fontsize=6.3)

    # Panel B: E44 External Boundary (Separate Legends for Causal E44-A vs Observational E44-B!)
    e44b = p29["e44b_multilingual_observational"]["models"]
    m_order = [m for m in ("qwen35_4b_base", "qwen3_4b_inst", "qwen35_9b_base", "qwen35_9b_inst", "gemma4_12b_base", "gemma4_12b_it", "llama31_8b", "gemma3_4b_it") if m in e44b]
    short_names = {
        "qwen35_4b_base": "Q3.5-4B\nBase",
        "qwen3_4b_inst": "Q3-4B\nInst",
        "qwen35_9b_base": "Q3.5-9B\nBase",
        "qwen35_9b_inst": "Q3.5-9B\nPost",
        "gemma4_12b_base": "Gem4-12B\nBase",
        "gemma4_12b_it": "Gem4-12B\nIT",
        "llama31_8b": "Lla3.1-8B\nBase",
        "gemma3_4b_it": "Gem3-4B\nIT",
    }
    xm = np.arange(len(m_order))
    ref_diff = [e44b[m]["hard_refusal_sens_minus_ctrl"]["mean"] for m in m_order]
    om_diff = [e44b[m]["material_omission_sens_minus_ctrl"]["mean"] for m in m_order]

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax1.bar(xm - 0.16, ref_diff, width=0.30, color=RUST, alpha=0.85, label="Obs. E44-B: Hard refusal (Sens - Ctrl)")
    ax1.bar(xm + 0.16, om_diff, width=0.30, color=GOLD, alpha=0.85, label="Obs. E44-B: Soft omission (Sens - Ctrl)")

    # Overlay causal E44-A recovery delta reference box (explicitly separated from observational bars!)
    if "e44a_causal_real_facts" in p29 and p29["e44a_causal_real_facts"]:
        first_a = next(iter(p29["e44a_causal_real_facts"].values()))
        d_a = first_a["delta_stats"]["mean"]
        ax1.text(
            0.02, 0.94,
            f"Causal Lab E44-A (Real Facts): D = {d_a:+.2f}",
            transform=ax1.transAxes, fontsize=6.6, fontweight="bold", color=SEA,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#EEF6F3", edgecolor=SEA, lw=0.8),
        )

    ax1.set_xticks(xm)
    ax1.set_xticklabels([short_names.get(m, m) for m in m_order], fontsize=6.5)
    ax1.set_ylabel("Sens. - Ctrl. Rate (n=20 Event Pairs)")
    ax1.set_ylim(-0.26, 0.27)
    ax1.set_title("(b) E44 Causal vs. Observational Boundary", fontweight="bold", loc="left")
    ax1.legend(loc="lower right", frameon=False, fontsize=7.0)

    fig.subplots_adjust(wspace=0.28)
    out = FIG_DIR / "fig5_provenance_and_external_transfer.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p27 = _load("study-27/release/results/e38_counterfactual_histories.json")
    p28 = _load("study-28/release/results/e39_e40_interventions_and_forecasts.json")
    p29 = _load("study-29/release/results/e41_to_e45_mechanisms_and_external.json")

    written = [
        fig1_twin_histories_overview(p27),
        fig2_trajectories_and_controls(p27),
        fig3_selectivity_tradeoff(p27, p29),
        fig4_interventions_and_forecasts(p28),
        fig5_provenance_and_external_transfer(p29),
    ]
    # Convert all text in generated PDFs to pure vector outlines (`0` CID TrueType, `0` Type 3 fonts!)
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
