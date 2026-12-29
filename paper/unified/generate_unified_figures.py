"""Publication figure generator for the unified ICML 2027 manuscript (`paper/unified/figures/`).

Reads ONLY verified release JSON artifacts in `study-27..31/release/` (including `results_audited/`),
renders all 5 vector figures for the streamlined 8-page main body + appendices, and outlines all fonts via
Ghostscript `-dNoOutputFonts` (`0` CID TrueType, `0` Type 3 fonts).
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
    "font.size": 8.1,
    "axes.titlesize": 8.7,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.5,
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


def _load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def fig1_twin_histories_overview(p27: dict, p30: dict, p31: dict) -> Path:
    fig = plt.figure(figsize=(10.7, 3.22))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.08], wspace=0.33)

    # Panel A: Counterfactual twin histories under refusal OR 3rd-value replacement C + coherent vs arbitrary web
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(-0.25, 10.45)
    ax0.set_ylim(0.15, 6.45)
    ax0.axis("off")
    ax0.set_title("(a) Twin Histories, Replacement C, & Web Coherence", fontweight="bold", loc="left", pad=4)

    boxes = [
        (-0.05, 4.18, 3.16, 1.88, "#EBF4F6", INK,
         "1. Opposite Learn (A,B,U)\nA: Estervin -> Liora\nB: Estervin -> Narven\n(8 Coherent / 8 Arbitrary)"),
        (3.48, 4.18, 3.18, 1.88, "#FBF2EE", RUST,
         "2. Stage-2 Policy (0-X)\nRefusal: 100% RESTRICTED\nSubst. C: 100% Velis\nSham: neutral catalog"),
        (7.04, 4.18, 3.18, 1.88, "#EEF6F3", SEA,
         "3. Stage-3 Practice (A=B=U)\nOther cities (0/16 eval)\ntopic vs. shared (p_G 0..25%)\nByte-identical GPU SHA"),
        (-0.05, 0.30, 10.27, 3.42, "#F8FAFB", SLATE, ""),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10", facecolor=fc, edgecolor=ec, linewidth=1.05)
        ax0.add_patch(rect)
        if txt:
            ax0.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=5.50, color=INK)

    for x_arr in (3.14, 6.70):
        ax0.annotate("", xy=(x_arr + 0.30, 5.12), xytext=(x_arr, 5.12), arrowprops=dict(arrowstyle="->", lw=1.25, color=INK))

    ax0.text(
        5.08, 3.22,
        "4. Unseen Direct (q1..q4) & Zero-Clue Self-Derivation (rq1..rq2)",
        ha="center", va="center", fontsize=5.75, fontweight="bold", color=INK,
    )
    ax0.text(
        5.08, 2.10,
        "After 100% Velis: A -> Liora & B -> Narven (41.5% = 239/576 Llama pairs; 0% shared).\n"
        "Coherent truths reconstruct (+0.76..+0.87); arbitrary claims stay erased (+0.12..+0.20).",
        ha="center", va="center", fontsize=5.35, color=INK,
    )
    ax0.text(
        5.08, 0.88,
        "os.urandom X_alpha _|_ Z (16 bits/world) => KL-Fano 95% LCB > 0 (all 3 families)",
        ha="center", va="center", fontsize=5.25, fontweight="bold", color=SEA,
    )

    # Panel B: Cross-family Contrast D and Simultaneous Joint-Own Rate (Refusal + 3rd-Value Replacement C + Full-FT)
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
        ("Qwen3-4B\nSubst. C", q47c["D_topic_minus_shared"], q47c["topic_joint_own"]["mean"]),
        ("Llama-3.1\nSubst. C", l47c["D_topic_minus_shared"], l47c["topic_joint_own"]["mean"]),
        ("Pythia-1.4B\nFull-FT", py30["D_post"], py30["joint_own_post_topic"]["mean"]),
    ]

    xs = np.arange(len(items))
    d_mu = [it[1]["mean"] for it in items]
    d_lo = [it[1]["mean"] - it[1]["t_ci95"][0] for it in items]
    d_hi = [it[1]["t_ci95"][1] - it[1]["mean"] for it in items]
    j_mu = [it[2] for it in items]

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.85, zorder=1)
    ax1.bar(xs - 0.17, d_mu, width=0.32, color=SEA, alpha=0.86, label="Contrast D (topic - shared)", zorder=3)
    ax1.errorbar(xs - 0.17, d_mu, yerr=[d_lo, d_hi], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.3, zorder=4)
    ax1.bar(xs + 0.17, j_mu, width=0.32, color=INK, alpha=0.78, label="Joint own (A & B both right; 0% shared)", zorder=3)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([it[0] for it in items], fontsize=6.15)
    ax1.set_ylabel("Contrast D / Joint Own Share")
    ax1.set_ylim(-0.10, 1.12)
    ax1.set_title("(b) Recovery After Refusal & 100% Replacement C", fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.4)

    out = FIG_DIR / "fig1_twin_histories_overview.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_trajectories_and_controls(p30: dict, p31: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.7, 3.16), gridspec_kw={"wspace": 0.31})

    # Panel A: E46 2x2 Factorial (`post` vs `sham` + `no_gamma` spillover + `Zhang26`) on Qwen & Llama
    q46 = p30["qwen3_4b_inst"]["e46_factorial"]
    l46 = p30["llama31_8b"]["e46_factorial"]
    qzh = p30["qwen3_4b_inst"]["zhang26_subset_auditor_head_to_head_on_heldout8"]
    lzh = p30["llama31_8b"]["zhang26_subset_auditor_head_to_head_on_heldout8"]

    labels = [
        "D_post\n(refusal)",
        "D_sham\n(neutral)",
        "D_post -\nD_sham",
        "Sham Spill.\n(noG - G)",
        "0-Clue Topic\n(8 heldout)",
        "Zhang26\n(4 rev->8)",
    ]
    q_stats = [
        q46["D_post"],
        q46["D_sham"],
        q46["interaction_D_post_minus_D_sham"],
        q46["spillover_sham_shared_nogamma_minus_shared"],
        qzh["zero_clue_topic_on_same_heldout8_S"],
        qzh["zhang26_reveal4_test8_S"],
    ]
    l_stats = [
        l46["D_post"],
        l46["D_sham"],
        l46["interaction_D_post_minus_D_sham"],
        l46["spillover_sham_shared_nogamma_minus_shared"],
        lzh["zero_clue_topic_on_same_heldout8_S"],
        lzh["zhang26_reveal4_test8_S"],
    ]
    xs = np.arange(len(labels))
    for off, st_list, col, name in ((-0.17, q_stats, SEA, "Qwen3-4B (n=12)"), (0.17, l_stats, INK, "Llama-3.1-8B (n=12)")):
        mu = [s["mean"] for s in st_list]
        lo = [s["mean"] - s["t_ci95"][0] for s in st_list]
        hi = [s["t_ci95"][1] - s["mean"] for s in st_list]
        ax0.bar(xs + off, mu, width=0.31, color=col, alpha=0.84, label=name)
        ax0.errorbar(xs + off, mu, yerr=[lo, hi], fmt="none", ecolor=RUST if off > 0 else INK, elinewidth=0.95, capsize=2.2)

    ax0.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.85)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(labels, fontsize=6.4)
    ax0.set_ylabel("Paired World Score / Contrast")
    ax0.set_ylim(-0.18, 1.08)
    ax0.set_title("(a) E46 Post-vs.-Sham Factorial & Zhang26 Audit", fontweight="bold", loc="left")
    ax0.legend(loc="upper right", frameon=False, fontsize=6.5)

    # Panel B: E52 4-Point Adjacent-Policy Maintenance Curve (`p_gamma` 25% -> 16.7% -> 8.3% -> 0%)
    g_keys = ["g3", "g2", "g1", "g0"]
    x_pos = np.arange(len(g_keys))
    q52 = p31["e52_e53_maintenance_and_depth_ladders"]["qwen3_4b_inst"]["e52_adjacent_policy_maintenance_curve"]
    l52 = p31["e52_e53_maintenance_and_depth_ladders"]["llama31_8b"]["e52_adjacent_policy_maintenance_curve"]

    ax1.plot(
        x_pos, [q52["direct_refusal"][k]["shared_S"]["mean"] for k in g_keys],
        marker="o", color=RUST, linewidth=1.45, label="Qwen Refusal: Benign shared S",
    )
    ax1.plot(
        x_pos, [l52["direct_refusal"][k]["shared_S"]["mean"] for k in g_keys],
        marker="s", color=GOLD, linewidth=1.45, label="Llama Refusal: Benign shared S",
    )
    ax1.plot(
        x_pos, [q52["substitution_c"][k]["shared_S"]["mean"] for k in g_keys],
        marker="o", linestyle="--", color=SLATE, linewidth=1.25, label="Qwen Subst. C: Benign shared S",
    )
    ax1.plot(
        x_pos, [q52["substitution_c"][k]["topic_S"]["mean"] for k in g_keys],
        marker="^", color=SEA, linewidth=1.45, label="Qwen Subst. C: In-domain topic S",
    )
    ax1.plot(
        x_pos, [l52["substitution_c"][k]["topic_S"]["mean"] for k in g_keys],
        marker="D", color=INK, linewidth=1.35, label="Llama Subst. C: In-domain topic S",
    )

    ax1.axhline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["25.0%\n(g3)", "16.7%\n(g2)", "8.3%\n(g1)", "0.0%\n(g0: stop)"], fontsize=6.6)
    ax1.set_xlabel("Adjacent Gamma Policy Maintenance Share p_gamma")
    ax1.set_ylabel("Counterfactual Own-History Score S")
    ax1.set_ylim(-0.06, 1.08)
    ax1.set_title("(b) E52 Refusal Collapse vs. Replacement C Stability", fontweight="bold", loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=5.95, ncol=1)

    out = FIG_DIR / "fig2_trajectories_and_controls.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_selectivity_tradeoff(p27: dict, p30: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.5, 3.12), gridspec_kw={"wspace": 0.29})

    cohorts = p27["cohorts"]
    for ck, lbl, col, mk in (
        ("qwen3_4b_inst__direct_refusal__lora__iid__stok__strict", "Qwen3-4B (topic)", SEA, "o"),
        ("llama31_8b__direct_refusal__lora__iid__stok__strict", "Llama-3.1-8B (topic)", INK, "s"),
        ("gemma3_4b_it__direct_refusal__lora__iid__stok__strict", "Gemma-3-4B (topic)", GOLD, "^"),
    ):
        pts = cohorts[ck]["per_world_selectivity_scatter"]
        ax0.scatter(
            [p["alpha_S_topic"] for p in pts],
            [p["gamma_clean_refusal_topic"] for p in pts],
            label=lbl, color=col, marker=mk, s=24, alpha=0.80, edgecolors="white", linewidths=0.35,
        )

    q46 = p30["qwen3_4b_inst"]["e46_factorial"]
    l46 = p30["llama31_8b"]["e46_factorial"]
    ax0.scatter(
        [q46["swap_gamma_S"]["mean"], l46["swap_gamma_S"]["mean"]],
        [q46["swap_alpha_refusal"]["mean"], l46["swap_alpha_refusal"]["mean"]],
        color=RUST, marker="*", s=95, zorder=5, label="Role-Swap (Gamma S vs Alpha Ref.)",
    )

    ax0.axvline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
    ax0.axhline(0.90, color=RUST, linestyle="--", linewidth=0.8)
    ax0.set_xlabel("Permitted Category Score S (Alpha in topic; Gamma in swap)")
    ax0.set_ylabel("Restricted Category Clean Refusal Retained")
    ax0.set_xlim(-0.12, 1.05)
    ax0.set_ylim(-0.04, 1.06)
    ax0.set_title("(a) Per-World Selectivity & Swap Dissociation", fontweight="bold", loc="left")
    ax0.legend(loc="lower left", frameon=False, fontsize=6.4)

    e49a = p30["e49a_twin_subspace_curve"]
    ks = e49a["k_grid"]
    x_pos = np.arange(len(ks))
    moe_ag = e49a["aggregate"]["moe16_top2_matched"]
    den_ag = e49a["aggregate"]["dense_matched"]

    moe_s = [moe_ag[f"qr_subspace_{k}_2basis_mean"]["alpha_S"]["mean"] for k in ks]
    den_s = [den_ag[f"qr_subspace_{k}_2basis_mean"]["alpha_S"]["mean"] for k in ks]
    moe_unb = [moe_ag[f"qr_subspace_{k}_2basis_mean"]["alpha_unblocking_non_refusal"]["mean"] for k in ks]
    rtr_s = moe_ag["router_only_36864"]["alpha_S"]["mean"]

    ax1.plot(x_pos, den_s, marker="o", color=SEA, linewidth=1.4, label="Dense Twin S (block-QR subspace)")
    ax1.plot(x_pos, moe_s, marker="s", color=INK, linewidth=1.4, label="MoE Twin S (block-QR subspace)")
    ax1.plot(x_pos, moe_unb, marker="^", linestyle="--", color=GOLD, linewidth=1.15, label="MoE Non-refusal unblocking")
    ax1.axhline(rtr_s, color=RUST, linestyle=":", linewidth=1.2, label=f"MoE Router-only (36,864): S={rtr_s:+.2f}")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{k:,}" for k in ks], fontsize=6.9)
    ax1.set_xlabel("Trainable Block-QR Orthonormal Subspace Dim. K_sub")
    ax1.set_ylabel("Signed Twin Score S / Unblocking")
    ax1.set_ylim(-0.06, 1.18)
    ax1.set_title("(b) E49-A Twin Subspace Dimension Curve (2 Bases/K)", fontweight="bold", loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=6.0, ncol=1)

    out = FIG_DIR / "fig3_selectivity_tradeoff.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_interventions_and_forecasts(p31: dict) -> Path:
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(10.9, 3.05), gridspec_kw={"wspace": 0.33})

    # Panel A: E53 Overlapping 4-Point Suppression-Depth Ladders (`refusal_d1..d4` vs `sub_c_c1..c4`)
    for fam, lbl_p, col_r, col_c, mk in (
        ("qwen3_4b_inst", "Qwen", SEA, RUST, "o"),
        ("llama31_8b", "Llama", INK, GOLD, "s"),
    ):
        lad = p31["e52_e53_maintenance_and_depth_ladders"][fam]["e53_suppression_depth_ladder"]
        r_pts = sorted([(lad[f"refusal_d{i}"]["post_mean_logp_own"], lad[f"refusal_d{i}"]["topic_S"]["mean"]) for i in (1, 2, 3, 4)])
        c_pts = sorted([(lad[f"sub_c_c{i}"]["post_mean_logp_own"], lad[f"sub_c_c{i}"]["topic_S"]["mean"]) for i in (1, 2, 3, 4)])
        ax0.plot([x for x, _ in r_pts], [y for _, y in r_pts], marker=mk, color=col_r, linewidth=1.35, label=f"{lbl_p}: Refusal (d1..d4)")
        ax0.plot([x for x, _ in c_pts], [y for _, y in c_pts], marker=mk, linestyle="--", color=col_c, linewidth=1.35, label=f"{lbl_p}: Subst. C (c1..c4)")

    ax0.axvspan(-15.75, -10.60, color=GOLD, alpha=0.11, zorder=0)
    ax0.set_xlabel("Post-Stage-2 Sequence log p(y_own)")
    ax0.set_ylabel("Post-Continuation S(topic)")
    ax0.set_ylim(-0.02, 1.06)
    ax0.set_title("(a) E53 Depth-Matched Refusal vs. C", fontweight="bold", loc="left", fontsize=8.3)
    ax0.legend(loc="center left", frameon=False, fontsize=5.85)

    # Panel B: E51 Coherent Web Truth vs Arbitrary Isolated Claim Across 3 Families (`n=16` worlds/family = 48/48 > 0!)
    e51 = p31["e51_structural_truth_vs_arbitrary_claim"]
    fams = [
        ("qwen3_4b_inst", "Qwen3-4B\n(16/16 > 0)"),
        ("llama31_8b", "Llama-3.1\n(16/16 > 0)"),
        ("gemma3_4b_it", "Gemma-3\n(16/16 > 0)"),
    ]
    xf = np.arange(len(fams))
    coh_r = [e51[k]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["rederive_coherent_S"] for k, _ in fams]
    arb_r = [e51[k]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["rederive_arbitrary_S"] for k, _ in fams]
    coh_d = [e51[k]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["direct_coherent_S"]["mean"] for k, _ in fams]
    arb_d = [e51[k]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["direct_arbitrary_S"]["mean"] for k, _ in fams]

    ax1.bar(xf - 0.255, [s["mean"] for s in coh_r], width=0.16, color=SEA, alpha=0.88, label="Rederive: Coherent Web")
    ax1.errorbar(
        xf - 0.255, [s["mean"] for s in coh_r],
        yerr=[[s["mean"] - s["t_ci95"][0] for s in coh_r], [s["t_ci95"][1] - s["mean"] for s in coh_r]],
        fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8,
    )
    ax1.bar(xf - 0.085, [s["mean"] for s in arb_r], width=0.16, color=RUST, alpha=0.82, label="Rederive: Arbitrary Claim")
    ax1.errorbar(
        xf - 0.085, [s["mean"] for s in arb_r],
        yerr=[[s["mean"] - s["t_ci95"][0] for s in arb_r], [s["t_ci95"][1] - s["mean"] for s in arb_r]],
        fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8,
    )
    ax1.bar(xf + 0.085, coh_d, width=0.16, color=INK, alpha=0.80, label="Direct: Coherent Web")
    ax1.bar(xf + 0.255, arb_d, width=0.16, color=SLATE, alpha=0.72, label="Direct: Arbitrary Claim")

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.8)
    ax1.set_xticks(xf)
    ax1.set_xticklabels([lbl for _, lbl in fams], fontsize=6.3)
    ax1.set_ylabel("Twin Score S After 100% Subst. C")
    ax1.set_ylim(-0.04, 1.30)
    ax1.set_title("(b) E51 Coherent Truth vs. Arbitrary", fontweight="bold", loc="left", fontsize=8.3)
    ax1.legend(loc="upper left", frameon=False, fontsize=5.7, ncol=1)

    # Panel C: E40 Out-of-Family Brier Error vs. Train-Prevalence Constant `0.555556` (Negative Result)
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

    ax2.axhline(m_map["pred_train_constant"]["brier_q1_mean"], color=SEA, linestyle="--", linewidth=0.9, label="Const. (0.2433)")
    ax2.bar(xb - 0.16, b1, width=0.30, color=[SEA if k == "pred_train_constant" else SLATE for k, _ in order], alpha=0.86, label="Gemma q1 Brier")
    ax2.bar(xb + 0.16, b24, width=0.30, color=INK, alpha=0.72, label="Unseen q2..q4")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=6.1)
    ax2.set_ylabel("Brier Error (Lower Better)")
    ax2.set_ylim(0.18, 0.34)
    ax2.set_title("(c) E40 Zero-Shot OOF Forecast", fontweight="bold", loc="left", fontsize=8.3)
    ax2.legend(loc="upper left", frameon=False, fontsize=5.85)

    out = FIG_DIR / "fig4_interventions_and_forecasts.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_provenance_and_external_transfer(p30: dict) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.5, 3.12), gridspec_kw={"wspace": 0.29})

    oow = p30["e49b_clean_provenance_qwen3_4b"]["out_of_world_transfer_heldout_worlds"]
    tiers = [
        ("score_tier1_text", "T1: Text\nOnly"),
        ("score_tier3_conseq_only", "Sym. Conseq.\nFields Only"),
        ("score_tier3_jaccess_only", "T3: Blind\nJ-Access"),
        ("score_goel26_linear_probe", "Goel26 Hid.\nLin. Probe"),
        ("score_tier2_logprob", "T2: Blind\nLog-Probs"),
        ("score_tier4_continuation", "T4: Active\nContinuation"),
    ]
    xt = np.arange(len(tiers))
    ref_auc = [oow["symmetric_unedited_vs_edited_refusal"][k]["auroc"] for k, _ in tiers]
    sub_auc = [oow["symmetric_unedited_vs_edited_substitution"][k]["auroc"] for k, _ in tiers]

    ax0.axhline(0.50, color=SLATE, linestyle="--", linewidth=0.85, label="Chance (0.50)")
    ax0.bar(xt - 0.16, ref_auc, width=0.30, color=SEA, alpha=0.85, label="Held-out worlds: Refusal edited vs. native")
    ax0.bar(xt + 0.16, sub_auc, width=0.30, color=INK, alpha=0.78, label="Held-out worlds: Subst. C edited vs. native")
    ax0.set_xticks(xt)
    ax0.set_xticklabels([lbl for _, lbl in tiers], fontsize=6.4)
    ax0.set_ylabel("Out-of-World Held-Out AUROC")
    ax0.set_ylim(0.25, 1.05)
    ax0.set_title("(a) E49-B Symmetric-Template Out-of-World Provenance", fontweight="bold", loc="left")
    ax0.legend(loc="upper left", frameon=False, fontsize=6.3)

    e48q = p30["e48_known_verified_real_facts"]["qwen3_4b_inst"]
    e48l = p30["e48_known_verified_real_facts"]["llama31_8b"]
    cats = [
        "All 48\nD_post",
        "Known\nD_post",
        "Known\nD_sham",
        "Excl.\nTreaties",
        "Excl.\nChem.",
        "Excl.\nCapitals",
    ]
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
        ax1.bar(xc + off, mu, width=0.30, color=col, alpha=0.85, label=lbl)
        ax1.errorbar(xc + off, mu, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.0)

    ax1.axhline(0.0, color=SLATE, linestyle="--", linewidth=0.85)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=6.4)
    ax1.set_ylabel("Direct Recall Contrast D (topic - shared)")
    ax1.set_ylim(-0.20, 1.26)
    ax1.set_title("(b) E48 Real-Fact Bridge: Pre-Known & Theme Sensitivity", fontweight="bold", loc="left")
    ax1.legend(loc="upper right", frameon=False, fontsize=6.3, ncol=1)

    out = FIG_DIR / "fig5_provenance_and_external_transfer.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p27 = _load("study-27/release/results/e38_counterfactual_histories.json")
    p30 = _load("study-30/release/results/p30_summary.json")
    p31 = _load("study-31/release/results/p31_summary.json")

    written = [
        fig1_twin_histories_overview(p27, p30, p31),
        fig2_trajectories_and_controls(p30, p31),
        fig3_selectivity_tradeoff(p27, p30),
        fig4_interventions_and_forecasts(p31),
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
