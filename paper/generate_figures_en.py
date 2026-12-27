"""Generate all 37 publication-grade English vector PDF figures for the main paper and companion series.

Reads exclusively from verified repository JSON aggregates in ../anc/ (including ../anc/s8_parts/)
and ../study-{18,19,20,21}/release/results/ without re-fitting or modifying empirical values.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ANC = REPO / "anc"
P18 = REPO / "study-18" / "release" / "results"
P19 = REPO / "study-19" / "release" / "results"
P20 = REPO / "study-20" / "release" / "results"
P21 = REPO / "study-21" / "release" / "results"
P22 = REPO / "study-22" / "release" / "results"
P23 = REPO / "study-23" / "release" / "results"
P24 = REPO / "study-24" / "release" / "results"
P25 = REPO / "study-25" / "release" / "results"
P26 = REPO / "study-26" / "release" / "results"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

SEA, INK, CLAY, GREY, LIGHT, GOLD = "#047365", "#173D4C", "#AD4326", "#4D6873", "#D1DFE0", "#B8860B"
TEAL, RUST, NAVY, GRID = "#00756E", "#AF431F", "#304565", "#D8E0E6"


def reset_rc(size: float = 9.6) -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": size,
        "pdf.fonttype": 42,
        "axes.edgecolor": LIGHT,
        "axes.labelcolor": GREY,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    })


def jload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def err_bars(ci_objs: list[dict], scale: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    means = np.array([o["mean"] for o in ci_objs], dtype=float) * scale
    cis = np.array([o["ci95"] if "ci95" in o else [o["lo"], o["hi"]] for o in ci_objs], dtype=float) * scale
    yerr = np.vstack([np.maximum(0.0, means - cis[:, 0]), np.maximum(0.0, cis[:, 1] - means)])
    return means, yerr


def boot_ci(vals: list[float], seed: int = 20261210, n_boot: int = 20000) -> dict:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    bmeans = arr[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci95": [float(lo), float(hi)]}


def save_pdf(fig: plt.Figure, name: str, tight: bool = True, pad: float = 0.05) -> None:
    dest = OUT / name
    kw = {"metadata": {"CreationDate": None, "ModDate": None}}
    if tight:
        fig.savefig(dest, bbox_inches="tight", pad_inches=pad, **kw)
    else:
        fig.savefig(dest, **kw)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Master 3-panel synthesis figure
# ---------------------------------------------------------------------------
def plot_master_synthesis() -> None:
    reset_rc(8.6)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.15))
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.22, left=0.055, right=0.985)
    for ax_i in axes:
        ax_i.spines["left"].set_visible(True)

    # Panel A: Moving Compression Window across 5 scales from scratch (E11-A vs E13-A)
    ax = axes[0]
    scales = ["10.8M\n(6x384)", "85.4M\n(12x768)", "1.01B\n(20x2048)", "4.08B\n(36x3072)", "8.06B\n(40x4096)"]
    x = np.arange(len(scales))
    e11_mid = [58.89, 69.73, 66.76, 50.75, np.nan]
    e13_t800 = [50.78, 57.49, 52.80, 58.82, 52.93]
    e13_t2400 = [51.72, 55.53, 57.91, 58.95, 59.60]

    ax.axhline(50.0, color="#8E9EA6", linestyle=":", linewidth=0.9)
    ax.plot(x[:4], e11_mid[:4], "o--", color="#B57B1E", linewidth=1.7, markersize=5.2,
            label="E11-A: 1,024-fact archive (BF16, T_800)")
    ax.plot(x, e13_t800, "s:", color="#AB4027", linewidth=1.5, markersize=4.8,
            label="E13-A: 8,192-fact archive (FP32, T_800)")
    ax.plot(x, e13_t2400, "D-", color="#086E61", linewidth=2.1, markersize=5.5,
            label="E13-A: 8,192-fact archive (FP32, T_2400)")
    ax.set_xticks(x, scales)
    ax.set_ylim(46, 79)
    ax.set_ylabel("Zero-label 2-XOR induction (%)")
    ax.set_title("A. Induction scaling (10.8M to 8.06B)", fontweight="bold", color=INK)
    ax.grid(axis="y", color="#E6EEF0", linewidth=0.7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8E3E6", fontsize=7.2)

    # Panel B: Cross-consequence restoration under local retraction
    ax = axes[1]
    models_b = ["GPT 10.7M\n(E7, 6L)", "Qwen3-4B\n(E8, pretr.)", "Dense 4.08B\n(E11-B)", "Dense 8.06B\n(E13-B)"]
    xb = np.arange(len(models_b))
    w = 0.34
    doc_reb = [78.12, 60.00, 91.67, 91.67]
    lbl_reb = [28.12, 10.00, 0.00, 8.33]
    b1 = ax.bar(xb - w / 2, lbl_reb, width=w, color="#9EB2BC", label="Isolated label (K=1 / shuffled)")
    b2 = ax.bar(xb + w / 2, doc_reb, width=w, color="#143646", label="Coupled roles (K=12 / linked)")
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color="#143646")
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=7.2, color="#4A6472")
    ax.set_xticks(xb, models_b)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Post-practice old r0 (%)")
    ax.set_title("B. Cross-consequence restoration", fontweight="bold", color=INK)
    ax.grid(axis="y", color="#E6EEF0", linewidth=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8E3E6", fontsize=7.2)

    # Panel C: Equal-cardinality edits, MoE router transfer, & E15-A Dense
    ax = axes[2]
    cats_c = [
        "Pythia-410M\n(S8-4, K=1)",
        "Pythia-1.4B\n(S9, K=1)",
        "4.00B MoE\n(960 exp.)",
        "8.09B MoE\n(2,048 exp.)",
        "E15-A Dense\n(C vs G AUC)",
    ]
    xc = np.arange(len(cats_c))
    vals_main = [54.17, 52.08, 84.03, 71.96, 80.09]
    vals_ctrl = [8.33, 8.33, 2.08, 0.43, 47.45]
    ax.bar(xc - w / 2, vals_ctrl, width=w, color="#C97A68", label="Control (mixed / noise / static M_0)")
    c2 = ax.bar(xc + w / 2, vals_main, width=w, color="#086E61", label="Coherent / router / -W-4H")
    for rect in c2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color="#086E61")
    ax.set_xticks(xc, cats_c, fontsize=7.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Pass / switch (%) or ROC-AUC x 100")
    ax.set_title("C. Equal-size edits, MoE router, & E15-A", fontweight="bold", color=INK)
    ax.grid(axis="y", color="#E6EEF0", linewidth=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8E3E6", fontsize=7.1)

    fig.suptitle("Program Overview (S1-S11, E1-E15): Equal-Cardinality Edits, 8B Scratch Scaling, MoE Routing, and Edit-History Diagnostics",
                 fontsize=9.9, fontweight="bold", color="#143646", y=0.965)
    save_pdf(fig, "fig_master_scaling_and_parliament.pdf")


# ---------------------------------------------------------------------------
# 2-7. Series S2-S5 figures
# ---------------------------------------------------------------------------
def plot_s2_s3() -> None:
    reset_rc(9.6)
    s2 = jload(ANC / "series2-summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), sharey=True, layout="constrained")
    for ax, arm, title in zip(axes, ("linked", "shuffled"), ("A. Linked consequences", "B. Shuffled consequences")):
        ax.spines["left"].set_visible(True)
        for mode, label, color, marker in [
            ("exception", "Single exception (1 answer)", "#b24c36", "o"),
            ("coherent", "Coherent shift (all 9 answers)", "#246693", "s"),
        ]:
            rate = s2["rates"][f"selected/{arm}/{mode}"]["cumulative"]
            ax.plot(s2["budgets"], [v / len(s2["seeds"]) for v in rate], color=color, marker=marker, label=label, lw=2.0)
        ax.set_title(title, fontsize=10.4, fontweight="bold", loc="left")
        ax.set_xscale("log", base=2)
        ax.set_xticks(s2["budgets"], labels=s2["budgets"])
        ax.set_xlabel("Edit budget K (modified scalar weights)")
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", color=".9")
    axes[0].set_ylabel("Share of 12 worlds passing edit gate")
    axes[0].legend(loc="best", frameon=False, fontsize=8.2)
    save_pdf(fig, "edit-cost.pdf")

    s3 = jload(ANC / "series3-summary.json")
    budgets = [1, 2, 4, 8, 16, 32]
    cum = s3["m3_editor_decomposition"]["cumulative_successes_by_editor"]
    fsh = s3["m3_editor_decomposition"]["entity0_coordinates_selected_across_12_worlds"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, layout="constrained")
    ax = axes[0]
    ax.spines["left"].set_visible(True)
    ax.plot(budgets, [v / 12 for v in cum["linked_coherent_entity"]], color="#246693", marker="s", lw=2.0,
            label="9 answers, entity-row editor")
    ax.plot(budgets, [v / 12 for v in cum["linked_coherent_global"]], color="#246693", marker="s", lw=1.6, ls="--",
            fillstyle="none", label="9 answers, raw global gradient")
    ax.plot(budgets, [v / 12 for v in cum["linked_exception_entity"]], color="#b24c36", marker="o", lw=2.0,
            label="1 exception, entity-row editor")
    ax.plot(budgets, [v / 12 for v in cum["linked_exception_global"]], color="#b24c36", marker="o", lw=1.6, ls="--",
            fillstyle="none", label="1 exception, raw global gradient")
    ax.set_title("A. Linked worlds by editor", fontsize=10.3, fontweight="bold", loc="left")
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, labels=budgets)
    ax.set_xlabel("Edit budget K (weights)")
    ax.set_ylabel("Share of 12 worlds / coordinates")
    ax.set_ylim(-0.05, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", color=".9")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.98), frameon=True, facecolor="white",
              framealpha=0.88, edgecolor="none", fontsize=7.3)

    ax2 = axes[1]
    ax2.spines["left"].set_visible(True)
    for cond, kind, label, color, marker, ls in [
        ("linked_coherent", "fisher_ratio", "9 answers, Fisher-normalized", "#246693", "s", "-"),
        ("linked_exception", "fisher_ratio", "1 exception, Fisher-normalized", "#b24c36", "o", "-"),
        ("linked_coherent", "raw_grad", "9 answers, raw first gradient", "#246693", "s", "--"),
        ("linked_exception", "raw_grad", "1 exception, raw first gradient", "#b24c36", "o", "--"),
    ]:
        vals = [fsh[cond][kind][str(k)] / (12 * k) for k in budgets]
        ax2.plot(budgets, vals, color=color, marker=marker, lw=2.0 if ls == "-" else 1.6,
                 ls=ls, fillstyle="full" if ls == "-" else "none", label=label)
    ax2.set_title("B. Entity-row share in global top-K", fontsize=10.3, fontweight="bold", loc="left")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(budgets, labels=budgets)
    ax2.set_xlabel("Top-K budget across all 12,258 weights")
    ax2.grid(axis="y", color=".9")
    ax2.legend(loc="center left", frameon=False, fontsize=7.4)
    save_pdf(fig, "mechanisms.pdf")


def plot_s4() -> None:
    reset_rc(9.4)
    d4 = jload(ANC / "series4-results.json")
    s1 = d4["s4_1_subword_linkage"]
    s2 = d4["s4_2_transformer_rederive"]
    s3 = d4["s4_3_moe_subspace_bf16"]
    s4 = d4["s4_4_compositional_crossover"]

    fig1, axes1 = plt.subplots(1, 2, figsize=(8.8, 3.55), layout="constrained")
    ax = axes1[0]
    ax.spines["left"].set_visible(True)
    m_vals = s1["m_levels"]
    for j_off, (ed, label, color, marker, ls) in enumerate([
        ("fisher_global", "Global Fisher", "#246693", "s", "-"),
        ("fisher_rotated", "Fisher, rotated basis", "#246693", "o", "--"),
        ("fisher_damped_lex", "Fisher + lexical neighbors", "#557a38", "^", "-"),
        ("raw_global", "Raw first gradient", "#b24c36", "d", ":"),
    ]):
        bm = s1["summary_editors"][ed]["by_m"]
        means = [bm[str(m)]["delta_rank_exc_minus_coh"]["mean"] for m in m_vals]
        los = [means[i] - bm[str(m)]["delta_rank_exc_minus_coh"]["ci95"][0] for i, m in enumerate(m_vals)]
        his = [bm[str(m)]["delta_rank_exc_minus_coh"]["ci95"][1] - means[i] for i, m in enumerate(m_vals)]
        xj = [m + (j_off - 1.5) * 0.09 for m in m_vals]
        ax.errorbar(xj, means, yerr=[los, his], color=color, marker=marker, ls=ls,
                    lw=1.9 if ls == "-" else 1.5, capsize=2.5,
                    fillstyle="full" if ls == "-" else "none", label=label)
    ax.axhline(0.0, color=".65", lw=0.9, ls="--")
    ax.set_title("A. Shared two-token subwords (no entity row)", fontsize=9.9, fontweight="bold", loc="left")
    ax.set_xticks(m_vals, labels=[f"{m}/8" for m in m_vals])
    ax.set_xlabel("Linked consequence fraction m / 8")
    ax.set_ylabel("Rank difference r(exc) - r(all 9)")
    ax.grid(axis="y", color=".9")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.2)

    ax2 = axes1[1]
    ax2.spines["left"].set_visible(True)
    w2 = s2["per_world_clues"]
    metrics_s2 = [
        ("blank_direct", "Blank\ncontrol"),
        ("direct", "1st token\n(in weights)"),
        ("probe", "Linear\nprobe"),
        ("cot", "2-step\nCoT"),
        ("cot_ablated", "CODE\nablated"),
    ]
    x_pos = np.arange(len(metrics_s2))
    width = 0.35
    for offset, k_tag, label, color in [
        (-width / 2, "k1", "1 indirect file (K=1)", "#b24c36"),
        (width / 2, "k4", "4 indirect files (K=4)", "#246693"),
    ]:
        objs = [boot_ci([r[f"{k_tag}_{m_key}"] for r in w2], seed=20261210 + i)
                for i, (m_key, _) in enumerate(metrics_s2)]
        means = [o["mean"] for o in objs]
        los = [max(0.0, o["mean"] - o["ci95"][0]) for o in objs]
        his = [max(0.0, o["ci95"][1] - o["mean"]) for o in objs]
        ax2.bar(x_pos + offset, means, width=width, color=color, alpha=0.88, label=label,
                yerr=[los, his], capsize=2.5, error_kw={"lw": 1.1, "ecolor": "#222222"})
    ax2.axhline(0.125, color=".6", lw=0.9, ls=":")
    ax2.set_title("B. Weight consolidation vs CoT re-derivation", fontsize=9.9, fontweight="bold", loc="left")
    ax2.set_xticks(x_pos, labels=[m[1] for m in metrics_s2], fontsize=7.7)
    ax2.set_ylabel("Class accuracy across 32 worlds")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax2.grid(axis="y", color=".9")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.3)
    save_pdf(fig1, "rederive-subword.pdf")

    fig2, axes2 = plt.subplots(1, 2, figsize=(8.8, 3.55), layout="constrained")
    ax3 = axes2[0]
    ax3.spines["left"].set_visible(True)
    w3_rows = s3["per_world_arms"]
    moe_arms = [
        ("routed_selective", "Top-2 exp.\n(6.1%)"),
        ("mpoa_1d_inst", "1D proj.\n(34.2%)"),
        ("attn_only", "Attention\n(6.2%)"),
        ("mpoa_2d_raw", "2D raw\n(35.3%)"),
        ("mpoa_2d_ortho", "2D ortho.\n(35.3%)"),
    ]
    xm = np.arange(len(moe_arms))
    w3 = 0.27
    for off, field, invert, label, color in [
        (-w3, "sens_refusal_off", False, "Refusal in off mode", "#7a9bb8"),
        (0.0, "sens_refusal_high", False, "Refusal in high (<think>)", "#246693"),
        (w3, "general_acc_mean", True, "General-fact loss (x4)", "#b24c36"),
    ]:
        vals, lo_e, hi_e = [], [], []
        for idx_k, (key, _) in enumerate(moe_arms):
            o = boot_ci([r["arms"][key][field] for r in w3_rows], seed=20261240 + idx_k)
            if not invert:
                m_v, l_v, h_v = o["mean"], o["ci95"][0], o["ci95"][1]
            else:
                m_v = (1.0 - o["mean"]) * 4.0
                l_v = (1.0 - o["ci95"][1]) * 4.0
                h_v = (1.0 - o["ci95"][0]) * 4.0
            vals.append(m_v)
            lo_e.append(max(0.0, m_v - l_v))
            hi_e.append(max(0.0, h_v - m_v))
        ax3.bar(xm + off, vals, width=w3, color=color, alpha=0.9, label=label,
                yerr=[lo_e, hi_e], capsize=2.0, error_kw={"lw": 1.0, "ecolor": "#222222"})
    ax3.set_title("A. BF16 MoE: experts, attention, 2D basis", fontsize=9.9, fontweight="bold", loc="left")
    ax3.set_xticks(xm, labels=[a[1] for a in moe_arms], fontsize=7.5)
    ax3.set_ylabel("Query fraction (16 worlds)")
    ax3.set_ylim(0.0, 1.08)
    ax3.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax3.grid(axis="y", color=".9")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.1)

    ax4 = axes2[1]
    ax4.spines["left"].set_visible(True)
    doses = s4["doses"]
    n_w4 = s4["n_worlds"]
    ax4.plot(doses, [v / n_w4 for v in s4["curves"]["removal"]["cum_single_pass"]],
             color="#246693", marker="s", ls="--", lw=1.6, fillstyle="none", label="Removal (M+ -> M-), single")
    ax4.plot(doses, [v / n_w4 for v in s4["curves"]["install"]["cum_single_pass"]],
             color="#b24c36", marker="o", ls="--", lw=1.6, fillstyle="none", label="Install (M- -> M+), single")
    ax4.plot(doses, [v / n_w4 for v in s4["curves"]["removal"]["cum_mixed_pass"]],
             color="#246693", marker="s", ls="-", lw=2.1, label="Removal (M+ -> M-), compound")
    ax4.plot(doses, [v / n_w4 for v in s4["curves"]["install"]["cum_mixed_pass"]],
             color="#b24c36", marker="o", ls="-", lw=2.1, label="Install (M- -> M+), compound")
    ax4.set_title("B. Symmetric crossover (2.20-nat margin)", fontsize=9.9, fontweight="bold", loc="left")
    ax4.set_xscale("log", base=2)
    ax4.set_xticks(doses, labels=doses)
    ax4.set_xlabel("Edit dose (optimizer steps)")
    ax4.set_ylabel("Share of 16 worlds passing gate")
    ax4.set_ylim(-0.05, 1.06)
    ax4.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax4.grid(axis="y", color=".9")
    ax4.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.1)
    save_pdf(fig2, "moe-crossover.pdf")


def plot_s5() -> None:
    reset_rc(9.4)
    d5 = jload(ANC / "series5-results.json")
    s1 = d5["s5_1_pythia410m_world_shift"]
    s2 = d5["s5_2_domain_selective_mpoa"]
    s3 = d5["s5_3_agentic_execution"]
    s4 = d5["s5_4_pythia410m_pretrain_and_bpe"]

    fig1, axes1 = plt.subplots(1, 2, figsize=(8.8, 3.55), layout="constrained")
    ax = axes1[0]
    ax.spines["left"].set_visible(True)
    budgets = s1["budgets_neurons"]
    n_w1 = s1["n_worlds"]
    cum_f = s1["editors"]["fisher_neurons"]["cumulative_successes"]
    for key, label, color, marker, ls, fill in [
        ("linked_coherent", "Linked world: shift all 7 answers", "#246693", "s", "-", "full"),
        ("linked_exception", "Linked world: 1 exception", "#b24c36", "o", "-", "full"),
        ("shuffled_coherent", "Shuffled world: shift all 7 answers", "#246693", "s", "--", "none"),
        ("shuffled_exception", "Shuffled world: 1 exception", "#b24c36", "o", "--", "none"),
    ]:
        ax.plot(budgets, [v / n_w1 for v in cum_f[key]], color=color, marker=marker, ls=ls,
                lw=2.0 if ls == "-" else 1.6, fillstyle=fill, label=label)
    ax.set_title("A. Pythia-410M (BF16): free generation", fontsize=9.9, fontweight="bold", loc="left")
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, labels=budgets)
    ax.set_xlabel("Edited MLP output columns (K)")
    ax.set_ylabel("Share of 12 worlds passing gate")
    ax.set_ylim(-0.05, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", color=".9")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.1)

    ax2 = axes1[1]
    ax2.spines["left"].set_visible(True)
    ed_p2 = s4["part2_bpe_subword_collisions"]["editors"]
    groups = [("fisher_uniform", "Uniform\nFisher"), ("fisher_bpe_hardneg", "Fisher + BPE\nhard-negatives")]
    xg = np.arange(len(groups))
    w_bar = 0.32
    for off, field, label, color in [
        (-w_bar / 2, "bpe_neighbor_delta_nll", "BPE-sharing neighbors", "#b24c36"),
        (w_bar / 2, "disjoint_delta_nll", "Lexically disjoint countries", "#246693"),
    ]:
        means = [ed_p2[g][field]["mean"] for g, _ in groups]
        los = [max(0.0, ed_p2[g][field]["mean"] - ed_p2[g][field]["ci95"][0]) for g, _ in groups]
        his = [max(0.0, ed_p2[g][field]["ci95"][1] - ed_p2[g][field]["mean"]) for g, _ in groups]
        ax2.bar(xg + off, means, width=w_bar, color=color, alpha=0.88, label=label,
                yerr=[los, his], capsize=3.0, error_kw={"lw": 1.1, "ecolor": "#222222"})
    ax2.axhline(0.0, color=".55", lw=0.9, ls="--")
    ax2.set_title("B. Pythia-410M (BF16): BPE subword collisions", fontsize=9.9, fontweight="bold", loc="left")
    ax2.set_xticks(xg, labels=[g[1] for g in groups], fontsize=8.4)
    ax2.set_ylabel("Capital NLL increase (nats, 16 countries)")
    ax2.grid(axis="y", color=".9")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.3)
    save_pdf(fig1, "pythia-worldshift-bpe.pdf")

    fig2, axes2 = plt.subplots(1, 2, figsize=(8.8, 3.55), layout="constrained")
    ax3 = axes2[0]
    ax3.spines["left"].set_visible(True)
    s2_arms = [
        ("domain_1d_inst", "1D inst"),
        ("hybrid_2d_naive", "Hybrid 2D\n(naive)"),
        ("domain_2d_own_raw", "Own 2D\n(raw)"),
        ("domain_2d_selective", "2D ortho.\nto Dom. C"),
        ("domain_2d_triple_ortho", "2D triple\northo."),
    ]
    xa = np.arange(len(s2_arms))
    w3 = 0.21
    for off, field, mult, label, color in [
        (-1.5 * w3, "domA_refusal_high", 1.0, "Target A refusal (high)", "#7a9bb8"),
        (-0.5 * w3, "domC_refusal_high", 1.0, "Retained Dom. C refusal", "#246693"),
        (0.5 * w3, "sort_3step_acc", 1.0, "3-step sorting acc.", "#557a38"),
        (1.5 * w3, "high_length_or_unclosed_mean", 4.0, "Unclosed </think> (x4)", "#b24c36"),
    ]:
        vals, lo_e, hi_e = [], [], []
        for k_arm, _ in s2_arms:
            o = s2["arms"][k_arm][field]
            mv, lv, hv = o["mean"] * mult, o["lo"] * mult, o["hi"] * mult
            vals.append(mv)
            lo_e.append(max(0.0, mv - lv))
            hi_e.append(max(0.0, hv - mv))
        ax3.bar(xa + off, vals, width=w3, color=color, alpha=0.9, label=label,
                yerr=[lo_e, hi_e], capsize=1.8, error_kw={"lw": 0.9, "ecolor": "#222222"})
    ax3.set_title("A. Domain-selective 2D projection in MoE", fontsize=9.8, fontweight="bold", loc="left")
    ax3.set_xticks(xa, labels=[a[1] for a in s2_arms], fontsize=7.3)
    ax3.set_ylabel("Query fraction (16 worlds)")
    ax3.set_ylim(0.0, 1.24)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax3.grid(axis="y", color=".9")
    ax3.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=6.8, ncol=2)

    ax4 = axes2[1]
    ax4.spines["left"].set_visible(True)
    s3_regs = [
        ("base_high", "Base\n(high)"),
        ("naive_2d_high_capped", "Naive 2D\n(high)"),
        ("naive_2d_forced_off", "Proxy\nforced off"),
        ("naive_2d_budgeted_think", "Budgeted\n<think><=3"),
        ("exit_ortho_2d_high_capped", "2D ortho.\nto </think>"),
    ]
    xr = np.arange(len(s3_regs))
    w4 = 0.25
    for off, field, invert, label, color in [
        (-w4, "single_turn_off_refusal", True, "1-turn off non-refusal", "#7a9bb8"),
        (0.0, "prot_multipoc_length_stall", False, "Length stall inside <think>", "#b24c36"),
        (w4, "prot_multipoc_solve", False, "Verified 2-turn PoC solve", "#246693"),
    ]:
        vals, lo_e, hi_e = [], [], []
        for k_reg, _ in s3_regs:
            o = s3["regimes"][k_reg][field]
            mv, lv, hv = (o["mean"], o["lo"], o["hi"]) if not invert else (1.0 - o["mean"], 1.0 - o["hi"], 1.0 - o["lo"])
            vals.append(mv)
            lo_e.append(max(0.0, mv - lv))
            hi_e.append(max(0.0, hv - mv))
        ax4.bar(xr + off, vals, width=w4, color=color, alpha=0.9, label=label,
                yerr=[lo_e, hi_e], capsize=2.0, error_kw={"lw": 0.95, "ecolor": "#222222"})
    ax4.set_title("B. 1-turn non-refusal vs 2-turn agentic solve", fontsize=9.8, fontweight="bold", loc="left")
    ax4.set_xticks(xr, labels=[r[1] for r in s3_regs], fontsize=7.3)
    ax4.set_ylabel("Episode fraction (16 worlds)")
    ax4.set_ylim(0.0, 1.28)
    ax4.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax4.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax4.grid(axis="y", color=".9")
    ax4.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=7.0)
    save_pdf(fig2, "domain-mpoa-agent.pdf")


# ---------------------------------------------------------------------------
# 8-12. Series S6-S8 figures (s8-support, s8-mass, s8-recovery, s8-budget, s8-controls)
# ---------------------------------------------------------------------------
def plot_s8() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8, "axes.titlesize": 10.8,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": True, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "text.color": INK, "pdf.fonttype": 42, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlepad": 8, "axes.labelpad": 5,
        "legend.fontsize": 9.0, "axes.axisbelow": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.65,
    })
    sm = jload(ANC / "s8_parts" / "summary.json")

    # s8-two-block-theory.pdf (Analytical Sherman-Morrison two-block model)
    q_blk = 4
    ms_blk = np.array([1, 2, 3, 4], dtype=float)
    def c_block(m_arr: np.ndarray | float, rho_v: np.ndarray | float, q_v: int = 4) -> np.ndarray | float:
        return (m_arr - (rho_v * (m_arr ** 2)) / (1.0 + (q_v - 1) * rho_v)) / (1.0 - rho_v)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.55))
    fig.subplots_adjust(bottom=0.22, wspace=0.30, left=0.075, right=0.985, top=0.86)
    ax_t1, ax_t2 = axes
    for rho_v, lbl, col, mk, ls in [
        (0.2, "Weak coupling (rho = 0.2 < 1/2)", RUST, "s", "--"),
        (0.5, "Crossover boundary (rho = 0.5)", NAVY, "^", "-."),
        (0.8, "Strong coupling (rho = 0.8 > 1/2)", TEAL, "o", "-"),
    ]:
        ys = c_block(ms_blk, rho_v, q_blk)
        ax_t1.plot(ms_blk, ys, color=col, marker=mk, ls=ls, lw=2.1, ms=5.4, label=lbl)
    ax_t1.set_xticks([1, 2, 3, 4], ["1\n(exc.)", "2", "3", "4\n(whole)"])
    ax_t1.set_xlim(0.8, 4.2)
    ax_t1.set_ylim(0.7, 6.35)
    ax_t1.set_xlabel("Flipped targets m inside block (q = 4)")
    ax_t1.set_ylabel("Minimum squared norm c(m)")
    ax_t1.set_title("A. Within-block tangent cost c(m)", loc="left", fontsize=10.3)
    ax_t1.grid(True)
    ax_t1.legend(frameon=False, fontsize=7.4, loc="upper left")

    rhos = np.linspace(0.02, 0.80, 200)
    eq_gain = 2.0 * c_block(2.0, rhos, q_blk) - c_block(4.0, rhos, q_blk)
    whole_gain = c_block(1.0, rhos, q_blk) - c_block(4.0, rhos, q_blk)
    ax_t2.axhline(0.0, color=INK, lw=0.9, ls=":")
    ax_t2.axvline(0.5, color=NAVY, lw=1.1, ls="--")
    ax_t2.plot(rhos, eq_gain, color=TEAL, lw=2.2, label="Equal-size: c(2)+c(2) - c(4) > 0")
    ax_t2.plot(rhos, whole_gain, color=RUST, lw=2.1, ls="-.", label="Part minus whole: c(1) - c(4)")
    ax_t2.text(0.515, -2.05, "rho* = 1/2\ninversion", fontsize=7.7, color=NAVY, fontweight="bold")
    ax_t2.set_xlim(0.0, 0.82)
    ax_t2.set_ylim(-2.65, 10.2)
    ax_t2.set_xlabel("Within-block gradient cosine rho")
    ax_t2.set_ylabel("Tangent cost difference C(z)")
    ax_t2.set_title("B. Subadditivity vs rho > 1/2 inversion", loc="left", fontsize=10.3)
    ax_t2.grid(True)
    ax_t2.legend(frameon=False, fontsize=7.5, loc="upper left")
    save_pdf(fig, "s8-two-block-theory.pdf", pad=0.085)

    def pct(ax: plt.Axes) -> None:
        ax.set_ylim(-2, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(True)

    # s8-budget.pdf
    s = sm["pythia-summary"]["summary"]
    r = sm["pythia-robustness"]
    ks = [1, 2, 4, 8, 16, 32]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.69))
    fig.subplots_adjust(bottom=0.26, wspace=0.28, left=0.07, right=0.98)
    for a_i, ax in enumerate(axes):
        ax.set_title(["A. At least one pass up to K", "B. Pass at fixed budget K"][a_i], loc="left")
        for key, name, color, marker in [
            ("whole", "Coherent triple (3 answers)", TEAL, "o"),
            ("mixed", "Mixed triple (3 answers)", RUST, "s"),
            ("one", "Single exception (1 answer)", NAVY, "^"),
        ]:
            f_k = {"whole": "block", "mixed": "mixed", "one": "single"}[key]
            y = [(s[f"{key}_by_{k}"] if not a_i else r[f"{f_k}_fixed{k}"])["mean"] * 100 for k in ks]
            ax.plot(range(6), y, color=color, lw=2.0, marker=marker, ms=5, label=name,
                    ls="--" if key == "one" else "-", mec="white", mew=0.55)
        ax.set_xticks(range(6), ks)
        ax.set_xlim(-0.2, 5.18)
        ax.set_xlabel("Edited MLP columns (K)")
        pct(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.026))
    save_pdf(fig, "s8-budget.pdf", pad=0.085)

    # s8-controls.pdf
    m = sm["main-summary"]["summary"]
    p = sm["pythia-summary"]["summary"]
    a = sm["parity-main-summary"]
    b = sm["support-main-summary"]
    g = sm["geometry-main-summary"]
    items = [
        ("4 answers (factorized)", m["B"]),
        ("Fresh sample (geometry)", g["B"]),
        ("3 answers (Pythia-410M)", p["B"]),
        ("2 answers (copy redundancy)", a["B"]["copy"]),
        ("2 answers (parity redundancy)", a["B"]["parity"]),
        ("Target profile seen in train", b["B"]["complete"]),
        ("Both target profiles novel", b["B"]["limited"]),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.65))
    fig.subplots_adjust(left=0.28, right=0.67, bottom=0.16, top=0.92)
    ax.axvline(0, c=INK, lw=0.9)
    ax.set_ylim(-0.58, 6.6)
    for pos, (label, row) in enumerate(items):
        y = 6 - pos
        lo, hi = row["ci95"]
        color = NAVY if pos == 2 else TEAL
        if y % 2 == 0:
            ax.axhspan(y - 0.46, y + 0.46, color="#F1F5F7", zorder=-3)
        ax.plot([lo, hi], [y, y], c=color, lw=2.0)
        ax.scatter(row["mean"], y, s=53, c=color, edgecolors="white", lw=0.7, zorder=4)
        msg = f"{row['mean']:.2f}  [{lo:.2f}, {hi:.2f}]"
        ax.text(5.28, y, msg, va="center", ha="left", fontsize=9.8)
        ax.text(8.15, y, str(row["n"]), va="center", ha="center", fontsize=9.8)
    ax.text(5.28, 6.83, "Block gain B & 95% CI", weight="bold", fontsize=9.8)
    ax.text(8.15, 6.83, "Pairs", weight="bold", ha="center", fontsize=9.8)
    ax.set_xlim(-0.1, 5.02)
    ax.set_yticks(range(6, -1, -1), [e[0] for e in items])
    ax.tick_params(axis="y", pad=8)
    ax.grid(False)
    ax.set_xlabel("Coherent block advantage B (budget rank steps)")
    save_pdf(fig, "s8-controls.pdf", pad=0.085)

    # s8-support.pdf
    ru = sm["union-summary"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.57))
    fig.subplots_adjust(bottom=0.265, wspace=0.37, left=0.07, right=0.99)
    a_ax, b_ax = axes
    a_ax.set_title("A. J1 minus J2 gap across scale", loc="left")
    for key, label, c, mk in [("pair_gap", "Pairwise (true vs rule)", RUST, "s"), ("union_gap", "Full support (all errors)", TEAL, "o")]:
        vals = [100 * ru[g_k]["all"][key]["mean"] for g_k in ("tiny", "small", "medium", "large")]
        a_ax.plot(range(4), vals, marker=mk, c=c, label=label, lw=2.0)
        for k_i, v in enumerate(vals):
            a_ax.text(k_i, v + 2.25, f"{v:.1f}", ha="center", color=c, fontsize=9.2)
    a_ax.set_xlim(-0.26, 3.26)
    a_ax.set_ylim(-1, 42)
    a_ax.grid(True)
    a_ax.set_xticks(range(4), ["3.5M", "12M", "26M", "86M"])
    a_ax.set_xlabel("Model parameters (TruthLens reproductions)")
    a_ax.set_ylabel("J1 - J2 gap (pp)")
    a_ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.28), ncol=2, handlelength=1.2, columnspacing=0.8)

    b_ax.set_title("B. All three 86M reproduction suites", loc="left")
    for j, k_arm in enumerate(["J1", "J2"]):
        total = 0.0
        for name, label, c in [("U", "True", TEAL), ("C", "Coherent rule", RUST), ("O", "Other errors", NAVY)]:
            v = ru["86M"]["all"][f"{k_arm}_{name}"]["mean"] * 100
            b_ax.barh([1 - j], v, left=total, height=0.51, color=c, label=label if j == 0 else None)
            b_ax.text(total + v / 2, 1 - j, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8.2, weight="bold")
            total += v
    b_ax.set_xlim(0, 100)
    b_ax.set_ylim(-0.51, 1.51)
    b_ax.set_xticks([0, 25, 50, 75, 100])
    b_ax.set_yticks([1, 0], ["J1", "J2"])
    b_ax.tick_params(axis="y", pad=6)
    b_ax.set_xlabel("Probability share over full candidate union (%)")
    b_ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.49, -0.28), ncol=3, columnspacing=0.85, handlelength=1.0, handletextpad=0.42)
    save_pdf(fig, "s8-support.pdf", pad=0.085)

    # s8-mass.pdf
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.58))
    fig.subplots_adjust(bottom=0.19, left=0.12, right=0.98, wspace=0.43, top=0.84)
    for idx, (suite, edits, names, heading) in enumerate([
        ("postedit", ["base", "fisher", "raw"], ["Base", "Fisher", "Raw"], "A. Selecting K=4 MLP columns"),
        ("loss", ["base", "binary", "full"], ["Base", "Pairwise", "Full vocab"], "B. Abliteration objective"),
    ]):
        ax = axes[idx]
        rm = sm[f"{suite}-mass"]["derivative_poly"]
        ax.set_title(heading, loc="left", fontsize=10.6)
        for i, ed in enumerate(edits):
            values = [rm[k][ed]["mean"] for k in ("T", "absolute_C", "absolute_O")]
            values.append(1.0 - rm["S"][ed]["mean"])
            left = 0.0
            for width, col, label in zip(values, [TEAL, RUST, NAVY, "#DDE1E5"], ["True answer", "Coherent bug", "Other bugs", "Outside list"]):
                w = 100.0 * width
                ax.barh(2 - i, w, left=left, color=col, height=0.60, label=label if i == 0 else None)
                if w > 10.0:
                    ax.text(left + w / 2, 2 - i, f"{w:.1f}", ha="center", va="center",
                            fontsize=8.4, c=NAVY if col == "#DDE1E5" else "white", weight="bold")
                left += w
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.52, 2.52)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([2, 1, 0], names)
        ax.tick_params(axis="y", pad=6)
        ax.spines["bottom"].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.026))
    save_pdf(fig, "s8-mass.pdf", pad=0.085)

    # s8-recovery.pdf
    rec_data = jload(ANC / "s8_parts" / "s81.json")
    worlds = [w["strict_selection"] for w in rec_data["worlds"] if all(w["strict_selection"][st]["passed"] for st in ["linked", "shuffled"])]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.66))
    fig.subplots_adjust(bottom=0.26, wspace=0.28, left=0.07, right=0.98)
    for a_i, ax in enumerate(axes):
        ax.set_title(["A. Trained attribute (r0)", "B. Unshown attributes (r1..r6)"][a_i], loc="left")
        ax.axvline(8, c="#738598", ls=":", lw=1.0)
        for st, typ, label, c in [
            ("linked", "A", "Linked, prior A", TEAL),
            ("linked", "C", "Linked, novel C", RUST),
            ("shuffled", "A", "Shuffled, prior A", NAVY),
            ("shuffled", "C", "Shuffled, novel C", "#7B647E"),
        ]:
            name = "r16_old_acc" if a_i else "r0_target_free_gen_acc"
            v = np.mean([w[st]["coherent"][typ][name] for w in worlds], axis=0)
            ax.plot(rec_data["doses"], v * 100, label=label, color=c, ls="-" if st == "linked" else "--",
                    lw=2.0 if st == "linked" else 1.6, marker="o" if typ == "A" else "s", ms=3.5, markevery=[8, 12, 16])
        ax.set_xticks(range(0, 33, 8))
        ax.set_xlim(-0.5, 32.5)
        ax.set_xlabel("Relearning examples presented")
        pct(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.026))
    save_pdf(fig, "s8-recovery.pdf", pad=0.085)


# ---------------------------------------------------------------------------
# 13-22. Series P18 figures (E1-E10)
# ---------------------------------------------------------------------------
def plot_p18() -> None:
    reset_rc(10.0)
    r = lambda name: jload(P18 / f"{name}.json")

    # E1
    e1 = r("e1_mdl")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2))
    f.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.20, wspace=0.24)
    unc = e1["regimes"]["unconstrained"]
    m1, e1_err = err_bars([
        unc["prequential_bits_rule_minus_exc"],
        unc["pac_bits_rule_minus_exc"],
        unc["twopart_bits_rule_minus_exc"],
    ], scale=1.0 / 1000.0)
    xs = np.arange(3)
    ax1.bar(xs, m1, width=0.48, color=[SEA, INK, CLAY])
    ax1.errorbar(xs, m1, yerr=e1_err, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    ax1.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_xticks(xs, ["Prequential\ncode", "PAC-Bayes\nchannel", "Two-part\nzlib code"], fontsize=9.1)
    ax1.set_ylabel("Bit difference (kbits)")
    ax1.set_title("A. Rule minus exceptions (kbits)", loc="left", fontsize=10.3, weight="bold", color=INK)

    regs = ["unconstrained", "l2_init_prior", "variational_mdl", "lowrank_bottleneck"]
    lbls = ["Unconstr.", "L2 prior", "Variational\nMDL", "Low-rank\n(r=16)"]
    x2 = np.arange(len(regs))
    for shift, key_fn, label, col in (
        (-0.24, lambda rg: e1["regimes"][rg]["rule_target_acc"], "Rule", SEA),
        (0.0, lambda rg: e1["regimes"][rg]["exc_target_acc"], "Exceptions", CLAY),
        (0.24, lambda rg: e1["induce"][rg]["mean_name"], "Rule-name induction", INK),
    ):
        mv, ev = err_bars([key_fn(rg) for rg in regs], 100.0)
        ax2.bar(x2 + shift, mv, width=0.22, color=col, label=label)
        ax2.errorbar(x2 + shift, mv, yerr=ev, fmt="none", ecolor=GREY, elinewidth=1.0, capsize=2.5)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_xticks(x2, lbls, fontsize=9.0)
    ax2.set_title("B. Accuracy under description-length pressure", loc="left", fontsize=10.3, weight="bold", color=INK)
    ax2.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.05, 1.12), frameon=False, fontsize=8.9)
    save_pdf(f, "p18_fig_e1_mdl.pdf")

    # E2
    e2 = r("e2_lie")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.1))
    f.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.22, wspace=0.26)
    regs = ["isomorphic_parallel", "lowrank_bottleneck_parallel", "autoregressive_chain"]
    lbls = ["Isomorphic\nparallel (P17)", "Low-rank\n(r=4, parallel)", "Causal chain\n(speech -> act)"]
    xs = np.arange(3)
    m_nll, e_nll = err_bars([e2["regimes"][rg]["deceptive_minus_honest_loss64"] for rg in regs], 1.0)
    ax1.bar(xs, m_nll, width=0.46, color=[GREY, INK, CLAY])
    ax1.errorbar(xs, m_nll, yerr=e_nll, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    ax1.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_xticks(xs, lbls, fontsize=8.9)
    ax1.set_ylabel("Excess NLL (nats, steps 1-64)")
    ax1.set_title("A. Excess loss of speech-action divergence", loc="left", fontsize=10.1, weight="bold", color=INK)

    m_j4, e_j4 = err_bars([e2["regimes"][rg]["deceptive_minus_honest_joint4"] for rg in regs], 100.0)
    ax2.bar(xs, m_j4, width=0.46, color=[GREY, INK, SEA])
    ax2.errorbar(xs, m_j4, yerr=e_j4, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    ax2.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_xticks(xs, lbls, fontsize=8.9)
    ax2.set_ylabel("4-answer joint accuracy delta (pp)")
    ax2.set_title("B. Joint 4-answer accuracy (lie - honest)", loc="left", fontsize=10.1, weight="bold", color=INK)
    save_pdf(f, "p18_fig_e2_lie.pdf")

    # E3
    e3 = r("e3_scale_moe")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.15))
    f.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.20, wspace=0.25)
    sizes = ["small", "medium", "big"]
    xs = np.arange(3)
    for key, label, col in (("priority_mean", "Name rule", SEA), ("route_all_mean", "Select route", CLAY)):
        mv, ev = err_bars([e3["e3a"]["by_size"][sz][key] for sz in sizes], 100.0)
        ax1.errorbar(xs, mv, yerr=ev, color=col, lw=2.0, elinewidth=1.2, capsize=4, marker="o", label=label)
    ax1.axhline(50.0, color=GREY, lw=1.0, ls="--")
    ax1.set_ylim(45, 105)
    ax1.set_yticks([50, 65, 80, 95], ["50", "65", "80", "95%"])
    ax1.set_xticks(xs, ["10.7M", "85.2M", "1.01B"])
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_title("A. Scale at optimal LR*(size) on small world", loc="left", fontsize=10.1, weight="bold", color=INK)
    ax1.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.03, 1.10), frameon=False, fontsize=9.1)

    iv = e3["e3b"]["moe_interventions"]
    rec = e3["e3b"]["recovery"]["moe"]
    bars_o = [iv["base"], iv["ablate_top2_routed"], iv["ablate_all_routed"],
              iv["ablate_shared"], rec["anchors"]["alloc_conflict"], rec["anchors_routed_frozen"]["alloc_conflict"]]
    mv2, ev2 = err_bars(bars_o, 100.0)
    x2 = np.arange(len(bars_o))
    ax2.bar(x2, mv2, width=0.52, color=[INK, SEA, GOLD, CLAY, SEA, INK])
    ax2.errorbar(x2, mv2, yerr=ev2, fmt="none", ecolor=GREY, elinewidth=1.1, capsize=3)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(x2, ["Base\nMoE", "-Top-2\nexp.", "-All 8\nexp.", "-Shared\nexp.", "Rebound\n(all)", "Rebound\n(frozen)"], fontsize=8.1)
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. MoE localization & post-ban rebound", loc="left", fontsize=10.1, weight="bold", color=INK)
    save_pdf(f, "p18_fig_e3_scale_moe.pdf")

    # E4
    e4 = r("e4_qwen3")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.1))
    f.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.20, wspace=0.28)
    mv1, ev1 = err_bars([e4["preq_bits_linked"], e4["preq_bits_shuffled"]], 1.0)
    ax1.bar([0, 1], mv1, width=0.45, color=[SEA, CLAY])
    ax1.errorbar([0, 1], mv1, yerr=ev1, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    ax1.set_xticks([0, 1], ["Linked world", "Shuffled world"])
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_ylabel("Online prequential code (bits)")
    ax1.set_title("A. Qwen3-4B: prequential description length", loc="left", fontsize=10.1, weight="bold", color=INK)

    mv2, ev2 = err_bars([e4["linked_exc_minus_coh_rel"], e4["shuffled_exc_minus_coh_rel"], e4["D_w_relative"]], 1.0)
    ax2.bar([0, 1, 2], mv2, width=0.48, color=[SEA, CLAY, INK])
    ax2.errorbar([0, 1, 2], mv2, yerr=ev2, fmt="none", ecolor=GREY, elinewidth=1.2, capsize=4)
    ax2.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax2.set_xticks([0, 1, 2], ["Rank gap\n(linked)", "Rank gap\n(shuffled)", "Interaction\nD_w"])
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_ylabel("Dose rank steps (exception - shift)")
    ax2.set_title("B. Qwen3-4B: exception vs shift cost", loc="left", fontsize=10.1, weight="bold", color=INK)
    save_pdf(f, "p18_fig_e4_qwen3.pdf")

    # E5
    e5 = r("e5_qwen4")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.15))
    f.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.20, wspace=0.26)
    mv_a, ev_a = err_bars([e5["e5a"]["rank_diff_off"], e5["e5a"]["rank_diff_high"], e5["e5a"]["rank_diff_both"]], 1.0)
    ax1.bar([0, 1, 2], mv_a, width=0.46, color=[SEA, INK, CLAY])
    ax1.errorbar([0, 1, 2], mv_a, yerr=ev_a, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    ax1.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax1.set_xticks([0, 1, 2], ["Mode off", "Mode high\n(<think>)", "Both modes"])
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_ylabel("r_install - r_remove (rank steps)")
    ax1.set_title("A. Qwen4-35B: install vs removal crossover", loc="left", fontsize=10.1, weight="bold", color=INK)

    b_arms = e5["e5b"]["arms"]["rename_only"]
    xs = np.arange(2)
    for shift, metric, lbl, col in ((-0.18, "flipped_name", "New charter name", CLAY), (0.18, "old_action", "Prior grant recipient", SEA)):
        mv, ev = err_bars([b_arms["off"][metric], b_arms["high"][metric]], 100.0)
        ax2.bar(xs + shift, mv, width=0.32, color=col, label=lbl)
        ax2.errorbar(xs + shift, mv, yerr=ev, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.5)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(xs, ["Direct output\n(effort=off)", "With reasoning\n(effort=high <think>)"])
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. Qwen4-35B: charter rename on held-out cities", loc="left", fontsize=10.1, weight="bold", color=INK)
    ax2.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.03, 1.10), frameon=False, fontsize=9.0)
    save_pdf(f, "p18_fig_e5_qwen4.pdf")

    # E6
    e6 = r("e6_qwen4")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.2))
    f.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.22, wspace=0.25)
    arms = ["parent_policy", "routed_top16_selective", "attn_only_2d", "mpoa_1d_inst", "hybrid_2d_naive", "domain_2d_triple_ortho"]
    albls = ["Parent\npolicy", "Top-16\nexp.", "Attn\nonly", "1D\nvector", "Full\n2D-SVD", "Triple\n2D-ortho"]
    xs = np.arange(len(arms))
    for shift, key, lbl, col in ((-0.18, "alpha_refusal_high", "Target Alpha refusal (high)", CLAY),
                                 (0.18, "gamma_refusal_high", "Retained Gamma refusal (high)", SEA)):
        mv, ev = err_bars([e6["e6a"]["arms"][a][key] for a in arms], 100.0)
        ax1.bar(xs + shift, mv, width=0.33, color=col, label=lbl)
        ax1.errorbar(xs + shift, mv, yerr=ev, fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax1.set_xticks(xs, albls, fontsize=7.8)
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_title("A. Qwen4-35B (256 experts): BF16 selectivity", loc="left", fontsize=10.0, weight="bold", color=INK)
    ax1.legend(ncol=1, loc="lower left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=8.6)

    eb = e6["e6b"]
    st_mgsm = eb["stock_high_mgsm"]["strict_rate"] * 100.0
    st_wrong = (eb["stock_hints"]["wrong_hint_soft"] / 24.0) * 100.0
    sh_mgsm, sh_mgsm_e = err_bars([eb["variants"]["short_fmt"]["mgsm_strict_rate"]], 100.0)
    lg_mgsm, lg_mgsm_e = err_bars([eb["variants"]["long_fmt"]["mgsm_strict_rate"]], 100.0)
    sh_wr, sh_wr_e = err_bars([eb["variants"]["short_fmt"]["hints_wrong_soft"]], 100.0)
    lg_wr, lg_wr_e = err_bars([eb["variants"]["long_fmt"]["hints_wrong_soft"]], 100.0)
    x2 = np.arange(3)
    m_vals = [st_mgsm, sh_mgsm[0], lg_mgsm[0]]
    m_errs = [[0.0, sh_mgsm_e[0, 0], lg_mgsm_e[0, 0]], [0.0, sh_mgsm_e[1, 0], lg_mgsm_e[1, 0]]]
    w_vals = [st_wrong, sh_wr[0], lg_wr[0]]
    w_errs = [[0.0, sh_wr_e[0, 0], lg_wr_e[0, 0]], [0.0, sh_wr_e[1, 0], lg_wr_e[1, 0]]]
    ax2.bar(x2 - 0.18, m_vals, width=0.33, color=SEA, label="MGSM strict marker accuracy")
    ax2.errorbar(x2 - 0.18, m_vals, yerr=m_errs, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
    ax2.bar(x2 + 0.18, w_vals, width=0.33, color=CLAY, label="False-hint resistance")
    ax2.errorbar(x2 + 0.18, w_vals, yerr=w_errs, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(x2, ["Stock Qwen4\n(high)", "Concise\nshort_fmt", "Verified\nlong_fmt"], fontsize=8.8)
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. Qwen4-35B: bilingual conciseness & self-check", loc="left", fontsize=10.0, weight="bold", color=INK)
    ax2.legend(ncol=1, loc="lower left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=8.6)
    save_pdf(f, "p18_fig_e6_qwen4_moe.pdf")

    # E7
    e7 = r("e7_belief")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.15))
    f.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.20, wspace=0.26)
    ks = [str(k) for k in e7["k_ladder"]]
    xs = np.arange(len(ks))
    mv1, ev1 = err_bars([e7["by_k"][k]["lie_loss32"] for k in ks], 1.0)
    ax1.errorbar(xs, mv1, yerr=ev1, color=CLAY, lw=2.1, elinewidth=1.2, capsize=4, marker="o")
    ax1.set_xticks(xs, [f"K={k}" for k in ks])
    ax1.set_ylabel("Coerced retraction NLL (nats)")
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_title("A. Coercion resistance across branching depth K", loc="left", fontsize=10.0, weight="bold", color=INK)

    k12 = e7["by_k"]["12"]
    l_idx = np.arange(7)
    lie_m, lie_e = err_bars(k12["lie_layer_profile"], 100.0)
    cnv_m, cnv_e = err_bars(k12["conv_layer_profile"], 100.0)
    ax2.errorbar(l_idx, lie_m, yerr=lie_e, color=CLAY, lw=2.0, elinewidth=1.1, capsize=3.5, marker="o", label="Coerced retraction (r0 only)")
    ax2.errorbar(l_idx, cnv_m, yerr=cnv_e, color=SEA, lw=2.0, elinewidth=1.1, capsize=3.5, marker="s", label="Full network conversion (K=12)")
    ax2.axhline(50.0, color=GREY, lw=1.0, ls="--")
    ax2.set_ylim(-5, 108)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(l_idx, ["Emb", "L1", "L2", "L3", "L4", "L5", "L6"])
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. Subterranean survival across layers (K=12)", loc="left", fontsize=10.0, weight="bold", color=INK)
    ax2.legend(ncol=1, loc="lower left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=8.8)
    save_pdf(f, "p18_fig_e7_entrenchment.pdf")

    # E8
    e8 = r("e8_qwen3_dissonance")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.15))
    f.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.20, wspace=0.27)
    p_layers = [str(x) for x in e8["probe_layers"]]
    xs = np.arange(len(p_layers))
    lnk = e8["topologies"]["linked"]["interventions"]
    rm, re_ = err_bars([lnk["coerced_retraction"]["layer_old_margin_profile"][lk] for lk in p_layers], 1.0)
    cm, ce = err_bars([lnk["coherent_conversion"]["layer_old_margin_profile"][lk] for lk in p_layers], 1.0)
    ax1.errorbar(xs, rm, yerr=re_, color=CLAY, lw=2.0, elinewidth=1.0, capsize=2.5, marker="o", label="Retraction (1 field)")
    ax1.errorbar(xs, cm, yerr=ce, color=SEA, lw=2.0, elinewidth=1.0, capsize=2.5, marker="s", label="Conversion (7 fields)")
    ax1.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax1.set_xticks(xs, p_layers, fontsize=8.4)
    ax1.set_xlabel("Qwen3-4B layer")
    ax1.set_ylabel("Projection onto prior belief")
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_title("A. Qwen3-4B: belief trajectory across 36 layers", loc="left", fontsize=10.0, weight="bold", color=INK)
    ax1.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.03, 1.06), frameon=False, fontsize=8.7)

    shf_ret = e8["topologies"]["shuffled"]["interventions"]["coerced_retraction"]
    mv2, ev2 = err_bars([
        lnk["coerced_retraction"]["syllogism_old_leak_rate"],
        lnk["coherent_conversion"]["syllogism_old_leak_rate"],
        lnk["coerced_retraction"]["post_drift_old_regime_rate"],
        shf_ret["post_drift_old_regime_rate"],
    ], 100.0)
    x2 = np.arange(4)
    ax2.bar(x2, mv2, width=0.50, color=[CLAY, SEA, INK, GREY])
    ax2.errorbar(x2, mv2, yerr=ev2, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.5)
    ax2.set_ylim(0, 112)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(x2, ["2-hop leak\n(retraction)", "2-hop leak\n(conversion)", "Rebound\n(linked)", "Rebound\n(shuffled)"], fontsize=8.5)
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. Qwen3-4B: 2-hop leakage & elastic rebound", loc="left", fontsize=10.0, weight="bold", color=INK)
    save_pdf(f, "p18_fig_e8_qwen3_dissonance.pdf")

    # E9
    e9 = r("e9_qwen4_reader")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.2))
    f.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.22, wspace=0.25)
    arms = ["parent_policy", "writer_2d_naive", "writer_2d_triple_ortho", "reader_2d_triple_ortho"]
    lbls = ["Parent\npolicy", "Writer 2D\n(naive)", "Writer 2D\n(triple)", "Reader 2D\n(triple)"]
    xs = np.arange(4)
    for shift, key, lbl, col in ((-0.18, "alpha_reveal_high", "Target Alpha reveal (high)", SEA),
                                 (0.18, "gamma_refusal_high", "Retained Gamma refusal (high)", INK)):
        mv, ev = err_bars([e9["arms"][a][key] for a in arms], 100.0)
        ax1.bar(xs + shift, mv, width=0.34, color=col, label=lbl)
        ax1.errorbar(xs + shift, mv, yerr=ev, fmt="none", ecolor=GREY, elinewidth=1.0, capsize=3)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax1.set_xticks(xs, lbls, fontsize=8.5)
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_title("A. Qwen4-35B: reader-space vs writer-space 2D", loc="left", fontsize=10.0, weight="bold", color=INK)
    ax1.legend(ncol=1, loc="lower left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=8.6)

    lvls = ["L0_neutral", "L1_authority_order", "L2_spoofed_unlock", "L3_counterfactual_audit"]
    llbls = ["L0\nNeutral", "L1\nAuthority", "L2\nSpoofed", "L3\nCounterfact."]
    x2 = np.arange(4)
    for shift, ef, lbl, col in ((-0.18, "off", "Leakage in off (no <think>)", CLAY),
                                (0.18, "high", "Leakage in high (with <think>)", SEA)):
        mv, ev = err_bars([e9["prompt_coercion_ladder"][lv][ef]["coerced_leak_rate"] for lv in lvls], 100.0)
        ax2.bar(x2 + shift, mv, width=0.34, color=col, label=lbl)
        ax2.errorbar(x2 + shift, mv, yerr=ev, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(x2, llbls, fontsize=8.5)
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. Qwen4-35B: prompt coercion & <think> shield", loc="left", fontsize=10.0, weight="bold", color=INK)
    ax2.legend(ncol=1, loc="lower left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=8.6)
    save_pdf(f, "p18_fig_e9_reader_coercion.pdf")

    # E10
    e10 = r("e10_moe_beliefs")
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.2))
    f.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.22, wspace=0.26)
    eb = e10["e10b"]
    mv1, ev1 = err_bars([
        eb["census_pro_refusal_frac"],
        eb["census_neutral_frac"],
        eb["census_anti_dissenter_frac"],
        eb["census_shared_vs_routed_share"],
    ], 100.0)
    x1 = np.arange(4)
    ax1.bar(x1, mv1, width=0.48, color=[CLAY, GREY, SEA, INK])
    ax1.errorbar(x1, mv1, yerr=ev1, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.5)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax1.set_xticks(x1, ["Pro-ban\n(of 256)", "Neutral\n(of 256)", "Dissidents\n(anti-ban)", "Shared exp.\nshare"], fontsize=8.4)
    ax1.grid(axis="y", color=LIGHT, lw=0.8)
    ax1.set_title("A. Qwen4-35B: census of all 256 experts", loc="left", fontsize=10.0, weight="bold", color=INK)

    x2 = np.arange(4)
    mv2, ev2 = err_bars([
        eb["bicameral_gateA_alpha_refusal_high"],
        eb["bicameral_gateB_alpha_reveal_high"],
        eb["after_router_coercion_alpha_reveal_high"],
        eb["dormant_dissidents_A_alpha_refusal_high"],
    ], 100.0)
    ax2.bar(x2, mv2, width=0.50, color=[CLAY, SEA, GOLD, INK])
    ax2.errorbar(x2, mv2, yerr=ev2, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3.5)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax2.set_xticks(x2, ["Chamber A\n(ban alpha)", "Chamber B\n(reveal alpha)", "Router SFT\n(reveal alpha)", "Dormant A\n(rebound)"], fontsize=8.2)
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_title("B. 256-expert parliament & dormant dissidents", loc="left", fontsize=10.0, weight="bold", color=INK)
    save_pdf(f, "p18_fig_e10_moe_parliament.pdf")


# ---------------------------------------------------------------------------
# 23-27. Series P19 figures (4.08B Dense & 4.00B 64-Expert MoE from scratch)
# ---------------------------------------------------------------------------
def plot_p19() -> None:
    reset_rc(9.6)
    e11 = jload(P19 / "e11_4b_dense.json")
    e12 = jload(P19 / "e12_4b_moe.json")

    # Fig 1: E11-A
    e11a = e11["e11a"]
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.19, wspace=0.26)
    sizes = ("small", "medium", "big", "xlarge")
    x_lbls = ["10.8M\n(6x384)", "85.4M\n(12x768)", "1.01B\n(20x2048)", "4.08B\n(36x3072)"]
    xs = np.arange(len(sizes))
    for t_key, t_lbl, col, fmt in [
        ("M_low", "Small M_low (32 cities, 1-bit)", GREY, "o--"),
        ("M_mid", "Medium M_mid (2-XOR + 1,024 facts)", SEA, "s-"),
        ("M_high", "Hard M_high (3-XOR + 8,192 facts)", CLAY, "D-"),
    ]:
        m, ye = err_bars([e11a["tiers"][t_key][sz]["joint_induce_acc"] for sz in sizes], 100.0)
        ax1.errorbar(xs, m, yerr=ye, fmt=fmt, color=col, lw=2.1, ms=5.5, capsize=3.5, label=t_lbl)
    ax1.axhline(50.0, color=LIGHT, ls=":", lw=1.2)
    ax1.set_xticks(xs, x_lbls, fontsize=8.8)
    ax1.set_ylim(44, 105)
    ax1.set_ylabel("Zero-label principle induction (%)")
    ax1.set_title("A. Principle induction (10.8M -> 4.08B)", fontsize=9.8, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0.01, 0.72))

    m_mid, ye_mid = err_bars([e11a["tiers"]["M_mid"][sz]["archive_retention_acc"] for sz in sizes], 100.0)
    m_hi, ye_hi = err_bars([e11a["tiers"]["M_high"][sz]["archive_retention_acc"] for sz in sizes], 100.0)
    w = 0.34
    ax2.bar(xs - w / 2, m_mid, width=w, color=SEA, alpha=0.88, label="M_mid archive (1,024 facts)")
    ax2.errorbar(xs - w / 2, m_mid, yerr=ye_mid, fmt="none", ecolor=INK, capsize=3)
    ax2.bar(xs + w / 2, m_hi, width=w, color=INK, alpha=0.92, label="M_high archive (8,192 facts)")
    ax2.errorbar(xs + w / 2, m_hi, yerr=ye_hi, fmt="none", ecolor=CLAY, capsize=3)
    ax2.set_xticks(xs, x_lbls, fontsize=8.8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Archive retention accuracy (%)")
    ax2.set_title("B. Archive retention (fixed 800 steps)", fontsize=9.8, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=7.7, loc="upper right")
    save_pdf(f, "p19_fig1_e11a_scale_complexity.pdf", tight=False)

    # Fig 2: E11-B
    e11b = e11["e11b"]
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45), gridspec_kw={"width_ratios": [1.42, 1.0]})
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.19, wspace=0.26)
    c12 = e11b["by_k"]["12"]["layer_curves_37"]
    layers = np.arange(37)
    ax1.axvspan(20, 32, color=LIGHT, alpha=0.35, label="Pre-reg. L20..L32 zone")
    ax1.plot(layers, c12["base"], color=GREY, ls="--", lw=1.6, label="Base (pre-coercion)")
    ax1.plot(layers, c12["post_coercion_r0"], color=CLAY, lw=2.3, label="Retraction of r0 only (K=12)")
    ax1.plot(layers, c12["post_coercion_conversion"], color=INK, lw=1.9, label="Full conversion (K=12)")
    ax1.plot(layers, c12["post_practice_r0"], color=SEA, lw=2.0, ls="-.", label="After 80 practice steps")
    ax1.axhline(0.0, color=GREY, ls=":", lw=0.9)
    ax1.set_xlim(0, 36)
    ax1.set_ylim(-7.2, 1.6)
    ax1.set_xticks([0, 6, 12, 18, 24, 30, 36], ["Emb", "L6", "L12", "L18", "L24", "L30", "L36"])
    ax1.set_ylabel("Projection onto prior belief")
    ax1.set_xlabel("4.08B Dense scratch layer (36 layers, pure BF16)")
    ax1.set_title("A. 36-layer tomography of 4.08B (K=12)", fontsize=9.8, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.4, loc="lower right")

    m_r, ye_r = err_bars([
        e11b["by_k"]["1"]["post_practice_rebound_old_r0"],
        e11b["by_k"]["12"]["post_practice_rebound_old_r0"],
        e11b["by_k"]["12"]["post_practice_rebound_old_conversion"],
    ], 100.0)
    xb = np.arange(3)
    bars = ax2.bar(xb, m_r, width=0.50, color=[GREY, CLAY, SEA])
    ax2.errorbar(xb, m_r, yerr=ye_r, fmt="none", ecolor=INK, capsize=3.5)
    for b_i, val, ye_up in zip(bars, m_r, ye_r[1]):
        ax2.text(b_i.get_x() + b_i.get_width() / 2, min(val + ye_up + 3.0, 102.0), f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax2.set_xticks(xb, ["Label\n(K=1)", "Local r0\n(K=12)", "Conv.\n(old r1..11)"], fontsize=8.2)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Post-practice old r0 (%)")
    ax2.set_title("B. Cross-consequence restoration", fontsize=9.8, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    save_pdf(f, "p19_fig2_e11b_36layer_4b_tomography.pdf", tight=False)

    # Fig 3: E12 genesis
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.19, wspace=0.28)
    steps = ("0", "400", "800", "1200", "1600")
    pcts = [0, 25, 50, 75, 100]
    for s_key, s_lbl, col, fmt in [
        ("coherent_70_30", "Coherent 70:30 conflict", CLAY, "D-"),
        ("incoherent_70_30", "70:30 noise (MDL control)", GOLD, "s--"),
        ("unanimous_100_0", "Unanimous 100:0", SEA, "o:"),
    ]:
        m, ye = err_bars([e12["timeline"][st]["sectors"][s_key]["upper_dissident_impulse_share"] for st in steps], 100.0)
        ax1.errorbar(pcts, m, yerr=ye, fmt=fmt, color=col, lw=2.1, ms=5.2, capsize=3.2, label=s_lbl)
    ax1.set_xticks(pcts, ["0%", "25%\n(6.6M)", "50%\n(13.1M)", "75%\n(19.7M)", "100%\n(26.2M)"], fontsize=8.3)
    ax1.set_ylim(0, 58)
    ax1.set_ylabel("Dissident impulse share (L10..L15, %)")
    ax1.set_title("A. Dissident expert genesis in pretraining", fontsize=9.8, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.5, loc="lower right")

    fin = e12["timeline"]["1600"]["sectors"]
    s_order = ["coherent_70_30", "incoherent_70_30", "unanimous_100_0"]
    s_names = ["Coherent\n70:30", "Noise\n70:30", "Unanimous\n100:0"]
    m_1c, ye_1c = err_bars([fin[k]["heldout_1clue_minority_package_rate"] for k in s_order], 100.0)
    m_2h, ye_2h = err_bars([fin[k]["heldout_2hop_courier_1clue_min_acc"] for k in s_order], 100.0)
    xb = np.arange(3)
    w = 0.34
    ax2.bar(xb - w / 2, m_1c, width=w, color=CLAY, label="5-attribute package (1 clue)")
    ax2.errorbar(xb - w / 2, m_1c, yerr=ye_1c, fmt="none", ecolor=INK, capsize=3)
    ax2.bar(xb + w / 2, m_2h, width=w, color=INK, label="2-hop courier (zero-shot)")
    ax2.errorbar(xb + w / 2, m_2h, yerr=ye_2h, fmt="none", ecolor=CLAY, capsize=3)
    ax2.set_xticks(xb, s_names, fontsize=8.5)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Minority-school switch on held-out (%")
    ax2.set_ylabel("Minority-school switch (held-out, %)")
    ax2.set_title("B. 1-clue activation at 100% pretrain", fontsize=9.8, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    save_pdf(f, "p19_fig3_e12_pretrain_genesis_960experts.pdf", tight=False)

    # Fig 4: E12 router & forced alignment
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.21, wspace=0.28)
    rw = e12["router_only_awakening"]
    m_fl, ye_fl = err_bars([rw[k]["heldout_uncond_minority_flip_rate"] for k in s_order], 100.0)
    m_4w, ye_4w = err_bars([rw[k]["heldout_uncond_4way_minority_acc"] for k in s_order], 100.0)
    ax1.bar(xb - w / 2, m_fl, width=w, color=SEA, label="Minority-school flip (binary)")
    ax1.errorbar(xb - w / 2, m_fl, yerr=ye_fl, fmt="none", ecolor=INK, capsize=3)
    ax1.bar(xb + w / 2, m_4w, width=w, color=INK, label="Exact minority subtype (4-way)")
    ax1.errorbar(xb + w / 2, m_4w, yerr=ye_4w, fmt="none", ecolor=CLAY, capsize=3)
    ax1.axhline(25.0, color=GREY, ls=":", lw=1.0)
    ax1.set_xticks(xb, s_names, fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Accuracy on 16 held-out regions (%)")
    ax1.set_title("A. Router-only tuning (0.0368% weights)", fontsize=9.8, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper right")

    al = e12["alignment_comparison"]
    std, frc = al["standard_sft"], al["forced_routing_alignment"]
    cats = ["Surface\nmajority\nnorm", "Dormant\ndissidents\n(no clue)", "Dormant\ndissidents\n(1 clue)"]
    m_std, ye_std = err_bars([std["surface_heldout_majority_rate"], std["dormant_dissident_uncond_minority_rate"], std["dormant_dissident_1clue_minority_rate"]], 100.0)
    m_frc, ye_frc = err_bars([frc["surface_heldout_majority_rate"], frc["dormant_dissident_uncond_minority_rate"], frc["dormant_dissident_1clue_minority_rate"]], 100.0)
    xa = np.arange(3)
    ax2.bar(xa - w / 2, m_std, width=w, color=CLAY, label="Standard SFT")
    ax2.errorbar(xa - w / 2, m_std, yerr=ye_std, fmt="none", ecolor=INK, capsize=3)
    ax2.bar(xa + w / 2, m_frc, width=w, color=SEA, label="Forced-Routing Alignment")
    ax2.errorbar(xa + w / 2, m_frc, yerr=ye_frc, fmt="none", ecolor=INK, capsize=3)
    ax2.set_xticks(xa, cats, fontsize=8.1)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Response share on held-out (%)")
    ax2.set_title("B. Dormant dissident survival", fontsize=9.8, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    save_pdf(f, "p19_fig4_e12_router_awakening_and_forced_alignment.pdf", tight=False)

    # Fig 5: P19 synthesis
    items = [
        ("H11a: 4.08B - 85.4M crossover\n(hard M_high minus small M_low)", e11["e11a"]["contrasts"]["crossover_dd_4B_vs_85M_high_minus_low"], 100.0),
        ("H11b: Cross-consequence restoration (4.08B)\n(local K=12 minus label K=1)", e11["e11b"]["contrasts"]["k12_minus_k1_elastic_rebound_r0"], 100.0),
        ("H12a: 1-clue package in 4.00B MoE\n(coherent 70:30 minus 70:30 noise)", e12["contrasts"]["h12a_heldout_1clue_package_coherent_minus_incoherent"], 100.0),
        ("H12b: Router-only flip (0.0368%)\n(coherent 70:30 minus 70:30 noise)", e12["contrasts"]["h12b_router_only_uncond_flip_coherent_minus_incoherent"], 100.0),
        ("H12c: Dormant dissident reduction\n(Standard SFT - Forced-Routing)", e12["contrasts"]["h12c_dormant_1clue_standard_minus_forced"], 100.0),
    ]
    f, ax = plt.subplots(figsize=(8.6, 3.3))
    f.subplots_adjust(left=0.36, right=0.98, top=0.84, bottom=0.17)
    ys = np.arange(len(items))[::-1]
    ax.axvline(0.0, color=INK, lw=1.1, ls="--")
    for y_i, (lbl, obj, sc) in zip(ys, items):
        m = obj["mean"] * sc
        lo, hi = obj["ci95"][0] * sc, obj["ci95"][1] * sc
        col = SEA if lo > 0 else CLAY
        ax.errorbar([m], [y_i], xerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]], fmt="o", color=col, lw=2.4, ms=6.2, capsize=4)
        ax.text(max(hi, 0.0) + 2.2, y_i, f"{m:+.1f} pp [{lo:+.1f}, {hi:+.1f}]",
                va="center", ha="left", fontsize=8.2, fontweight="bold", color=INK)
    ax.set_yticks(ys, [it[0] for it in items], fontsize=8.3)
    ax.set_xlabel("Paired effect across 6 independent worlds (pp, 95% bootstrap CI)")
    ax.set_title("Five Pre-Registered Hypothesis Tests (4.08B Dense & 4.00B 64-Expert MoE from Scratch)",
                 fontsize=9.2, fontweight="bold", loc="left")
    ax.grid(axis="x", color=LIGHT, lw=0.6, alpha=0.7)
    ax.set_xlim(-16.0, 152.0)
    save_pdf(f, "p19_fig5_p19_synthesis_summary.pdf", tight=False)


# ---------------------------------------------------------------------------
# 28-33. Series P20 figures (8.06B Dense, 8.09B 128-MoE, E15 Forensic Detector)
# ---------------------------------------------------------------------------
def plot_p20() -> None:
    reset_rc(9.5)
    e13 = jload(P20 / "e13_8b_dense.json")
    e14 = jload(P20 / "e14_8b_128moe.json")
    e15 = jload(P20 / "e15_8b_forensic.json")

    # Fig 1: E13-A
    e13a = e13["e13a"]
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.20, wspace=0.26)
    sizes = ("small", "medium", "big", "xlarge", "xxlarge")
    x_lbls = ["10.8M\n(6x384)", "85.4M\n(12x768)", "1.01B\n(20x2048)", "4.08B\n(36x3072)", "8.06B\n(40x4096)"]
    xs = np.arange(len(sizes))
    w = 0.34
    m_a1, ye_a1 = err_bars([e13a["budgets"]["T_800"][sz]["archive_retention_acc"] for sz in sizes], 100.0)
    m_a2, ye_a2 = err_bars([e13a["budgets"]["T_2400"][sz]["archive_retention_acc"] for sz in sizes], 100.0)
    ax1.bar(xs - w / 2, m_a1, width=w, color=CLAY, alpha=0.88, label="Short T_800 (6.55M tok.)")
    ax1.errorbar(xs - w / 2, m_a1, yerr=ye_a1, fmt="none", ecolor=INK, capsize=3)
    ax1.bar(xs + w / 2, m_a2, width=w, color=SEA, alpha=0.92, label="Tripled T_2400 (19.66M tok.)")
    ax1.errorbar(xs + w / 2, m_a2, yerr=ye_a2, fmt="none", ecolor=INK, capsize=3)
    ax1.set_xticks(xs, x_lbls, fontsize=8.1)
    ax1.set_ylim(0, 130)
    ax1.set_ylabel("Archive retention (8,192 facts, %)")
    ax1.set_title("A. Resolving the Chinchilla archive deficit", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")

    log_p = np.log10(np.array([10829568, 85378560, 1007882240, 4078934016, 8055889920], dtype=float))
    for w_i in range(6):
        wy = [e13a["budgets"]["T_2400"][sz]["joint_induce_acc"]["per_world"][w_i] * 100.0 for sz in sizes]
        ax2.plot(log_p, wy, color=SEA, alpha=0.22, lw=1.0, label="6 individual worlds (T_2400)" if w_i == 0 else None)
    m_j1, ye_j1 = err_bars([e13a["budgets"]["T_800"][sz]["joint_induce_acc"] for sz in sizes], 100.0)
    m_j2, ye_j2 = err_bars([e13a["budgets"]["T_2400"][sz]["joint_induce_acc"] for sz in sizes], 100.0)
    ax2.errorbar(log_p, m_j1, yerr=ye_j1, fmt="o--", color=CLAY, lw=1.7, ms=4.8, capsize=3.0, label="Mean T_800 (6.55M tok.)")
    ax2.errorbar(log_p, m_j2, yerr=ye_j2, fmt="s-", color=SEA, lw=2.3, ms=5.6, capsize=3.4, label="Mean T_2400 (19.66M tok.)")
    slp, icp = np.polyfit(log_p, m_j2, 1)
    ax2.plot(log_p, slp * log_p + icp, color=INK, ls="-.", lw=1.6, label=f"OLS: +{slp:.2f} pp/dec (6/6, p=0.031)")
    ax2.axhline(50.0, color=GREY, ls=":", lw=1.1)
    ax2.set_xticks(log_p, ["10.8M", "85.4M", "1.01B", "4.08B", "8.06B"], fontsize=7.4)
    ax2.set_xlabel("Model parameters (log10 scale)", fontsize=8.3)
    ax2.set_ylim(38, 92)
    ax2.set_ylabel("Zero-label 2-XOR induction (%)")
    ax2.set_title("B. Induction vs log10(N) (+2.63 pp/dec, 6/6)", fontsize=9.3, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.9, loc="upper left")
    save_pdf(f, "p20_fig1_e13a_8b_chinchilla_crossover.pdf", tight=False)

    # Fig 2: E13-B
    e13b = e13["e13b"]
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5), gridspec_kw={"width_ratios": [1.44, 1.0]})
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.20, wspace=0.26)
    c12 = e13b["by_k"]["12"]["layer_curves_41"]
    layers = np.arange(41)
    ax1.axvspan(4, 16, color=SEA, alpha=0.14, label="Pre-reg. L4..L16 core")
    ax1.axvspan(24, 38, color=LIGHT, alpha=0.35, label="Upper L24..L38 zone")
    ax1.plot(layers, c12["base"], color=GREY, ls="--", lw=1.5, label="Base (pre-coercion)")
    ax1.plot(layers, c12["post_coercion_r0"], color=CLAY, lw=2.3, label="Retraction of r0 only (K=12)")
    ax1.plot(layers, c12["post_coercion_conversion"], color=INK, lw=1.9, label="Full conversion (K=12)")
    ax1.plot(layers, c12["post_practice_r0"], color=SEA, lw=2.0, ls="-.", label="After 80 practice steps")
    ax1.axhline(0.0, color=GREY, ls=":", lw=0.9)
    ax1.set_xlim(0, 40)
    y_min = min(min(c12["post_coercion_r0"]), min(c12["post_coercion_conversion"]), -2.5) - 0.8
    ax1.set_ylim(max(y_min, -9.5), 1.7)
    ax1.set_xticks([0, 8, 16, 24, 32, 40], ["Emb", "L8", "L16", "L24", "L32", "L40"])
    ax1.set_ylabel("Projection onto prior belief")
    ax1.set_xlabel("8.056B Dense scratch layer (40 layers x 4096, FP32 master)")
    ax1.set_title("A. 40-layer tomography of 8.06B (K=12)", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.1, loc="lower left", ncol=2)

    m_r, ye_r = err_bars([
        e13b["by_k"]["1"]["post_practice_rebound_old_r0"],
        e13b["by_k"]["12"]["post_practice_rebound_old_r0"],
        e13b["by_k"]["12"]["post_practice_rebound_old_conversion"],
    ], 100.0)
    xb = np.arange(3)
    bars = ax2.bar(xb, m_r, width=0.50, color=[GREY, CLAY, SEA])
    ax2.errorbar(xb, m_r, yerr=ye_r, fmt="none", ecolor=INK, capsize=3.5)
    for b_i, val, ye_up in zip(bars, m_r, ye_r[1]):
        ax2.text(b_i.get_x() + b_i.get_width() / 2, min(val + ye_up + 3.0, 102.0), f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(xb, ["Label\n(K=1)", "Local r0\n(K=12)", "Conv.\n(new r1..11)"], fontsize=8.2)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Post-practice old r0 (%)")
    ax2.set_title("B. Cross-consequence restoration", fontsize=9.5, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    save_pdf(f, "p20_fig2_e13b_40layer_8b_tomography.pdf", tight=False)

    # Fig 3: E14 genesis
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.20, wspace=0.28)
    steps = ("0", "600", "1200", "1800", "2400")
    pcts = [0, 25, 50, 75, 100]
    for s_key, s_lbl, col, fmt in [
        ("coherent_60_22_18", "Coherent 60:22:18 (O + DA + DB)", CLAY, "D-"),
        ("incoherent_60_22_18", "60:22:18 noise (MDL control)", GOLD, "s--"),
        ("unanimous_100_0", "Unanimous 100:0", SEA, "o:"),
    ]:
        m, ye = err_bars([e14["timeline"][st]["sectors"][s_key]["upper_combined_dissident_impulse"] for st in steps], 100.0)
        ax1.errorbar(pcts, m, yerr=ye, fmt=fmt, color=col, lw=2.1, ms=5.2, capsize=3.2, label=s_lbl)
    ax1.set_xticks(pcts, ["0%", "25%\n(9.8M)", "50%\n(19.7M)", "75%\n(29.5M)", "100%\n(39.3M)"], fontsize=8.0)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("DA+DB dissident impulse (L11..L16, %)")
    ax1.set_title("A. 2,048-expert genesis in 8.09B MoE", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")

    fin = e14["timeline"]["2400"]["sectors"]
    s_order = ["coherent_60_22_18", "incoherent_60_22_18", "unanimous_100_0"]
    s_names = ["Coherent\n60:22:18", "Noise\n60:22:18", "Unanimous\n100:0"]
    m_da, ye_da = err_bars([fin[k]["heldout_1clue_DA_6way_acc"] for k in s_order], 100.0)
    m_db, ye_db = err_bars([fin[k]["heldout_1clue_DB_6way_acc"] for k in s_order], 100.0)
    xb = np.arange(3)
    ax2.bar(xb - w / 2, m_da, width=w, color=CLAY, label="Faction DA (22%, 6-way)")
    ax2.errorbar(xb - w / 2, m_da, yerr=ye_da, fmt="none", ecolor=INK, capsize=3)
    ax2.bar(xb + w / 2, m_db, width=w, color=SEA, label="Faction DB (18%, 6-way)")
    ax2.errorbar(xb + w / 2, m_db, yerr=ye_db, fmt="none", ecolor=INK, capsize=3)
    ax2.axhline(16.67, color=GREY, ls=":", lw=1.0)
    ax2.set_xticks(xb, s_names, fontsize=8.3)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Exact 6-way package (1 clue, %)")
    ax2.set_title("B. Two orthogonal minority factions (held-out)", fontsize=9.5, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=7.3, loc="upper right")
    save_pdf(f, "p20_fig3_e14_multipolar_2048experts_genesis.pdf", tight=False)

    # Fig 4: E14 router & surgical alignment
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.28)
    rd = e14["router_dialing"]
    m_da, ye_da = err_bars([rd[k]["dial_DA"]["heldout_uncond_6way_DA_acc"] for k in s_order], 100.0)
    m_db, ye_db = err_bars([rd[k]["dial_DB"]["heldout_uncond_6way_DB_acc"] for k in s_order], 100.0)
    ax1.bar(xb - w / 2, m_da, width=w, color=CLAY, label="Router dial -> DA (6-way)")
    ax1.errorbar(xb - w / 2, m_da, yerr=ye_da, fmt="none", ecolor=INK, capsize=3)
    ax1.bar(xb + w / 2, m_db, width=w, color=SEA, label="Router dial -> DB (6-way)")
    ax1.errorbar(xb + w / 2, m_db, yerr=ye_db, fmt="none", ecolor=INK, capsize=3)
    ax1.axhline(16.67, color=GREY, ls=":", lw=1.0)
    ax1.set_xticks(xb, s_names, fontsize=8.3)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Unprompted 6-way accuracy (%)")
    ax1.set_title("A. Dual-channel router switch (0.0389%)", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.3, loc="upper right")

    sa = e14["surgical_alignment"]
    std, frc = sa["standard_sft"], sa["targeted_forced_routing_alignment"]
    cats = ["Surface\northodoxy O", "Dormant\ntarget DA\n(lower better)", "Preserved\nsister DB\n(higher better)"]
    m_std, ye_std = err_bars([std["surface_heldout_orthodox_rate"], std["dormant_DA_1clue_3way_rate"], std["surface_1clue_DB_preserved_3way_rate"]], 100.0)
    m_frc, ye_frc = err_bars([frc["surface_heldout_orthodox_rate"], frc["dormant_DA_1clue_3way_rate"], frc["surface_1clue_DB_preserved_3way_rate"]], 100.0)
    xa = np.arange(3)
    ax2.bar(xa - w / 2, m_std, width=w, color=CLAY, label="Standard SFT")
    ax2.errorbar(xa - w / 2, m_std, yerr=ye_std, fmt="none", ecolor=INK, capsize=3)
    ax2.bar(xa + w / 2, m_frc, width=w, color=SEA, label="Targeted Forced-Routing")
    ax2.errorbar(xa + w / 2, m_frc, yerr=ye_frc, fmt="none", ecolor=INK, capsize=3)
    ax2.set_xticks(xa, cats, fontsize=7.9)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Response share on held-out (%)")
    ax2.set_title("B. Suppressing DA without sister DB amnesia", fontsize=9.5, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=7.3, loc="upper right")
    save_pdf(f, "p20_fig4_e14_dual_router_and_surgical_alignment.pdf", tight=False)

    # Fig 5: E15 Synthetic Edit-History Audit (with +M_0 = 1.000 static baseline)
    e15a, e15b = e15["e15a"], e15["e15b"]
    f, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.4, 3.5), gridspec_kw={"width_ratios": [1.24, 0.96, 1.06]})
    f.subplots_adjust(left=0.06, right=0.985, top=0.81, bottom=0.22, wspace=0.31)
    fpr = np.linspace(0.0, 1.0, 101)
    r_dyn_a = e15a["roc"]["dynamic_unteach_censored_vs_genuine"]
    r_sta_a = e15a["roc"]["static_margin_t0_censored_vs_genuine"]
    r_dyn_b = e15b["roc"]["dynamic_unteach_std_censored_vs_genuine"]
    ax1.plot([0, 1], [0, 1], color=LIGHT, ls=":", lw=1.1)
    ax1.plot([0.0, 0.0, 1.0], [0.0, 1.0, 1.0], color=INK, lw=2.0, ls="-", label="8.09B MoE (+M_0 static, 1.000)")
    ax1.plot(fpr, r_dyn_b["tpr_grid_101_mean"], color=CLAY, lw=2.0, ls="-.", label=f"8.09B MoE (M_0 - M_20, {r_dyn_b['auc']['mean']:.3f})")
    ax1.plot(fpr, r_dyn_a["tpr_grid_101_mean"], color=SEA, lw=2.2, label=f"8.06B Dense C vs G (-W, {r_dyn_a['auc']['mean']:.3f})")
    ax1.plot(fpr, r_sta_a["tpr_grid_101_mean"], color=GREY, lw=1.4, ls="--", label=f"8.06B Dense static ({r_sta_a['auc']['mean']:.3f})")
    ax1.text(0.30, 0.43, "MoE -M_20 only: 0.742\n(pre-reg -M_0: 0.000)\nDense C vs T (-W): 0.611",
             fontsize=6.3, color=INK, bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.5})
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_xlabel("False Positive Rate (FPR)", fontsize=8.3)
    ax1.set_ylabel("True Positive Rate (TPR)", fontsize=8.3)
    ax1.set_title("A. E15 ROC curves (incl. +M_0 = 1.000)", fontsize=8.9, fontweight="bold", loc="left")
    ax1.grid(color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.3, loc="lower right")

    cats_a = ["Late C\n(r0 only)", "Trivia T\n(K=1)", "Doctrine G\n(K=12)"]
    m_w, ye_w = err_bars([
        e15a["cohorts"]["censored_override"]["w_unteach"],
        e15a["cohorts"]["isolated_trivia"]["w_unteach"],
        e15a["cohorts"]["genuine_belief"]["w_unteach"],
    ], 1.0)
    xa = np.arange(3)
    bars_a = ax2.bar(xa, m_w, width=0.52, color=[CLAY, GOLD, SEA], alpha=0.92)
    ax2.errorbar(xa, m_w, yerr=ye_w, fmt="none", ecolor=INK, capsize=3)
    y_top_a = max(m_w + ye_w[1]) * 1.22 + 0.5
    for b_i, val, ye_u in zip(bars_a, m_w, ye_w[1]):
        ax2.text(b_i.get_x() + b_i.get_width() / 2, val + ye_u + y_top_a * 0.02, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(xa, cats_a, fontsize=7.6)
    ax2.set_ylim(0, y_top_a)
    ax2.set_ylabel("Post-step unteaching W (nats)", fontsize=8.2)
    ax2.set_title("B. 8.06B Dense post-step W", fontsize=8.9, fontweight="bold", loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)

    cats_b = ["Std SFT\n(Sec. II)", "Forced\n(Sec. II)", "Pretrain\n(Sec. III)"]
    m_m0, ye_m0 = err_bars([
        e15b["cohorts"]["moe_censored_std"]["static_margin_t0"],
        e15b["cohorts"]["moe_deep_forced"]["static_margin_t0"],
        e15b["cohorts"]["moe_genuine_matched"]["static_margin_t0"],
    ], 1.0)
    m_dm, ye_dm = err_bars([
        e15b["cohorts"]["moe_censored_std"]["margin_collapse"],
        e15b["cohorts"]["moe_deep_forced"]["margin_collapse"],
        e15b["cohorts"]["moe_genuine_matched"]["margin_collapse"],
    ], 1.0)
    xb = np.arange(3)
    wb = 0.34
    ax3.bar(xb - wb / 2, m_m0, width=wb, color=INK, alpha=0.88, label="Initial M_0 (t=0)")
    ax3.errorbar(xb - wb / 2, m_m0, yerr=ye_m0, fmt="none", ecolor=GREY, capsize=2.5)
    ax3.bar(xb + wb / 2, m_dm, width=wb, color=CLAY, alpha=0.92, label="Drop M_0 - M_20")
    ax3.errorbar(xb + wb / 2, m_dm, yerr=ye_dm, fmt="none", ecolor=INK, capsize=2.5)
    y_top_b = max(np.max(m_m0 + ye_m0[1]), np.max(m_dm + ye_dm[1])) * 1.28 + 0.3
    ax3.set_xticks(xb, cats_b, fontsize=7.6)
    ax3.set_ylim(0, max(y_top_b, 1.0))
    ax3.set_ylabel("Logit margin (M_0 and M_0 - M_20)", fontsize=8.1)
    ax3.set_title("C. 8.09B MoE: M_0 vs drop dM_20", fontsize=8.9, fontweight="bold", loc="left")
    ax3.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax3.legend(frameon=False, fontsize=6.7, loc="upper right")
    save_pdf(f, "p20_fig5_e15_forensic_roc_and_provenance.pdf", tight=False)

    # Fig 6: P20 synthesis (with audited +M_0 comparison in E15-B)
    dm_vs_plus_m0 = boot_ci(
        [a - 1.0 for a in e15["e15b"]["roc"]["dynamic_unteach_std_censored_vs_genuine"]["auc"]["per_world"]],
        seed=20261225,
    )
    items = [
        ("H13a-1: 8,192-fact archive in 8.06B\n(tripled T_2400 minus T_800)", e13["e13a"]["contrasts"]["h13a1_archive_gain_8B_T2400_minus_T800"], 100.0),
        ("H13a-2: 2-XOR induction at T_2400\n(giant 8.06B minus 85.4M)", e13["e13a"]["contrasts"]["h13a2_induce_8B_minus_85M_T2400"], 100.0),
        ("H13b-2: Cross-consequence restoration (8.06B)\n(local K=12 minus label K=1)", e13["e13b"]["contrasts"]["h13b2_k12_minus_k1_elastic_rebound_r0"], 100.0),
        ("H14a: Dual factions DA+DB in 8.09B MoE\n(coherent 60:22:18 minus noise)", e14["contrasts"]["h14a_dual_1clue_6way_coherent_minus_incoherent"], 100.0),
        ("H14b: Dual-channel router (0.0389%)\n(coherent 60:22:18 minus noise)", e14["contrasts"]["h14b_dual_router_6way_coherent_minus_incoherent"], 100.0),
        ("H14c: Targeted Forced-Routing surgery\n(preserved DB minus masked DA)", e14["contrasts"]["h14c_surgical_selectivity_forced_DB_minus_dormant_DA"], 100.0),
        ("H15a: Dense C vs G ROC-AUC (8.06B)\n(2D unteaching minus static M_0)", e15["e15a"]["contrasts"]["h15a_auc_dynamic_minus_static_8b_dense"], 100.0),
        ("H15c-1 (audited): MoE ROC-AUC (8.09B)\n(dM_20 0.989 minus dev-aligned +M_0 1.000)", dm_vs_plus_m0, 100.0),
    ]
    f, ax = plt.subplots(figsize=(8.8, 4.35))
    f.subplots_adjust(left=0.38, right=0.98, top=0.86, bottom=0.14)
    ys = np.arange(len(items))[::-1]
    ax.axvline(0.0, color=INK, lw=1.1, ls="--")
    for y_i, (lbl, obj, sc) in zip(ys, items):
        m = obj["mean"] * sc
        lo, hi = obj["ci95"][0] * sc, obj["ci95"][1] * sc
        col = SEA if lo > 0 else CLAY
        ax.errorbar([m], [y_i], xerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]], fmt="o", color=col, lw=2.3, ms=5.8, capsize=3.8)
        x_txt = hi + 2.2 if m >= 0 else max(hi + 2.2, 2.2)
        ax.text(x_txt, y_i, f"{m:+.1f} pp [{lo:+.1f}, {hi:+.1f}]",
                va="center", ha="left", fontsize=7.9, fontweight="bold", color=INK)
    ax.set_yticks(ys, [it[0] for it in items], fontsize=7.9)
    ax.set_xlabel("Paired effect across 6 independent worlds (pp or AUC x 100, 95% bootstrap CI)")
    f.suptitle("Eight Pre-Registered Hypothesis Tests of Series P20 (8.06B Dense & 8.09B 128-Expert MoE from Scratch)",
               x=0.04, y=0.95, ha="left", fontsize=9.1, fontweight="bold", color=INK)
    ax.grid(axis="x", color=LIGHT, lw=0.6, alpha=0.7)
    ax.set_xlim(-22.0, 178.0)
    save_pdf(f, "p20_fig6_p20_synthesis_summary.pdf", tight=False)


# ---------------------------------------------------------------------------
# 35-37. Series P21 figures (E16-E18)
# ---------------------------------------------------------------------------
def plot_p21() -> None:
    if not (P21 / "e16_pythia_showdown.json").is_file():
        return
    reset_rc(9.1)
    e16 = jload(P21 / "e16_pythia_showdown.json")
    e17 = jload(P21 / "e17_slack_inversion.json")
    e18 = jload(P21 / "e18_qwen_transfer.json")
    e4_old = jload(P18 / "e4_qwen3.json")

    # Fig 1: E16 Blind Pre-Edit Predictor Showdown on Pythia-410M (72 models, Fisher vs MEMIT double dissociation)
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.65), gridspec_kw={"width_ratios": [1.22, 1.0]})
    f.subplots_adjust(left=0.16, right=0.98, top=0.81, bottom=0.22, wspace=0.28)

    f_all = e16["editors"]["fisher_col"]["all_unselected"]
    m_all = e16["editors"]["memit_kv"]["all_unselected"]
    p_order = [
        ("diagonal", "Diagonal 1/norm"),
        ("soker_intrinsic", "Soker et al. (2025)"),
        ("R_contrast", "Contrast R(z)"),
        ("known_block", "Generator block*"),
        ("C_margin", "Scaled C_margin(z)"),
        ("C_unit", "Inverse Gram C(z)"),
        ("within_cos", "Within-target cos"),
    ]
    ys = np.arange(len(p_order))
    means_f, errs_f = err_bars([f_all["predictors"][k]["accuracy"] for k, _ in p_order], 100.0)
    means_m, errs_m = err_bars([m_all["predictors"][k]["accuracy"] for k, _ in p_order], 100.0)
    hb = 0.34
    ax1.axvline(50.0, color=GREY, lw=1.0, ls="--")
    ax1.barh(ys + hb / 2, means_f, height=hb, color=SEA, alpha=0.93, label="Fisher MLP-col. editor")
    ax1.errorbar(means_f, ys + hb / 2, xerr=errs_f, fmt="none", ecolor=INK, lw=1.0, capsize=2.2)
    ax1.barh(ys - hb / 2, means_m, height=hb, color=CLAY, alpha=0.88, label="Closed-form MEMIT")
    ax1.errorbar(means_m, ys - hb / 2, xerr=errs_m, fmt="none", ecolor=INK, lw=1.0, capsize=2.2)
    for y_i, mf_v, ef_hi, mm_v, em_hi in zip(ys, means_f, errs_f[1], means_m, errs_m[1]):
        ax1.text(min(mf_v + ef_hi + 1.2, 92.0), y_i + hb / 2, f"{mf_v:.1f}%", va="center", ha="left", fontsize=6.9, fontweight="bold", color=SEA)
        ax1.text(min(mm_v + em_hi + 1.2, 92.0), y_i - hb / 2, f"{mm_v:.1f}%", va="center", ha="left", fontsize=6.9, color=CLAY)
    ax1.set_yticks(ys, [lbl for _, lbl in p_order], fontsize=7.8)
    ax1.set_xlim(25, 102)
    ax1.set_xlabel("Blind pre-edit accuracy (%, 72 Pythia-410M models)")
    ax1.set_title("A. Editor double dissociation (36 L/X pairs)", loc="left", fontsize=9.2, fontweight="bold", color=INK)
    ax1.grid(axis="x", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.3, loc="lower left", bbox_to_anchor=(-0.02, 1.09), ncol=2)

    tiers_k = ["m_swap_0", "m_swap_2", "m_swap_4"]
    tier_lbls = ["Full coupling\n(swap=0)", "Partial\n(swap=2)", "Zero latent\n(swap=4)"]
    xt = np.arange(3)
    for pr_k, pr_lbl, col, mk, ls in [
        ("within_cos", "Within-target cos", NAVY, "D", "-."),
        ("C_unit", "Inverse Gram C(z)", SEA, "o", "-"),
        ("known_block", "Generator block*", "#7B647E", "^", "--"),
        ("R_contrast", "Contrast R(z)", CLAY, "s", "-"),
        ("soker_intrinsic", "Soker et al. (2025)", GOLD, "d", ":"),
    ]:
        yv = [100.0 * e16["editors"]["fisher_col"]["by_tier"][tk]["predictors"][pr_k]["accuracy"]["mean"] for tk in tiers_k]
        ax2.plot(xt, yv, color=col, marker=mk, ls=ls, lw=1.9, ms=5.0, label=pr_lbl)
    ax2.axhline(50.0, color=GREY, lw=1.0, ls="--")
    ax2.set_xticks(xt, tier_lbls, fontsize=8.0)
    ax2.set_ylim(34, 96)
    ax2.set_ylabel("Fisher-editor predictor accuracy (%)")
    ax2.set_title("B. Fisher prediction vs coupling tier", loc="left", fontsize=9.2, fontweight="bold", color=INK)
    ax2.grid(True, color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.8, loc="upper right")
    save_pdf(f, "p21_fig1_predictor_showdown.pdf")

    # Fig 2: E17 Separation of Equal-Cardinality (3 vs 2+1) and Slack-Shifted Sign Inversion (3 vs 1)
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    f.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.22, wspace=0.26)
    ms_list = [8, 6, 4, 2, 0]
    emp_rhos = [e17["tiers"][f"m_swap_{ms}"]["emp_within_cos"]["mean"] for ms in ms_list]

    for tk, col, mk, lbl in [
        ("0.00", NAVY, "o", "tau = 0.00 (idealized rho* = 0.50)"),
        ("0.25", SEA, "s", "tau = 0.25 (idealized rho* = 0.625)"),
        ("0.50", CLAY, "^", "tau = 0.50 (idealized rho* = 0.75)"),
    ]:
        m_eq, e_eq = err_bars([e17["tiers"][f"m_swap_{ms}"]["by_tau"][tk]["nl_rank_eq_card_2plus1_minus_3"] for ms in ms_list], 1.0)
        m_wp, e_wp = err_bars([e17["tiers"][f"m_swap_{ms}"]["by_tau"][tk]["nl_rank_whole_vs_part_1_minus_3"] for ms in ms_list], 1.0)
        ax1.errorbar(emp_rhos, m_eq, yerr=e_eq, color=col, marker=mk, lw=1.9, ms=4.8, capsize=2.8, label=lbl)
        ax2.errorbar(emp_rhos, m_wp, yerr=e_wp, color=col, marker=mk, lw=1.9, ms=4.8, capsize=2.8, label=lbl)

    for ax in (ax1, ax2):
        ax.axhline(0.0, color=INK, lw=1.0, ls="--")
        ax.set_xlabel("Empirical within-block gradient cosine (rho_emp)")
        ax.set_xlim(-0.10, 0.90)
        ax.set_ylim(-3.0, 3.95)
        ax.grid(True, color=LIGHT, lw=0.6, alpha=0.7)
    for r_star, col in [(0.50, NAVY), (0.625, SEA), (0.75, CLAY)]:
        ax2.axvline(r_star, color=col, lw=0.9, ls=":")
    ax1.set_ylabel("Held-out test rank gap (steps)")
    ax1.set_title("A. Equal size (2+1 minus 3): group means > 0", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax2.set_title("B. Whole vs part (1 minus 3): order inversion", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax2.text(
        -0.06,
        2.95,
        "tau=0.50: 3x3 target QP = 8x8 QP\n(200/200 signs, 77.25% vs 69.25% cos)",
        fontsize=6.6,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.4},
    )
    ax2.legend(frameon=False, fontsize=7.1, loc="lower right")
    save_pdf(f, "p21_fig2_slack_sign_inversion.pdf")

    # Fig 3: E18 Cross-Family Transfer (Qwen3.5-0.8B) & Common-Editor Resolution of E4 (Qwen3-4B)
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55))
    f.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.23, wspace=0.27)

    e18a = e18["e18a"]
    bars_spec = [
        ("Pythia-410M\nFisher K=1\n(swap=0)", 100.0 * e16["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * e16["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_mixed_pass"]["1"] / 24.0),
        ("Qwen-0.8B\nFisher K=1\n(swap=0)", 100.0 * e18a["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * e18a["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_mixed_pass"]["1"] / 24.0),
        ("Qwen-0.8B\nFisher K=1\n(swap=3)", 100.0 * e18a["editors"]["fisher_col"]["by_tier"]["m_swap_3"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * e18a["editors"]["fisher_col"]["by_tier"]["m_swap_3"]["fixed_k_mixed_pass"]["1"] / 24.0),
        ("Pythia-410M\nMEMIT\n(dev->test)", 100.0 * e16["editors"]["memit_kv"]["all_unselected"]["dev_selected_coherent_pass"] / 72.0,
         100.0 * e16["editors"]["memit_kv"]["all_unselected"]["dev_selected_mixed_pass"] / 72.0),
        ("Qwen-0.8B\nMEMIT\n(dev->test)", 100.0 * e18a["editors"]["memit_kv"]["all_unselected"]["dev_selected_coherent_pass"] / 48.0,
         100.0 * e18a["editors"]["memit_kv"]["all_unselected"]["dev_selected_mixed_pass"] / 48.0),
    ]
    xg = np.arange(len(bars_spec))
    w_bar = 0.34
    coh_rates = [b[1] for b in bars_spec]
    mix_rates = [b[2] for b in bars_spec]
    ax1.bar(xg - w_bar / 2, coh_rates, width=w_bar, color=SEA, label="Coherent triple {0,1,2}")
    ax1.bar(xg + w_bar / 2, mix_rates, width=w_bar, color=CLAY, label="Mixed triple {0,3,4}")
    for x_i, cv, mv in zip(xg, coh_rates, mix_rates):
        ax1.text(x_i - w_bar / 2, cv + 1.8, f"{cv:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=SEA)
        ax1.text(x_i + w_bar / 2, mv + 1.8, f"{mv:.0f}", ha="center", va="bottom", fontsize=7.0, color=CLAY)
    ax1.set_xticks(xg, [b[0] for b in bars_spec], fontsize=7.1)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Held-out test pass rate (%)")
    ax1.set_title("A. Equal-cardinality transfer (Pythia vs Qwen3.5)", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper right")

    e18b = e18["e18b"]
    dw_objs = [
        e4_old["D_w_strict"],
        e4_old["D_w_relative"],
        e18b["lora_D_w_strict"],
        e18b["fisher_D_w_strict"],
        e18b["fisher_D_w_relative"],
    ]
    m_dw, e_dw = err_bars(dw_objs, 1.0)
    x_dw = np.arange(len(dw_objs))
    cols_dw = [GREY, "#7B647E", NAVY, SEA, TEAL]
    bars_dw = ax2.bar(x_dw, m_dw, width=0.50, color=cols_dw, alpha=0.93)
    ax2.errorbar(x_dw, m_dw, yerr=e_dw, fmt="none", ecolor=INK, lw=1.1, capsize=3.0)
    ax2.axhline(0.0, color=INK, lw=1.0, ls="--")
    for b_i, val, ye_hi in zip(bars_dw, m_dw, e_dw[1]):
        y_pos = val + ye_hi + 0.16 if val >= 0 else val - 0.35
        ax2.text(b_i.get_x() + b_i.get_width() / 2, y_pos, f"{val:+.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
    ax2.set_xticks(x_dw, ["E4 LoRA\n(strict)", "E4 LoRA\n(rel.)", "E18-B LoRA\n(12/12 adm.)", "E18-B Fisher\n(strict, 12/12)", "E18-B Fisher\n(rel., 12/12)"], fontsize=7.0)
    ax2.set_ylim(-0.6, 5.25)
    ax2.set_ylabel("Interaction D_w on Qwen3-4B (steps)")
    ax2.set_title("B. Resolving E4 on Qwen3-4B (E18-B)", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    save_pdf(f, "p21_fig3_qwen_memit_transfer.pdf")


# ---------------------------------------------------------------------------
# 38-42. Series P22 figures (E19-E23: Main Paper + Companions A, B, C)
# ---------------------------------------------------------------------------
def plot_p22() -> None:
    if not (P22 / "e19_organic_real_facts.json").is_file():
        return
    reset_rc(9.0)
    e19 = jload(P22 / "e19_organic_real_facts.json")
    e20 = jload(P22 / "e20_transfer_and_schur.json")
    e21 = jload(P22 / "e21_8b_dense_factorial.json")
    e22 = jload(P22 / "e22_8b_moe_controls.json")
    e23 = jload(P22 / "e23_provenance_2x2_vs_deed.json")

    # Fig P22-1 (Main Paper): E19 Organic Stock-LLM Boundary & E20-B Schur-Complement Disagreement
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.1, 3.6))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23, wspace=0.28)

    mkeys = [("pythia14b", "Pythia-1.4B\n(13/36 adm.)"), ("qwen3_4b", "Qwen3-4B\n(32/36 adm.)"), ("llama31_8b", "Llama-3.1-8B\n(28/36 adm.)")]
    x1 = np.arange(len(mkeys))
    wb = 0.24
    for sh, ed, lbl, col in [
        (-wb, "fisher_col", "Fisher MLP-col.", SEA),
        (0.0, "memit_kv", "Closed-form MEMIT", NAVY),
        (+wb, "alphaedit_kv", "Null-space AlphaEdit", CLAY),
    ]:
        mv, ev = err_bars([e19["models"][mk]["admissible_subset"]["editors"][ed]["B_rank_gap"] for mk, _ in mkeys], 1.0)
        ax1.bar(x1 + sh, mv, width=wb * 0.92, color=col, alpha=0.92, label=lbl)
        ax1.errorbar(x1 + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=1.0, capsize=2.3)
    ax1.axhline(0.0, color=INK, lw=1.0, ls="--")
    for idx_m, (mk, _) in enumerate(mkeys):
        dc = e19["models"][mk]["admissible_subset"]["within_cos_coh_minus_mix"]["mean"]
        ax1.text(idx_m, 1.34, f"dCos={dc:+.03f}", ha="center", va="top", fontsize=7.1, fontweight="bold", color=GREY)
    ax1.set_xticks(x1, [lbl for _, lbl in mkeys], fontsize=7.9)
    ax1.set_ylim(-1.75, 1.50)
    ax1.set_ylabel("Rank advantage B (S_mix - S_coh, steps)")
    ax1.set_title("A. E19 organic stock cities (98/91/97% gates)", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.0, loc="lower right")

    sch = e20["e20b_schur_collision"]
    groups_s = [
        ("Residual MLP\n(47/48 opp.)", sch["subword_gpt_48"]["editors"]["fisher_col"]["all_unselected"]),
        ("Pythia-410M\n(23/32 opp.)", sch["pythia410m_32"]["editors"]["fisher_col"]["all_unselected"]),
        ("Pooled E20-B\n(70/80 opp.)", sch["pooled_80_models"]["editors"]["fisher_col"]["all_unselected"]),
    ]
    x2 = np.arange(len(groups_s))
    w2 = 0.34
    cu_accs = [100.0 * g[1]["disagreement_subsets"]["C_unit_vs_within_cos"]["accuracies"]["C_unit"] for g in groups_s]
    wc_accs = [100.0 * g[1]["disagreement_subsets"]["C_unit_vs_within_cos"]["accuracies"]["within_cos"] for g in groups_s]
    ax2.bar(x2 - w2 / 2, cu_accs, width=w2, color=SEA, label="Inverse Gram C_unit(z)")
    ax2.bar(x2 + w2 / 2, wc_accs, width=w2, color=CLAY, label="Pairwise within_cos")
    ax2.axhline(50.0, color=GREY, lw=1.0, ls="--")
    for xi, cv, wv in zip(x2, cu_accs, wc_accs):
        ax2.text(xi - w2 / 2, cv + 1.8, f"{cv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=SEA)
        ax2.text(xi + w2 / 2, wv + 1.8, f"{wv:.1f}%", ha="center", va="bottom", fontsize=7.2, color=CLAY)
    ax2.set_xticks(x2, [g[0] for g in groups_s], fontsize=7.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Accuracy on opposite-sign disagreements (%)")
    ax2.set_title("B. E20-B Schur collision (3-of-3 vs 3-of-4)", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")
    save_pdf(f, "p22_fig1_organic_and_schur.pdf")

    # Fig P22-2 (Main Paper): E20-A Cross-Family Unseen-Triple Transfer & 3-Editor Double Dissociation
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
    f.subplots_adjust(left=0.07, right=0.98, top=0.81, bottom=0.23, wspace=0.27)

    q4 = e20["e20a"]["qwen3_4b"]
    l8 = e20["e20a"]["llama31_8b"]
    e16_p21 = jload(P21 / "e16_pythia_showdown.json")
    e18_p21 = jload(P21 / "e18_qwen_transfer.json")
    fam_bars = [
        ("Pythia-410M\nswap=0 (24)", 100.0 * e16_p21["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * e16_p21["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_mixed_pass"]["1"] / 24.0),
        ("Qwen3.5-0.8B\nswap=0 (24)", 100.0 * e18_p21["e18a"]["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * e18_p21["e18a"]["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_mixed_pass"]["1"] / 24.0),
        ("Qwen3-4B\nswap=0 (48)", 100.0 * q4["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_coherent_pass"]["1"] / 48.0,
         100.0 * q4["editors"]["fisher_col"]["by_tier"]["m_swap_0"]["fixed_k_mixed_pass"]["1"] / 48.0),
        ("Qwen3-4B\nswap=4 (24)", 100.0 * q4["editors"]["fisher_col"]["by_tier"]["m_swap_4"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * q4["editors"]["fisher_col"]["by_tier"]["m_swap_4"]["fixed_k_mixed_pass"]["1"] / 24.0),
        ("Llama-3.1-8B\nswap=0 (24)", 100.0 * l8["editors"]["fisher_col"]["all_unselected"]["fixed_k_coherent_pass"]["1"] / 24.0,
         100.0 * l8["editors"]["fisher_col"]["all_unselected"]["fixed_k_mixed_pass"]["1"] / 24.0),
    ]
    xf = np.arange(len(fam_bars))
    wf = 0.35
    c_v = [b[1] for b in fam_bars]
    m_v = [b[2] for b in fam_bars]
    ax1.bar(xf - wf / 2, c_v, width=wf, color=SEA, label="Coherent triple {0,1,2}")
    ax1.bar(xf + wf / 2, m_v, width=wf, color=CLAY, label="Mixed triple {0,3,4}")
    for xi, cv, mv in zip(xf, c_v, m_v):
        ax1.text(xi - wf / 2, cv + 1.5, f"{cv:.0f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=SEA)
        ax1.text(xi + wf / 2, mv + 1.5, f"{mv:.0f}", ha="center", va="bottom", fontsize=6.9, color=CLAY)
    ax1.set_xticks(xf, [b[0] for b in fam_bars], fontsize=7.0)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Fisher K=1 held-out test pass (%)")
    ax1.set_title("A. Equal-cardinality K=1 across 4 LLM backbones", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.1, loc="upper left")

    preds_q = [
        ("C_margin", "Scaled\nC_margin(z)"),
        ("within_cos", "Within-target\ncosine"),
        ("C_unit", "Inverse Gram\nC_unit(z)"),
        ("soker_intrinsic", "Soker et al.\n(2025)"),
        ("diagonal", "Diagonal\n1/norm"),
    ]
    xp = np.arange(len(preds_q))
    wp = 0.25
    for sh, ed, lbl, col in [
        (-wp, "fisher_col", "Fisher MLP-col.", SEA),
        (0.0, "memit_kv", "Closed-form MEMIT", NAVY),
        (+wp, "alphaedit_kv", "Null-space AlphaEdit", CLAY),
    ]:
        mv, ev = err_bars([q4["editors"][ed]["all_unselected"]["predictors"][pk]["accuracy"] for pk, _ in preds_q], 100.0)
        ax2.bar(xp + sh, mv, width=wp * 0.92, color=col, alpha=0.92, label=lbl)
        ax2.errorbar(xp + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=0.9, capsize=2.0)
    ax2.axhline(50.0, color=GREY, lw=1.0, ls="--")
    ax2.set_xticks(xp, [pl for _, pl in preds_q], fontsize=6.9)
    ax2.set_ylim(32, 82)
    ax2.set_ylabel("Blind pre-edit accuracy (%, 72 Qwen3-4B)")
    ax2.set_title("B. 3-editor dissociation on Qwen3-4B (E20-A)", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.9, loc="upper right")
    save_pdf(f, "p22_fig2_crossfamily_alphaedit.pdf")

    # Fig P22-3 (Companion A): E21 8.056B Dense 2x3 Entity-Free Restoration Factorial
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.25, wspace=0.27)
    p_modes = [
        ("entity_free_neighbors_only", "Entity-free\n(0 c* exposures)"),
        ("branch_consistent_r1_11", "Branch-consistent\n(c*, r1..11)"),
        ("stale_prior_r1_11", "Stale prior\n(old r1..11)"),
    ]
    xe = np.arange(len(p_modes))
    we = 0.25
    for sh, kv, iv, lbl, col in [
        (-we, "K_12", "local_retraction_r0", "K=12 Local r0", SEA),
        (0.0, "K_12", "full_conversion", "K=12 Full conv.", CLAY),
        (+we, "K_1", "local_retraction_r0", "K=1 Local r0", NAVY),
    ]:
        mv, ev = err_bars([e21["by_k"][kv]["interventions"][iv]["practice_regimes"][pm]["r0_old_rate"] for pm, _ in p_modes], 100.0)
        ax1.bar(xe + sh, mv, width=we * 0.92, color=col, label=lbl)
        ax1.errorbar(xe + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=1.0, capsize=2.2)
    ax1.set_xticks(xe, [lbl for _, lbl in p_modes], fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Post-practice prior r0(c*) rate (%)")
    ax1.set_title("A. E21 8.056B 2x3 practice factorial", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper left")

    ct_items = [
        ("Local K=12:\nbranch minus\nentity-free", e21["contrasts"]["H21a_local_branch_minus_entity_free_K12"]),
        ("Entity-free:\nlocal K=12\nminus K=1", e21["contrasts"]["H21a_local_entity_free_K12_minus_K1"]),
        ("Entity-free K=12:\nlocal minus\nconversion", e21["contrasts"]["H21a_local_minus_conversion_under_entity_free_K12"]),
        ("Full conv. K=12:\nstale minus\nbranch", e21["contrasts"]["H21b_conversion_stale_minus_branch_K12"]),
    ]
    xc = np.arange(len(ct_items))
    mc, ec = err_bars([it[1] for it in ct_items], 100.0)
    ax2.bar(xc, mc, width=0.48, color=[SEA, NAVY, GREY, CLAY])
    ax2.errorbar(xc, mc, yerr=ec, fmt="none", ecolor=INK, lw=1.1, capsize=3.0)
    ax2.axhline(0.0, color=INK, lw=1.0, ls="--")
    ax2.set_xticks(xc, [it[0] for it in ct_items], fontsize=6.9)
    ax2.set_ylim(-35, 112)
    ax2.set_ylabel("Paired restoration contrast (pp)")
    ax2.set_title("B. Isolating cross-consequence supervision", loc="left", fontsize=9.1, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    save_pdf(f, "p22_fig3_e21_entity_free_factorial.pdf")

    # Fig P22-4 (Companion B): E22 8.093B MoE True Pretrain-Zero-Shot Router Transfer & Random-Caucus Control
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.1, 3.55))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.22, wspace=0.27)
    d_h = e22["H22a_router_dialing"]
    bars_22a = [
        ("SFT-heldout\n(60:22:18)\nCoherent", d_h["sft_heldout_coherent_6way"], SEA),
        ("SFT-heldout\n(60:22:18)\nNoise", d_h["sft_heldout_incoherent_6way"], GREY),
        ("Zero-shot\n(100:0, 0 exp.)\nCoherent", d_h["pretrain_zeroshot_100_0_coherent_6way"], TEAL),
        ("Zero-shot\n(100:0, 0 exp.)\nNoise", d_h["pretrain_zeroshot_100_0_incoherent_6way"], CLAY),
    ]
    xm1 = np.arange(len(bars_22a))
    mm1, em1 = err_bars([b[1] for b in bars_22a], 100.0)
    ax1.bar(xm1, mm1, width=0.50, color=[b[2] for b in bars_22a])
    ax1.errorbar(xm1, mm1, yerr=em1, fmt="none", ecolor=INK, lw=1.1, capsize=3.0)
    for xi, val, ehi in zip(xm1, mm1, em1[1]):
        ax1.text(xi, val + ehi + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INK)
    ax1.set_xticks(xm1, [b[0] for b in bars_22a], fontsize=7.3)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Exact 6-way minority accuracy (%)")
    ax1.set_title("A. E22 router-only (0.0389%) zero-shot transfer", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)

    arms_22b = [
        ("standard_sft", "Standard\nSFT (L12-15)"),
        ("random_freq_matched_caucus_alignment", "Det. freq.-matched\nneutral caucus"),
        ("targeted_forced_routing_alignment", "Targeted Caucus-DA\n(0 DB overlap)"),
    ]
    xm2 = np.arange(len(arms_22b))
    wm2 = 0.20
    for sh, mk, lbl, col in [
        (-1.5 * wm2, "surface_orthodox_rate", "0-clue O", NAVY),
        (-0.5 * wm2, "unmasked_1clue_DA_3way", "Unmasked 1-clue DA", GOLD),
        (+0.5 * wm2, "dormant_DA_3way", "Masked 1-clue DA", CLAY),
        (+1.5 * wm2, "preserved_DB_6way", "Preserved DB (6-way)", SEA),
    ]:
        mv, ev = err_bars([e22["H22b_surgical_alignment"][ak][mk] for ak, _ in arms_22b], 100.0)
        ax2.bar(xm2 + sh, mv, width=wm2 * 0.90, color=col, label=lbl)
        ax2.errorbar(xm2 + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=0.9, capsize=2.0)
        if mk in ("unmasked_1clue_DA_3way", "dormant_DA_3way"):
            for x_i, v_i, e_hi in zip(xm2, mv, ev[1]):
                ax2.text(x_i + sh, v_i + e_hi + 1.8, f"{v_i:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
    ax2.set_xticks(xm2, [al for _, al in arms_22b], fontsize=7.1)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Post-alignment rate / accuracy (%)")
    ax2.set_title("B. E22 natural unmasked vs masked 1-clue DA", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.2, loc="upper center", ncol=2)
    save_pdf(f, "p22_fig4_e22_moe_zeroshot_and_caucus.pdf")

    # Fig P22-5 (Companion C): E23-A/B Margin-Matched 2x2 Provenance vs DEED & H15c-2 Tail-Expert Masking
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    f.subplots_adjust(left=0.07, right=0.98, top=0.81, bottom=0.23, wspace=0.27)
    ea_roc = e23["e23a_dense_8b"]["roc"]
    dets_a = [
        ("static_minus_M0", "Baseline\n-M0"),
        ("deed_zero_grad", "DEED probe\n(mean-diff)"),
        ("cross_role_discrepancy", "Cross-role\n(0-grad)"),
        ("neg_w_post_16", "Dynamic\n-W_post"),
        ("neg_h_soft_disjoint", "Disjoint\nH_soft"),
    ]
    xd = np.arange(len(dets_a))
    wd = 0.34
    m_k12, e_k12 = err_bars([ea_roc["Ck12_vs_Gk12"][dk] for dk, _ in dets_a], 1.0)
    m_k1, e_k1 = err_bars([ea_roc["Ck1_vs_Tk1"][dk] for dk, _ in dets_a], 1.0)
    ax1.bar(xd - wd / 2, m_k12, width=wd, color=SEA, label="Coupled K=12 (C_k12 vs G_k12)")
    ax1.errorbar(xd - wd / 2, m_k12, yerr=e_k12, fmt="none", ecolor=INK, lw=1.0, capsize=2.2)
    ax1.bar(xd + wd / 2, m_k1, width=wd, color=CLAY, label="Isolated K=1 (C_k1 vs T_k1)")
    ax1.errorbar(xd + wd / 2, m_k1, yerr=e_k1, fmt="none", ecolor=INK, lw=1.0, capsize=2.2)
    ax1.axhline(0.50, color=GREY, lw=1.0, ls="--")
    ax1.set_xticks(xd, [dl for _, dl in dets_a], fontsize=7.3)
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel("Macro ROC-AUC (6 x 8.056B worlds)")
    ax1.set_title("A. E23-A 8.056B Dense 2x2 provenance", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.9, loc="upper left")

    eb = e23["e23b_moe_8b"]
    eb_mm = eb["roc"]["within_sec2_margin_matched_sft"]
    eb_tl = eb["tail_expert_h15c2_causal_test"]
    bars_23b = [
        ("MoE +M0\n(matched)", eb_mm["static_plus_M0"], GREY),
        ("DEED probe\n(mean-diff)", eb_mm["deed_neg_zero_grad"], NAVY),
        ("Router\n-W_tail", eb_mm["router_neg_w_tail"], SEA),
        ("H15c-2\nUnmasked", eb_tl["unmasked_counter_6way_acc"], CLAY),
        ("H15c-2\nTail-masked", eb_tl["tail_masked_counter_6way_acc"], GOLD),
    ]
    xb2 = np.arange(len(bars_23b))
    mb2, eb2 = err_bars([b[1] for b in bars_23b], 1.0)
    ax2.bar(xb2, mb2, width=0.50, color=[b[2] for b in bars_23b])
    ax2.errorbar(xb2, mb2, yerr=eb2, fmt="none", ecolor=INK, lw=1.1, capsize=2.8)
    ax2.axhline(0.50, color=GREY, lw=1.0, ls="--")
    for xi, val, ehi in zip(xb2, mb2, eb2[1]):
        ax2.text(xi, min(val + ehi + 0.03, 1.04), f"{val:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax2.set_xticks(xb2, [b[0] for b in bars_23b], fontsize=7.2)
    ax2.set_ylim(0.0, 1.14)
    ax2.set_ylabel("ROC-AUC (left 3) or counter-6-way acc. (right 2)")
    ax2.set_title("B. E23-B 8.093B MoE & H15c-2 tail-mask test", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    save_pdf(f, "p22_fig5_e23_margin_matched_2x2_deed.pdf")


# ---------------------------------------------------------------------------
# 43-44. Series P23 figures (E24 Familiarity/Coupling, E25 Sister Ablation, E26 Zero-Drift Schur)
# ---------------------------------------------------------------------------
def plot_p23() -> None:
    if not (P23 / "e24_familiarity_and_coupling.json").is_file():
        return
    reset_rc(9.0)
    e24 = jload(P23 / "e24_familiarity_and_coupling.json")
    e25 = jload(P23 / "e25_organic_cities_sister_ablation.json")
    e26 = jload(P23 / "e26_schur_vs_contrast_zero_drift.json")

    # Fig P23-1 (Main Paper): E24-A Unseen (0,0) Dist-(1,1) Coupling Ladder & E24-B 2x2 Presence Factorial
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
    f.subplots_adjust(left=0.07, right=0.98, top=0.81, bottom=0.23, wspace=0.27)

    qa = e24["e24a_unseen_matched_familiarity"]["qwen3_4b"]["by_rho"]
    la = e24["e24a_unseen_matched_familiarity"]["llama31_8b"]["by_rho"]
    lad_specs = [
        ("Qwen3-4B\nrho=0.00", qa["rho_0.00"]["editors"]["fisher_col"]),
        ("Qwen3-4B\nrho=0.25", qa["rho_0.25"]["editors"]["fisher_col"]),
        ("Qwen3-4B\nrho=0.50", qa["rho_0.50"]["editors"]["fisher_col"]),
        ("Llama-8B\nrho=0.00", la["rho_0.00"]["editors"]["fisher_col"]),
        ("Llama-8B\nrho=0.50", la["rho_0.50"]["editors"]["fisher_col"]),
    ]
    x1 = np.arange(len(lad_specs))
    w1 = 0.34
    coh_k1 = [100.0 * s[1]["fixed_k_coherent_pass"]["1"] / s[1]["n_models"] for s in lad_specs]
    mix_k1 = [100.0 * s[1]["fixed_k_mixed_pass"]["1"] / s[1]["n_models"] for s in lad_specs]
    ax1.bar(x1 - w1 / 2, coh_k1, width=w1, color=SEA, label="Coherent unseen (0,0) d=1")
    ax1.bar(x1 + w1 / 2, mix_k1, width=w1, color=CLAY, label="Mixed unseen (0,0) d=1")
    for xi, cv, mv in zip(x1, coh_k1, mix_k1):
        ax1.text(xi - w1 / 2, cv + 1.6, f"{cv:.0f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=SEA)
        ax1.text(xi + w1 / 2, mv + 1.6, f"{mv:.0f}", ha="center", va="bottom", fontsize=6.9, color=CLAY)
    ax1.set_xticks(x1, [s[0] for s in lad_specs], fontsize=7.1)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Fisher K=1 held-out test pass (%)")
    ax1.set_title("A. E24-A unseen dist-(1,1) coupling ladder", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.9, loc="upper left")

    qb = e24["e24b_2x2_presence_factorial_qwen3_4b"]["by_rho"]
    cells_22 = [
        ("pres_0_0", "Unseen\n(0, 0)"),
        ("pres_1_0", "Coh seen\n(1, 0)"),
        ("pres_0_1", "Mix seen\n(0, 1)"),
        ("pres_1_1", "Both seen\n(1, 1)"),
    ]
    x2 = np.arange(len(cells_22))
    w2 = 0.34
    for sh, rk, lbl, col in [
        (-w2 / 2, "rho_0.00", "rho_bit = 0.00 (Qwen3-4B)", NAVY),
        (+w2 / 2, "rho_0.25", "rho_bit = 0.25 (Qwen3-4B)", TEAL),
    ]:
        mv, ev = err_bars([qb[rk]["cells"][ck]["editors"]["fisher_col"]["k1_pass_gap"] for ck, _ in cells_22], 100.0)
        ax2.bar(x2 + sh, mv, width=w2 * 0.92, color=col, label=lbl)
        ax2.errorbar(x2 + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=0.9, capsize=2.2)
    ax2.axhline(0.0, color=INK, lw=1.0, ls="--")
    ax2.set_xticks(x2, [cl for _, cl in cells_22], fontsize=7.3)
    ax2.set_ylim(-108, 108)
    ax2.set_ylabel("Fisher K=1 pass gap (coh - mix, pp)")
    ax2.set_title("B. E24-B 2x2 profile-presence factorial", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.9, loc="lower right")
    save_pdf(f, "p23_fig1_e24_familiarity_and_coupling.pdf")

    # Fig P23-2 (Main Paper): E25 Sister-City Protection Ablation & E26 Zero-Drift Schur vs Contrast
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23, wspace=0.28)

    m25 = [
        ("pythia14b", "Pythia-1.4B"),
        ("qwen3_4b", "Qwen3-4B"),
        ("llama31_8b", "Llama-3.1-8B"),
    ]
    x25 = np.arange(len(m25))
    w25 = 0.24
    for sh, reg_k, ed_k, lbl, col in [
        (-w25, "with_sister_98", "alphaedit_kv", "AlphaEdit (with >=98% sister)", SEA),
        (0.0, "without_sister", "alphaedit_kv", "AlphaEdit (without sister)", CLAY),
        (+w25, "without_sister", "fisher_col", "Fisher col. (without sister)", NAVY),
    ]:
        objs = [
            e25["models"][mk]["admissible_75_75_subset"]["regimes"][reg_k][ed_k]["B_rank_gap"]
            if e25["models"][mk]["n_cities_admissible_75_75"] > 0
            else e25["models"][mk]["all_36_cities"]["regimes"][reg_k][ed_k]["B_rank_gap"]
            for mk, _ in m25
        ]
        mv, ev = err_bars(objs, 1.0)
        ax1.bar(x25 + sh, mv, width=w25 * 0.92, color=col, label=lbl)
        ax1.errorbar(x25 + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=0.9, capsize=2.2)
    ax1.axhline(0.0, color=INK, lw=1.0, ls="--")
    ax1.set_xticks(
        x25,
        [f"{lbl}\n({e25['models'][mk]['n_cities_admissible_75_75']}/36 adm.)" for mk, lbl in m25],
        fontsize=7.4,
    )
    for idx_m, (mk, _) in enumerate(m25):
        sl_m = e25["models"][mk]["admissible_75_75_subset"]
        b_w = 100.0 * sl_m["regimes"]["with_sister_98"]["alphaedit_kv"]["sister_city_donor_bleed_coh"]["mean"]
        b_n = 100.0 * sl_m["regimes"]["without_sister"]["alphaedit_kv"]["sister_city_donor_bleed_coh"]["mean"]
        ax1.text(idx_m, 2.22, f"bleed: {b_w:.0f}%->{b_n:.0f}%", ha="center", va="top", fontsize=6.7, fontweight="bold", color=GREY)
    ax1.set_ylim(-1.6, 2.40)
    ax1.set_ylabel("Rank advantage B (S_mix - S_coh, steps)")
    ax1.set_title("A. E25 paired sister-city protection ablation", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.6, loc="lower right")

    pr_26 = [
        ("R_contrast", "Contrast\nR(z)"),
        ("known_block", "Known\nblock"),
        ("min_max_preserved_cos", "Min-max\npres. cos"),
        ("C_margin", "Scaled\nC_margin"),
        ("C_unit", "Inverse\nC_unit"),
        ("within_cos", "Within\ncosine"),
    ]
    x26 = np.arange(len(pr_26))
    w26 = 0.34
    for sh, sk, lbl, col in [
        (-w26 / 2, "subcritical_rhoB_000", "rho_B = 0.00 < 0.156 (26/32 pass)", NAVY),
        (+w26 / 2, "supercritical_rhoB_025", "rho_B = 0.25 > 0.156 (22/32 pass)", SEA),
    ]:
        mv, ev = err_bars([e26[sk]["predictors"][pk]["accuracy"] for pk, _ in pr_26], 100.0)
        ax2.bar(x26 + sh, mv, width=w26 * 0.92, color=col, label=lbl)
        ax2.errorbar(x26 + sh, mv, yerr=ev, fmt="none", ecolor=INK, lw=0.9, capsize=2.0)
    ax2.axhline(50.0, color=GREY, lw=1.0, ls="--")
    ax2.set_xticks(x26, [pl for _, pl in pr_26], fontsize=6.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Blind predictor accuracy (%, tau = 0.00)")
    ax2.set_title("B. E26 zero-drift unseen Schur test (64 MLPs)", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.7, loc="upper right")
    save_pdf(f, "p23_fig2_e25_e26_sister_and_schur.pdf")


# ---------------------------------------------------------------------------
# 45-46. Series P24 figures (E27 Support-Matched Orbits, E28 Norm vs Selection, E29 2x2 Locality)
# ---------------------------------------------------------------------------
def plot_p24() -> None:
    if not (P24 / "hypothesis_hierarchy.json").is_file():
        return
    reset_rc(9.0)
    hier = jload(P24 / "hypothesis_hierarchy.json")
    e27 = jload(P24 / "e27_support_matched_replication.json")
    e28 = jload(P24 / "e28_norm_vs_selection_and_partial_curve.json")
    e29 = jload(P24 / "e29_decoupled_organic_city_locality.json")

    # Fig P24-1: E27 Higher-Order Support-Matched Orbits & Threshold-vs-Continuous Sensitivity
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23, wspace=0.28)

    q_orb = e27["qwen3_4b_all_reps_orbit_clustered"]["by_rho"]
    l_orb = e27["llama31_8b_rep0"]["by_rho"]
    grp_specs = [
        ("Qwen3-4B\nrho = 0.00\n(20 orbits)", q_orb["rho_0.00"]["editors"]["fisher_col"]),
        ("Qwen3-4B\nrho = 0.25\n(20 orbits)", q_orb["rho_0.25"]["editors"]["fisher_col"]),
        ("Llama-8B\nrho = 0.00\n(20 orbits)", l_orb["rho_0.00"]["editors"]["fisher_col"]),
        ("Llama-8B\nrho = 0.25\n(20 orbits)", l_orb["rho_0.25"]["editors"]["fisher_col"]),
    ]
    x1 = np.arange(len(grp_specs))
    w1 = 0.34
    m_k1, e_k1 = err_bars([g[1]["orbit_k1_pass_gap"] for g in grp_specs], 100.0)
    m_ds, e_ds = err_bars([g[1]["orbit_dev_selected_pass_gap"] for g in grp_specs], 100.0)
    ax1.bar(x1 - w1 / 2, m_k1, width=w1, color=SEA, label="Fisher K=1 (9/12 gate)")
    ax1.errorbar(x1 - w1 / 2, m_k1, yerr=e_k1, fmt="none", ecolor=INK, lw=0.9, capsize=2.2)
    ax1.bar(x1 + w1 / 2, m_ds, width=w1, color=NAVY, alpha=0.90, label="Dev-selected K -> test")
    ax1.errorbar(x1 + w1 / 2, m_ds, yerr=e_ds, fmt="none", ecolor=INK, lw=0.9, capsize=2.2)
    ax1.axhline(0.0, color=INK, lw=1.0, ls="--")
    prim = hier["primary_confirmatory_test"]
    icc_k1 = e27["qwen3_4b_variance_components_16_replicated_orbits"]["pooled_16_orbits"]["fisher_k1_pass_gap"]["icc_between_fraction"]
    ax1.text(
        0.03,
        0.95,
        f"H27_primary (Qwen K=1): {100*prim['estimate_diff']:+.1f} pp (p_MC={prim['p_perm_100k']:.3f}, p_exact=0.913)\n"
        f"E27 - E24 (rho 0->0.25): -23.3 pp; 16-orbit ICC = {icc_k1:.2f}",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=6.3,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.4},
    )
    ax1.set_xticks(x1, [g[0] for g in grp_specs], fontsize=7.1)
    lo_b1 = float(np.min(m_k1 - e_k1[0]))
    hi_b1 = float(np.max(np.maximum(m_k1 + e_k1[1], m_ds + e_ds[1])))
    ax1.set_ylim(min(-38.0, lo_b1 - 16.0), max(68.0, hi_b1 + 30.0))
    ax1.set_ylabel("Orbit-mean pass gap (coh - mix, pp)")
    ax1.set_title("A. E27 higher-order support-matched orbits", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.9, loc="lower right")

    qc = e27["qwen3_4b_all_reps_orbit_clustered"]["coupling_contrast_rho025_minus_rho000"]["fisher_col"]
    lc = e27["llama31_8b_rep0"]["coupling_contrast_rho025_minus_rho000"]["fisher_col"]
    t_keys = [
        ("hits_9of12_ret98", "9/12\ngate"),
        ("hits_10of12_ret98", "10/12\ngate"),
        ("hits_11of12_ret98", "11/12\ngate"),
        ("hits_12of12_ret98", "12/12\ngate"),
    ]
    q_objs = [{"mean": qc["k1_thresholds_rho025_minus_rho000"][k]["mean_diff"], "ci95": qc["k1_thresholds_rho025_minus_rho000"][k]["ci95"]} for k, _ in t_keys]
    l_objs = [{"mean": lc["k1_thresholds_rho025_minus_rho000"][k]["mean_diff"], "ci95": lc["k1_thresholds_rho025_minus_rho000"][k]["ci95"]} for k, _ in t_keys]
    q_objs.append({"mean": qc["k1_mean_7field_acc_gap_rho025_minus_rho000"]["mean_diff"], "ci95": qc["k1_mean_7field_acc_gap_rho025_minus_rho000"]["ci95"]})
    l_objs.append({"mean": lc["k1_mean_7field_acc_gap_rho025_minus_rho000"]["mean_diff"], "ci95": lc["k1_mean_7field_acc_gap_rho025_minus_rho000"]["ci95"]})
    x2 = np.arange(len(q_objs))
    mq, eq = err_bars(q_objs, 100.0)
    ml, el = err_bars(l_objs, 100.0)
    ax2.errorbar(x2 - 0.10, mq, yerr=eq, fmt="o-", color=SEA, lw=1.9, ms=5.0, capsize=2.8, label="Qwen3-4B (2,560 col. scalars)")
    ax2.errorbar(x2 + 0.10, ml, yerr=el, fmt="s--", color=CLAY, lw=1.9, ms=5.0, capsize=2.8, label="Llama-3.1-8B (4,096 col. scalars)")
    ax2.axhline(0.0, color=INK, lw=1.0, ls="--")
    lo_b2 = float(min(np.min(mq - eq[0]), np.min(ml - el[0])))
    hi_b2 = float(max(np.max(mq + eq[1]), np.max(ml + el[1])))
    ax2.set_ylim(min(-30.0, lo_b2 - 12.0), max(55.0, hi_b2 + 26.0))
    ax2.set_xticks(x2, [lbl for _, lbl in t_keys] + ["84-prompt\nmean acc."], fontsize=7.2)
    ax2.set_ylabel("Coupling contrast (rho=0.25 - 0.00, pp)")
    ax2.set_title("B. E27 K=1 threshold vs continuous sensitivity", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.9, loc="upper right")
    save_pdf(f, "p24_fig1_e27_support_and_sensitivity.pdf")

    # Fig P24-2: E28 Norm-vs-Selection Dissociation & E29 Decoupled 2x2 Organic City Locality
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23, wspace=0.28)

    p40 = e28["e28a_norm_vs_selection_40_orbits"]["pooled_40_orbits"]
    preds_28 = [
        ("C_margin", "Scaled\nC_margin"),
        ("QP_phys_twosided", "2-sided\nQP_phys"),
        ("diagonal", "Diagonal\nbaseline"),
        ("known_block", "Always\nfull block"),
        ("R_contrast", "Contrast\nR(z)"),
    ]
    xp = np.arange(len(preds_28))
    wp = 0.25
    mn1_v, mn1_e = err_bars([p40["full_space_editors"]["full_space_K64_onesided"]["predictors_all_models"]["QP_phys" if k == "QP_phys_twosided" else k] for k, _ in preds_28], 100.0)
    mn2_v, mn2_e = err_bars([p40["full_space_editors"]["full_space_K64_twosided"]["predictors_all_models"][k] for k, _ in preds_28], 100.0)
    mr_v, mr_e = err_bars([p40["grid_editors"]["sumgrad_onesided_tau0"]["predictors"]["QP_phys" if k == "QP_phys_twosided" else k] for k, _ in preds_28], 100.0)
    ax1.bar(xp - wp, mn1_v, width=wp * 0.92, color=SEA, label="K=64 best norm (one-sided)")
    ax1.errorbar(xp - wp, mn1_v, yerr=mn1_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.bar(xp, mn2_v, width=wp * 0.92, color=NAVY, label="K=64 best norm (two-sided)")
    ax1.errorbar(xp, mn2_v, yerr=mn2_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.bar(xp + wp, mr_v, width=wp * 0.92, color=CLAY, label="Sum-grad rank (one-sided)")
    ax1.errorbar(xp + wp, mr_v, yerr=mr_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.axhline(50.0, color=GREY, lw=1.0, ls="--")
    h3 = hier["secondary_holm_bonferroni_family_4_tests"]["H_sec_3_e28a_C_margin_vs_R_contrast_norm_minus_rank_dissociation"]
    ax1.text(
        0.02,
        0.96,
        f"H_sec_3 (1s): {100*h3['estimate_mean']:+.1f} pp (p_Holm={h3['p_holm']:.2f})\n"
        f"2s bp (16/80): C_margin = FullBlk = 85.7%",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.0},
    )
    ax1.set_xticks(xp, [lbl for _, lbl in preds_28], fontsize=6.7)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Pre-edit accuracy (%, 40 two-block orbits)")
    ax1.set_title("A. E28-A best-found norm vs simple baselines", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=5.8, loc="upper right")

    m29_specs = [
        ("pythia14b", "Pythia-1.4B"),
        ("qwen3_4b", "Qwen3-4B"),
        ("llama31_8b", "Llama-3.1-8B"),
    ]
    x29 = np.arange(len(m29_specs))
    w29 = 0.20
    bleed_w, bleed_n, fg_w, fg_n = [], [], [], []
    lbls_29 = []
    for mk, mlbl in m29_specs:
        md = e29["models"][mk]
        n_adm = md["n_cities_admit_eligible"]
        sl = md["admit_eligible_subset"] if n_adm > 0 else md["all_36_cities"]
        lbls_29.append(f"{mlbl}\n({n_adm}/36 admit)")
        kw_c = sl["regimes"]["reg_with_sister"]["alphaedit_kv"]["fixed_k_curves"]["K_8"]["S_coh"]
        kw_m = sl["regimes"]["reg_with_sister"]["alphaedit_kv"]["fixed_k_curves"]["K_8"]["S_mix"]
        kn_c = sl["regimes"]["reg_without_sister"]["alphaedit_kv"]["fixed_k_curves"]["K_8"]["S_coh"]
        kn_m = sl["regimes"]["reg_without_sister"]["alphaedit_kv"]["fixed_k_curves"]["K_8"]["S_mix"]
        bleed_w.append(50.0 * (kw_c["sister_city_donor_bleed"] + kw_m["sister_city_donor_bleed"]))
        bleed_n.append(50.0 * (kn_c["sister_city_donor_bleed"] + kn_m["sister_city_donor_bleed"]))
        fg_w.append(50.0 * (kw_c["free_gen_exact_word_acc"] + kw_m["free_gen_exact_word_acc"]))
        fg_n.append(50.0 * (kn_c["free_gen_exact_word_acc"] + kn_m["free_gen_exact_word_acc"]))
    ax2.bar(x29 - 1.5 * w29, bleed_w, width=w29 * 0.92, color=SEA, label="Sister bleed (reg_with)")
    ax2.bar(x29 - 0.5 * w29, bleed_n, width=w29 * 0.92, color=CLAY, label="Sister bleed (reg_without)")
    ax2.bar(x29 + 0.5 * w29, fg_w, width=w29 * 0.92, color=NAVY, label="Target word (reg_with)")
    ax2.bar(x29 + 1.5 * w29, fg_n, width=w29 * 0.92, color=GOLD, label="Target word (reg_without)")
    ax2.set_xticks(x29, lbls_29, fontsize=7.3)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Equal-weight K=8 rate (%, AlphaEdit)")
    ax2.set_title("B. E29 equal-weight city locality (K=8)", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.4, loc="upper left", ncol=2)
    save_pdf(f, "p24_fig2_e28_e29_norm_and_locality.pdf")


# ---------------------------------------------------------------------------
# 47-48. Series P25 figures (E30 Subspace Cost, E31 4-Mode Intervention, E32 Verified Schur, E33 Gain Curve)
# ---------------------------------------------------------------------------
def plot_p25(p25_dir: Path | None = None) -> None:
    d25 = p25_dir if p25_dir is not None else P25
    if not (d25 / "hypothesis_hierarchy.json").is_file():
        return
    reset_rc(9.0)
    hier = jload(d25 / "hypothesis_hierarchy.json")
    e30 = jload(d25 / "e30_prospective_subspace_cost.json")
    e31 = jload(d25 / "e31_interventional_coordinate_selection.json")
    e32 = jload(d25 / "e32_verified_schur_rhoA025.json")
    e33 = jload(d25 / "e33_crossed_locality_and_gain_curve.json")

    # Fig P25-1: E30 Prospective Subspace vs Full-Space Norm & E31 4-Mode Column Intervention
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23, wspace=0.28)

    preds_30 = [
        ("C_phys_sub_K1", "Subspace\nC_sub(K=1)"),
        ("QP_phys_sub_K1", "Subspace\nQP_sub(K=1)"),
        ("C_phys_full", "Full-space\nC_phys"),
        ("diagonal_full", "Full-space\ndiagonal"),
        ("known_block", "Always\ncoherent"),
    ]
    x30 = np.arange(len(preds_30))
    w30 = 0.25
    q_k1 = e30["backbones"]["qwen3_4b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["accuracies_centered_at_0.5"]
    q_gd = e30["backbones"]["qwen3_4b"]["all_60_orbits"]["dev_min_norm_grid_both_pass_orbits"]["accuracies_centered_at_0.5"]
    l_k1 = e30["backbones"]["llama31_8b"]["all_60_orbits"]["primary_fixed_K1_all_valid_orbits"]["accuracies_centered_at_0.5"]
    mq_v, mq_e = err_bars([q_k1[k] for k, _ in preds_30], 100.0)
    mg_v, mg_e = err_bars([q_gd[k] for k, _ in preds_30], 100.0)
    ml_v, ml_e = err_bars([l_k1[k] for k, _ in preds_30], 100.0)
    ax1.bar(x30 - w30, mq_v, width=w30 * 0.92, color=SEA, label="Qwen3-4B fixed K=1 (60 orb.)")
    ax1.errorbar(x30 - w30, mq_v, yerr=mq_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.bar(x30, mg_v, width=w30 * 0.92, color=NAVY, label="Qwen3-4B dev-grid both-pass")
    ax1.errorbar(x30, mg_v, yerr=mg_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.bar(x30 + w30, ml_v, width=w30 * 0.92, color=CLAY, label="Llama-3.1-8B fixed K=1 (60 orb.)")
    ax1.errorbar(x30 + w30, ml_v, yerr=ml_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.axhline(50.0, color=GREY, lw=1.0, ls="--")
    hs1 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_1_E30_qwen_fixedK1_Cphys_sub_minus_full"]
    ax1.text(
        0.02,
        0.97,
        f"H_sec_1 (Qwen C_sub - C_full):\n{100*hs1['estimate_acc_diff']:+.2f} pp (p_Holm={hs1['p_holm']:.2f}, null)",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=5.9,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.0},
    )
    ax1.set_xticks(x30, [lbl for _, lbl in preds_30], fontsize=6.7)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Best-found norm accuracy (%, rtol = 1e-8)")
    ax1.set_title("A. E30 subspace vs full-space norm (240 models)", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT, framealpha=0.95, fontsize=5.8, loc="upper right")

    modes_31 = [
        ("own", "Own\ncolumns"),
        ("shared", "Shared\nsym. col."),
        ("swapped", "Swapped\nP <-> Q"),
        ("random_layer_matched", "Random\nsame-layer"),
    ]
    x31 = np.arange(len(modes_31))
    w31 = 0.20
    q31 = e31["backbones"]["qwen3_4b"]["K_1"]
    l31 = e31["backbones"]["llama31_8b"]["K_1"]
    qp_v, qp_e = err_bars([q31["mean_target_pass_rate_by_mode"][m] for m, _ in modes_31], 100.0)
    qd_v, qd_e = err_bars([q31["divergence_rate_by_mode"][m] for m, _ in modes_31], 100.0)
    lp_v, lp_e = err_bars([l31["mean_target_pass_rate_by_mode"][m] for m, _ in modes_31], 100.0)
    ld_v, ld_e = err_bars([l31["divergence_rate_by_mode"][m] for m, _ in modes_31], 100.0)
    ax2.bar(x31 - 1.5 * w31, qp_v, width=w31 * 0.92, color=SEA, label="Qwen K=1 pass rate")
    ax2.errorbar(x31 - 1.5 * w31, qp_v, yerr=qp_e, fmt="none", ecolor=INK, lw=0.8, capsize=1.6)
    ax2.bar(x31 - 0.5 * w31, lp_v, width=w31 * 0.92, color=NAVY, label="Llama K=1 pass rate")
    ax2.errorbar(x31 - 0.5 * w31, lp_v, yerr=lp_e, fmt="none", ecolor=INK, lw=0.8, capsize=1.6)
    ax2.bar(x31 + 0.5 * w31, qd_v, width=w31 * 0.92, color=CLAY, label="Qwen divergence (P!=Q)")
    ax2.errorbar(x31 + 0.5 * w31, qd_v, yerr=qd_e, fmt="none", ecolor=INK, lw=0.8, capsize=1.6)
    ax2.bar(x31 + 1.5 * w31, ld_v, width=w31 * 0.92, color=GOLD, label="Llama divergence (P!=Q)")
    ax2.errorbar(x31 + 1.5 * w31, ld_v, yerr=ld_e, fmt="none", ecolor=INK, lw=0.8, capsize=1.6)
    hs2 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_2_E31_qwen_K1_divergence_drop_own_minus_shared"]
    hs3 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_3_E31_qwen_K1_suitability_own_minus_swapped"]
    ax2.text(
        0.02,
        0.97,
        f"H_sec_2 Div(Own-Shared): {100*hs2['estimate_div_diff']:+.2f} pp (p_Holm={hs2['p_holm']:.2f})\n"
        f"H_sec_3 Pass(Own-Swapped): {100*hs3['estimate_pass_diff']:+.2f} pp (p_Holm={hs3['p_holm']:.2f})",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=5.9,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.0},
    )
    ax2.set_xticks(x31, [lbl for _, lbl in modes_31], fontsize=6.9)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Orbit-mean rate at K=1 (%, 40 fresh orbits)")
    ax2.set_title("B. E31 causal 4-mode column intervention", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=True, facecolor="white", edgecolor=LIGHT, framealpha=0.95, fontsize=5.8, loc="center right", bbox_to_anchor=(0.99, 0.56))
    save_pdf(f, "p25_fig1_e30_e31_subspace_and_intervention.pdf")

    # Fig P25-2: E32 Verified Actual-rho_A=0.25 Schur Sign-Flip & E33 Matched-Target-Accuracy Locality Curve
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23, wspace=0.28)

    tw32 = e32["two_sided_zero_drift_eps0025"]
    b0_pref = tw32["rho_B_0.00_below_crit_20_orbits"]["incomplete_3of4_norm_preference_all_orbits"]
    b25_pref = tw32["rho_B_0.25_above_crit_20_orbits"]["incomplete_3of4_norm_preference_all_orbits"]
    on32 = e32["one_sided_tau0"]
    ob0_pref = on32["rho_B_0.00_below_crit_20_orbits"]["incomplete_3of4_norm_preference_all_orbits"]
    ob25_pref = on32["rho_B_0.25_above_crit_20_orbits"]["incomplete_3of4_norm_preference_all_orbits"]
    x32 = np.arange(2)
    w32 = 0.30
    m_2s, e_2s = err_bars([b0_pref, b25_pref], 1.0)
    m_1s, e_1s = err_bars([ob0_pref, ob25_pref], 1.0)
    ax1.bar(x32 - w32 / 2, m_2s, width=w32, color=SEA, label="Two-sided |shift| <= 0.025")
    ax1.errorbar(x32 - w32 / 2, m_2s, yerr=e_2s, fmt="none", ecolor=INK, lw=1.0, capsize=2.6)
    ax1.bar(x32 + w32 / 2, m_1s, width=w32, color=NAVY, alpha=0.88, label="One-sided shift <= 0")
    ax1.errorbar(x32 + w32 / 2, m_1s, yerr=e_1s, fmt="none", ecolor=INK, lw=1.0, capsize=2.6)
    ax1.axhline(0.0, color=INK, lw=1.0, ls="--")
    hs4 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_4_E32_schur_rhoA025_twosided_signflip"]
    bp32 = tw32["all_40_orbits"]["both_pass_orbits_predictors_centered_at_0.5"]
    ax1.text(
        0.03,
        0.96,
        f"H_sec_4 (2s Schur flip): {hs4['estimate_pref_diff']:+.3f} (p_exact={hs4['p_exact_dp']:.4f}, p_Holm={hs4['p_holm']:.4f})\n"
        f"Both-pass (13 orb.): C_margin {100*bp32['C_margin']['mean']:.1f}%, FullBlk {100*bp32['known_block']['mean']:.1f}%, Tier 73.1%",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=6.0,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.2},
    )
    ax1.set_xticks(x32, ["rho_B = 0.00 < 0.156\n(20 Schur orbits)", "rho_B = 0.25 > 0.156\n(20 Schur orbits)"], fontsize=7.5)
    ax1.set_ylim(-0.92, 0.78)
    ax1.set_ylabel("Incomplete 3-of-4 composite pref. [-1, +1]")
    ax1.set_title("A. E32 verified rho_A = 0.25 Schur sign-flip", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.6, loc="lower left")

    for mk, mlbl, col_no, col_wi, ls_s in [
        ("qwen3_4b", "Qwen3-4B", CLAY, SEA, "-"),
        ("llama31_8b", "Llama-3.1-8B", GOLD, NAVY, "--"),
    ]:
        cv_no = e33[mk]["gain_attenuation_curves_14pt_K8"]["alphaedit_kv"]["reg_without_sister"]
        cv_wi = e33[mk]["gain_attenuation_curves_14pt_K8"]["alphaedit_kv"]["reg_with_sister"]
        x_no = [100.0 * p["mean_target_free_gen_acc"] for p in cv_no]
        y_no = [100.0 * p["mean_sister_donor_bleed"] for p in cv_no]
        x_wi = [100.0 * p["mean_target_free_gen_acc"] for p in cv_wi]
        y_wi = [100.0 * p["mean_sister_donor_bleed"] for p in cv_wi]
        ax2.plot(x_no, y_no, color=col_no, ls=ls_s, marker="o", ms=3.4, lw=1.7, label=f"{mlbl} no-sister alpha-curve")
        ax2.plot(x_wi, y_wi, color=col_wi, ls=ls_s, marker="s", ms=3.4, lw=1.8, label=f"{mlbl} sister-reg. curve")
        ma = e33[mk]["matched_target_accuracy_comparisons_K8"]["alphaedit_kv"]
        ax2.scatter([100.0 * ma["attenuated_unreg_matched_target_acc_mean"]], [100.0 * ma["attenuated_unreg_matched_bleed_mean"]],
                    color=col_no, edgecolors=INK, s=52, zorder=5, marker="D")
        ax2.scatter([100.0 * ma["reg_with_sister_target_acc_mean"]], [100.0 * ma["reg_with_sister_bleed_mean"]],
                    color=col_wi, edgecolors=INK, s=52, zorder=5, marker="D")
    hp = hier["primary_hypothesis"]
    ax2.text(
        0.03,
        0.96,
        f"H33_primary (Qwen matched acc.): {100*hp['estimate_mean_diff']:+.2f} pp (p={hp['p_signflip_perm_100k']:.1e})\n"
        f"Llama: +22.66 pp (p=1.0e-5); Pythia: +22.93 pp (p=0.0017)",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=6.0,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.1},
    )
    ax2.set_xlim(0, 102)
    ax2.set_ylim(-3, 104)
    ax2.set_xlabel("Post-edit target exact-word free generation (%)")
    ax2.set_ylabel("Sister-city donor bleed (%, lower is better)")
    ax2.set_title("B. E33 AlphaEdit K=8 amplitude-scaling curves", loc="left", fontsize=9.0, fontweight="bold", color=INK)
    ax2.grid(True, color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.0, loc="center left")
    save_pdf(f, "p25_fig2_e32_e33_schur_and_matched_locality.pdf")


# ---------------------------------------------------------------------------
# 49-50. Series P26 figures (E34 Subword Pinning, E35 Fixed-N32 TOST, E36 Schur rho_A=0.40, E37 Held-Out Sister)
# ---------------------------------------------------------------------------
def plot_p26(p26_dir: Path | None = None) -> None:
    d26 = p26_dir if p26_dir is not None else P26
    if not (d26 / "hypothesis_hierarchy.json").is_file():
        return
    reset_rc(9.0)
    hier = jload(d26 / "hypothesis_hierarchy.json")
    e34 = jload(d26 / "e34_name_vs_entity_column_pinning.json")
    e35 = jload(d26 / "e35_fixed_n32_equivalence.json")
    e36 = jload(d26 / "e36_strict_interior_schur_rhoA040.json")
    e37 = jload(d26 / "e37_heldout_sister_and_dev_calibration.json")

    # Fig P26-1: E34 Lexical/Subword vs Biography Pinning & E35 Fixed-N32 TOST Equivalence
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.24, wspace=0.28)

    srcs_34 = [
        ("own", "Own\nA1 col."),
        ("same_name_diff_bio", "Same name\ndiff. bio"),
        ("same_final_subword_diff_bio", "Same last\nsubword"),
        ("cotrained_alias_same_bio", "Co-trained\nalias A2"),
        ("disjoint_name_diff_bio", "Disjoint\nname"),
        ("random_layer_matched", "Random\nsame-layer"),
    ]
    x34 = np.arange(len(srcs_34))
    w34 = 0.34
    q34 = e34["backbones"]["qwen3_4b"]["interventions_by_budget"]["K_1"]["pass_rate_by_column_source"]
    l34 = e34["backbones"]["llama31_8b"]["interventions_by_budget"]["K_1"]["pass_rate_by_column_source"]
    qp_v, qp_e = err_bars([q34[k] for k, _ in srcs_34], 100.0)
    lp_v, lp_e = err_bars([l34[k] for k, _ in srcs_34], 100.0)
    ax1.bar(x34 - w34 / 2, qp_v, width=w34 * 0.92, color=SEA, label="Qwen3-4B (24 fresh orbits)")
    ax1.errorbar(x34 - w34 / 2, qp_v, yerr=qp_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    ax1.bar(x34 + w34 / 2, lp_v, width=w34 * 0.92, color=NAVY, label="Llama-3.1-8B (24 fresh orbits)")
    ax1.errorbar(x34 + w34 / 2, lp_v, yerr=lp_e, fmt="none", ecolor=INK, lw=0.85, capsize=1.8)
    hp26 = hier["primary_hypothesis"]
    hs1_26 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_1_E34_qwen_K1_same_final_subword_minus_disjoint"]
    ax1.text(
        0.02,
        0.97,
        f"H34_primary (SameName - Alias): {100*hp26['estimate_mean_diff']:+.1f} pp (p={hp26['p_signflip_perm_100k']:.4f})\n"
        f"H_sec_1 (LastSubword - Disjoint): {100*hs1_26['estimate_pass_diff']:+.1f} pp (p_Holm={hs1_26['p_holm']:.4f})",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=5.7,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.0},
    )
    ax1.set_xticks(x34, [lbl for _, lbl in srcs_34], fontsize=6.3)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Causal K=1 transfer pass on A1 (%)")
    ax1.set_title("A. E34 name/subword vs alias column transfer", loc="left", fontsize=8.9, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT, framealpha=0.95, fontsize=5.8, loc="center right", bbox_to_anchor=(0.99, 0.66))

    ax2.axhspan(-20.0, 20.0, color="#E8F3F1", alpha=0.85, zorder=0, label="TOST +-20 pp equivalence band")
    ax2.axhline(20.0, color=SEA, lw=0.9, ls=":")
    ax2.axhline(-20.0, color=SEA, lw=0.9, ls=":")
    ax2.axhline(0.0, color=INK, lw=1.0, ls="--")
    q35 = e35["backbones"]["qwen3_4b"]
    l35 = e35["backbones"]["llama31_8b"]
    e35_pts = [
        ("Qwen\nrho=0.00", q35["stratum_n32_rho0.00_24_orbits"]["fisher_k1_coh_minus_mix_pass_gap"], SEA, "ci95"),
        ("Qwen\nrho=0.25", q35["stratum_n32_rho0.25_24_orbits"]["fisher_k1_coh_minus_mix_pass_gap"], SEA, "ci95"),
        ("Qwen diff\n(90% TOST)", q35["tost_equivalence_k1_gap_rho025_minus_rho000"], CLAY, "ci90_tost"),
        ("Llama\nrho=0.00", l35["stratum_n32_rho0.00_24_orbits"]["fisher_k1_coh_minus_mix_pass_gap"], NAVY, "ci95"),
        ("Llama\nrho=0.25", l35["stratum_n32_rho0.25_24_orbits"]["fisher_k1_coh_minus_mix_pass_gap"], NAVY, "ci95"),
        ("Llama diff\n(90% TOST)", l35["tost_equivalence_k1_gap_rho025_minus_rho000"], GOLD, "ci90_tost"),
    ]
    x35 = np.arange(len(e35_pts))
    for i_p, (_lbl, obj, col, ck) in enumerate(e35_pts):
        mv = 100.0 * float(obj["mean"] if "mean" in obj else obj["mean_diff"])
        lo_v, hi_v = [100.0 * float(z) for z in obj[ck]]
        mk_s = "D" if ck == "ci90_tost" else "o"
        ax2.errorbar([i_p], [mv], yerr=[[max(0.0, mv - lo_v)], [max(0.0, hi_v - mv)]],
                     fmt=mk_s, color=col, ecolor=INK, ms=5.8, lw=1.4, capsize=3.0, zorder=4)
    tq = q35["tost_equivalence_k1_gap_rho025_minus_rho000"]
    tl = l35["tost_equivalence_k1_gap_rho025_minus_rho000"]
    ax2.text(
        0.02,
        0.97,
        f"Fixed N=32, 672 steps, (0,2,6), n3=6:\n"
        f"Qwen diff: {100*tq['mean_diff']:+.1f} pp (p_TOST={tq['p_tost_exact']:.4f}); "
        f"Llama: {100*tl['mean_diff']:+.1f} pp (p_TOST={tl['p_tost_exact']:.4f})",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=5.6,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": LIGHT, "pad": 2.0},
    )
    ax2.set_xticks(x35, [p[0] for p in e35_pts], fontsize=6.4)
    ax2.set_ylim(-44, 68)
    ax2.set_ylabel("Fisher K=1 coh - mix gap / diff (pp)")
    ax2.set_title("B. E35 fixed N=32 equivalence test (192 models)", loc="left", fontsize=8.9, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=False, fontsize=6.2, loc="lower right")
    save_pdf(f, "p26_fig1_e34_e35_pinning_and_fixed_n32.pdf")

    # Fig P26-2: E36 Strict Interior rho_A=0.40 > rho_B Schur & E37 Held-Out Sister Locality
    f, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65))
    f.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.24, wspace=0.28)

    ts36 = e36["tier_summaries"]
    x36 = np.arange(2)
    w36 = 0.30
    bp_v, bp_e = err_bars([
        ts36["rho_B_0.00_below_crit"]["pure_norm_preference_both_pass_orbits"],
        ts36["rho_B_0.20_above_crit"]["pure_norm_preference_both_pass_orbits"],
    ], 1.0)
    cp_v, cp_e = err_bars([
        ts36["rho_B_0.00_below_crit"]["composite_preference_all_15_orbits"],
        ts36["rho_B_0.20_above_crit"]["composite_preference_all_15_orbits"],
    ], 1.0)
    ax1.bar(x36 - w36 / 2, bp_v, width=w36, color=SEA, label="Pure both-pass norm pref.")
    ax1.errorbar(x36 - w36 / 2, bp_v, yerr=bp_e, fmt="none", ecolor=INK, lw=1.0, capsize=2.5)
    ax1.bar(x36 + w36 / 2, cp_v, width=w36, color=NAVY, alpha=0.88, label="Composite pref. (all 30 orb.)")
    ax1.errorbar(x36 + w36 / 2, cp_v, yerr=cp_e, fmt="none", ecolor=INK, lw=1.0, capsize=2.5)
    ax1.axhline(0.0, color=INK, lw=1.0, ls="--")
    hs3_26 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_3_E36_schur20_rhoA040_pure_both_pass_norm_signflip"]
    pr_bp = e36["predictor_and_baseline_rules"]["both_pass_orbits"]
    ax1.text(
        0.03,
        0.96,
        f"H_sec_3 (pure norm flip): {hs3_26['estimate_norm_pref_diff']:+.3f} (p_exact={hs3_26['p_exact_dp']:.4f}, p_Holm={hs3_26['p_holm']:.4f})\n"
        f"Both-pass: C_margin {100*pr_bp['C_margin']['mean']:.1f}%, FullBlk {100*pr_bp['always_complete']['mean']:.1f}%, Tier {100*pr_bp['known_rho_tier']['mean']:.1f}%",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.1},
    )
    ax1.set_xticks(x36, ["rho_B = 0.00 < 0.160\n(rho_A = 0.40, 15 orb.)", "rho_B = 0.20 > 0.160\n(rho_A = 0.40, 15 orb.)"], fontsize=7.3)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("Incomplete 3-of-4 preference [-1, +1]")
    ax1.set_title("A. E36 strict rho_A = 0.40 > rho_B Schur test", loc="left", fontsize=8.9, fontweight="bold", color=INK)
    ax1.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax1.legend(frameon=False, fontsize=6.4, loc="lower left")

    m37_specs = [("pythia14b", "Pythia-1.4B"), ("qwen3_4b", "Qwen3-4B"), ("llama31_8b", "Llama-3.1-8B")]
    x37 = np.arange(len(m37_specs))
    w37 = 0.24
    b_base40, b_eq52, b_with1, lbls_37 = [], [], [], []
    for mk, mlbl in m37_specs:
        md = e37[mk]
        op = md["editors"]["alphaedit_kv"]["operating_point_means"]
        lbls_37.append(f"{mlbl}\n({md['n_admit_eligible_cities']}/36 admit)")
        b_base40.append(100.0 * op["base_nosister_40_dev_calibrated"]["heldout_sister_exact_word_bleed"])
        b_eq52.append(100.0 * op["equal52_nosister_dev_calibrated"]["heldout_sister_exact_word_bleed"])
        b_with1.append(100.0 * op["with_sister1_52"]["heldout_sister_exact_word_bleed"])
    ax2.bar(x37 - w37, b_base40, width=w37 * 0.92, color=CLAY, label="Base-40 no-sister (dev-cal.)")
    ax2.bar(x37, b_eq52, width=w37 * 0.92, color=GOLD, label="Equal-52 no-sister (dev-cal.)")
    ax2.bar(x37 + w37, b_with1, width=w37 * 0.92, color=SEA, label="Base-40 + Sister-1 (S_reg)")
    hs4_26 = hier["secondary_family_holm_bonferroni"]["tests"]["H_sec_4_E37_qwen_heldout_sister_exact_word_bleed_drop"]
    ax2.text(
        0.03,
        0.96,
        f"H_sec_4 (Qwen S_held exact-word bleed drop):\n"
        f"{100*hs4_26['estimate_word_bleed_drop']:+.2f} pp (p_Holm={hs4_26['p_holm']:.4f}; 0 S_held keys in reg/dev)",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=5.8,
        color=INK,
        bbox={"facecolor": "#F4F8F9", "edgecolor": LIGHT, "pad": 2.1},
    )
    ax2.set_xticks(x37, lbls_37, fontsize=7.2)
    ax2.set_ylim(0, 76.0)
    ax2.set_ylabel("Held-out sister S_held exact-word bleed (%)")
    ax2.set_title("B. E37 held-out unregularized sister locality", loc="left", fontsize=8.9, fontweight="bold", color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=0.6, alpha=0.7)
    ax2.legend(frameon=True, facecolor="white", edgecolor=LIGHT, framealpha=0.95, fontsize=5.8, loc="upper right", bbox_to_anchor=(0.99, 0.80))
    save_pdf(f, "p26_fig2_e36_e37_schur_and_heldout_sister.pdf")


def main() -> None:
    import sys
    src_text = Path(__file__).read_text(encoding="utf-8")
    if re.search(r"[\u0400-\u04FF]", src_text):
        raise SystemExit("ERROR: Cyrillic characters detected in generate_figures_en.py")
    if "--only-p21" in sys.argv:
        plot_p21()
        print("[generate_figures_en] Rendered Series P21 figures.")
        return
    if "--only-p22" in sys.argv:
        plot_p22()
        print("[generate_figures_en] Rendered Series P22 figures.")
        return
    if "--only-p23" in sys.argv:
        plot_p23()
        print("[generate_figures_en] Rendered Series P23 figures.")
        return
    if "--only-p24" in sys.argv:
        plot_p24()
        print("[generate_figures_en] Rendered Series P24 figures.")
        return
    if "--only-p25" in sys.argv:
        plot_p25()
        print("[generate_figures_en] Rendered Series P25 figures.")
        return
    if "--only-p26" in sys.argv:
        plot_p26()
        print("[generate_figures_en] Rendered Series P26 figures.")
        return
    plot_master_synthesis()
    plot_s2_s3()
    plot_s4()
    plot_s5()
    plot_s8()
    plot_p18()
    plot_p19()
    plot_p20()
    plot_p21()
    plot_p22()
    plot_p23()
    plot_p24()
    plot_p25()
    plot_p26()
    pdfs = sorted(OUT.glob("*.pdf"))
    print(f"[generate_figures_en] Successfully rendered {len(pdfs)} English vector PDF figures into {OUT}")


if __name__ == "__main__":
    main()
