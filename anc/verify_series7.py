"""Recompute primary Series 7 contrasts (S7-1 relearning d50 and S7-2 pre-RoPE QK-score) from series7-results.json (Python 3 standard library only)."""

import json
import statistics
from pathlib import Path


def main():
    path = Path(__file__).with_name("series7-results.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1. S7-1: Relearning cost after isolated exception vs coherent shift across 12 paired Pythia-410M worlds
    w1 = data["s7_1_relearning_cost"]["per_world"]
    if len(w1) != 12:
        raise ValueError(f"Expected 12 paired Pythia-410M worlds in S7-1, got {len(w1)}")

    s1_out = {"n_worlds": len(w1)}
    for sel in ("strict_selection", "r0_only_selection"):
        lp = [w for w in w1 if w[sel]["linked"]["passed_dev"]]
        sp = [w for w in w1 if w[sel]["shuffled"]["passed_dev"]]
        jp = [w for w in w1 if w[sel]["linked"]["passed_dev"] and w[sel]["shuffled"]["passed_dev"]]
        s1_out[sel] = {
            "linked_passed": f"{len(lp)}/12",
            "shuffled_passed": f"{len(sp)}/12",
            "joint_passed": f"{len(jp)}/12",
            "linked_delta_d50_coh_minus_exc_old": round(
                statistics.mean(w[sel]["linked"]["coh_d50_old"] - w[sel]["linked"]["exc_d50_old"] for w in lp), 4
            ) if lp else None,
            "shuffled_delta_d50_coh_minus_exc_old": round(
                statistics.mean(w[sel]["shuffled"]["coh_d50_old"] - w[sel]["shuffled"]["exc_d50_old"] for w in sp), 4
            ) if sp else None,
            "joint_interaction_dd50_old": round(
                statistics.mean(
                    (w[sel]["linked"]["coh_d50_old"] - w[sel]["linked"]["exc_d50_old"])
                    - (w[sel]["shuffled"]["coh_d50_old"] - w[sel]["shuffled"]["exc_d50_old"])
                    for w in jp
                ),
                4,
            ) if jp else None,
            "linked_savings_nov_minus_old_exc": round(
                statistics.mean(w[sel]["linked"]["exc_d50_nov"] - w[sel]["linked"]["exc_d50_old"] for w in lp), 4
            ) if lp else None,
            "linked_savings_nov_minus_old_coh": round(
                statistics.mean(w[sel]["linked"]["coh_d50_nov"] - w[sel]["linked"]["coh_d50_old"] for w in lp), 4
            ) if lp else None,
        }

    # 2. S7-2: Pre-RoPE QK-score (Tulchinskii et al.) head calibration & post-edit relearning prediction
    s2 = data["s7_2_qk_score_prediction"]
    cal = s2["head_calibration"]
    w2a = s2["per_world_part2a"]
    f2b = s2["per_fact_part2b"]
    if len(w2a) != 12 or len(f2b) != 32:
        raise ValueError(f"Expected 12 worlds in 2A and 32 facts in 2B, got {len(w2a)} and {len(f2b)}")

    max_upstream_shift = max(
        abs(w["depth_regimes"]["top6_L18_23"][st][m]["post_glob_delta_qk"] - w["depth_regimes"]["top6_L18_23"][st]["pre_glob_delta_qk"])
        for w in w2a
        for st in ("linked", "shuffled")
        for m in ("exception", "coherent")
    )
    if max_upstream_shift > 1e-6:
        raise ValueError(f"Upstream head invariance violated in top6_L18_23: {max_upstream_shift}")

    g_ret = [f["regimes"]["global_L2_23"]["d50_old"] for f in f2b if f["regimes"]["global_L2_23"]["passed_dev"] and f["regimes"]["global_L2_23"]["post_qk_prefers_old"]]
    g_flp = [f["regimes"]["global_L2_23"]["d50_old"] for f in f2b if f["regimes"]["global_L2_23"]["passed_dev"] and not f["regimes"]["global_L2_23"]["post_qk_prefers_old"]]

    both_ok = [f for f in f2b if f["regimes"]["early_L2_7"]["passed_dev"] and f["regimes"]["late_L18_23"]["passed_dev"]]
    disc_ok = [
        f for f in both_ok
        if f["regimes"]["late_L18_23"]["post_qk_prefers_old"] and not f["regimes"]["early_L2_7"]["post_qk_prefers_old"]
    ]

    s2_out = {
        "fixed_global_head": cal["fixed_global_head"]["label"],
        "calib_both_orders_acc_qk_vs_letter_logits": [
            round(cal["fixed_global_head"]["both_orders_acc"], 4),
            round(cal["mcqa_letter_logits_both_orders_acc"], 4),
        ],
        f"top6_upstream_{cal['fixed_global_head']['label']}_max_shift": round(max_upstream_shift, 8),
        "part2b_pre_edit_old_pref": {
            "qk_score": round(statistics.mean(f["pre_qk_old_frac"] for f in f2b), 4),
            "mcqa_letter_logits": round(statistics.mean(f["pre_mcqa_let_old_frac"] for f in f2b), 4),
            "free_gen": round(statistics.mean(f["pre_free_old_acc"] for f in f2b), 4),
        },
        "part2b_global_pool": {
            "n_retained_vs_flipped": [len(g_ret), len(g_flp)],
            "mean_d50_retained": round(statistics.mean(g_ret), 4) if g_ret else None,
            "mean_d50_flipped": round(statistics.mean(g_flp), 4) if g_flp else None,
        },
        "part2b_within_fact_depth": {
            "both_passed": f"{len(both_ok)}/32",
            "strictly_discordant_qk_pairs": f"{len(disc_ok)}/{len(both_ok)}",
            "mean_d50_early_old": round(statistics.mean(f["regimes"]["early_L2_7"]["d50_old"] for f in both_ok), 4) if both_ok else None,
            "mean_d50_late_old": round(statistics.mean(f["regimes"]["late_L18_23"]["d50_old"] for f in both_ok), 4) if both_ok else None,
            "delta_d50_early_minus_late_old": round(
                statistics.mean(f["regimes"]["early_L2_7"]["d50_old"] - f["regimes"]["late_L18_23"]["d50_old"] for f in both_ok), 4
            ) if both_ok else None,
            "delta_d50_on_discordant_qk_pairs": round(
                statistics.mean(f["regimes"]["early_L2_7"]["d50_old"] - f["regimes"]["late_L18_23"]["d50_old"] for f in disc_ok), 4
            ) if disc_ok else None,
        },
    }

    print(json.dumps({"s7_1_relearning_cost": s1_out, "s7_2_qk_score": s2_out}, indent=2))


if __name__ == "__main__":
    main()
