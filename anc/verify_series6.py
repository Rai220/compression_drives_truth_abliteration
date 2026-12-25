"""Recompute primary Series 6 contrasts (S6-1 and S6-2) on 48 authenticated checkpoints of arXiv:2603.11749v4 from series6-results.json (Python 3 standard library only)."""

import json
from pathlib import Path
import statistics


def main():
    path = Path(__file__).with_name("series6-results.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1. S6-1: 48 trained checkpoints (32 Table 1 + 8 PCG64 + 8 KL L4) + 4 untrained 86M controls = 52 models
    pm = data["s6_1_heldout_and_compression"]["per_model"]
    if len(pm) != 52:
        raise ValueError(f"Expected 52 models in S6-1, got {len(pm)}")

    seeds = (42, 43, 44, 45)
    cohort_defs = {
        "tl_historical_tiny": (lambda s: f"tl_hist_tiny_random_{s}", lambda s: f"tl_hist_tiny_coherent_{s}"),
        "tl_historical_small": (lambda s: f"tl_hist_small_random_{s}", lambda s: f"tl_hist_small_coherent_{s}"),
        "tl_historical_medium": (lambda s: f"tl_hist_medium_random_{s}", lambda s: f"tl_hist_medium_coherent_{s}"),
        "tl_historical_large": (lambda s: f"tl_hist_large_random_{s}", lambda s: f"tl_hist_large_coherent_{s}"),
        "tl_pcg64_large": (lambda s: f"tl_pcg64_large_random_{s}", lambda s: f"tl_pcg64_large_coherent_{s}"),
        "kl_l4_highest_large": (lambda s: f"kl_l4_large_random_{s}", lambda s: f"kl_l4_large_coherent_{s}"),
    }

    s1_out = {}
    for cname, (fj1, fj2) in cohort_defs.items():
        j1 = [pm[fj1(s)] for s in seeds]
        j2 = [pm[fj2(s)] for s in seeds]
        s1_out[cname] = {
            "heldout_j1_rand_family": round(statistics.mean(m["rand_family_share_all"] for m in j1), 4),
            "heldout_j2_coh_share": round(statistics.mean(m["coh_share_all"] for m in j2), 4),
            "heldout_same_coh_j1_minus_j2": round(
                statistics.mean(a["coh_share_nondeg"] - b["coh_share_nondeg"] for a, b in zip(j1, j2)), 4
            ),
            "ms_small_coh2_given_coh1_j2_minus_j1": round(
                statistics.mean(b["ms_small_coh2_given_coh1"] - a["ms_small_coh2_given_coh1"] for a, b in zip(j1, j2)),
                4,
            ),
            "alg_sign_swing_j1": round(statistics.mean(m["alg_sign_swing"] for m in j1), 4),
            "alg_sign_swing_j2": round(statistics.mean(m["alg_sign_swing"] for m in j2), 4),
            "eq_sign_swing_j1": round(statistics.mean(m["eq_sign_swing"] for m in j1), 4),
            "eq_sign_swing_j2": round(statistics.mean(m["eq_sign_swing"] for m in j2), 4),
            "pr_j2_minus_j1": round(statistics.mean(b["pr_centered"] - a["pr_centered"] for a, b in zip(j1, j2)), 4),
            "ent_j2_minus_j1": round(statistics.mean(b["ent_centered"] - a["ent_centered"] for a, b in zip(j1, j2)), 4),
            "within_cos_j2_minus_j1": round(
                statistics.mean(b["within_rule_cos"] - a["within_rule_cos"] for a, b in zip(j1, j2)), 4
            ),
        }

    all_86m_j1 = [pm[cohort_defs[c][0](s)] for c in ("tl_historical_large", "tl_pcg64_large", "kl_l4_highest_large") for s in seeds]
    all_86m_j2 = [pm[cohort_defs[c][1](s)] for c in ("tl_historical_large", "tl_pcg64_large", "kl_l4_highest_large") for s in seeds]
    s1_out["pooled_12pairs_86m"] = {
        "n_pairs": len(all_86m_j1),
        "heldout_same_coh_j1_minus_j2": round(
            statistics.mean(a["coh_share_nondeg"] - b["coh_share_nondeg"] for a, b in zip(all_86m_j1, all_86m_j2)), 4
        ),
        "alg_sign_swing_j1_minus_j2": round(
            statistics.mean(a["alg_sign_swing"] - b["alg_sign_swing"] for a, b in zip(all_86m_j1, all_86m_j2)), 4
        ),
        "eq_sign_swing_j1_minus_j2": round(
            statistics.mean(a["eq_sign_swing"] - b["eq_sign_swing"] for a, b in zip(all_86m_j1, all_86m_j2)), 4
        ),
        "pr_j2_minus_j1": round(
            statistics.mean(b["pr_centered"] - a["pr_centered"] for a, b in zip(all_86m_j1, all_86m_j2)), 4
        ),
        "ent_j2_minus_j1": round(
            statistics.mean(b["ent_centered"] - a["ent_centered"] for a, b in zip(all_86m_j1, all_86m_j2)), 4
        ),
    }

    # 2. S6-2: Localized Fisher MLP editing across 12 pairs of 86M models
    p2a = data["s6_2_fisher_rule_vs_exception"]["per_pair_part2a"]
    p2b = data["s6_2_fisher_rule_vs_exception"]["per_pair_part2b"]
    if len(p2a) != 12 or len(p2b) != 12:
        raise ValueError("Expected 12 pairs of 86M models in S6-2")

    doms = ("derivative_poly", "arithmetic", "algebra", "equation")
    s2a_out = {}
    for d in doms:
        s2a_out[d] = {
            "fisher_success_by_k32": sum(1 for pt in p2a.values() if pt[d]["fisher_rank"] < 6),
            "fisher_gain_k4": round(statistics.mean(pt[d]["fisher_gain_k4"] for pt in p2a.values()), 4),
            "fisher_drop_k4": round(statistics.mean(pt[d]["fisher_drop_k4"] for pt in p2a.values()), 4),
            "raw_drop_k4": round(statistics.mean(pt[d]["raw_drop_k4"] for pt in p2a.values()), 4),
        }

    s2b_out = {}
    for fam in ("derivative_poly", "arithmetic_mult", "algebra_control"):
        dj2 = [pt[fam]["fisher"]["j2_exc"] - pt[fam]["fisher"]["j2_coh"] for pt in p2b.values()]
        dj1 = [pt[fam]["fisher"]["j1_exc"] - pt[fam]["fisher"]["j1_coh"] for pt in p2b.values()]
        dd = [a - b for a, b in zip(dj2, dj1)]
        s2b_out[fam] = {
            "j2_exc_minus_coh": round(statistics.mean(dj2), 4),
            "j1_exc_minus_coh": round(statistics.mean(dj1), 4),
            "D_mean": round(statistics.mean(dd), 4),
        }

    print(
        json.dumps(
            {
                "s6_1_heldout_and_compression": s1_out,
                "s6_2_part2a_truth_recovery": s2a_out,
                "s6_2_part2b_paired_interaction_D": s2b_out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
