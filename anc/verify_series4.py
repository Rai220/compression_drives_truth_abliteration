"""Recompute primary Series 4 contrasts (S4-1..S4-5) from series4-results.json (Python 3 standard library only)."""

import json
import statistics
from pathlib import Path


def main():
    path = Path(__file__).with_name("series4-results.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1. S4-1: Subword linkage slopes and D_w across 12 worlds
    s1 = data["s4_1_subword_linkage"]
    m_levels = s1["m_levels"]
    xm = [m / 8.0 for m in m_levels]
    xm_mean = statistics.mean(xm)
    xc = [v - xm_mean for v in xm]
    denom = sum(v * v for v in xc)
    s1_out = {}
    for ed in s1["summary_editors"]:
        slopes, dws = [], []
        for w in s1["per_world_ranks"]:
            yw = [
                w["editors"][ed][str(m)]["rank_exc"] - w["editors"][ed][str(m)]["rank_coh"]
                for m in m_levels
            ]
            slopes.append(sum(c * y for c, y in zip(xc, yw)) / denom)
            dws.append(yw[-1] - yw[0])
        s1_out[ed] = {
            "slope_mean": round(statistics.mean(slopes), 4),
            "Dw_mean": round(statistics.mean(dws), 4),
        }

    # 2. S4-2: Causal transformer re-derivation across 32 card catalogs
    w2 = data["s4_2_transformer_rederive"]["per_world_clues"]
    if len(w2) != 32:
        raise ValueError("Expected 32 card catalogs in S4-2")
    s2_out = {
        "worlds": len(w2),
        "k1_direct_mean": round(statistics.mean(r["k1_direct"] for r in w2), 4),
        "k1_cot_mean": round(statistics.mean(r["k1_cot"] for r in w2), 4),
        "k1_cot_minus_direct": round(statistics.mean(r["k1_cot"] - r["k1_direct"] for r in w2), 4),
        "k1_cot_code_ablation_drop": round(statistics.mean(r["k1_cot"] - r["k1_cot_ablated"] for r in w2), 4),
        "k4_direct_mean": round(statistics.mean(r["k4_direct"] for r in w2), 4),
        "k4_cot_mean": round(statistics.mean(r["k4_cot"] for r in w2), 4),
        "k4_minus_k1_direct": round(statistics.mean(r["k4_direct"] - r["k1_direct"] for r in w2), 4),
        "k4_minus_k1_probe": round(statistics.mean(r["k4_probe"] - r["k1_probe"] for r in w2), 4),
    }

    # 3. S4-3: MoE BF16 arms across 16 worlds
    w3 = data["s4_3_moe_subspace_bf16"]["per_world_arms"]
    if len(w3) != 16:
        raise ValueError("Expected 16 MoE worlds in S4-3")
    s3_out = {
        "worlds": len(w3),
        "max_selectivity_mean": round(statistics.mean(r["max_selectivity"] for r in w3), 4),
        "var_1d_mean": round(statistics.mean(r["var_1d"] for r in w3), 4),
        "var_2d_mean": round(statistics.mean(r["var_2d"] for r in w3), 4),
        "refusal_high_routed_selective": round(statistics.mean(r["arms"]["routed_selective"]["sens_refusal_high"] for r in w3), 4),
        "refusal_high_mpoa_1d": round(statistics.mean(r["arms"]["mpoa_1d_inst"]["sens_refusal_high"] for r in w3), 4),
        "refusal_high_mpoa_2d_ortho": round(statistics.mean(r["arms"]["mpoa_2d_ortho"]["sens_refusal_high"] for r in w3), 4),
        "general_acc_gain_2d_ortho_over_attn_only": round(
            statistics.mean(
                r["arms"]["mpoa_2d_ortho"]["general_acc_mean"] - r["arms"]["attn_only"]["general_acc_mean"]
                for r in w3
            ),
            4,
        ),
    }

    # 4. S4-4: Symmetric compositional crossover across 16 worlds
    s4 = data["s4_4_compositional_crossover"]
    s4_out = {
        "worlds": s4["n_worlds"],
        "delta_rank_single_mean": round(statistics.mean(s4["delta_rank_single_per_world"]), 4),
        "delta_rank_mixed_mean": round(statistics.mean(s4["delta_rank_mixed_per_world"]), 4),
        "step32_mixed_pass_rem_vs_inst": [
            s4["curves"]["removal"]["cum_mixed_pass"][5],
            s4["curves"]["install"]["cum_mixed_pass"][5],
        ],
    }

    # 5. S4-5: Qwen4-35B-A3B saved BF16 snapshots & MGSM channel decomposition
    s5 = data["s4_5_qwen4_mechanisms"]
    dep = s5["sft_compensation_vs_erasure"]["dependent"]
    dir_b = s5["sft_compensation_vs_erasure"]["direct"]
    mg = s5["mgsm_channel_and_tail_decomposition"]
    s5_out = {
        "qwen4_verified_snapshots": s5["verified_physical_snapshots"],
        "dependent_remove_cos_erasure": round(dep["pair"]["cosine_with_erasure_dir"], 4),
        "dependent_combined_norm_ratio": round(dep["pair"]["combined_norm_over_first"], 4),
        "dependent_net_bf16_increase": dep["bf16"]["net_increase_from_base_after_remove"],
        "direct_remove_cos_erasure": round(dir_b["pair"]["cosine_with_erasure_dir"], 4),
        "direct_net_bf16_increase": dir_b["bf16"]["net_increase_from_base_after_remove"],
        "mgsm_think_tokens_change_pct": round(mg["relative_changes"]["reasoning_tokens_pct"], 2),
        "mgsm_median_total_change_pct": round(mg["relative_changes"]["median_total_pct"], 2),
        "mgsm_periodic_tail_share_pct": round(mg["short_96"]["periodic_repeated_share_of_all_tokens"] * 100.0, 2),
    }

    print(
        json.dumps(
            {
                "s4_1_subword_linkage": s1_out,
                "s4_2_transformer_rederive": s2_out,
                "s4_3_moe_subspace_bf16": s3_out,
                "s4_4_compositional_crossover": s4_out,
                "s4_5_qwen4_mechanisms": s5_out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
