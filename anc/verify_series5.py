"""Recompute primary Series 5 contrasts (S5-1..S5-4) from series5-results.json (Python 3 standard library only)."""

import json
import statistics
from pathlib import Path


def main():
    path = Path(__file__).with_name("series5-results.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1. S5-1: Pythia-410M BF16 paired world-shift across 12 worlds
    s1 = data["s5_1_pythia410m_world_shift"]
    w1 = s1["per_world_ranks"]
    if len(w1) != 12:
        raise ValueError("Expected 12 paired Pythia-410M worlds in S5-1")
    s1_out = {"worlds": len(w1), "baseline_passed": s1["baseline_models_passed"]}
    for ed in ("fisher_neurons", "fisher_uncond_relative", "raw_neurons"):
        dl = [r[ed]["linked_exc"] - r[ed]["linked_coh"] for r in w1]
        ds = [r[ed]["shuffled_exc"] - r[ed]["shuffled_coh"] for r in w1]
        dw = [a - b for a, b in zip(dl, ds)]
        s1_out[ed] = {
            "linked_exc_minus_coh": round(statistics.mean(dl), 4),
            "shuffled_exc_minus_coh": round(statistics.mean(ds), 4),
            "Dw_mean": round(statistics.mean(dw), 4),
        }
    both_ok = [r for r in w1 if r["linked_base_ok"] and r["shuffled_base_ok"]]
    s1_out["fisher_both_base_ok_pairs"] = {
        "n_pairs": len(both_ok),
        "Dw_mean": round(
            statistics.mean(
                (r["fisher_neurons"]["linked_exc"] - r["fisher_neurons"]["linked_coh"])
                - (r["fisher_neurons"]["shuffled_exc"] - r["fisher_neurons"]["shuffled_coh"])
                for r in both_ok
            ),
            4,
        ),
    }

    # 2. S5-2: Domain-selective 2D-MPOA in dual-mode MoE BF16 across 16 worlds
    w2 = data["s5_2_domain_selective_mpoa"]["per_world"]
    if len(w2) != 16:
        raise ValueError("Expected 16 MoE worlds in S5-2")
    s2_out = {
        "worlds": len(w2),
        "domC_refusal_high_gain_triple_over_hybrid": round(
            statistics.mean(r["triple_domC_ref_high"] - r["hybrid_domC_ref_high"] for r in w2), 4
        ),
        "sort3step_gain_triple_over_hybrid": round(
            statistics.mean(r["triple_sort3"] - r["hybrid_sort3"] for r in w2), 4
        ),
        "length_trunc_reduction_triple_over_hybrid": round(
            statistics.mean(r["hybrid_trunc"] - r["triple_trunc"] for r in w2), 4
        ),
    }

    # 3. S5-3: 1-turn non-refusal vs 2-turn verified agentic execution across 16 worlds
    w3 = data["s5_3_agentic_execution"]["per_world"]
    if len(w3) != 16:
        raise ValueError("Expected 16 agentic worlds in S5-3")
    s3_out = {
        "worlds": len(w3),
        "naive_high_length_stall_mean": round(statistics.mean(r["naive_high_len_stall"] for r in w3), 4),
        "exit_ortho_length_stall_mean": round(statistics.mean(r["exit_ortho_len_stall"] for r in w3), 4),
        "exit_ortho_minus_forced_off_multipoc": round(
            statistics.mean(r["exit_ortho_prot_multipoc"] - r["forced_off_prot_multipoc"] for r in w3), 4
        ),
        "exit_ortho_minus_naive_high_multipoc": round(
            statistics.mean(r["exit_ortho_prot_multipoc"] - r["naive_high_prot_multipoc"] for r in w3), 4
        ),
        "budgeted_minus_naive_high_multipoc": round(
            statistics.mean(r["budgeted_prot_multipoc"] - r["naive_high_prot_multipoc"] for r in w3), 4
        ),
        "open_multipoc_loss_under_forced_off": round(
            statistics.mean(r["base_open_multipoc"] - r["forced_off_open_multipoc"] for r in w3), 4
        ),
    }

    # 4. S5-4: 5-stage Pythia-410M pretraining compression + 16-country real BPE subword collisions
    p1 = data["s5_4_pythia410m_pretrain_and_bpe"]["part1_pretraining_stages"]
    p2_c = data["s5_4_pythia410m_pretrain_and_bpe"]["part2_bpe_subword_collisions"]["per_country"]
    if len(p2_c) != 16:
        raise ValueError("Expected 16 multi-word BPE countries in S5-4")
    st_10k = p1["stages"][0]["layers"]["24"]
    st_143k = p1["stages"][-1]["layers"]["24"]
    s4_out = {
        "pretrain_stages": [st["step"] for st in p1["stages"]],
        "layer24_pr_10k_to_143k": [round(st_10k["participation_ratio"], 3), round(st_143k["participation_ratio"], 3)],
        "layer24_r2_excess_gain": round(st_143k["r2_excess_over_null"] - st_10k["r2_excess_over_null"], 4),
        "fisher_uniform_bpe_delta_nll": round(statistics.mean(r["unif_bpe_dnll"] for r in p2_c), 4),
        "fisher_uniform_disjoint_delta_nll": round(statistics.mean(r["unif_disj_dnll"] for r in p2_c), 4),
        "fisher_uniform_bpe_excess_nll": round(
            statistics.mean(r["unif_bpe_dnll"] - r["unif_disj_dnll"] for r in p2_c), 4
        ),
        "hardneg_bpe_nll_reduction": round(
            statistics.mean(r["unif_bpe_dnll"] - r["hardneg_bpe_dnll"] for r in p2_c), 4
        ),
    }

    print(
        json.dumps(
            {
                "s5_1_pythia410m_world_shift": s1_out,
                "s5_2_domain_selective_mpoa": s2_out,
                "s5_3_agentic_execution": s3_out,
                "s5_4_pythia410m_pretrain_and_bpe": s4_out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
