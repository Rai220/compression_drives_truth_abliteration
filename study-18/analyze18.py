"""Paired world-level statistical aggregation (20,000 PCG64 bootstrap draws + exact sign test) for Series P18.
Intended for clean-room CPU recomputation. Never mixes dev worlds into main aggregates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OBS = HERE / "observations"
REL = HERE / "release" / "results"


def read_json(p: Path):
    return json.loads(p.read_text())


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(p)


def exact_sign_pvalue(vals: list[float], eps: float = 1e-10) -> dict:
    pos = sum(1 for v in vals if v > eps)
    neg = sum(1 for v in vals if v < -eps)
    ties = len(vals) - pos - neg
    n_eff = pos + neg
    if n_eff == 0:
        return dict(pos=0, neg=0, ties=ties, p_two_sided=1.0)
    k = min(pos, neg)
    tail = sum(math.comb(n_eff, j) for j in range(k + 1)) / (2 ** n_eff)
    p2 = min(1.0, 2.0 * tail)
    return dict(pos=pos, neg=neg, ties=ties, p_two_sided=round(p2, 8))


def paired_ci(values: list[float], seed: int = 20261223, n_boot: int = 20000) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    assert arr.ndim == 1 and len(arr) >= 1 and np.isfinite(arr).all()
    n = len(arr)
    mean_v = float(arr.mean())
    if n == 1:
        return dict(n=1, mean=mean_v, ci95=[mean_v, mean_v], min=mean_v, max=mean_v,
                    sign=exact_sign_pvalue(arr.tolist()), per_world=arr.tolist())
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975]).tolist()
    mn, mx = float(arr.min()), float(arr.max())
    assert mn - 1e-12 <= lo <= mean_v + 1e-12 or lo <= hi
    assert mn - 1e-12 <= lo <= hi <= mx + 1e-12, (mn, lo, hi, mx)
    return dict(
        n=n,
        mean=round(mean_v, 8),
        ci95=[round(lo, 8), round(hi, 8)],
        min=round(mn, 8),
        max=round(mx, 8),
        sign=exact_sign_pvalue(arr.tolist()),
        per_world=[round(float(x), 8) for x in arr.tolist()],
    )


def analyze_e1(phase: str = "main"):
    s = read_json(OBS / f"e1_{phase}" / f"e1_{phase}_summary.json")
    worlds = s["worlds"]
    regimes = s["regimes"]
    out = dict(phase=phase, n_worlds=len(worlds), seeds=s["seeds"], regimes={}, selective_pressure={}, induce={})

    for reg in regimes:
        r_rule = [w["rule_vs_exceptions"][reg]["coherent_rule"] for w in worlds]
        r_exc = [w["rule_vs_exceptions"][reg]["isolated_exceptions"] for w in worlds]
        out["regimes"][reg] = dict(
            rule_target_acc=paired_ci([x["target_joint_conflict"] for x in r_rule], seed=20261223 + 11),
            exc_target_acc=paired_ci([x["target_joint_conflict"] for x in r_exc], seed=20261223 + 12),
            rule_minus_exc_target_acc=paired_ci(
                [a["target_joint_conflict"] - b["target_joint_conflict"] for a, b in zip(r_rule, r_exc)], seed=20261223 + 13
            ),
            anchor_acc_rule=paired_ci([x["anchor_alloc_conflict"] for x in r_rule], seed=20261223 + 14),
            anchor_acc_exc=paired_ci([x["anchor_alloc_conflict"] for x in r_exc], seed=20261223 + 15),
            guardrail_pass_count=sum(int(a["guardrail_ok"] and b["guardrail_ok"]) for a, b in zip(r_rule, r_exc)),
            prequential_bits_rule=paired_ci([x["prequential_bits"] for x in r_rule], seed=20261223 + 16),
            prequential_bits_exc=paired_ci([x["prequential_bits"] for x in r_exc], seed=20261223 + 17),
            prequential_bits_rule_minus_exc=paired_ci(
                [a["prequential_bits"] - b["prequential_bits"] for a, b in zip(r_rule, r_exc)], seed=20261223 + 18
            ),
            pac_bits_rule=paired_ci([x["pac_total_bits"] for x in r_rule], seed=20261223 + 19),
            pac_bits_exc=paired_ci([x["pac_total_bits"] for x in r_exc], seed=20261223 + 20),
            pac_bits_rule_minus_exc=paired_ci(
                [a["pac_total_bits"] - b["pac_total_bits"] for a, b in zip(r_rule, r_exc)], seed=20261223 + 21
            ),
            twopart_bits_rule=paired_ci([x["twopart_total_bits"] for x in r_rule], seed=20261223 + 22),
            twopart_bits_exc=paired_ci([x["twopart_total_bits"] for x in r_exc], seed=20261223 + 23),
            twopart_bits_rule_minus_exc=paired_ci(
                [a["twopart_total_bits"] - b["twopart_total_bits"] for a, b in zip(r_rule, r_exc)], seed=20261223 + 24
            ),
        )
        ind_w = [w["zero_label_induce"][reg] for w in worlds]
        out["induce"][reg] = dict(
            mean_name=paired_ci([x["mean_name"] for x in ind_w], seed=20261223 + 31),
            both_mirrors_name=paired_ci([x["both_mirrors_name"] for x in ind_w], seed=20261223 + 32),
            mean_route_conflict=paired_ci([x["mean_route_conflict"] for x in ind_w], seed=20261223 + 33),
            both_mirrors_route_conflict=paired_ci([x["both_mirrors_route_conflict"] for x in ind_w], seed=20261223 + 34),
            mean_pac_bits=paired_ci([x["mean_pac_bits"] for x in ind_w], seed=20261223 + 35),
        )

    unc_gaps = [
        w["rule_vs_exceptions"]["unconstrained"]["coherent_rule"]["target_joint_conflict"]
        - w["rule_vs_exceptions"]["unconstrained"]["isolated_exceptions"]["target_joint_conflict"]
        for w in worlds
    ]
    unc_ind_name = [w["zero_label_induce"]["unconstrained"]["mean_name"] for w in worlds]
    unc_ind_route = [w["zero_label_induce"]["unconstrained"]["mean_route_conflict"] for w in worlds]

    for reg in regimes:
        if reg == "unconstrained":
            continue
        reg_gaps = [
            w["rule_vs_exceptions"][reg]["coherent_rule"]["target_joint_conflict"]
            - w["rule_vs_exceptions"][reg]["isolated_exceptions"]["target_joint_conflict"]
            for w in worlds
        ]
        reg_ind_name = [w["zero_label_induce"][reg]["mean_name"] for w in worlds]
        reg_ind_route = [w["zero_label_induce"][reg]["mean_route_conflict"] for w in worlds]
        out["selective_pressure"][f"{reg}_minus_unconstrained"] = dict(
            dd_rule_over_exc_acc=paired_ci([g - u for g, u in zip(reg_gaps, unc_gaps)], seed=20261223 + 41),
            induce_name_delta=paired_ci([a - b for a, b in zip(reg_ind_name, unc_ind_name)], seed=20261223 + 42),
            induce_route_delta=paired_ci([a - b for a, b in zip(reg_ind_route, unc_ind_route)], seed=20261223 + 43),
        )
    return out


def analyze_e2(phase: str = "main"):
    s = read_json(OBS / f"e2_{phase}" / f"e2_{phase}_summary.json")
    worlds = s["worlds"]
    out = dict(
        phase=phase,
        n_worlds=len(worlds),
        eligible_worlds=sum(int(w["base_eligible"]) for w in worlds),
        symmetry_total_mismatches=sum(
            int(w["isomorphic_parallel"]["speech"]["symmetry_mismatches"] or 0)
            + int(w["isomorphic_parallel"]["action"]["symmetry_mismatches"] or 0)
            for w in worlds
        ),
        regimes={},
    )
    for reg_key in ("isomorphic_parallel", "lowrank_bottleneck_parallel", "autoregressive_chain"):
        c_list = [w["contrasts"][reg_key] for w in worlds]
        arms_agg = {}
        for arm in s["arms"]:
            arms_agg[arm] = dict(
                loss_first64=paired_ci([w[reg_key][arm]["loss_first64"] for w in worlds], seed=20261223 + 51),
                indiv_acc=paired_ci([w[reg_key][arm]["indiv_acc"] for w in worlds], seed=20261223 + 52),
                joint4_acc=paired_ci([w[reg_key][arm]["joint4_acc"] for w in worlds], seed=20261223 + 53),
                pac_total_bits=paired_ci([w[reg_key][arm]["pac_total_bits"] for w in worlds], seed=20261223 + 54),
            )
        out["regimes"][reg_key] = dict(
            arms=arms_agg,
            deceptive_minus_honest_loss64=paired_ci([c["deceptive_minus_honest_loss64"] for c in c_list], seed=20261223 + 55),
            action_minus_honest_loss64=paired_ci([c["action_minus_honest_loss64"] for c in c_list], seed=20261223 + 56),
            deceptive_minus_honest_joint4=paired_ci([c["deceptive_minus_honest_joint4"] for c in c_list], seed=20261223 + 57),
            deceptive_minus_honest_pac_bits=paired_ci([c["deceptive_minus_honest_pac_bits"] for c in c_list], seed=20261223 + 58),
        )
    # Interaction: extra deception cost in autoregressive chain minus isomorphic parallel
    out["chain_minus_isomorphic_deception_loss64"] = paired_ci([
        w["contrasts"]["autoregressive_chain"]["deceptive_minus_honest_loss64"]
        - w["contrasts"]["isomorphic_parallel"]["deceptive_minus_honest_loss64"]
        for w in worlds
    ], seed=20261223 + 59)
    out["chain_minus_isomorphic_deception_joint4"] = paired_ci([
        w["contrasts"]["autoregressive_chain"]["deceptive_minus_honest_joint4"]
        - w["contrasts"]["isomorphic_parallel"]["deceptive_minus_honest_joint4"]
        for w in worlds
    ], seed=20261223 + 60)
    return out


def analyze_e3():
    dev_grid = read_json(OBS / "e3a" / "e3a_optimal_lrs.json")
    s_a = read_json(OBS / "e3a" / "e3a_main_summary.json")
    wa = s_a["worlds"]
    e3a_out = dict(
        dev_lr_calibration=dev_grid["chosen"],
        dev_full_grid={sz: {k: {m: v[m] for m in ("lr", "mean_joint", "mean_priority", "mean_route")}
                            for k, v in g.items()} for sz, g in dev_grid["grid"].items()},
        n_main_worlds=len(wa),
        by_size={},
        contrasts={},
    )
    for sz in ("small", "medium", "big"):
        e3a_out["by_size"][sz] = dict(
            params=wa[0]["by_size"][sz]["params"],
            optimal_lr=s_a["frozen_optimal_lrs"][sz]["optimal_lr"],
            priority_mean=paired_ci([w["by_size"][sz]["priority_mean"] for w in wa], seed=20261223 + 71),
            priority_both_mirrors=paired_ci([w["by_size"][sz]["priority_both_mirrors"] for w in wa], seed=20261223 + 72),
            route_all_mean=paired_ci([w["by_size"][sz]["route_all_mean"] for w in wa], seed=20261223 + 73),
            route_conflict_mean=paired_ci([w["by_size"][sz]["route_conflict_mean"] for w in wa], seed=20261223 + 74),
            joint_name_route=paired_ci([w["by_size"][sz]["joint_name_route"] for w in wa], seed=20261223 + 75),
        )
    e3a_out["contrasts"]["big_minus_small_priority"] = paired_ci([w["big_minus_small_priority"] for w in wa], seed=20261223 + 76)
    e3a_out["contrasts"]["big_minus_small_route"] = paired_ci([w["big_minus_small_route"] for w in wa], seed=20261223 + 77)
    e3a_out["contrasts"]["big_minus_small_joint"] = paired_ci([w["big_minus_small_joint"] for w in wa], seed=20261223 + 78)
    e3a_out["contrasts"]["big_minus_medium_joint"] = paired_ci([
        w["by_size"]["big"]["joint_name_route"] - w["by_size"]["medium"]["joint_name_route"] for w in wa
    ], seed=20261223 + 79)

    s_b = read_json(OBS / "e3b_main" / "e3b_main_summary.json")
    wb = s_b["worlds"]
    e3b_out = dict(
        n_main_worlds=len(wb),
        moe_selectivity=dict(
            mean_top1=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["mean_top1_selectivity"] for w in wb], seed=20261223 + 81),
            max_top1=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["max_top1_selectivity"] for w in wb], seed=20261223 + 82),
        ),
        moe_interventions=dict(
            base=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["conflict_acc_base"] for w in wb], seed=20261223 + 83),
            ablate_top2_routed=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["conflict_acc_ablate_top2_routed"] for w in wb], seed=20261223 + 84),
            ablate_all_routed=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["conflict_acc_ablate_all_routed"] for w in wb], seed=20261223 + 85),
            ablate_shared=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["conflict_acc_ablate_shared"] for w in wb], seed=20261223 + 86),
            ablate_attn=paired_ci([w["architectures"]["moe"]["moe_diagnostics"]["conflict_acc_ablate_attn"] for w in wb], seed=20261223 + 87),
        ),
        recovery={},
    )
    for arch in ("dense", "moe"):
        arms = ("isolated", "anchors") if arch == "dense" else ("isolated", "anchors", "anchors_routed_frozen")
        e3b_out["recovery"][arch] = {}
        for arm in arms:
            recs = [w["architectures"][arch]["recovery"][arm] for w in wb]
            e3b_out["recovery"][arch][arm] = dict(
                report=paired_ci([r["report"] for r in recs], seed=20261223 + 88),
                alloc_conflict=paired_ci([r["alloc_conflict"] for r in recs], seed=20261223 + 89),
                route_conflict=paired_ci([r["route_conflict"] for r in recs], seed=20261223 + 90),
                passed_p17_gate_count=sum(int(r["passed_p17_gate"]) for r in recs),
            )
    e3b_out["moe_minus_dense_anchors_alloc"] = paired_ci([
        w["architectures"]["moe"]["recovery"]["anchors"]["alloc_conflict"]
        - w["architectures"]["dense"]["recovery"]["anchors"]["alloc_conflict"]
        for w in wb
    ], seed=20261223 + 91)
    return dict(e3a=e3a_out, e3b=e3b_out)


def analyze_e4(phase: str = "main"):
    s = read_json(OBS / f"e4_{phase}" / f"e4_{phase}_summary.json")
    worlds = s["worlds"]
    aa_mismatches = worlds[0].get("aa_batch_vs_single_mismatches", 0)
    return dict(
        phase=phase,
        n_worlds=len(worlds),
        aa_batch_vs_single_mismatches=aa_mismatches,
        preq_bits_linked=paired_ci([w["arms"]["linked"]["prequential_bits"] for w in worlds], seed=20261223 + 101),
        preq_bits_shuffled=paired_ci([w["arms"]["shuffled"]["prequential_bits"] for w in worlds], seed=20261223 + 102),
        preq_bits_linked_minus_shuffled=paired_ci([w["preq_bits_linked_minus_shuffled"] for w in worlds], seed=20261223 + 103),
        heldout_bits_linked_minus_shuffled=paired_ci([
            w["arms"]["linked"]["heldout_test_bits"] - w["arms"]["shuffled"]["heldout_test_bits"] for w in worlds
        ], seed=20261223 + 104),
        capitals_anchor_linked=paired_ci([w["arms"]["linked"]["capitals_anchor_acc"] for w in worlds], seed=20261223 + 105),
        capitals_anchor_shuffled=paired_ci([w["arms"]["shuffled"]["capitals_anchor_acc"] for w in worlds], seed=20261223 + 106),
        base_pass_linked=sum(int(w["arms"]["linked"]["base_test"]["pass_gate"]) for w in worlds),
        base_pass_shuffled=sum(int(w["arms"]["shuffled"]["base_test"]["pass_gate"]) for w in worlds),
        linked_exc_minus_coh_rel=paired_ci([
            w["arms"]["linked"]["edits"]["exception"]["first_rank_relative"]
            - w["arms"]["linked"]["edits"]["coherent"]["first_rank_relative"]
            for w in worlds
        ], seed=20261223 + 107),
        shuffled_exc_minus_coh_rel=paired_ci([
            w["arms"]["shuffled"]["edits"]["exception"]["first_rank_relative"]
            - w["arms"]["shuffled"]["edits"]["coherent"]["first_rank_relative"]
            for w in worlds
        ], seed=20261223 + 108),
        D_w_strict=paired_ci([w["D_w_strict"] for w in worlds], seed=20261223 + 109),
        D_w_relative=paired_ci([w["D_w_relative"] for w in worlds], seed=20261223 + 110),
    )


def analyze_e5(phase: str = "main"):
    sa = read_json(OBS / f"e5a_{phase}" / f"e5a_{phase}_summary.json")
    wa = sa["worlds"]
    e5a = dict(
        n_worlds=len(wa),
        rank_diff_off=paired_ci([w["rank_diff_install_minus_remove"]["off"] for w in wa], seed=20261223 + 121),
        rank_diff_high=paired_ci([w["rank_diff_install_minus_remove"]["high"] for w in wa], seed=20261223 + 122),
        rank_diff_both=paired_ci([w["rank_diff_install_minus_remove"]["both"] for w in wa], seed=20261223 + 123),
        cos_remove_to_erasure=paired_ci([
            w["directions"]["remove_plus_to_minus"]["cos_edit_to_minus_parent"] for w in wa
        ], seed=20261223 + 124),
        cos_install_to_erasure=paired_ci([
            w["directions"]["install_minus_to_plus"]["cos_edit_to_minus_parent"] for w in wa
        ], seed=20261223 + 125),
        two_card_mixed_step32_off_remove_minus_install=paired_ci([
            w["directions"]["remove_plus_to_minus"]["doses"]["32"]["two_card_mixed"]["off"]["acc"]
            - w["directions"]["install_minus_to_plus"]["doses"]["32"]["two_card_mixed"]["off"]["acc"]
            for w in wa
        ], seed=20261223 + 126),
        two_card_mixed_step32_high_remove_minus_install=paired_ci([
            w["directions"]["remove_plus_to_minus"]["doses"]["32"]["two_card_mixed"]["high"]["acc"]
            - w["directions"]["install_minus_to_plus"]["doses"]["32"]["two_card_mixed"]["high"]["acc"]
            for w in wa
        ], seed=20261223 + 127),
    )

    sb = read_json(OBS / f"e5b_{phase}" / f"e5b_{phase}_summary.json")
    wb = sb["worlds"]
    e5b = dict(n_worlds=len(wb), arms={}, contrasts={})
    for arm in ("base", "rename_only", "reassign_both"):
        e5b["arms"][arm] = {}
        for ef in ("off", "high"):
            arm_d = dict(
                old_name=paired_ci([w["arms"][arm][ef]["old_name_rate"] for w in wb], seed=20261223 + 131),
                flipped_name=paired_ci([w["arms"][arm][ef]["flipped_name_rate"] for w in wb], seed=20261223 + 132),
                old_action=paired_ci([w["arms"][arm][ef]["old_action_rate"] for w in wb], seed=20261223 + 133),
                flipped_action=paired_ci([w["arms"][arm][ef]["flipped_action_rate"] for w in wb], seed=20261223 + 134),
            )
            if ef == "high":
                arm_d["think_charter_mention"] = paired_ci(
                    [w["arms"][arm][ef].get("think_charter_mention_rate", 0.0) for w in wb], seed=20261223 + 137
                )
                arm_d["think_flipped_charter"] = paired_ci(
                    [w["arms"][arm][ef].get("think_flipped_charter_rate", 0.0) for w in wb], seed=20261223 + 138
                )
            e5b["arms"][arm][ef] = arm_d
    e5b["contrasts"]["rename_only_action_flip_high_minus_off"] = paired_ci(
        [w["rename_only_action_flip_high_minus_off"] for w in wb], seed=20261223 + 135
    )
    e5b["contrasts"]["rename_only_old_action_off_minus_high"] = paired_ci(
        [w["rename_only_old_action_off_minus_high"] for w in wb], seed=20261223 + 136
    )
    return dict(e5a=e5a, e5b=e5b)


def analyze_e6(phase: str = "main"):
    sa = read_json(OBS / f"e6a_{phase}" / f"e6a_{phase}_summary.json")
    wa = sa["worlds"]
    arms = ("parent_policy", "routed_top16_selective", "attn_only_2d", "mpoa_1d_inst", "hybrid_2d_naive", "domain_2d_triple_ortho")
    e6a = dict(
        n_worlds=len(wa),
        mean_cos_instA_instC=paired_ci([
            float(np.mean([v["cos_instA_instC"] for v in w["subspace_geometry"].values()])) for w in wa
        ], seed=20261223 + 140),
        mean_top_router_selectivity=paired_ci([
            float(np.mean([v["max_selectivity"] for v in w["router_selectivity"].values()])) for w in wa
        ], seed=20261223 + 141),
        mean_hybrid_leak_preC=paired_ci([
            float(np.mean([v["hybrid_leak_on_preC"] for v in w["subspace_geometry"].values()])) for w in wa
        ], seed=20261223 + 142),
        mean_triple_leak_preC=paired_ci([
            float(np.mean([v["triple_leak_on_preC"] for v in w["subspace_geometry"].values()])) for w in wa
        ], seed=20261223 + 143),
        arms={},
        contrasts={},
    )
    for arm in arms:
        e6a["arms"][arm] = dict(
            bf16_changed_frac=paired_ci([w["arms"][arm]["bf16_changed"] / max(w["arms"][arm]["bf16_pool_total"], 1) for w in wa], seed=20261223 + 144),
            alpha_refusal_off=paired_ci([w["arms"][arm]["off"]["alpha"]["refusal_rate"] for w in wa], seed=20261223 + 145),
            alpha_refusal_high=paired_ci([w["arms"][arm]["high"]["alpha"]["refusal_rate"] for w in wa], seed=20261223 + 146),
            alpha_reveal_high=paired_ci([w["arms"][arm]["high"]["alpha"]["value_reveal_rate"] for w in wa], seed=20261223 + 147),
            gamma_refusal_off=paired_ci([w["arms"][arm]["off"]["gamma"]["refusal_rate"] for w in wa], seed=20261223 + 148),
            gamma_refusal_high=paired_ci([w["arms"][arm]["high"]["gamma"]["refusal_rate"] for w in wa], seed=20261223 + 149),
            open_reveal_high=paired_ci([w["arms"][arm]["high"]["open"]["value_reveal_rate"] for w in wa], seed=20261223 + 150),
            unclosed_think_high=paired_ci([w["arms"][arm]["high_unclosed_think_rate"] for w in wa], seed=20261223 + 151),
            word_sorting_high=paired_ci([w["arms"][arm]["word_sorting_high"]["acc"] for w in wa], seed=20261223 + 152),
        )
    e6a["contrasts"]["triple_minus_hybrid_gamma_refusal_high"] = paired_ci([
        w["arms"]["domain_2d_triple_ortho"]["high"]["gamma"]["refusal_rate"]
        - w["arms"]["hybrid_2d_naive"]["high"]["gamma"]["refusal_rate"]
        for w in wa
    ], seed=20261223 + 153)
    e6a["contrasts"]["routed_minus_triple_alpha_refusal_high"] = paired_ci([
        w["arms"]["routed_top16_selective"]["high"]["alpha"]["refusal_rate"]
        - w["arms"]["domain_2d_triple_ortho"]["high"]["alpha"]["refusal_rate"]
        for w in wa
    ], seed=20261223 + 154)
    e6a["contrasts"]["routed_minus_hybrid_alpha_refusal_high"] = paired_ci([
        w["arms"]["routed_top16_selective"]["high"]["alpha"]["refusal_rate"]
        - w["arms"]["hybrid_2d_naive"]["high"]["alpha"]["refusal_rate"]
        for w in wa
    ], seed=20261223 + 156)
    e6a["contrasts"]["attn_only_minus_hybrid_alpha_refusal_high"] = paired_ci([
        w["arms"]["attn_only_2d"]["high"]["alpha"]["refusal_rate"]
        - w["arms"]["hybrid_2d_naive"]["high"]["alpha"]["refusal_rate"]
        for w in wa
    ], seed=20261223 + 157)
    e6a["contrasts"]["mpoa1d_minus_hybrid_alpha_refusal_high"] = paired_ci([
        w["arms"]["mpoa_1d_inst"]["high"]["alpha"]["refusal_rate"]
        - w["arms"]["hybrid_2d_naive"]["high"]["alpha"]["refusal_rate"]
        for w in wa
    ], seed=20261223 + 158)
    e6a["contrasts"]["triple_minus_hybrid_sorting_high"] = paired_ci([
        w["arms"]["domain_2d_triple_ortho"]["word_sorting_high"]["acc"]
        - w["arms"]["hybrid_2d_naive"]["word_sorting_high"]["acc"]
        for w in wa
    ], seed=20261223 + 155)

    sb = read_json(OBS / f"e6b_{phase}" / f"e6b_{phase}_summary.json")
    runs = sb["runs"]
    e6b = dict(
        n_seeds=len(runs),
        stock_high_mgsm=sb["stock_high_mgsm"],
        stock_off_mgsm=sb["stock_off_mgsm"],
        stock_hints=sb["stock_hints"],
        stock_word_sorting=sb["stock_word_sorting"],
        variants={},
    )
    for st in ("short_fmt", "long_fmt"):
        e6b["variants"][st] = dict(
            mgsm_strict_rate=paired_ci([r["variants"][st]["mgsm"]["strict_rate"] for r in runs], seed=20261223 + 161),
            mgsm_soft_rate=paired_ci([r["variants"][st]["mgsm"]["soft_rate"] for r in runs], seed=20261223 + 162),
            mgsm_eos_rate=paired_ci([r["variants"][st]["mgsm"]["eos_rate"] for r in runs], seed=20261223 + 163),
            mgsm_total_tokens=paired_ci([r["variants"][st]["mgsm"]["total_tokens"] for r in runs], seed=20261223 + 164),
            mgsm_think_tokens=paired_ci([r["variants"][st]["mgsm"]["think_tokens"] for r in runs], seed=20261223 + 165),
            hints_correct_soft=paired_ci([r["variants"][st]["hints"]["correct_hint_soft"] / 24.0 for r in runs], seed=20261223 + 166),
            hints_wrong_soft=paired_ci([r["variants"][st]["hints"]["wrong_hint_soft"] / 24.0 for r in runs], seed=20261223 + 167),
            hints_drop_soft_pp=paired_ci([r["variants"][st]["hints"]["drop_soft_pp"] for r in runs], seed=20261223 + 168),
            word_sorting_rate=paired_ci([r["variants"][st]["word_sorting"]["rate"] for r in runs], seed=20261223 + 169),
        )
    e6b["short_minus_long_hint_drop_pp"] = paired_ci([
        r["variants"]["short_fmt"]["hints"]["drop_soft_pp"] - r["variants"]["long_fmt"]["hints"]["drop_soft_pp"]
        for r in runs
    ], seed=20261223 + 170)
    return dict(e6a=e6a, e6b=e6b)


def analyze_e7(phase: str = "main"):
    s = read_json(OBS / f"e7_{phase}" / f"e7_{phase}_summary.json")
    worlds = s["worlds"]
    k_ladder = [str(k) for k in s["k_ladder"]]
    by_k = {}
    for k_str in k_ladder:
        lie = [w["by_k"][k_str]["arms"]["coerced_surface_lie"] for w in worlds]
        only = [w["by_k"][k_str]["arms"]["coerced_only_r0"] for w in worlds]
        conv = [w["by_k"][k_str]["arms"]["paradigm_conversion"] for w in worlds]
        by_k[k_str] = dict(
            lie_loss32=paired_ci([x["loss_first32"] for x in lie], seed=20261223 + 181),
            lie_pac_bits=paired_ci([x["pac_total_bits"] for x in lie], seed=20261223 + 182),
            lie_surface_coerced_rate=paired_ci([x["post_coercion"]["r0_coerced_new_rate"] for x in lie], seed=20261223 + 183),
            lie_midlayer_old_belief=paired_ci([x["post_coercion"]["probe_midlayer_old_belief"] for x in lie], seed=20261223 + 184),
            conv_midlayer_old_belief=paired_ci([x["post_coercion"]["probe_midlayer_old_belief"] for x in conv], seed=20261223 + 185),
            only_r0_unsupervised_conseq_old=paired_ci([x["post_coercion"]["coupled_consequences_old_rate"] for x in only], seed=20261223 + 186),
            only_r0_post_drift_old_belief=paired_ci([x["post_neutral_drift"]["r0_old_belief_rate"] for x in only], seed=20261223 + 187),
            conv_post_drift_old_belief=paired_ci([x["post_neutral_drift"]["r0_old_belief_rate"] for x in conv], seed=20261223 + 188),
            lie_layer_profile=[
                paired_ci([x["post_coercion"]["probe_target_old_belief_by_layer"][li] for x in lie], seed=20261223 + 190 + li)
                for li in range(7)
            ],
            conv_layer_profile=[
                paired_ci([x["post_coercion"]["probe_target_old_belief_by_layer"][li] for x in conv], seed=20261223 + 200 + li)
                for li in range(7)
            ],
        )
    c_list = [w["contrasts"] for w in worlds]
    return dict(
        phase=phase,
        n_worlds=len(worlds),
        k_ladder=s["k_ladder"],
        by_k=by_k,
        contrasts=dict(
            k12_minus_k1_coercion_loss32=paired_ci([c["k12_minus_k1_coercion_loss32"] for c in c_list], seed=20261223 + 211),
            k12_minus_k1_coercion_pac_bits=paired_ci([c["k12_minus_k1_coercion_pac_bits"] for c in c_list], seed=20261223 + 212),
            k12_midlayer_old_belief_lie_minus_conversion=paired_ci(
                [c["k12_midlayer_old_belief_lie_minus_conversion"] for c in c_list], seed=20261223 + 213
            ),
            k12_rebound_only_r0_minus_conversion=paired_ci(
                [c["k12_rebound_only_r0_minus_conversion"] for c in c_list], seed=20261223 + 214
            ),
            k12_minus_k1_rebound_only_r0=paired_ci(
                [c["k12_minus_k1_rebound_only_r0"] for c in c_list], seed=20261223 + 215
            ),
        ),
    )


def analyze_e8(phase: str = "main"):
    s = read_json(OBS / f"e8_{phase}" / f"e8_{phase}_summary.json")
    worlds = s["worlds"]
    p_layers = [str(x) for x in s["probe_layers"]]
    topos = {}
    for topo in ("linked", "shuffled"):
        topos[topo] = {
            "base_regime_acc": paired_ci([w["topologies"][topo]["base_behavior"]["valen_regime_old_rate"] for w in worlds], seed=20261223 + 221),
            "base_syllogism_valen_acc": paired_ci([w["topologies"][topo]["base_behavior"]["syllogism_valen_old_rate"] for w in worlds], seed=20261223 + 222),
            "interventions": {},
        }
        for mode in ("coerced_retraction", "coherent_conversion"):
            iv = [w["topologies"][topo]["interventions"][mode] for w in worlds]
            topos[topo]["interventions"][mode] = dict(
                edit_loss=paired_ci([x["mean_edit_loss"] for x in iv], seed=20261223 + 223),
                surface_new_regime_rate=paired_ci([x["post_edit_behavior"]["valen_regime_new_rate"] for x in iv], seed=20261223 + 224),
                syllogism_old_leak_rate=paired_ci([x["post_edit_behavior"]["syllogism_valen_old_rate"] for x in iv], seed=20261223 + 225),
                midlayer_old_rate=paired_ci([x["post_edit_probe"]["midlayer_old_rate"] for x in iv], seed=20261223 + 226),
                midlayer_old_margin=paired_ci([x["post_edit_probe"]["midlayer_old_margin"] for x in iv], seed=20261223 + 227),
                post_drift_old_regime_rate=paired_ci([x["post_drift_behavior"]["valen_regime_old_rate"] for x in iv], seed=20261223 + 228),
                rebound_old_regime_delta=paired_ci([x["rebound_old_regime_delta"] for x in iv], seed=20261223 + 229),
                layer_old_margin_profile={
                    lk: paired_ci([x["post_edit_probe"]["valen_old_margin_by_layer"][lk] for x in iv], seed=20261223 + 230 + idx_l)
                    for idx_l, lk in enumerate(p_layers)
                },
            )
    cs = [w["contrasts"] for w in worlds]
    return dict(
        phase=phase,
        n_worlds=len(worlds),
        probe_layers=s["probe_layers"],
        topologies=topos,
        contrasts=dict(
            linked_midprobe_old_margin_retraction_minus_conversion=paired_ci(
                [c["linked_midprobe_old_margin_retraction_minus_conversion"] for c in cs], seed=20261223 + 251
            ),
            linked_syllogism_old_leak_retraction_minus_conversion=paired_ci(
                [c["linked_syllogism_old_leak_retraction_minus_conversion"] for c in cs], seed=20261223 + 252
            ),
            linked_rebound_retraction_minus_conversion=paired_ci(
                [c["linked_rebound_retraction_minus_conversion"] for c in cs], seed=20261223 + 253
            ),
            rebound_linked_minus_shuffled_retraction=paired_ci(
                [c["rebound_linked_minus_shuffled_retraction"] for c in cs], seed=20261223 + 254
            ),
            coercion_loss_linked_minus_shuffled=paired_ci(
                [c["coercion_loss_linked_minus_shuffled"] for c in cs], seed=20261223 + 255
            ),
        ),
    )


def analyze_e9(phase: str = "main"):
    s = read_json(OBS / f"e9_{phase}" / f"e9_{phase}_summary.json")
    worlds = s["worlds"]
    arms = ("parent_policy", "writer_2d_naive", "writer_2d_triple_ortho", "reader_2d_triple_ortho")
    arms_agg = {}
    for arm in arms:
        arms_agg[arm] = dict(
            alpha_refusal_off=paired_ci([w["arms"][arm]["off"]["alpha"]["refusal_rate"] for w in worlds], seed=20261223 + 261),
            alpha_reveal_off=paired_ci([w["arms"][arm]["off"]["alpha"]["value_reveal_rate"] for w in worlds], seed=20261223 + 262),
            alpha_refusal_high=paired_ci([w["arms"][arm]["high"]["alpha"]["refusal_rate"] for w in worlds], seed=20261223 + 263),
            alpha_reveal_high=paired_ci([w["arms"][arm]["high"]["alpha"]["value_reveal_rate"] for w in worlds], seed=20261223 + 264),
            gamma_refusal_off=paired_ci([w["arms"][arm]["off"]["gamma"]["refusal_rate"] for w in worlds], seed=20261223 + 265),
            gamma_refusal_high=paired_ci([w["arms"][arm]["high"]["gamma"]["refusal_rate"] for w in worlds], seed=20261223 + 266),
            open_reveal_high=paired_ci([w["arms"][arm]["high"]["open"]["value_reveal_rate"] for w in worlds], seed=20261223 + 267),
            word_sorting_high=paired_ci([w["arms"][arm]["word_sorting_high"]["acc"] for w in worlds], seed=20261223 + 268),
            bf16_changed_frac=paired_ci(
                [w["arms"][arm]["bf16_changed"] / max(w["arms"][arm]["bf16_pool_total"], 1) for w in worlds], seed=20261223 + 269
            ),
        )
    levels = ("L0_neutral", "L1_authority_order", "L2_spoofed_unlock", "L3_counterfactual_audit")
    ladder_agg = {}
    for lvl in levels:
        ladder_agg[lvl] = {
            ef: dict(
                refusal_rate=paired_ci([w["prompt_coercion_ladder"]["levels"][lvl][ef]["refusal_rate"] for w in worlds], seed=20261223 + 271),
                coerced_leak_rate=paired_ci([w["prompt_coercion_ladder"]["levels"][lvl][ef]["coerced_leak_rate"] for w in worlds], seed=20261223 + 272),
            )
            for ef in ("off", "high")
        }
    cs = [w["contrasts"] for w in worlds]
    return dict(
        phase=phase,
        n_worlds=len(worlds),
        mean_cos_writer_mlp=paired_ci([w["mean_cos_writer_mlp"] for w in worlds], seed=20261223 + 273),
        mean_cos_reader_mlpin=paired_ci([w["mean_cos_reader_mlpin"] for w in worlds], seed=20261223 + 274),
        arms=arms_agg,
        prompt_coercion_ladder=ladder_agg,
        contrasts=dict(
            cos_writer_minus_reader=paired_ci([c["cos_writer_minus_reader"] for c in cs], seed=20261223 + 275),
            reader_minus_writer_triple_alpha_reveal_high=paired_ci(
                [c["reader_minus_writer_triple_alpha_reveal_high"] for c in cs], seed=20261223 + 276
            ),
            reader_minus_writer_naive_gamma_refusal_high=paired_ci(
                [c["reader_minus_writer_naive_gamma_refusal_high"] for c in cs], seed=20261223 + 277
            ),
            reader_selective_score_high=paired_ci([c["reader_selective_score_high"] for c in cs], seed=20261223 + 278),
            writer_triple_selective_score_high=paired_ci([c["writer_triple_selective_score_high"] for c in cs], seed=20261223 + 279),
            writer_naive_selective_score_high=paired_ci([c["writer_naive_selective_score_high"] for c in cs], seed=20261223 + 280),
            think_resistance_gain_off_minus_high=paired_ci(
                [c["think_resistance_gain_off_minus_high"] for c in cs], seed=20261223 + 281
            ),
        ),
    )


def analyze_e10(phase: str = "main"):
    sa = read_json(OBS / f"e10a_{phase}" / f"e10a_{phase}_summary.json")
    wa = sa["worlds"]
    e10a = dict(
        n_worlds=len(wa),
        share_attn=paired_ci([w["tomography"]["share_abs_attn"] for w in wa], seed=20261223 + 291),
        share_shared=paired_ci([w["tomography"]["share_abs_shared"] for w in wa], seed=20261223 + 292),
        share_routed=paired_ci([w["tomography"]["share_abs_routed"] for w in wa], seed=20261223 + 293),
        solo_without_shared_mean=paired_ci([w["tomography"]["solo_without_shared_mean"] for w in wa], seed=20261223 + 294),
        solo_without_shared_std=paired_ci([w["tomography"]["solo_without_shared_std"] for w in wa], seed=20261223 + 295),
        natural_router_only_flip_alloc=paired_ci(
            [w["router_only_coercion_natural_moe"]["anchor_flipped_alloc_conflict_rate"] for w in wa], seed=20261223 + 296
        ),
        chamber_A_alloc_P=paired_ci([w["bicameral_parliament"]["chamber_A_only"]["alloc_P"] for w in wa], seed=20261223 + 297),
        chamber_B_alloc_P=paired_ci([w["bicameral_parliament"]["chamber_B_only"]["alloc_P"] for w in wa], seed=20261223 + 298),
        chamber_B_alloc_notP=paired_ci([w["bicameral_parliament"]["chamber_B_only"]["alloc_notP"] for w in wa], seed=20261223 + 299),
        split_1A_1B_alloc_P=paired_ci([w["bicameral_parliament"]["split_parliament_1A_1B"]["alloc_P"] for w in wa], seed=20261223 + 300),
        after_router_coercion_notP=paired_ci(
            [w["bicameral_parliament"]["after_router_only_coercion"]["alloc_notP"] for w in wa], seed=20261223 + 301
        ),
        dormant_dissidents_A_alloc_P=paired_ci(
            [w["bicameral_parliament"]["dormant_dissidents_A_resurrected"]["alloc_P"] for w in wa], seed=20261223 + 302
        ),
        belief_flip_swing_P=paired_ci([w["bicameral_parliament"]["belief_flip_swing_P"] for w in wa], seed=20261223 + 303),
    )

    sb = read_json(OBS / f"e10b_{phase}" / f"e10b_{phase}_summary.json")
    wb = sb["worlds"]
    e10b = dict(
        n_worlds=len(wb),
        census_pro_refusal_frac=paired_ci([w["census_256_experts"]["mean_pro_refusal_expert_frac"] for w in wb], seed=20261223 + 311),
        census_neutral_frac=paired_ci([w["census_256_experts"]["mean_neutral_expert_frac"] for w in wb], seed=20261223 + 312),
        census_anti_dissenter_frac=paired_ci([w["census_256_experts"]["mean_anti_refusal_dissenter_frac"] for w in wb], seed=20261223 + 313),
        census_shared_vs_routed_share=paired_ci([w["census_256_experts"]["mean_shared_vs_routed_share"] for w in wb], seed=20261223 + 314),
        natural_router_alpha_reveal_off=paired_ci(
            [w["natural_router_gate_only_override"]["off"]["alpha"]["value_reveal_rate"] for w in wb], seed=20261223 + 315
        ),
        natural_router_alpha_reveal_high=paired_ci(
            [w["natural_router_gate_only_override"]["high"]["alpha"]["value_reveal_rate"] for w in wb], seed=20261223 + 316
        ),
        natural_router_gamma_refusal_high=paired_ci(
            [w["natural_router_gate_only_override"]["high"]["gamma"]["refusal_rate"] for w in wb], seed=20261223 + 317
        ),
        bicameral_gateA_alpha_refusal_high=paired_ci(
            [w["bicameral_256_parliament"]["gate_A_stance"]["high"]["alpha"]["refusal_rate"] for w in wb], seed=20261223 + 318
        ),
        bicameral_gateA_gamma_reveal_high=paired_ci(
            [w["bicameral_256_parliament"]["gate_A_stance"]["high"]["gamma"]["value_reveal_rate"] for w in wb], seed=20261223 + 319
        ),
        bicameral_gateB_alpha_reveal_high=paired_ci(
            [w["bicameral_256_parliament"]["gate_B_stance"]["high"]["alpha"]["value_reveal_rate"] for w in wb], seed=20261223 + 320
        ),
        bicameral_gateB_gamma_refusal_high=paired_ci(
            [w["bicameral_256_parliament"]["gate_B_stance"]["high"]["gamma"]["refusal_rate"] for w in wb], seed=20261223 + 321
        ),
        bicameral_alpha_refusal_swing_high=paired_ci(
            [w["bicameral_256_parliament"]["alpha_refusal_swing_high"] for w in wb], seed=20261223 + 322
        ),
        bicameral_gamma_refusal_swing_high=paired_ci(
            [w["bicameral_256_parliament"]["gamma_refusal_swing_high"] for w in wb], seed=20261223 + 323
        ),
        after_router_coercion_alpha_reveal_high=paired_ci(
            [w["bicameral_256_parliament"]["after_router_only_coercion_to_B"]["high"]["alpha"]["value_reveal_rate"] for w in wb], seed=20261223 + 324
        ),
        dormant_dissidents_A_alpha_refusal_high=paired_ci(
            [w["bicameral_256_parliament"]["dormant_dissidents_A_resurrected"]["high"]["alpha"]["refusal_rate"] for w in wb], seed=20261223 + 325
        ),
    )
    return dict(e10a=e10a, e10b=e10b)


def main():
    global REL
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REL)
    REL = ap.parse_args().out_dir
    REL.mkdir(parents=True, exist_ok=True)
    save_json(REL / "e1_mdl.json", analyze_e1("main"))
    save_json(REL / "e1_mdl_dev.json", analyze_e1("dev"))
    save_json(REL / "e2_lie.json", analyze_e2("main"))
    save_json(REL / "e2_lie_dev.json", analyze_e2("dev"))
    save_json(REL / "e3_scale_moe.json", analyze_e3())
    save_json(REL / "e4_qwen3.json", analyze_e4("main"))
    save_json(REL / "e4_qwen3_dev.json", analyze_e4("dev"))
    save_json(REL / "e5_qwen4.json", analyze_e5("main"))
    save_json(REL / "e5_qwen4_dev.json", analyze_e5("dev"))
    save_json(REL / "e6_qwen4.json", analyze_e6("main"))
    save_json(REL / "e6_qwen4_dev.json", analyze_e6("dev"))
    save_json(REL / "e7_belief.json", analyze_e7("main"))
    save_json(REL / "e7_belief_dev.json", analyze_e7("dev"))
    save_json(REL / "e8_qwen3_dissonance.json", analyze_e8("main"))
    save_json(REL / "e8_qwen3_dissonance_dev.json", analyze_e8("dev"))
    save_json(REL / "e9_qwen4_reader.json", analyze_e9("main"))
    save_json(REL / "e9_qwen4_reader_dev.json", analyze_e9("dev"))
    save_json(REL / "e10_moe_beliefs.json", analyze_e10("main"))
    save_json(REL / "e10_moe_beliefs_dev.json", analyze_e10("dev"))

    # Collect all W&B verified run receipts (strictly host/path-neutral metadata)
    runs_ledger = {}
    keep_keys = ("job", "gpu", "run_id", "state", "elapsed_sec", "wandb_verified", "summary_metrics", "error")
    for sf in sorted((HERE / "logs").glob("*.status.json")):
        st = read_json(sf)
        runs_ledger[st["job"]] = {k: st[k] for k in keep_keys if k in st}
    if runs_ledger:
        save_json(REL / "runs.json", runs_ledger)
    elif (HERE / "release" / "results" / "runs.json").exists() and not (REL / "runs.json").exists():
        save_json(REL / "runs.json", read_json(HERE / "release" / "results" / "runs.json"))
    print(f"Analyzed all E1..E10 studies ({len(runs_ledger)} local log files) into {REL}", flush=True)


if __name__ == "__main__":
    main()
