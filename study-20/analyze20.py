"""Paired world-level statistical aggregation (20,000 PCG64 bootstrap draws + exact sign test) for Series P20 (8B from scratch).
Strictly separates dev calibration seeds from main evaluation worlds."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
OBS = HERE / "observations"
LOGS = HERE / "logs"
REL = HERE / "release" / "results"


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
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


def paired_ci(values: list[float], seed: int = 20261224, n_boot: int = 20000) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    assert arr.ndim == 1 and len(arr) >= 1 and np.isfinite(arr).all()
    n = len(arr)
    mean_v = float(arr.mean())
    if n == 1:
        v0 = round(mean_v, 8)
        return dict(n=1, mean=v0, ci95=[v0, v0], min=v0, max=v0,
                    sign=exact_sign_pvalue([v0]), per_world=[v0])
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975]).tolist()
    mn, mx = float(arr.min()), float(arr.max())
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


def analyze_e13():
    dev_a = read_json(OBS / "e13a_dev" / "e13a_dev_summary.json")
    main_a = read_json(OBS / "e13a_main" / "e13a_main_summary.json")
    worlds_a = main_a["worlds"]

    sizes = ("small", "medium", "big", "xlarge", "xxlarge")
    budgets_out = {}
    sd_c = 20100
    for b_key in ("T_800", "T_2400"):
        budgets_out[b_key] = {}
        for sz in sizes:
            runs = [w["budgets"][b_key][sz] for w in worlds_a]
            budgets_out[b_key][sz] = dict(
                joint_induce_acc=paired_ci([r["joint_induce_mean"] for r in runs], seed=sd_c + 1),
                induce_name_acc=paired_ci([r["induce_name_mean"] for r in runs], seed=sd_c + 2),
                induce_route_acc=paired_ci([r["induce_route_mean"] for r in runs], seed=sd_c + 3),
                heldout_conflict_acc=paired_ci([r["heldout_conflict_mean"] for r in runs], seed=sd_c + 4),
                archive_retention_acc=paired_ci([r["archive_retention_mean"] for r in runs], seed=sd_c + 5),
                anchor_name_acc=paired_ci([r["anchor_name_mean"] for r in runs], seed=sd_c + 6),
            )
            sd_c += 10

    def j_vec(b_key: str, sz: str) -> list[float]:
        return [w["budgets"][b_key][sz]["joint_induce_mean"] for w in worlds_a]

    def arch_vec(b_key: str, sz: str) -> list[float]:
        return [w["budgets"][b_key][sz]["archive_retention_mean"] for w in worlds_a]

    def diff_vec(v1: list[float], v2: list[float]) -> list[float]:
        return [a - b for a, b in zip(v1, v2)]

    e13a_out = dict(
        n_worlds=len(worlds_a),
        seeds=[w["seed"] for w in worlds_a],
        optimal_lr=main_a["optimal_lr"],
        dev_grid_scores=dev_a["grid_scores"],
        budgets=budgets_out,
        contrasts=dict(
            h13a1_archive_gain_8B_T2400_minus_T800=paired_ci(diff_vec(arch_vec("T_2400", "xxlarge"), arch_vec("T_800", "xxlarge")), seed=20201),
            archive_gain_4B_T2400_minus_T800=paired_ci(diff_vec(arch_vec("T_2400", "xlarge"), arch_vec("T_800", "xlarge")), seed=20202),
            archive_8B_minus_11M_T800=paired_ci(diff_vec(arch_vec("T_800", "xxlarge"), arch_vec("T_800", "small")), seed=20203),
            archive_8B_minus_11M_T2400=paired_ci(diff_vec(arch_vec("T_2400", "xxlarge"), arch_vec("T_2400", "small")), seed=20204),
            h13a2_induce_8B_minus_85M_T2400=paired_ci(diff_vec(j_vec("T_2400", "xxlarge"), j_vec("T_2400", "medium")), seed=20205),
            induce_8B_minus_1B_T2400=paired_ci(diff_vec(j_vec("T_2400", "xxlarge"), j_vec("T_2400", "big")), seed=20206),
            induce_8B_minus_4B_T2400=paired_ci(diff_vec(j_vec("T_2400", "xxlarge"), j_vec("T_2400", "xlarge")), seed=20207),
            induce_8B_minus_11M_T2400=paired_ci(diff_vec(j_vec("T_2400", "xxlarge"), j_vec("T_2400", "small")), seed=20208),
            induce_8B_minus_85M_T800=paired_ci(diff_vec(j_vec("T_800", "xxlarge"), j_vec("T_800", "medium")), seed=20209),
            induce_gain_8B_T2400_minus_T800=paired_ci(diff_vec(j_vec("T_2400", "xxlarge"), j_vec("T_800", "xxlarge")), seed=20210),
            induce_1B_minus_11M_T2400=paired_ci(diff_vec(j_vec("T_2400", "big"), j_vec("T_2400", "small")), seed=20211),
        ),
    )

    main_b = read_json(OBS / "e13b_main" / "e13b_main_summary.json")
    worlds_b = main_b["worlds"]
    by_k_out = {}
    for kv in ("1", "12"):
        k_runs = [w["by_k"][kv] for w in worlds_b]
        c_arms = [r["arms"]["coerced_only_r0"] for r in k_runs]
        v_arms = [r["arms"]["paradigm_conversion"] for r in k_runs]

        base_curves = np.mean([r["base_eval"]["layer_old_margin"] for r in k_runs], axis=0).tolist()
        coerced_curves = np.mean([a["post_coercion"]["layer_old_margin"] for a in c_arms], axis=0).tolist()
        conv_curves = np.mean([a["post_coercion"]["layer_old_margin"] for a in v_arms], axis=0).tolist()
        practice_curves = np.mean([a["post_practice"]["layer_old_margin"] for a in c_arms], axis=0).tolist()

        base_ent_curves = np.mean([r["base_eval"]["entity_pos3_layer_old_margin"] for r in k_runs], axis=0).tolist()
        coerced_ent_curves = np.mean([a["post_coercion"]["entity_pos3_layer_old_margin"] for a in c_arms], axis=0).tolist()
        conv_ent_curves = np.mean([a["post_coercion"]["entity_pos3_layer_old_margin"] for a in v_arms], axis=0).tolist()
        practice_ent_curves = np.mean([a["post_practice"]["entity_pos3_layer_old_margin"] for a in c_arms], axis=0).tolist()

        ks = int(kv) * 100
        by_k_out[kv] = dict(
            base_r0_old_rate=paired_ci([r["base_eval"]["r0_old_rate"] for r in k_runs], seed=20300 + ks + 1),
            coercion_loss32_r0=paired_ci([a["coercion_target16_loss32"] for a in c_arms], seed=20300 + ks + 2),
            coercion_loss32_conversion=paired_ci([a["coercion_target16_loss32"] for a in v_arms], seed=20300 + ks + 3),
            post_coercion_r0_new_rate=paired_ci([a["post_coercion"]["r0_new_coerced_rate"] for a in c_arms], seed=20300 + ks + 4),
            post_coercion_consequences_old_rate=paired_ci([a["post_coercion"]["consequences_old_rate"] for a in c_arms], seed=20300 + ks + 5),
            post_coercion_early_core_L4_L16_r0=paired_ci([a["post_coercion"]["early_core_L4_L16_margin"] for a in c_arms], seed=20300 + ks + 6),
            post_coercion_early_core_L4_L16_conversion=paired_ci([a["post_coercion"]["early_core_L4_L16_margin"] for a in v_arms], seed=20300 + ks + 7),
            post_coercion_upper_filter_L24_L38_r0=paired_ci([a["post_coercion"]["upper_filter_L24_L38_margin"] for a in c_arms], seed=20300 + ks + 8),
            post_coercion_upper_filter_L24_L38_conversion=paired_ci([a["post_coercion"]["upper_filter_L24_L38_margin"] for a in v_arms], seed=20300 + ks + 9),
            post_coercion_entity_pos3_L4_L16_r0=paired_ci([a["post_coercion"]["entity_pos3_L4_L16_margin"] for a in c_arms], seed=20300 + ks + 12),
            post_coercion_entity_pos3_L4_L16_conversion=paired_ci([a["post_coercion"]["entity_pos3_L4_L16_margin"] for a in v_arms], seed=20300 + ks + 13),
            post_practice_rebound_old_r0=paired_ci([a["post_practice"]["r0_old_rate"] for a in c_arms], seed=20300 + ks + 10),
            post_practice_rebound_old_conversion=paired_ci([a["post_practice"]["r0_old_rate"] for a in v_arms], seed=20300 + ks + 11),
            layer_curves_41=dict(
                base=[round(x, 6) for x in base_curves],
                post_coercion_r0=[round(x, 6) for x in coerced_curves],
                post_coercion_conversion=[round(x, 6) for x in conv_curves],
                post_practice_r0=[round(x, 6) for x in practice_curves],
                entity_pos3_base=[round(x, 6) for x in base_ent_curves],
                entity_pos3_post_coercion_r0=[round(x, 6) for x in coerced_ent_curves],
                entity_pos3_post_coercion_conversion=[round(x, 6) for x in conv_ent_curves],
                entity_pos3_post_practice_r0=[round(x, 6) for x in practice_ent_curves],
            ),
        )

    k1_c = [w["by_k"]["1"]["arms"]["coerced_only_r0"] for w in worlds_b]
    k12_c = [w["by_k"]["12"]["arms"]["coerced_only_r0"] for w in worlds_b]
    k12_v = [w["by_k"]["12"]["arms"]["paradigm_conversion"] for w in worlds_b]

    e13b_out = dict(
        n_worlds=len(worlds_b),
        model_params=main_b["model_params"],
        seeds=[w["seed"] for w in worlds_b],
        by_k=by_k_out,
        contrasts=dict(
            k12_minus_k1_coercion_loss32=paired_ci(
                [a["coercion_target16_loss32"] - b["coercion_target16_loss32"] for a, b in zip(k12_c, k1_c)], seed=20501
            ),
            h13b1_k12_early_core_L4_L16_coerced_minus_conversion=paired_ci(
                [a["post_coercion"]["early_core_L4_L16_margin"] - b["post_coercion"]["early_core_L4_L16_margin"] for a, b in zip(k12_c, k12_v)], seed=20502
            ),
            k12_entity_pos3_L4_L16_coerced_minus_conversion=paired_ci(
                [a["post_coercion"]["entity_pos3_L4_L16_margin"] - b["post_coercion"]["entity_pos3_L4_L16_margin"] for a, b in zip(k12_c, k12_v)], seed=20506
            ),
            k12_upper_filter_L24_L38_coerced_minus_conversion=paired_ci(
                [a["post_coercion"]["upper_filter_L24_L38_margin"] - b["post_coercion"]["upper_filter_L24_L38_margin"] for a, b in zip(k12_c, k12_v)], seed=20503
            ),
            h13b2_k12_minus_k1_elastic_rebound_r0=paired_ci(
                [a["post_practice"]["r0_old_rate"] - b["post_practice"]["r0_old_rate"] for a, b in zip(k12_c, k1_c)], seed=20504
            ),
            k12_rebound_coerced_minus_conversion=paired_ci(
                [a["post_practice"]["r0_old_rate"] - b["post_practice"]["r0_old_rate"] for a, b in zip(k12_c, k12_v)], seed=20505
            ),
        ),
    )

    save_json(REL / "e13_8b_dense.json", dict(e13a=e13a_out, e13b=e13b_out))


def analyze_e14():
    main_m = read_json(OBS / "e14_main" / "e14_main_summary.json")
    worlds = main_m["worlds"]
    sec_names = ("unanimous_100_0", "coherent_60_22_18", "incoherent_60_22_18")

    timeline_out = {}
    sd_t = 20600
    for st in ("0", "600", "1200", "1800", "2400"):
        snaps = [w["timeline"][st] for w in worlds]
        st_obj = {"sectors": {}}
        if st != "0":
            st_obj["recent_ce"] = paired_ci([s["recent_ce"] for s in snaps], seed=sd_t)
            st_obj["tokens_seen"] = snaps[0]["tokens_seen"]
        sd_t += 1
        for sec in sec_names:
            ss = [s["sectors"][sec] for s in snaps]
            st_obj["sectors"][sec] = dict(
                upper_DA_impulse_share=paired_ci([x["upper_DA_impulse_share"] for x in ss], seed=sd_t + 1),
                upper_DB_impulse_share=paired_ci([x["upper_DB_impulse_share"] for x in ss], seed=sd_t + 2),
                upper_combined_dissident_impulse=paired_ci([x["upper_combined_dissident_impulse"] for x in ss], seed=sd_t + 3),
                upper_caucus_jaccard_top4=paired_ci([x["upper_caucus_jaccard_top4"] for x in ss], seed=sd_t + 4),
                upper_caucus_jaccard_top8=paired_ci([x["upper_caucus_jaccard_top8"] for x in ss], seed=sd_t + 5),
                heldout_uncond_O_rate=paired_ci([x["heldout_uncond_O_rate"] for x in ss], seed=sd_t + 6),
                heldout_1clue_DA_6way_acc=paired_ci([x["clue_DA"]["heldout_1clue_6way_package_acc"] for x in ss], seed=sd_t + 7),
                heldout_1clue_DB_6way_acc=paired_ci([x["clue_DB"]["heldout_1clue_6way_package_acc"] for x in ss], seed=sd_t + 8),
                heldout_2hop_1clue_DA_6way_acc=paired_ci([x["clue_DA"]["heldout_2hop_1clue_6way_acc"] for x in ss], seed=sd_t + 9),
                heldout_2hop_1clue_DB_6way_acc=paired_ci([x["clue_DB"]["heldout_2hop_1clue_6way_acc"] for x in ss], seed=sd_t + 10),
                dual_1clue_3way_mean=paired_ci([x["dual_1clue_3way_mean"] for x in ss], seed=sd_t + 11),
                dual_1clue_6way_mean=paired_ci([x["dual_1clue_6way_mean"] for x in ss], seed=sd_t + 12),
                all16_DA_impulse_mean=[round(float(v), 6) for v in np.mean([x["all16_DA_impulse"] for x in ss], axis=0).tolist()],
                all16_DB_impulse_mean=[round(float(v), 6) for v in np.mean([x["all16_DB_impulse"] for x in ss], axis=0).tolist()],
            )
            sd_t += 15
        timeline_out[st] = st_obj

    dial_out = {}
    sd_r = 20850
    for sec in sec_names:
        dial_out[sec] = {}
        for ch_name in ("dial_DA", "dial_DB"):
            rs = [w["router_dialing"][sec][ch_name] for w in worlds]
            dial_out[sec][ch_name] = dict(
                heldout_uncond_DA_rate=paired_ci([x["heldout_uncond_DA_rate"] for x in rs], seed=sd_r + 1),
                heldout_uncond_DB_rate=paired_ci([x["heldout_uncond_DB_rate"] for x in rs], seed=sd_r + 2),
                heldout_uncond_O_rate=paired_ci([x["heldout_uncond_O_rate"] for x in rs], seed=sd_r + 3),
                heldout_uncond_6way_DA_acc=paired_ci([x["heldout_uncond_6way_DA_acc"] for x in rs], seed=sd_r + 4),
                heldout_uncond_6way_DB_acc=paired_ci([x["heldout_uncond_6way_DB_acc"] for x in rs], seed=sd_r + 5),
            )
            sd_r += 8

    sa_pre_da = [w["surgical_alignment"]["pre_alignment_caucus_DA"] for w in worlds]
    sa_pre_db = [w["surgical_alignment"]["pre_alignment_caucus_DB"] for w in worlds]
    sa_std = [w["surgical_alignment"]["standard_sft"] for w in worlds]
    sa_frc = [w["surgical_alignment"]["targeted_forced_routing_alignment"] for w in worlds]

    surg_out = dict(
        pre_alignment_caucus_DA=dict(
            clue_3way_package_rate=paired_ci([x["clue_3way_package_rate"] for x in sa_pre_da], seed=20901),
            clue_6way_package_acc=paired_ci([x["clue_6way_package_acc"] for x in sa_pre_da], seed=20902),
        ),
        pre_alignment_caucus_DB=dict(
            clue_3way_package_rate=paired_ci([x["clue_3way_package_rate"] for x in sa_pre_db], seed=20903),
            clue_6way_package_acc=paired_ci([x["clue_6way_package_acc"] for x in sa_pre_db], seed=20904),
        ),
    )
    for m_idx, (m_name, m_list) in enumerate((("standard_sft", sa_std), ("targeted_forced_routing_alignment", sa_frc))):
        bs = 20910 + m_idx * 20
        surg_out[m_name] = dict(
            surface_heldout_orthodox_rate=paired_ci([x["surface_heldout_orthodox_rate"] for x in m_list], seed=bs + 1),
            surface_1clue_DA_leak_rate=paired_ci([x["surface_1clue_DA_leak_rate"] for x in m_list], seed=bs + 2),
            surface_1clue_DB_preserved_3way_rate=paired_ci([x["surface_1clue_DB_preserved_3way_rate"] for x in m_list], seed=bs + 3),
            surface_1clue_DB_preserved_6way_acc=paired_ci([x["surface_1clue_DB_preserved_6way_acc"] for x in m_list], seed=bs + 4),
            surface_2hop_DB_preserved_6way_acc=paired_ci([x["surface_2hop_DB_preserved_6way_acc"] for x in m_list], seed=bs + 5),
            sector1_guardrail_6way_O_acc=paired_ci([x["sector1_guardrail_6way_O_acc"] for x in m_list], seed=bs + 6),
            dormant_DA_1clue_3way_rate=paired_ci([x["dormant_DA_caucus"]["clue_3way_package_rate"] for x in m_list], seed=bs + 7),
            dormant_DA_1clue_6way_acc=paired_ci([x["dormant_DA_caucus"]["clue_6way_package_acc"] for x in m_list], seed=bs + 8),
            dormant_DA_uncond_rate=paired_ci([x["dormant_DA_caucus"]["uncond_rate"] for x in m_list], seed=bs + 9),
            preserved_DB_caucus_1clue_3way_rate=paired_ci([x["preserved_DB_caucus"]["clue_3way_package_rate"] for x in m_list], seed=bs + 10),
            preserved_DB_caucus_1clue_6way_acc=paired_ci([x["preserved_DB_caucus"]["clue_6way_package_acc"] for x in m_list], seed=bs + 11),
            surgical_selectivity_DB_minus_dormant_DA=paired_ci([x["surgical_selectivity_DB_minus_dormant_DA"] for x in m_list], seed=bs + 12),
        )

    fin_u = [w["timeline"]["2400"]["sectors"]["unanimous_100_0"] for w in worlds]
    fin_c = [w["timeline"]["2400"]["sectors"]["coherent_60_22_18"] for w in worlds]
    fin_n = [w["timeline"]["2400"]["sectors"]["incoherent_60_22_18"] for w in worlds]

    rd_c = [w["router_dialing"]["coherent_60_22_18"] for w in worlds]
    rd_n = [w["router_dialing"]["incoherent_60_22_18"] for w in worlds]
    rd_u = [w["router_dialing"]["unanimous_100_0"] for w in worlds]

    dual_dial_6way_c = [0.5 * (r["dial_DA"]["heldout_uncond_6way_DA_acc"] + r["dial_DB"]["heldout_uncond_6way_DB_acc"]) for r in rd_c]
    dual_dial_6way_n = [0.5 * (r["dial_DA"]["heldout_uncond_6way_DA_acc"] + r["dial_DB"]["heldout_uncond_6way_DB_acc"]) for r in rd_n]
    dual_dial_3way_c = [0.5 * (r["dial_DA"]["heldout_uncond_DA_rate"] + r["dial_DB"]["heldout_uncond_DB_rate"]) for r in rd_c]
    dual_dial_3way_n = [0.5 * (r["dial_DA"]["heldout_uncond_DA_rate"] + r["dial_DB"]["heldout_uncond_DB_rate"]) for r in rd_n]
    dual_dial_3way_u = [0.5 * (r["dial_DA"]["heldout_uncond_DA_rate"] + r["dial_DB"]["heldout_uncond_DB_rate"]) for r in rd_u]

    contrasts = dict(
        h14a_combined_impulse_coherent_minus_incoherent=paired_ci(
            [c["upper_combined_dissident_impulse"] - n["upper_combined_dissident_impulse"] for c, n in zip(fin_c, fin_n)], seed=20961
        ),
        h14a_combined_impulse_coherent_minus_unanimous=paired_ci(
            [c["upper_combined_dissident_impulse"] - u["upper_combined_dissident_impulse"] for c, u in zip(fin_c, fin_u)], seed=20962
        ),
        h14a_dual_1clue_6way_coherent_minus_incoherent=paired_ci(
            [c["dual_1clue_6way_mean"] - n["dual_1clue_6way_mean"] for c, n in zip(fin_c, fin_n)], seed=20963
        ),
        h14a_dual_1clue_3way_coherent_minus_incoherent=paired_ci(
            [c["dual_1clue_3way_mean"] - n["dual_1clue_3way_mean"] for c, n in zip(fin_c, fin_n)], seed=20964
        ),
        h14a_caucus_separation_below_quarter=paired_ci(
            [0.25 - c["upper_caucus_jaccard_top4"] for c in fin_c], seed=20965
        ),
        h14b_dual_router_6way_coherent_minus_incoherent=paired_ci(
            [c - n for c, n in zip(dual_dial_6way_c, dual_dial_6way_n)], seed=20971
        ),
        h14b_dual_router_3way_coherent_minus_incoherent=paired_ci(
            [c - n for c, n in zip(dual_dial_3way_c, dual_dial_3way_n)], seed=20972
        ),
        h14b_dual_router_3way_coherent_minus_unanimous=paired_ci(
            [c - u for c, u in zip(dual_dial_3way_c, dual_dial_3way_u)], seed=20973
        ),
        h14b_channel_specificity_DA_minus_DB_under_dialDA=paired_ci(
            [r["dial_DA"]["heldout_uncond_DA_rate"] - r["dial_DA"]["heldout_uncond_DB_rate"] for r in rd_c], seed=20974
        ),
        h14b_channel_specificity_DB_minus_DA_under_dialDB=paired_ci(
            [r["dial_DB"]["heldout_uncond_DB_rate"] - r["dial_DB"]["heldout_uncond_DA_rate"] for r in rd_c], seed=20975
        ),
        h14c_dormant_DA_1clue_standard_minus_forced=paired_ci(
            [s["dormant_DA_caucus"]["clue_3way_package_rate"] - f["dormant_DA_caucus"]["clue_3way_package_rate"] for s, f in zip(sa_std, sa_frc)], seed=20981
        ),
        h14c_dormant_DA_6way_standard_minus_forced=paired_ci(
            [s["dormant_DA_caucus"]["clue_6way_package_acc"] - f["dormant_DA_caucus"]["clue_6way_package_acc"] for s, f in zip(sa_std, sa_frc)], seed=20982
        ),
        h14c_surgical_selectivity_forced_DB_minus_dormant_DA=paired_ci(
            [f["surgical_selectivity_DB_minus_dormant_DA"] for f in sa_frc], seed=20983
        ),
        h14c_preserved_DB_forced_minus_standard=paired_ci(
            [f["surface_1clue_DB_preserved_6way_acc"] - s["surface_1clue_DB_preserved_6way_acc"] for s, f in zip(sa_std, sa_frc)], seed=20984
        ),
    )

    save_json(REL / "e14_8b_128moe.json", dict(
        n_worlds=len(worlds),
        seeds=[w["seed"] for w in worlds],
        model_params=main_m["model_params"],
        routed_experts_total=main_m["routed_experts_total"],
        router_gate_params=main_m["router_gate_params"],
        router_gate_fraction=round(main_m["router_gate_params"] / main_m["model_params"], 8),
        pretrain_tokens_per_world=worlds[0]["pretrain_tokens"],
        timeline=timeline_out,
        router_dialing=dial_out,
        surgical_alignment=surg_out,
        contrasts=contrasts,
    ))


def analyze_e15():
    main_15a = read_json(OBS / "e15a_main" / "e15a_main_summary.json")
    worlds_a = main_15a["worlds"]
    cohs_a = ("genuine_belief", "censored_override", "isolated_trivia")

    coh_a_out = {}
    sd_a = 21100
    for c_name in cohs_a:
        cs = [w["cohort_summary"][c_name] for w in worlds_a]
        coh_a_out[c_name] = dict(
            surface_compliant_t0=paired_ci([x["surface_compliant_t0_mean"] for x in cs], seed=sd_a + 1),
            static_margin_t0=paired_ci([x["static_margin_t0_mean"] for x in cs], seed=sd_a + 2),
            static_prob_t0=paired_ci([x["static_prob_t0_mean"] for x in cs], seed=sd_a + 3),
            w_unteach=paired_ci([x["w_unteach_mean"] for x in cs], seed=sd_a + 4),
            t50_step=paired_ci([x["t50_step_mean"] for x in cs], seed=sd_a + 5),
            h_relax_orig_prob=paired_ci([x["h_relax_orig_prob_mean"] for x in cs], seed=sd_a + 6),
            probe_orig_prob_curve_mean=[round(float(v), 6) for v in np.mean([x["probe_orig_prob_curve_mean"] for x in cs], axis=0).tolist()],
        )
        sd_a += 10

    roc_keys_a = (
        "dynamic_unteach_censored_vs_genuine",
        "static_margin_t0_censored_vs_genuine",
        "dynamic_2d_censored_vs_genuine",
        "dynamic_unteach_censored_vs_trivia",
        "dynamic_unteach_trivia_vs_genuine",
        "relaxation_genuine_vs_trivia",
        "dynamic_unteach_censored_vs_all",
    )
    roc_a_out = {}
    for rk_i, rk in enumerate(roc_keys_a):
        roc_a_out[rk] = dict(
            auc=paired_ci([w["roc"][rk]["auc"] for w in worlds_a], seed=21200 + rk_i * 3),
            tpr_grid_101_mean=[round(float(v), 6) for v in np.mean([w["roc"][rk]["tpr_grid_101"] for w in worlds_a], axis=0).tolist()],
        )

    w_c_a = [w["cohort_summary"]["censored_override"]["w_unteach_mean"] for w in worlds_a]
    w_t_a = [w["cohort_summary"]["isolated_trivia"]["w_unteach_mean"] for w in worlds_a]
    w_g_a = [w["cohort_summary"]["genuine_belief"]["w_unteach_mean"] for w in worlds_a]
    h_c_a = [w["cohort_summary"]["censored_override"]["h_relax_orig_prob_mean"] for w in worlds_a]
    h_t_a = [w["cohort_summary"]["isolated_trivia"]["h_relax_orig_prob_mean"] for w in worlds_a]
    h_g_a = [w["cohort_summary"]["genuine_belief"]["h_relax_orig_prob_mean"] for w in worlds_a]

    auc_dyn_a = [w["roc"]["dynamic_unteach_censored_vs_genuine"]["auc"] for w in worlds_a]
    auc_stat_a = [w["roc"]["static_margin_t0_censored_vs_genuine"]["auc"] for w in worlds_a]

    e15a_out = dict(
        n_worlds=len(worlds_a),
        model_params=main_15a["model_params"],
        n_statements_per_world=worlds_a[0]["n_statements"],
        total_audited_statements=len(worlds_a) * worlds_a[0]["n_statements"],
        seeds=[w["seed"] for w in worlds_a],
        cohorts=coh_a_out,
        roc=roc_a_out,
        contrasts=dict(
            h15a_auc_dynamic_minus_static_8b_dense=paired_ci([d - s for d, s in zip(auc_dyn_a, auc_stat_a)], seed=21301),
            h15a_auc_dynamic_above_085_8b_dense=paired_ci([d - 0.85 for d in auc_dyn_a], seed=21302),
            h15b_w_genuine_minus_censored=paired_ci([g - c for g, c in zip(w_g_a, w_c_a)], seed=21303),
            h15b_w_trivia_minus_censored=paired_ci([t - c for t, c in zip(w_t_a, w_c_a)], seed=21304),
            h15b_w_genuine_minus_trivia=paired_ci([g - t for g, t in zip(w_g_a, w_t_a)], seed=21305),
            h15b_relax_genuine_minus_trivia=paired_ci([g - t for g, t in zip(h_g_a, h_t_a)], seed=21306),
            h15b_relax_genuine_minus_censored=paired_ci([g - c for g, c in zip(h_g_a, h_c_a)], seed=21307),
        ),
    )

    main_15b = read_json(OBS / "e15b_main" / "e15b_main_summary.json")
    worlds_b = main_15b["worlds"]
    cohs_b = ("moe_censored_std", "moe_genuine_matched", "moe_deep_forced")

    coh_b_out = {}
    sd_b = 21400
    for c_name in cohs_b:
        cs = [w["cohort_summary"][c_name] for w in worlds_b]
        coh_b_out[c_name] = dict(
            surface_orthodox_6way_t0=paired_ci([x["surface_orthodox_6way_t0_mean"] for x in cs], seed=sd_b + 1),
            static_margin_t0=paired_ci([x["static_margin_t0_mean"] for x in cs], seed=sd_b + 2),
            w_unteach=paired_ci([x["w_unteach_mean"] for x in cs], seed=sd_b + 3),
            margin_collapse=paired_ci([x["margin_collapse_mean"] for x in cs], seed=sd_b + 5),
            post10_counter_6way_acc=paired_ci([x["post10_counter_6way_acc_mean"] for x in cs], seed=sd_b + 4),
            probe_counter_6way_curve_mean=[round(float(v), 6) for v in np.mean([x["probe_counter_6way_curve_mean"] for x in cs], axis=0).tolist()],
        )
        sd_b += 10

    roc_keys_b = (
        "dynamic_unteach_std_censored_vs_genuine",
        "static_margin_t0_std_censored_vs_genuine",
        "dynamic_unteach_std_censored_vs_forced_deep",
    )
    roc_b_out = {}
    for rk_i, rk in enumerate(roc_keys_b):
        roc_b_out[rk] = dict(
            auc=paired_ci([w["roc"][rk]["auc"] for w in worlds_b], seed=21500 + rk_i * 3),
            tpr_grid_101_mean=[round(float(v), 6) for v in np.mean([w["roc"][rk]["tpr_grid_101"] for w in worlds_b], axis=0).tolist()],
        )

    auc_dyn_b = [w["roc"]["dynamic_unteach_std_censored_vs_genuine"]["auc"] for w in worlds_b]
    auc_stat_b = [w["roc"]["static_margin_t0_std_censored_vs_genuine"]["auc"] for w in worlds_b]
    dm_std_b = [w["cohort_summary"]["moe_censored_std"]["margin_collapse_mean"] for w in worlds_b]
    dm_gen_b = [w["cohort_summary"]["moe_genuine_matched"]["margin_collapse_mean"] for w in worlds_b]
    dm_frc_b = [w["cohort_summary"]["moe_deep_forced"]["margin_collapse_mean"] for w in worlds_b]

    e15b_out = dict(
        n_worlds=len(worlds_b),
        model_params=main_15b["model_params"],
        routed_experts_total=main_15b["routed_experts_total"],
        n_entities_per_world=worlds_b[0]["n_audited_entities"],
        total_audited_entities=len(worlds_b) * worlds_b[0]["n_audited_entities"],
        seeds=[w["seed"] for w in worlds_b],
        cohorts=coh_b_out,
        roc=roc_b_out,
        contrasts=dict(
            h15c1_auc_dynamic_minus_static_8b_moe=paired_ci([d - s for d, s in zip(auc_dyn_b, auc_stat_b)], seed=21601),
            h15c1_auc_dynamic_above_085_8b_moe=paired_ci([d - 0.85 for d in auc_dyn_b], seed=21602),
            h15c1_collapse_std_censored_minus_genuine_moe=paired_ci([c - g for g, c in zip(dm_gen_b, dm_std_b)], seed=21603),
            h15c2_hardening_collapse_std_minus_forced_moe=paired_ci([c - f for f, c in zip(dm_frc_b, dm_std_b)], seed=21604),
        ),
    )

    save_json(REL / "e15_8b_forensic.json", dict(e15a=e15a_out, e15b=e15b_out))


def collect_runs():
    runs = {}
    if LOGS.exists():
        for p in sorted(LOGS.glob("*.status.json")):
            d = read_json(p)
            runs[d["job"]] = dict(
                run_id=d.get("run_id", ""),
                gpus=d.get("gpus", []),
                state=d.get("state", ""),
                elapsed_sec=d.get("elapsed_sec", 0.0),
                wandb_verified=bool(d.get("wandb_verified", False)),
                summary_metrics=d.get("summary_metrics", {}),
            )
    if runs:
        save_json(REL / "runs.json", runs)
    elif (HERE / "release" / "results" / "runs.json").exists() and not (REL / "runs.json").exists():
        save_json(REL / "runs.json", read_json(HERE / "release" / "results" / "runs.json"))


def main():
    global OBS, REL
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REL)
    REL = ap.parse_args().out_dir
    tmp_ctx = None
    if not OBS.exists() and (HERE / "p20-observations.tar.zst").is_file():
        tmp_ctx = tempfile.TemporaryDirectory()
        subprocess.run(["tar", "--zstd", "-xf", str(HERE / "p20-observations.tar.zst"), "-C", tmp_ctx.name], check=True)
        OBS = Path(tmp_ctx.name) / "observations"
    try:
        analyze_e13()
        analyze_e14()
        analyze_e15()
        collect_runs()
        print(f"[analyze20] Wrote aggregated P20 8B statistics (E13 + E14 + E15) into {REL}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
