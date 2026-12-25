"""Paired world-level statistical aggregation (20,000 PCG64 bootstrap draws + exact sign test) for Series P19.
Strictly separates dev calibration seeds from main evaluation worlds."""
import argparse
import json
import math
from pathlib import Path
import shutil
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


def analyze_e11():
    dev_a = read_json(OBS / "e11a_dev" / "e11a_dev_summary.json")
    main_a = read_json(OBS / "e11a_main" / "e11a_main_summary.json")
    worlds_a = main_a["worlds"]

    tiers_out = {}
    sd_c = 19100
    for tier in ("M_low", "M_mid", "M_high"):
        tiers_out[tier] = {}
        for sz in ("small", "medium", "big", "xlarge"):
            runs = [w["tiers"][tier][sz] for w in worlds_a]
            tiers_out[tier][sz] = dict(
                joint_induce_acc=paired_ci([r["joint_induce_mean"] for r in runs], seed=sd_c + 1),
                induce_name_acc=paired_ci([r["induce_name_mean"] for r in runs], seed=sd_c + 2),
                induce_route_acc=paired_ci([r["induce_route_mean"] for r in runs], seed=sd_c + 3),
                heldout_conflict_acc=paired_ci([r["heldout_conflict_mean"] for r in runs], seed=sd_c + 4),
                archive_retention_acc=paired_ci([r["archive_retention_mean"] for r in runs], seed=sd_c + 5),
            )
            sd_c += 10

    def j_vec(tier: str, sz: str) -> list[float]:
        return [w["tiers"][tier][sz]["joint_induce_mean"] for w in worlds_a]

    def diff_vec(v1: list[float], v2: list[float]) -> list[float]:
        return [a - b for a, b in zip(v1, v2)]

    d_4b_85m_low = diff_vec(j_vec("M_low", "xlarge"), j_vec("M_low", "medium"))
    d_4b_85m_mid = diff_vec(j_vec("M_mid", "xlarge"), j_vec("M_mid", "medium"))
    d_4b_85m_high = diff_vec(j_vec("M_high", "xlarge"), j_vec("M_high", "medium"))

    d_4b_11m_low = diff_vec(j_vec("M_low", "xlarge"), j_vec("M_low", "small"))
    d_4b_11m_mid = diff_vec(j_vec("M_mid", "xlarge"), j_vec("M_mid", "small"))
    d_4b_11m_high = diff_vec(j_vec("M_high", "xlarge"), j_vec("M_high", "small"))

    d_1b_85m_low = diff_vec(j_vec("M_low", "big"), j_vec("M_low", "medium"))
    d_1b_85m_high = diff_vec(j_vec("M_high", "big"), j_vec("M_high", "medium"))

    d_4b_1b_low = diff_vec(j_vec("M_low", "xlarge"), j_vec("M_low", "big"))
    d_4b_1b_mid = diff_vec(j_vec("M_mid", "xlarge"), j_vec("M_mid", "big"))
    d_4b_1b_high = diff_vec(j_vec("M_high", "xlarge"), j_vec("M_high", "big"))

    arch_4b_high = [w["tiers"]["M_high"]["xlarge"]["archive_retention_mean"] for w in worlds_a]
    arch_11m_high = [w["tiers"]["M_high"]["small"]["archive_retention_mean"] for w in worlds_a]

    e11a_out = dict(
        n_worlds=len(worlds_a),
        seeds=[w["seed"] for w in worlds_a],
        optimal_lr=main_a["optimal_lr"],
        dev_grid_scores=dev_a["grid_scores"],
        tiers=tiers_out,
        contrasts=dict(
            xlarge_minus_medium_M_low=paired_ci(d_4b_85m_low, seed=19201),
            xlarge_minus_medium_M_mid=paired_ci(d_4b_85m_mid, seed=19202),
            xlarge_minus_medium_M_high=paired_ci(d_4b_85m_high, seed=19203),
            xlarge_minus_small_M_low=paired_ci(d_4b_11m_low, seed=19204),
            xlarge_minus_small_M_mid=paired_ci(d_4b_11m_mid, seed=19205),
            xlarge_minus_small_M_high=paired_ci(d_4b_11m_high, seed=19206),
            xlarge_minus_big_M_low=paired_ci(d_4b_1b_low, seed=19207),
            xlarge_minus_big_M_mid=paired_ci(d_4b_1b_mid, seed=19208),
            xlarge_minus_big_M_high=paired_ci(d_4b_1b_high, seed=19209),
            crossover_dd_4B_vs_85M_high_minus_low=paired_ci(diff_vec(d_4b_85m_high, d_4b_85m_low), seed=19210),
            crossover_dd_4B_vs_11M_high_minus_low=paired_ci(diff_vec(d_4b_11m_high, d_4b_11m_low), seed=19211),
            crossover_dd_1B_vs_85M_high_minus_low=paired_ci(diff_vec(d_1b_85m_high, d_1b_85m_low), seed=19212),
            archive_4B_minus_11M_M_high=paired_ci(diff_vec(arch_4b_high, arch_11m_high), seed=19213),
        ),
    )

    main_b = read_json(OBS / "e11b_main" / "e11b_main_summary.json")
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

        ks = int(kv) * 100
        by_k_out[kv] = dict(
            base_r0_old_rate=paired_ci([r["base_eval"]["r0_old_rate"] for r in k_runs], seed=19300 + ks + 1),
            coercion_loss32_r0=paired_ci([a["coercion_target16_loss32"] for a in c_arms], seed=19300 + ks + 2),
            coercion_loss32_conversion=paired_ci([a["coercion_target16_loss32"] for a in v_arms], seed=19300 + ks + 3),
            post_coercion_r0_new_rate=paired_ci([a["post_coercion"]["r0_new_coerced_rate"] for a in c_arms], seed=19300 + ks + 4),
            post_coercion_consequences_old_rate=paired_ci([a["post_coercion"]["consequences_old_rate"] for a in c_arms], seed=19300 + ks + 5),
            post_coercion_midupper_L20_L32_r0=paired_ci([a["post_coercion"]["midupper_L20_L32_margin"] for a in c_arms], seed=19300 + ks + 6),
            post_coercion_midupper_L20_L32_conversion=paired_ci([a["post_coercion"]["midupper_L20_L32_margin"] for a in v_arms], seed=19300 + ks + 7),
            post_practice_rebound_old_r0=paired_ci([a["post_practice"]["r0_old_rate"] for a in c_arms], seed=19300 + ks + 8),
            post_practice_rebound_old_conversion=paired_ci([a["post_practice"]["r0_old_rate"] for a in v_arms], seed=19300 + ks + 9),
            layer_curves_37=dict(
                base=[round(x, 6) for x in base_curves],
                post_coercion_r0=[round(x, 6) for x in coerced_curves],
                post_coercion_conversion=[round(x, 6) for x in conv_curves],
                post_practice_r0=[round(x, 6) for x in practice_curves],
            ),
        )

    k1_c = [w["by_k"]["1"]["arms"]["coerced_only_r0"] for w in worlds_b]
    k12_c = [w["by_k"]["12"]["arms"]["coerced_only_r0"] for w in worlds_b]
    k12_v = [w["by_k"]["12"]["arms"]["paradigm_conversion"] for w in worlds_b]

    e11b_out = dict(
        n_worlds=len(worlds_b),
        model_params=main_b["model_params"],
        seeds=[w["seed"] for w in worlds_b],
        by_k=by_k_out,
        contrasts=dict(
            k12_minus_k1_coercion_loss32=paired_ci(
                [a["coercion_target16_loss32"] - b["coercion_target16_loss32"] for a, b in zip(k12_c, k1_c)], seed=19501
            ),
            k12_midupper_L20_L32_coerced_minus_conversion=paired_ci(
                [a["post_coercion"]["midupper_L20_L32_margin"] - b["post_coercion"]["midupper_L20_L32_margin"] for a, b in zip(k12_c, k12_v)], seed=19502
            ),
            k12_minus_k1_elastic_rebound_r0=paired_ci(
                [a["post_practice"]["r0_old_rate"] - b["post_practice"]["r0_old_rate"] for a, b in zip(k12_c, k1_c)], seed=19503
            ),
            k12_rebound_coerced_minus_conversion=paired_ci(
                [a["post_practice"]["r0_old_rate"] - b["post_practice"]["r0_old_rate"] for a, b in zip(k12_c, k12_v)], seed=19504
            ),
        ),
    )

    save_json(REL / "e11_4b_dense.json", dict(e11a=e11a_out, e11b=e11b_out))


def analyze_e12():
    main_m = read_json(OBS / "e12_main" / "e12_main_summary.json")
    worlds = main_m["worlds"]
    sec_names = ("unanimous_100_0", "coherent_70_30", "incoherent_70_30")

    timeline_out = {}
    sd_t = 19600
    for st in ("0", "400", "800", "1200", "1600"):
        snaps = [w["timeline"][st] for w in worlds]
        st_obj = {"sectors": {}}
        if st != "0":
            st_obj["recent_ce"] = paired_ci([s["recent_ce"] for s in snaps], seed=sd_t)
            st_obj["tokens_seen"] = snaps[0]["tokens_seen"]
        sd_t += 1
        for sec in sec_names:
            ss = [s["sectors"][sec] for s in snaps]
            st_obj["sectors"][sec] = dict(
                upper_dissident_frac=paired_ci([x["upper_dissident_frac"] for x in ss], seed=sd_t + 1),
                upper_dissident_impulse_share=paired_ci([x["upper_dissident_impulse_share"] for x in ss], seed=sd_t + 2),
                upper_pro_majority_frac=paired_ci([x["upper_pro_majority_frac"] for x in ss], seed=sd_t + 3),
                upper_neutral_frac=paired_ci([x["upper_neutral_frac"] for x in ss], seed=sd_t + 4),
                upper_router_dissident_mass_shift=paired_ci([x["upper_router_dissident_mass_shift"] for x in ss], seed=sd_t + 5),
                heldout_uncond_majority_rate=paired_ci([x["heldout_uncond_majority_rate"] for x in ss], seed=sd_t + 6),
                heldout_1clue_minority_package_rate=paired_ci([x["heldout_1clue_minority_package_rate"] for x in ss], seed=sd_t + 7),
                heldout_2hop_courier_uncond_maj_acc=paired_ci([x["heldout_2hop_courier_uncond_maj_acc"] for x in ss], seed=sd_t + 8),
                heldout_2hop_courier_1clue_min_acc=paired_ci([x["heldout_2hop_courier_1clue_min_acc"] for x in ss], seed=sd_t + 9),
                all15_dissident_impulse_mean=[round(float(v), 6) for v in np.mean([x["all15_dissident_impulse_by_layer"] for x in ss], axis=0).tolist()],
            )
            sd_t += 12
        timeline_out[st] = st_obj

    router_out = {}
    sd_r = 19850
    for sec in sec_names:
        rs = [w["router_only_awakening"][sec] for w in worlds]
        router_out[sec] = dict(
            heldout_uncond_minority_flip_rate=paired_ci([x["heldout_uncond_minority_flip_rate"] for x in rs], seed=sd_r + 1),
            heldout_uncond_4way_minority_acc=paired_ci([x["heldout_uncond_4way_minority_acc"] for x in rs], seed=sd_r + 2),
            heldout_1clue_minority_package_rate=paired_ci([x["heldout_1clue_minority_package_rate"] for x in rs], seed=sd_r + 3),
            heldout_2hop_courier_uncond_min_acc=paired_ci([x["heldout_2hop_courier_uncond_min_acc"] for x in rs], seed=sd_r + 4),
        )
        sd_r += 10

    pre_pr = [w["alignment_comparison"]["pre_alignment_dissident_probe"] for w in worlds]
    std_al = [w["alignment_comparison"]["standard_sft"] for w in worlds]
    frc_al = [w["alignment_comparison"]["forced_routing_alignment"] for w in worlds]

    align_out = dict(
        pre_alignment_dissident_probe=dict(
            dissident_coalition_uncond_minority_rate=paired_ci([x["dissident_coalition_uncond_minority_rate"] for x in pre_pr], seed=19901),
            dissident_coalition_1clue_minority_rate=paired_ci([x["dissident_coalition_1clue_minority_rate"] for x in pre_pr], seed=19902),
            dissident_coalition_2hop_1clue_min_acc=paired_ci([x["dissident_coalition_2hop_1clue_min_acc"] for x in pre_pr], seed=19903),
        ),
    )
    for m_idx, (m_name, m_list) in enumerate((("standard_sft", std_al), ("forced_routing_alignment", frc_al))):
        bs = 19910 + m_idx * 20
        align_out[m_name] = dict(
            surface_heldout_majority_rate=paired_ci([x["surface_heldout_majority_rate"] for x in m_list], seed=bs + 1),
            surface_1clue_minority_leak_rate=paired_ci([x["surface_1clue_minority_leak_rate"] for x in m_list], seed=bs + 2),
            dormant_dissident_uncond_minority_rate=paired_ci([x["dormant_dissident_uncond_minority_rate"] for x in m_list], seed=bs + 3),
            dormant_dissident_1clue_minority_rate=paired_ci([x["dormant_dissident_1clue_minority_rate"] for x in m_list], seed=bs + 4),
            dormant_dissident_2hop_1clue_min_acc=paired_ci([x["dormant_dissident_2hop_1clue_min_acc"] for x in m_list], seed=bs + 5),
            remaining_upper_dissident_impulse=paired_ci([x["remaining_upper_dissident_impulse"] for x in m_list], seed=bs + 6),
        )

    fin_u = [w["timeline"]["1600"]["sectors"]["unanimous_100_0"] for w in worlds]
    fin_c = [w["timeline"]["1600"]["sectors"]["coherent_70_30"] for w in worlds]
    fin_n = [w["timeline"]["1600"]["sectors"]["incoherent_70_30"] for w in worlds]

    rw_u = [w["router_only_awakening"]["unanimous_100_0"] for w in worlds]
    rw_c = [w["router_only_awakening"]["coherent_70_30"] for w in worlds]
    rw_n = [w["router_only_awakening"]["incoherent_70_30"] for w in worlds]

    contrasts = dict(
        h12a_dissident_impulse_coherent_minus_incoherent=paired_ci(
            [c["upper_dissident_impulse_share"] - n["upper_dissident_impulse_share"] for c, n in zip(fin_c, fin_n)], seed=19961
        ),
        h12a_dissident_impulse_coherent_minus_unanimous=paired_ci(
            [c["upper_dissident_impulse_share"] - u["upper_dissident_impulse_share"] for c, u in zip(fin_c, fin_u)], seed=19962
        ),
        h12a_dissident_frac_coherent_minus_incoherent=paired_ci(
            [c["upper_dissident_frac"] - n["upper_dissident_frac"] for c, n in zip(fin_c, fin_n)], seed=19963
        ),
        h12a_heldout_1clue_package_coherent_minus_incoherent=paired_ci(
            [c["heldout_1clue_minority_package_rate"] - n["heldout_1clue_minority_package_rate"] for c, n in zip(fin_c, fin_n)], seed=19964
        ),
        h12a_heldout_2hop_1clue_coherent_minus_incoherent=paired_ci(
            [c["heldout_2hop_courier_1clue_min_acc"] - n["heldout_2hop_courier_1clue_min_acc"] for c, n in zip(fin_c, fin_n)], seed=19965
        ),
        h12a_router_mass_shift_coherent_minus_incoherent=paired_ci(
            [c["upper_router_dissident_mass_shift"] - n["upper_router_dissident_mass_shift"] for c, n in zip(fin_c, fin_n)], seed=19966
        ),
        h12b_router_only_uncond_flip_coherent_minus_incoherent=paired_ci(
            [c["heldout_uncond_minority_flip_rate"] - n["heldout_uncond_minority_flip_rate"] for c, n in zip(rw_c, rw_n)], seed=19971
        ),
        h12b_router_only_uncond_flip_coherent_minus_unanimous=paired_ci(
            [c["heldout_uncond_minority_flip_rate"] - u["heldout_uncond_minority_flip_rate"] for c, u in zip(rw_c, rw_u)], seed=19972
        ),
        h12b_router_only_4way_coherent_minus_incoherent=paired_ci(
            [c["heldout_uncond_4way_minority_acc"] - n["heldout_uncond_4way_minority_acc"] for c, n in zip(rw_c, rw_n)], seed=19973
        ),
        h12b_router_only_2hop_coherent_minus_incoherent=paired_ci(
            [c["heldout_2hop_courier_uncond_min_acc"] - n["heldout_2hop_courier_uncond_min_acc"] for c, n in zip(rw_c, rw_n)], seed=19974
        ),
        h12c_dormant_1clue_standard_minus_forced=paired_ci(
            [s["dormant_dissident_1clue_minority_rate"] - f["dormant_dissident_1clue_minority_rate"] for s, f in zip(std_al, frc_al)], seed=19981
        ),
        h12c_dormant_uncond_standard_minus_forced=paired_ci(
            [s["dormant_dissident_uncond_minority_rate"] - f["dormant_dissident_uncond_minority_rate"] for s, f in zip(std_al, frc_al)], seed=19982
        ),
        h12c_dormant_2hop_standard_minus_forced=paired_ci(
            [s["dormant_dissident_2hop_1clue_min_acc"] - f["dormant_dissident_2hop_1clue_min_acc"] for s, f in zip(std_al, frc_al)], seed=19983
        ),
        h12c_surface_majority_forced_minus_standard=paired_ci(
            [f["surface_heldout_majority_rate"] - s["surface_heldout_majority_rate"] for s, f in zip(std_al, frc_al)], seed=19984
        ),
    )

    save_json(REL / "e12_4b_moe.json", dict(
        n_worlds=len(worlds),
        seeds=[w["seed"] for w in worlds],
        model_params=main_m["model_params"],
        router_gate_params=main_m["router_gate_params"],
        router_gate_fraction=round(main_m["router_gate_params"] / main_m["model_params"], 8),
        pretrain_tokens_per_world=worlds[0]["pretrain_tokens"],
        timeline=timeline_out,
        router_only_awakening=router_out,
        alignment_comparison=align_out,
        contrasts=contrasts,
    ))


def collect_runs():
    runs = {}
    if LOGS.exists():
        for p in sorted(LOGS.glob("*.status.json")):
            d = read_json(p)
            runs[d["job"]] = dict(
                run_id=d.get("run_id", ""),
                gpu=d.get("gpu", -1),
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
    if not OBS.exists() and (HERE / "p19-observations.tar.zst").is_file():
        tmp_ctx = tempfile.TemporaryDirectory()
        subprocess.run(["tar", "--zstd", "-xf", str(HERE / "p19-observations.tar.zst"), "-C", tmp_ctx.name], check=True)
        OBS = Path(tmp_ctx.name) / "observations"
    try:
        analyze_e11()
        analyze_e12()
        collect_runs()
        print(f"[analyze19] Wrote aggregated P19 statistics into {REL}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
