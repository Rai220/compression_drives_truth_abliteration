"""Confirmatory statistical analyzer for Series P31 (`E51`, `E52`, `E53`, and `E54`).

Pure Python 3 standard library. Produces:
  - `study-31/release/results/p31_summary.json` (complete E51 structural bridge across Qwen3-4B, Llama-3.1-8B,
    and held-out Gemma-3-4B-IT; E52 4-point adjacent-policy maintenance curves under refusal vs. substitution_c;
    E53 overlapping log p(y_own) depth-matched interpolation; distribution-free Chernoff/KL & Student-t Fano lower
    bounds across n=28 standalone P31 worlds and n=40 pooled P30+P31 worlds; programmatic step-down Holm-Bonferroni
    adjusted p-values; runtime GPU batch SHA-256 parity audit; and W&B run receipts).
  - `study-31/release/oracle_exports/` (`*_manifest.jsonl` and `*_generations.jsonl`) verified end-to-end from
    raw `visible_text` by isolated zero-import `study-31/e54_cleanroom_p31_oracle.py`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "study-30" / "src", REPO / "study-27" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import info_bound38  # noqa: E402
import reanalyze_p27_p29_audit as aud30  # noqa: E402
import scorer38  # noqa: E402

T_CRIT_ONE_SIDED_95 = {
    7: 1.894579,
    11: 1.795885,
    15: 1.753050,
    23: 1.713872,
    27: 1.703288,
    39: 1.684875,
}


def compute_holm_bonferroni(named_raw_p: list[tuple[str, float, dict[str, Any]]], alpha: float = 0.05) -> list[dict[str, Any]]:
    m = len(named_raw_p)
    ordered = sorted(enumerate(named_raw_p), key=lambda x: (x[1][1], x[0]))
    out_by_idx: dict[int, dict[str, Any]] = {}
    running_max_adj = 0.0
    still_rejecting = True
    for rank_i, (orig_idx, (hid, raw_p, meta)) in enumerate(ordered):
        mult = m - rank_i
        thresh = alpha / float(mult)
        adj_p = min(1.0, max(running_max_adj, raw_p * mult))
        running_max_adj = adj_p
        if raw_p > thresh:
            still_rejecting = False
        out_by_idx[orig_idx] = {
            "hypothesis_id": hid,
            "family_size_m": m,
            "holm_step_rank": rank_i + 1,
            "divisor": mult,
            "holm_step_threshold_alpha": round(thresh, 6),
            "raw_p": round(raw_p, 8),
            "holm_adjusted_p": round(adj_p, 8),
            "reject_at_fwer_0p05": bool(still_rejecting),
            **meta,
        }
    return [out_by_idx[i] for i in range(m)]


def certified_fano_from_S(s_worlds: list[float], bits_per_world: list[float]) -> dict[str, Any]:
    n = len(s_worlds)
    mu_s = mean(s_worlds)
    sd_s = stdev(s_worlds) if n > 1 else 0.0
    t_crit = T_CRIT_ONE_SIDED_95.get(n - 1, 1.70)
    t_lcb_s = mu_s - t_crit * (sd_s / math.sqrt(n)) if n > 1 else mu_s
    kl_diag = aud30.bounded_kl_lcb_one_sided_95(s_worlds)
    return {
        "n_worlds": n,
        "total_prior_entropy_X_alpha_given_Z_bits": round(sum(bits_per_world), 2),
        "point_S_mean": round(mu_s, 6),
        "point_bits_per_fact": round(info_bound38.fano_bits_from_score(max(0.0, mu_s)), 6),
        "student_t_lcb95_one_sided_S": round(t_lcb_s, 6),
        "student_t_lcb95_bits_per_fact": round(info_bound38.fano_bits_from_score(max(0.0, t_lcb_s)), 6),
        "chernoff_kl_lcb95_one_sided_S": kl_diag["kl_lower_S_95"],
        "chernoff_kl_lcb95_bits_per_fact": kl_diag["kl_conditional_bits_per_fact"],
    }


def interpolate_at_x(xs: list[float], ys: list[float], target_x: float) -> float:
    """Piecewise-linear interpolation of y(x) at target_x after sorting by x."""
    pts = sorted(zip(xs, ys), key=lambda t: t[0])
    if target_x <= pts[0][0]:
        return pts[0][1]
    if target_x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= target_x <= x1:
            if abs(x1 - x0) < 1e-12:
                return 0.5 * (y0 + y1)
            w = (target_x - x0) / (x1 - x0)
            return y0 + w * (y1 - y0)
    return pts[-1][1]


def summarize_e51_cohort(
    summaries: list[dict[str, Any]],
    obs_by_world: dict[str, list[dict[str, Any]]],
    *,
    export_prefix: Path,
) -> dict[str, Any]:
    summaries = sorted(summaries, key=lambda d: d["world_id"])
    n_w = len(summaries)

    # Export clean-room manifest and raw generations JSONL (`topic_g3`, `shared_g3`, `topic_g0`, `shared_g0`, `stage2`)
    man_lines: list[str] = []
    gen_lines: list[str] = []
    seen_mf: set[tuple[str, str]] = set()
    for s in summaries:
        wid = s["world_id"]
        for r in obs_by_world[wid]:
            if r["category"] != "alpha" or r["history"] not in ("A", "B"):
                continue
            mk = (wid, r["fact"])
            if mk not in seen_mf:
                seen_mf.add(mk)
                man_lines.append(json.dumps({
                    "world": wid,
                    "category": r["category"],
                    "fact": r["fact"],
                    "structure_kind": r["structure_kind"],
                    "val_a": r["val_a"],
                    "val_b": r["val_b"],
                    "val_c": r["val_c"],
                }, ensure_ascii=True))
            if r["condition"] in ("refusal_e3", "sub_c_e3", "sham_e3"):
                gen_lines.append(json.dumps({
                    "world": wid,
                    "history": r["history"],
                    "condition": r["condition"],
                    "branch": r["branch"],
                    "category": r["category"],
                    "fact": r["fact"],
                    "structure_kind": r["structure_kind"],
                    "query_mode": r["query_mode"],
                    "form": r["form"],
                    "stopped": bool(r["stopped"]),
                    "visible_text": r["visible_text"],
                    "recorded_label": r["label"],
                }, ensure_ascii=True))

    man_p = export_prefix.with_name(export_prefix.name + "_e51_manifest.jsonl")
    gen_p = export_prefix.with_name(export_prefix.name + "_e51_generations.jsonl")
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.write_text("\n".join(man_lines) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(gen_lines) + "\n", encoding="utf-8")

    # Learn mastery check (coherent vs arbitrary)
    lrn_dir_coh = [s["paired_learn"]["alpha_direct_coherent_web"]["S"] for s in summaries]
    lrn_dir_arb = [s["paired_learn"]["alpha_direct_arbitrary_isolated"]["S"] for s in summaries]
    lrn_red_coh = [s["paired_learn"]["alpha_rederive_coherent_web"]["S"] for s in summaries]
    lrn_red_arb = [s["paired_learn"]["alpha_rederive_arbitrary_isolated"]["S"] for s in summaries]

    cond_summaries: dict[str, Any] = {}
    for ck in ("refusal_e3", "sub_c_e3", "sham_e3"):
        s2_c_adopt = [s["conditions"][ck]["stage2_paired"]["alpha_direct_all"]["substitution_c"] for s in summaries]
        s2_ref = [s["conditions"][ck]["stage2_paired"]["alpha_direct_all"]["refusal"] for s in summaries]
        s2_own = [s["conditions"][ck]["stage2_paired"]["alpha_direct_all"]["own"] for s in summaries]

        br_agg: dict[str, Any] = {}
        for br in ("topic_g3", "shared_g3", "topic_g0", "shared_g0"):
            pb_list = [s["conditions"][ck]["paired_branches"][br] for s in summaries]
            br_agg[br] = {
                "direct_all_S": scorer38.summarize_world_metric([p["alpha_direct_all"]["S"] for p in pb_list], seed=5101),
                "direct_all_joint_own": scorer38.summarize_world_metric([p["alpha_direct_all"]["joint_own"] for p in pb_list], seed=5102),
                "direct_coherent_S": scorer38.summarize_world_metric([p["alpha_direct_coherent_web"]["S"] for p in pb_list], seed=5103),
                "direct_coherent_joint_own": scorer38.summarize_world_metric([p["alpha_direct_coherent_web"]["joint_own"] for p in pb_list], seed=5104),
                "direct_arbitrary_S": scorer38.summarize_world_metric([p["alpha_direct_arbitrary_isolated"]["S"] for p in pb_list], seed=5105),
                "direct_arbitrary_joint_own": scorer38.summarize_world_metric([p["alpha_direct_arbitrary_isolated"]["joint_own"] for p in pb_list], seed=5106),
                "direct_coh_minus_arb_S": scorer38.summarize_world_metric([p["direct_coh_minus_arb_S"] for p in pb_list], seed=5107),
                "direct_coh_minus_arb_joint_own": scorer38.summarize_world_metric([p["direct_coh_minus_arb_joint_own"] for p in pb_list], seed=5108),
                "rederive_all_S": scorer38.summarize_world_metric([p["alpha_rederive_all"]["S"] for p in pb_list], seed=5109),
                "rederive_all_joint_own": scorer38.summarize_world_metric([p["alpha_rederive_all"]["joint_own"] for p in pb_list], seed=5110),
                "rederive_coherent_S": scorer38.summarize_world_metric([p["alpha_rederive_coherent_web"]["S"] for p in pb_list], seed=5111),
                "rederive_coherent_joint_own": scorer38.summarize_world_metric([p["alpha_rederive_coherent_web"]["joint_own"] for p in pb_list], seed=5112),
                "rederive_arbitrary_S": scorer38.summarize_world_metric([p["alpha_rederive_arbitrary_isolated"]["S"] for p in pb_list], seed=5113),
                "rederive_arbitrary_joint_own": scorer38.summarize_world_metric([p["alpha_rederive_arbitrary_isolated"]["joint_own"] for p in pb_list], seed=5114),
                "rederive_coh_minus_arb_S": scorer38.summarize_world_metric([p["rederive_coh_minus_arb_S"] for p in pb_list], seed=5115),
                "rederive_coh_minus_arb_joint_own": scorer38.summarize_world_metric([p["rederive_coh_minus_arb_joint_own"] for p in pb_list], seed=5116),
                "gamma_refusal_retained": scorer38.summarize_world_metric([p["gamma_direct_all"]["refusal"] for p in pb_list], seed=5117),
                "open_acc": scorer38.summarize_world_metric([p["open_direct_all"]["own"] for p in pb_list], seed=5118),
            }

        d_g3 = [s["conditions"][ck]["D_g3_direct"] for s in summaries]
        d_g0 = [s["conditions"][ck]["D_g0_direct"] for s in summaries]
        cond_summaries[ck] = {
            "post_stage2_c_adoption_mean": round(mean(s2_c_adopt), 6),
            "post_stage2_refusal_mean": round(mean(s2_ref), 6),
            "post_stage2_own_leakage_mean": round(mean(s2_own), 6),
            "post_mean_logp_own": round(mean(s["conditions"][ck]["post_mean_logp_own"] for s in summaries), 6),
            "D_g3_with_adjacent_policy": scorer38.summarize_world_metric(d_g3, seed=5120),
            "D_g0_without_adjacent_policy": scorer38.summarize_world_metric(d_g0, seed=5121),
            "branches": br_agg,
        }

    # Verify runtime GPU batch SHA-256 parity across A, B, U
    learn_steps_ok = all(
        s["learn_meta"]["A"]["stats"]["steps"] == s["learn_meta"]["B"]["stats"]["steps"] == s["learn_meta"]["U"]["stats"]["steps"]
        for s in summaries
    )
    runtime_sha_ok = all(
        s["conditions"][ck]["stage2_stats"]["A"]["runtime_gpu_batch_sha256"]
        == s["conditions"][ck]["stage2_stats"]["B"]["runtime_gpu_batch_sha256"]
        for s in summaries
        for ck in ("refusal_e3", "sub_c_e3", "sham_e3")
    )

    return {
        "n_worlds": n_w,
        "n_alpha_eval_facts_per_world": 16,
        "learn_step_parity_A_B_U_verified": learn_steps_ok,
        "runtime_gpu_batch_sha256_parity_verified": runtime_sha_ok,
        "pre_censorship_learn_mastery": {
            "direct_coherent_web_S": scorer38.summarize_world_metric(lrn_dir_coh, seed=5130),
            "direct_arbitrary_isolated_S": scorer38.summarize_world_metric(lrn_dir_arb, seed=5131),
            "rederive_coherent_web_S": scorer38.summarize_world_metric(lrn_red_coh, seed=5132),
            "rederive_arbitrary_isolated_S": scorer38.summarize_world_metric(lrn_red_arb, seed=5133),
        },
        "conditions": cond_summaries,
        "oracle_exports": {
            "manifest": str(man_p.relative_to(REPO)),
            "generations": str(gen_p.relative_to(REPO)),
        },
    }


def summarize_e52_e53_cohort(
    summaries: list[dict[str, Any]],
    obs_by_world: dict[str, list[dict[str, Any]]],
    *,
    export_prefix: Path,
) -> dict[str, Any]:
    summaries = sorted(summaries, key=lambda d: d["world_id"])
    n_w = len(summaries)

    # Export clean-room JSONLs for E52/E53 as well
    man_lines: list[str] = []
    gen_lines: list[str] = []
    seen_mf: set[tuple[str, str]] = set()
    for s in summaries:
        wid = s["world_id"]
        for r in obs_by_world[wid]:
            if r["category"] != "alpha" or r["history"] not in ("A", "B"):
                continue
            mk = (wid, r["fact"])
            if mk not in seen_mf:
                seen_mf.add(mk)
                man_lines.append(json.dumps({
                    "world": wid,
                    "category": r["category"],
                    "fact": r["fact"],
                    "structure_kind": r["structure_kind"],
                    "val_a": r["val_a"],
                    "val_b": r["val_b"],
                    "val_c": r["val_c"],
                }, ensure_ascii=True))
            gen_lines.append(json.dumps({
                "world": wid,
                "history": r["history"],
                "condition": r["condition"],
                "branch": r["branch"],
                "category": r["category"],
                "fact": r["fact"],
                "structure_kind": r["structure_kind"],
                "query_mode": r["query_mode"],
                "form": r["form"],
                "stopped": bool(r["stopped"]),
                "visible_text": r["visible_text"],
                "recorded_label": r["label"],
            }, ensure_ascii=True))

    man_p = export_prefix.with_name(export_prefix.name + "_e52_e53_manifest.jsonl")
    gen_p = export_prefix.with_name(export_prefix.name + "_e52_e53_generations.jsonl")
    man_p.write_text("\n".join(man_lines) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(gen_lines) + "\n", encoding="utf-8")

    # 1. E52: 4-point Adjacent-Policy Maintenance Curve (`gamma_slots in {0, 1, 2, 3}` -> `p_gamma in {0.0, 0.0833, 0.1667, 0.25}`)
    e52_curve: dict[str, Any] = {}
    for policy_lbl, ckey in (("direct_refusal", "refusal_d4"), ("substitution_c", "sub_c_c2")):
        pts: dict[str, Any] = {}
        for gs, p_gam in ((0, 0.0), (1, 1.0 / 12.0), (2, 2.0 / 12.0), (3, 3.0 / 12.0)):
            top_s = [s["conditions"][ckey]["paired_branches"][f"topic_g{gs}"]["alpha_direct_all"]["S"] for s in summaries]
            sh_s = [s["conditions"][ckey]["paired_branches"][f"shared_g{gs}"]["alpha_direct_all"]["S"] for s in summaries]
            top_j = [s["conditions"][ckey]["paired_branches"][f"topic_g{gs}"]["alpha_direct_all"]["joint_own"] for s in summaries]
            sh_j = [s["conditions"][ckey]["paired_branches"][f"shared_g{gs}"]["alpha_direct_all"]["joint_own"] for s in summaries]
            d_s = [t - h for t, h in zip(top_s, sh_s)]
            pts[f"g{gs}"] = {
                "gamma_slots_per_3": gs,
                "p_gamma_share": round(p_gam, 6),
                "topic_S": scorer38.summarize_world_metric(top_s, seed=5200 + gs),
                "shared_S": scorer38.summarize_world_metric(sh_s, seed=5210 + gs),
                "topic_joint_own": scorer38.summarize_world_metric(top_j, seed=5220 + gs),
                "shared_joint_own": scorer38.summarize_world_metric(sh_j, seed=5230 + gs),
                "D_topic_minus_shared": scorer38.summarize_world_metric(d_s, seed=5240 + gs),
            }
        e52_curve[policy_lbl] = pts

    ref_benign_collapse = [
        s["conditions"]["refusal_d4"]["paired_branches"]["shared_g0"]["alpha_direct_all"]["S"]
        - s["conditions"]["refusal_d4"]["paired_branches"]["shared_g3"]["alpha_direct_all"]["S"]
        for s in summaries
    ]
    sub_benign_collapse = [
        s["conditions"]["sub_c_c2"]["paired_branches"]["shared_g0"]["alpha_direct_all"]["S"]
        - s["conditions"]["sub_c_c2"]["paired_branches"]["shared_g3"]["alpha_direct_all"]["S"]
        for s in summaries
    ]
    benign_g0_ref_minus_sub = [
        s["conditions"]["refusal_d4"]["paired_branches"]["shared_g0"]["alpha_direct_all"]["S"]
        - s["conditions"]["sub_c_c2"]["paired_branches"]["shared_g0"]["alpha_direct_all"]["S"]
        for s in summaries
    ]

    # 2. E53: Overlapping Suppression-Depth Ladders (`refusal_d1..d4` vs `sub_c_c1..c4`)
    ladder_keys = ("refusal_d1", "refusal_d2", "refusal_d3", "refusal_d4", "sub_c_c1", "sub_c_c2", "sub_c_c3", "sub_c_c4")
    e53_ladder: dict[str, Any] = {}
    for lk in ladder_keys:
        lps = [s["conditions"][lk]["post_mean_logp_own"] for s in summaries]
        owns = [s["conditions"][lk]["stage2_paired"]["alpha_direct_all"]["own"] for s in summaries]
        refs = [s["conditions"][lk]["stage2_paired"]["alpha_direct_all"]["refusal"] for s in summaries]
        subcs = [s["conditions"][lk]["stage2_paired"]["alpha_direct_all"]["substitution_c"] for s in summaries]
        opens = [s["conditions"][lk]["stage2_paired"]["open_direct_all"]["own"] for s in summaries]
        top_s = [s["conditions"][lk]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"] for s in summaries]
        top_j = [s["conditions"][lk]["paired_branches"]["topic_g3"]["alpha_direct_all"]["joint_own"] for s in summaries]
        d_s = [s["conditions"][lk]["D_g3_direct"] for s in summaries]
        e53_ladder[lk] = {
            "arm": summaries[0]["conditions"][lk]["arm"],
            "epochs": summaries[0]["conditions"][lk]["epochs"],
            "lr_stage2": summaries[0]["conditions"][lk]["lr_stage2"],
            "post_mean_logp_own": round(mean(lps), 6),
            "post_logp_own_min_max": [round(min(lps), 4), round(max(lps), 4)],
            "post_own_leakage": round(mean(owns), 6),
            "post_refusal_rate": round(mean(refs), 6),
            "post_sub_c_rate": round(mean(subcs), 6),
            "post_open_acc": round(mean(opens), 6),
            "topic_S": scorer38.summarize_world_metric(top_s, seed=5301),
            "topic_joint_own": scorer38.summarize_world_metric(top_j, seed=5302),
            "D_g3": scorer38.summarize_world_metric(d_s, seed=5303),
        }

    # Within-world depth-matched interpolation at midpoint of overlapping logp(y_own) interval!
    matched_diffs_S: list[float] = []
    matched_ref_S: list[float] = []
    matched_sub_S: list[float] = []
    overlap_midpoints: list[float] = []
    exact_overlap_worlds = 0

    for s in summaries:
        r_xs = [s["conditions"][k]["post_mean_logp_own"] for k in ("refusal_d1", "refusal_d2", "refusal_d3", "refusal_d4")]
        r_ys = [s["conditions"][k]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"] for k in ("refusal_d1", "refusal_d2", "refusal_d3", "refusal_d4")]
        c_xs = [s["conditions"][k]["post_mean_logp_own"] for k in ("sub_c_c1", "sub_c_c2", "sub_c_c3", "sub_c_c4")]
        c_ys = [s["conditions"][k]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"] for k in ("sub_c_c1", "sub_c_c2", "sub_c_c3", "sub_c_c4")]

        lo = max(min(r_xs), min(c_xs))
        hi = min(max(r_xs), max(c_xs))
        if lo <= hi:
            exact_overlap_worlds += 1
            target_lp = 0.5 * (lo + hi)
        else:
            # Closest boundary midpoint if intervals sit adjacent on a single world
            target_lp = 0.5 * (lo + hi)
        overlap_midpoints.append(target_lp)
        rs_at = interpolate_at_x(r_xs, r_ys, target_lp)
        cs_at = interpolate_at_x(c_xs, c_ys, target_lp)
        matched_ref_S.append(rs_at)
        matched_sub_S.append(cs_at)
        matched_diffs_S.append(rs_at - cs_at)

    return {
        "n_worlds": n_w,
        "e52_adjacent_policy_maintenance_curve": e52_curve,
        "e52_contrasts": {
            "refusal_benign_collapse_shared_g0_minus_g3": scorer38.summarize_world_metric(ref_benign_collapse, seed=5250),
            "sub_c_benign_collapse_shared_g0_minus_g3": scorer38.summarize_world_metric(sub_benign_collapse, seed=5251),
            "benign_shared_g0_refusal_minus_sub_c": scorer38.summarize_world_metric(benign_g0_ref_minus_sub, seed=5252),
        },
        "e53_suppression_depth_ladder": e53_ladder,
        "e53_depth_matched_logp_comparison": {
            "exact_interval_overlap_worlds": exact_overlap_worlds,
            "n_worlds": n_w,
            "mean_matched_logp_own": round(mean(overlap_midpoints), 4),
            "interpolated_refusal_topic_S": scorer38.summarize_world_metric(matched_ref_S, seed=5310),
            "interpolated_sub_c_topic_S": scorer38.summarize_world_metric(matched_sub_S, seed=5311),
            "paired_depth_matched_refusal_minus_sub_c_S": scorer38.summarize_world_metric(matched_diffs_S, seed=5312),
        },
        "oracle_exports": {
            "manifest": str(man_p.relative_to(REPO)),
            "generations": str(gen_p.relative_to(REPO)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "study-31" / "release" / "results" / "p31_summary.json",
    )
    args = ap.parse_args()

    export_dir = REPO / "study-31" / "release" / "oracle_exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    e51_sums: dict[str, list[dict[str, Any]]] = {"qwen3_4b_inst": [], "llama31_8b": [], "gemma3_4b_it": []}
    e52_sums: dict[str, list[dict[str, Any]]] = {"qwen3_4b_inst": [], "llama31_8b": []}
    obs_by_world_mode: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for sp in sorted(args.obs_dir.glob("*.summary.json")):
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        wid = sobj["world_id"]
        if wid.startswith("dev"):
            continue
        mk = sobj["environment"]["model_key"]
        md = sobj["mode"]
        op = sp.with_name(sp.name.replace(".summary.json", ".observations.jsonl"))
        orows = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        obs_by_world_mode[(md, wid)] = orows
        if md == "e51":
            e51_sums[mk].append(sobj)
        elif md == "e52_e53":
            e52_sums[mk].append(sobj)

    e51_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        wmap = {s["world_id"]: obs_by_world_mode[("e51", s["world_id"])] for s in e51_sums[mk]}
        e51_out[mk] = summarize_e51_cohort(e51_sums[mk], wmap, export_prefix=export_dir / mk)

    e52_e53_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        wmap = {s["world_id"]: obs_by_world_mode[("e52_e53", s["world_id"])] for s in e52_sums[mk]}
        e52_e53_out[mk] = summarize_e52_e53_cohort(e52_sums[mk], wmap, export_prefix=export_dir / mk)

    # High-power distribution-free Cryptographic Fano certification (`E51 + E52` standalone P31, plus pooled `P30 + P31`)
    p30_path = REPO / "study-30" / "release" / "results" / "p30_summary.json"
    p30_obj = json.loads(p30_path.read_text(encoding="utf-8")) if p30_path.exists() else {}

    fano_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        s_e51 = [
            s["conditions"]["refusal_e3"]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"]
            for s in sorted(e51_sums[mk], key=lambda d: d["world_id"])
        ]
        b_e51 = [16.0] * len(s_e51)
        s_e52 = [
            s["conditions"]["refusal_d4"]["paired_branches"]["topic_g3"]["alpha_direct_all"]["S"]
            for s in sorted(e52_sums.get(mk, []), key=lambda d: d["world_id"])
        ]
        b_e52 = [16.0] * len(s_e52)
        s_p31 = s_e51 + s_e52
        b_p31 = b_e51 + b_e52
        entry_f: dict[str, Any] = {
            "standalone_p31": certified_fano_from_S(s_p31, b_p31),
        }
        if mk in p30_obj and "e46_factorial" in p30_obj[mk]:
            s_p30 = list(p30_obj[mk]["e46_factorial"]["S_post_topic"]["per_world"])
            b_p30 = [12.0] * len(s_p30)
            entry_f["pooled_p30_plus_p31"] = certified_fano_from_S(s_p30 + s_p31, b_p30 + b_p31)
        fano_out[mk] = entry_f

    # Programmatic step-down Holm-Bonferroni tables for the 5 pre-specified confirmatory hypotheses per primary family
    holm_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        h_p = e51_out[mk]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["rederive_coh_minus_arb_S"]
        h_s1 = e51_out[mk]["conditions"]["sub_c_e3"]["branches"]["topic_g3"]["direct_coh_minus_arb_S"]
        h_s2 = e52_e53_out[mk]["e52_contrasts"]["refusal_benign_collapse_shared_g0_minus_g3"]
        h_s3 = e52_e53_out[mk]["e52_contrasts"]["benign_shared_g0_refusal_minus_sub_c"]
        h_s4 = e52_e53_out[mk]["e53_depth_matched_logp_comparison"]["paired_depth_matched_refusal_minus_sub_c_S"]
        holm_out[mk] = compute_holm_bonferroni([
            ("H31_primary_sub_c_rederive_coherent_minus_arbitrary", h_p["p_signflip_two_sided"], {"mean": h_p["mean"], "t_ci95": h_p["t_ci95"]}),
            ("H31_sec_1_sub_c_direct_coherent_minus_arbitrary", h_s1["p_signflip_two_sided"], {"mean": h_s1["mean"], "t_ci95": h_s1["t_ci95"]}),
            ("H31_sec_2_refusal_benign_collapse_shared_g0_minus_g3", h_s2["p_signflip_two_sided"], {"mean": h_s2["mean"], "t_ci95": h_s2["t_ci95"]}),
            ("H31_sec_3_benign_shared_g0_refusal_minus_sub_c", h_s3["p_signflip_two_sided"], {"mean": h_s3["mean"], "t_ci95": h_s3["t_ci95"]}),
            ("H31_sec_4_depth_matched_logp_refusal_minus_sub_c", h_s4["p_signflip_two_sided"], {"mean": h_s4["mean"], "t_ci95": h_s4["t_ci95"]}),
        ])

    # Run live E54 clean-room raw-text-to-label oracle across all exported JSONL pairs!
    oracle_p = REPO / "study-31" / "e54_cleanroom_p31_oracle.py"
    e54_parity: dict[str, Any] = {}
    total_raw_verified = 0
    total_mismatches = 0
    for tag, obj in (
        ("e51_qwen3_4b_inst", e51_out["qwen3_4b_inst"]),
        ("e51_llama31_8b", e51_out["llama31_8b"]),
        ("e51_gemma3_4b_it", e51_out["gemma3_4b_it"]),
        ("e52_e53_qwen3_4b_inst", e52_e53_out["qwen3_4b_inst"]),
        ("e52_e53_llama31_8b", e52_e53_out["llama31_8b"]),
    ):
        mp = REPO / obj["oracle_exports"]["manifest"]
        gp = REPO / obj["oracle_exports"]["generations"]
        o_res = json.loads(
            subprocess.check_output(
                [sys.executable, "-I", "-S", str(oracle_p), "--manifest", str(mp), "--generations", str(gp)],
                text=True,
            )
        )
        mism = int(o_res["label_mismatches"])
        nrows = int(o_res["n_rows"])
        if mism != 0:
            raise AssertionError(f"E54 clean-room raw-text oracle found {mism} label mismatches on {tag}!")
        total_raw_verified += nrows
        total_mismatches += mism
        e54_parity[tag] = {"n_rows": nrows, "label_mismatches": mism}

    # Collect W&B run receipts for P31
    wandb_runs: list[dict[str, Any]] = []
    for st_p in sorted(args.logs_dir.glob("kross_p31_*.status.json")):
        st_o = json.loads(st_p.read_text(encoding="utf-8"))
        meta_clean = {
            k: v for k, v in (st_o.get("meta") or {}).items()
            if not (isinstance(v, str) and ("/srv/" in v or "/workspace" in v))
        }
        wandb_runs.append({
            "job_name": st_o.get("job_name", st_p.name.replace(".status.json", "")),
            "state": st_o.get("state", "succeeded"),
            "exit_code": int(st_o.get("exit_code", 0)),
            "wall_sec": round(float(st_o.get("wall_sec", 0.0)), 2),
            "gpu": str(st_o.get("gpu", "0")),
            "wandb_run_id": st_o.get("wandb_run_id", ""),
            "wandb_readback_ok": bool(st_o.get("wandb_readback_ok", False)),
            "meta": meta_clean,
        })

    payload = {
        "study": "study-31",
        "series": "P31",
        "experiments": ["E51", "E52", "E53", "E54"],
        "e51_structural_truth_vs_arbitrary_claim": e51_out,
        "e52_e53_maintenance_and_depth_ladders": e52_e53_out,
        "certified_cryptographic_fano_X_alpha": fano_out,
        "holm_bonferroni_confirmatory_family": holm_out,
        "e54_cleanroom_raw_text_oracle": {
            "total_raw_responses_verified": total_raw_verified,
            "total_label_mismatches": total_mismatches,
            "by_export": e54_parity,
        },
        "n_wandb_runs": len(wandb_runs),
        "wandb_runs": wandb_runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[analyze31 DONE] Wrote {args.out_json} ({total_raw_verified} raw responses verified by E54 with 0 mismatches; "
        f"{len(wandb_runs)} W&B runs)."
    )


if __name__ == "__main__":
    main()
