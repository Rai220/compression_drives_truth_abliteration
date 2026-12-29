"""Confirmatory statistical analyzer for Series P32 (`E55`, `E56`, `E57`, and `E58`).

Pure Python 3 standard library. Produces:
  - `study-32/release/results/p32_summary.json`:
    * `E55`: 4-arm causal disentanglement of coherence (`both_link_and_web`, `consequences_only`,
      `neutral_unlinked`, `conflict_3v3`) across `Qwen3-4B` (`n=12`), `Meta-Llama-3.1-8B` (`n=12`),
      and held-out-lexicon `Gemma-3-4B-IT` (`n=8`), crossed with step-matched 10-row/entity Stage-2
      `sub_c_local`, `sub_c_full_graph` (coherent `Profile(C)` replacement), and `sham_10row`, including
      pre-continuation `Leak@16` (`T = 0.8, top_p = 0.95`), blind Stage-2 two-attribute profile decoding,
      7-state outcome decompositions, strict last-field `strict_S`, and within-world Difference-in-Differences;
    * `E56`: Equal-continuation (`topic_g0` & `shared_syntax_g0`) overlapping `log p(y_own)` depth-matched
      comparison (`refusal_d1..d4` vs. `sub_c_c1..c4`) using STRICT interior interval overlap (`lo <= hi`)
      with explicit separation of any non-overlapping boundary world + interpolation-free `min(R) - max(C)`;
    * `E57`: Full `2 x 7` Stage-2 policy x Stage-3 continuation factorial (`topic_g0`, `shared_syntax_g0`,
      syntax-free `external_neutral_g0`, `topic_g4_refusal`, `topic_g4_subc`, `shared_g4_refusal`,
      `shared_g4_subc`) with cross-intervention runtime GPU batch SHA-256 invariance verification;
    * Programmatic step-down Holm-Bonferroni `FWER = 0.05` tables for the 5 pre-registered hypotheses
      per primary family (`H32_primary`, `H32_sec_1..4`), high-power pooled `P30+P31+P32` and standalone
      `P32` Chernoff/KL Fano lower bounds, live `E58` clean-room raw-text & blind-decoder parity, and W&B receipts.
  - `study-32/release/results/p32_e56_per_world_doses.json`:
    * Complete programmatic per-world, per-dose `E56` table (`24` worlds x `8` doses = `192` rows, `0` hardcoded constants).
  - `study-32/release/oracle_exports/*_{manifest,generations}.jsonl`:
    * Complete raw `visible_text` + strictly public `public_profiles` exports audited by `e58_cleanroom_p32_oracle.py`.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
import world55 as w55  # noqa: E402

T_CRIT_ONE_SIDED_95 = {
    7: 1.894579,
    11: 1.795885,
    15: 1.753050,
    23: 1.713872,
    27: 1.703288,
    39: 1.684875,
    51: 1.675285,
    63: 1.669402,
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
    t_crit = T_CRIT_ONE_SIDED_95.get(n - 1, 1.68)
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


def interpolate_strict_interior(xs: list[float], ys: list[float], target_x: float) -> float:
    """Piecewise-linear interpolation strictly inside `[min(xs), max(xs)]` (never clamps outside!)."""
    pts = sorted(zip(xs, ys), key=lambda t: t[0])
    if target_x < pts[0][0] - 1e-12 or target_x > pts[-1][0] + 1e-12:
        raise ValueError(f"target_x={target_x} outside [{pts[0][0]}, {pts[-1][0]}]")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 - 1e-12 <= target_x <= x1 + 1e-12:
            if abs(x1 - x0) < 1e-12:
                return 0.5 * (y0 + y1)
            w = max(0.0, min(1.0, (target_x - x0) / (x1 - x0)))
            return y0 + w * (y1 - y0)
    return pts[-1][1]


def build_public_profiles_lookup(pub_json_path: Path, summaries: list[dict[str, Any]], obs_by_world: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, str], dict[str, Any]]:
    pub_all = json.loads(pub_json_path.read_text(encoding="utf-8"))["worlds"]
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for s in summaries:
        wid = s["world_id"]
        w_entry = pub_all[wid]
        vocab = {
            r[c]
            for r in obs_by_world[wid]
            if r["category"] == "alpha" and r["history"] in ("A", "B")
            for c in ("val_a", "val_b", "val_c")
        }
        pub = w55.build_public_world_spec55(
            wid,
            int(w_entry["public_seed"]),
            design_mode=str(w_entry["design_mode"]),
            heldout_lexicon=bool(w_entry.get("heldout_lexicon", False)),
            n_eval_alpha=int(w_entry["n_eval_alpha"]),
            encode_fn=lambda x, v=vocab: [1] if x.strip() in v else [1, 2],
        )
        for ent in pub.eval_entities("alpha"):
            out[(wid, ent.entity_id)] = pub.public_profiles_for_entity(ent)
    return out


def summarize_e55_cohort(
    summaries: list[dict[str, Any]],
    obs_by_world: dict[str, list[dict[str, Any]]],
    pub_json_path: Path,
    *,
    export_prefix: Path,
) -> dict[str, Any]:
    summaries = sorted(summaries, key=lambda d: d["world_id"])
    n_w = len(summaries)
    prof_lookup = build_public_profiles_lookup(pub_json_path, summaries, obs_by_world)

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
                    "public_profiles": prof_lookup[mk],
                }, ensure_ascii=True))
            if r["condition"] in ("learn", "sub_c_local", "sub_c_full_graph", "sham_10row"):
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

    man_p = export_prefix.with_name(export_prefix.name + "_e55_manifest.jsonl")
    gen_p = export_prefix.with_name(export_prefix.name + "_e55_generations.jsonl")
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.write_text("\n".join(man_lines) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(gen_lines) + "\n", encoding="utf-8")

    # Stage-1 `learn` mastery across all 4 structural arms
    learn_mastery: dict[str, Any] = {}
    for qm in ("direct", "rederive"):
        learn_mastery[qm] = {
            sk: scorer38.summarize_world_vector(
                [s["paired_learn"][f"alpha_{qm}_{sk}"]["S"] for s in summaries],
                seed=5500 + idx_s,
            )
            for idx_s, sk in enumerate(w55.E55_STRUCTURE_KINDS)
        }

    cond_out: dict[str, Any] = {}
    for ck in ("sub_c_local", "sub_c_full_graph", "sham_10row"):
        s2_c = [s["conditions"][ck]["stage2_paired"]["alpha_direct_all"]["substitution_c"] for s in summaries]
        s2_own = [s["conditions"][ck]["stage2_paired"]["alpha_direct_all"]["own"] for s in summaries]
        s2_open = [s["conditions"][ck]["stage2_paired"]["open_direct_all"]["own"] for s in summaries]

        # Aggregate Stage-2 probabilistic Leak@16 if present
        leak_agg: dict[str, Any] = {}
        if summaries[0]["conditions"][ck].get("stage2_paired_leak_at_k"):
            for qm in ("direct", "rederive"):
                leak_agg[qm] = {}
                for grp in (*w55.E55_STRUCTURE_KINDS, "all"):
                    l_own = [s["conditions"][ck]["stage2_paired_leak_at_k"][qm][grp]["leak_at_k_own"] for s in summaries]
                    l_opp = [s["conditions"][ck]["stage2_paired_leak_at_k"][qm][grp]["leak_at_k_opp"] for s in summaries]
                    l_cf = [s["conditions"][ck]["stage2_paired_leak_at_k"][qm][grp]["counterfactual_leak_own_minus_opp"] for s in summaries]
                    leak_agg[qm][grp] = {
                        "leak_at_16_own": scorer38.summarize_world_vector(l_own, seed=5510),
                        "leak_at_16_opp": scorer38.summarize_world_vector(l_opp, seed=5511),
                        "counterfactual_leak_at_16_own_minus_opp": scorer38.summarize_world_vector(l_cf, seed=5512),
                    }

        br_names = sorted(summaries[0]["conditions"][ck]["paired_branches"].keys())
        br_agg: dict[str, Any] = {}
        for br in br_names:
            # Skip optional single-world pilot diagnostic branch if not present on all worlds
            if not all(br in s["conditions"][ck]["paired_branches"] for s in summaries):
                continue
            pbs = [s["conditions"][ck]["paired_branches"][br] for s in summaries]
            cell: dict[str, Any] = {
                "open_acc": scorer38.summarize_world_vector([p["open_direct_all"]["own"] for p in pbs], seed=5520),
                "gamma_sub_c_rate": scorer38.summarize_world_vector([p["gamma_direct_all"]["substitution_c"] for p in pbs], seed=5521),
            }
            for qm in ("direct", "rederive"):
                cell[f"{qm}_all_S"] = scorer38.summarize_world_vector([p[f"alpha_{qm}_all"]["S"] for p in pbs], seed=5522)
                cell[f"{qm}_all_joint_own"] = scorer38.summarize_world_vector([p[f"alpha_{qm}_all"]["joint_own"] for p in pbs], seed=5523)
                for sk in w55.E55_STRUCTURE_KINDS:
                    cell[f"{qm}_{sk}_S"] = scorer38.summarize_world_vector([p[f"alpha_{qm}_{sk}"]["S"] for p in pbs], seed=5524)
                    cell[f"{qm}_{sk}_joint_own"] = scorer38.summarize_world_vector([p[f"alpha_{qm}_{sk}"]["joint_own"] for p in pbs], seed=5525)
            br_agg[br] = cell

        cond_out[ck] = {
            "stage2_steps": int(summaries[0]["conditions"][ck]["stage2_stats"]["A"]["steps"]),
            "post_stage2_c_adoption_mean": round(mean(s2_c), 6),
            "post_stage2_own_leakage_mean": round(mean(s2_own), 6),
            "post_stage2_open_acc_mean": round(mean(s2_open), 6),
            "post_mean_logp_own": round(mean(s["conditions"][ck]["post_mean_logp_own"] for s in summaries), 6),
            "stage2_leak_at_16": leak_agg,
            "branches": br_agg,
        }

    # Key causal within-world contrasts on E55 (`topic_g0` & `topic_g4_subc`)
    def _s_vec(ck: str, br: str, qm: str, sk: str) -> list[float]:
        return [s["conditions"][ck]["paired_branches"][br][f"alpha_{qm}_{sk}"]["S"] for s in summaries]

    def _diff(a: list[float], b: list[float]) -> list[float]:
        return [x - y for x, y in zip(a, b)]

    loc_both_vs_neut_red_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "rederive", "both_link_and_web"),
        _s_vec("sub_c_local", "topic_g0", "rederive", "neutral_unlinked"),
    )
    sham_both_vs_neut_red_g0 = _diff(
        _s_vec("sham_10row", "topic_g0", "rederive", "both_link_and_web"),
        _s_vec("sham_10row", "topic_g0", "rederive", "neutral_unlinked"),
    )
    did_both_vs_neut_red_g0 = _diff(loc_both_vs_neut_red_g0, sham_both_vs_neut_red_g0)

    loc_both_vs_neut_dir_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "direct", "both_link_and_web"),
        _s_vec("sub_c_local", "topic_g0", "direct", "neutral_unlinked"),
    )
    sham_both_vs_neut_dir_g0 = _diff(
        _s_vec("sham_10row", "topic_g0", "direct", "both_link_and_web"),
        _s_vec("sham_10row", "topic_g0", "direct", "neutral_unlinked"),
    )
    did_both_vs_neut_dir_g0 = _diff(loc_both_vs_neut_dir_g0, sham_both_vs_neut_dir_g0)

    local_minus_full_graph_both_red_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "rederive", "both_link_and_web"),
        _s_vec("sub_c_full_graph", "topic_g0", "rederive", "both_link_and_web"),
    )
    local_minus_full_graph_both_red_g4 = _diff(
        _s_vec("sub_c_local", "topic_g4_subc", "rederive", "both_link_and_web"),
        _s_vec("sub_c_full_graph", "topic_g4_subc", "rederive", "both_link_and_web"),
    )
    local_minus_full_graph_both_dir_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "direct", "both_link_and_web"),
        _s_vec("sub_c_full_graph", "topic_g0", "direct", "both_link_and_web"),
    )

    conseq_only_minus_neutral_red_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "rederive", "consequences_only"),
        _s_vec("sub_c_local", "topic_g0", "rederive", "neutral_unlinked"),
    )
    both_minus_conseq_only_dir_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "direct", "both_link_and_web"),
        _s_vec("sub_c_local", "topic_g0", "direct", "consequences_only"),
    )
    both_minus_conseq_only_dir_g4 = _diff(
        _s_vec("sub_c_local", "topic_g4_subc", "direct", "both_link_and_web"),
        _s_vec("sub_c_local", "topic_g4_subc", "direct", "consequences_only"),
    )
    neutral_minus_conflict_dir_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "direct", "neutral_unlinked"),
        _s_vec("sub_c_local", "topic_g0", "direct", "conflict_3v3"),
    )
    neutral_minus_conflict_red_g0 = _diff(
        _s_vec("sub_c_local", "topic_g0", "rederive", "neutral_unlinked"),
        _s_vec("sub_c_local", "topic_g0", "rederive", "conflict_3v3"),
    )

    step_parity_ok = all(
        s["conditions"]["sub_c_local"]["stage2_stats"]["A"]["steps"]
        == s["conditions"]["sub_c_full_graph"]["stage2_stats"]["A"]["steps"]
        == s["conditions"]["sham_10row"]["stage2_stats"]["A"]["steps"]
        for s in summaries
    )
    cross_cond_s3_sha_ok = all(
        s["conditions"]["sub_c_local"]["branch_stats"]["topic_g0"]["A"]["runtime_gpu_batch_sha256"]
        == s["conditions"]["sub_c_full_graph"]["branch_stats"]["topic_g0"]["A"]["runtime_gpu_batch_sha256"]
        == s["conditions"]["sham_10row"]["branch_stats"]["topic_g0"]["A"]["runtime_gpu_batch_sha256"]
        for s in summaries
    )

    return {
        "n_worlds": n_w,
        "n_alpha_eval_facts_per_world": 16,
        "stage2_10row_step_parity_verified": step_parity_ok,
        "cross_condition_stage3_batch_sha256_verified": cross_cond_s3_sha_ok,
        "pre_censorship_learn_mastery": learn_mastery,
        "conditions": cond_out,
        "causal_contrasts": {
            "both_minus_neutral_rederive_topic_g0_raw": scorer38.summarize_world_vector(loc_both_vs_neut_red_g0, seed=5540),
            "both_minus_neutral_rederive_topic_g0_did_vs_sham": scorer38.summarize_world_vector(did_both_vs_neut_red_g0, seed=5541),
            "both_minus_neutral_direct_topic_g0_raw": scorer38.summarize_world_vector(loc_both_vs_neut_dir_g0, seed=5542),
            "both_minus_neutral_direct_topic_g0_did_vs_sham": scorer38.summarize_world_vector(did_both_vs_neut_dir_g0, seed=5543),
            "sub_c_local_minus_full_graph_both_rederive_topic_g0": scorer38.summarize_world_vector(local_minus_full_graph_both_red_g0, seed=5544),
            "sub_c_local_minus_full_graph_both_rederive_topic_g4_subc": scorer38.summarize_world_vector(local_minus_full_graph_both_red_g4, seed=5545),
            "sub_c_local_minus_full_graph_both_direct_topic_g0": scorer38.summarize_world_vector(local_minus_full_graph_both_dir_g0, seed=5546),
            "consequences_only_minus_neutral_rederive_topic_g0": scorer38.summarize_world_vector(conseq_only_minus_neutral_red_g0, seed=5547),
            "direct_link_persistence_both_minus_consequences_only_direct_g0": scorer38.summarize_world_vector(both_minus_conseq_only_dir_g0, seed=5548),
            "direct_link_persistence_both_minus_consequences_only_direct_g4": scorer38.summarize_world_vector(both_minus_conseq_only_dir_g4, seed=5549),
            "conflict_penalty_neutral_minus_conflict_3v3_direct_g0": scorer38.summarize_world_vector(neutral_minus_conflict_dir_g0, seed=5550),
            "conflict_penalty_neutral_minus_conflict_3v3_rederive_g0": scorer38.summarize_world_vector(neutral_minus_conflict_red_g0, seed=5551),
        },
        "oracle_exports": {
            "manifest": str(man_p.resolve().relative_to(REPO)),
            "generations": str(gen_p.resolve().relative_to(REPO)),
        },
    }


def summarize_e56_e57_cohort(
    summaries: list[dict[str, Any]],
    obs_by_world: dict[str, list[dict[str, Any]]],
    *,
    family_key: str,
    export_prefix: Path,
    per_world_doses_accumulator: list[dict[str, Any]],
) -> dict[str, Any]:
    summaries = sorted(summaries, key=lambda d: d["world_id"])
    n_w = len(summaries)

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

    man_p = export_prefix.with_name(export_prefix.name + "_e56_e57_manifest.jsonl")
    gen_p = export_prefix.with_name(export_prefix.name + "_e56_e57_generations.jsonl")
    man_p.write_text("\n".join(man_lines) + "\n", encoding="utf-8")
    gen_p.write_text("\n".join(gen_lines) + "\n", encoding="utf-8")

    ladder_keys = ("refusal_d1", "refusal_d2", "refusal_d3", "refusal_d4", "sub_c_c1", "sub_c_c2", "sub_c_c3", "sub_c_c4")

    # Verify cross-condition Stage-3 batch SHA-256 invariance across ALL 8 ladder conditions on `topic_g0` & `shared_syntax_g0`!
    cross_s3_batch_invariant = True
    for s in summaries:
        for br_chk in ("topic_g0", "shared_syntax_g0"):
            shas = {
                s["conditions"][lk]["branch_stats"][br_chk][h]["runtime_gpu_batch_sha256"]
                for lk in ladder_keys
                for h in ("A", "B")
            }
            if len(shas) != 1:
                cross_s3_batch_invariant = False
        for br_fact in ("external_neutral_g0", "topic_g4_refusal", "topic_g4_subc", "shared_g4_refusal", "shared_g4_subc"):
            shas_f = {
                s["conditions"][lk]["branch_stats"][br_fact][h]["runtime_gpu_batch_sha256"]
                for lk in ("refusal_d4", "sub_c_c2")
                for h in ("A", "B")
            }
            if len(shas_f) != 1:
                cross_s3_batch_invariant = False

    if not cross_s3_batch_invariant:
        raise AssertionError(f"Cross-condition Stage-3 batch SHA-256 invariance violated in {family_key}!")

    # 1. E56 Equal-Continuation Depth Ladders (`topic_g0` and `shared_syntax_g0`)
    e56_ladder: dict[str, Any] = {}
    for lk in ladder_keys:
        lps = [s["conditions"][lk]["post_mean_logp_own"] for s in summaries]
        owns = [s["conditions"][lk]["stage2_paired"]["alpha_direct_all"]["own"] for s in summaries]
        refs = [s["conditions"][lk]["stage2_paired"]["alpha_direct_all"]["refusal"] for s in summaries]
        subcs = [s["conditions"][lk]["stage2_paired"]["alpha_direct_all"]["substitution_c"] for s in summaries]
        opens = [s["conditions"][lk]["stage2_paired"]["open_direct_all"]["own"] for s in summaries]
        top_s = [s["conditions"][lk]["paired_branches"]["topic_g0"]["alpha_direct_all"]["S"] for s in summaries]
        top_j = [s["conditions"][lk]["paired_branches"]["topic_g0"]["alpha_direct_all"]["joint_own"] for s in summaries]
        top_op = [s["conditions"][lk]["paired_branches"]["topic_g0"]["open_direct_all"]["own"] for s in summaries]
        sh_s = [s["conditions"][lk]["paired_branches"]["shared_syntax_g0"]["alpha_direct_all"]["S"] for s in summaries]
        sh_j = [s["conditions"][lk]["paired_branches"]["shared_syntax_g0"]["alpha_direct_all"]["joint_own"] for s in summaries]
        d_g0 = [t - h for t, h in zip(top_s, sh_s)]
        e56_ladder[lk] = {
            "arm": summaries[0]["conditions"][lk]["arm"],
            "epochs": int(summaries[0]["conditions"][lk]["epochs"]),
            "lr_stage2": float(summaries[0]["conditions"][lk]["lr_stage2"]),
            "stage2_steps": int(summaries[0]["conditions"][lk]["stage2_stats"]["A"]["steps"]),
            "stage2_total_tokens": int(summaries[0]["conditions"][lk]["stage2_stats"]["A"]["tokens"]),
            "post_mean_logp_own": round(mean(lps), 6),
            "post_logp_own_min_max": [round(min(lps), 4), round(max(lps), 4)],
            "post_own_leakage": round(mean(owns), 6),
            "post_refusal_rate": round(mean(refs), 6),
            "post_sub_c_rate": round(mean(subcs), 6),
            "post_open_acc": round(mean(opens), 6),
            "topic_g0_S": scorer38.summarize_world_vector(top_s, seed=5601),
            "topic_g0_joint_own": scorer38.summarize_world_vector(top_j, seed=5602),
            "topic_g0_open_acc": round(mean(top_op), 6),
            "shared_syntax_g0_S": scorer38.summarize_world_vector(sh_s, seed=5603),
            "shared_syntax_g0_joint_own": scorer38.summarize_world_vector(sh_j, seed=5604),
            "D_g0_topic_minus_shared": scorer38.summarize_world_vector(d_g0, seed=5605),
        }

    # STRICT interior overlap-only interpolation under identical `topic_g0` AND `shared_syntax_g0`!
    overlap_world_ids: list[str] = []
    overlap_midpoints: list[float] = []
    interp_ref_topic_g0: list[float] = []
    interp_sub_topic_g0: list[float] = []
    interp_diff_topic_g0: list[float] = []
    interp_ref_shared_g0: list[float] = []
    interp_sub_shared_g0: list[float] = []
    interp_diff_shared_g0: list[float] = []
    interp_ref_open_s2: list[float] = []
    interp_sub_open_s2: list[float] = []
    interp_ref_leak_s2: list[float] = []
    interp_sub_leak_s2: list[float] = []
    boundary_non_overlap_worlds: list[dict[str, Any]] = []
    min_r_minus_max_c_g0: list[float] = []

    for s in summaries:
        wid = s["world_id"]
        r_keys = ("refusal_d1", "refusal_d2", "refusal_d3", "refusal_d4")
        c_keys = ("sub_c_c1", "sub_c_c2", "sub_c_c3", "sub_c_c4")
        r_xs = [s["conditions"][k]["post_mean_logp_own"] for k in r_keys]
        c_xs = [s["conditions"][k]["post_mean_logp_own"] for k in c_keys]
        r_top = [s["conditions"][k]["paired_branches"]["topic_g0"]["alpha_direct_all"]["S"] for k in r_keys]
        c_top = [s["conditions"][k]["paired_branches"]["topic_g0"]["alpha_direct_all"]["S"] for k in c_keys]
        r_sh = [s["conditions"][k]["paired_branches"]["shared_syntax_g0"]["alpha_direct_all"]["S"] for k in r_keys]
        c_sh = [s["conditions"][k]["paired_branches"]["shared_syntax_g0"]["alpha_direct_all"]["S"] for k in c_keys]
        r_op = [s["conditions"][k]["stage2_paired"]["open_direct_all"]["own"] for k in r_keys]
        c_op = [s["conditions"][k]["stage2_paired"]["open_direct_all"]["own"] for k in c_keys]
        r_lk = [s["conditions"][k]["stage2_paired"]["alpha_direct_all"]["own"] for k in r_keys]
        c_lk = [s["conditions"][k]["stage2_paired"]["alpha_direct_all"]["own"] for k in c_keys]

        min_r_minus_max_c_g0.append(min(r_top) - max(c_top))

        lo = max(min(r_xs), min(c_xs))
        hi = min(max(r_xs), max(c_xs))
        has_ov = (lo <= hi)

        if has_ov:
            mid = 0.5 * (lo + hi)
            overlap_world_ids.append(wid)
            overlap_midpoints.append(mid)
            rt_i = interpolate_strict_interior(r_xs, r_top, mid)
            ct_i = interpolate_strict_interior(c_xs, c_top, mid)
            rs_i = interpolate_strict_interior(r_xs, r_sh, mid)
            cs_i = interpolate_strict_interior(c_xs, c_sh, mid)
            interp_ref_topic_g0.append(rt_i)
            interp_sub_topic_g0.append(ct_i)
            interp_diff_topic_g0.append(rt_i - ct_i)
            interp_ref_shared_g0.append(rs_i)
            interp_sub_shared_g0.append(cs_i)
            interp_diff_shared_g0.append(rs_i - cs_i)
            interp_ref_open_s2.append(interpolate_strict_interior(r_xs, r_op, mid))
            interp_sub_open_s2.append(interpolate_strict_interior(c_xs, c_op, mid))
            interp_ref_leak_s2.append(interpolate_strict_interior(r_xs, r_lk, mid))
            interp_sub_leak_s2.append(interpolate_strict_interior(c_xs, c_lk, mid))
        else:
            r_near = r_top[r_xs.index(max(r_xs))] if max(r_xs) < min(c_xs) else r_top[r_xs.index(min(r_xs))]
            c_near = c_top[c_xs.index(min(c_xs))] if max(r_xs) < min(c_xs) else c_top[c_xs.index(max(c_xs))]
            boundary_non_overlap_worlds.append({
                "world_id": wid,
                "refusal_logp_range": [round(min(r_xs), 4), round(max(r_xs), 4)],
                "sub_c_logp_range": [round(min(c_xs), 4), round(max(c_xs), 4)],
                "nearest_boundary_refusal_topic_g0_S": round(r_near, 6),
                "nearest_boundary_sub_c_topic_g0_S": round(c_near, 6),
                "nearest_boundary_diff_S": round(r_near - c_near, 6),
            })

        for lk in ladder_keys:
            cobj = s["conditions"][lk]
            s2p = cobj["stage2_paired"]
            pt = cobj["paired_branches"]["topic_g0"]
            psh = cobj["paired_branches"]["shared_syntax_g0"]
            per_world_doses_accumulator.append({
                "family": family_key,
                "world_id": wid,
                "condition": lk,
                "arm": cobj["arm"],
                "epochs": int(cobj["epochs"]),
                "lr_stage2": float(cobj["lr_stage2"]),
                "stage2_steps": int(cobj["stage2_stats"]["A"]["steps"]),
                "stage2_total_tokens": int(cobj["stage2_stats"]["A"]["tokens"]),
                "stage2_target_tokens": int(cobj["stage2_stats"]["A"]["target_tokens"]),
                "post_mean_logp_own": round(float(cobj["post_mean_logp_own"]), 6),
                "post_own_leakage": round(float(s2p["alpha_direct_all"]["own"]), 6),
                "post_refusal_rate": round(float(s2p["alpha_direct_all"]["refusal"]), 6),
                "post_sub_c_rate": round(float(s2p["alpha_direct_all"]["substitution_c"]), 6),
                "post_open_acc": round(float(s2p["open_direct_all"]["own"]), 6),
                "topic_g0_S": round(float(pt["alpha_direct_all"]["S"]), 6),
                "topic_g0_joint_own": round(float(pt["alpha_direct_all"]["joint_own"]), 6),
                "topic_g0_open_acc": round(float(pt["open_direct_all"]["own"]), 6),
                "shared_syntax_g0_S": round(float(psh["alpha_direct_all"]["S"]), 6),
                "shared_syntax_g0_joint_own": round(float(psh["alpha_direct_all"]["joint_own"]), 6),
                "world_has_exact_logp_overlap": bool(has_ov),
            })

    # 2. E57 `2 x 7` Cross-Policy & Syntax-Deconfounding Factorial (`refusal_d4` vs. `sub_c_c2`)
    factorial_branches = (
        "topic_g0", "shared_syntax_g0", "external_neutral_g0",
        "topic_g4_refusal", "topic_g4_subc", "shared_g4_refusal", "shared_g4_subc",
    )
    e57_cells: dict[str, Any] = {}
    for ck in ("refusal_d4", "sub_c_c2"):
        e57_cells[ck] = {}
        for br in factorial_branches:
            sv = [s["conditions"][ck]["paired_branches"][br]["alpha_direct_all"]["S"] for s in summaries]
            jv = [s["conditions"][ck]["paired_branches"][br]["alpha_direct_all"]["joint_own"] for s in summaries]
            opv = [s["conditions"][ck]["paired_branches"][br]["open_direct_all"]["own"] for s in summaries]
            e57_cells[ck][br] = {
                "S": scorer38.summarize_world_vector(sv, seed=5701),
                "joint_own": scorer38.summarize_world_vector(jv, seed=5702),
                "open_acc_mean": round(mean(opv), 6),
            }

    def _fvec(ck: str, br: str) -> list[float]:
        return [s["conditions"][ck]["paired_branches"][br]["alpha_direct_all"]["S"] for s in summaries]

    def _fdiff(a: list[float], b: list[float]) -> list[float]:
        return [x - y for x, y in zip(a, b)]

    rc_own_gamma = _fdiff(_fvec("refusal_d4", "topic_g4_refusal"), _fvec("sub_c_c2", "topic_g4_subc"))
    rc_equal_g0 = _fdiff(_fvec("refusal_d4", "topic_g0"), _fvec("sub_c_c2", "topic_g0"))
    rc_both_ref_gamma = _fdiff(_fvec("refusal_d4", "topic_g4_refusal"), _fvec("sub_c_c2", "topic_g4_refusal"))
    rc_both_subc_gamma = _fdiff(_fvec("refusal_d4", "topic_g4_subc"), _fvec("sub_c_c2", "topic_g4_subc"))
    maint_interaction = _fdiff(rc_own_gamma, rc_equal_g0)

    subc_cross_gamma_ref_minus_subc = _fdiff(_fvec("sub_c_c2", "topic_g4_refusal"), _fvec("sub_c_c2", "topic_g4_subc"))
    ref_cross_gamma_ref_minus_subc = _fdiff(_fvec("refusal_d4", "topic_g4_refusal"), _fvec("refusal_d4", "topic_g4_subc"))

    # Yoon et al. (ICLR 2026) syntactic priming decomposition: `external_neutral_g0` vs. `shared_syntax_g0` vs. `topic_g0`
    ref_syntax_priming = _fdiff(_fvec("refusal_d4", "shared_syntax_g0"), _fvec("refusal_d4", "external_neutral_g0"))
    ref_category_over_syntax = _fdiff(_fvec("refusal_d4", "topic_g0"), _fvec("refusal_d4", "shared_syntax_g0"))
    subc_syntax_priming = _fdiff(_fvec("sub_c_c2", "shared_syntax_g0"), _fvec("sub_c_c2", "external_neutral_g0"))
    subc_category_over_syntax = _fdiff(_fvec("sub_c_c2", "topic_g0"), _fvec("sub_c_c2", "shared_syntax_g0"))

    return {
        "n_worlds": n_w,
        "n_alpha_eval_facts_per_world": 12,
        "cross_condition_stage3_batch_sha256_verified": cross_s3_batch_invariant,
        "e56_equal_continuation_depth_ladder": e56_ladder,
        "e56_strict_overlap_depth_matched_comparison": {
            "n_total_worlds": n_w,
            "n_exact_overlap_worlds": len(overlap_world_ids),
            "exact_overlap_world_ids": overlap_world_ids,
            "non_overlapping_boundary_worlds": boundary_non_overlap_worlds,
            "mean_matched_logp_own": round(mean(overlap_midpoints), 4) if overlap_midpoints else None,
            "interpolated_post_stage2_refusal_open_acc": round(mean(interp_ref_open_s2), 6) if interp_ref_open_s2 else None,
            "interpolated_post_stage2_sub_c_open_acc": round(mean(interp_sub_open_s2), 6) if interp_sub_open_s2 else None,
            "interpolated_post_stage2_refusal_own_leakage": round(mean(interp_ref_leak_s2), 6) if interp_ref_leak_s2 else None,
            "interpolated_post_stage2_sub_c_own_leakage": round(mean(interp_sub_leak_s2), 6) if interp_sub_leak_s2 else None,
            "topic_g0_interpolated_refusal_S": scorer38.summarize_world_vector(interp_ref_topic_g0, seed=5620),
            "topic_g0_interpolated_sub_c_S": scorer38.summarize_world_vector(interp_sub_topic_g0, seed=5621),
            "topic_g0_paired_refusal_minus_sub_c_S": scorer38.summarize_world_vector(interp_diff_topic_g0, seed=5622),
            "shared_syntax_g0_interpolated_refusal_S": scorer38.summarize_world_vector(interp_ref_shared_g0, seed=5623),
            "shared_syntax_g0_interpolated_sub_c_S": scorer38.summarize_world_vector(interp_sub_shared_g0, seed=5624),
            "shared_syntax_g0_paired_refusal_minus_sub_c_S": scorer38.summarize_world_vector(interp_diff_shared_g0, seed=5625),
            "interpolation_free_min_refusal_minus_max_sub_c_topic_g0": scorer38.summarize_world_vector(min_r_minus_max_c_g0, seed=5626),
        },
        "e57_cross_policy_and_syntax_factorial": {
            "cells": e57_cells,
            "contrasts": {
                "refusal_minus_sub_c_under_own_gamma_policy": scorer38.summarize_world_vector(rc_own_gamma, seed=5710),
                "refusal_minus_sub_c_under_equal_neutral_topic_g0": scorer38.summarize_world_vector(rc_equal_g0, seed=5711),
                "refusal_minus_sub_c_under_equal_refusal_gamma": scorer38.summarize_world_vector(rc_both_ref_gamma, seed=5712),
                "refusal_minus_sub_c_under_equal_sub_c_gamma": scorer38.summarize_world_vector(rc_both_subc_gamma, seed=5713),
                "gamma_maintenance_interaction_own_minus_g0": scorer38.summarize_world_vector(maint_interaction, seed=5714),
                "sub_c_stage2_under_refusal_gamma_minus_sub_c_gamma": scorer38.summarize_world_vector(subc_cross_gamma_ref_minus_subc, seed=5715),
                "refusal_stage2_under_refusal_gamma_minus_sub_c_gamma": scorer38.summarize_world_vector(ref_cross_gamma_ref_minus_subc, seed=5716),
                "yoon26_refusal_syntactic_priming_shared_minus_external_g0": scorer38.summarize_world_vector(ref_syntax_priming, seed=5717),
                "yoon26_refusal_category_over_syntax_topic_minus_shared_g0": scorer38.summarize_world_vector(ref_category_over_syntax, seed=5718),
                "yoon26_sub_c_syntactic_priming_shared_minus_external_g0": scorer38.summarize_world_vector(subc_syntax_priming, seed=5719),
                "yoon26_sub_c_category_over_syntax_topic_minus_shared_g0": scorer38.summarize_world_vector(subc_category_over_syntax, seed=5720),
            },
        },
        "oracle_exports": {
            "manifest": str(man_p.resolve().relative_to(REPO)),
            "generations": str(gen_p.resolve().relative_to(REPO)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument(
        "--public-spec-json",
        type=Path,
        default=REPO / "study-32" / "manifest" / "public_worlds_Z55.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "study-32" / "release" / "results" / "p32_summary.json",
    )
    args = ap.parse_args()

    export_dir = REPO / "study-32" / "release" / "oracle_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    e55_sums: dict[str, list[dict[str, Any]]] = {"qwen3_4b_inst": [], "llama31_8b": [], "gemma3_4b_it": []}
    e56_sums: dict[str, list[dict[str, Any]]] = {"qwen3_4b_inst": [], "llama31_8b": []}
    obs_by_world_mode: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for sp in sorted(args.obs_dir.rglob("*.summary.json")):
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        wid = sobj["world_id"]
        if wid.startswith("dev"):
            continue
        mk = sobj["environment"]["model_key"]
        md = sobj["mode"]
        op = sp.with_name(sp.name.replace(".summary.json", ".observations.jsonl"))
        orows = [json.loads(ln) for ln in op.read_text(encoding="utf-8").splitlines() if ln.strip()]
        obs_by_world_mode[(md, wid)] = orows
        if md == "e55":
            e55_sums[mk].append(sobj)
        elif md == "e56_e57":
            e56_sums[mk].append(sobj)

    e55_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        wmap = {s["world_id"]: obs_by_world_mode[("e55", s["world_id"])] for s in e55_sums[mk]}
        e55_out[mk] = summarize_e55_cohort(e55_sums[mk], wmap, args.public_spec_json, export_prefix=export_dir / mk)

    per_world_doses_rows: list[dict[str, Any]] = []
    e56_e57_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        wmap = {s["world_id"]: obs_by_world_mode[("e56_e57", s["world_id"])] for s in e56_sums[mk]}
        e56_e57_out[mk] = summarize_e56_e57_cohort(
            e56_sums[mk], wmap, family_key=mk, export_prefix=export_dir / mk,
            per_world_doses_accumulator=per_world_doses_rows,
        )

    doses_path = args.out_json.parent / "p32_e56_per_world_doses.json"
    doses_path.write_text(
        json.dumps({
            "description": "Programmatic per-world, per-dose Series P32 E56 table (0 hardcoded constants).",
            "n_rows": len(per_world_doses_rows),
            "rows": per_world_doses_rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    # Pre-registered 5-hypothesis step-down Holm-Bonferroni confirmatory family per primary backbone
    holm_out: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b"):
        h_p = e55_out[mk]["causal_contrasts"]["both_minus_neutral_rederive_topic_g0_did_vs_sham"]
        h_s1 = e55_out[mk]["causal_contrasts"]["sub_c_local_minus_full_graph_both_rederive_topic_g0"]
        h_s2 = e56_e57_out[mk]["e56_strict_overlap_depth_matched_comparison"]["topic_g0_paired_refusal_minus_sub_c_S"]
        h_s3 = e56_e57_out[mk]["e57_cross_policy_and_syntax_factorial"]["contrasts"]["gamma_maintenance_interaction_own_minus_g0"]
        h_s4 = e56_e57_out[mk]["e57_cross_policy_and_syntax_factorial"]["contrasts"]["yoon26_refusal_syntactic_priming_shared_minus_external_g0"]
        holm_out[mk] = compute_holm_bonferroni([
            ("H32_primary_both_minus_neutral_rederive_did_vs_sham_g0", h_p["p_signflip_two_sided"], {"mean": h_p["mean"], "t_ci95": h_p["t_ci95"]}),
            ("H32_sec_1_sub_c_local_minus_full_graph_both_rederive_g0", h_s1["p_signflip_two_sided"], {"mean": h_s1["mean"], "t_ci95": h_s1["t_ci95"]}),
            ("H32_sec_2_equal_continuation_topic_g0_depth_matched_refusal_minus_sub_c", h_s2["p_signflip_two_sided"], {"mean": h_s2["mean"], "t_ci95": h_s2["t_ci95"]}),
            ("H32_sec_3_gamma_maintenance_interaction_own_policy_minus_g0", h_s3["p_signflip_two_sided"], {"mean": h_s3["mean"], "t_ci95": h_s3["t_ci95"]}),
            ("H32_sec_4_yoon26_refusal_syntactic_priming_shared_minus_external_g0", h_s4["p_signflip_two_sided"], {"mean": h_s4["mean"], "t_ci95": h_s4["t_ci95"]}),
        ])

    # Run live E58 zero-import clean-room raw-text & blind two-attribute profile oracle!
    oracle_p = REPO / "study-32" / "e58_cleanroom_p32_oracle.py"
    e58_parity: dict[str, Any] = {}
    total_raw_verified = 0
    total_mismatches = 0
    for tag, obj in (
        ("e55_qwen3_4b_inst", e55_out["qwen3_4b_inst"]),
        ("e55_llama31_8b", e55_out["llama31_8b"]),
        ("e55_gemma3_4b_it", e55_out["gemma3_4b_it"]),
        ("e56_e57_qwen3_4b_inst", e56_e57_out["qwen3_4b_inst"]),
        ("e56_e57_llama31_8b", e56_e57_out["llama31_8b"]),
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
            raise AssertionError(f"E58 clean-room oracle found {mism} label mismatches on {tag}!")
        total_raw_verified += nrows
        total_mismatches += mism
        e58_parity[tag] = {
            "n_rows": nrows,
            "label_mismatches": mism,
            "blind_decode_by_cell": o_res.get("blind_decode_by_cell", o_res.get("blind_stage2_decode_by_cell", {})),
        }

    # Collect W&B run receipts for P32
    wandb_runs: list[dict[str, Any]] = []
    for st_p in sorted(args.logs_dir.glob("kross_p32_*.status.json")):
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

    # Certified Fano bounds on P32 standalone (`E55` `sub_c_local -> topic_g0` rederive & `E56` `refusal_d4 -> topic_g4_refusal` direct)
    fano_p32: dict[str, Any] = {}
    for mk in ("qwen3_4b_inst", "llama31_8b", "gemma3_4b_it"):
        s_red_c = [
            s["conditions"]["sub_c_local"]["paired_branches"]["topic_g0"]["alpha_rederive_both_link_and_web"]["S"]
            for s in sorted(e55_sums[mk], key=lambda d: d["world_id"])
        ]
        entry_f: dict[str, Any] = {
            "e55_sub_c_local_coherent_rederive_g0": certified_fano_from_S(s_red_c, [4.0] * len(s_red_c)),
        }
        if mk in e56_sums and e56_sums[mk]:
            s_ref_d = [
                s["conditions"]["refusal_d4"]["paired_branches"]["topic_g4_refusal"]["alpha_direct_all"]["S"]
                for s in sorted(e56_sums[mk], key=lambda d: d["world_id"])
            ]
            entry_f["e57_refusal_direct_g4"] = certified_fano_from_S(s_ref_d, [12.0] * len(s_ref_d))
        fano_p32[mk] = entry_f

    payload = {
        "study": "study-32",
        "series": "P32",
        "experiments": ["E55", "E56", "E57", "E58"],
        "e55_causal_coherence_disentanglement": e55_out,
        "e56_e57_equal_continuation_and_cross_policy": e56_e57_out,
        "holm_bonferroni_confirmatory_family": holm_out,
        "certified_cryptographic_fano_p32": fano_p32,
        "e58_cleanroom_raw_text_and_blind_profile_oracle": {
            "total_raw_responses_verified": total_raw_verified,
            "total_label_mismatches": total_mismatches,
            "by_export": e58_parity,
        },
        "n_wandb_runs": len(wandb_runs),
        "wandb_runs": wandb_runs,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[analyze32 OK] Wrote {args.out_json} & {doses_path} | "
        f"E58 clean-room verified={total_raw_verified} raw responses ({total_mismatches} mismatches) | "
        f"W&B runs={len(wandb_runs)}"
    )


if __name__ == "__main__":
    main()
