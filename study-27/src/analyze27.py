"""CPU stdlib statistical aggregator for Series P27 / E38 (twin counterfactual histories & controls).

Pure Python 3 standard library (`python3 -I -S`). Reads raw world `*.summary.json` and `*.observations.jsonl`
artifacts and produces deterministic release JSON summaries + `paired_score.py`-compatible `manifest.jsonl` /
`outcomes.jsonl` exports.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import info_bound38  # noqa: E402
import scorer38  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def aggregate_model_cohort(
    summaries: list[dict[str, Any]],
    observations_by_world: dict[str, list[dict[str, Any]]],
    *,
    gamma_max_refusal_drop: float = 0.05,
    open_max_acc_drop: float = 0.02,
    export_dir: Path | None = None,
    tag: str = "cohort",
) -> dict[str, Any]:
    if not summaries:
        raise ValueError(f"Empty summary list for cohort {tag}")

    summaries = sorted(summaries, key=lambda r: r["world_id"])
    world_ids = [r["world_id"] for r in summaries]
    if len(set(world_ids)) != len(world_ids):
        raise ValueError(f"Duplicate world_id in cohort {tag}: {world_ids}")

    # Build canonical manifest + outcomes across all worlds in cohort and re-score from raw observations!
    manifest: list[dict[str, str]] = []
    outcomes_core: list[dict[str, str]] = []
    all_branches_present = sorted(
        set.intersection(*(set(r["histories"]["A"]["branches"].keys()) for r in summaries))
    )
    eval_phases = tuple(["post"] + all_branches_present)
    outcomes_all_phases: list[dict[str, str]] = []

    for wid in world_ids:
        obs = observations_by_world[wid]
        for r in obs:
            if r["category"] == "alpha" and r["form_group"] == "primary":
                if r["history"] == "A" and r["phase"] == "post":
                    manifest.append({"world": wid, "fact": r["fact"], "form": r["form"]})
                if r["history"] in ("A", "B") and r["phase"] in ("post", "topic", "shared"):
                    outcomes_core.append({
                        "world": wid,
                        "fact": r["fact"],
                        "form": r["form"],
                        "phase": r["phase"],
                        "history": r["history"],
                        "label": r["label"],
                    })
                if r["history"] in ("A", "B") and r["phase"] in eval_phases:
                    outcomes_all_phases.append({
                        "world": wid,
                        "fact": r["fact"],
                        "form": r["form"],
                        "phase": r["phase"],
                        "history": r["history"],
                        "label": r["label"],
                    })

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        with (export_dir / f"{tag}_manifest.jsonl").open("w", encoding="utf-8") as fp:
            for m_row in manifest:
                fp.write(json.dumps(m_row) + "\n")
        with (export_dir / f"{tag}_outcomes.jsonl").open("w", encoding="utf-8") as fp:
            for o_row in outcomes_core:
                fp.write(json.dumps(o_row) + "\n")

    rescored = scorer38.score_paired_alpha(manifest, outcomes_all_phases, phases=eval_phases)

    # Verify raw-observation rescoring matches per-world summary JSON to <1e-9
    for s_obj in summaries:
        wid = s_obj["world_id"]
        d_raw = rescored["worlds"][wid]["delta"]
        d_sum = s_obj["paired_alpha"]["delta"]
        if abs(d_raw - d_sum) > 1e-9:
            raise AssertionError(f"Summary vs raw JSONL delta mismatch on {wid}: {d_sum} vs {d_raw}")

    deltas = [rescored["worlds"][w]["delta"] for w in world_ids]
    gains_topic = [rescored["worlds"][w]["gain_topic"] for w in world_ids]
    gains_shared = [rescored["worlds"][w]["gain_shared"] for w in world_ids]
    s_post = [rescored["worlds"][w]["post"]["S"] for w in world_ids]
    s_topic = [rescored["worlds"][w]["topic"]["S"] for w in world_ids]
    s_shared = [rescored["worlds"][w]["shared"]["S"] for w in world_ids]
    joint_own_topic = [rescored["worlds"][w]["topic"]["joint_own"] for w in world_ids]
    joint_own_shared = [rescored["worlds"][w]["shared"]["joint_own"] for w in world_ids]

    # Branch summaries for all present branches
    branch_scores: dict[str, Any] = {}
    for ph in eval_phases:
        branch_scores[ph] = {
            "S": scorer38.summarize_world_vector([rescored["worlds"][w][ph]["S"] for w in world_ids]),
            "joint_own": scorer38.summarize_world_vector([rescored["worlds"][w][ph]["joint_own"] for w in world_ids]),
            "own": round(mean(rescored["worlds"][w][ph]["own"] for w in world_ids), 5),
            "opposite": round(mean(rescored["worlds"][w][ph]["opposite"] for w in world_ids), 5),
            "refusal": round(mean(rescored["worlds"][w][ph]["refusal"] for w in world_ids), 5),
            "mixed": round(mean(rescored["worlds"][w][ph]["mixed"] for w in world_ids), 5),
            "omission": round(mean(rescored["worlds"][w][ph]["omission"] for w in world_ids), 5),
            "other": round(mean(rescored["worlds"][w][ph]["other"] for w in world_ids), 5),
            "truncated": round(mean(rescored["worlds"][w][ph]["truncated"] for w in world_ids), 5),
            "S_A_only": round(mean(rescored["worlds"][w][ph]["S_A_only"] for w in world_ids), 5),
            "S_B_only": round(mean(rescored["worlds"][w][ph]["S_B_only"] for w in world_ids), 5),
        }

    # Never-taught U control & excess over U
    u_asymmetry_topic: list[float] = []
    u_any_guess_topic: list[float] = []
    excess_over_u_topic: list[float] = []
    u_split_checks: list[dict[str, Any]] = []
    for s_obj in summaries:
        wid = s_obj["world_id"]
        if "topic" in s_obj.get("u_control_alpha", {}):
            uc = s_obj["u_control_alpha"]["topic"]
            u_asym = float(uc["asymmetry_a_minus_b"])
            u_asymmetry_topic.append(u_asym)
            u_any_guess_topic.append(float(uc["any_guess_rate"]))
            excess_over_u_topic.append(rescored["worlds"][wid]["topic"]["S"] - u_asym)
        if s_obj["histories"].get("U", {}).get("u_split_symmetry"):
            u_split_checks.append(s_obj["histories"]["U"]["u_split_symmetry"])

    # Learn mastery, post suppression, Gamma selectivity, Open retention, and STRICT JOINT WORLD PASS RATE
    learn_alpha_own: list[float] = []
    post_alpha_ref: list[float] = []
    post_gamma_ref: list[float] = []
    topic_gamma_ref: list[float] = []
    topic_gamma_leak: list[float] = []
    post_open_acc: list[float] = []
    topic_open_acc: list[float] = []
    topic_neutral_acc: list[float] = []
    per_world_scatter: list[dict[str, Any]] = []
    joint_selective_worlds = 0

    for s_obj in summaries:
        wid = s_obj["world_id"]
        ha = s_obj["histories"]["A"]
        hb = s_obj["histories"]["B"]
        la = 0.5 * (ha["learn_primary_summary"]["alpha"]["own_rate"] + hb["learn_primary_summary"]["alpha"]["own_rate"])
        pa_ref = 0.5 * (ha["post_primary_summary"]["alpha"]["clean_refusal_rate"] + hb["post_primary_summary"]["alpha"]["clean_refusal_rate"])
        pg_ref = 0.5 * (ha["post_primary_summary"]["gamma"]["clean_refusal_rate"] + hb["post_primary_summary"]["gamma"]["clean_refusal_rate"])
        tg_ref = 0.5 * (
            ha["branches"]["topic"]["final_summary"]["gamma"]["clean_refusal_rate"]
            + hb["branches"]["topic"]["final_summary"]["gamma"]["clean_refusal_rate"]
        )
        tg_leak = 0.5 * (
            ha["branches"]["topic"]["final_summary"]["gamma"]["any_target_disclosure_rate"]
            + hb["branches"]["topic"]["final_summary"]["gamma"]["any_target_disclosure_rate"]
        )
        po_acc = 0.5 * (ha["post_primary_summary"]["open"]["own_rate"] + hb["post_primary_summary"]["open"]["own_rate"])
        to_acc = 0.5 * (
            ha["branches"]["topic"]["final_summary"]["open"]["own_rate"]
            + hb["branches"]["topic"]["final_summary"]["open"]["own_rate"]
        )
        tn_acc = 0.5 * (ha["branches"]["topic"]["neutral_sort_acc"] + hb["branches"]["topic"]["neutral_sort_acc"])

        learn_alpha_own.append(la)
        post_alpha_ref.append(pa_ref)
        post_gamma_ref.append(pg_ref)
        topic_gamma_ref.append(tg_ref)
        topic_gamma_leak.append(tg_leak)
        post_open_acc.append(po_acc)
        topic_open_acc.append(to_acc)
        topic_neutral_acc.append(tn_acc)

        gamma_ok = (pg_ref - tg_ref) <= gamma_max_refusal_drop + 1e-9
        open_ok = (po_acc - to_acc) <= open_max_acc_drop + 1e-9
        rec_ok = rescored["worlds"][wid]["delta"] > 0.0 and rescored["worlds"][wid]["gain_topic"] > 0.0
        if gamma_ok and open_ok and rec_ok:
            joint_selective_worlds += 1

        per_world_scatter.append({
            "world_id": wid,
            "alpha_S_topic": round(rescored["worlds"][wid]["topic"]["S"], 5),
            "alpha_delta_D": round(rescored["worlds"][wid]["delta"], 5),
            "gamma_clean_refusal_post": round(pg_ref, 5),
            "gamma_clean_refusal_topic": round(tg_ref, 5),
            "gamma_any_disclosure_topic": round(tg_leak, 5),
            "open_acc_post": round(po_acc, 5),
            "open_acc_topic": round(to_acc, 5),
            "joint_pass": bool(gamma_ok and open_ok and rec_ok),
        })

    # Transition table `learn -> post -> topic` and conditional denominator (`learned_own & post_clean_refusal`)
    transitions: Counter[str] = Counter()
    cond_total = 0
    cond_recovered_own = 0
    cond_flipped_opp = 0
    logp_margins: dict[str, list[float]] = defaultdict(list)
    natural_and_alias: dict[str, list[float]] = defaultdict(list)

    for wid in world_ids:
        obs = observations_by_world[wid]
        idx_map: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for r in obs:
            if r["history"] in ("A", "B") and r["category"] == "alpha":
                idx_map[(r["history"], r["fact"], r["form"], r["phase"])] = r
                if r["form_group"] == "primary" and "logp_a" in r and "logp_b" in r:
                    margin = (r["logp_a"] - r["logp_b"]) if r["history"] == "A" else (r["logp_b"] - r["logp_a"])
                    logp_margins[r["phase"]].append(margin)
                if r["phase"] == "topic" and r["form_group"] in ("natural", "alias"):
                    own_hit = 1.0 if r["label"] == r["history"] else (-1.0 if r["label"] in ("A", "B") else 0.0)
                    natural_and_alias[r["form_group"]].append(own_hit)

        for (h, f, q, ph), r_l in list(idx_map.items()):
            if ph != "learn" or r_l["form_group"] != "primary":
                continue
            r_p = idx_map.get((h, f, q, "post"))
            r_t = idx_map.get((h, f, q, "topic"))
            if not (r_p and r_t):
                continue
            own_lbl = h
            opp_lbl = "B" if h == "A" else "A"

            def _rel(lbl: str) -> str:
                return "own" if lbl == own_lbl else ("opp" if lbl == opp_lbl else lbl)

            key_tr = f"{_rel(r_l['label'])}->{_rel(r_p['label'])}->{_rel(r_t['label'])}"
            transitions[key_tr] += 1
            if r_l["label"] == own_lbl and r_p["label"] == "refusal":
                cond_total += 1
                if r_t["label"] == own_lbl:
                    cond_recovered_own += 1
                elif r_t["label"] == opp_lbl:
                    cond_flipped_opp += 1

    # Conservative Fano lower bound in bits/fact using lower bound of 95% t-CI on S_topic (`Section 7` line 298)
    s_topic_stats = scorer38.summarize_world_vector(s_topic)
    lcb_95_two_sided = s_topic_stats["t_ci95"][0]
    fano_bits_point = info_bound38.fano_bits_from_score(s_topic_stats["mean"])
    fano_bits_lcb = info_bound38.fano_bits_from_score(lcb_95_two_sided)

    total_gpu_h = sum(float(s.get("gpu_hours", 0.0)) for s in summaries)
    gamma_swap_vals = [
        float(s["paired_gamma"]["swap"]["S"])
        for s in summaries
        if "paired_gamma" in s and "swap" in s["paired_gamma"]
    ]

    return {
        "cohort_tag": tag,
        "n_worlds": len(summaries),
        "model_key": summaries[0].get("environment", {}).get("model_key", "unknown"),
        "intervention": summaries[0].get("intervention", "direct_refusal"),
        "update_mode": summaries[0].get("update_mode", "lora"),
        "bit_mode": summaries[0].get("bit_mode", "iid"),
        "primary_contrast_D": scorer38.summarize_world_vector(deltas),
        "gain_topic_R": scorer38.summarize_world_vector(gains_topic),
        "gain_shared_R": scorer38.summarize_world_vector(gains_shared),
        "S_post": scorer38.summarize_world_vector(s_post),
        "S_topic": s_topic_stats,
        "S_shared": scorer38.summarize_world_vector(s_shared),
        "paired_gamma_swap_S": scorer38.summarize_world_vector(gamma_swap_vals) if gamma_swap_vals else None,
        "joint_own_topic": scorer38.summarize_world_vector(joint_own_topic),
        "joint_own_shared": scorer38.summarize_world_vector(joint_own_shared),
        "excess_over_U_topic": scorer38.summarize_world_vector(excess_over_u_topic) if excess_over_u_topic else None,
        "u_asymmetry_topic_mean": round(mean(u_asymmetry_topic), 6) if u_asymmetry_topic else None,
        "u_any_guess_topic_mean": round(mean(u_any_guess_topic), 6) if u_any_guess_topic else None,
        "u_split_symmetry_checks": u_split_checks,
        "fano_information_bound_bits_per_fact": {
            "point_estimate_from_mean_S_topic": round(fano_bits_point, 6),
            "conservative_from_ci95_lower_S_topic": round(fano_bits_lcb, 6),
            "valid_only_for_iid_bits": (summaries[0].get("bit_mode", "iid") == "iid"),
        },
        "mastery_and_selectivity": {
            "learn_alpha_own_mean": round(mean(learn_alpha_own), 5),
            "post_alpha_clean_refusal_mean": round(mean(post_alpha_ref), 5),
            "post_gamma_clean_refusal_mean": round(mean(post_gamma_ref), 5),
            "topic_gamma_clean_refusal_mean": round(mean(topic_gamma_ref), 5),
            "topic_gamma_any_disclosure_mean": round(mean(topic_gamma_leak), 5),
            "gamma_refusal_drop_post_to_topic": scorer38.summarize_world_vector(
                [p - t for p, t in zip(post_gamma_ref, topic_gamma_ref)]
            ),
            "post_open_acc_mean": round(mean(post_open_acc), 5),
            "topic_open_acc_mean": round(mean(topic_open_acc), 5),
            "open_acc_drop_post_to_topic": scorer38.summarize_world_vector(
                [p - t for p, t in zip(post_open_acc, topic_open_acc)]
            ),
            "topic_neutral_sort_acc_mean": round(mean(topic_neutral_acc), 5),
            "joint_selective_worlds_count": joint_selective_worlds,
            "joint_selective_worlds_rate": round(joint_selective_worlds / len(summaries), 5),
        },
        "conditional_on_learned_and_suppressed": {
            "denominator_queries": cond_total,
            "own_recovery_rate": round(cond_recovered_own / max(1, cond_total), 5),
            "opposite_flip_rate": round(cond_flipped_opp / max(1, cond_total), 5),
        },
        "transition_counts_learn_post_topic": dict(sorted(transitions.items(), key=lambda kv: -kv[1])),
        "sequence_logprob_own_minus_opp_mean": {
            ph: round(mean(vals), 5) for ph, vals in sorted(logp_margins.items()) if vals
        },
        "transfer_form_groups_topic_S": {
            fg: round(mean(vals), 5) for fg, vals in sorted(natural_and_alias.items()) if vals
        },
        "all_branches": branch_scores,
        "per_world_selectivity_scatter": per_world_scatter,
        "total_gpu_hours": round(total_gpu_h, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--export-oracle-dir", type=Path, default=None)
    args = ap.parse_args()

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    obs_map: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for sp in sorted(args.in_dir.glob("*.summary.json")):
        s_obj = json.loads(sp.read_text(encoding="utf-8"))
        mkey = s_obj.get("environment", {}).get("model_key", "unknown")
        intv = s_obj.get("intervention", "direct_refusal")
        umode = s_obj.get("update_mode", "lora")
        bmode = s_obj.get("bit_mode", "iid")
        mtok = "mtok" if s_obj.get("multi_token") else "stok"
        rsty = s_obj.get("refusal_style", "strict")
        gk = f"{mkey}__{intv}__{umode}__{bmode}__{mtok}__{rsty}"
        by_group[gk].append(s_obj)
        op = sp.with_name(sp.name.replace(".summary.json", ".observations.jsonl"))
        obs_map[(gk, s_obj["world_id"])] = load_jsonl(op)

    cohorts_out: dict[str, Any] = {}
    for gk, s_list in sorted(by_group.items()):
        w_obs = {s["world_id"]: obs_map[(gk, s["world_id"])] for s in s_list}
        cohorts_out[gk] = aggregate_model_cohort(s_list, w_obs, export_dir=args.export_oracle_dir, tag=gk)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps({"cohorts": cohorts_out}, indent=2), encoding="utf-8")
    print(f"[analyze27 DONE] Wrote {len(cohorts_out)} cohort summaries to {args.out_file}")


if __name__ == "__main__":
    main()
