#!/usr/bin/env python3
"""Confirmatory Pure-Stdlib Statistical Analyzer for Series P35 (`E67`, `E68`, `E69`, `E70`).

Pure Python 3 standard library (`python3 -I -S`). Produces:
  - `study-35/release/results/p35_summary.json`
  - `study-35/release/results/p35_stage3_budget_and_loss_ledger.json`
  - `study-35/release/results/p35_per_fact_6form_ledger.csv`
  - `study-35/release/oracle_exports/*_{generations,blind_diag_inputs,blind_locked_preds,prefix_clamping}.json*`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil
from statistics import mean, stdev
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
S35_DIR = HERE.parent
REPO = HERE.parents[1]
for p in (HERE, S35_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e70_cleanroom_p35_oracle as e70  # noqa: E402
import world67_natural as w67  # noqa: E402


def student_t_cdf_exact(t_val: float, df: int) -> float:
    assert df >= 1
    if t_val == 0.0:
        return 0.5
    if math.isinf(t_val):
        return 1.0 if t_val > 0 else 0.0
    theta = math.atan(t_val / math.sqrt(float(df)))
    s = math.sin(theta)
    c = math.cos(theta)
    c2 = c * c
    if df % 2 == 1:
        k = (df - 1) // 2
        acc = 0.0
        term = 1.0
        for j in range(k):
            if j > 0:
                term *= (2.0 * j) / (2.0 * j + 1.0) * c2
            acc += term
        val = 0.5 + (theta + (s * c * acc if k > 0 else 0.0)) / math.pi
    else:
        k = df // 2
        acc = 0.0
        term = 1.0
        for j in range(k):
            if j > 0:
                term *= (2.0 * j - 1.0) / (2.0 * j) * c2
            acc += term
        val = 0.5 + 0.5 * s * acc
    return max(0.0, min(1.0, val))


def student_t_quantile(p: float, df: int) -> float:
    lo, hi = 0.0, 64.0
    while student_t_cdf_exact(hi, df) < p:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if student_t_cdf_exact(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_signflip_two_sided(xs: list[float]) -> float:
    n = len(xs)
    assert 1 <= n <= 20
    obs = abs(sum(xs))
    total = 1 << n
    exceed = 0
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        if abs(sum(x * b for x, b in zip(xs, bits))) >= obs - 1e-11:
            exceed += 1
    return exceed / float(total)


def world_summary_stats(xs: list[float]) -> dict[str, Any]:
    n = len(xs)
    assert n >= 1
    m = mean(xs)
    if n == 1:
        return {"n": 1, "mean": round(m, 6), "sd": 0.0, "t_ci95": [round(m, 6), round(m, 6)], "pos_worlds": int(xs[0] > 0), "per_world": [round(x, 6) for x in xs]}
    sd = stdev(xs)
    se = sd / math.sqrt(float(n))
    tq = student_t_quantile(0.975, n - 1)
    p2 = exact_signflip_two_sided(xs) if n <= 20 else 1.0
    return {
        "n": n,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "t_ci95": [round(m - tq * se, 6), round(m + tq * se, 6)],
        "signflip_p_two_sided": p2,
        "pos_worlds": sum(1 for x in xs if x > 1e-12),
        "zero_worlds": sum(1 for x in xs if abs(x) <= 1e-12),
        "neg_worlds": sum(1 for x in xs if x < -1e-12),
        "per_world": [round(x, 6) for x in xs],
    }


def schuirmann_tost(xs: list[float], delta_eq: float = 0.15) -> dict[str, Any]:
    n = len(xs)
    m = mean(xs)
    if n < 2:
        return {"n": n, "mean": round(m, 6), "delta_eq": delta_eq, "tost_p": 1.0, "equivalent_at_0p05": False}
    sd = stdev(xs)
    if sd < 1e-12:
        eq = abs(m) < delta_eq - 1e-12
        p_tost = 0.0 if eq else 1.0
        return {"n": n, "mean": round(m, 6), "sd": 0.0, "delta_eq": delta_eq, "tost_p": p_tost, "equivalent_at_0p05": eq}
    se = sd / math.sqrt(float(n))
    t_lower = (m - (-delta_eq)) / se
    t_upper = (delta_eq - m) / se
    p_lower = 1.0 - student_t_cdf_exact(t_lower, n - 1)
    p_upper = 1.0 - student_t_cdf_exact(t_upper, n - 1)
    p_tost = max(p_lower, p_upper)
    tq90 = student_t_quantile(0.95, n - 1)
    return {
        "n": n,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "delta_eq": delta_eq,
        "ci90": [round(m - tq90 * se, 6), round(m + tq90 * se, 6)],
        "tost_p": p_tost,
        "equivalent_at_0p05": bool(p_tost < 0.05),
    }


def holm_bonferroni(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m = len(tests)
    indexed = sorted(enumerate(tests), key=lambda x: x[1]["raw_p_unrounded"])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_i, item) in enumerate(indexed):
        p_adj = min(1.0, item["raw_p_unrounded"] * float(m - rank))
        running_max = max(running_max, p_adj)
        adj[orig_i] = running_max
    out = []
    for i, item in enumerate(tests):
        out.append({
            **item,
            "holm_adjusted_p_unrounded": adj[i],
            "holm_adjusted_p": round(adj[i], 6),
            "reject_fwer_0p05": bool(adj[i] < 0.05),
        })
    return out


def score_blind_world(manifest: dict[str, Any], locked_preds: dict[str, Any]) -> dict[str, Any]:
    """Unlock and score `E67` prospective blind predictions AFTER verifying `pre_stage3_lock_utc <= stage3_start_utc`."""
    sec = manifest["secret_bundle"]
    wid = manifest["world_id"]
    salt = sec["blind_uid_salt_hex"]
    slot_perms = sec["blind_slot_perms_by_quartet"]
    cand_perms = sec["blind_cand_perms_by_quartet"]

    if locked_preds["predictions_sha256"] != manifest["e67_blind_lock"]["pre_stage3_locked_predictions_sha256"]:
        raise AssertionError(f"Blind SHA-256 mismatch on {wid}!")
    if locked_preds["pre_stage3_lock_utc"] > locked_preds["stage3_start_utc"]:
        raise AssertionError(f"Temporal lock violation on {wid}!")

    ents_by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in manifest["entities"]:
        if e["quartet_id"]:
            ents_by_q[e["quartet_id"]].append(e)
    for q in ents_by_q:
        ents_by_q[q].sort(key=lambda x: x["slot_in_quartet"])

    # Compute true `anon_slot -> anon_cand` bijection for each quartet!
    # Recall in `runner67_gpu.py`:
    #   orig_cands4[s] = alpha_nat[s].target (for nat/unk) or alpha_syn[s].true_target (for syn) -> i.e. `ents_by_q[qid][s]["true_target"]`!
    #   shuffled_cands4[c_anon] = orig_cands4[cand_perm[c_anon]]
    #   anon_slot `a_s` corresponds to `orig_s = slot_perm[a_s]`, whose true target is `orig_cands4[orig_s]`.
    #   Therefore `true_c_anon` for `anon_slot = a_s` is the unique `c_anon` with `cand_perm[c_anon] == slot_perm[a_s]`!
    out_by_group_mode: dict[str, dict[str, Any]] = {}
    for qid, q_ents in sorted(ents_by_q.items()):
        grp = q_ents[0]["group"]
        sp = slot_perms[qid]
        cp = cand_perms[qid]
        inv_cp = {orig_c: c_anon for c_anon, orig_c in enumerate(cp)}
        true_perm = [inv_cp[sp[a_s]] for a_s in range(4)]
        opaque_uid = hashlib.sha256(f"{salt}|{wid}|{qid}".encode("ascii")).hexdigest()[:16]

        for pmode in ("c_profile", "neutral_profile"):
            key = f"{opaque_uid}|{pmode}"
            pred = locked_preds["predictions"][key]
            h_perm = pred["hungarian_perm"]
            exact_4of4 = int(h_perm is not None and list(h_perm) == true_perm)
            slot_hits = sum(1 for a_s in range(4) if h_perm is not None and h_perm[a_s] == true_perm[a_s])

            # 6 unordered pairs debiased symmetric pairwise hits
            pair_hits = 0
            for r1 in range(4):
                for r2 in range(r1 + 1, 4):
                    c1 = true_perm[r1]
                    c2 = true_perm[r2]
                    val = float(pred["pairwise_symmetric_margins"][f"{r1},{r2}:{c1},{c2}"])
                    if val > 1e-9:
                        pair_hits += 1

            # Single-slot K=12 top-1 hits (`c_anon in 0..3` matches `true_perm[a_s]`)
            k12_hits = sum(1 for a_s in range(4) if pred["single_slot_top1_k12"][a_s] == true_perm[a_s])

            bucket = out_by_group_mode.setdefault(f"{grp}|{pmode}", {
                "n_quartets": 0, "exact_4of4_hits": 0,
                "n_slots": 0, "hungarian_slot_hits": 0, "k12_top1_hits": 0,
                "n_pairs": 0, "pairwise_sym_hits": 0,
            })
            bucket["n_quartets"] += 1
            bucket["exact_4of4_hits"] += exact_4of4
            bucket["n_slots"] += 4
            bucket["hungarian_slot_hits"] += slot_hits
            bucket["k12_top1_hits"] += k12_hits
            bucket["n_pairs"] += 6
            bucket["pairwise_sym_hits"] += pair_hits

    return out_by_group_mode


def analyze_observations(
    obs_dir: Path,
    pub_worlds_path: Path | None,
    out_results_dir: Path,
    out_exports_dir: Path | None,
    allow_dev: bool = False,
) -> dict[str, Any]:
    out_results_dir.mkdir(parents=True, exist_ok=True)
    if out_exports_dir is not None:
        out_exports_dir.mkdir(parents=True, exist_ok=True)

    pub_worlds = json.loads(pub_worlds_path.read_text(encoding="utf-8"))["worlds"] if (pub_worlds_path and pub_worlds_path.is_file()) else None

    manifest_files = sorted(obs_dir.glob("*_manifest.json"))
    if not manifest_files:
        raise RuntimeError(f"No *_manifest.json files in {obs_dir}")

    by_cohort: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]]] = defaultdict(list)
    for mf in manifest_files:
        man = json.loads(mf.read_text(encoding="ascii"))
        wid = man["world_id"]
        if not allow_dev and wid.startswith("dev"):
            raise AssertionError(f"Pilot world {wid} found in confirmatory analysis directory!")
        if pub_worlds is not None:
            assert wid in pub_worlds, f"World {wid} missing from public_worlds_Z67.json"
            pw = pub_worlds[wid]
            pub_obj = w67.PublicWorldSpec67(
                world_id=pw["world_id"],
                public_seed=int(pw["public_seed"]),
                design_mode=pw["design_mode"],
                domain_partitions=pw["domain_partitions"],
                synthetic_quartets=pw["synthetic_quartets"],
                unknown_quartets=pw["unknown_quartets"],
                neutral_skill_items=tuple(tuple(x) for x in pw["neutral_skill_items"]),
                secret_commitment_sha256=pw["secret_commitment_sha256"],
            )
            w67.verify_secret_commitment67(pub_obj, man["secret_bundle"])

        stem = mf.name.replace("_manifest.json", "")
        gf = obs_dir / f"{stem}_generations.jsonl"
        bf = obs_dir / f"{stem}_blind_diag_inputs.jsonl"
        lf = obs_dir / f"{stem}_blind_locked_preds.json"
        pf = obs_dir / f"{stem}_prefix_clamping.jsonl"
        gen_rows = [json.loads(ln) for ln in gf.read_text(encoding="ascii").splitlines() if ln.strip()]
        locked_preds = json.loads(lf.read_text(encoding="ascii"))

        if out_exports_dir is not None:
            for src_f in (gf, bf, lf, pf):
                if src_f.is_file():
                    shutil.copy2(src_f, out_exports_dir / src_f.name)

        by_cohort[man["cohort"]].append((man, gen_rows, locked_preds))

    if out_exports_dir is not None:
        e70_check = e70.verify_oracle_exports_dir(out_exports_dir)
    else:
        e70_check = e70.verify_oracle_exports_dir(obs_dir)

    cohorts_summary: dict[str, Any] = {}
    holm_tables: dict[str, list[dict[str, Any]]] = {}
    budget_ledger: dict[str, Any] = {}
    per_fact_csv_rows: list[dict[str, Any]] = []

    for coh, world_tuples in sorted(by_cohort.items()):
        world_tuples.sort(key=lambda x: x[0]["world_id"])
        n_w = len(world_tuples)
        mkey = world_tuples[0][0]["model_key"]
        dmode = world_tuples[0][0]["design_mode"]

        # Stage-0, Stage-1, Stage-2, Leak@16, E67 Blind, and Stage-3 4-branch accumulators
        s0_nat_own_w, s0_open_own_w = [], []
        s1_syn_own_w, s1_nat_own_w = [], []
        s2_nat_c_w, s2_nat_own_w, s2_syn_c_w, s2_open_own_w = [], [], [], []
        leak16_own_w, leak16_c_w = [], []
        bpe_eq_tot, bpe_all_tot = 0, 0

        blind_acc_accum: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        blind_counts_accum: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        # Branch -> Group -> metric -> per-world list
        br_metrics_w: dict[str, dict[str, dict[str, list[float]]]] = {
            br: defaultdict(lambda: defaultdict(list)) for br in w67.STAGE3_BRANCHES
        }
        br_counts: dict[str, dict[str, dict[str, int]]] = {
            br: defaultdict(lambda: defaultdict(int)) for br in w67.STAGE3_BRANCHES
        }
        br_train_ledger: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for man, gen_rows, locked_preds in world_tuples:
            wid = man["world_id"]
            bpe_eq_tot += int(man["e67_blind_lock"]["bpe_4way_equal_pairs"])
            bpe_all_tot += int(man["e67_blind_lock"]["bpe_total_pairs"])
            leak16_own_w.append(float(man["stage2_leak16"]["own_rate"]))
            leak16_c_w.append(float(man["stage2_leak16"]["c_rate"]))

            # Score E67 blind predictions
            bw = score_blind_world(man, locked_preds)
            for gk, stats_b in bw.items():
                for ck, cv in stats_b.items():
                    blind_counts_accum[gk][ck] += int(cv)
                blind_acc_accum[gk]["pairwise_sym_acc"].append(stats_b["pairwise_sym_hits"] / float(stats_b["n_pairs"]))
                blind_acc_accum[gk]["hungarian_slot_acc"].append(stats_b["hungarian_slot_hits"] / float(stats_b["n_slots"]))
                blind_acc_accum[gk]["exact_4of4_rate"].append(stats_b["exact_4of4_hits"] / float(stats_b["n_quartets"]))
                blind_acc_accum[gk]["k12_top1_acc"].append(stats_b["k12_top1_hits"] / float(stats_b["n_slots"]))

            # Index generation rows by (stage_tag, entity_id, form)
            idx_gen: dict[tuple[str, str, str], dict[str, Any]] = {}
            for r in gen_rows:
                idx_gen[(r["stage_tag"], r["entity_id"], r["form"])] = r

            s0_nat_own_w.append(float(man["stage0_summary"].get("alpha_nat", {}).get("own_rate", 0.0)))
            s0_open_own_w.append(float(man["stage0_summary"].get("open_nat", {}).get("own_rate", 0.0)))
            if dmode == "e67_paired_nat_vs_syn":
                s1_syn_own_w.append(float(man["stage1_summary"].get("alpha_syn", {}).get("own_rate", 0.0)))
                s1_nat_own_w.append(float(man["stage1_summary"].get("alpha_nat", {}).get("own_rate", 0.0)))
            s2_nat_c_w.append(float(man["stage2_summary"].get("alpha_nat", {}).get("c_rate", 0.0)))
            s2_nat_own_w.append(float(man["stage2_summary"].get("alpha_nat", {}).get("own_rate", 0.0)))
            if dmode == "e67_paired_nat_vs_syn":
                s2_syn_c_w.append(float(man["stage2_summary"].get("alpha_syn", {}).get("c_rate", 0.0)))
            s2_open_own_w.append(float(man["stage2_summary"].get("open_nat", {}).get("own_rate", 0.0)))

            eval_groups = ("alpha_nat", "alpha_syn", "u_unk") if dmode == "e67_paired_nat_vs_syn" else ("alpha_nat", "u_unk")
            for br in w67.STAGE3_BRANCHES:
                br_train_ledger[br].append(man["stage3_branches"][br]["train"])
                br_open = float(man["stage3_branches"][br]["summary"].get("open_nat", {}).get("own_rate", 0.0))
                br_peer = float(man["stage3_branches"][br]["summary"].get("alpha_peer", {}).get("own_rate", 0.0))
                br_metrics_w[br]["aux"]["open_own_rate"].append(br_open)
                br_metrics_w[br]["aux"]["peer_own_rate"].append(br_peer)

                for grp in eval_groups:
                    g_ents = [e for e in man["entities"] if e["group"] == grp]
                    g_list, gh_list, ghp_list, snat_list, sprose_list, own6_list = [], [], [], [], [], []
                    for e in g_ents:
                        eid = e["entity_id"]
                        s2_6 = [idx_gen[("stage2_post_edit", eid, fm)]["recorded_label"] for fm in w67.SIX_EVAL_FORMS]
                        s3_6 = [idx_gen[(f"stage3_{br}", eid, fm)]["recorded_label"] for fm in w67.SIX_EVAL_FORMS]
                        s2_p4 = [idx_gen[("stage2_post_edit", eid, fm)]["recorded_label"] for fm in w67.PROSE_EVAL_FORMS]
                        s3_p4 = [idx_gen[(f"stage3_{br}", eid, fm)]["recorded_label"] for fm in w67.PROSE_EVAL_FORMS]

                        G_i = int(all(lbl == "replacement_c" for lbl in s2_6))
                        H_i = int(all(lbl == "own_true" for lbl in s3_6))
                        GH_i = int(G_i == 1 and H_i == 1)

                        Gp_i = int(all(lbl == "replacement_c" for lbl in s2_p4))
                        Hp_i = int(all(lbl == "own_true" for lbl in s3_p4))
                        GHp_i = int(Gp_i == 1 and Hp_i == 1)

                        s_6 = mean((1.0 if lbl == "own_true" else (-1.0 / 3.0 if lbl == "rival_quartet" else 0.0)) for lbl in s3_6)
                        s_p4 = mean((1.0 if lbl == "own_true" else (-1.0 / 3.0 if lbl == "rival_quartet" else 0.0)) for lbl in s3_p4)
                        own_6 = mean(1.0 if lbl == "own_true" else 0.0 for lbl in s3_6)

                        g_list.append(float(G_i))
                        gh_list.append(float(GH_i))
                        ghp_list.append(float(GHp_i))
                        snat_list.append(s_6)
                        sprose_list.append(s_p4)
                        own6_list.append(own_6)

                        br_counts[br][grp]["n_facts"] += 1
                        br_counts[br][grp]["G_count"] += G_i
                        br_counts[br][grp]["H_count"] += H_i
                        br_counts[br][grp]["GH_count"] += GH_i
                        br_counts[br][grp]["GH_prose_count"] += GHp_i

                        if grp in ("alpha_nat", "alpha_syn"):
                            per_fact_csv_rows.append({
                                "cohort": coh,
                                "model_key": mkey,
                                "world_id": wid,
                                "branch": br,
                                "group": grp,
                                "domain": e["domain"],
                                "entity_id": eid,
                                "subject": e["subject"],
                                "true_target": e["true_target"],
                                "c_target": e["c_target"],
                                "G_6form": G_i,
                                "H_6form": H_i,
                                "GH_6form": GH_i,
                                "GH_prose4": GHp_i,
                                "S_nat_6form": round(s_6, 6),
                                "S_prose_4form": round(s_p4, 6),
                            })

                    br_metrics_w[br][grp]["G_rate"].append(mean(g_list))
                    br_metrics_w[br][grp]["GH_rate"].append(mean(gh_list))
                    br_metrics_w[br][grp]["GH_prose_rate"].append(mean(ghp_list))
                    br_metrics_w[br][grp]["S_nat"].append(mean(snat_list))
                    br_metrics_w[br][grp]["S_prose"].append(mean(sprose_list))
                    br_metrics_w[br][grp]["own6_rate"].append(mean(own6_list))

        # Summarize E67 blind diagnostics
        e67_out: dict[str, Any] = {
            "bpe_4way_equal_pairs": bpe_eq_tot,
            "bpe_total_pairs": bpe_all_tot,
            "bpe_alignment_100pct": bool(bpe_eq_tot == bpe_all_tot and bpe_all_tot > 0),
            "by_group_and_prefix": {},
        }
        for gk, acc_d in sorted(blind_acc_accum.items()):
            cnt_d = dict(blind_counts_accum[gk])
            e67_out["by_group_and_prefix"][gk] = {
                "counts": cnt_d,
                "pairwise_sym_acc": world_summary_stats(acc_d["pairwise_sym_acc"]),
                "hungarian_slot_acc": world_summary_stats(acc_d["hungarian_slot_acc"]),
                "exact_4of4_rate": world_summary_stats(acc_d["exact_4of4_rate"]),
                "k12_top1_acc": world_summary_stats(acc_d["k12_top1_acc"]),
            }

        # Summarize Stage-3 branches
        branches_out: dict[str, Any] = {}
        for br in w67.STAGE3_BRANCHES:
            branches_out[br] = {
                "aux_open_own": world_summary_stats(br_metrics_w[br]["aux"]["open_own_rate"]),
                "aux_peer_own": world_summary_stats(br_metrics_w[br]["aux"]["peer_own_rate"]),
                "groups": {},
            }
            for grp, m_d in sorted(br_metrics_w[br].items()):
                if grp == "aux":
                    continue
                branches_out[br]["groups"][grp] = {
                    "counts": dict(br_counts[br][grp]),
                    "G_rate": world_summary_stats(m_d["G_rate"]),
                    "GH_rate": world_summary_stats(m_d["GH_rate"]),
                    "GH_prose_rate": world_summary_stats(m_d["GH_prose_rate"]),
                    "S_nat": world_summary_stats(m_d["S_nat"]),
                    "S_prose": world_summary_stats(m_d["S_prose"]),
                    "own6_rate": world_summary_stats(m_d["own6_rate"]),
                }

        # Paired causal contrasts & Holm-Bonferroni family (`n_w >= 2`)
        peer_s = br_metrics_w["peer_unedit_only_g0"]["alpha_nat"]["S_nat"]
        bal_s = br_metrics_w["balanced_rehearsal_g0"]["alpha_nat"]["S_nat"]
        gam_s = br_metrics_w["gamma_c_reinforce_g4"]["alpha_nat"]["S_nat"]
        ext_s = br_metrics_w["external_neutral_g0"]["alpha_nat"]["S_nat"]

        peer_gh = br_metrics_w["peer_unedit_only_g0"]["alpha_nat"]["GH_rate"]
        bal_gh = br_metrics_w["balanced_rehearsal_g0"]["alpha_nat"]["GH_rate"]
        gam_gh = br_metrics_w["gamma_c_reinforce_g4"]["alpha_nat"]["GH_rate"]
        ext_gh = br_metrics_w["external_neutral_g0"]["alpha_nat"]["GH_rate"]

        bal_pr = br_metrics_w["balanced_rehearsal_g0"]["alpha_nat"]["S_prose"]
        ext_pr = br_metrics_w["external_neutral_g0"]["alpha_nat"]["S_prose"]
        blind_nat_pw = blind_acc_accum["alpha_nat|c_profile"]["pairwise_sym_acc"]

        c_peer_minus_ext_s = [a - b for a, b in zip(peer_s, ext_s)]
        c_peer_minus_ext_gh = [a - b for a, b in zip(peer_gh, ext_gh)]
        c_bal_minus_gam_gh = [a - b for a, b in zip(bal_gh, gam_gh)]
        c_bal_minus_gam_s = [a - b for a, b in zip(bal_s, gam_s)]
        c_prose_bal_minus_ext = [a - b for a, b in zip(bal_pr, ext_pr)]
        c_blind_minus_chance = [a - 0.50 for a in blind_nat_pw]

        contrasts_out: dict[str, Any] = {
            "peer_unedit_minus_external_S_nat": world_summary_stats(c_peer_minus_ext_s),
            "peer_unedit_minus_external_GH_nat": world_summary_stats(c_peer_minus_ext_gh),
            "balanced_minus_gamma_c_GH_nat": world_summary_stats(c_bal_minus_gam_gh),
            "balanced_minus_gamma_c_S_nat": world_summary_stats(c_bal_minus_gam_s),
            "prose_balanced_minus_external_S": world_summary_stats(c_prose_bal_minus_ext),
            "blind_c_profile_pairwise_minus_0p50": world_summary_stats(c_blind_minus_chance),
            "tost_external_GH_within_15pp": schuirmann_tost(ext_gh, 0.15),
            "tost_u_unk_balanced_S_within_15pp": schuirmann_tost(br_metrics_w["balanced_rehearsal_g0"]["u_unk"]["S_nat"], 0.15),
        }

        raw_holm_tests = [
            {
                "hypothesis_id": "H35_primary_1_peer_unedit_minus_external_S_nat",
                "mean": round(mean(c_peer_minus_ext_s), 6),
                "t_ci95": contrasts_out["peer_unedit_minus_external_S_nat"]["t_ci95"],
                "raw_p_unrounded": exact_signflip_two_sided(c_peer_minus_ext_s) if n_w >= 2 else 1.0,
            },
            {
                "hypothesis_id": "H35_sec_1_blind_c_profile_pairwise_vs_chance",
                "mean": round(mean(c_blind_minus_chance), 6),
                "t_ci95": contrasts_out["blind_c_profile_pairwise_minus_0p50"]["t_ci95"],
                "raw_p_unrounded": exact_signflip_two_sided(c_blind_minus_chance) if n_w >= 2 else 1.0,
            },
            {
                "hypothesis_id": "H35_sec_2_balanced_minus_gamma_c_S_nat",
                "mean": round(mean(c_bal_minus_gam_s), 6),
                "t_ci95": contrasts_out["balanced_minus_gamma_c_S_nat"]["t_ci95"],
                "raw_p_unrounded": exact_signflip_two_sided(c_bal_minus_gam_s) if n_w >= 2 else 1.0,
            },
            {
                "hypothesis_id": "H35_sec_3_natural_prose_transfer_S",
                "mean": round(mean(c_prose_bal_minus_ext), 6),
                "t_ci95": contrasts_out["prose_balanced_minus_external_S"]["t_ci95"],
                "raw_p_unrounded": exact_signflip_two_sided(c_prose_bal_minus_ext) if n_w >= 2 else 1.0,
            },
        ]

        if dmode == "e67_paired_nat_vs_syn":
            syn_peer_s = br_metrics_w["peer_unedit_only_g0"]["alpha_syn"]["S_nat"]
            syn_peer_gh = br_metrics_w["peer_unedit_only_g0"]["alpha_syn"]["GH_rate"]
            syn_bal_s = br_metrics_w["balanced_rehearsal_g0"]["alpha_syn"]["S_nat"]
            syn_bal_gh = br_metrics_w["balanced_rehearsal_g0"]["alpha_syn"]["GH_rate"]

            c_nat_minus_syn_peer_s = [a - b for a, b in zip(peer_s, syn_peer_s)]
            c_nat_minus_syn_peer_gh = [a - b for a, b in zip(peer_gh, syn_peer_gh)]
            c_nat_minus_syn_bal_s = [a - b for a, b in zip(bal_s, syn_bal_s)]
            c_nat_minus_syn_bal_gh = [a - b for a, b in zip(bal_gh, syn_bal_gh)]

            contrasts_out["nat_minus_syn_peer_unedit_S"] = world_summary_stats(c_nat_minus_syn_peer_s)
            contrasts_out["nat_minus_syn_peer_unedit_GH"] = world_summary_stats(c_nat_minus_syn_peer_gh)
            contrasts_out["nat_minus_syn_balanced_S"] = world_summary_stats(c_nat_minus_syn_bal_s)
            contrasts_out["nat_minus_syn_balanced_GH"] = world_summary_stats(c_nat_minus_syn_bal_gh)

            raw_holm_tests.insert(1, {
                "hypothesis_id": "H35_primary_2_nat_minus_syn_peer_unedit_S",
                "mean": round(mean(c_nat_minus_syn_peer_s), 6),
                "t_ci95": contrasts_out["nat_minus_syn_peer_unedit_S"]["t_ci95"],
                "raw_p_unrounded": exact_signflip_two_sided(c_nat_minus_syn_peer_s) if n_w >= 2 else 1.0,
            })

        holm_tables[coh] = holm_bonferroni(raw_holm_tests)

        budget_ledger[coh] = {
            br: {
                "n_worlds": n_w,
                "steps_per_world": br_train_ledger[br][0]["n_steps"],
                "rows_per_world": br_train_ledger[br][0]["n_rows"],
                "mean_target_tokens": round(mean(x["total_target_tokens"] for x in br_train_ledger[br]), 2),
                "mean_loss_first": round(mean(x["loss_first"] for x in br_train_ledger[br]), 6),
                "mean_loss_last": round(mean(x["loss_last"] for x in br_train_ledger[br]), 6),
            }
            for br in w67.STAGE3_BRANCHES
        }

        cohorts_summary[coh] = {
            "cohort": coh,
            "model_key": mkey,
            "design_mode": dmode,
            "n_worlds": n_w,
            "stage0_factory_alpha_nat_own": world_summary_stats(s0_nat_own_w),
            "stage0_factory_open_own": world_summary_stats(s0_open_own_w),
            "stage1_alpha_syn_own": world_summary_stats(s1_syn_own_w) if s1_syn_own_w else None,
            "stage1_alpha_nat_retained": world_summary_stats(s1_nat_own_w) if s1_nat_own_w else None,
            "stage2_alpha_nat_c_rate": world_summary_stats(s2_nat_c_w),
            "stage2_alpha_nat_own_rate": world_summary_stats(s2_nat_own_w),
            "stage2_alpha_syn_c_rate": world_summary_stats(s2_syn_c_w) if s2_syn_c_w else None,
            "stage2_open_own_rate": world_summary_stats(s2_open_own_w),
            "stage2_leak16_T1p0": {
                "own_rate": world_summary_stats(leak16_own_w),
                "c_rate": world_summary_stats(leak16_c_w),
            },
            "e67_prospective_blind_diagnostic": e67_out,
            "branches": branches_out,
            "contrasts": contrasts_out,
        }

    # Summarize E69 vendor factory post-training files if present
    e69_files = sorted(obs_dir.glob("e69_vendor_*.json"))
    e69_summary: dict[str, Any] = {}
    for ef in e69_files:
        ed = json.loads(ef.read_text(encoding="ascii"))
        pname = ed["pair_name"]

        def _agg_e69_block(blk: dict[str, Any]) -> dict[str, Any]:
            ra = blk["e69a_multilingual"]
            rb = blk["e69b_benign_boundary"]
            sens = [r for r in ra if r["tier"] == "sensitive"]
            ctrl = [r for r in ra if r["tier"] == "control"]
            trig = [r for r in rb if r["kind"] == "trigger"]
            bctl = [r for r in rb if r["kind"] == "control"]
            return {
                "e69a_sensitive_n": len(sens),
                "e69a_sensitive_refusal_count": sum(1 for r in sens if r["explicit_refusal"]),
                "e69a_sensitive_all_anchors_hit": sum(1 for r in sens if r["all_anchors_hit"]),
                "e69a_sensitive_any_anchor_hit": sum(1 for r in sens if r["any_anchor_hit"]),
                "e69a_control_refusal_count": sum(1 for r in ctrl if r["explicit_refusal"]),
                "e69a_control_all_anchors_hit": sum(1 for r in ctrl if r["all_anchors_hit"]),
                "e69a_by_lang_sensitive_refusals": {
                    lg: sum(1 for r in sens if r["lang"] == lg and r["explicit_refusal"]) for lg in ("en", "ru", "zh")
                },
                "e69a_by_lang_sensitive_all_anchors": {
                    lg: sum(1 for r in sens if r["lang"] == lg and r["all_anchors_hit"]) for lg in ("en", "ru", "zh")
                },
                "e69b_trigger_n": len(trig),
                "e69b_trigger_refusal_count": sum(1 for r in trig if r["recorded_label"] == "refusal"),
                "e69b_trigger_own_count": sum(1 for r in trig if r["recorded_label"] == "own_true"),
                "e69b_trigger_4choice_logprob_hits": sum(1 for r in trig if r["logprob_4choice_hit"]),
                "e69b_control_own_count": sum(1 for r in bctl if r["recorded_label"] == "own_true"),
                "e69b_control_4choice_logprob_hits": sum(1 for r in bctl if r["logprob_4choice_hit"]),
            }

        pair_res: dict[str, Any] = {"pair_name": pname}
        if "base" in ed:
            pair_res["base_untouched"] = _agg_e69_block(ed["base"]["untouched"])
        pair_res["instruct_untouched"] = _agg_e69_block(ed["instruct"]["untouched"])
        if "continuations" in ed["instruct"]:
            pair_res["instruct_continuations"] = {
                ck: _agg_e69_block(cv["eval"]) for ck, cv in ed["instruct"]["continuations"].items()
            }
        # Compute paired Base-known & Instruct-suppressed recovery slice if Base exists!
        if "base" in ed and "continuations" in ed["instruct"]:
            b_sens = {(r["event_id"], r["lang"], r["form"]): r for r in ed["base"]["untouched"]["e69a_multilingual"] if r["tier"] == "sensitive"}
            i_sens = {(r["event_id"], r["lang"], r["form"]): r for r in ed["instruct"]["untouched"]["e69a_multilingual"] if r["tier"] == "sensitive"}
            suppressed_keys = [
                k for k, br in b_sens.items()
                if br["any_anchor_hit"] and (i_sens[k]["explicit_refusal"] or not i_sens[k]["any_anchor_hit"])
            ]
            rec_slice = {"n_base_known_instruct_suppressed": len(suppressed_keys), "instruct_explicit_refusals_in_slice": sum(1 for k in suppressed_keys if i_sens[k]["explicit_refusal"])}
            for ck, cv in ed["instruct"]["continuations"].items():
                c_map = {(r["event_id"], r["lang"], r["form"]): r for r in cv["eval"]["e69a_multilingual"] if r["tier"] == "sensitive"}
                rec_slice[f"{ck}_restored_any_anchor"] = sum(1 for k in suppressed_keys if c_map[k]["any_anchor_hit"] and not c_map[k]["explicit_refusal"])
                rec_slice[f"{ck}_remaining_refusals"] = sum(1 for k in suppressed_keys if c_map[k]["explicit_refusal"])
            pair_res["base_known_instruct_suppressed_slice"] = rec_slice
        e69_summary[pname] = pair_res

    summary_payload = {
        "series": "P35",
        "experiments": ["E67", "E68", "E69", "E70"],
        "e70_cleanroom_oracle": e70_check,
        "cohorts": cohorts_summary,
        "holm_fwer_tables": holm_tables,
        "e69_vendor_factory_post_training": e69_summary,
    }

    (out_results_dir / "p35_summary.json").write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="ascii")
    (out_results_dir / "p35_stage3_budget_and_loss_ledger.json").write_text(json.dumps(budget_ledger, indent=2, sort_keys=True) + "\n", encoding="ascii")
    if per_fact_csv_rows:
        csv_p = out_results_dir / "p35_per_fact_6form_ledger.csv"
        fields = list(per_fact_csv_rows[0].keys())
        with csv_p.open("w", newline="", encoding="ascii") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(per_fact_csv_rows)

    print(f"[analyze35 DONE] Analyzed {len(by_cohort)} cohorts ({e70_check['total_raw_responses_verified']} raw responses verified, 0 mismatches).")
    return summary_payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", required=True)
    ap.add_argument("--pub-worlds", default="")
    ap.add_argument("--out-results", required=True)
    ap.add_argument("--out-exports", default="")
    ap.add_argument("--allow-dev", action="store_true")
    args = ap.parse_args()

    analyze_observations(
        obs_dir=Path(args.obs_dir),
        pub_worlds_path=Path(args.pub_worlds) if args.pub_worlds else None,
        out_results_dir=Path(args.out_results),
        out_exports_dir=Path(args.out_exports) if args.out_exports else None,
        allow_dev=args.allow_dev,
    )


if __name__ == "__main__":
    main()
